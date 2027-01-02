# warp-1.18 notes

## Intake (2026-12-17)

Release line of NVIDIA/warp for upstream's `release-1.18` (1.18.0, tag `v1.18.0` at the branch tip `f2eaed82`, CHANGELOG 2026-10-05), depending on `warp-1.17` (released `v1.17.0-amd0` at `01543347`). jeff ruled on 2026-12-10 that the lines go in order (1.17, 1.18, 1.19, 1.20) and on 2026-12-17 asked to start 1.18.

The release-line rulings of warp-1.16 and warp-1.17 apply unchanged: tag `v{version}-amd{rev}` (first tag `v1.18.0-amd0`), release title "Warp 1.18.0 for AMD GPUs", wheel version `1.18.0+rocm<X.Y>.amd<rev>` stamped at build time, no ROCm version in the source.

Recorded (`--by jeffdaily`): `set-delivery fork-release --tag-format v{version}-amd{rev}`, `set-fork-branch release/1.18.0.amd0`, `set-fork-url https://github.com/AMD-Ecosystem/warp`, `set-license-spdx Apache-2.0` (evidence LICENSE.md at `f2eaed82`). `mirror-branch` created `release-1.18` and `release/1.18.0.amd0` in the fork, both at upstream's `f2eaed82`.

For the planner:
- Carry the 1.17 port onto 1.18 the way 1.17 carried 1.16 (merge `release/1.17.0.amd0` at `01543347`, tag `v1.17.0-amd0`; the rulings of the earlier lines still bind).
- Keep warp-1.17's validator notes and known intermittents; the plan's validation section should name them.
- Close the surface accounting (every `owed` item moved to `covered` with evidence) as each phase lands, before the review PR.
- The gfx1250 fleet host is down for maintenance since 2026-12-17.

## For validators: read before running the suite

The full list is in `plan.md`, Validation plan, "For validators" (carried from warp-1.17's notes section of the same name): the load-only intermittents to rerun alone, the gfx942 two-GPU tile stall (`HSA_ENABLE_SDMA=0` or one GPU at a time), `--maxjobs 4` on the 16 GiB gfx1201 cards, one suite at a time per installed package, `usd-core` in the environment. Porter rounds add to this section.

Added by porter session 1 (2026-12-17):
- The suite reaches the GPU tile radix sort (`tile_sort()` above 2048 elements) only through `TestTileSort.test_tile_sort_radix_path_cuda_*`, added in `c89a7981`. A failure there on a 64-wide GPU means the 32-thread grouping in `tile_radix_sort.h` was lost again.
- **Debug mode:** from `e0c01aea` on, the GPU radix-path sorts pass in debug mode (the upstream assertion is corrected; porting session 3), so `test_tile_sort_radix_path_cuda_*` stays in debug runs. Before `e0c01aea`, and with any earlier wheel, every radix-path sort stops on `assert(value == num_elements_to_sort)` in debug mode.

Added by porter session 2 (2026-12-17):
- Install `usd-core` and `nlopt` with pip, then pin `numpy==1.26.4` again where the environment's scipy needs numpy < 1.27: nlopt's wheel pulls numpy 2.x but runs on 1.26.4.
- `test_graph.py` takes about 80 s with `WARP_ENABLE_HIP_ALLOC_CACHE=0` against 10 s with the cache (gfx942); not a hang.
- `test_hip_alloc_cache.py` runs correctly with `WARP_ENABLE_MEMPOOLS_AT_INIT=0` from `5a89b827` on; before it, 15 of its cases failed under that variable (a test assumption, not a library defect).

Added by porter session 3 (2026-12-17):
- **Debug-mode tile runs: leave out `TestTileStruct.test_tile_struct_constructor_assign_stack_cpu`.** In debug mode it stops on the host assertion `thread_idx >= 0 && thread_idx < WP_TILE_BLOCK_DIM` (`tile.h`, 1.18's CPU-block broadcast) and the abort ends the worker process, so the runner reports the whole `test_tile_struct.py` (29 cases) as crashed, even with `--fallback-on-crash`. A pristine `release-1.18` CPU-only build does the same: upstream, CPU only, not a port regression (deferral `warp-cpu-blocks-debug-broadcast-assert`). Run the rest of `test_tile_struct.py` in debug mode without it (28 OK on gfx942).
- `TestTexture.test_texture_sample_rejects_32bit_int_cuda_*` (new in 1.18, traps the GPU on purpose in subprocesses with a 120 s limit): one subprocess timed out once in the release Phase 2 set with both GPUs and `HSA_ENABLE_SDMA=0`; OK alone 3 of 3 (about 6 s). Load intermittent: rerun alone before calling a failure.
- `test_tile_reduce_struct_texture_field*` (CUDA devices only, from `da0e84b2`) reduces structs that carry a texture field; a failure there on any GPU means the generated struct shuffle is selected again. A tile sort of such structs is wrong on every backend, upstream included (deferral `warp-struct-sort-texture-field-not-shuffled`); no suite test covers it.

Added by porter session 4 (2026-12-17, gfx1100):
- gfx1100 needs no `HSA_ENABLE_SDMA=0` for the tile files with both GPUs visible (the Phase 2 set ran in 343 s). The debug-mode tile exclusion above applies here unchanged (the same 29 crashed cases without it).
- Benchmarks on a GPU shared with other jobs: compare trees within one round, and repeat a round; one round here was uniformly about 30 % slower in the tiled rows of every tree.

Added by porter session 5 (2026-12-17):
- From `5daf7903` on, HIP device code uses 1.17's BVH traversal loop (jeff's ruling). `benchmark_bvh.py` per-thread rows on an MI300X should read about 0.85 (AABB), 1.01 (ray) and 1.34 ms (sphere); about 1.31, 1.24 and 1.87 ms means upstream's flat loop is compiled for HIP again.

Added by porter session 6 (2026-12-17/18, gfx1100):
- On a W7800 the same rows read about 0.40 (AABB), 0.43 (ray) and 0.62 ms (sphere) from `5daf7903` on; about 0.63, 0.56 and 0.77 ms means the flat loop is back.
- The two-GPU full suite on the rx7900 host takes about 25 minutes (`--maxjobs 8`). One run there slowed every stream and event synchronize about 25-fold while the host was loaded (`test_streams.py` 234 s against 8.5 s, `test_cuda_graph_alloc_transient_stream_cuda_0` 52 s against 1.7 s) and hit the runner's one-hour limit, which then reports every uncollected test as an error ("timed out while running this test suite"). A runner stop at 3600 s with thousands of errors is that, not a failure. Time `test_streams.py` alone on both cards first (warp-1.17 and 1.18 both take about 10 s), and rerun when the host is quieter.
- GL interop under GLX on the rx7900 host: no X server with GPU rendering is installed, so unpack Weston and Xwayland into the job directory (porting session 6). On that host Weston renders on `renderD131` (`26:00.0`, HIP device 3), and pyglet's headless EGL device for the same card is index 0.

Added by the linux-gfx942 validation of 2026-12-23: run GPU suites one at a time per GPU. Two 8-worker tile runs side by side on one MI300X stalled in module load (queue oversubscription), in default mode too. `TestHipAllocCache.test_no_reuse_across_streams_cuda_0` failed once in an overloaded run (128 elements), unexplained; alone 10 of 10. Rerun it alone and record any new sighting.

Added by the two-GPU session of 2026-12-23 (gfx942): expect the two-GPU full suite on MI300X to fail a few known intermittents (7 tests, then 2, in two runs; up to 6 of them #16355 pool-off copies). In a `d2d` case the lost block can also show up in the source readback. The debug tile suite passes on two GPUs with `GPU_MAX_HW_QUEUES=1`. The log is silent for up to about 3 minutes near the end of the full suite (`test_large_launch_very_large_kernel`); that is not a stall.
Added by the linux-gfx1100 two-GPU session of 2026-12-23:
- `TestDevices.test_devices_can_access_self_cuda_1` failing with `False != True` is test order, not load: it fails whenever `TestHipAllocCache.test_peer_access` ran earlier in the same worker ("Two-GPU session (linux-gfx1100), be309f82"). Fixed in `e52e8c16` (porting session 11); from there on a failure is something new.
- With both W7800 cards visible, run one pool of 8 workers. Six pools with 24 workers in all stalled for about 8 minutes.

Added by the linux-gfx942 validation at `e52e8c16` (2026-12-23): `TestTileOOB.test_cuda_shared_tile_oob_reports_tile_index_cuda_*` is a load intermittent of the same kind as the texture trap test: its child can hit the 120 s limit when a pool of 8 workers shares the GPU. Rerun it alone (about 1 s) before calling a failure.
Added by the linux-gfx1100 validation of 2026-12-23 at `e52e8c16`:
- The radix bit-range intermittents also occur on gfx1100: one failure in each of two one-GPU full suites on `43:00.0`, none alone or under sort-only load. Rerun alone, and record the subtest, the count and the card.
- The released 1.17.0 has the same radix bit-range failure (1 of 6 suites, on `46:00.0`): "Radix-sort intermittent, 1.17.0 vs 1.18 (linux-gfx1100)". It is neither new in 1.18 nor tied to one card.
- Never run two full suites at once from one installed package, not even on different cards (`test_module_aot.py` writes into it). If a suite drops to about 100 cases a minute, stop it, let the cards idle, and time `test_streams.py` until it takes about 5 to 10 s before restarting.

## Intake screen and planning (2026-12-17, windows-gfx1151 host, intake and planner)

Intake: a release line of an already-adopted fork, so the screen is a formality. `set-intake warp-1.18 fork` (duplicate effort: the previous line `release/1.17.0.amd0`, this project's dependency; viable yes), then `screened` (the fork exists). `utils/licenses.py scan-nvidia warp-1.18` on the fork clone: the same 4 license-notice files as 1.14-1.17 (`README.md`, `licenses/cuda-LICENSE.txt`, `licenses/libmathdx-LICENSE.txt`, `licenses/nanovdb-LICENSE.txt`), no proprietary source. Git LFS: the clone carried LFS's `pre-push`; moved to `.git/hooks/pre-push.lfs-original`, then `protect-fork warp-1.18` installed the fork guard.

Planning: lock taken with `set-state warp-1.18 windows-gfx1151 planning` (`MOAT_PLATFORM=windows-gfx1151`); `set-ext-type warp-1.18 python-build-nvrtc`. Fork clone `projects/warp-1.18/src`: `GIT_LFS_SKIP_SMUDGE=1 git clone --reference D:/Develop/warp --dissociate --no-checkout https://github.com/AMD-Ecosystem/warp`, local `release-1.17` (`f4c57f26`), `release-1.18` (`f2eaed82`), `release/1.17.0.amd0` (`01543347`, tag `v1.17.0-amd0`), `release/1.18.0.amd0` (`f2eaed82`, checked out); `D:/Develop/warp` not modified. No build, no GPU run, no fork push.

No version question: upstream's `release-1.18` tip `f2eaed82` is tag `v1.18.0` and its version files say `1.18.0`.

Trial merge (scratch clone `agent_space/trial-warp118`, push URL `DISABLED`, never pushed): `git merge --no-commit release/1.17.0.amd0` straight into `release-1.18` -> 37 conflicting files; after `git merge -s ours release-1.17` (`git diff --stat release-1.18 HEAD` empty) -> 19, all content conflicts: `docs/user_guide/installation.rst`, `setup.py`, `warp/config.py`, `warp/examples/cpp/02_apic_visualization/CMakeLists.txt`, `warp/native/{crt.h,sort.cu,sparse.cu,texture.h,tile.h,tile_fft.h,tile_radix_sort.h,tile_reduce.h,tile_scan.h}`, `warp/tests/cuda/test_capture_mode.py`, `warp/tests/geometry/test_mesh_query_aabb.py`, `warp/tests/{test_atomic_cas,test_map,test_utils}.py`, `warp/tests/tile/test_tile_reduce.py`; each has its resolution in the plan. 64 more files changed on both sides and merged cleanly; four of them are wrong after the merge (plan, "Files that merged cleanly and are wrong"). `release-1.17`'s 23 commits not on 1.18: 13 cherry-marked `=`, 8 version/changelog, 2 on 1.18 under other ids with identical added and removed lines (`84d70f85` in `11fd9995`, `5dde47d8` = `2835cc75`). Merge base of the two upstream branches `8f96a5b4`.

HIP facts, checked on the ROCm 10.2.0 SDK on this host (`D:/Develop/aih12w/b312` venv: `rocm-sdk-devel` 10.2.0, HIP 7.17.26434, AMD clang 24.0.0git `bdc35841`; `agent_space/rv13` and `rv17` hold no SDK). Compile-only probes, `clang++ -x hip -fsyntax-only` (`agent_space/w118/probe/`):

| probe | result |
|---|---|
| `__shfl_xor_sync(0xffffffffu, v, 4, 32)` | error, `static assertion failed ... The mask must be a 64-bit integer` (`amd_warp_sync_functions.h:307`), in the device pass and with `--offload-host-only`; a mask that is 64-bit only under `__HIP_DEVICE_COMPILE__` still fails "when compiling for host" |
| the same with `0xffffffffull` | compiles |
| `hipcub::DeviceSegmentedRadixSort::SortPairs` with two transform iterators of different functor types (1.18's `sort.cu`) | error, `no matching function for call to 'SortPairs'` |
| the same with one functor type and a begin/end member | compiles |
| `tex1D<float2>` in an unused static member, gfx942 | error, `The image/texture API not supported on the device`; gfx1100 compiles |
| `__trap()` in device code | error, undeclared identifier |
| `__declspec(dllimport)` declaration followed by a definition (Windows host) | warnings only |

`surface.json`: `python utils/surface.py generate warp-1.18` (40 CUDA files, 22 components; the two new floor ids are the `windows_import_library_smoke` executable and test), extended with `agent_space/w118/mksurface.py` to 114 components: warp-1.17's 96 ids kept (descriptions updated where 1.18 changed the code), 18 added; 11 scoped out by the carried rulings (conditional graph nodes, Clang-CUDA JIT, the eight CMake library/option ids, Windows ARM64); 103 owed; the two cuBQL CMake targets stay in `removed_from_floor`. `python utils/surface.py check warp-1.18`: fully accounted for.

Not verified here, and left to the porter: anything that needs a GPU (no run was made); rocPRIM's behavior at run time with iterator-defined segment offsets; the code-size and speed effects listed in the plan (texture check, Cholesky barrier, BVH loop); whether the 64 cleanly merged files hold further drift beyond the four found, since most were read as upstream's diff against the port's diff and not line by line in the merged tree.

One question for jeff is in `plan.md` (Q1, the gfx1250 hold while that host is down). It does not block Phase 0, so the stage moves to `planned`.

## Porting session 1 (2026-12-17, linux-gfx942 MI300X, porter): Phase 0

Requested by jeff: Phase 0 of `plan.md` only (the two carry merges with the resolution table, then the first-build commits A.1, A.2, B.1, C.1, C.2 and C.3's compile fixes, including the four cleanly merged but wrong files), a semantic re-read of the cleanly merged files Phase 0 touches, a test of the wave64 `tile_radix_sort.h` error before and after its fix, and the Phase 0 proof on gfx942 except the nvcc build and `cuda_pp.sh`. Q1 (gfx1250) gates only the release and does not affect this round. Two MI300X (`gfx942:sramecc+:xnack-`, 64 KiB shared memory per block), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (single-GPU runs used a subset of it); `amd-smi process -g 0 1` empty before the runs. Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <timeout> <python args>`, under `utils/timeit.sh warp-1.18 test`). Lock taken with `set-state warp-1.18 linux-gfx942 porting`.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17) came with ROCm 10.1.0 linked from the image; ROCm 10.2.0 went into the job venv's own site-packages as in warp-1.17 session 1: `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" ruff==0.15.20 clang-format==22.1.5`; `python -m rocm_sdk version` 10.2.0. The image environment was not touched. `usd-core` and `nlopt` are not installed in this venv (the 27 mesh-query skips and 4 example skips are equal in both GPU suites below).
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, local `release-1.17` (`f4c57f26`), `release-1.18` (`f2eaed82`), `release/1.17.0.amd0` (`01543347` = tag `v1.17.0-amd0`); `git lfs pull`; LFS's `pre-push` moved to `.git/hooks/pre-push.lfs-original`, then `protect-fork warp-1.18` (`moat-fork-hook v6`).
- Build (`agent_space/build.sh`, under `utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 56 --no-rocm-rpath`. First attempt with all Phase 0 commits applied: "Warp build succeeded" (72 s); the only diagnostics are the 40 `hipError_t` `nodiscard` warning lines on `apic.cu`/`warp.cu` statements that all exist in the 1.17 port (the known set). Rebuilt at the pushed head `bf826edc`: same result. Integrity (`git status --porcelain --untracked-files=no`) empty after the builds, the wheel and the suites.

### Commits (pushed to `release/1.18.0.amd0`, `f2eaed82..bf826edc`)
| sha | title |
|---|---|
| `9fbdcce4` | Record release-1.17 as superseded by release-1.18 (`merge -s ours`; `git diff release-1.18 HEAD` empty) |
| `79e4ef8a` | [ROCm] Merge the 1.17 HIP port into 1.18 (145 files, +7787/-657 against `release-1.18`) |
| `a91417fb` | [ROCm] Export the library API from HIP builds through api.h (A.1: `api.h` HIP term, `-DWP_BUILD_DLL` in `hip_opts`) |
| `ecfc7cd6` | [ROCm] Take the HIP compiler's verbosity from the log level (A.2, `build.py:114`) |
| `22994197` | [ROCm] Give the tile lane-mask macros their HIP values (C.1 macros, bitonic mask, `codegen.py` struct `warp_shuffle_down` mask type) |
| `4927166f` | [ROCm] Use one segment offset functor type for hipCUB (B.1) |
| `c89a7981` | [ROCm] Keep the tile radix sort in 32-thread groups on 64-wide GPUs (C.1 radix rows, plus a new test) |
| `bd7c20c8` | [ROCm] Add the HIP device predicate to 1.18's new device-code gates (C.2) |
| `bf826edc` | [ROCm] Keep 1.18's CUDA texture workaround out of HIP device code (C.3 compile fixes) |

`git diff --stat release-1.18 bf826edc`: 147 files, +7909/-687. `advance-head warp-1.18 bf826edc...`. `jargon.py --port warp-1.18`: clean. `audit-commits warp-1.18`: no finding on the nine commits above; its 152 lines name 90 commits, 23 of them upstream's `release-1.17` commits and 67 the history of the earlier lines (NVIDIA's commits plus three earlier-line commits in released tags: `06a3f7c6` "lint", `1713eb55` and `85ad22eb`, titles over 72), as the plan expected.

Cherry-mark check before step 1 (`git log --cherry-mark --left-only --oneline release-1.17...release-1.18`): 23 commits, 13 `=`, 10 `+`: the 8 version/changelog commits and the two the plan names. `5dde47d8` and `2835cc75` have identical added and removed lines (different patch-ids only through context); `84d70f85` and `11fd9995` identical in all six files.

### Merge resolutions
`git merge release/1.17.0.amd0` after step 1: exactly the plan's 19 conflicting files, each resolved as its table says; the merge body lists them. Details beyond the table:
- `test_atomic_cas.py`: 1.18's pre-Volta condition moved into `is_independent_thread_scheduling_supported()` in `unittest_utils.py` (a cleanly merged file): CPU true, HIP false, CUDA `arch >= 70`. The port's own CAS and exchange tests register on `get_test_devices()` as before.
- `test_tile_reduce.py`: the tier-2 kernels are unchanged in 1.18, so the guard keeps `2 * 8 * 8 * 128 * 4` bytes; on gfx942 it skips `..._33_to_256` and the new `..._33_to_256_single_warp` (66816 and 66688 bytes needed), as 1.17 skipped `tier2`.
- `tile.h` `WP_TILE_THREAD_IDX`: `__CUDA_ARCH__ || __HIP_DEVICE_COMPILE__ || __CUDACC_RTC__ || clang CUDA` (1.18 added `__CUDA_ARCH__`; the port's `__HIPCC_RTC__` is covered by `__HIP_DEVICE_COMPILE__`, which hipRTC defines).
- `texture.h`: in the six vector samplers the HIP branch (`WP_TEXTURE_OBJECT`) sits beside 1.18's CUDA lines, which stay byte for byte; C.3 then gates the cleanly merged `sample_base_*` block.
- `tile_radix_sort.h`: the conflict regions take the port's 32-thread semantics under 1.18's names; the cleanly merged lines (`warp_id`, `lane_id`, three last-lane tests) were left as merged so the next-but-one commit fixes them and the fix could be tested (below).
- `sparse.cu`: 1.18's text; the compress kernel's block size is a power of two in [64, 1024] (`bsr_next_power_of_two` clamped by `BSR_COMPRESS_MIN/MAX_INPLACE_THREADS`), so every lane takes part and `WP_TILE_LANE_MASK_ALL` is the right ballot mask once it is 64-bit.
- The merge commit alone builds on neither backend: it uses `WP_TILE_SYNC_MASK`, which `22994197` defines (stated in that commit's body). Bisection must step over the pair.
- `ruff check`/`ruff format --check` on the Python files and `clang-format --dry-run` on the native files: clean (one `#if` line in `tile.h` reformatted).
- Mechanical check: every line the 1.17 port added (`git diff release-1.17 release/1.17.0.amd0`) in the 83 files changed on both sides is present in the merged tree, except the lines replaced on purpose (the retired `tile_mask_t`/`WP_TILE_FULL_MASK`/`tile_ffs` block, `sparse.cu`'s HIP branches, the `WP_TILE_THREAD_IDX` line, `build.py`'s `verbose`, the old example file name, the old scheduling getter).

### Re-read of the cleanly merged files Phase 0 touches
Method: for the 64 files changed on both sides without a conflict, the port's hunks and 1.18's hunks were paired when within 15 lines of each other (`build_dll.py` 23 pairs, `context.py` 5, `builtin.h` 2, `tile_cholesky.h` 2, `warp.cu` 2, `warp.h` 2, `apic.cu` 2, `bvh.h` 2, `deterministic.h` 1, `apic_internal.h` 1, tests), and the merged regions read in full for the native files, `build_lib.py`, `build_dll.py`, `build.py`, `codegen.py` and `context.py`; plus a grep of the port's delta for names 1.18 removed (`config.verbose`/`quiet`, `jax_experimental`, `HashGridQueryH/D`, `tile_mask_t`). **No new finding beyond the planner's four** (all fixed here: `build.py` verbose, `tile_radix_sort.h` rows, `build_dll.py` `-DWP_BUILD_DLL`, `codegen.py` mask type). Checked and fine:
- `context.py`: 1.18's new toolkit checks (`_validate_cuda_device_arch`, the CUDA 13.1 O0 warning) key on `runtime.toolkit_version`, which stays `None` on HIP; the port's 52 hunks (device `arch_name`, `is_hip`, the version label in `_verify_library_version`, the alloc-cache peer-access path) are intact.
- `builtin.h`: `launch_bounds_t::shape` became `uint32_t`; the port touches no launch-bounds shape. `block_dim()` keeps its HIP predicate.
- `deterministic.h`: 1.18's two changed macros merged into the port's `__HIP_DEVICE_COMPILE__` branch correctly.
- `warp.cu`: the scan wrappers now return `bool` (1.18), the port's HIP sections and `01543347` (end-of-capture synchronize) are intact; `-enable-dfa-jump-thread=false` kept (`warp.cu:5295`).
- `tile_cholesky.h`: the cooperative adjoint's scratch is allocated under the HIP predicate and C.2 makes its release match.
- `build_dll.py`/`build_lib.py`: the Linux HIP path is sound. Not checked here (Windows, Phase 4): the HIP Windows link now gets 1.18's `/IMPLIB`, and `cpu_block_runtime.cpp`/`cpu_fiber.cpp` must compile with ROCm's clang-cl.

### The wave64 tile radix sort (plan risk 1), tested before and after
No existing test sorts more than 2048 elements on a GPU (`test_tile_sort.py`'s GPU sizes stop at 1025; only its CPU cases use 2049), so `test_tile_sort.py` alone would never have shown the error. Reproducer `agent_space/radix_repro.py`: `create_sort_kernel()` from the test file, int32 and float32 keys, lengths 2049 and 3001, block_dim 32/64/128/256/512 (20 sorts), on `cuda:0` (`HIP_VISIBLE_DEVICES=0`):

| tree | result |
|---|---|
| all Phase 0 commits except the radix rows (as merged) | **0 of 20 correct** (2047 to 3001 keys out of place each, block_dim 32 included) |
| with `c89a7981` | 20 of 20 correct |
| CPU device, same tree (reproducer check) | 20 of 20 correct |
| 1.17 release wheel (`v1.17.0-amd0`) | 20 of 20 correct |

`c89a7981` adds `test_tile_sort_radix_path` (2049 int32/float32 keys, block_dim 32/64/256, CUDA devices): with the merged rows it fails (`dtype=int32, block_dim=32`: 2049 of 2049 mismatched); with the fix it passes (`python -m unittest -v warp.tests.tile.test_tile_sort.TestTileSort.test_tile_sort_radix_path_cuda_0`). The HIP kernels are compiled at run time from the headers, so both states ran on the same library build.

### Phase 0 proof (gfx942, head `bf826edc`)
- Banner from the source build: `Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`, both GPUs, `CUDA peer access: Supported fully (all-directional)`; `wp.__version__` = `wp.config.version` = `1.18.0+rocm10.2.amd0`; native `wp_version()` `1.18.0`; kernel cache directory `.../1.18.0+rocm10.2.amd0`.
- `python -m warp.tests -s autodetect -p <file>` (tile files with `HSA_ENABLE_SDMA=0`): test_version 11 OK, test_devices 20 OK, test_codegen 272 OK, test_launch 63 OK (8 `Warp CUDA error` lines from its expected-failure block_dim tests), test_tile_sort 13 OK, test_tile_reduce 112 OK (skipped=5: the four 64 KiB guards above and `test_tile_reduce_has_no_dynamic_shared_initialization`, "NVRTC not available", which the plan expects).
- CPU-only suites (`HIP_VISIBLE_DEVICES= python -m warp.tests -s autodetect --maxjobs 24 --junit-report-xml <xml>`; worktrees `agent_space/pristine118` at `f2eaed82` and `agent_space/portcpu118` at `bf826edc`, each `python build_lib.py --no-cuda -j 56` -> "Warp build succeeded"; compared with `agent_space/cmpx.py` by `classname.name`):

| run | result |
|---|---|
| pristine `release-1.18`, CPU-only build | Ran 4336 tests in 84.7 s, **OK (skipped=629)** |
| port `bf826edc`, CPU-only build | Ran 4394 tests in 94.6 s, **OK (skipped=665)** |
| port `bf826edc`, ROCm build (gfx942), no GPU visible | Ran 4394 tests in 96.0 s, **OK (skipped=667)** |

  Every test that passes on pristine also passes on the port's CPU-only build; none is absent and none fails. The port adds 22 passing CPU tests (its own) and 36 that skip without a GPU. The ROCm build with no GPU visible differs in the same two skips as in 1.16 and 1.17: `TestClusterDim.test_aot_cluster_dim_below_sm90_errors` and `TestCudaProfiler.test_noop_on_cpu_build`.
- GPU regression baseline against the 1.17 release wheel, same GPUs: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (the released file), unpacked into `agent_space/w117` and imported through `PYTHONPATH`. Both runs: `HSA_ENABLE_SDMA=0 python -m warp.tests -s autodetect --maxjobs 16 --junit-report-xml <xml>`.

| run | result |
|---|---|
| 1.17.0 release wheel | Ran 12802 tests in 774.8 s, FAILED (failures=1, skipped=229): `TestAsync.test_copy_f2s_d2h_SrcPoolOff_DstPoolOff_NoStream_NoGrad_NoGraph_AccessNone`, 249920 of 1000000, the #16355 signature |
| 1.18 at `bf826edc` | **Ran 13763 tests in 652.4 s, FAILED (failures=4, errors=3, skipped=245)** |

  Both runs print the same 27 `Warp CUDA error` lines (14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900). Per test against the 1.17 wheel:
  - 3 tests passed on 1.17 and failed here, all known load intermittents, each OK alone 3 of 3 (`-m unittest <id>`): `TestAsync.test_copy_c2f_h2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_NoGraph_AccessNone` (24.6 %) and `..._s2fi_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_Graph_AccessNone` (24.8 %), the #16355 pool-off copies; `TestUtils.test_radix_sort_pairs_bit_range_to_key_width_cuda_0` (uint64, begin_bit 32).
  - 4 new 1.18 tests fail, all planned Phase 2 work: `TestTexture.test_texture_uint32_storage_round_trip_cuda_{0,1}` ("cuda_array is not available on cuda:0: it has no texture hardware", the C.3 hardware guard) and `TestFuncInline.test_{noinline,forceinline}_honored_in_ptx` ("Compiling for an AMD GPU requires the target device", the C.4 skips).
  - 158 tests that passed on 1.17 are absent: none of them exists in pristine `release-1.18` either (upstream renames and removals: the deprecated `verbose`/`quiet` and legacy hash-grid tests, `TestTileReduce`/`TestTileSharedMemory`/`TestTileStack` reorganized, `example_marching_cubes` replaced by `example_sparse_marching_cubes`), and no CPU twin of them ran on pristine.
  - 22 new tests skip, each for an expected reason: conditional graph nodes (`TestDelaunay.test_flip_graph_capture_cuda_*`, 1.14 ruling), MathDx (6), Clang CUDA (1), the 64 KiB guards (6, including `test_tile_shared_memory_supports_64_kib_allocation_cuda_*`, renamed from 1.17's `test_tile_shared_mem_large`, skipped there too), NVRTC (1), ASan warp-clang (1), and `usd-core`/NLopt missing from the venv (5).
  - Both `test_tile_sort_radix_path_cuda_*` pass in the suite.
- Development wheel (`python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64`, from the source tree): `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 36,972,892 bytes, sha256 `14583db7d92734b75a47a2a4b83a4da80120a5200ccbc7a74b1cca6dbacde32a`, 624 files. METADATA `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`, no NVIDIA CUDA classifier, no `cuda-LICENSE`/`libmathdx-LICENSE`; `warp/bin/warp.so.rocm` = `b'\n10.2.0\n'`; WHEEL `Tag: py3-none-manylinux_2_28_x86_64`; no member path contains the build path. Evidence only, not a release file.
- **Not done here: the nvcc build and `cuda_pp.sh`.** This host has no CUDA toolkit. They go to the coordinator (the mi355 host, nvcc 12.8): `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32` at `bf826edc`, plus `cuda_pp.sh release-1.18 bf826edc`.

### Native and build files touched in this round (for the nvcc check)
By the merge resolutions: `setup.py`, `warp/native/crt.h`, `sort.cu`, `sparse.cu`, `texture.h`, `tile.h`, `tile_fft.h`, `tile_radix_sort.h`, `tile_reduce.h`, `tile_scan.h`, `warp/examples/cpp/02_apic_visualization/CMakeLists.txt` (plus everything the 1.17 port brings, as in every carry). By the commits: `warp/native/api.h`, `warp/_src/build_dll.py` (A.1); `warp/_src/build.py` (A.2); `warp/native/tile.h`, `tile_radix_sort.h`, `warp/_src/codegen.py` (C.1); `warp/native/sort.cu` (B.1); `tile_radix_sort.h` (radix rows); `builtin.h`, `tile.h`, `tile_cholesky.h`, `tile_solve.h` (C.2); `texture.h` (C.3). Changes a CUDA compile can see, all intended to be equivalent:
- `tile_radix_sort.h`: `WP_TILE_RADIX_SORT_GROUP_SIZE` (32) where 1.18 has `WP_TILE_WARP_SIZE` (32 on CUDA); the broadcast `__shfl_sync` gains an explicit width of 32 (the default on CUDA); masks are `WP_TILE_SYNC_MASK`, which is `WP_TILE_LANE_MASK_ALL` on CUDA.
- `tile_reduce.h`, `tile_scan.h`: `WP_TILE_SYNC_MASK` (= `WP_TILE_LANE_MASK_ALL`) where 1.18 passes `WP_TILE_LANE_MASK_ALL`; `WP_TILE_WARP_THREADS` from the 1.17 port.
- `codegen.py`: the generated struct `warp_shuffle_down` takes `wp_tile_lane_mask_bits_t` (`unsigned int` on CUDA) instead of `int`.
- `tile.h` `print()`: `WP_TILE_SHARED_ARRAY(T, smem, L::Size)`, which is `__shared__ T smem[L::Size]` on CUDA.
- `builtin.h:27`: one `#if` split over two lines by clang-format, the same predicate plus the HIP term.
Everything else is behind `__HIP_PLATFORM_AMD__`, `__HIP_DEVICE_COMPILE__` or `WP_ENABLE_HIP`. `cuda_pp.sh` should show exactly these differences in the CUDA preprocessed units.

### Findings for the next rounds (not fixed here)
1. **Upstream debug-mode assertion in the GPU tile radix sort.** `radix_sort_thread_block_core()` asserts `value == num_elements_to_sort` at lane 15 after `value = warp_scan_exclusive(lane_id, buckets[lane_id])` (`tile_radix_sort.h:787`; the same line is in upstream `release-1.17` and `release-1.18`). The exclusive scan at lane 15 leaves out bucket 15, so the assertion holds only when no key has digit 15 in that pass. With `wp.config.mode = "debug"` every GPU radix-path sort traps (`Device-side assertion 'value == num_elements_to_sort' failed`, then `HSA_STATUS_ERROR_EXCEPTION` and error 719): on this head (`agent_space/radix_repro.py cuda:0 debug`) and on the 1.17 release wheel alike, while release mode sorts 20 of 20 correctly on both. This is shared upstream code, not a ROCm defect: no deferral or note in warp-1.14 to 1.17 mentions it, and nothing in the suite reached this path on a GPU before `test_tile_sort_radix_path`. The likely fix is to compare the inclusive sum (`value + buckets[lane_id]`) with the total, but that is not verified on CUDA here, and the plan does not cover it. Needs a decision: fix it in the port as a shared-code commit, which needs a CUDA debug-mode run on the V100, or only leave the two cases out of debug runs. Until then the debug-mode tile run must leave out `test_tile_sort_radix_path_cuda_*` (see "For validators").
2. C.3, Phase 2: `test_texture_uint32_storage_round_trip` needs the port's texture-hardware guard for its `cuda_array` part (planned).
3. C.4, Phase 2: `test_func_inline.py`'s two PTX cases need the skip the plan names, and the `.hsaco` check with `llvm-objdump` (planned).
4. The job venv lacks `usd-core` and `nlopt`; later gfx942 rounds should install them in the job venv, as the plan's validator notes ask.

### Surface accounting
Unchanged (`surface.json` still has 103 `owed` entries). Phase 0 starts several items (`packaging:native-api-header`, `runtime:nvrtc-to-hiprtc`, `feature:segment-offset-validation`, `device:tile-wavefront-width`, `runtime:device-compile-predicate`, `feature:device-textures`), but none has its planned proof yet: those need wave32, Windows, debug-mode or Phase 1/2 runs.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`) so the next round can be dispatched on any platform. Not `ported`: Phase 0 is done on gfx942 apart from the CUDA compile, and Phases 1 to 6 are open. Next:
- the nvcc build and `cuda_pp.sh` at `bf826edc` on the mi355 host;
- a ruling on finding 1 (fix the upstream assertion now, or exclude the case from debug runs);
- Phase 1 (sections A and B) on wave64.

## Lesson for cuda-to-rocm: check that a test reaches the code a wavefront-width fix touches
For `validation.md` (or wherever the skill lists what a wave64 run must cover). A library can choose between two device implementations by size: here a tile sort uses a bitonic network up to 2048 elements and a radix sort above that. The radix sort's warp-group bookkeeping was wrong on 64-wide wavefronts after an upstream merge, and every sort through it returned wrong order on MI300X, yet every existing test that uses the tile sort passed, because none of them sorted more than 1025 elements on the GPU. Before relying on a suite as evidence for a wavefront-width change, find the size or option that selects each implementation and check that some GPU test crosses it; if none does, add one (here: 2049 elements at block sizes 32, 64 and 256), and show it failing without the fix.

## Debug-mode tile radix sort on NVIDIA (2026-12-17, coordinator, one V100)

Finding 1 of porting session 1, checked on upstream's own build: the `warp_lang-1.18.0+cu12` wheel from NVIDIA's v1.18.0 GitHub release, Tesla V100-SXM2-32GB, driver 575.57.08, CUDA 12.9, one short `srun`. One `wp.tile_sort` of int32 keys at `block_dim=64`, each case in its own process (script below):

| mode | keys | key range | result |
|---|---|---|---|
| release | 2049 (radix path) | full int32 | sorted |
| debug | 1025 (bitonic path) | full int32 | sorted |
| debug | 2049 (radix path) | full int32 | **CUDA error 710, device-side assert triggered** |
| debug | 2049 (radix path) | 0 to 7, so no digit 15 | sorted |

This is the pattern finding 1 predicts: the assertion compares the exclusive scan at lane 15 with the total, so it fails as soon as a key has digit 15. It is an upstream defect that NVIDIA GPUs show as well, not a porting error and not a ROCm defect. The assertion itself is wrong; the sort is correct.

Plan for Phase 2: correct the assertion in the fork as its own shared-code commit (no `[ROCm]` prefix), keep the debug-mode cases of `test_tile_sort_radix_path` enabled, and prove it in debug mode on gfx942 and, by the coordinator, on the V100 with the fork's own CUDA build. Nothing is sent to NVIDIA.

```python
import sys
import numpy as np, warp as wp
mode, dev, n, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
wp.config.mode = mode
wp.init()
N = wp.constant(n)
@wp.kernel
def k(a: wp.array(dtype=int), v: wp.array(dtype=int)):
    keys = wp.tile_load(a, shape=N, offset=0)
    vals = wp.tile_load(v, shape=N, offset=0)
    wp.tile_sort(keys, vals)
    wp.tile_store(a, keys, offset=0)
    wp.tile_store(v, vals, offset=0)
src = np.random.default_rng(1).integers(0, hi, n).astype(np.int32)
a = wp.array(src, dtype=int, device=dev); v = wp.array(np.arange(n, dtype=np.int32), dtype=int, device=dev)
wp.launch_tiled(k, dim=1, inputs=[a, v], block_dim=64, device=dev)
wp.synchronize()
print("RESULT", wp.__version__, mode, "n", n, "max key", hi - 1, "sorted:", bool((a.numpy() == np.sort(src)).all()), flush=True)
```

## Ruling: Q1 (gfx1250 hold)

jeff, 2026-12-17: "(a) keep the hold for now on gfx1250". The 1.18 release waits for one run on the MI450 host at the final head, in default and strict mode. If the host is still down when everything else is finished, the choice goes back to jeff with the other results. Porting, review and the other validations do not wait.

## CUDA compile check (mi355), bf826edc

2026-12-17, requested by jeff Daily: Phase 0's "nvcc build and `cuda_pp.sh`" line, which the gfx942 porter could not run (no CUDA toolkit there). Method as warp-1.17's "CUDA compile check (mi355)" sections. Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), NVRTC 12.8.93, g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `bf826edc` builds with nvcc, and every one of the 14 `.cu` files preprocesses and compiles at every Phase 0 commit. Against pristine `release-1.18`, the CUDA preprocessed units differ only by the carried 1.17 port (in 1.18's spelling), the explicit width 32 on the radix sort's broadcast `__shfl_sync`, and `__LINE__` values. One listed item is not a pure no-op on CUDA: the `codegen.py` mask-type change makes the CUDA struct `tile_reduce` call Warp's generated per-field `warp_shuffle_down` again, as upstream 1.17 did, where pristine 1.18 calls the generic byte-wise template (below). The two give the same values for every field the generated function shuffles. Nothing here blocks the next round, but the CUDA GPU check of this line should include the struct `tile_reduce` tests.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp118`, push URL set to `DISABLED`, local `release-1.18` (`f2eaed82`), `release-1.17` (`f4c57f26`), `release/1.18.0.amd0` (`bf826edc`, the tip) and `release/1.17.0.amd0` (`01543347`) fetched, detached at `bf826edc0298f534e0c3b4a50ce079ac711f7667`, `git lfs install --local --skip-repo`, `git lfs pull` (git-lfs 3.4.1), LFS `pre-push` removed. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the MOAT root, under `utils/timeit.sh warp-1.18 compile -- bash -c "cd agent_space/warp118 && ..."`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 41 s. `warp.so` 264,046,064 bytes, `warp-clang.so` 69,063,608 bytes. Gencodes sm_52 through sm_90, sm_100, sm_120, plus compute_75 and compute_120 PTX. 1.18's nvcc and g++ lines now carry `-DWP_BUILD_DLL`; host `.cpp` units (including 1.18's new `cpu_block_runtime.cpp` and `cpu_fiber.cpp`) compile with `-Werror`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else.

### 2. Preprocessed units (`cuda_pp.sh`)
warp-1.14's `cuda_pp.sh` and `pp_cmp.sh` (`notes.md` "Scripts from this session" and `notes-session20-scripts.md`) and warp-1.17's `delta_cmp.sh`, sm_90, no libmathdx. Run at `release-1.18`, every Phase 0 commit, `release-1.17` and `01543347`: each time all 14 `.cu` files preprocess (28 units) and 13 objects compile (`apic.cu` is included by `warp.cu`). Because 1.18's build adds `-DWP_BUILD_DLL` to the nvcc line, `release-1.18` and `bf826edc` were also run with a copy of `cuda_pp.sh` that adds that one flag: all 28 units identical to the run without it at both revisions (on Linux the define only selects `WP_API` under `_WIN32`).

`__LINE__` values appear in three forms in 1.18 (`, N)`, `unsigned(N)` and, new in 1.18's CPU tile allocators, `(unsigned int)N`); `delta_cmp.sh -L` and the new `ndiff.sh` and `delta_resid.sh` below normalize all three.

| step | result |
|---|---|
| `release-1.18` -> `9fbdcce4` (`merge -s ours`) | 28 identical |
| `9fbdcce4` -> `79e4ef8a` (1.17 port merge) | 28 differ, see the carried-delta check |
| `79e4ef8a` -> `a91417fb` (A.1) | 28 identical (the `api.h` HIP term and `hip_opts` reach no CUDA unit) |
| `a91417fb` -> `ecfc7cd6` (A.2) | 28 identical (Python only) |
| `ecfc7cd6` -> `22994197` (C.1 macros) | 14 host units identical after `__LINE__` normalization (only `tile.h`/`tile_radix_sort.h` `(unsigned int)N` values move); the 14 device units differ in the same 12 lines each: the merge's unresolved `WP_TILE_SYNC_MASK` in `__ballot_sync`, `__shfl_up_sync`, `warp_scan_inclusive` and the radix broadcast becomes `0xffffffffu` (`WP_TILE_LANE_MASK_ALL`) |
| `22994197` -> `4927166f` (B.1) | 26 identical, `sort`'s two `__LINE__`-only (+29 from `sort.cu:586`; the 29 added lines are HIP-only) |
| `4927166f` -> `c89a7981` (radix rows) | 28 identical (the 32-thread group constants equal the CUDA values) |
| `c89a7981` -> `bd7c20c8` (C.2) | 14 device units identical; each host unit differs in one `builtin.h` `unsigned(N)` value (2082 -> 2083, the split `#if`) |
| `bd7c20c8` -> `bf826edc` (C.3) | 14 device units identical; each host unit differs in one `texture.h` `unsigned(N)` value (1135 -> 1140) |

- **Carried-delta check.** `delta_cmp.sh -L pp_release-1.18 pp_bf826edc pp_release-1.17 pp_01543347`: all 28 units DIFFERENT (for example `mesh.cpp1.i` 163 diff lines against 271, `mesh.cpp4.i` 47 against 48), as expected, because 1.18 upstream made part of the 1.17 port's CUDA-visible changes itself. `delta_resid.sh` splits the residual per unit into lines only the 1.18 delta has (`118+`) and lines only the 1.17 delta has (`117+`). **`118+`, across all 28 units, is 106 lines of exactly two kinds:**
  - 14 device units x 1 pair: `__shfl_sync(0xffffffffu, inclusive_scan - f, warp_id)` -> `(..., warp_id, 32)`, the radix sort broadcast with the explicit width 32 that the round's list names (the CUDA default).
  - 13 host units x 6 lines: the port's six `warp.h` declarations (`wp_cuda_device_get_arch_name`, `wp_cuda_device_is_texture_hardware_supported`, `wp_hip_runtime_version`, `wp_is_hip_enabled`, `wp_hip_compile_program`, `wp_hip_set_alloc_cache_enabled`), carried from 1.17 but spelled `__attribute__((visibility("default")))` because 1.18's `WP_API` macro has that spelling (pristine 1.17 units contain only the spaced form, 305 times in `mesh.cpp4.i`; pristine 1.18 only the tight form, 308 times). `apic.cpp4.i` has none of them in either line.
  - `117+` (the 1.17 port's lines that 1.18's delta lacks) is all port text that 1.18 upstream now spells its own way in the unit: `tile_mask_t` and its typedef (retired in favor of 1.18's `wp_tile_lane_mask_bits_t`), `0xFFFFFFFF` masks (1.18 has `0xffffffffu`), `lane == 32 - 1`, the spaced `visibility` attribute, the old `texture.h` vector-sampler lines (1.18's CUDA lines kept byte for byte). Checked mechanically: the `117+` added lines that do not occur anywhere in `bf826edc`'s normalized unit are 40 distinct lines, all of these kinds (`tile_mask_t` signatures and typedef, `0xFFFFFFFF` shuffles and ballots, the spaced `visibility` declarations, three `texture.h` `tex1D/2D/3D<float4>` lines in the port's 1.17 formatting).
  - So everything else on the round's list is invisible to the CUDA preprocessor, as intended: `WP_TILE_RADIX_SORT_GROUP_SIZE` = 32, `WP_TILE_SYNC_MASK` = `WP_TILE_LANE_MASK_ALL` in `tile_reduce.h`/`tile_scan.h`, `tile.h` `print()`'s `WP_TILE_SHARED_ARRAY`, and the `builtin.h:27` line split all produce the same tokens as pristine 1.18.
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

### 3. `codegen.py` struct `warp_shuffle_down`: a different CUDA overload, not a no-op
`codegen.py` never reaches a `.cu` unit, so I checked it with NVRTC. 1.18 changed the generic `template <typename T> T warp_shuffle_down(T, int offset, wp_tile_lane_mask_bits_t mask)` (and `warp_reduce`'s `mask`) to `wp_tile_lane_mask_bits_t` but left the generated struct overload at `int mask`. On CUDA, `wp::warp_reduce` therefore passes an `unsigned int` mask, which is an exact match for the template and a conversion for the generated function, so **pristine 1.18 calls the generic byte-wise template for Warp structs**. In pristine 1.17 both candidates took `int` (equal conversions), so the non-template generated function won. The port's `wp_tile_lane_mask_bits_t` (needed on HIP, where the mask is 64-bit and an `int` would truncate it) makes the generated function an exact match again, so **the port calls the generated per-field function, as 1.17 did.**

Probe (`agent_space/probe`): `gen.py` (below), run with the port tree's Warp, prints Warp's own `cuda_module_header` and `codegen_struct(S, device="cuda", include_tile_helpers=True)` for a struct of two `float16`, plus a kernel calling `wp::warp_reduce(v, PickFirst(), WP_TILE_LANE_MASK_ALL)`. The pristine source is that output with the two `codegen.py` hunks undone (`int mask`, and the `__HIP_DEVICE_COMPILE__` cluster-dims branch removed); `codegen.py` differs between the trees in exactly those two hunks. The 1.17 source is the pristine one with the mask literal `0xffffffffu`. Each was compiled against its own tree's `warp/native` with libnvrtc 12.8 and Warp's release options (`nvrtc_ptx.py`, below), sm_90, all without errors:

| source / headers | `-G` PTX: which overload `warp_reduce` calls | release PTX `shfl.sync.down` |
|---|---|---|
| pristine 1.18 | `wp::warp_shuffle_down<S>(S, int, unsigned)` (generic template); generated `(S, int, int)` emitted but uncalled | 5 (one word per step) |
| port `bf826edc` | generated `warp_shuffle_down(S, int, unsigned)` | 10 (two fields per step) |
| pristine 1.17 | generated `warp_shuffle_down(S, int, int)` | 10 |

Effect: for every field type the generated function shuffles (values, nested structs, `array`/`indexedarray`/`fabricarray`/`indexedfabricarray` descriptors) both paths move the same bytes from lane + offset. A `fixedarray` field takes the generated function's `else` branch (`ret.x = val.x`, not shuffled), so under the port such a field keeps the reducing lane's own value, as in 1.17, where pristine 1.18 shuffles its bytes. Padding and performance (one shuffle per field rather than per word) also differ. Not run on an NVIDIA GPU here. For whoever plans the CUDA GPU check of this line: include `test_tile_reduce.py`'s struct cases. Whether to match pristine 1.18 on CUDA (for example by keeping `int` on non-HIP builds) is a call for the next porter round or the reviewer; nothing in this check shows a wrong result.

### Scripts
`cuda_pp.sh` and `pp_cmp.sh` are warp-1.14's, verbatim. `cuda_pp_dll.sh` is `cuda_pp.sh` with `-DWP_BUILD_DLL` added after `-DWP_ENABLE_CUDA=1`. `delta_cmp.sh` is warp-1.17's, with its `__LINE__` pattern extended to `(unsigned\(|\(unsigned int\))?`. New:

`agent_space/scripts/ndiff.sh`:
```
#!/bin/bash
# diff of two preprocessed units, build paths and __LINE__ values (incl. unsigned(N)) normalized. Usage: ndiff.sh <a> <b>
norm() { sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g; s#("tree/warp/native/[a-z_]+\.(cu|h)", (unsigned\(|\(unsigned int\))?)[0-9]+#\1L#g' "$1"; }
diff <(norm "$1") <(norm "$2")
```

`agent_space/scripts/delta_resid.sh`:
```
#!/bin/bash
# For one unit name $5, print the diff lines of A1 -> B1 that A2 -> B2 lacks ("118+") and the reverse ("117+"),
# build paths and __LINE__ values normalized. Usage: delta_resid.sh <A1> <B1> <A2> <B2> <unit>
norm() { sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g; s#("tree/warp/native/[a-z_]+\.(cu|h)", (unsigned\(|\(unsigned int\))?)[0-9]+#\1L#g' "$1"; }
d() { diff <(norm "$1") <(norm "$2") | grep '^[<>]' | sort; }
comm -23 <(d "$1/$5" "$2/$5") <(d "$3/$5" "$4/$5") | sed 's/^/118+ /'
comm -13 <(d "$1/$5" "$2/$5") <(d "$3/$5" "$4/$5") | sed 's/^/117+ /'
```

`agent_space/probe/gen.py` (run as `PYTHONPATH=<tree> python gen.py > port.cu`, then the Warp init banner lines before `#define WP_TILE_BLOCK_DIM` deleted):
```python
import warp as wp
from warp._src import codegen

@wp.struct
class S:
    a: wp.float16
    b: wp.float16

print(codegen.cuda_module_header.format(block_dim=32))
print(codegen.codegen_struct(S, device="cuda", include_tile_helpers=True))
name = S.native_name
print(f"""
struct PickFirst {{ CUDA_CALLABLE {name} operator()({name} x, {name} y) const {{ return x; }} }};
extern "C" __global__ void probe({name}* out)
{{
    {name} v = out[threadIdx.x];
    out[threadIdx.x] = wp::warp_reduce(v, PickFirst(), WP_TILE_LANE_MASK_ALL);
}}
""")
```

`agent_space/scripts/nvrtc_ptx.py` (`python3 -I nvrtc_ptx.py <src.cu> <tree>/warp/native <out.ptx> [-G]`):
```python
import ctypes, sys
src, inc, out = sys.argv[1:4]
nv = ctypes.CDLL("/usr/local/cuda/lib64/libnvrtc.so.12")
prog = ctypes.c_void_p()
assert nv.nvrtcCreateProgram(ctypes.byref(prog), open(src, "rb").read(), src.encode(), 0, None, None) == 0
opts = ["--gpu-architecture=sm_90", f"--include-path={inc}", "--std=c++17", "--define-macro=WP_ENABLE_MATHDX=0",
        "--device-as-default-execution-space", "--extra-device-vectorization", "--restrict", "--diag-suppress=177,550"]
opts += ["--define-macro=_DEBUG", "--device-debug"] if "-G" in sys.argv[4:] else ["--define-macro=NDEBUG"]
arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
rc = nv.nvrtcCompileProgram(prog, len(opts), arr)
n = ctypes.c_size_t(); nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n)); log = ctypes.create_string_buffer(n.value); nv.nvrtcGetProgramLog(prog, log)
sys.stderr.write(log.value.decode())
if rc: sys.exit(f"nvrtc rc={rc}")
nv.nvrtcGetPTXSize(prog, ctypes.byref(n)); ptx = ctypes.create_string_buffer(n.value); nv.nvrtcGetPTX(prog, ptx)
open(out, "w").write(ptx.value.decode())
```

Phase 0's "nvcc build and `cuda_pp.sh`" at `bf826edc`: done.

## CUDA compile check (mi355), 5c5d62d4

2026-12-17, requested by jeff Daily: "CUDA compile check (mi355), bf826edc" repeated at `5c5d62d4968359e7a71b85bae4b548fbc4bb25f1` after porting session 3 changed `tile_radix_sort.h` (`e0c01aea`, the debug assertion) and `codegen.py` (`da0e84b2`, the generated struct `warp_shuffle_down` back to `int mask`). Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), NVRTC 12.8, g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break, and the struct `tile_reduce` overload now matches pristine 1.18.** The fork builds with nvcc; all 14 `.cu` files preprocess and compile at every commit `bf826edc..5c5d62d4`. Against `bf826edc` the CUDA units change only by `__LINE__` values after `tile_radix_sort.h:786` (host units) and one whitespace-only line (device units, below). NVRTC: the port now calls `wp::warp_shuffle_down<S>(S, int, unsigned)`, the generic template, as pristine 1.18 does, and the probe kernel's PTX is the same as pristine 1.18's.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp118`, push URL set to `DISABLED`, local `release-1.18` (`f2eaed82`) and `release/1.18.0.amd0` (`5c5d62d4`, the tip) fetched, detached at `5c5d62d4`, `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `bf826edc..5c5d62d4` is `5a89b827` (test only), `da0e84b2` (`codegen.py` and a test), `e0c01aea` (`tile_radix_sort.h` +2/-1), `721cdc71` and `5c5d62d4` (tests only). Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the MOAT root, under `utils/timeit.sh warp-1.18 compile -- bash -c "cd agent_space/warp118 && ..."`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 50 s. `warp.so` 264,046,064 bytes and `warp-clang.so` 69,063,608 bytes, both the same as at `bf826edc`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else.

### 2. Preprocessed units (`cuda_pp.sh`)
Same scripts as the `bf826edc` section (`cuda_pp.sh`, `pp_cmp.sh`, `ndiff.sh`, and `delta_cmp.sh` with its `__LINE__` pattern extended to `(unsigned\(|\(unsigned int\))?`), sm_90, no libmathdx. Run at `release-1.18`, `bf826edc`, `5a89b827`, `da0e84b2`, `e0c01aea` and `5c5d62d4`: each time all 14 `.cu` files preprocess (28 units) and 13 objects compile.

| step | result |
|---|---|
| `bf826edc` -> `5a89b827` | 28 identical |
| `5a89b827` -> `da0e84b2` | 28 identical (`codegen.py` reaches no `.cu` unit) |
| `da0e84b2` -> `e0c01aea` | 28 differ, see below |
| `e0c01aea` -> `5c5d62d4` | 28 identical |

- **Host units (14):** after build-path normalization the only changed lines are 4 `tile_radix_sort.h` `(unsigned int)N` values per unit, each +1: 1068 -> 1069, 1130 -> 1131, 1254 -> 1255, 1298 -> 1299 (the CPU allocators' `_wp_assert` lines, all after the comment added before line 786). `ndiff.sh`: 0 lines.
- **Device units (14):** 1 changed line each, and it is whitespace. These units are compiled with `-DNDEBUG`, so `crt.h` turns the changed `assert(...)` into `((void)0)`; nvcc's preprocessor keeps the statement's `;` at its source column, and the longer assertion expression moves it right (`mesh.cpp1.i` line 69266, 52 -> 71 leading spaces). `diff -w` after normalization: 0 lines in all 28 units. So the requested expectation (only `__LINE__` shifts) holds up to that whitespace.
- **Against pristine `release-1.18`:** `delta_cmp.sh -L pp_release-1.18 pp_bf826edc pp_release-1.18 pp_5c5d62d4`: 14 host units SAME; 14 device units DIFFERENT by exactly the whitespace line above (for example `apic.cpp1.i` 145 vs 147 diff lines). With whitespace runs collapsed and `diff -w`, all 28 deltas from `release-1.18` are the same at `bf826edc` and `5c5d62d4`. The carried-delta result of the `bf826edc` section therefore still holds unchanged.
- The release CUDA build does not compile the new assertion's expression (`NDEBUG`). The debug-mode tile radix sort on NVIDIA is the coordinator's V100 run (section "Debug-mode tile radix sort on NVIDIA"), not this check.

### 3. NVRTC: the struct `warp_shuffle_down` overload
Same probe as the `bf826edc` section, step 3: `gen.py` run with the `5c5d62d4` tree's Warp (`warp.__file__` confirmed in `agent_space/warp118`), output from `#define WP_TILE_BLOCK_DIM` on saved as `port.cu`. `codegen.py` now differs from `release-1.18` only in the `__HIP_DEVICE_COMPILE__` cluster-dims branch of `cuda_module_header`, so `pristine.cu` is `port.cu` with that branch removed (3 lines) and nothing else. For comparison `bf826edc.cu` is `port.cu` with the generated function's `int mask` changed back to `wp_tile_lane_mask_bits_t mask`. Each compiled against its own tree's `warp/native` (the archived `5c5d62d4`, `release-1.18` and `bf826edc` trees) with `nvrtc_ptx.py`, sm_90, release and `-G`, all six without errors:

| source / headers | `-G` PTX: which overload `warp_reduce` calls | release PTX `shfl.sync.down` |
|---|---|---|
| pristine 1.18 | `wp::warp_shuffle_down<S>(S, int, unsigned)` (generic template); generated `(S, int, int)` emitted but uncalled | 5 |
| port `5c5d62d4` | `wp::warp_shuffle_down<S>(S, int, unsigned)` (generic template); generated `(S, int, int)` emitted but uncalled | 5 |
| port `bf826edc` (for comparison) | generated `warp_shuffle_down(S, int, unsigned)` | 10 |

With the `_INTERNAL_<file hash>` prefixes normalized, the `probe` entry of the release PTX is identical between pristine 1.18 and `5c5d62d4`, and the `-G` entry differs only in `.loc`/debug lines (the 3 extra header lines). The rest of the release module differs only by two `.global` declarations from the carried port's headers (`bvh_query_thread_block_t::stack_reserve`, `mesh_query_aabb_thread_block_t::stack_reserve`). So the `bf826edc` section's "different CUDA overload" finding is resolved: on CUDA, struct `tile_reduce` now takes the same path as pristine 1.18.

Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

## CUDA compile check (mi355), 5daf7903

2026-12-17, requested by jeff Daily: "CUDA compile check (mi355), 5c5d62d4" repeated at `5daf7903c2ecfa319e349e8b5621bd6adfda0ca2` after porting session 5 changed `warp/native/bvh.h` (`5daf7903`, 1.17's BVH loop behind `__HIP_DEVICE_COMPILE__`). Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), NVRTC 12.8, g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break, and `5daf7903` is invisible to nvcc's release preprocessor.** The fork builds with nvcc; all 14 `.cu` files preprocess and compile at `5c5d62d4`, `5daf7903` and `release-1.18`. After build-path normalization all 28 units at `5daf7903` are identical to `5c5d62d4`'s, not even `__LINE__` values move, because `bvh.h` has no `assert` or `__LINE__` use, so the expected shifts after `bvh.h:587` never reach a unit. In NVRTC with `-G` the only change is the `bvh.h` line numbers in debug info.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp118`, push URL set to `DISABLED`, local `release-1.18` (`f2eaed82`) and `release/1.18.0.amd0` (`5daf7903`, the tip) fetched, detached at `5daf7903`, `git lfs install --local --skip-repo`, `git lfs pull` (git-lfs 3.4.1), LFS `pre-push` removed. `5c5d62d4..5daf7903` is `5daf7903` alone (`warp/native/bvh.h` +67/-0). Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the MOAT root, under `utils/timeit.sh warp-1.18 compile -- bash -c "cd agent_space/warp118 && ..."`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 41 s. `warp.so` 264,046,064 bytes and `warp-clang.so` 69,063,608 bytes, both the same as at `bf826edc` and `5c5d62d4`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else.

### 2. Preprocessed units (`cuda_pp.sh`)
Same scripts as the `bf826edc` and `5c5d62d4` sections (`cuda_pp.sh`, `pp_cmp.sh`, `ndiff.sh`, `delta_cmp.sh`), sm_90, no libmathdx, run at `5c5d62d4`, `5daf7903` and `release-1.18`: each time all 14 `.cu` files preprocess (28 units) and 13 objects compile (`apic.cu` is included by `warp.cu`).

| comparison | result |
|---|---|
| `5c5d62d4` -> `5daf7903`, `pp_cmp.sh` | 28 IDENTICAL (build paths normalized only; no `__LINE__` normalization needed) |
| same, `ndiff.sh` / plain `diff` after path normalization | 0 lines in all 28 units |
| this job's `pp_5c5d62d4` against the `5c5d62d4` section's | 28 IDENTICAL (the baseline reproduces) |
| `delta_cmp.sh -L pp_release-1.18 pp_5c5d62d4 pp_release-1.18 pp_5daf7903` | 28 SAME: the delta from pristine 1.18 is unchanged, so the `5c5d62d4` section's carried-delta result still holds |

- Every unit contains `bvh_query_next_impl` (7 lines each), so the units do compile the function the commit edits, and what they see is the `#else` branch, upstream's flat loop.
- `bvh.h` contains no `assert` and no `__LINE__`, which is why nothing shifts. Text check: removing `bvh.h` lines 588-653 (`#if defined(__HIP_DEVICE_COMPILE__)` through `#else`) and line 715 (`#endif`) from the `5daf7903` file gives exactly `git show 5c5d62d4:warp/native/bvh.h`.

### 3. NVRTC: a per-thread BVH query kernel
The NVRTC path compiles `bvh.h` from Warp's own sources, not from the `.cu` units, so it was checked too. `agent_space/probe/gen_bvh.py` (below), run with the `5daf7903` tree's Warp, prints Warp's `cuda_module_header` and a kernel with a per-thread AABB query (`bvh_query_aabb` + `bvh_query_next`) and a ray query (`bvh_query_ray` + `bvh_query_ray_next`). That `bvh.cu` was compiled with `nvrtc_ptx.py` (the `bf826edc` section's script), sm_90, release and `-G`, against the `warp/native` of each archived tree (`5c5d62d4`, `5daf7903`, `release-1.18`). All six compiled without errors or log output.

| comparison (`_INTERNAL_<hash>` normalized) | release PTX | `-G` PTX |
|---|---|---|
| `5c5d62d4` -> `5daf7903` | identical (425 lines) | 71 `.loc 13` lines (file 13 is `bvh.h`), each moved +66 (65, inside the function) or +67 (6, after it), all at `bvh.h` lines > 587; 28 `.b8` bytes of `.debug_info` (line attributes); `.file` paths and one path string, which differ only because the trees sit in different directories. Nothing else |
| `release-1.18` -> `5daf7903` | 2 lines: the `bvh_query_thread_block_t::stack_reserve` and `mesh_query_aabb_thread_block_t::stack_reserve` `.global` declarations from the carried port, as in the `5c5d62d4` section | not compared further |

Not done: `cuobjdump -sass` (this CUDA 12.8 install has no `nvdisasm`, as before).

### Scripts
`agent_space/probe/gen_bvh.py` (run as `python -I -c "import sys; sys.path.insert(0, '<tree>'); exec(open('gen_bvh.py').read())" > bvh.cu`):
```python
from warp._src import codegen

print(codegen.cuda_module_header.format(block_dim=32))
print("""
extern "C" __global__ void probe(uint64_t id, wp::vec3* lo, wp::vec3* hi, wp::vec3* dir, int* out)
{
    int t = threadIdx.x;
    int i = 0, s = 0;
    wp::bvh_query_t q = wp::bvh_query_aabb(id, lo[t], hi[t], -1);
    while (wp::bvh_query_next(q, i, FLT_MAX)) s += i;
    wp::bvh_query_t r = wp::bvh_query_ray(id, lo[t], dir[t], -1);
    while (wp::bvh_query_ray_next(r, i, 10.0f)) s += 3 * i;
    out[t] = s;
}
""")
```

Session 5's "nvcc build and `cuda_pp.sh` at `5c5d62d4` and `5daf7903`" item: done. For the deferral `warp-bvh-flat-loop-slower-on-gfx942`, the nvcc check is no longer owed; the gfx1100 proof still is.

## CUDA compile check (mi355), 67342f9f

2026-12-21, requested by jeff Daily: "CUDA compile check (mi355), 5daf7903" repeated at `67342f9f0173b0b19c797c33ee9ddfc4485e5088` after porting session 7 changed shared code in `warp/native/sort.cu` (`67342f9f`, "Copy back only the segments after a segmented sort"), plus the new copy-back kernel compiled alone for sm_70 and sm_90. Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break and no new warning.** The fork at `67342f9f` builds with nvcc with exactly the diagnostics `5daf7903` gave. All 14 `.cu` files preprocess and compile; 26 of the 28 units are identical to `5daf7903`'s, and the two `sort` units differ only by the commit's own lines plus three `__LINE__` shifts. `sort.cu` alone for sm_70 and sm_90 (release, release with host `-Wall -Wextra` and ptxas spill/local-memory/double warnings, and `-G`) gives byte-identical diagnostics at `5daf7903` and `67342f9f` (after build paths are normalized). None of them comes from `sort.cu` or the new kernel, and both kernel instantiations use no stack, local memory or spills on any target.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp118`, push URL set to `DISABLED`, local `release-1.18` (`f2eaed82`) and `release/1.18.0.amd0` (`67342f9f`, the tip) fetched, detached at `67342f9f`, `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `5daf7903..67342f9f` is `67342f9f` alone (`warp/native/sort.cu` +70/-10). Integrity: `git status --porcelain --untracked-files=no` empty after every step and at the end.

### 1. nvcc build
From the MOAT root, under `utils/timeit.sh warp-1.18 compile -- bash -c "cd agent_space/warp118 && ..."`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 65 s. `warp.so` 264,386,032 bytes (+339,968 against `5daf7903`, the new kernel's two instantiations in 11 cubins and 2 PTX images), `warp-clang.so` 69,063,608 bytes (unchanged). Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else; the same set, counted the same way, as the `5daf7903` job's `build.log`. `cuobjdump -res-usage` on the build's `sort.cu.warp.o`: `segmented_sort_copy_back_kernel<int, ...>` and `<float, ...>` in all 11 cubins (sm_52 through sm_120, 22 functions), 30 to 38 registers, `STACK:0 SHARED:0 LOCAL:0` in every one; 4 `.entry` in the compute_75 and compute_120 PTX.

### 2. `sort.cu` alone, sm_70 and sm_90
`agent_space/scripts/sort_cc.sh` (below) archives `warp/native` of each revision and compiles `sort.cu` with the build's nvcc line reduced to one `-gencode` (sm_70 or sm_90), in three variants: `release` (the build's flags, `-O3 -DNDEBUG`), `strict` (the same plus `-Xcompiler -Wall,-Wextra -Xptxas -warn-spills,-warn-lmem-usage,-warn-double-usage`) and `G` (`-G -g -O0 -D_DEBUG`). Run at `5daf7903` and `67342f9f`; all 12 compiles produced an object.

| variant | sm_70 stderr | sm_90 stderr | `5daf7903` -> `67342f9f` (build paths normalized) |
|---|---|---|---|
| release | 1 line (the pre-_75 deprecation warning) | empty | identical |
| strict | 4,663 lines | 4,660 lines | identical, byte for byte, not only after `__LINE__` normalization |
| G | 1 line (the same deprecation warning) | empty | identical |

- The strict output is pre-existing header noise from both revisions (g++ `-Wunused-parameter` in `builtin.h`/`array.h` and the like, ptxas spill and local-memory warnings, all in `cub::` kernels: 22 spill and 21 local-memory on sm_70, 20 and 20 on sm_90); none names `sort.cu` or `segmented_sort_copy_back`.
- `cuobjdump -res-usage`: at `67342f9f` both instantiations are in every sm_70 and sm_90 object (release and `-G`), none at `5daf7903`. Release: 32 registers, `STACK:0 SHARED:0 LOCAL:0`, on both targets.

### 3. Preprocessed units (`cuda_pp.sh`)
Same scripts as the earlier sections (`cuda_pp.sh`, `pp_cmp.sh`, `ndiff.sh`), sm_90, no libmathdx, run at `5daf7903` and `67342f9f`: each time all 14 `.cu` files preprocess (28 units) and 13 objects compile.

| comparison | result |
|---|---|
| this job's `pp_5daf7903` against the `5daf7903` section's | 28 IDENTICAL (the baseline reproduces) |
| `5daf7903` -> `67342f9f`, `pp_cmp.sh` | 26 IDENTICAL; `sort.cpp1.i` and `sort.cpp4.i` DIFF |
| `sort` units, `ndiff.sh` (paths and `__LINE__` normalized) | 8 lines removed, 61 added in each unit: the two `wp_memcpy_d2d` copy-back pairs replaced by `segmented_sort_copy_back(...)` calls, and the new kernel and host function, nothing else |
| `sort` units, paths normalized only | 3 more changed lines each, `__LINE__` values only: 663 -> 731, 705 -> 773, 763 -> 827, after the inserted lines (the new `check_cuda` is at 714) |

The CUDA units therefore see the commit exactly as written and nothing besides it; the `5daf7903` section's carried-delta result against pristine 1.18 holds for every unit but `sort`, whose only further change is this commit.

Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before), and no NVIDIA GPU run of the new kernel.

### Scripts
`agent_space/scripts/sort_cc.sh` (`sort_cc.sh <repo> <rev> <out>`):
```
#!/bin/bash
# Compile warp/native/sort.cu of revision $2 of repository $1 alone for sm_70 and sm_90 with the build's nvcc flags,
# in three variants: release (build flags), strict (+ host -Wall -Wextra, ptxas spill/lmem/double warnings) and -G.
# Writes <out>/<rev>/<arch>.<variant>.{o,err}. Usage: sort_cc.sh <repo> <rev> <out>
repo=$1; rev=$2; out=$3/$2
mkdir -p "$out/tree"
git -C "$repo" archive "$rev" warp/native | tar -x -C "$out/tree"
inc="$out/tree/warp/native"
base=(--std=c++17 --compiler-options -fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden,-D_GLIBCXX_USE_CXX11_ABI=0
      -DWP_BUILD_DLL -t0 --extended-lambda -diag-suppress=221 -DWP_ENABLE_CUDA=1 -I"$inc" -DWP_ENABLE_MATHDX=0)
for a in 70 90; do
  g=-gencode=arch=compute_$a,code=sm_$a
  /usr/local/cuda/bin/nvcc "${base[@]}" -O3 -DNDEBUG $g -o "$out/sm_$a.release.o" -c "$inc/sort.cu" 2> "$out/sm_$a.release.err" &
  /usr/local/cuda/bin/nvcc "${base[@]}" -O3 -DNDEBUG $g -Xcompiler -Wall,-Wextra -Xptxas -warn-spills,-warn-lmem-usage,-warn-double-usage \
    -o "$out/sm_$a.strict.o" -c "$inc/sort.cu" 2> "$out/sm_$a.strict.err" &
  /usr/local/cuda/bin/nvcc "${base[@]}" -G -g -O0 -D_DEBUG $g -o "$out/sm_$a.G.o" -c "$inc/sort.cu" 2> "$out/sm_$a.G.err" &
done
wait
for f in "$out"/*.err; do echo "$(basename "$f") $(wc -l < "$f") lines, rc-object $( [ -s "${f%.err}.o" ] && echo present || echo MISSING)"; done
```
Comparison: `diff` of the two revisions' `.err` files after `sed -E 's#[^ ]*sortcc/[0-9a-f]+/tree/##g; s#tmpxft_[0-9a-f_]+#tmpxft#g'`.

Session 7's shared-code change to `sort.cu`: CUDA compile check done at `67342f9f`.

## Porting session 2 (2026-12-17, linux-gfx942 MI300X, porter): Phase 1 on wave64

Requested by jeff: Phase 1 of `plan.md` (sections A and B) with the plan's wave64 proof, cache on and off; the Windows items (A.3, the Windows halves of A.1 and A.7) checked by reading only, for Phase 4; finding 1's assertion left alone and `test_tile_sort_radix_path_cuda_*` kept out of debug runs (no debug run was needed this round); `usd-core` and `nlopt` installed in the job venv. Two MI300X (`gfx942:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept; `amd-smi process -g 0 1` empty before and after. Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <seconds> <python args>`, the source tree first on `PYTHONPATH`). Lock taken with `set-state warp-1.18 linux-gfx942 porting`.

### Environment
- New job directory, so the session 1 setup was repeated: ROCm 10.2.0 into the job venv (the session 1 pip command: `--ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" ruff==0.15.20 clang-format==22.1.5`; `python -m rocm_sdk version` 10.2.0); fork clone as in session 1 (`GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 ...`, local `release-1.17`, `release-1.18`, `release/1.17.0.amd0`, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.18`).
- `usd-core` 26.11 and `nlopt` 2.11.0 installed with pip into the job venv. **nlopt pulls numpy 2.4.6, which breaks the image's scipy 1.10.1** (needs numpy < 1.27), so `numpy==1.26.4` was installed again afterwards. pip then warns that nlopt wants numpy >= 2, but nlopt 2.11.0 works on numpy 1.26.4 (an `LD_MMA` minimization of `x @ x` converges to 1e-164). Later gfx942 rounds and validators: install both, then pin numpy back.
- Build at `bf826edc` (`agent_space/build.sh`, `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 56 --no-rocm-rpath`, under `utils/timeit.sh warp-1.18 compile`): "Warp build succeeded", the known `nodiscard` warning set.

### Phase 1 test set, cache on and off
Each file alone, both GPUs visible, `python -m warp.tests -s autodetect -p <file> --maxjobs 8` (`agent_space/p1set.sh`), library at `bf826edc`, first with the allocation cache on (default), then with `WARP_ENABLE_HIP_ALLOC_CACHE=0`:

| file | cache on | cache off |
|---|---|---|
| test_utils.py | 169 OK (skipped=6) | 169 OK (skipped=6) |
| test_sparse.py | 103 OK (skipped=1) | 103 OK (skipped=1) |
| test_apic.py | 216 OK (skipped=14) | 216 OK (skipped=14) |
| test_apic_mesh.py | 18 OK | 18 OK |
| test_apic_utility_algorithms.py | 34 OK | 34 OK |
| test_graph.py | 78 OK (skipped=13), 10 s | 78 OK (skipped=13), 83 s |
| test_mempool.py | 12 OK (skipped=2) | 12 OK (skipped=2) |
| test_hip_alloc_cache.py | 24 OK (skipped=2) | 14 OK (skipped=11) |
| test_module_variants.py | 13 OK | 13 OK |
| test_template_launch_bounds.py | 104 OK | 104 OK |
| test_volume.py | 123 OK | 123 OK |
| test_volume_validation.py | 44 OK | 44 OK |
| test_volume_write.py | 40 OK | 40 OK |
| test_launch.py | 63 OK | 63 OK |
| test_large.py | 22 OK | 22 OK |
| test_core_library_binary.py | 4 OK (skipped=1, the Windows TLS case) | same |
| test_cpu_block_codegen.py | 3 OK | 3 OK |
| test_cpu_block_dim.py | 17 OK | 17 OK |

`Warp CUDA error` lines: test_launch's 8 (its expected block_dim failures, as in session 1) in both columns, and test_hip_alloc_cache's 2 x `2: out of memory` from `test_oom_failure` with the cache on; nothing else. Every skip has a recorded reason: conditional graph nodes and graph pause/resume (1.14 ruling), the two HIP graph limits on device 1 (`test_capturability_cuda_1`, `test_cuda_graph_alloc_transient_stream_cuda_1`), `test_cuda_graph_alloc_retained_release` (upstream's flakiness skip), CPU-only cases, HIP pool-access revoke, the OOM recovery opt-in, the Windows TLS case, and test_graph's two `Peer-to-Peer transfers not supported` cases (the two-GPU session's `check_p2p()` override covers them in Phase 3). The cache-off column has the 10 cache-only cases skipped by design.

### A. Host runtime and build
- **A.1 (Linux half).** `warp.so` exports 2311 `wp_` functions (the 1.17 wheel 2302); every `self.core.wp_*` name `context.py` binds (336) is exported. `-DWP_BUILD_DLL` is in `hip_opts` (`a91417fb`); on Linux it only matters under `_WIN32`, which the mi355 check confirmed for CUDA.
- **A.2** was Phase 0 (`ecfc7cd6`); every hipRTC compile of this round went through it.
- **A.4 per-block-size symbols:** shared Python, no HIP change; `test_module_variants.py` above.
- **A.5 `WARP_ENABLE_MEMPOOLS_AT_INIT`.** `agent_space/probes/mempool_init.py` (state flags, five alloc/launch/free cycles of 4 MiB and 1000 B, then `set_mempool_enabled(True)` and a kernel), in the four combinations of the two variables: with `0` the banner says `mempool supported` instead of `mempool enabled`, `is_mempool_enabled` is False on both devices, `is_hip_alloc_cache_enabled` follows its own variable, every cycle is correct, enabling the pool afterwards works, and no error line. With the pool off Warp allocates with `hipMalloc`, so the cache, which keeps pool blocks, is idle, as designed. `test_mempool.py` with the variable `0`: 12 OK (skipped=2) with the cache on and off. **`test_hip_alloc_cache.py` with the variable `0` failed** (cache on: failures=11, errors=4; cache off: failures=1): the port's cache tests assumed the pool was on (the capture cases then raise upstream's "memory pools are not enabled" error and the `hipMalloc` fallback's error 900, as CUDA would), and `test_switch`'s child process inherited the variable. Library correct, test wrong. **Fixed in `5a89b827`** ("[ROCm] Run the allocation cache tests with the memory pool on"): each cache test runs under `wp.ScopedMempool(device, True)` (all HIP devices for the device-less peer test), and `test_switch` drops the variable from its child's environment. After it, `test_hip_alloc_cache.py`: pools at init on, cache on 24 OK (skipped=2); on, off 14 OK (skipped=11); off, on 24 OK (skipped=2); off, off 14 OK (skipped=11). ruff check and format clean.
- **A.6 launch extents.** The port's HIP cap in `wp_cuda_launch_kernel` (`warp.cu:6477-6481`, grid times block within 2^32-1) is unchanged and independent of 1.18's `uint32_t` `launch_bounds_t::shape`; the cases of 2^31 and more (`test_large_launch_very_large_kernel`, `test_large_arrays`, `set_dim(2**31)` with and without grid stride) pass in both columns.
- **A.7 CPU blocks (Linux half).** The ROCm library runs the CPU block tests (`test_cpu_block_codegen.py`, `test_cpu_block_dim.py`) and `test_core_library_binary.py` (its Windows TLS case skips here). Not run: tile tests with `wp.config.enable_cpu_blocks`, which `test:cpu-blocks` names; they go with Phase 2's tile runs.

### B. Ahead-of-time library kernels
- **B.1 segmented sort offsets.** All 1.18 `test_segmented_sort_pairs_*` cases (invalid ranges, inferred range, large segments, graph capture, empty, the error cases) pass on `cuda_0` and `cuda_1` in both columns. **Mutation check:** in a scratch worktree at `bf826edc` with the HIP functor's validation removed (`return is_begin ? start : end;` only) and rebuilt, `test_segmented_sort_pairs_invalid_ranges_cuda_0` faults (error 700, illegal memory access), so the tests reach the HIP functor and the validation is what keeps them in bounds. Owed for this item: the wave32 run.
- **B.2 scans report failure.** `scan_device` and the four `wp_array_scan_*_device` return `bool`, `array_scan` raises on `False`; `cuda_util.cpp`/`.h` are unchanged from 1.17 (`git diff release-1.17 release-1.18` empty), so every HIP wrapper still clears the last error through `hip_driver_result()`. `agent_space/probes/stale_scan.py`: a scan, a radix sort and a segmented sort, correct before and after the two queries known to leave HIP errors (`null_stream.is_blocking`, an aliased array's `memory_kind`); no exception, no error line.
- **B.3 sparse topology.** test_sparse and the four `test_save_load_bsr_*_cuda` cases pass in both columns. With every `capture_launch` repeated (`agent_space/probes/bsr_relaunch.py 3`, both devices, cache on and off), three of the four graphs are correct after each of three launches (`from_triplets`, `set_from_triplets_padded`, `mm_reuse_topology`). `axpy_mm` is not: from the second launch C has 3 blocks. Narrowed (`agent_space/probes/bsr_axpy_only.py`): a captured in-place `bsr_axpy(A, B)` that changes B's topology gives B = offsets `[0 2 3]`, columns `[0 1 1]`, values `[10 2 9]` from its second launch on, where the eager calls give `[0 2 4]`, `[0 1 0 1]`, `[6 4 5 12]`. **The CPU device gives exactly the same numbers with 1.18, and `cuda:0` gives them with the 1.17 release wheel, so this is upstream behavior, not the port** (the upstream test launches once). Registered as `warp-bsr-axpy-inplace-graph-relaunch` (`deferred.py add other`, unruled); an NVIDIA run would come before any report. Owed for B.3: the wave32 run.
- **B.4 APIC format 16.** `agent_space/probes/apic_save.py` (kernel, scan, two copies, radix sort under `ScopedCapture(apic=True)`) run with the unpacked `v1.17.0-amd0` wheel (sha256 `3f1041ff...b23486`, as session 1) writes a `.wrp` with format byte 15; 1.18 writes 16. `apic_load.py` with 1.18 loads the 1.17 file and is correct over three launches; 1.18's own file likewise; the 1.17 wheel loads its own file likewise.
- **B.5 NanoVDB:** `test_volume*.py` above.

### Windows items, read only (for Phase 4)
- **A.1:** `api.h` gives `dllexport` under `WP_BUILD_DLL`, which the HIP device compile (`hip_opts`) and the host `cl`/`clang-cl` flags (`/D "WP_BUILD_DLL"`, `build_dll.py:815`) both define. Phase 4 must check the built `warp.dll` exports (`dumpbin /exports`, the same `wp_` count as Linux apart from platform-specific ones) and that no `redeclared without 'dllimport'` warning appears in the build log.
- **A.3:** the HIP Windows link shares the `/IMPLIB:"<dll>.lib"` step (`build_dll.py:938-939`); `setup.py` packages `.lib` files for Windows and refuses a wheel without `warp.dll`, `warp.lib`, `warp-clang.dll`, `warp-clang.lib` (`WINDOWS_REQUIRED_LIBRARIES`); the `.rocm` marker goes only beside `warp.dll`. Phase 4 must: build from the documented command, check both `.lib` files are in the wheel, run the wheel's path-string check over the `.lib` members too, build `tools/ci/windows_import_library_smoke` against the ROCm build, and build the two APIC C++ examples with `WARP_USE_HIP=ON`; then the `installation.rst` and `warp/examples/cpp/README.md` text (plan file list).
- **A.7:** `cpu_fiber.cpp` uses Win32 fibers (`CreateFiber`/`SwitchToFiber`), no assembly, on Windows; `cpu_block_runtime.cpp` uses `_BitScanForward64` under `_MSC_VER`, which `clang-cl` defines and provides through `<intrin.h>`. Nothing found that clang-cl should refuse, but nothing has compiled them yet: Phase 4's build is the proof, plus `test_core_library_binary.py`'s Windows TLS case, which skips on Linux.

### Commits
| sha | title |
|---|---|
| `5a89b827` | [ROCm] Run the allocation cache tests with the memory pool on (test only) |

Pushed `bf826edc..5a89b827` to `release/1.18.0.amd0`; `advance-head warp-1.18 5a89b827...`. `jargon.py --port warp-1.18`: clean. `audit-commits`: no finding on `5a89b827`. Integrity (`git status --porcelain --untracked-files=no`): empty. The Phase 1 runs above used the `bf826edc` library; `5a89b827` changes only `warp/tests/cuda/test_hip_alloc_cache.py`, which was rerun at `5a89b827`.

### Native and build files touched in this round (for the nvcc check)
None. The only change is `warp/tests/cuda/test_hip_alloc_cache.py` (a HIP-only test file; on CUDA its tests skip). The mi355 check at `bf826edc` still describes the native tree.

### Surface accounting
Moved `owed` -> `covered` (6), each with its evidence: `feature:module-variant-symbols` (A.4), `feature:mempools` (A.5), `feature:launch-extent-validation` (A.6), `feature:apic` (B.4), `feature:nanovdb-volume` and `test:volume-validation` (B.5). Left `owed`, with what each still needs: `feature:segment-offset-validation`, `feature:sparse`, `feature:apic-bsr-topology` (the wave32 run, plan B.1/B.3); `feature:cub-to-hipcub`, `library:warp-native-aot` (wave32 and the Windows build); `packaging:native-api-header`, `build_path:build_lib-hip-windows`, `packaging:wheel-windows`, the import-library smoke executable and test, the two APIC C++ examples (Phase 4; the examples also Phase 2); `build_path:build_lib-hip-linux` (the release build of every target, Phase 6); `feature:cpu-blocks`, `test:cpu-blocks` (tile tests with CPU blocks, and clang-cl on Windows); `runtime:nvrtc-to-hiprtc`, `runtime:device-compile-predicate` (Phase 2 device code, wave32, Windows). `surface.py check warp-1.18`: fully accounted for (97 owed, 6 covered, 11 scoped out).

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). Phase 1's wave64 part is done; owed from Phase 1 are the wave32 runs of B.1 and B.3 (they can go with Phase 2's wave32 device) and the Windows halves (Phase 4). Next: Phase 2 (sections C and D) on gfx942, which now includes the finding-1 assertion fix decided after the V100 run; no nvcc check is owed for this round.

## Porting session 3 (2026-12-17, linux-gfx942 MI300X, porter): Phase 2 on wave64

Requested by jeff: Phase 2 of `plan.md` on gfx942 (sections C and D with the listed proof and the three performance comparisons against the 1.17 release wheel); the struct `tile_reduce` overload from the mi355 CUDA compile check (section 3 there); the debug-mode assertion in `tile_radix_sort.h` as its own shared-code commit; `usd-core` and `nlopt` in the job venv. The wave32 device runs in a separate round. Two MI300X (`gfx942:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (single-GPU runs used one of the two); `amd-smi process -g 0 1` empty at the start. Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <seconds> <python args>`, the source tree first on `PYTHONPATH`, or `TREE=<dir>` for another tree). Lock taken with `set-state warp-1.18 linux-gfx942 porting`.

### Environment
- New job directory: ROCm 10.2.0 into the job venv with the session 1 pip command (`python -m rocm_sdk version` 10.2.0); `usd-core` and `nlopt` 2.11.0 installed, then `numpy==1.26.4` again (session 2's note). Fork clone as in session 1 (`GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 ...`, local `release-1.17`, `release-1.18`, `release/1.17.0.amd0`, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.18`).
- Build (`agent_space/build.sh`, `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 56 --no-rocm-rpath`, under `utils/timeit.sh warp-1.18 compile`) at `5a89b827` and again at `e0c01aea`: "Warp build succeeded", the known `nodiscard` warning set. Commits after `e0c01aea` touch tests only.
- 1.17 release wheel for the comparisons: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (as sessions 1 and 2), unpacked into `agent_space/w117`, imported through `PYTHONPATH`.

### Commits (pushed to `release/1.18.0.amd0`, `5a89b827..5c5d62d4`)
| sha | title |
|---|---|
| `da0e84b2` | [ROCm] Shuffle whole structs in tile reductions again (`codegen.py` back to upstream's `int mask`, plus `test_tile_reduce_struct_texture_field{,_single_warp}`) |
| `e0c01aea` | Check the inclusive bucket total in the tile radix sort (shared code, no prefix) |
| `721cdc71` | [ROCm] Wrap a CUDA array only where textures have hardware (`test_texture.py`, C.3) |
| `5c5d62d4` | [ROCm] Skip the PTX inlining checks when Warp targets AMD GPUs (`test_func_inline.py`, C.4) |

`advance-head warp-1.18 5c5d62d4...`. `jargon.py --port warp-1.18`: clean. `audit-commits warp-1.18`: the same 152 lines as session 1, none on the four commits above. ruff check and format clean on the changed Python files; clang-format clean on `tile_radix_sort.h`. Integrity (`git status --porcelain --untracked-files=no`): empty. One local commit had picked up both test files (both were staged); it was split with `git reset --soft HEAD~1` before anything was pushed.

### 1. Struct `tile_reduce` and the generated `warp_shuffle_down` (mi355 check, section 3)
**A struct with a `fixedarray` field cannot be tested on a GPU at all in 1.18**, so the test uses the other field type that the generated per-field shuffle copies instead of shuffling: a texture. Found with `agent_space/probes/sf_basic.py`:
- On HIP the module does not compile: codegen's struct `adj_atomic_add` calls `wp::adj_atomic_add(&p->tag, t.tag)`, which instantiates `atomic_add<fixedarray_t<3, int>>` and `atomicAdd(fixedarray_t*, ...)` ("no matching function for call to 'atomicAdd'", `builtin.h:2158`). Nothing in that path is HIP-specific (the generated code and the `atomic_add` template are upstream's; CUDA's `atomicAdd` has no such overload either), so a CUDA compile should fail the same way. Not checked with NVRTC here.
- On the CPU it compiles, but a write to the field (`kv.tag[0] = i`) goes to a copy: codegen loads the field by value (`var_4 = wp::load(&var_1.tag)`), and `fixedarray_t::operator=` points the copy at its own storage. Every read gives 0. The Python ctype of such a struct also has only the `array_t` descriptor and not the inline storage, so arrays of it have the wrong host layout.
- Upstream behavior; no port change and no deferral (it is not something the port should fix). It means the mi355 note's "`fixedarray` field keeps the reducing lane's own value" cannot happen in practice. Texture fields (`wp.Texture2D`, which structs support and which take the same `ret.x = val.x` branch) can.

Probe `agent_space/probes/struct_tex.py` (each thread builds a struct {key, value, tex} with one of two 4x4 constant textures, 10.0 for even keys and 20.0 for odd keys; `wp.tile(s)`, then `tile_reduce` by value or `tile_sort` by value; sample the selected texture; `wp.launch(..., block_dim=bd)`, 8 blocks; CPU with `enable_cpu_blocks`):

| tree, device | reduce: key / texture | sort: key / texture |
|---|---|---|
| head `5a89b827`, CPU (cpu blocks) | ok / ok | ok / ok |
| head `5a89b827`, gfx942, block_dim 32, 64, 128, 256 | ok / **wrong** | ok / **wrong** (138 of 256 ... 1064 of 2048) |
| 1.17 release wheel, gfx942 | ok / **wrong** | ok / **wrong** (same counts) |
| head with `int mask` (candidate A, now `da0e84b2`), gfx942 | ok / ok, every block_dim | ok / **wrong** (same counts) |
| head + codegen emits `wp::warp_shuffle_xor(val.x, lane_mask)` for such fields (experiment, not committed) | ok / ok | ok / ok, every block_dim |

`agent_space/probes/struct_tex_steps.py` showed that building the struct, a tile round trip, a tile element read and the kernel arguments all keep the texture on gfx942; only the warp shuffles lose it.

Alternatives and choice:
- **A, `int mask` in the generated overload (chosen, `da0e84b2`).** `codegen.py` is then identical to pristine 1.18 in that line. On CUDA, `warp_reduce` passes an `unsigned int` mask, the generic template is the exact match, so the CUDA overload choice is exactly pristine 1.18's. On HIP the mask is `unsigned long long`, the `int` overload needs a narrowing conversion, and the generic template wins there too. Every byte moves on both backends, so the reduce result is right. The dead generated function compiles on HIP (the nested calls convert `int` to the 64-bit mask). The struct sorts do not use `warp_shuffle_down`, so A changes nothing for them.
- B, keep the 64-bit mask type and make the generated overload shuffle every field: right values on both backends, but CUDA would call a different function from pristine 1.18 (one shuffle per field), which is what the request ruled out.
- C, `if constexpr` or a HIP-only overload: more code for the same result as A.
- **The struct sort (`bitonic_sort_single_warp` -> `warp_shuffle_xor(val, stride)`) is a separate upstream defect.** The generated `warp_shuffle_xor(S, int)` is an exact match on both backends and wins over the template in pristine 1.18 as well, so texture fields are copied from the calling lane and about half the sorted elements carry the wrong texture. The experiment row above (one codegen line: for fields that are neither values, structs nor array descriptors, emit `ret.{label} = wp::warp_shuffle_xor(val.{label}, lane_mask);` instead of the copy) fixes it on gfx942. Not committed: it changes CUDA behavior relative to pristine 1.18 and has not been confirmed on NVIDIA. Registered as `warp-struct-sort-texture-field-not-shuffled` (unruled). For the V100 run: run `agent_space/probes/struct_tex.py` (recorded below) with the NVIDIA 1.18.0 wheel to confirm the sort is wrong there too.

Test (`da0e84b2`): `test_tile_reduce_struct_texture_field` (block_dim 64) and `..._single_warp` (32), CUDA devices only (on the CPU a tiled launch has one thread unless CPU blocks are on). At `5a89b827` with the test file applied: **both FAIL** (10 and 11 of 16 batches pick the wrong texture); with `da0e84b2`: both OK, and the two `custom_struct_argmax` cases still OK. Debug mode: both OK (tile debug run below).

### 2. Debug-mode radix sort assertion (`e0c01aea`, shared code)
`assert(value == num_elements_to_sort)` -> `assert(value + buckets[lane_id] == num_elements_to_sort)` at the last bucket, with a one-line comment. Release builds are unchanged (the assertion compiles out under `NDEBUG`). gfx942, `agent_space/probes/radix_debug.py` (the coordinator's V100 script, `block_dim=64`):

| tree | mode, keys | result |
|---|---|---|
| `da0e84b2` (before) | debug, 2049 full-range int32 | `Device-side assertion 'value == num_elements_to_sort' failed`, error 700 |
| `da0e84b2` (before) | debug, 2049 keys 0..7 | sorted |
| `e0c01aea` | debug, 2049 full range | sorted |
| `e0c01aea` | debug, 1025 (bitonic) | sorted |
| `e0c01aea` | release, 2049 full range | sorted |

`python -m warp.tests -s autodetect -p test_tile_sort.py` (one GPU) at `e0c01aea`: release Ran 10, OK; `--warp-debug` Ran 10, OK, `test_tile_sort_radix_path_cuda_0` included. Without the change, `-k test_tile_sort_radix_path --warp-debug`: FAILED (errors=1), the assertion. The "For validators" exclusion is removed. **For the coordinator's V100 run:** the fork's own CUDA build at `5c5d62d4`, `test_tile_sort.py` in release and debug mode (`--warp-debug`), and the session-1 script with mode `debug`, 2049 full-range keys.

### 3. Phase 2 test set, release mode, both GPUs
`agent_space/p2set.sh` (`HSA_ENABLE_SDMA=0 python -m warp.tests -s autodetect --maxjobs 16 -k warp.tests.tile. -k warp.tests.geometry. -k warp.tests.deterministic. -k warp.tests.cuda.test_texture -k warp.tests.test_func_inline. -k warp.tests.test_composite_component_adjoint.`):

| head | result |
|---|---|
| `e0c01aea` (before the two test commits) | Ran 2691, FAILED (failures=1, errors=3, skipped=48): exactly the four planned failures, `test_texture_uint32_storage_round_trip_cuda_{0,1}` and the two `*_honored_in_ptx` |
| `5c5d62d4` | **Ran 2691 in 148 s: 2640 pass, 50 skip, 1 error**: `test_texture_sample_rejects_32bit_int_cuda_0`, its deliberately trapping subprocess (2d, uint32) hit the 120 s limit under the suite; **alone 3 of 3 OK** (about 6 s each), and it passed in the `e0c01aea` run and in the texture file run. Load intermittent; added to "For validators" below |

Per group at `5c5d62d4`: tile 1449 pass / 33 skip; geometry 635 / 2; deterministic 210 / 4; `cuda/test_texture*` 267 / 9 / 1 error (above); `test_composite_component_adjoint.py` 70 / 0; `test_func_inline.py` 9 / 2. Skips, each with its known reason: MathDx (24), the 64 KiB guards (8), conditional graph nodes (6, the 1.14 ruling), NVRTC (1), the two PTX checks (2), and 9 texture cases that need texture hardware ("No suitable devices", the port's hardware guard: `cuda_array`/interop/surface cases). No `Warp CUDA error` line in the log.

### 4. Tile files in debug mode (one GPU)
`HIP_VISIBLE_DEVICES=1 python -m warp.tests -s autodetect --maxjobs 12 -k warp.tests.tile. --warp-debug` at `5c5d62d4`'s native tree. First attempt: worker pool broken after 19 of 33 suites by the host assertion in `test_tile_struct_constructor_assign_stack_cpu` (upstream, see section 9), 495 crashed. With `--fallback-on-crash`: Ran 1021, **975 pass, 17 skip, 29 crashed, all in `test_tile_struct.py`** (the isolated fallback still runs a file in one process, so the CPU assertion took the whole file). `test_tile_struct.py` alone in debug mode without that one case (`agent_space/probes/run_except.py debug warp.tests.tile.test_tile_struct test_tile_struct_constructor_assign_stack_cpu`): **Ran 28, OK**. So debug mode: 1003 pass, 17 skip (MathDx 12, the 64 KiB guards 4, NVRTC 1), the one upstream CPU case left out. Included and passing: `test_tile_sort_radix_path_cuda_0`, both `test_tile_reduce_struct_texture_field*`, the 15 `*_single_warp` cases (32-thread blocks on wave64), 1.18's new sort sizes, the struct sorts with array and indexed-array payloads.

### C. Device code
- **C.1 lane masks:** the release and debug tile runs above, including 1.18's new sort sizes and every `*_single_warp` case, on wave64. The codegen part of C.1 is reversed (`da0e84b2`, section 1). Owed: gfx950 and gfx1100 (wave32 round).
- **C.2 gates:** `grep -nE '^\s*#\s*(if|elif|ifdef|ifndef).*__CUDA_ARCH__' -r warp/native | grep -v HIP` gives 37 hits; on `release/1.17.0.amd0` the same command gives 38, the same files and lines (shifted) plus `tile_solve.h:248`, which is gone in 1.18. No new HIP-less gate. The source-include example (below) compiles generated source with the HIP compiler.
- **C.3 textures:** `721cdc71` (test guard). `test_texture.py` + `test_texture_compiler.py` + `test_func_inline.py` at `5c5d62d4`: Ran 288, OK (skipped=11); `TestTextureCompiler` 56 of 56 pass, none skipped (the PTX configurations compile code objects on HIP); `test_texture_uint32_storage_round_trip` OK on cpu, cuda_0, cuda_1. Hardware sampler and `test_texture_sample_rejects_32bit_int` with hardware: wave32 round (gfx942 samples in software).
- **C.3 cost of the inline check (comparison 1).** `agent_space/probes/perf_texture.py <rocm root>`: 1M threads x 32 linear samples of a 512x512 2D and a 64x128x128 3D float texture, median of 50 event-timed launches, plus `llvm-readelf -S` of the module's `.text`; two runs per tree, `HIP_VISIBLE_DEVICES=0`:

| tree | 2D median (ms) | 3D median (ms) | `.text` (both kernels) |
|---|---|---|---|
| 1.17 wheel | 0.6909, 0.7003 | 1.3742, 1.3761 | 7424 B |
| 1.18 `5c5d62d4` tree | 0.6902, 0.6933 | 1.3697, 1.3778 | 7680 B (+256 B, +3.4 %) |

  No measurable time cost, so the check stays inline on HIP as upstream has it.
- **C.4 `inline=`:** `5c5d62d4` skips the two sm_80 PTX tests on HIP ("Compiling for an AMD GPU requires the target device"). The same facts on gfx942 code objects (`agent_space/probes/inline_hsaco.py <mode> [opt level]`, `llvm-readelf -s` and `llvm-objdump -d` from the SDK): at `-O3` (release, and debug, which on HIP keeps the optimization level and adds `-g`) the `inline=False` helper `_ZL18kept_out_of_line_0ff` is a function and the kernel's one `s_swappc_b64` targets its address (0x1b00); the `inline=True` helper has no symbol. **On HIP debug mode is not discriminating** (an unhinted control helper is inlined at `-O3 -g` too), so the debug check was made at `optimization_level` 0: the unhinted helper `_ZL9no_hint_0ff` stays a function, the `inline=True` helper has no symbol. Values correct in all four builds. Real calls with tiles: `agent_space/probes/inline_tiles.py` (two `inline=False` functions doing a shared-memory `tile_load`/`tile_map`/`tile_reduce` and a shared-memory `tile_sort`/`tile_sum`, called from a tiled kernel) correct at block_dim 32, 64, 128, 256 in release and debug mode, and both functions stay out of line (`llvm-readelf -s`, forward and adjoint symbols present).
- **C.5 BVH and mesh queries (comparison 2).** Upstream's `warp/examples/benchmarks/benchmark_bvh.py` and `benchmark_mesh.py` (identical in 1.17 and 1.18), copied to `agent_space/probes`, two runs per tree, `HIP_VISIBLE_DEVICES=0`, ms (the two runs agree within 1 % for per-thread queries):

| query | 1.17 wheel | 1.18 `5c5d62d4` | 1.18 with 1.17's loop (scratch) |
|---|---|---|---|
| BVH AABB, per thread | 0.853 | **1.305 (+53 %)** | 0.842 |
| BVH ray, per thread | 0.949 | **1.239 (+31 %)** | 1.007 |
| BVH sphere, per thread | 1.316 | **1.865 (+42 %)** | 1.340 |
| BVH tiled, block_dim 32-256 | 0.023-0.051 | same within noise | |
| mesh AABB, per thread | 3.220 | 2.819 (-12 %) | |
| mesh AABB tiled | 0.092-0.111 | 0.098-0.113 | |

  The "scratch" column is a copy of the 1.18 package (`agent_space/scratchbvh`) whose `bvh_query_next_impl` body is 1.17's (`prim_cur` standing in for `primitive_counter`); it puts per-thread queries back at 1.17's speed, so the slowdown is upstream's new flat loop (GH-1840) as compiled for gfx942 with DFA jump threading off (the 2026-12-10 ruling), not `__ldg` (a plain load in HIP's `hip_ldg.h`) or anything in the port. Not changed: whether to keep 1.17's loop on HIP is a design choice, registered as `warp-bvh-flat-loop-slower-on-gfx942` (unruled). The wave32 round should repeat the BVH numbers.
- **C.6 Cholesky and matmul adjoint barriers (comparison 3).** `agent_space/probes/perf_cholesky.py`: 4096 SPD matrices, `tile_cholesky` forward, forward plus `Tape.backward`, and a `tile_matmul` forward plus backward, n = 8, 16, 24, 32, block_dim 32, 64, 128, median of 100 event-timed calls, two runs per tree; Cholesky correct everywhere (`np.linalg.cholesky`). For n = 16 to 32, 1.18 against 1.17 is within -5.5 % to +2.9 % in every column (for example n=32, block_dim 64: forward 0.1407 -> 0.1444 ms, forward+backward 1.0025 -> 1.0061 ms, matmul forward+backward 0.2503 -> 0.2576 ms; n=24, block_dim 128: 0.0816 -> 0.0817, 0.3596 -> 0.3515, 0.1243 -> 0.1231). n = 8 is launch-bound: the same tree varies by up to 60 % between runs (matmul forward+backward 0.066 to 0.107 ms on 1.17 alone), so no difference can be read there. n = 64 does not fit: the backward kernel needs 65536 B of dynamic shared memory plus 33024 B static, on both trees. Both barriers kept.
- **C.7:** `deterministic/*` 210 pass / 4 skip and `test_composite_component_adjoint.py` 70 pass, release mode (section 3).
- **C.8:** CUDA only, nothing to do on HIP.

### D. New Python modules
`geometry/*` 635 pass / 2 skip (conditional graph nodes, `TestDelaunay.test_flip_graph_capture_cuda_*`), release mode, both GPUs. The port's delta has none of the removed names (`git diff release-1.18 HEAD | grep '^+' | grep -E 'jax_experimental|config\.verbose|config\.quiet|HashGridQueryH|HashGridQueryD'`: empty); the `wp.config.quiet` lines in `test_tile_block_dim_mismatch.py` and `test_tile_print.py` are upstream's. Owed: the wave32 race check of `delaunay_edge_flip`.

### E and A.7
- Workflows at `5c5d62d4`: the only `tags:` trigger is `draft-release.yml` (`v*`), guarded by `if: github.repository == 'NVIDIA/warp'`; no push filter matches `release/1.18.0.amd0`. To repeat at the final head.
- CPU blocks with the ROCm library (A.7's Linux leftover): the 152 `*_cpu_blocks_cpu` tile and geometry cases in the release run all pass.

### C++ examples (HIP, gfx942)
`test_examples.sh --hip` is not usable as is here: it prefers `uv run` when `uv` is on PATH (the job venv has one), which builds its own Python 3.12 environment, and CMake then picked `/usr/bin/python3.12`, which lacks jinja2, so the glad step failed (environment, as in 1.17 session 7). The `.venv` it made in the source tree was removed. `agent_space/cppex.sh` runs the same steps with the job venv's Python: `compile_kernel.py` (00, 01) and `capture_wave.py` (02, 03) with the source tree on `PYTHONPATH`, then `cmake -G Ninja -DWARP_NATIVE_DIR=<tree>/warp/native -DWARP_USE_HIP=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_HIP_COMPILER=<rocm root>/lib/llvm/bin/clang++ -DPython_EXECUTABLE=<venv python>`, `cmake --build`, `ctest --output-on-failure`: **28 of 28 targets; ctest 4 of 4 passed** (cubin_launch_test 0.35 s, source_include_test 0.27 s, apic_visualization_smoke 0.36 s, apic_visualization_cpu_smoke 0.27 s). Warnings: 48 `nodiscard` `hipError_t`, and 4 each of the deprecated `hipDevicePrimaryCtxRetain`/`Release`/`hipCtxSetCurrent` (the known set). Build output removed afterwards.

### 9. Findings for jeff and the next rounds (not fixed here)
1. **Struct sort with a texture field** (`warp-struct-sort-texture-field-not-shuffled`): upstream defect on every backend, with a one-line codegen fix tested on gfx942 (section 1). Fixing it is a CUDA-visible change; it needs the NVIDIA confirmation first and jeff's decision.
2. **Per-thread BVH queries 31-53 % slower on gfx942** than with 1.17 (`warp-bvh-flat-loop-slower-on-gfx942`), from upstream's new traversal loop; 1.17's loop restores the speed (C.5). Decision: keep upstream's loop, or keep 1.17's loop on HIP.
3. **Upstream debug-mode CPU assertion** in 1.18's CPU-block broadcast (`warp-cpu-blocks-debug-broadcast-assert`): `test_tile_struct_constructor_assign_stack_cpu` in debug mode, pristine CPU-only build included. Only a validator note is needed for the port.
4. A struct with a `fixedarray` field does not compile for a GPU and loses field writes on the CPU (section 1). Upstream behavior; recorded, not registered.
5. Not from this round: `test_texture.py:2121` (`wrap_seam_coords`, from the port's `9adeddbf`) fails ruff's D401 (docstring not imperative). For the reviewer; not changed here.

### Native and build files touched in this round (for the nvcc check)
- `warp/native/tile_radix_sort.h` (`e0c01aea`): the debug assertion only; with `NDEBUG` (release) the CUDA preprocessed units are unchanged except `__LINE__` values after line 786 (+1).
- `warp/_src/codegen.py` (`da0e84b2`): the generated struct `warp_shuffle_down` takes `int mask` again, so `git diff release-1.18 5c5d62d4 -- warp/_src/codegen.py` is now only the cluster-dims hunk. This is the change that makes CUDA select the generic template again (mi355 section 3); an NVRTC check with the mi355 `gen.py`/`nvrtc_ptx.py` should now show `wp::warp_shuffle_down<S>(S, int, unsigned)` called, as pristine 1.18.
- Tests only: `warp/tests/tile/test_tile_reduce.py`, `warp/tests/cuda/test_texture.py`, `warp/tests/test_func_inline.py`.

**Tests for the V100 run** (the fork's own CUDA 12.9 build with libmathdx, at `5c5d62d4`): `test_tile_sort.py` in release and `--warp-debug` mode (the radix path must pass in debug now); `test_tile_reduce.py` in both modes, including `test_tile_reduce_struct_texture_field*` and the `custom_struct_argmax` cases; `test_texture.py` (`test_texture_uint32_storage_round_trip` must still wrap the CUDA array; `test_texture_sample_rejects_32bit_int`); `test_func_inline.py` (the two PTX checks must run and pass on CUDA); and for finding 1, `struct_tex.py` below with the NVIDIA 1.18.0 wheel and with the fork build.

### Surface accounting
Moved `owed` -> `covered` (4): `example:00_cubin_launch`, `example:01_source_include`, `test:cubin_launch_test`, `test:source_include_test` (C++ examples, Linux only in the plan). Left `owed` with what they still need: every Phase 2 device item (`device:tile-wavefront-width`, `runtime:device-compile-predicate`, `feature:device-textures`, `feature:texture-int32-rejection`, `test:texture`, `test:texture-compiler`, `feature:func-inline-hint`, `test:func-inline`, `feature:bvh-mesh-hashgrid` (also finding 2), `feature:libmathdx-replacement`, `feature:composite-slot-atomics`, `feature:deterministic-mode`, `test:deterministic`, `feature:geometry-module`, `test:geometry-module`, `test:tile`, `feature:cpu-blocks`, `test:cpu-blocks`), because Phase 2's proof includes the wave32 device (and the hardware texture sampler, which gfx942 lacks); the two APIC examples and their smoke tests (Windows, Phase 4); `packaging:release-tag-workflows` (re-verify at the final head). `surface.py check warp-1.18`: fully accounted for (93 owed, 10 covered, 11 scoped out).

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). Phase 2's wave64 part is done. Next: the wave32 device round of Phase 2 (C.1 on wave32, the hardware texture sampler and 32-bit rejection, `delaunay_edge_flip` races, the BVH numbers, plus Phase 1's owed wave32 runs of B.1 and B.3); the V100 run above; jeff's rulings on findings 1 and 2.

### Scripts
`agent_space/probes/struct_tex.py` (the struct reduce and sort probe of section 1; `python struct_tex.py <device> [block_dim ...]`):
```python
import sys

import numpy as np

import warp as wp

dev = sys.argv[1]
block_dims = [int(b) for b in sys.argv[2:]] or [32, 64, 128, 256]
if dev == "cpu":
    wp.config.enable_cpu_blocks = True
wp.init()


@wp.struct
class KT:
    key: wp.int32
    value: wp.float32
    tex: wp.Texture2D


@wp.func
def kt_max(a: KT, b: KT) -> KT:
    return wp.where(a.value < b.value, b, a)


@wp.func
def make_kt(i: int, v: float, even: KT, odd: KT) -> KT:
    s = even
    if i % 2 == 1:
        s = odd
    s.key = i
    s.value = v
    return s


@wp.func
def tex_id(s: KT) -> int:
    return int(wp.texture_sample(s.tex, wp.vec2f(0.5, 0.5), dtype=float))


@wp.kernel(enable_backward=False)
def reduce_kernel(bd: int, even: KT, odd: KT, values: wp.array2d[wp.float32], key: wp.array[wp.int32], tid_out: wp.array[wp.int32]):
    tid = wp.tid()
    b = tid // bd
    i = tid % bd
    v = values[b, i]
    t = wp.tile(make_kt(i, v, even, odd))
    m = wp.tile_reduce(kt_max, t)
    r = m[0]
    if i == 0:
        key[b] = r.key
        tid_out[b] = tex_id(r)


@wp.kernel(enable_backward=False)
def sort_kernel(bd: int, even: KT, odd: KT, values: wp.array2d[wp.float32], key: wp.array2d[wp.int32], tid_out: wp.array2d[wp.int32]):
    tid = wp.tid()
    b = tid // bd
    i = tid % bd
    v = values[b, i]
    tk = wp.tile(v)
    tv = wp.tile(make_kt(i, v, even, odd))
    wp.tile_sort(tk, tv)
    s = wp.untile(tv)
    key[b, i] = s.key
    tid_out[b, i] = tex_id(s)


def make_struct(val):
    s = KT()
    s.tex = wp.Texture2D(np.full((4, 4), val, dtype=np.float32), filter_mode=wp.TextureFilterMode.CLOSEST,
                         address_mode=wp.TextureAddressMode.CLAMP, device=dev)
    return s


even, odd = make_struct(10.0), make_struct(20.0)
rng = np.random.default_rng(7)
B = 8
for bd in block_dims:
    x = rng.permutation(B * bd).astype(np.float32).reshape(B, bd)
    xv = wp.array(x, device=dev)
    key = wp.zeros(B, dtype=wp.int32, device=dev)
    tex = wp.zeros(B, dtype=wp.int32, device=dev)
    wp.launch(reduce_kernel, dim=B * bd, inputs=[bd, even, odd, xv, key, tex], block_dim=bd, device=dev)
    am = np.argmax(x, axis=1)
    print(f"reduce bd={bd} key", (key.numpy() == am).all(), "texture", (tex.numpy() == np.where(am % 2 == 1, 20, 10)).all())
    k2 = wp.zeros((B, bd), dtype=wp.int32, device=dev)
    t2 = wp.zeros((B, bd), dtype=wp.int32, device=dev)
    wp.launch(sort_kernel, dim=B * bd, inputs=[bd, even, odd, xv, k2, t2], block_dim=bd, device=dev)
    order = np.argsort(x, axis=1, kind="stable")
    bad = int((t2.numpy() != np.where(order % 2 == 1, 20, 10)).sum())
    print(f"sort   bd={bd} key", (k2.numpy() == order).all(), "texture wrong:", bad, "of", B * bd)
```

The sort experiment's codegen change (`warp/_src/codegen.py`, the `else` branch of the struct field loop), not committed:
```
-            shuffle_xor_body.append(f"{indent_block}ret.{label} = val.{label};\n")
+            shuffle_xor_body.append(f"{indent_block}ret.{label} = wp::warp_shuffle_xor(val.{label}, lane_mask);\n")
```

## Lesson for cuda-to-rocm: widening a parameter type for HIP can change which overload CUDA picks
For `faults-wavefront.md`, beside the 64-bit lane-mask entries. A port changed the mask parameter of a generated struct overload from `int` to the project's lane-mask type, which is 64-bit on AMD GPUs and `unsigned int` on CUDA, so that it would not truncate a wave64 mask. The caller passes that mask type, and a generic `template <typename T> T f(T, int, mask_t)` competes with the non-template overload. With `int` the template was the exact match and won, on CUDA (an `unsigned int` argument) and on HIP (a 64-bit argument); after the change the non-template overload became the exact match on both backends and won instead. It handled fewer field types than the template (it copied a texture field from the calling lane rather than shuffling it), so reductions over such structs returned wrong values on an AMD GPU (measured on MI300X). On CUDA the generated PTX showed the same per-field overload selected in place of the one upstream calls, so the same loss is expected there, but that build was not run on an NVIDIA GPU. When a port edits the parameter type of an overload, list the other candidates for each call and check which one wins on each backend (a `-G` PTX or `-O0` code object shows the call), and prefer leaving upstream's signature alone when the overload is not meant to be selected on the port's backend.
## Captured in-place bsr_axpy on NVIDIA (2026-12-17, coordinator, one V100)

Porting session 2's B.3 finding (deferral `warp-bsr-axpy-inplace-graph-relaunch`), checked on upstream's own `+cu12` wheels from NVIDIA's GitHub releases, Tesla V100-SXM2-32GB, driver 575.57.08, one short `srun` (script below). A graph captures one `bsr_axpy(A, B)` that adds blocks to B, and is launched three times; each launch is compared with the same number of eager calls.

| upstream version | `cuda:0` | `cpu` |
|---|---|---|
| 1.17.0 | launch 1 right, 2 and 3 wrong | wrong from launch 1 |
| 1.18.0 | launch 1 right, 2 and 3 wrong | same as `cuda:0` |
| 1.19.0 | launch 1 right, 2 and 3 wrong | same |
| 1.20.0 | launch 1 right, 2 and 3 wrong | same |

From launch 2 on B has 3 blocks instead of 4 (offsets `[0 2 3]`), the same shape as on gfx942. This is upstream behavior on NVIDIA GPUs, present through 1.20.0, so it is not a port or ROCm defect. The ruling on the deferral is jeff's.

```python
import sys
import warp as wp, warp.sparse as sp
wp.config.log_level = getattr(wp, "LOG_WARNING", 30)
wp.init()
dev = sys.argv[1]
def mats():
    i = lambda x: wp.array(x, dtype=int, device=dev)
    f = lambda x: wp.array(x, dtype=float, device=dev)
    A = sp.bsr_from_triplets(2, 2, i([0, 1]), i([1, 0]), f([4.0, 5.0]))
    B = sp.bsr_from_triplets(2, 2, i([0, 1]), i([0, 1]), f([1.0, 2.0]))
    return A, B
def show(B):
    wp.synchronize()
    o = B.offsets.numpy()[:3].tolist(); n = o[-1]
    return o, B.columns.numpy()[:n].tolist(), B.values.numpy()[:n].ravel().tolist()
A, E = mats()
eager = []
for _ in range(3):
    sp.bsr_axpy(A, E); eager.append(show(E))
A, B = mats()
with wp.ScopedCapture(device=dev) as c:
    sp.bsr_axpy(A, B)
for k in range(3):
    wp.capture_launch(c.graph)
    g = show(B)
    print("RESULT", wp.__version__, dev, "launch", k + 1, "OK" if g == eager[k] else "WRONG", "got", g, "eager", eager[k], flush=True)
```

## Struct sort with a texture field on NVIDIA (2026-12-17, coordinator, one V100)

Porting session 3's finding 1 (deferral `warp-struct-sort-texture-field-not-shuffled`), checked with upstream's own `warp_lang-1.18.0+cu12` wheel from NVIDIA's v1.18.0 GitHub release, Tesla V100-SXM2-32GB, driver 575.57.08, one short `srun`, session 3's `struct_tex.py` unchanged (`python struct_tex.py cuda:0 32 64 128 256`):

| block_dim | reduce: key / texture | sort: key / texture wrong |
|---|---|---|
| 32 | ok / ok | ok / 138 of 256 |
| 64 | ok / ok | ok / 244 of 512 |
| 128 | ok / ok | ok / 492 of 1024 |
| 256 | ok / ok | ok / 1064 of 2048 |

The sort counts equal gfx942's, so the struct sort with a texture field is upstream behavior on NVIDIA GPUs, not a port or ROCm defect. The reduce is right on NVIDIA's build, as on the port after `da0e84b2`. The ruling on the deferral is jeff's.

## CUDA GPU check of the fork at 5c5d62d4 (2026-12-17, coordinator, one V100)

Porting session 3 changed CUDA-visible shared code (`e0c01aea`, the radix sort debug assertion; `da0e84b2`, the generated struct `warp_shuffle_down` back to upstream's `int mask`), so the fork's own CUDA build ran the tests session 3 named. Fresh blobless clone of `5c5d62d4` (LFS smudge skipped) on the compute node, `python build_lib.py --cuda-path /usr/local/cuda-12.9 -j 16` ("Warp build succeeded", 6 m 41 s; libmathdx on: `wp_is_mathdx_enabled()` = 1), `pip install -e .`, one Tesla V100-SXM2-32GB (sm_70), driver 575.57.08, bounded `srun`, a fresh `WARP_CACHE_PATH` per run, `python -m warp.tests -s autodetect --maxjobs 8`:

| files | mode | result |
|---|---|---|
| `test_tile_sort.py` | release | Ran 10, OK |
| `test_tile_sort.py` | `--warp-debug` | Ran 10, OK (the radix path passes in debug mode, `e0c01aea`) |
| `test_tile_reduce.py` | release | Ran 83, OK (struct texture-field and `custom_struct_argmax` cases included) |
| `test_tile_reduce.py` | `--warp-debug` | Ran 83, OK |
| `test_texture.py` | release | Ran 149, OK (skipped=1) |
| `test_texture_compiler.py` | release | Ran 28, OK |
| `test_func_inline.py` | release | Ran 10, OK (the two PTX checks run on CUDA) |
| `test_tile*.py` | release | Ran 1016, OK (skipped=1) |

No CUDA regression from Phase 2. Script: `agent_space/cuda118/job.sh`.

## Porting session 4 (2026-12-17, linux-gfx1100 W7800, porter): Phase 2 on wave32, Phase 1's owed wave32 runs

Requested by jeff: Phase 2's wave32 part (C.1 lane masks in release and debug mode, the hardware texture sampler and `test_texture_sample_rejects_32bit_int`, `delaunay_edge_flip` races, the BVH and mesh benchmarks against the 1.17 release wheel including the scratch tree with 1.17's loop), and Phase 1's owed wave32 runs of B.1 and B.3 with the cache on and off; fix only what wave32 shows to be wrong; the open deferrals left alone. Two AMD Radeon Pro W7800 48GB (`gfx1100`, 64 KiB shared memory per block), dispatcher pin `HIP_VISIBLE_DEVICES=1,3` kept (single-GPU runs used one of the two); other jobs used the host's other two GPUs. Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <seconds> <python args>`, the source tree first on `PYTHONPATH`, or `TREE=<dir>`). Lock taken with `set-state warp-1.18 linux-gfx1100 porting`.

**Verdict: wave32 shows nothing wrong at `5c5d62d4`.** No fork commit, no push, head unchanged. Every requested run passed; the upstream behaviors behind the deferrals look the same on wave32 as on gfx942 and the V100.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17, ROCm 10.1.0 linked from the image): ROCm 10.2.0 into the job venv with session 1's pip command, device package `gfx1100` (`--ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1100]==10.2.0" ruff==0.15.20 clang-format==22.1.5`; `python -m rocm_sdk version` 10.2.0); `usd-core` 26.11 and `nlopt` 2.11.0, then `numpy==1.26.4` again (session 2's note).
- Fork clone as in session 1 (`GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 ...`, local `release-1.17`, `release-1.18`, `release/1.17.0.amd0`, tags, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.18`).
- Build at `5c5d62d4` (`agent_space/build.sh`, under `utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 10 --no-rocm-rpath` -> "Warp build succeeded", the known `nodiscard` warning set. Banner: `Warp 1.18.0+rocm10.2.amd0`, ROCm 10.2, HIP runtime 7.17, both GPUs `gfx1100, mempool enabled`, peer access supported fully; `is_texture_hardware_supported` True on both.
- 1.17 release wheel: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (as sessions 1 to 3), unpacked into `agent_space/w117`.
- Integrity (`git -C projects/warp-1.18/src status --porcelain --untracked-files=no`): empty at the end.

### 1. Phase 2 test set, release mode, both GPUs
Session 3's set (`agent_space/p2set.sh`: `python -m warp.tests -s autodetect --maxjobs 12 -k warp.tests.tile. -k warp.tests.geometry. -k warp.tests.deterministic. -k warp.tests.cuda.test_texture -k warp.tests.test_func_inline. -k warp.tests.test_composite_component_adjoint.`, no `HSA_ENABLE_SDMA` setting) at `5c5d62d4`: **Ran 2703 tests in 343 s, OK (skipped=42)**, no `Warp CUDA error` line in the log.

| group | gfx1100 | gfx942 (session 3) |
|---|---|---|
| tile | 1438 pass / 33 skip | 1449 / 33 |
| geometry | 634 / 2 | 635 / 2 |
| deterministic | 210 / 4 | 210 / 4 |
| `cuda/test_texture.py` | 232 / 1 | (with the compiler file) 267 / 9 / 1 error |
| `cuda/test_texture_compiler.py` | 56 / 0 | |
| `test_composite_component_adjoint.py` | 70 / 0 | 70 / 0 |
| `test_func_inline.py` | 9 / 2 | 9 / 2 |

Skips, each with its known reason: MathDx 24 (16 + 8), conditional graph nodes 6 (4 + 2, the 1.14 ruling), the 64 KiB guards 8 (66688 x4, 66816 x2, 67584 x2 bytes needed), the two PTX checks (C.4), NVRTC 1, and in `test_texture.py` only `test_texture_interop_requires_hardware` ("No suitable devices": it needs a GPU without texture hardware). The 8 hardware-only texture cases that skip on gfx942 run and pass here.

- **C.1 on wave32:** every `*_single_warp` case that fits passes on `cuda_0` and `cuda_1` (`axis_lengths_up_to_32`, `axis_lengths_over_256`, `custom_struct_argmax`, `matrix`, `product`, `struct_texture_field`, `vector`; `axis_lengths_33_to_256_single_warp` skips on the 64 KiB guard, as on gfx942), `test_tile_sort_radix_path_cuda_{0,1}`, `test_tile_reduce_struct_texture_field_cuda_{0,1}`, and `test_tile_sort.py` with 1.18's new sort sizes.
- **Hardware sampler:** `test_texture_sample_rejects_32bit_int_cuda_{0,1}` OK (5.97 s and 3.85 s; `_cpu` 4.99 s), `test_texture_uint32_storage_round_trip_cuda_{0,1}` OK (the CUDA array part runs here), `TestTextureCompiler` 56 of 56. `agent_space/probes/tex_isa.py` (a CLOSEST-filtered 2D and 3D float texture sampled at 16 points): values correct, and the module's `gfx1100.hsaco` has 2 `image_sample` instructions under `llvm-objdump -d`, so the hipRTC build takes the hardware path.

### 2. Tile files in debug mode (one GPU)
`HIP_VISIBLE_DEVICES=3 python -m warp.tests -s autodetect --maxjobs 12 --warp-debug --fallback-on-crash -k warp.tests.tile.` at `5c5d62d4`: Ran 1021, **975 pass, 17 skip, 29 crashed, all in `test_tile_struct.py`**: the host assertion `thread_idx >= 0 && thread_idx < WP_TILE_BLOCK_DIM` from `test_tile_struct_constructor_assign_stack_cpu` (deferral `warp-cpu-blocks-debug-broadcast-assert`) ends the file's process, as on gfx942. The same counts as gfx942. `agent_space/probes/run_except.py debug warp.tests.tile.test_tile_struct test_tile_struct_constructor_assign_stack_cpu`: **Ran 28, OK**. So debug mode: 1003 pass, 17 skip (MathDx 12, the 64 KiB guards 4, NVRTC 1), the one upstream CPU case left out. Passing in debug mode: `test_tile_sort_radix_path_cuda_0`, both `test_tile_reduce_struct_texture_field*`, and the six `*_single_warp` cases that fit.

Debug-mode radix sort, session 1's V100 script (`agent_space/probes/radix_debug.py`, `block_dim=64`, `cuda:0`): debug 2049 full-range int32 keys sorted; debug 1025 sorted; release 2049 sorted; debug 2049 keys 0..7 sorted.

### 3. Phase 1 on wave32 (B.1, B.3), cache on and off
`agent_space/p1set.sh`, each file alone, both GPUs, `python -m warp.tests -s autodetect -p <file> --maxjobs 8`, first the default cache, then `WARP_ENABLE_HIP_ALLOC_CACHE=0`:

| file | cache on | cache off |
|---|---|---|
| test_utils.py | 169 OK (skipped=6) | 169 OK (skipped=6) |
| test_sparse.py | 103 OK (skipped=1) | 103 OK (skipped=1) |
| test_apic.py | 216 OK (skipped=14) | 216 OK (skipped=14) |

The same counts as gfx942 in both columns; no `Warp CUDA error` line. B.1: all 30 GPU `test_segmented_sort_pairs_*` cases (15 per device) pass in each column. B.3: test_sparse, the four `test_save_load_bsr_*_cuda` cases and `test_capture_*padded_bsr_transpose*` pass on both devices in each column; the 14 test_apic skips are the conditional-node and pause/resume cases (1.14 ruling). The captured in-place `bsr_axpy` (the coordinator's V100 script, `agent_space/probes/bsr_axpy_graph.py cuda:0`): launch 1 right, launches 2 and 3 wrong, cache on and off, the upstream behavior gfx942 and the V100 show (deferral closed as not applicable).

### 4. `delaunay_edge_flip` races
The flip kernels use only global atomics (`atomic_max` claims, `atomic_add` counters), no wave intrinsics, so the check is repetition at scale. `agent_space/probes/delaunay_race.py` (below): jittered grids (jitter 0.3, general position, so the Delaunay triangulation is unique), each flipped on the CPU once and on `cuda:0` several times from the same input; each GPU result checked for positive areas, manifold edges and the in-circle condition, compared triangle for triangle with the CPU result, and flipped again (must flip 0):

| grid | seeds x repeats | result |
|---|---|---|
| 40 x 40 (3200 triangles) | 20 x 5 | 100 of 100 match |
| 100 x 100 (20000 triangles) | 20 x 5 | 100 of 100 match |
| 300 x 300 (180000 triangles) | 4 x 3 | 12 of 12 match |

Plus the suite's geometry group above (`test_flip_grid_large` and the others, both devices). No race seen on wave32.

### 5. Struct texture field (finding 1 of session 3)
`agent_space/probes/struct_tex.py cuda:0 32 64 128 256` (session 3's script): head `5c5d62d4`: reduce key and texture right at every block_dim; sort keys right, textures wrong 138 of 256, 244 of 512, 492 of 1024, 1064 of 2048. 1.17 release wheel: reduce texture wrong at every block_dim, sort the same counts. The same as gfx942 and NVIDIA's 1.18.0 wheel on the V100; `warp-struct-sort-texture-field-not-shuffled` was closed by jeff as upstream behavior while this round ran. Not changed.

### 6. BVH and mesh benchmarks (C.5 on wave32; deferral `warp-bvh-flat-loop-slower-on-gfx942`)
Upstream's `benchmark_bvh.py` and `benchmark_mesh.py` copied to `agent_space/probes`; three trees: the 1.17 wheel, the head, and `agent_space/scratchbvh` (a copy of the head's `warp` package whose `bvh_query_next_impl` body is 1.17's loop with `prim_cur` standing in for `primitive_counter`, made by `agent_space/mkscratch.py`); three rounds of the three trees (`agent_space/bench.sh`), `HIP_VISIBLE_DEVICES=1`. Round 1 ran while the GPU showed about 20 % activity from outside this job at its start and its tiled numbers are uniformly about 30 % higher in all three trees, so the table gives rounds 2 and 3 (ms; the per-thread rows agree within 1 % between rounds except where noted):

| query | 1.17 wheel | 1.18 `5c5d62d4` | 1.18 with 1.17's loop (scratch) |
|---|---|---|---|
| BVH AABB, per thread | 0.394, 0.423 | **0.629, 0.629 (+49 to +60 %)** | 0.393, 0.393 |
| BVH ray, per thread | 0.426, 0.439 | **0.559, 0.559 (+27 to +31 %)** | 0.426, 0.427 |
| BVH sphere, per thread | 0.609, 0.624 | **0.774, 0.775 (+24 to +27 %)** | 0.613, 0.614 |
| BVH AABB tiled, block_dim 32 / 256 | 0.032-0.035 / 0.023-0.025 | 0.032 / 0.023 | 0.032-0.034 / 0.023-0.026 |
| BVH ray tiled, block_dim 32 / 256 | 0.039-0.041 / 0.023-0.025 | 0.039 / 0.023 | 0.038 / 0.023 |
| mesh AABB, per thread | 1.540, 1.607 | 1.394, 1.395 (-9 to -13 %) | 1.394, 1.394 |
| mesh AABB tiled, block_dim 32 / 256 | 0.060-0.063 / 0.032-0.035 | 0.060 / 0.032 | 0.060-0.061 / 0.032 |

Every run verified its tiled results against the per-thread ones (average hits 34.9 AABB, 16.9 ray for the BVH, 235.8 for the mesh, the same in all trees). **On wave32 the flat loop costs per-thread BVH queries 24 to 60 %, as on gfx942 (31 to 53 %), and 1.17's loop restores 1.17's speed exactly**; tiled queries and the mesh query (which does not use `bvh_query_next_impl`) are unaffected, the mesh per-thread query faster than 1.17 as on gfx942. For jeff's open BVH decision: the cost is the same on both wave widths. Not changed.

### 7. C.4 `inline=False` with tiles on wave32
`agent_space/probes/inline_tiles.py <mode>` (two `inline=False` functions, one doing a shared-memory `tile_load`/`tile_map`/`tile_reduce`, one a shared-memory `tile_sort`, called from a tiled kernel; 8 rows of 256 floats): correct at block_dim 32, 64, 128, 256 in release and in debug mode, and in every module's `gfx1100.hsaco` both functions and their adjoints are `FUNC` symbols (`llvm-readelf -sW`), so the calls stay real.

### Deferrals (wave32 behavior; code not changed)
- `warp-bvh-flat-loop-slower-on-gfx942` (open): measured on wave32, section 6.
- `warp-cpu-blocks-debug-broadcast-assert` (open): the same host assertion and the same 29 crashed cases in the debug tile run, section 2; host code, independent of the GPU.
- `warp-struct-sort-texture-field-not-shuffled` (closed by jeff during this round): the same counts on wave32, section 5.
Nothing in this round failed, so no ROCm defect is suspected and no comparison with the warp-1.14 to 1.17 deferrals was needed.

### Native and build files touched in this round (for the nvcc check)
None. No fork commit; the mi355 check and the V100 check at `5c5d62d4` still describe the tree.

### Surface accounting
Moved `owed` -> `covered` (15), each with its evidence: `feature:segment-offset-validation`, `feature:sparse`, `feature:apic-bsr-topology` (B.1/B.3, wave64 and wave32, cache on and off); `feature:device-textures`, `feature:texture-int32-rejection`, `test:texture`, `test:texture-compiler` (software sampler on gfx942, hardware sampler on gfx1100, the V100 run); `feature:func-inline-hint`, `test:func-inline`; `feature:composite-slot-atomics`, `feature:deterministic-mode`, `test:deterministic`; `feature:geometry-module`, `test:geometry-module`; `feature:libmathdx-replacement` (C.6 measured on gfx942, the Cholesky and matmul tile tests passing on wave32 in both modes). Left `owed`: `device:tile-wavefront-width` and `test:tile` (C.1's proof also names gfx950, release and debug mode, not yet run); `feature:bvh-mesh-hashgrid` (jeff's open BVH decision); `runtime:device-compile-predicate`, `feature:cpu-blocks`, `test:cpu-blocks`, `feature:cub-to-hipcub`, `library:warp-native-aot` (Windows, Phase 4); the rest as session 3 left them. `surface.py check warp-1.18`: fully accounted for (78 owed, 25 covered, 11 scoped out).

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). Phase 2's wave32 part and Phase 1's owed wave32 runs are done with no change needed. Open: jeff's ruling on the BVH loop (now measured on both wave widths) and on the CPU-block debug assertion deferral; C.1's gfx950 run (release and debug tiles); Phases 3 to 6.

### Scripts
`agent_space/probes/delaunay_race.py` (`python delaunay_race.py <device> <seeds> <repeats> <n> [<n> ...]`):
```python
import sys

import numpy as np

import warp as wp
import warp.geometry

wp.config.log_level = getattr(wp, "LOG_WARNING", 30)
wp.init()
dev, seeds, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sizes = [int(s) for s in sys.argv[4:]] or [40]


def grid(n, jitter, seed):
    xs, ys = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    p = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    rng = np.random.default_rng(seed)
    inner = (xs.ravel() > 0) & (xs.ravel() < n) & (ys.ravel() > 0) & (ys.ravel() < n)
    p[inner] += rng.uniform(-jitter, jitter, size=(int(inner.sum()), 2)).astype(np.float32)
    vid = lambda i, j: i * (n + 1) + j
    t = []
    for i in range(n):
        for j in range(n):
            bl, br, tr, tl = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            t += [[bl, br, tr], [bl, tr, tl]]
    return p, np.array(t, dtype=np.int32)


def canon(tris):
    return sorted(tuple(np.roll(t, -int(np.argmin(t)))) for t in tris.tolist())


def valid(p, tris):
    a = p[tris[:, 0]]; b = p[tris[:, 1]]; c = p[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    if (area <= 0).any():
        return "non-positive area"
    edges = {}
    for ti, t in enumerate(tris.tolist()):
        for j in range(3):
            e = (min(t[(j + 1) % 3], t[(j + 2) % 3]), max(t[(j + 1) % 3], t[(j + 2) % 3]))
            edges.setdefault(e, []).append((ti, j))
    for e, inc in edges.items():
        if len(inc) > 2:
            return "non-manifold"
        if len(inc) == 2:
            (t0, _), (t1, a1) = inc
            A, B, C = (p[k].astype(np.float64) for k in tris[t0]); D = p[tris[t1][a1]].astype(np.float64)
            m = np.array([[A[0]-D[0], A[1]-D[1], (A[0]-D[0])**2+(A[1]-D[1])**2],
                          [B[0]-D[0], B[1]-D[1], (B[0]-D[0])**2+(B[1]-D[1])**2],
                          [C[0]-D[0], C[1]-D[1], (C[0]-D[0])**2+(C[1]-D[1])**2]])
            if np.linalg.det(m) > 1e-9:
                return "not Delaunay"
    return None


bad = 0
total = 0
for n in sizes:
    for seed in range(seeds):
        p, t = grid(n, 0.3, seed)
        pc = wp.array(p, dtype=wp.vec2, device="cpu"); tc = wp.array(t, dtype=wp.int32, device="cpu")
        fc = int(warp.geometry.delaunay_edge_flip(pc, tc).numpy()[0])
        ref = canon(tc.numpy())
        for r in range(reps):
            pg = wp.array(p, dtype=wp.vec2, device=dev); tg = wp.array(t, dtype=wp.int32, device=dev)
            fg = int(warp.geometry.delaunay_edge_flip(pg, tg).numpy()[0])
            out = tg.numpy()
            err = valid(p, out)
            same = canon(out) == ref
            again = int(warp.geometry.delaunay_edge_flip(pg, tg).numpy()[0])
            total += 1
            if err or not same or again != 0:
                bad += 1
                print(f"BAD n={n} seed={seed} rep={r}: {err} same_as_cpu={same} flips gpu={fg} cpu={fc} second_pass={again}", flush=True)
    print(f"n={n}: {seeds} seeds x {reps} repeats done", flush=True)
print(f"RESULT {wp.__version__} {dev}: {total - bad} of {total} runs match the CPU triangulation and are valid Delaunay")
```

`agent_space/mkscratch.py <copy>/warp/native/bvh.h` replaces the text from `    // A single flat loop: every iteration` up to `// Per-kind public iterators.` with warp-1.17's `while (query.count) { ... } return false; }` body from `release/1.17.0.amd0:warp/native/bvh.h`, with `query.primitive_counter` spelled `query.prim_cur` (1.18's constructor initializes it to 0).

`agent_space/probes/inline_tiles.py` (`ROCM_ROOT=<rocm root> python inline_tiles.py <release|debug>`):
```python
import glob, os, subprocess, sys

import numpy as np

import warp as wp

wp.config.mode = sys.argv[1]
wp.init()
dev = "cuda:0"
N = 256


@wp.func(inline=False)
def ool_row_sum(a: wp.array2d[float], row: int) -> float:
    t = wp.tile_load(a[row], shape=N, storage="shared")
    t2 = wp.tile_map(wp.mul, t, t)
    s = wp.tile_reduce(wp.add, t2)
    return s[0]


@wp.func(inline=False)
def ool_row_sorted_min(a: wp.array2d[float], row: int) -> float:
    k = wp.tile_load(a[row], shape=N, storage="shared")
    v = wp.tile_arange(N, dtype=int, storage="shared")
    wp.tile_sort(k, v)
    return k[0] + float(v[0]) * 0.0


@wp.kernel
def kern(a: wp.array2d[float], out_sum: wp.array[float], out_min: wp.array[float]):
    row = wp.tid()
    s = ool_row_sum(a, row)
    m = ool_row_sorted_min(a, row)
    out_sum[row] = s
    out_min[row] = m


rng = np.random.default_rng(3)
x = rng.standard_normal((8, N)).astype(np.float32)
a = wp.array(x, device=dev)
ok = True
for bd in (32, 64, 128, 256):
    s = wp.zeros(8, dtype=float, device=dev); m = wp.zeros(8, dtype=float, device=dev)
    wp.launch_tiled(kern, dim=8, inputs=[a, s, m], block_dim=bd, device=dev)
    good = np.allclose(s.numpy(), (x * x).sum(1), rtol=1e-4) and np.array_equal(m.numpy(), x.min(1))
    ok &= good
    print(sys.argv[1], "block_dim", bd, "correct", good, flush=True)
nm = os.path.join(os.environ["ROCM_ROOT"], "lib/llvm/bin/llvm-readelf")
for f in glob.glob(os.path.join(os.environ["WARP_CACHE_PATH"], "**", "*.hsaco"), recursive=True):
    syms = subprocess.run([nm, "-sW", f], capture_output=True, text=True).stdout
    funcs = sorted({l.split()[-1] for l in syms.splitlines() if "FUNC" in l and "ool_row" in l})
    print(os.path.basename(f), "out-of-line symbols:", funcs)
print("RESULT", "ok" if ok else "WRONG")
```

## Ruling: BVH query loop on AMD GPUs

jeff, 2026-12-17: (b). On HIP, `bvh_query_next_impl` keeps 1.17's loop body behind the HIP device-compile predicate; CUDA keeps upstream 1.18's flat loop (GH-1840). Reason: upstream's loop makes per-thread BVH queries 31 to 53 percent slower on gfx942 and 24 to 60 percent slower on gfx1100, and 1.17's loop restores 1.17's speed exactly on both (porting session 3, C.5; wave32 round, section 6). The loop is unchanged in upstream 1.20, so the change carries through 1.19 and 1.20. Proof owed: the BVH and mesh tests and the benchmark on gfx942 and gfx1100, then the nvcc check.

## Porting session 5 (2026-12-17, linux-gfx942 MI300X, porter): the BVH loop ruling

Requested by jeff: implement "Ruling: BVH query loop on AMD GPUs" (deferral `warp-bvh-flat-loop-slower-on-gfx942`, decided `now`) as one `[ROCm]` commit at `5c5d62d4`, keeping CUDA's preprocessed output identical to pristine 1.18 apart from `__LINE__` and keeping 1.18's flattened stack index, `__ldg` loads and sphere and capsule kinds right on HIP; prove it on gfx942 with the BVH and mesh tests in release and debug mode and with upstream's two benchmarks against the 1.17 release wheel and the previous head. The wave32 run is a separate job. Two MI300X (`gfx942:sramecc+:xnack-`); dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (single-GPU runs used one of the two); `amd-smi process -g 0 1` empty at the start, and both GPUs at 0 % activity before the benchmarks. Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <seconds> <python args>`, the source tree first on `PYTHONPATH`, or `TREE=<dir>`). Lock taken with `set-state warp-1.18 linux-gfx942 porting` (nobody held it; `porting_released` by linux-gfx1100).

**Verdict: done on gfx942.** `5daf7903` puts 1.17's loop body in `bvh_query_next_impl` for HIP device compiles only. Per-thread AABB and sphere queries are back at 1.17's speed. Ray queries are 19 % faster than at the head but still 6 % slower than 1.17 (sphere 2 %), and that remainder is 1.18's GH-1864 stack index, which must stay (section 3). Every test passes in both modes, and the hit sets are unchanged for every query kind, leaf size and builder.

### Environment
- New job directory: ROCm 10.2.0 into the job venv with session 1's pip command (`--ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" ruff==0.15.20 clang-format==22.1.5`; `python -m rocm_sdk version` 10.2.0); `usd-core` 26.11 and `nlopt` 2.11.0, then `numpy==1.26.4` again (session 2's note). Fork clone as in session 1 (`GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 ...`, local `release-1.17`, `release-1.18`, `release/1.17.0.amd0`, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.18`).
- Build (`agent_space/build.sh`: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 56 --no-rocm-rpath`, under `utils/timeit.sh warp-1.18 compile`) at `5c5d62d4` and with the change: "Warp build succeeded" both times, the same 44 warning lines (the known `nodiscard` set).
- Trees compared: the 1.17 release wheel (`warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, copied from session 3's job directory on this host, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486`, the released file, unpacked to `agent_space/w117`); the head `5c5d62d4` (`agent_space/head`, a copy of the built package before the edit); the new tree (the fork clone at `5daf7903`); and session 3's `scratchbvh` (head package with 1.17's loop and plain loads, copied from that job directory).

### 1. The change (`5daf7903`, `warp/native/bvh.h` +67/-0)
`bvh_query_next_impl` now reads `#if defined(__HIP_DEVICE_COMPILE__)` <1.17's loop> `#else` <upstream's flat loop, unchanged> `#endif`. The HIP body is 1.17's `while (query.count)` loop with `query.prim_cur` standing in for 1.17's `primitive_counter` (1.18's constructor sets it to 0, which is the value 1.17's `bvh_query()` set before the first call; `prim_end` stays unused on HIP), including 1.17's reset of the counter on inner nodes. It keeps 1.18's read-only loads: `bvh_load_int` for primitive indices and `bvh_load_vec3` for AABB item bounds, as the flat loop has them (on HIP `__ldg` is a plain load from `hip_ldg.h`), and `bvh_load_node` for nodes, as both loops do. The single-primitive fast path and `bvh_query_test<QUERY_KIND>` (AABB, ray, capsule, sphere) are shared. Nothing else changed: `bvh_query()` with GH-1864's flattened stack index, `bvh_query_next_dynamic`, `iter_cmp`, the tiled queries and `mesh.h` (whose own flat loop made per-thread mesh queries faster, session 3) are untouched. clang-format 22.1.5 clean.

**Non-HIP view.** Removing the `#if defined(__HIP_DEVICE_COMPILE__)` block, its `#else` and its `#endif` from the new `bvh.h` gives exactly `git show 5c5d62d4:warp/native/bvh.h` (67 lines removed, compared in Python; no other preprocessor line inside the HIP block). So nvcc, NVRTC and every host compile (the CPU kernels of a ROCm build included) see the head's text, and only line numbers after `bvh.h:587` move (+66 for the flat loop's own lines, +67 after the function). The mi355 check below confirms this for CUDA.

Commit body: rationale with the numbers of sections 2 and 3, "Authored with Claude.", Test Plan in fences, `Signed-off-by`, no `Co-Authored-By`. `jargon.py --port warp-1.18`: clean. `prose.py` on the message: clean. `audit-commits warp-1.18`: the same 152 lines as session 1, none on `5daf7903`. Pushed `5c5d62d4..5daf7903` to `release/1.18.0.amd0` (plain push); `advance-head warp-1.18 5daf7903c2ecfa319e349e8b5621bd6adfda0ca2`. Integrity (`git status --porcelain --untracked-files=no`): empty.

### 2. Benchmarks (`benchmark_bvh.py`, `benchmark_mesh.py`, identical in 1.17 and 1.18)
Copied from the tree to `agent_space/probes`; `agent_space/bench.sh <round>` runs both on each tree; three rounds, `HIP_VISIBLE_DEVICES=1`, ms (each cell: rounds 1, 2, 3):

| query | 1.17 wheel | head `5c5d62d4` | new `5daf7903` | session 3 scratch |
|---|---|---|---|---|
| BVH AABB, per thread | 0.854, 0.854, 0.854 | 1.306, 1.307, 1.305 | **0.848, 0.847, 0.848** | 0.842, 0.843, 0.842 |
| BVH ray, per thread | 0.950, 0.951, 0.949 | 1.239, 1.240, 1.240 | **1.007, 1.008, 1.008** | 1.008, 1.008, 1.008 |
| BVH sphere, per thread | 1.316, 1.315, 1.316 | 1.866, 1.867, 1.866 | **1.340, 1.341, 1.340** | 1.340, 1.341, 1.340 |
| BVH AABB tiled, block_dim 32 / 256 | 0.039-0.041 / 0.028-0.029 (all four trees) | | | |
| BVH ray tiled, block_dim 32 / 256 | 0.050-0.051 / 0.023 | 0.050 / 0.023 | 0.050 / 0.023 | 0.050 / 0.023 |
| mesh AABB, per thread | 3.220, 3.218, 3.221 | 2.822, 2.822, 2.819 | 2.821, 2.821, 2.824 | 2.823, 2.824, 2.819 |
| mesh AABB tiled, block_dim 32-256 | 0.091-0.110 (rounds 2, 3; round 1 0.121-0.285) | 0.094-0.119 | 0.089-0.110 | 0.090-0.110 |

Against the head: AABB -35 %, ray -19 %, sphere -28 %. Against 1.17: AABB -0.7 %, ray +6.1 %, sphere +1.8 %. The new tree matches the scratch tree within 0.7 %, so 1.18's load helpers in the HIP loop cost nothing measurable. Tiled BVH queries and the mesh query (both outside `bvh_query_next_impl`) are unchanged. The 1.17 wheel's round 1 tiled mesh rows (0.187-0.285 ms) were a one-off: rounds 2 and 3 agree with the other trees. **Hit counts:** every run's tiled-vs-per-thread check passed with the same averages in all four trees (BVH AABB 34.9, ray 16.9; mesh AABB 235.8). Sphere hits are not counted by the benchmark; section 4 covers them.

### 3. Where the remaining ray and sphere difference comes from
`intersect.h` and `bvh_query_test` are byte-identical between the 1.17 wheel and the new tree. A copy of the new tree with only GH-1864's index reverted (`query.stack.ptr = &stack[threadIdx.x];` in `bvh_query()`, `agent_space/exp_tid`, measurement only, never committed), two rounds: AABB 0.859, 0.858; **ray 0.950, 0.950; sphere 1.317, 1.316**, exactly 1.17's numbers. So the loop's cost is fully recovered, and the remaining +6 % ray and +2 % sphere is the price of 1.18's flattened multidimensional thread index (`threadIdx.y/z`, `blockDim.x/y` read per query), which the ruling keeps and section 5 shows is needed. For jeff, not acted on: a cheaper HIP spelling of that index (for example, skipping the `y`/`z` terms when the launch is one-dimensional, which Warp's own launches always are) could recover the rest; it would be a second HIP-only change to code the ruling did not cover.

### 4. Hit sets of every query kind (`agent_space/probes/bvh_hits.py`, below)
20000 random boxes (the last 50 duplicate the first 50, so packed leaves hold identical bounds), 4096 queries; per query the hit count, the sum of the indices and the sum of their squares. Reference: the CPU device (upstream's flat loop, host compile) with an SAH tree; its AABB and sphere results equal a NumPy brute force. Compared exactly on `cuda:0` for the builders `sah`, `median`, `lbvh` at `leaf_size` 1, 2, 4, 8 (12 trees): AABB, ray with a finite `max_dist`, ray with the default, capsule (`max_dist` 1.0, with 64 axis-aligned directions), sphere, a kind-erased AABB-or-sphere query, a kind-erased ray-or-capsule query (the loop shape the warp-1.17 DFA jump-threading miscompile hit), and a closest-hit ray that shrinks `max_dist` while iterating (compared by its nearest entry distance).

| run | result |
|---|---|
| release, seeds 1, 2, 3 | all 12 trees x 8 kinds identical to the CPU; `RESULT ok` |
| debug (`wp.config.mode = "debug"`; the code object has `.debug_info`, the release one none), seeds 2, 3 | the same; `RESULT ok` |
| **mutation:** the new tree with the HIP loop's leaf re-push removed (`agent_space/mut`) | leaf size 1 identical; every leaf size 2, 4, 8 case differs for every kind and builder (AABB hits 90623 / 46539 / 23612 against 122275); `RESULT WRONG` |

The mutation shows the probe runs the HIP loop and catches a wrong packed-leaf walk. The DFA jump-threading pass is still off for every hipRTC compile in this tree (`warp.cu:5295`, `-enable-dfa-jump-thread=false`, the 1.17 ruling; warp-1.17's deferral `rocm-llvm-dfa-jump-threading-miscompile` is closed as superseded by llvm#237917), and the kind-erased cases pass with it off.

### 5. 1.18's flattened stack index on HIP (`agent_space/md`, below)
1.18 added the index for external kernels with multidimensional blocks (GH-1864; no upstream test). `md_query.hip` includes a tree's `warp/native/aot.h` and `bvh.h` with `WP_TILE_BLOCK_DIM` 64 and runs scalar AABB and sphere queries from an external kernel with an 8x4x2 or a 64x1x1 block, so all 64 threads of a block traverse at once; built with the SDK's `clang++ -x hip --offload-arch=gfx942 -O3 -std=c++17 -shared -fPIC` and loaded by `md_query.py` through ctypes, which builds a `wp.Bvh` on `cuda:0` (leaf size 1 and 4), passes `bvh.id`, and compares with a Warp kernel on the same queries:

| headers / Warp | result |
|---|---|
| new tree | 8 of 8 cases identical to Warp's kernel (AABB 124890 hits, sphere 119644), 1D and 3D blocks |
| head `5c5d62d4` | the same |
| 1.17 wheel (stack indexed by `threadIdx.x` only; control) | 1D blocks right; 3D blocks: 3772 of 4096 AABB and 3669 of 4096 sphere queries wrong (11468 and 10606 hits), then error 700 (illegal memory access) |

So the check catches stack aliasing, and the new HIP loop keeps 1.18's per-thread stack right.

### 6. Tests (library at `5daf7903`)
- **Release**, both GPUs: `HSA_ENABLE_SDMA=0 python -m warp.tests -s autodetect --maxjobs 16 -k warp.tests.tile. -k warp.tests.geometry. -k warp.tests.test_apic_mesh.` -> **Ran 2137 tests in 242 s, OK (skipped=35)**, no `Warp CUDA error` line. Geometry 635 pass / 2 skip (`TestDelaunay.test_flip_graph_capture_cuda_*`, conditional graph nodes); tile 1449 / 33 (MathDx, the 64 KiB guards, NVRTC, as session 3); `test_apic_mesh.py` 18 / 0. Per file: `test_bvh.py` 54 (the tiled BVH queries, `test_bvh_query_runtime_kind`, `test_bvh_query_erased_func_param` included), `test_grouped_bvh.py` 19, `test_mesh.py` 23, `test_mesh_query_aabb.py` 45 (the tiled mesh queries included), `test_mesh_query_point.py` 13, `test_mesh_query_ray.py` 16, `test_swept_volume.py` 48, `test_sparse_marching_cubes.py` 63, all pass, no mesh-query skip (`usd-core` installed). The same counts as session 3 at `5c5d62d4`.
- **Debug**, one GPU: `HIP_VISIBLE_DEVICES=1 python -m warp.tests -s autodetect --maxjobs 12 --warp-debug -k warp.tests.geometry. -k warp.tests.test_apic_mesh.` -> **Ran 445 tests in 443 s, OK (skipped=1)** (the Delaunay graph-capture case), no `Warp CUDA error` line; `test_bvh.py` 37, `test_grouped_bvh.py` 13, `test_mesh*.py` 16 + 31 + 9 + 11, `test_apic_mesh.py` 12. The tile files contain no BVH or mesh query and `5daf7903` changes nothing they compile on the GPU outside `bvh_query_next_impl`, so their debug run (session 3, `5c5d62d4`) was not repeated.

### Native and build files touched in this round (for the nvcc check)
- `warp/native/bvh.h` (`5daf7903`): one `#if defined(__HIP_DEVICE_COMPILE__)` block added inside `bvh_query_next_impl`, before upstream's loop, and its `#endif` after it. Expected on CUDA: the 28 preprocessed units equal `5c5d62d4`'s after `__LINE__` normalization (values after `bvh.h:587` move by 66 inside the function and 67 after it), and NVRTC output for a per-thread BVH query kernel is unchanged. Run `cuda_pp.sh` at `5c5d62d4` and `5daf7903` with `ndiff.sh`, plus the nvcc build.

### Surface accounting
Unchanged: `feature:bvh-mesh-hashgrid` stays `owed` until the wave32 run of this round's tests and benchmarks and the nvcc check. No other item is affected.

### Deferral
`warp-bvh-flat-loop-slower-on-gfx942` stays `open` (decided `now`): the code is in, the gfx1100 proof and the nvcc check are still owed. Mark it `done` after both.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). Next: the wave32 run of the same tests and benchmarks on gfx1100 (expected per-thread numbers about 1.17's: session 4's scratch tree gave 0.393 / 0.426 / 0.613 ms against the head's 0.629 / 0.559 / 0.774); the mi355 nvcc check above; jeff's call on whether to pursue section 3's remaining ray and sphere cost.

### Scripts
`agent_space/bench.sh <round>` (`TREES` overrides the tree list):
```bash
#!/bin/bash
A=<job>/moat/agent_space
r=$1
for t in ${TREES:-w117 head new scratchbvh}; do
  case $t in new) T=<job>/moat/projects/warp-1.18/src;; *) T=$A/$t;; esac
  for b in bvh mesh; do
    (cd $A/probes && TREE=$T $A/run.sh bench_${b}_${t}_r$r 900 benchmark_$b.py)
  done
done
```

`agent_space/probes/bvh_hits.py` (`python bvh_hits.py <device> [seed] [debug]`):
```python
# Per-thread BVH queries of every kind, on a GPU and on the CPU (upstream's host loop), compared
# hit set for hit set, plus brute force for AABB and sphere. Usage: python bvh_hits.py <device> [seed] [debug]
import sys

import numpy as np

import warp as wp

dev = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
if "debug" in sys.argv[3:]:
    wp.config.mode = "debug"
wp.init()

NB, NQ = 20000, 4096
rng = np.random.default_rng(seed)
c = rng.uniform(0.0, 10.0, (NB, 3)).astype(np.float32)
e = rng.uniform(0.02, 0.4, (NB, 3)).astype(np.float32)
lo_np, hi_np = c - e, c + e
# a few duplicated boxes so packed leaves hold identical bounds
lo_np[-50:], hi_np[-50:] = lo_np[:50], hi_np[:50]
qc = rng.uniform(-0.5, 10.5, (NQ, 3)).astype(np.float32)
qe = rng.uniform(0.05, 0.8, (NQ, 3)).astype(np.float32)
qd = rng.normal(size=(NQ, 3)).astype(np.float32)
qd /= np.linalg.norm(qd, axis=1, keepdims=True)
qd[:64] = [1.0, 0.0, 0.0]  # axis-aligned rays for the robust capsule slab test
qr = rng.uniform(0.05, 0.6, NQ).astype(np.float32)
qmax = rng.uniform(1.0, 8.0, NQ).astype(np.float32)


@wp.func
def acc(i: int, cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64], t: int):
    cnt[t] = cnt[t] + 1
    s1[t] = s1[t] + wp.int64(i)
    s2[t] = s2[t] + wp.int64(i) * wp.int64(i)


@wp.kernel
def k_aabb(bvh: wp.uint64, qc: wp.array[wp.vec3], qe: wp.array[wp.vec3], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    t = wp.tid()
    q = wp.bvh_query_aabb(bvh, qc[t] - qe[t], qc[t] + qe[t])
    i = int(0)
    while wp.bvh_query_next(q, i):
        acc(i, cnt, s1, s2, t)


@wp.kernel
def k_ray(bvh: wp.uint64, qc: wp.array[wp.vec3], qd: wp.array[wp.vec3], qmax: wp.array[float], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    t = wp.tid()
    q = wp.bvh_query_ray(bvh, qc[t], qd[t])
    i = int(0)
    while wp.bvh_query_next(q, i, qmax[t]):
        acc(i, cnt, s1, s2, t)


@wp.kernel
def k_ray_inf(bvh: wp.uint64, qc: wp.array[wp.vec3], qd: wp.array[wp.vec3], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    t = wp.tid()
    q = wp.bvh_query_ray(bvh, qc[t], qd[t])
    i = int(0)
    while wp.bvh_query_next(q, i):
        acc(i, cnt, s1, s2, t)


@wp.kernel
def k_capsule(bvh: wp.uint64, qc: wp.array[wp.vec3], qd: wp.array[wp.vec3], qr: wp.array[float], qmax: wp.array[float], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    t = wp.tid()
    q = wp.bvh_query_capsule(bvh, qc[t], qd[t] * qmax[t], qr[t])
    i = int(0)
    while wp.bvh_query_next(q, i, 1.0):
        acc(i, cnt, s1, s2, t)


@wp.kernel
def k_sphere(bvh: wp.uint64, qc: wp.array[wp.vec3], qr: wp.array[float], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    t = wp.tid()
    q = wp.bvh_query_sphere(bvh, qc[t], qr[t])
    i = int(0)
    while wp.bvh_query_next(q, i):
        acc(i, cnt, s1, s2, t)


@wp.kernel
def k_dynamic(bvh: wp.uint64, qc: wp.array[wp.vec3], qe: wp.array[wp.vec3], qr: wp.array[float], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    # the kind is only known at run time: even threads AABB, odd threads sphere
    t = wp.tid()
    q = wp.bvh_query_aabb(bvh, qc[t] - qe[t], qc[t] + qe[t])
    if t % 2 == 1:
        q = wp.bvh_query_sphere(bvh, qc[t], qr[t])
    i = int(0)
    while wp.bvh_query_next(q, i):
        acc(i, cnt, s1, s2, t)


@wp.kernel
def k_dynamic_ray(bvh: wp.uint64, qc: wp.array[wp.vec3], qd: wp.array[wp.vec3], qr: wp.array[float], qmax: wp.array[float], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    # kind-erased ray or capsule, the shape of the loop the DFA jump threading miscompile hit
    t = wp.tid()
    q = wp.bvh_query_ray(bvh, qc[t], qd[t] * qmax[t])
    if t % 3 == 1:
        q = wp.bvh_query_capsule(bvh, qc[t], qd[t] * qmax[t], qr[t])
    i = int(0)
    while wp.bvh_query_next(q, i, 1.0):
        acc(i, cnt, s1, s2, t)


@wp.func
def ray_entry(o: wp.vec3, d: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> float:
    tmin = float(-1.0e30)
    tmax = float(1.0e30)
    for a in range(3):
        if d[a] != 0.0:
            t1 = (lo[a] - o[a]) / d[a]
            t2 = (hi[a] - o[a]) / d[a]
            tmin = wp.max(tmin, wp.min(t1, t2))
            tmax = wp.min(tmax, wp.max(t1, t2))
        elif o[a] < lo[a] or o[a] > hi[a]:
            return 1.0e30
    if tmax < wp.max(tmin, 0.0):
        return 1.0e30
    return wp.max(tmin, 0.0)


@wp.kernel
def k_closest(bvh: wp.uint64, qc: wp.array[wp.vec3], qd: wp.array[wp.vec3], lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], cnt: wp.array[int], s1: wp.array[wp.int64], s2: wp.array[wp.int64]):
    # shrink max_dist while iterating (the closest-hit pattern); s1 holds the nearest entry distance in 1e-4 units
    t = wp.tid()
    q = wp.bvh_query_ray(bvh, qc[t], qd[t])
    i = int(0)
    best = float(1.0e30)
    while wp.bvh_query_next(q, i, best):
        d = ray_entry(qc[t], qd[t], lo[i], hi[i])
        if d < best:
            best = d
        cnt[t] = cnt[t] + 1
    s1[t] = wp.int64(wp.min(best, 1.0e6) * 1.0e4)


def run(device, ctor, leaf):
    lo = wp.array(lo_np, dtype=wp.vec3, device=device)
    hi = wp.array(hi_np, dtype=wp.vec3, device=device)
    bvh = wp.Bvh(lo, hi, constructor=ctor, leaf_size=leaf)
    A = lambda x, dt: wp.array(x, dtype=dt, device=device)  # noqa: E731
    qcv, qev, qdv, qrv, qmv = A(qc, wp.vec3), A(qe, wp.vec3), A(qd, wp.vec3), A(qr, float), A(qmax, float)
    cases = {
        "aabb": (k_aabb, [bvh.id, qcv, qev]),
        "ray": (k_ray, [bvh.id, qcv, qdv, qmv]),
        "ray_inf": (k_ray_inf, [bvh.id, qcv, qdv]),
        "capsule": (k_capsule, [bvh.id, qcv, qdv, qrv, qmv]),
        "sphere": (k_sphere, [bvh.id, qcv, qrv]),
        "dynamic": (k_dynamic, [bvh.id, qcv, qev, qrv]),
        "dynamic_ray": (k_dynamic_ray, [bvh.id, qcv, qdv, qrv, qmv]),
        "closest": (k_closest, [bvh.id, qcv, qdv, lo, hi]),
    }
    out = {}
    for name, (k, args) in cases.items():
        cnt = wp.zeros(NQ, dtype=int, device=device)
        s1 = wp.zeros(NQ, dtype=wp.int64, device=device)
        s2 = wp.zeros(NQ, dtype=wp.int64, device=device)
        wp.launch(k, dim=NQ, inputs=[*args, cnt, s1, s2], device=device)
        out[name] = np.stack([cnt.numpy().astype(np.int64), s1.numpy(), s2.numpy()])
    return out


def brute():
    ql, qh = qc - qe, qc + qe
    res = {}
    ov = np.all((ql[:, None, :] <= hi_np[None]) & (qh[:, None, :] >= lo_np[None]), axis=2)
    res["aabb"] = ov
    cl = np.clip(qc[:, None, :], lo_np[None], hi_np[None])
    d2 = np.sum((cl - qc[:, None, :]) ** 2, axis=2)
    res["sphere"] = d2 <= (qr[:, None] ** 2)
    out = {}
    for k, m in res.items():
        idx = np.arange(NB, dtype=np.int64)
        out[k] = np.stack([m.sum(1), (m * idx).sum(1), (m * idx * idx).sum(1)])
    return out


bf = brute()
ok = True
ref = run("cpu", "sah", 1)
for k in ("aabb", "sphere"):
    good = np.array_equal(ref[k], bf[k])
    ok &= good
    print(f"cpu sah leaf 1 {k:8s} vs brute force: {'same' if good else 'DIFFERENT'}")
ctors = ["sah", "median"] + (["lbvh"] if dev != "cpu" else [])
for ctor in ctors:
    for leaf in (1, 2, 4, 8):
        r = run(dev, ctor, leaf)
        line = []
        for k in r:
            # closest: compare the nearest distance only (the visit count depends on traversal order)
            same = np.abs(r[k][1] - ref[k][1]).max() <= 2 if k == "closest" else np.array_equal(r[k], ref[k])
            ok &= same
            line.append(f"{k}={'ok' if same else 'DIFF'}")
        tot = {k: int(r[k][0].sum()) for k in ("aabb", "ray", "capsule", "sphere")}
        print(f"{dev} {ctor:6s} leaf {leaf}: {' '.join(line)}  hits {tot}")
print("RESULT", "ok" if ok else "WRONG")
```

`agent_space/md/md_query.hip` (build: `clang++ -x hip --rocm-path=<rocm root> --offload-arch=gfx942 -O3 -std=c++17 -shared -fPIC -I<tree>/warp/native -o md_<tag>.so md_query.hip`):
```cpp
// Scalar BVH queries from an external kernel with a 3D thread block (8 x 4 x 2 = 64 threads, the
// same count as WP_TILE_BLOCK_DIM) or a 1D block of 64. Built against a tree's warp/native headers.
#define WP_TILE_BLOCK_DIM 64
#include "aot.h"
#include "bvh.h"

template <int KIND>
__global__ void md_query(uint64_t id, const wp::vec3* qc, const wp::vec3* qe, int n, int* cnt, long long* sum)
{
    const int lin = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int t = blockIdx.x * 64 + lin;
    const bool active = t < n;
    const int tq = active ? t : 0;
    wp::bvh_query_t q = KIND == 0 ? wp::bvh_query_aabb(id, qc[tq] - qe[tq], qc[tq] + qe[tq], -1)
                                  : wp::bvh_query_sphere(id, qc[tq], qe[tq][0], -1);
    int idx = 0, c = 0;
    long long s = 0;
    bool more = true;
    // every thread of the block traverses at once, so aliased stacks would corrupt each other
    while (more) {
        more = KIND == 0 ? wp::bvh_query_next(q, idx, FLT_MAX) : wp::bvh_query_sphere_next(q, idx, FLT_MAX);
        if (more) {
            c++;
            s += idx;
        }
    }
    if (active) {
        cnt[t] = c;
        sum[t] = s;
    }
}

extern "C" int launch(int kind, int three_d, uint64_t id, const void* qc, const void* qe, int n, int* cnt, long long* sum)
{
    dim3 block = three_d ? dim3(8, 4, 2) : dim3(64, 1, 1);
    dim3 grid((n + 63) / 64);
    if (kind == 0)
        md_query<0><<<grid, block>>>(id, (const wp::vec3*)qc, (const wp::vec3*)qe, n, cnt, sum);
    else
        md_query<1><<<grid, block>>>(id, (const wp::vec3*)qc, (const wp::vec3*)qe, n, cnt, sum);
    hipError_t e = hipDeviceSynchronize();
    return e == hipSuccess ? (int)hipGetLastError() : (int)e;
}
```

`agent_space/md/md_query.py` (`TREE=<tree> run.sh <label> 600 md_query.py <md_tag.so>`):
```python
# Load md_<tag>.so and compare its 1D and 3D block results with a Warp kernel's. Usage: python md_query.py <so>
import ctypes
import sys

import numpy as np

import warp as wp

lib = ctypes.CDLL(sys.argv[1])
lib.launch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
wp.init()
dev = "cuda:0"
NB, NQ = 20000, 4096
rng = np.random.default_rng(3)
c = rng.uniform(0.0, 10.0, (NB, 3)).astype(np.float32)
e = rng.uniform(0.02, 0.4, (NB, 3)).astype(np.float32)
qc = wp.array(rng.uniform(-0.5, 10.5, (NQ, 3)).astype(np.float32), dtype=wp.vec3, device=dev)
qe = wp.array(rng.uniform(0.05, 0.8, (NQ, 3)).astype(np.float32), dtype=wp.vec3, device=dev)


@wp.kernel
def ref_k(bvh: wp.uint64, kind: int, qc: wp.array[wp.vec3], qe: wp.array[wp.vec3], cnt: wp.array[int], s: wp.array[wp.int64]):
    t = wp.tid()
    i = int(0)
    if kind == 0:
        q = wp.bvh_query_aabb(bvh, qc[t] - qe[t], qc[t] + qe[t])
        while wp.bvh_query_next(q, i):
            cnt[t] += 1
            s[t] += wp.int64(i)
    else:
        q2 = wp.bvh_query_sphere(bvh, qc[t], qe[t][0])
        while wp.bvh_query_next(q2, i):
            cnt[t] += 1
            s[t] += wp.int64(i)


ok = True
for leaf in (1, 4):
    bvh = wp.Bvh(wp.array(c - e, dtype=wp.vec3, device=dev), wp.array(c + e, dtype=wp.vec3, device=dev), leaf_size=leaf)
    for kind in (0, 1):
        rc_ = wp.zeros(NQ, dtype=int, device=dev)
        rs = wp.zeros(NQ, dtype=wp.int64, device=dev)
        wp.launch(ref_k, dim=NQ, inputs=[bvh.id, kind, qc, qe, rc_, rs], device=dev)
        ref = (rc_.numpy(), rs.numpy())
        for three_d in (0, 1):
            cnt = wp.zeros(NQ, dtype=wp.int32, device=dev)
            s = wp.zeros(NQ, dtype=wp.int64, device=dev)
            wp.synchronize_device(dev)
            err = lib.launch(kind, three_d, bvh.id, qc.ptr, qe.ptr, NQ, cnt.ptr, s.ptr)
            bad = int(np.sum((cnt.numpy() != ref[0]) | (s.numpy() != ref[1])))
            ok &= err == 0 and bad == 0
            print(f"leaf {leaf} {'aabb  ' if kind == 0 else 'sphere'} block {'8x4x2' if three_d else '64x1x1'}: err {err}, queries differing from Warp's own kernel: {bad} of {NQ}, hits {int(cnt.numpy().sum())} (Warp {int(ref[0].sum())})")
print("RESULT", "ok" if ok else "WRONG")
```

## Phase 3 check (linux-gfx950), 5daf7903

2026-12-17, requested by jeff Daily: plan.md's Phase 3 needs full suites on more than one arch, and a porter on gfx1100 holds the lock. Not a porter round: orient run only to sync, no lock taken (the lock stays with linux-gfx1100), no stage or platform change, nothing pushed to the fork, fork not edited. Host: mi355 fleet host, two AMD Instinct MI355X (`gfx950:sramecc+:xnack-`, 288 GiB, `max_shared_memory_per_block` 163840), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (one-GPU runs used `0`); `amd-smi process -g 0 1` empty and both GPUs at 0 % activity before the runs. Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <seconds> <python args>`, the source tree first on `PYTHONPATH`, under `utils/timeit.sh warp-1.18 test`).

**Verdict: one failure that is not known, so the check stops here.** The int32-key segmented sort cases new in 1.18 (`test_segmented_sort_pairs_invalid_ranges`, `..._invalid_inferred_range`, `TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range`) fail on gfx950 on both GPUs, deterministically (alone 3 of 3 each). Cause, from a standalone hipCUB probe and rocPRIM's config tables: on gfx950 rocPRIM sorts 32-bit int keys in 7-bit passes (5 passes), so the sort ends in the DoubleBuffer's alternate half, and Warp's copy of all `n` elements from `d_keys.Current()` (upstream code) brings back stale alternate-half data wherever no segment covers an element. gfx942 and gfx1100 use 8-bit passes (4 passes), so the result stays in the primary half and the same tests pass there. Everything else requested passed: tiles in release and debug mode, geometry, texture (one known load intermittent), and both full suites apart from these cases. The 64 KiB-budget tile skips all run and pass on the 160 KiB device. Nothing was changed in the fork. Details and the probe are below; the decision is jeff's.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17, ROCm 10.1.0 linked from the image): session 1's pip command with the gfx950 device package (`pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx950]==10.2.0" ruff==0.15.20 clang-format==22.1.5`); `python -m rocm_sdk version` 10.2.0; `usd-core` 26.11 and `nlopt` 2.11.0, then `numpy==1.26.4` again (session 2's note). Compiler `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`.
- Fresh clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, detached at `5daf7903c2ecfa319e349e8b5621bd6adfda0ca2` (= `origin/release/1.18.0.amd0`), `git lfs pull`, LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`, `protect-fork warp-1.18`.
- Build (`utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx950 -j 32 --no-rocm-rpath` -> "Warp build succeeded", 44 warning lines (the known `nodiscard` `hipError_t` set). Banner: `Warp 1.18.0+rocm10.2.amd0`, ROCm 10.2, HIP runtime 7.17, both `"AMD Instinct MI355X" (288 GiB, gfx950:sramecc+:xnack-, mempool enabled)`, `CUDA peer access: Supported fully (all-directional)`.
- Integrity (`git -C projects/warp-1.18/src status --porcelain --untracked-files=no`): empty after the build and at the end.

### Results (library at `5daf7903`)
`python -m warp.tests -s autodetect ...`:

| run | result |
|---|---|
| `-p "test_tile*.py" --maxjobs 16`, both GPUs | **Ran 1482 tests in 136.2 s, OK (skipped=25)**, 0 `Warp CUDA error` lines. Skips: MathDx 24 (16 "not built with MathDx", 8 "MathDx is not enabled"), NVRTC 1. gfx942 (session 3) and gfx1100 (session 4) ran the same 1482 with 33 skips: the 8 budget skips below now pass |
| `-p "test_tile*.py" --maxjobs 12 --warp-debug --fallback-on-crash`, one GPU | Ran 1021 in 333.2 s: 979 pass, 13 skip (MathDx 12, NVRTC 1), 29 crashed, all in `test_tile_struct.py`: the host assertion `thread_idx >= 0 && thread_idx < WP_TILE_BLOCK_DIM` from `test_tile_struct_constructor_assign_stack_cpu` (deferral `warp-cpu-blocks-debug-broadcast-assert`, upstream, CPU only), as on gfx942 and gfx1100. 0 error lines |
| `test_tile_struct.py` in debug mode without that one case (`agent_space/probes/run_except.py debug warp.tests.tile.test_tile_struct test_tile_struct_constructor_assign_stack_cpu`, one GPU) | **Ran 28, OK** (its `gfx950` code objects carry `.debug_info`, so the mode took). Debug total: **1007 pass, 13 skip, the one upstream CPU case left out**; gfx942/gfx1100: 1003 pass, 17 skip |
| geometry, each file alone, `-p <file> --maxjobs 16`, both GPUs | test_bvh 54, test_delaunay 48 (skipped=2, `test_flip_graph_capture_cuda_*`, conditional graph nodes), test_grouped_bvh 19, test_hash_grid 65, test_marching_cubes 36, test_mesh 23, test_mesh_query_aabb 45, test_mesh_query_point 13, test_mesh_query_ray 16, test_sparse_marching_cubes 63, test_swept_volume 48, test_volume 123, test_volume_validation 44, test_volume_write 40: **all OK**, no mesh-query skip, 0 error lines |
| `cuda/test_texture.py`, both GPUs | Ran 221 in 140.6 s, FAILED (errors=1, skipped=9): `test_texture_sample_rejects_32bit_int_cuda_1` (route `struct`, `uint32`), its trapping subprocess hit the 120 s limit. **Alone 3 of 3 OK** (3.9, 4.1, 4.1 s): the known load intermittent (session 3). Skips: the 9 "No suitable devices" hardware texture cases, as on gfx942 |
| `cuda/test_texture_compiler.py`, both GPUs | Ran 56, OK |
| full default suite, `--maxjobs 16`, one GPU | Ran 9459 tests in 461.2 s, **FAILED (failures=6, skipped=149)**: the segmented sort cases below. 13 error lines (7 x 906, 3 x 719, 2 x 1, 1 x 2), the same 13 as warp-1.17's gfx950 check |
| full default suite, `--maxjobs 16`, both GPUs | Ran 13767 tests in 700.1 s, **FAILED (failures=12, errors=1, skipped=198)**: the segmented sort cases below on `cuda_0` and `cuda_1`, plus the same `test_texture_sample_rejects_32bit_int_cuda_1` timeout (known, above). 27 error lines (14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900), the same set as session 1's gfx942 suite |

Both full-suite skip lists hold only recorded reasons (conditional graph nodes and pause/resume, the 1.14 ruling; MathDx; NVRTC; "No suitable devices" texture-hardware cases; JAX too old, Matplotlib, torch, rmm; one-GPU gates in the one-GPU run; the HIP graph and mempool-access gates). No skip names a shared-memory budget. **Not done:** the two-GPU suite ran without the validators' `check_p2p()` override (`warp._src.utils.check_p2p = lambda: True`), so its 13 "Peer-to-Peer transfers not supported" cases skipped although the banner reports peer access fully supported; that override run is owed.

### 64 KiB-budget tile skips that run on gfx950
Every `skip_if_shared_memory_exceeded` case runs and passes on both GPUs in the release run and on `cuda_0` in the debug run (needs = dynamic + `4 * block_dim + 1024`; `shared_memory_fits` True for each on this device):

| test | needs (bytes) | gfx942 / gfx1100 | gfx950 |
|---|---|---|---|
| `TestTileView.test_tile_assign_2d` (block 32) | 66688 | skip | pass |
| `TestTileReduce.test_tile_reduce_axis_lengths_33_to_256` (block 64) | 66816 | skip | pass |
| `TestTileReduce.test_tile_reduce_axis_lengths_33_to_256_single_warp` (block 32) | 66688 | skip | pass |
| `TestTileSharedMemory.test_tile_shared_memory_supports_64_kib_allocation` (block 256) | 67584 | skip | pass |

Also `test_tile_matmul_fragment_shapes_float64` keeps its (32, 64, 32) shape here (83328 bytes with block 96; on a 64 KiB device it is dropped by a `continue`, without a skip) and passes on both GPUs in both modes. Also passing in both modes: `test_tile_sort_radix_path_cuda_*`, `test_tile_reduce_struct_texture_field{,_single_warp}_cuda_*`.

### The failure: int32 segmented sorts on gfx950
Failing cases (all with int32 keys; every float32 subtest passes):
- `TestUtils.test_segmented_sort_pairs_invalid_ranges_cuda_{0,1}`, subtests `key_type=int` with `(start, end)` = `(-2, -1)`, `(-2, 0)`, `(4, 5)`, `(3, 2)`: the 20-element storage comes back `[0 1 2 3 8 9 10 11 8 9 ...]` where it should be unchanged (`[0 1 ... 19]`). The sort view is storage `[4:8]`; `8 9 10 11` is its alternate half.
- `TestUtils.test_segmented_sort_pairs_invalid_inferred_range_cuda_{0,1}`: offsets `(0, 2, 5)`, count 4: `keys[:4]` = `[1 2 0 0]`, expected `[1 2 4 3]`. The valid segment `[0, 2)` is sorted; the elements of the invalid segment come back as the alternate half's zeros.
- `TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range_cuda_{0,1}`: keys `[0 0 0 0 0 0 0 0]`, expected `[4 3 2 1 0 0 0 0]`.

Each fails alone 3 of 3 on `cuda_0` and on `cuda_1` (`python -m unittest <id>`; logs `agent_space/logs/alone_*`), so this is not load. These tests are new in 1.18, which is why warp-1.17's gfx950 check (full suite OK) did not see it. Nothing in warp-1.14 to 1.17's notes or deferrals, or in this project's, mentions it.

**Probe** (`agent_space/probes/segsort/segsort_selector.hip`, below): Warp's call, `hipcub::DeviceSegmentedRadixSort::SortPairs` on `hipcub::DoubleBuffer<int>` keys and values, `n` 4, one segment, `begin_bit` 0, keys `[4 5 6 7]` with alternate half `[8 9 10 11]`; prints the selector and both halves. Built with the SDK's `hipcc -O2 --offload-arch=gfx950 -std=c++17`, run on `cuda:1` (`HIP_VISIBLE_DEVICES=1`):

| segment | end_bit 32 | 8 | 16 | 24 |
|---|---|---|---|---|
| empty `[0, 0)` | selector **1**, alternate `[8 9 10 11]` | 0 | **1**, `[8 9 10 11]` | 0 |
| `[0, 2)` | selector **1**, alternate `[4 5 10 11]` | 0 | **1**, `[4 5 10 11]` | 0 |
| `[0, 4)` | selector **1**, alternate `[4 5 6 7]` | 0 | **1**, `[4 5 6 7]` | 0 |

The selector is odd exactly when `ceil(end_bit / 7)` is odd (32 -> 5 passes, 16 -> 3, 24 -> 4, 8 -> 2), and the alternate half is never written outside the segments. Warp's `segmented_sort_pairs_device` (`warp/native/sort.cu`, int and float overloads) then runs `if (d_keys.Current() != keys) wp_memcpy_d2d(..., keys, d_keys.Current(), sizeof(int) * n)` (and the same for values), copying all `n` elements, so every element outside a segment takes the alternate half's stale value. That copy is upstream 1.18 code: `git diff origin/release-1.18 5daf7903 -- warp/native/sort.cu` adds only the HIP offset functor, the capture side allocation and the float bit-range path.

rocPRIM 10.2's tuned configs (`include/rocprim/device/detail/config/device_segmented_radix_sort.hpp`), `radix_bits` for int keys with int values: 8 on gfx942, gfx1100, gfx1200, gfx1201 and gfx906; 7 on gfx908, gfx90a and gfx1030. gfx950 has no tuned table, and the generic target falls back to gfx908's config, so it gets 7 bits; this agrees with the probe. float keys with int values use 8 bits on gfx908 and gfx942, which is why the float subtests pass here. So the same failure is expected on gfx90a and gfx1030, and on any other arch without a tuned table (gfx1151, gfx1250); none of those was run here.

Reading of rocPRIM: CUB documents that, for segmented sorts, elements outside the segments are neither read nor written, and that the DoubleBuffer selector says which half holds the sorted segments. rocPRIM's output above fits that contract. So this does not look like a ROCm defect; it looks like upstream Warp's copy-back assuming the elements outside the segments are the same in both halves, which holds only when the pass count is even. Not checked: CUB's pass count for this case on NVIDIA. No V100 run covered `test_utils.py`'s segmented cases (the V100 check at `5c5d62d4` ran the tile, texture and inline files). Impact beyond the tests: on gfx950 any int32-key `wp.utils.segmented_sort_pairs` whose segments do not cover `[0, n)` (gaps, empty or invalid segments) overwrites the uncovered elements with scratch data. Sorts whose segments cover everything are correct, because each segment is written to the half the selector names.

For jeff (not acted on; the fork is unchanged): whether to fix the copy-back in shared code (copy only within segments, or seed the alternate half from the primary before the sort when `Current()` can differ), with a V100 run of the same cases first to see CUDA's parity, or to treat it as upstream behavior. It affects every AMD target whose pass count for the key width is odd.

### Known intermittents seen
- `TestTexture.test_texture_sample_rejects_32bit_int_cuda_1` (subprocess 120 s limit under load), once in the texture file run and once in the two-GPU suite; alone 3 of 3 OK. Session 3 named it.
- Not seen: the #16355 pool-off `TestAsync` copies, `test_radix_sort_pairs_*bit_range*`, `test_array_runtime_zero_step`, `test_devices_can_access_self_cuda_1`.

### Surface
No entry moved (a check, not a porter round). This is gfx950 evidence for `device:tile-wavefront-width` and `test:tile` (C.1's gfx950 run, release and debug), and it reopens `feature:segment-offset-validation` (B.1) for gfx950, pending jeff's decision above.

### Scripts
`agent_space/probes/segsort/segsort_selector.hip` (`hipcc -O2 --offload-arch=gfx950 -std=c++17 segsort_selector.hip -o segsort_selector`, then `LD_LIBRARY_PATH=$(python -m rocm_sdk path --root)/lib ./segsort_selector`):
```cpp
// hipCUB DeviceSegmentedRadixSort::SortPairs with DoubleBuffer, as Warp's sort.cu calls it (begin_bit 0, end_bit 32).
// Prints the selector after the call and both halves of the keys buffer, for an empty segment [0, 0) and a valid
// segment [0, 2). Usage: ./segsort_selector
#include <cstdio>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

static int run(const char* label, int seg_begin, int seg_end, int end_bit)
{
    const int n = 4;
    int h_keys[2 * n] = {4, 5, 6, 7, 8, 9, 10, 11};  // keys then the alternate half, as Warp's test lays them out
    int h_vals[2 * n] = {104, 105, 106, 107, 108, 109, 110, 111};
    int *d_keys, *d_vals, *d_begin, *d_end;
    CHECK(hipMalloc(&d_keys, sizeof(h_keys)));
    CHECK(hipMalloc(&d_vals, sizeof(h_vals)));
    CHECK(hipMalloc(&d_begin, sizeof(int)));
    CHECK(hipMalloc(&d_end, sizeof(int)));
    CHECK(hipMemcpy(d_keys, h_keys, sizeof(h_keys), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_vals, h_vals, sizeof(h_vals), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_begin, &seg_begin, sizeof(int), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_end, &seg_end, sizeof(int), hipMemcpyHostToDevice));
    hipcub::DoubleBuffer<int> k(d_keys, d_keys + n), v(d_vals, d_vals + n);
    size_t temp = 0;
    CHECK(hipcub::DeviceSegmentedRadixSort::SortPairs(nullptr, temp, k, v, n, 1, d_begin, d_end, 0, end_bit, 0));
    void* d_temp;
    CHECK(hipMalloc(&d_temp, temp));
    CHECK(hipcub::DeviceSegmentedRadixSort::SortPairs(d_temp, temp, k, v, n, 1, d_begin, d_end, 0, end_bit, 0));
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(h_keys, d_keys, sizeof(h_keys), hipMemcpyDeviceToHost));
    printf("%-26s end_bit %2d: keys.selector %d  buffer0 [%d %d %d %d]  buffer1 [%d %d %d %d]\n", label, end_bit,
           k.selector, h_keys[0], h_keys[1], h_keys[2], h_keys[3], h_keys[4], h_keys[5], h_keys[6], h_keys[7]);
    hipFree(d_temp); hipFree(d_keys); hipFree(d_vals); hipFree(d_begin); hipFree(d_end);
    return 0;
}

int main()
{
    hipDeviceProp_t p;
    hipGetDeviceProperties(&p, 0);
    printf("device %s\n", p.gcnArchName);
    for (int end_bit : {32, 8, 16, 24}) {
        run("empty segment [0,0)", 0, 0, end_bit);
        run("valid segment [0,2)", 0, 2, end_bit);
        run("valid segment [0,4)", 0, 4, end_bit);
    }
    return 0;
}
```

`agent_space/probes/run_except.py` (`python run_except.py <release|debug> <module> <method> [<method> ...]`):
```python
# Run one test module in the given mode, leaving out the named test methods.
import sys
import unittest

import warp as wp

mode, module, skip = sys.argv[1], sys.argv[2], set(sys.argv[3:])
wp.config.mode = mode
wp.init()
suite = unittest.defaultTestLoader.loadTestsFromName(module)


def flatten(s):
    for t in s:
        if isinstance(t, unittest.TestSuite):
            yield from flatten(t)
        else:
            yield t


kept = [t for t in flatten(suite) if t._testMethodName not in skip]
print(f"left out: {len(list(flatten(suite))) - len(kept)}")
res = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(kept))
sys.exit(0 if res.wasSuccessful() else 1)
```

## Phase 3 check (linux-gfx1201), 5daf7903

2026-12-17/18, requested by jeff Daily: plan.md's Phase 3 needs full suites on more than one arch, and a porter on gfx1100 holds the lock. Not a porter round: orient run only to sync, no lock taken, no stage or platform change, fork not edited and nothing pushed (clone push URL `DISABLED`). Every GPU run under `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, cwd outside the tree and a log watchdog (`agent_space/run.sh <label> <seconds> <python args>`, the source tree first on `PYTHONPATH`, under `utils/timeit.sh warp-1.18 test`).

**Verdict: stopped on a host fault, not a port finding.** On this host the HIP runtime segfaults at initialization in about one process start in three. It does so with ROCm 10.1 and 10.2 alike, without Warp (a bare `hipGetDeviceCount` from ctypes), and with no GPU visible. The crashed processes then often hang in the host's apport core pipe. The full default suite on one GPU and on two GPUs was **not run**, because neither its results nor the required reruns alone can be trusted here. What did run and pass at `5daf7903`: the tile files in release mode, the tile files in debug mode (one subprocess timeout, OK alone 3 of 3), the geometry files (twice), and the three int32 segmented-sort cases that fail on gfx950 (3 of 3 each). The texture files ran but were wrecked by the crashes (below). No failure seen here points at the port.

### Host and pin
- The host has two AMD Radeon RX 9070 XT (gfx1201, wave32, 16 GiB, 64 KiB shared memory per block): HIP 0 = `e3:00.0` (amd-smi GPU 1), HIP 1 = `c3:00.0` (amd-smi GPU 0). Threadripper PRO 7965WX, 24 cores; `MAX_JOBS=12` from the dispatcher.
- **The dispatcher pinned `HIP_VISIBLE_DEVICES=2,3`, which names no device on this host**: `hipGetDeviceCount` returned 100 (no device) and 0. Another fleet job (`pytorch-pr200946-recheck`) pinned HIP 0, so the one-GPU runs here used `HIP_VISIBLE_DEVICES=1`, the only card left. That job ended at about 00:40. The two-GPU suite would have used `0,1`; it was not run (verdict). For the dispatcher: this host's pins are `0` and `1`.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17, ROCm 10.1.0 linked from the image): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1201]==10.2.0" usd-core nlopt py-spy build` -> `python -m rocm_sdk version` 10.2.0, `usd-core` 26.11, `nlopt` 2.11.0. **numpy trap:** after that install, `pip list` said numpy 1.26.4 but `site-packages/numpy` held 2.4.6's files (both dist-info directories present; scipy 1.10.1 warned, nlopt failed to import with `numpy._globals has no attribute _signature_descriptor`). Fixed by deleting `numpy`, `numpy.libs` and both dist-info directories, then `pip install --no-deps numpy==1.26.4`; afterwards nlopt's `LD_MMA` on `x @ x` converges (-7.4e-163).
- git-lfs 3.4.1 from its GitHub release (`git-lfs-linux-amd64-v3.4.1.tar.gz`, sha256 `1772dc260961db27958088740b7e9ecebf945abad8c2d504d412448f53faf147`) in `agent_space/bin`, since the image has none.
- Fresh clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, `git checkout 5daf7903c2ecfa319e349e8b5621bd6adfda0ca2`, push URL `DISABLED`, `git lfs pull`, `git lfs fsck` OK.
- Build (`agent_space/build.sh` under `utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1201 --no-rocm-rpath -j 12` -> "Warp build succeeded", 40 `hipError_t` `nodiscard` warnings (the known set). Banner: `Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `"cuda:0" : "AMD Radeon RX 9070 XT" (16 GiB, gfx1201, mempool enabled)`, `Device.arch` 120.
- Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty at the end (needs git-lfs on PATH, or the LFS clean filter fails).

### Results (library at `5daf7903`, `HIP_VISIBLE_DEVICES=1`, `python -m warp.tests -s autodetect ...`)
| run | result |
|---|---|
| `-p "test_tile*.py" --maxjobs 4` | **Ran 1021 in 204.1 s, OK (skipped=17)**, 0 `Warp CUDA error` lines |
| `-p "test_tile*.py" --maxjobs 4 --warp-debug`, every tile file except `test_tile_struct.py` (`-k warp.tests.tile.<file>.` per file) | Ran 992 in 300.2 s, FAILED (errors=1, skipped=17), 0 error lines; the error is `TestTileSharedMemory.test_tile_shared_mem_cpu_limit_cpu` (below) |
| `test_tile_struct.py` in debug mode without `test_tile_struct_constructor_assign_stack_cpu` (`agent_space/run_except.py debug warp.tests.tile.test_tile_struct test_tile_struct_constructor_assign_stack_cpu`) | **Ran 28, OK** |
| `--maxjobs 4 -k warp.tests.geometry.` (detached, twice) | **Ran 433 in 31.7 s, OK (skipped=1)** both times; the skip is `TestDelaunay.test_flip_graph_capture_cuda_0` (conditional graph nodes) |
| `-p test_grouped_bvh.py`, `--maxjobs 1` and `4`, and once more later | Ran 13, OK, all three times (three other starts hung with no output, see host fault) |
| `-p test_hash_grid.py --maxjobs 4` | Ran 46, OK |
| `--maxjobs 4 --fallback-on-crash -k warp.tests.cuda.test_texture` | Ran 177 (of 288), FAILED (failures=2, errors=28, skipped=1): the process pool broke, 8 processes died of SIGSEGV, all 28 errors are "Process crashed or was terminated unexpectedly" in `TestTextureCompiler`, and the two failures are `test_texture_sample_rejects_32bit_int_cpu` with an empty child stderr. Host fault, not rerun |
| the three int32 segmented-sort cases that fail on gfx950 (`TestUtils.test_segmented_sort_pairs_invalid_ranges_cuda_0`, `..._invalid_inferred_range_cuda_0`, `TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range_cuda_0`), each alone with `python -m unittest -v` | **OK 3 of 3 each**; 4 of the 9 runs needed a second start (startup crash) |
| full default suite, one GPU (`--maxjobs 4`) and two GPUs | **not run** (host fault) |

- Tile skips, both modes: MathDx 8 + 4, the 64 KiB budget 4 (66688 x2, 66816, 67584 bytes needed), NVRTC 1, the counts gfx1100 (session 4) and gfx942 (session 3) give for one GPU. Debug mode in all: 974 + 28 pass, 17 skip, the one upstream CPU case left out, 1 error. Passing in both modes: `test_tile_sort_radix_path_cuda_0`, both `test_tile_reduce_struct_texture_field*`, every `*_single_warp` case that fits, `test_tile_shared_memory.py`, `test_tile_composite_row.py`, `test_tile_low_precision_stack.py`.
- `test_tile_shared_mem_cpu_limit_cpu` (debug run): its child process (`run_python_subprocess(..., timeout=60, hide_gpu=True)`) timed out after 60 s with no output. Alone (`-m warp.tests -s autodetect --warp-debug -k <id>`): OK 3 of 3, 2.1 to 2.2 s. The child initializes the HIP runtime too (`hide_gpu` sets only `CUDA_VISIBLE_DEVICES`), so this fits the host fault: a child that crashes at init and then sits in the core pipe. A repeat debug tile run hit the same way in `test_tile_shared_mem_cpu_limit_cpu`, four `test_tile_oob.py` subprocess cases and `test_tile_sort_surviving_lane_heap_backed_cpu_cpu`, and then stalled; it was stopped and is not counted.
- The plan's named intermittents live in the full suite, which did not run, so none can be confirmed or excluded here. `test_texture_sample_rejects_32bit_int` is the load intermittent session 3 named, but its `_cpu` failures here come with crashed processes and are not that case.
- `5daf7903`'s BVH loop on wave32: `test_bvh.py` (in the geometry runs), `test_grouped_bvh.py` and the mesh query files pass on gfx1201; no benchmark was run here (the gfx1100 porter round owns it).

### Host fault: HIP initialization segfaults (not the port, not a new ROCm defect)
Probe `agent_space/hipinit.py` (below): load `libamdhip64.so.7` from a ROCm root with ctypes, call `hipGetDeviceCount`, print. Loops of `timeout -s KILL 30 python -I hipinit.py <root>`, counting non-zero exits:

| condition | bad starts |
|---|---|
| plain `python -I -c 'import ctypes; ctypes.CDLL("libc.so.6")'` | 0 of 30 |
| ROCm 10.2 (job venv), `HIP_VISIBLE_DEVICES=` | 8 of 30 |
| ROCm 10.2, `HIP_VISIBLE_DEVICES=1` | 7 of 30, then 11 of 30 |
| ROCm 10.1 (the image's `/opt/python-3.11-venv` `_rocm_sdk_core`), `HIP_VISIBLE_DEVICES=1` | 5 of 30 |
| ROCm 10.2, `GLIBC_TUNABLES=glibc.pthread.rseq=0` | 10 of 30 |
| ROCm 10.2, `ROCR_VISIBLE_DEVICES=0` / `=1` (HSA sees one card) | 9 of 30 / 7 of 30 |
| ROCm 10.2, both cards, after the other fleet job ended (host idle) | 13 of 40 |

- Each bad start is exit 139 (SIGSEGV), with no output. Under gdb the process is reported as "terminated with signal SIGSEGV" without gdb ever stopping on the signal, so there is no stack; the kernel log is not readable from the container and there is no `strace`.
- `/proc/sys/kernel/core_pattern` is `|/usr/share/apport/apport ...` (`core_pipe_limit` 10). `ulimit -c 0` does not stop a piped core dump, so a crashed process often stays a zombie with live threads (`Zl`; the main thread is gone and the 47 OpenBLAS `blas_thread_server` threads wait in `futex_wait_queue`; `/proc/<pid>/stat` field 52 = 11) until it is SIGKILLed. That is what made runner starts, pool workers and test subprocesses here hang with no output: the first geometry run (two suites never reported, both worker processes in futex waits), three runner starts of `test_grouped_bvh.py` and two of the geometry group (no output at all, even with `PYTHONUNBUFFERED=1`), and the debug tile subprocess timeouts. One more geometry start, run from the tool shell's background, ended in a `KeyboardInterrupt` inside `wp_mesh_create_device` after one minute; its source is unknown, and every later run was started with `setsid` and stdin from `/dev/null`. The last runs used a reaper in `run.sh` that SIGKILLs such zombies of its own run (13 reaped, all exit code 11), which turns the hang into a crash the runner reports.
- `c3:00.0` (HIP 1) showed `USED_VRAM` 739 MB at the start, then 3246, 3375, 4031 and finally 5699 MB with no process of this container alive and 3 % activity. During the first geometry stall it showed 100 % `GFX_ACTIVITY` for over ten minutes. The other job's plan (`pytorch-pr200946-recheck-cf23142-gfx1201.md`, "Host problem: processes hang in HIP init") records the same zombie-at-init hang with PyTorch builds on ROCm 10.1 (about 1 in 10 starts), calls it the hang the earlier job saw, and saw processes from another container holding its GPU at 100 %. So the fault predates this check and is not caused by Warp.
- Earlier lines checked: no warp-1.14 to 1.17 note and no `deferred.json` entry describes a crash at HIP init; warp-1.15's gfx1201 segfaults are `hipGraphLaunch` across two GPUs without peer access, a different defect. ROCm 10.1 and 10.2 crash alike, and other jobs on this host see the same hang, so nothing here is filed as a ROCm defect.
- No reset was possible: the container has no `/sys/kernel/debug/dri` and no sudo.

### For jeff
1. The gfx1201 host needs attention before any more GPU validation there: HIP init segfaults in about a third of process starts (no Warp involved), crashed processes hang in the apport core pipe, and `c3:00.0` holds about 5.7 GB of VRAM with no process in this container. A per-card `amdgpu_gpu_recover` on `c3:00.0` (from the host, after checking no other container uses it) or a host reboot is the next step, then `agent_space/hipinit.py` 30 times should give 0 bad starts.
2. The dispatcher pinned `2,3` on a host with two GPUs; this host's pins are `0` and `1`.
3. Still owed from this check on a healthy host at `5daf7903`: the texture files, the full default suite on one GPU (`--maxjobs 4`, rerun OOM failures alone) and on two (`HIP_VISIBLE_DEVICES=0,1`), and the debug tile run once more.

### For validators (added)
- On a host whose `core_pattern` pipes to apport, `ulimit -c 0` does not stop core dumps; a crashing child (including the tests that abort a child on purpose) can sit as a zombie with live threads and turn into a test timeout or a stalled pool. Look for `Zl` processes whose `/proc/<pid>/stat` field 52 is 11 or 6 before calling such a timeout a finding.
- Check `agent_space/hipinit.py`-style init (30 bare starts) on a host before a long suite when unexplained startup hangs appear.

### Scripts
`agent_space/hipinit.py` (`python -I hipinit.py <rocm root>`):
```python
import ctypes, glob, sys
lib = ctypes.CDLL(glob.glob(sys.argv[1] + "/lib/libamdhip64.so.7")[0])
n = ctypes.c_int()
print("rc", lib.hipGetDeviceCount(ctypes.byref(n)), "count", n.value, flush=True)
```
The reaper added to `agent_space/run.sh` (runs every 10 s while the test process lives; `$cache` is the run's `WARP_CACHE_PATH`):
```bash
reap() {
  for p in $(ps -eo pid,stat | awk '$2 ~ /^Z/ {print $1}'); do
    t=$(ls /proc/$p/task 2>/dev/null | sed -n 2p)
    [ -n "$t" ] || continue
    if tr '\0' '\n' < /proc/$p/task/$t/environ 2>/dev/null | grep -qx "WARP_CACHE_PATH=$cache"; then
      echo "$(date -Is) reaped pid $p exit_code=$(awk '{print $52}' /proc/$p/stat) threads=$(ls /proc/$p/task | wc -l)" >> "$log.reaped"
      kill -KILL $p
    fi
  done
}
```

## Porting session 6 (2026-12-17/18, linux-gfx1100 W7800, porter): BVH proof on wave32, Phase 3

Requested by jeff: first session 5's BVH proof on wave32 (the BVH, mesh and tile BVH tests in release and debug mode, upstream's BVH and mesh benchmarks against the 1.17 release wheel and `5c5d62d4`); then Phase 3 on this host (the full default suite on one GPU and on two, GL interop, the two-GPU session), every failure alone 3 times before calling it; fix only what is shown wrong. Two AMD Radeon Pro W7800 48GB (`gfx1100`, 64 KiB shared memory per block), dispatcher pin `HIP_VISIBLE_DEVICES=1,3` kept (HIP 1 = `46:00.0`, HIP 3 = `26:00.0`); other jobs used the host's other two GPUs, and `amd-smi process` showed nothing on ours before the runs. Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <seconds> <python args>`; `TREE=<dir>` puts a tree first on `PYTHONPATH`, an empty `TREE` imports the installed wheel), under `utils/timeit.sh warp-1.18 test`. Lock taken with `set-state warp-1.18 linux-gfx1100 porting` (nobody held it).

**Verdict: Phase 3 passes on gfx1100 at `5daf7903`, and the BVH proof is complete on wave32.** No failure, so nothing needed the alone reruns; no fork commit, no fork push, head unchanged. The full default suite passes from the installed wheel on one GPU and on two, the 15-file two-GPU session and the forced-p2p run pass, and GL buffer interop under GLX is zero-copy and matches the copy fallback. 1.17's loop puts per-thread BVH queries back at 1.17's speed on wave32, with no remainder on ray and sphere queries (gfx942 kept +6 % and +2 %). Phase 3 is **not** complete on every arch the plan names: gfx950 found the int32 segmented-sort failure (its section, jeff's decision), and gfx1201 ran no full suite (host fault).

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17): session 1's pip command with `device-gfx1100` (`--ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1100]==10.2.0" ruff==0.15.20 clang-format==22.1.5`; `python -m rocm_sdk version` 10.2.0); `usd-core` 26.11 and `nlopt` 2.11.0, then `numpy==1.26.4` again (`import numpy, nlopt, pxr` works, numpy 1.26.4); `pyglet` 2.1.19 for the GL runs.
- Fork clone as in session 1 (`GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 ...`, local `release-1.17`, `release-1.18`, `release/1.17.0.amd0`, tags, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.18`), at `5daf7903c2ecfa319e349e8b5621bd6adfda0ca2`.
- Build (`agent_space/build.sh` under `utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 16 --no-rocm-rpath` -> "Warp build succeeded", 44 warning lines (the known `nodiscard` set, as session 5).
- Wheel (`python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64` in the clone): `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 36,997,219 bytes, sha256 `ef754a0801839beda4b3f43191ea892d40db7fcf16d3fa45584ea0c430ce66a0` (gfx1100 only; evidence, not a release file). METADATA `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; `warp/bin/warp.so.rocm` = `10.2.0`; `readelf -d warp.so`: RUNPATH `$ORIGIN` only. Installed with `pip install --no-deps --force-reinstall`; every suite below imports it from site-packages, cwd `/tmp`.
- Trees for the BVH comparison: the 1.17 release wheel (`v1.17.0-amd0`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486`, unpacked to `agent_space/w117`, copied from session 4's job directory on this host); `head`, a copy of the built `5daf7903` package with `warp/native/bvh.h` from `git show 5c5d62d4:warp/native/bvh.h` (hipRTC compiles the query kernels from the package headers, `warp.so` is byte-identical, and `5c5d62d4..5daf7903` changes only the HIP block in `bvh.h`, so this is `5c5d62d4`'s HIP code); `new` (the clone at `5daf7903`); session 4's `scratchbvh` (1.17's loop with plain loads, built at `5c5d62d4` for gfx1100).
- Integrity (`git -C projects/warp-1.18/src status --porcelain --untracked-files=no`): empty after the build, the wheel and at the end.

### 1. BVH and mesh benchmarks on wave32 (`agent_space/bench.sh`, `HIP_VISIBLE_DEVICES=1`)
Upstream's `benchmark_bvh.py` and `benchmark_mesh.py`, every tree, three rounds; then three more rounds with nothing else of this job running (the first three overlapped the release test run on the other card). ms, quiet rounds 1-3 (first rounds in brackets where they differ by more than 2 %):

| query | 1.17 wheel | head `5c5d62d4` | new `5daf7903` | scratch (1.17 loop) |
|---|---|---|---|---|
| BVH AABB, per thread | 0.396, 0.403, 0.409 | 0.671, 0.632, 0.630 | **0.394, 0.394, 0.405** | 0.404, 0.395, 0.424 |
| BVH ray, per thread | 0.426, 0.439, 0.439 | 0.572, 0.558, 0.558 | **0.426, 0.425, 0.439** | 0.439, 0.425, 0.439 |
| BVH sphere, per thread | 0.611, 0.624, 0.623 | 0.788, 0.774, 0.774 | **0.613, 0.613, 0.626** | 0.626, 0.613, 0.626 |
| BVH AABB tiled, block_dim 32 / 256 | 0.032-0.034 / 0.023-0.026 | 0.032-0.034 / 0.023-0.025 | 0.032-0.034 / 0.023-0.025 | 0.032-0.035 / 0.023-0.025 |
| BVH ray tiled, block_dim 32 / 256 | 0.039-0.041 / 0.023-0.025 | 0.038-0.041 / 0.023-0.026 (one 0.097) | 0.038-0.041 / 0.023-0.025 | 0.038-0.041 / 0.023-0.025 |
| mesh AABB, per thread | 1.544, 1.546, 1.543 | 1.395, 1.532, 1.607 | 1.445, 1.445, 1.395 | 1.445, 1.396, 1.395 |
| mesh AABB tiled, block_dim 32-256 | 0.032-0.060 | 0.032-0.072 | 0.032-0.063 | 0.031-0.063 |

Against the head: AABB -37 %, ray -23 %, sphere -21 %. Against 1.17: within the run-to-run spread for all three kinds (the per-thread timings fall on a few repeated values, 0.425/0.426/0.439 for ray, in every tree). Unlike gfx942, where ray and sphere kept +6 % and +2 % from GH-1864's flattened stack index (session 5, section 3), gfx1100 shows no remainder. Tiled BVH queries and the mesh query (outside `bvh_query_next_impl`) are unchanged across the trees; the mesh per-thread query stays faster than 1.17, as in session 4. Every one of the 48 benchmark runs verified its tiled results (average hits AABB 34.9, ray 16.9, mesh 235.8, the same in every tree).

### 2. Hit sets and multidimensional blocks on wave32
- `agent_space/probes/bvh_hits.py` (session 5's script from these notes, unchanged): `cuda:0`, release seeds 1, 2, 3 and debug seeds 2, 3: **`RESULT ok` all five**; every builder (`sah`, `median`, `lbvh`) at leaf size 1, 2, 4, 8 matches the CPU for all eight query kinds (AABB, ray finite and default, capsule, sphere, the two kind-erased loops, closest hit); hits AABB 122275, ray 59248, capsule 461930, sphere 73358, as on gfx942.
- `agent_space/md/md_query.hip` (session 5's) built with the SDK's `clang++ -x hip --offload-arch=gfx1100 -O3 -std=c++17 -shared -fPIC` against each tree's headers: new tree and head **8 of 8 cases identical** to Warp's own kernel (AABB 124890, sphere 119644 hits) with 64x1x1 and 8x4x2 blocks; the 1.17 wheel's headers (control) right with 1D blocks and wrong with 3D blocks (3773 of 4096 AABB and 3670 of 4096 sphere queries differ), as on gfx942. So 1.18's per-thread stack index holds on wave32 with the HIP loop.

### 3. BVH, mesh and tile BVH tests (library at `5daf7903`, source tree, one GPU)
- **Release**, `HIP_VISIBLE_DEVICES=3 ... --maxjobs 12 -k warp.tests.tile. -k warp.tests.geometry. -k warp.tests.test_apic_mesh.`: **Ran 1466 tests in 254 s, OK (skipped=18)**, no `Warp CUDA error` line (session 5's set; one GPU, so no `cuda_1` cases).
- **Debug**, `--warp-debug -k warp.tests.geometry. -k warp.tests.test_apic_mesh.`, one GPU: **Ran 445 tests in 450 s, OK (skipped=1)** (the Delaunay graph-capture case), no error line; the same count as gfx942. The tile debug run of session 4 (`5c5d62d4`) was not repeated, for session 5's reason: the tile files compile no BVH query and `5daf7903` changes nothing else they compile.

### 4. Full default suite (installed wheel, `python -m warp.tests -s autodetect --maxjobs 8 --junit-report-xml ...`)
| run | devices | result |
|---|---|---|
| one GPU | HIP 1 | **Ran 9461 tests in 880.7 s, OK (skipped=145)**, 13 error lines (7 x 906, 3 x 719, 2 x 1, 1 x 2), the one-GPU set of warp-1.17's gfx1100 check |
| two GPUs, first attempt | HIP 1,3 | stopped by the runner at 3600 s ("timed out while running this test suite" for all 13730 uncollected tests). Before the stop, 10883 results had been printed, none a failure. Cause below; not a test failure |
| two GPUs, rerun | HIP 1,3 | **Ran 13779 tests in 1478.1 s, OK (skipped=198)**, 27 error lines (14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900), the set of session 1's gfx942 suite and warp-1.17's two-GPU gfx1100 validation; cases `cpu` 3031, `cuda_0` 3265, `cuda_1` 3128 |

- Skips (two-GPU run, junit), each with a recorded reason: 42 + 12 + 4 + 4 + 2 + 2 conditional graph nodes and pause/resume (1.14 ruling); 28 "No suitable devices"; 16 + 8 MathDx; 13 "Peer-to-Peer transfers not supported" (`check_p2p()` is False on this IOMMU host; the forced run below covers them); 10 JAX too old; 8 shared-memory budget (the 4 tile cases per device); 5 Matplotlib; 4 "cannot access CPU memory"; 4 warp-clang ASan; 3 PTX checks (C.4); 3 HIP multi-device graph instantiation; 2 each NVRTC, two-arch NVRTC, the cache OOM opt-in, cluster dims, HIP mempool access revocation, stream priority, torch missing, memory-measurement flakiness and the CPU-only copy/fill cases; 1 each rmm, the torch allocator, Windows-only, CPU-build-only, "Requires CUDA", the two peer/mempool-absent gates. The one-GPU run has the same reasons plus the one-GPU gates.
- **Known intermittents** ("For validators"): none appeared. Passing in the two-GPU suite: the 12 radix-sort bit-range cases and all 45 `radix_sort_pairs` cases, the 3590 `test_copy_*` cases (the #16355 pool-off copies included), the 8 `test_array_runtime_zero_step_*`, `test_devices_can_access_self_cuda_{0,1}`, both `test_tape_copy_adjoint_stream_cuda_*`, and `test_texture_sample_rejects_32bit_int_*` (cpu, cuda_0, cuda_1). The int32 segmented-sort cases that fail on gfx950 pass here on both devices (section 7).
- **The first two-GPU attempt.** Per test against the junit times of warp-1.17's two-GPU validation on this host (`rx7900-20261216-153118-warp117-val-prompt`), every stream and event synchronize was about 25 to 50 times slower (`test_stream_arg_synchronize_cuda_1` 21.6 s against 0.44 s; `test_streams.py` 234 s against 10.5 s in the two-GPU session that followed; `test_cuda_graph_alloc_transient_stream_cuda_0` 51.6 s against 1.7 s; `test_graph.py` 71 s against 8.8 s), so the queue did not drain in an hour and the 47 classes at its end (tile, examples, vec) never started. Then, with the host load average down from about 16 (another job's processes, none on our cards) to about 3: `test_stream_arg_synchronize_cuda_0` plus `test_stream_scope_wait_event_cuda_0` 0.85 s on 1.18 with both cards and with one, 1.9 s on the 1.17 wheel; `test_streams.py` through the runner on both cards 8.5 s twice, `test_graph.py` 5.5 s; and the full rerun above finished in 25 minutes. Transient host state, not 1.18 code; added to "For validators".

### 5. Two-GPU session (`agent_space/twogpu.sh`, warp-1.17's 15 files, one file per process, HIP 1,3, installed wheel)
| file | result | `cuda_1` ok | error lines |
|---|---|---|---|
| test_peer | Ran 5, OK (skipped=1) | 1 | 0 |
| test_mempool | Ran 12, OK (skipped=2) | 3 | 0 |
| test_multigpu | Ran 5, OK (skipped=2) | (multi-device) | 0 |
| test_streams | Ran 56, OK (skipped=4) (234 s, the slow period above; 8.5 s on rerun) | 24 | 15 (14 x 906, 1 x 900) |
| test_graph | Ran 78, OK (skipped=13) | 26 | 0 |
| test_ipc | Ran 8, OK | 4 | 0 |
| test_sparse | Ran 103, OK (skipped=1) | 36 | 0 |
| test_async | Ran 3533, OK (594.5 s) | (cross-device) | 0 |
| test_hip_alloc_cache | Ran 24, OK (skipped=2) | 10 | 2 (OOM test) |
| test_unified_memory | Ran 54, OK (skipped=12) | 16 | 0 |
| test_array_fill_capture | Ran 8, OK | 4 | 0 |
| test_capture_mode | Ran 6, OK | 3 | 0 |
| test_utils | Ran 169, OK (skipped=6) | 51 | 0 |
| test_kernel_attributes | Ran 39, OK (skipped=2) | 17 | 0 |
| test_devices | Ran 20, OK | 6 | 0 |

Against warp-1.17's session on this host: the same files and skip counts, with 1.18's added cases (`test_sparse` 97 -> 103, `test_utils` 138 -> 169, `cuda_1` 34 -> 36 and 41 -> 51). **Forced p2p** (`agent_space/p2p_forced.py`, warp-1.17's, `check_p2p` set to `lambda: True` before the modules import it; `test_multigpu`, `test_streams`, `test_unified_memory`, `test_graph`, `test_async`): **Ran 6510 tests in 102.5 s, OK (skipped=2810)**, 15 error lines (`test_streams`' set), the same as 1.17. Debug mode with two GPUs not run (deferral `hip-debug-module-load-hang-multi-gpu`).

### 6. GL interop under GLX (gfx1100)
The rx7900 host has only Xvfb (software), so warp-1.17's gfx1201 recipe was rebuilt in `agent_space/gl` (prepared by a helper agent of this session; its `README.txt` there has every command): 14 packages resolved from noble, noble-updates and noble-security `Packages.xz` and unpacked with `dpkg -x` into `agent_space/gl/root` (weston and libweston-13-0 13.0.0-4build3, xwayland 2:23.2.6-1ubuntu0.8, and the freerdp2, neatvnc, pipewire, seatd and similar libraries they need; this image already has the rest, 1.17's needed 141), nothing in the image's paths. Against 1.17's recipe: the image's own libEGL and Mesa 25.2.8 are used, and no xkbcomp shim is needed (the image has `xkbcomp` and the XKB data). `XDG_RUNTIME_DIR=/tmp/w118xdg`. `weston --backend=headless --renderer=gl` with Xwayland: `Using rendering device: /dev/dri/renderD131`, `GL renderer: AMD Radeon Pro W7800 48GB (radeonsi, navi31, LLVM 20.1.2, DRM 3.65, 6.8.0-149-generic)`, `xserver listening on display :0`. Clients `HIP_VISIBLE_DEVICES=3 DISPLAY=:0 DRI_PRIME=pci-0000_26_00_0`, source tree at `5daf7903`, warp-1.14's `gl_buffer.py`, `render.py`, `mesa_interop_info.py` unchanged (`agent_space/gl/gl_runs.sh`). `mesa_interop_info.py glx`: `ret 0 pci 0000:26:00.0 vendor 1002 device 7449`, the HIP device.

| run | result |
|---|---|
| `gl_buffer.py glx interop` (`fallback_to_copy=False`) | `NONE: resource True`; NONE, READ_ONLY, WRITE_DISCARD, REMAP all 0 / 0 mismatches; **RESULT PASS**, no warning, no `Warp CUDA error` |
| `gl_buffer.py glx fallback` | registers (interop path), **RESULT PASS** |
| `gl_buffer.py 0 fallback` (headless EGL, same card) | `resource False`, one copy-fallback `UserWarning`, 4 x `Warp CUDA error 1: invalid argument (wp_cuda_graphics_register_gl_buffer, warp.cu:6655)`, all cases 0 mismatches, **RESULT PASS** (HIP has no EGL interop, as before) |
| `render.py glx` (OpenGLRenderer, hidden `XlibWindow`, `get_pixels` into `cuda:0`, 3 frames) | `register_gl_buffer: {'registered': 8, 'failed': 0}`, frame means 0.7862 / 0.7833 / 0.7839 |
| `render.py 0` (headless EGL) | `{'registered': 0, 'failed': 8}` (copy fallback), the same frame means |

GLX and EGL frame 2: `np.array_equal` True, max abs diff 0, 73,618 of 76,800 pixels differ from the corner pixel; the frame means and pixel count equal warp-1.16's and 1.17's gfx1201 records of the same scene. So zero-copy GL buffer interop under GLX holds at `5daf7903` on gfx1100. 1.18's new `test_render_opengl.py` (index validation): Ran 10, OK with the GLX display and without one. Weston and Xwayland stopped afterwards.

### 7. The gfx950 int32 segmented-sort finding, seen from gfx1100
The gfx950 check's probe (`segsort_selector.hip` from its section, built with `hipcc -O2 --offload-arch=gfx1100 -std=c++17`, `HIP_VISIBLE_DEVICES=3`): for `end_bit` 32 the DoubleBuffer selector is **0** for an empty segment, `[0, 2)` and `[0, 4)`, and the alternate half is untouched; for `end_bit` 8 and 24 it is **1**, and for 16 it is 0. So gfx1100 sorts int keys in 8-bit passes, which agrees with rocPRIM's gfx1100 table in that section. Warp's `segmented_sort_pairs_device` always passes bits 0 to 32 (`sort.cu`, both overloads), and `wp.utils.segmented_sort_pairs` takes no bit range, so on gfx1100 the sort always ends in the primary half and the failing copy-back is never reached: the three int32 cases pass here on both devices in the two-GPU suite and session. Not fixed here: the fault is shown on gfx950, its cause is upstream's shared copy-back, and the fix and its NVIDIA parity run are jeff's decision (gfx950 section). For that decision: the same probe shows rocPRIM on gfx1100 also ends in the alternate half whenever the pass count is odd, so the copy-back is wrong on every arch for some key width; only Warp's fixed 32-bit range keeps it hidden on 8-bit-pass arches. gfx1151 (the Windows gate) has no tuned table either, so by the gfx950 section's reading it should fail the same three cases in Phase 4.

### Deferral
`warp-bvh-flat-loop-slower-on-gfx942` set to `done` (`deferred.py set-status ... done`): the ruling's code is in (`5daf7903`), with its proof on gfx942 (session 5), on gfx1100 (sections 1 to 3 here) and the mi355 nvcc check at `5daf7903` ("CUDA compile check (mi355), 5daf7903").

### Native and build files touched in this round (for the nvcc check)
None. No fork commit; the mi355 check at `5daf7903` describes the tree.

### Surface accounting
Moved `owed` -> `covered` (3): `feature:bvh-mesh-hashgrid` (1.17's loop on HIP: tests in both modes, hit sets and benchmarks on gfx942 and gfx1100, nvcc check at `5daf7903`), `feature:external-build-options` (GH-1864's multidimensional-block queries from an external kernel on gfx942 and gfx1100; the module build-option tests in the full suites at `5daf7903` on gfx1100 and gfx950), `test:render-opengl` (10 OK on gfx1100 with and without a GLX display; in the gfx950 full suites). Left `owed`, with what each still needs: `feature:gl-interop` (the plan's GLX row is gfx1201, whose host cannot run now; gfx1100's run above is the same code path); `test:warp-tests-default-suite`, `platform:wave32`, `platform:wave64`, `device:tile-wavefront-width`, `test:tile` (gfx1201's full suites and gfx950's segmented-sort decision, then the gate validations). Moved back `covered` -> `owed` (1): `feature:segment-offset-validation`, reopened by the gfx950 failure (its section), with the earlier evidence kept in the reason. `surface.py check warp-1.18`: fully accounted for (76 owed, 27 covered, 11 scoped out).

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). Phase 3 on the arches the plan names: **gfx1100 done** (this round); **gfx942** done in earlier rounds (Phase 0's full suite at `bf826edc`; Phases 1 and 2 and session 5 at later heads; no full suite at `5daf7903` there); **gfx950** ran its full suites at `5daf7903` with one non-intermittent failure (the int32 segmented sort, awaiting jeff); **gfx1201** ran no full suite (host HIP-init fault, its section's "For jeff"); the **V100** run is the coordinator's. So Phase 3 is not complete on every arch. Next: jeff's decision on the segmented-sort copy-back (and a V100 run of those cases first), the gfx1201 host repair and its full suites, the debug tiles and texture files there, and the coordinator's V100 run.

## Ruling: segmented sort copy-back (2026-12-21)

jeff, on the gfx950 finding in "Phase 3 check (linux-gfx950), 5daf7903": fix it in shared code for both backends: "The fix sounds generic enough, and since we aren't preparing an upstream PR for Warp I'm less concerned about breaking CUDA behavior here". So `segmented_sort_pairs_device` (`warp/native/sort.cu`, int and float overloads) must leave every element outside the segments unchanged whichever half the DoubleBuffer selector names, on HIP and CUDA alike; one commit without the `[ROCm]` prefix. Proof: the three failing tests on gfx950 (fail before, pass after), the segmented cases of `test_utils.py` and `test_apic.py` on gfx942, a cost measurement against the previous head, the nvcc check, and a V100 run of the same cases with the fork's CUDA build when the cluster is back (it was down for maintenance on 2026-12-21).


## Porting session 7 (2026-12-21, linux-gfx950 MI355X, porter): the segmented sort copy-back ruling

Fleet job on the mi355 host, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept. Inside this container `cuda:0` is BDF 75:00 and `cuda:1` is 05:00 (amd-smi's GPUs 3 and 0); both carried another container's work at 94 to 100 % GFX activity during this round, so timings were interleaved and repeated (below). Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh`, below). Lock taken with `set-state warp-1.18 linux-gfx950 porting` (no earlier holder; `porting` was null). Nothing in warp-1.14 to 1.17's notes or deferrals covers this copy-back (searched `segmented`, `DoubleBuffer`, `selector`); no ROCm defect is claimed: rocPRIM honors the segmented-sort contract, the defect was Warp's copy-back.

**Result: fork `67342f9f` "Copy back only the segments after a segmented sort" (shared code, no `[ROCm]` prefix, `warp/native/sort.cu` +70/-10), pushed to `release/1.18.0.amd0`; `advance-head` done.** The three gfx950 failures fail at `5daf7903` and pass at `67342f9f` on both GPUs; the default suite on one GPU is OK.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx950]==10.2.0"`, then `usd-core==26.11 nlopt==2.11.0`, then `numpy==1.26.4` again; `clang-format==22.1.5`. `python -m rocm_sdk version` 10.2.0.
- Fresh clone `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, `git lfs pull`, LFS `pre-push` moved to `pre-push.lfs-original`, `protect-fork warp-1.18`. `jargon.py --port` needs a local `release-1.18` ref: `git -C projects/warp-1.18/src fetch origin release-1.18:release-1.18`.
- Build (`utils/timeit.sh warp-1.18 compile -- agent_space/build.sh`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx950 -j 32 --no-rocm-rpath` -> "Warp build succeeded", no warning from `sort.cu`. clang-format 22.1.5 leaves `sort.cu` unchanged.

### 1. Why not seeding the alternate half
The ruling offered two designs. Seeding (copy `n` keys and values into the alternate half before the sort, keep the full copy-back) was built and measured, and it is correct by the docstring (`keys[count:2*count]` "may be overwritten") and the gaps probe (20 of 20), **but it fails upstream's own tests**: `test_segmented_sort_pairs_invalid_ranges` requires that "CUDA must leave the entire backing allocation unchanged" (it compares the whole 20-element storage, scratch half included) and `test_capture_with_invalid_segmented_sort_range` compares all 8 elements. With seeding, all 8 invalid-range subtests (int and float) and the APIC test fail on both GPUs, because the seed writes the scratch half when no segment is valid. So the fix copies back only the segment ranges. Cost of seeding for the record (one run, GPU 0, against `5daf7903`): 0 to +12 % at 10,000 to 1 million elements (two extra copy launches; int 10,000 elements +3 to +6 %), within noise at 16 million.

### 2. The change
After the sort, when `d_keys.Current()` or `d_values.Current()` is the alternate half, one kernel copies only `[begin, end)` of each segment from it, through the same `make_validated_segment_offsets` iterators the sort used (so invalid pairs stay `[0, 0)`). No launch when both results are in the primary half, so the change costs nothing where the pass count is even (float keys on gfx950, int keys on gfx942/gfx1100). Threads per segment come from the mean segment size: `ceil(mean / 4)` rounded up to a power of two with a floor of 64, or to a multiple of 256 above 256 (several blocks per segment); 64-bit loop index (`i + threads_per_segment` can pass `INT_MAX` near `n = 2^31`). It is a plain launch on the current stream, so stream capture records it; under APIC recording it is not a recorded op but runs inside the replayed segmented sort (upstream's old `wp_memcpy_d2d` copy-back was recorded as memcpy ops). Both overloads (int and float keys) call it; no other caller has this copy-back (`radix_sort_pairs_device` sorts all `n`, so its full copy is right; `deterministic.cu` and `sparse.cu` read `Current()` directly).

Designs measured on the way (GPU 0, int keys, against `5daf7903`): one 256-thread block per segment: 1 segment of 1 million 9.27 -> 27.3 ms, 16 million 148 -> 250 ms (a dependent loop and no parallelism inside a segment); blocks per segment from the mean (always 256 threads per segment): long segments 1.00, but 1 million segments of 16 in 16 million 0.447 -> 1.387 ms (3.1x); thread groups with floor 32: tiny 1.18x, one big segment among a million tiny 1.47x; floor 64 (chosen): tiny 1.43x, big-among-tiny 1.24x; reading the offsets once and copying keys and values in one loop helped tiny segments but slowed long ones (big-among-tiny 1.87x to 2.66x), so the final reads offsets once and keeps two loops.

### 3. Cost (`agent_space/probes/segsort_bench.py`, GPU events around the sort only, median of 30 after 5 warm-ups, minimum of two interleaved runs per build, `cuda:0`)
Layouts: `cover` equal segments over `[0, n)`; `gaps` the first half of each slot; `skew` one segment over `[0, n/2)` and equal ones over the rest. Int keys (float keys: every row 0.99 to 1.01, no copy runs):

| key | n | segments | layout | 5daf7903 ms | 67342f9f ms | 67342f9f/5daf7903 |
|---|---|---|---|---|---|---|
| int | 10000 | 1 | cover | 0.1192 | 0.1209 | 1.01 |
| int | 10000 | 1 | gaps | 0.0791 | 0.0799 | 1.01 |
| int | 10000 | 100 | cover | 0.0506 | 0.0507 | 1.00 |
| int | 10000 | 100 | gaps | 0.0388 | 0.0385 | 0.99 |
| int | 10000 | 100 | skew | 0.1088 | 0.1136 | 1.04 |
| int | 10000 | 10000 | cover | 0.0427 | 0.0445 | 1.04 |
| int | 10000 | 10000 | gaps | 0.0344 | 0.0333 | 0.97 |
| int | 10000 | 10000 | skew | 0.1106 | 0.1154 | 1.04 |
| int | 10000 | 625 | cover | 0.0392 | 0.0384 | 0.98 |
| int | 10000 | 625 | gaps | 0.0390 | 0.0385 | 0.99 |
| int | 10000 | 625 | skew | 0.1091 | 0.1140 | 1.04 |
| int | 1000000 | 1 | cover | 9.2703 | 9.2620 | 1.00 |
| int | 1000000 | 1 | gaps | 4.6002 | 4.6017 | 1.00 |
| int | 1000000 | 100 | cover | 0.1451 | 0.1444 | 1.00 |
| int | 1000000 | 100 | gaps | 0.1029 | 0.1024 | 1.00 |
| int | 1000000 | 100 | skew | 4.6276 | 4.6520 | 1.01 |
| int | 1000000 | 10000 | cover | 0.0821 | 0.0821 | 1.00 |
| int | 1000000 | 10000 | gaps | 0.0495 | 0.0484 | 0.98 |
| int | 1000000 | 10000 | skew | 4.6458 | 5.6595 | 1.22 |
| int | 1000000 | 62500 | cover | 0.0693 | 0.0825 | 1.19 |
| int | 1000000 | 62500 | gaps | 0.0694 | 0.0815 | 1.17 |
| int | 1000000 | 62500 | skew | 4.6582 | 5.6803 | 1.22 |
| int | 16000000 | 1 | cover | 148.0834 | 148.1800 | 1.00 |
| int | 16000000 | 1 | gaps | 74.1684 | 74.1594 | 1.00 |
| int | 16000000 | 100 | cover | 1.5961 | 1.5955 | 1.00 |
| int | 16000000 | 100 | gaps | 0.8460 | 0.8237 | 0.97 |
| int | 16000000 | 100 | skew | 74.2633 | 74.2601 | 1.00 |
| int | 16000000 | 10000 | cover | 0.2807 | 0.2833 | 1.01 |
| int | 16000000 | 10000 | gaps | 0.2076 | 0.1877 | 0.90 |
| int | 16000000 | 10000 | skew | 74.2357 | 76.6500 | 1.03 |
| int | 16000000 | 1000000 | cover | 0.4474 | 0.6600 | 1.48 |
| int | 16000000 | 1000000 | gaps | 0.4444 | 0.6532 | 1.47 |
| int | 16000000 | 1000000 | skew | 74.5351 | 92.0667 | 1.24 |

### 4. Proof on gfx950 (library at `67342f9f`, source tree on `PYTHONPATH`)
| run | `5daf7903` | `67342f9f` |
|---|---|---|
| `python -m unittest` the three cases, `cuda_0` | FAILED (5 int subtests of `invalid_ranges`, `invalid_inferred_range`; the APIC test `x [0 0 0 0 0 0 0 0]` vs `[4 3 2 1 0 0 0 0]`) | Ran 3, OK |
| same, `cuda_1` | the same failures | Ran 3, OK |
| `segsort_gaps.py cuda:0` / `cuda:1` (below) | 10 of 20 (every int case fails, floats pass) | 20 of 20 / 20 of 20 |
| `segsort_endbit` (hipCUB with the commit's kernel and launch shape), `HIP_VISIBLE_DEVICES=0` / `1` | - | 55 of 55 / 55 of 55; selector 1 (odd passes) at end_bit 1, 4, 7, 16, 21, 31, 32; 0 at 8, 14, 24, 28 |
| `-p test_utils.py --maxjobs 16`, both GPUs | the two int cases above fail | Ran 169, OK (skipped=6: 4 conditional graph nodes, 2 pause/resume) |
| `-p "test_apic*.py"`, both GPUs | - | Ran 268, OK (skipped=14: CUDA 12.4 conditional-node and pause/resume gates) |
| `-p test_tile_sort.py`, both GPUs | - | Ran 13, OK |
| `-p test_hip_alloc_cache.py`, both GPUs | - | Ran 24, OK (skipped=2, the OOM-fill opt-in); 2 expected `out of memory` lines |
| full default suite, `--maxjobs 16`, `HIP_VISIBLE_DEVICES=0` | Ran 9459, FAILED (failures=6) | **Ran 9459 in 487.5 s, OK (skipped=149)**; 13 error lines (7 x 906, 3 x 719, 2 x 1, 1 x 2), the same set as at `5daf7903` |

No `test_sort*.py` exists in 1.18; the sort tests are in `test_utils.py`, `test_apic_utility_algorithms.py` and `tile/test_tile_sort.py`. Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty after the commit. `jargon.py --port warp-1.18` clean, `prose.py` clean on the body.

### For the gfx942, nvcc and V100 jobs
- **Native file for the nvcc check:** `warp/native/sort.cu` (only file changed). New CUDA-side code: a templated `__global__` kernel over thrust `transform_iterator` offsets (two iterator types, `ValidatedSegmentOffset<true/false>`), `__restrict__` pointers, `<<<>>>` launch, `cudaGetLastError()`.
- **gfx942** (owed by the ruling): `python -m warp.tests -s autodetect -p test_utils.py` and `-p "test_apic*.py"` at `67342f9f`, plus `segsort_gaps.py` on each GPU. Expected: no change there (8-bit passes, no copy launch), so this is the even-pass control.
- **V100**, the fork's CUDA build at `67342f9f`, and the same at `5daf7903` to learn whether CUB ends in the alternate half there: `python -m unittest warp.tests.test_utils.TestUtils.test_segmented_sort_pairs_invalid_ranges_cuda_0 warp.tests.test_utils.TestUtils.test_segmented_sort_pairs_invalid_inferred_range_cuda_0 warp.tests.test_apic_utility_algorithms.TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range_cuda_0`; `python -m warp.tests -s autodetect -p test_utils.py`; `-p "test_apic*.py"`; `-p test_tile_sort.py`; `python segsort_gaps.py cuda:0`. Optionally `segsort_bench.py cuda:0 <label> int` at both shas for CUDA's cost (zero if CUB's selector stays 0 for 32-bit keys).

### Surface accounting
`feature:segment-offset-validation` stays `owed`, reason updated: fixed at `67342f9f` with the gfx950 proof above; still owes gfx942 at the new head, the nvcc check and the V100 run. `surface.py check warp-1.18`: fully accounted for.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). `head_sha` is `67342f9f`. Next: the nvcc check of `sort.cu` and the gfx942 run (separate jobs), the V100 run when the cluster is back, then the rest of Phase 3 as the previous section lists (gfx1201 host, the two-GPU `check_p2p()` override run on gfx950).

### Scripts
`agent_space/run.sh` (`run.sh <label> <seconds> <python args>`):
```bash
#!/bin/bash
# Run python with the source tree on PYTHONPATH, a fresh kernel cache, no core dumps and a time limit.
# Usage: agent_space/run.sh <label> <seconds> <python args...>
label=$1; secs=$2; shift 2
A=$(cd "$(dirname "$0")" && pwd)
ulimit -c 0
export WARP_CACHE_PATH=$(mktemp -d "$A/cache/$label.XXXX")
export PYTHONPATH=$A/../projects/warp-1.18/src${PYTHONPATH:+:$PYTHONPATH}
cd "$A/../projects/warp-1.18/src"
timeout -k 30 "$secs" "$FLEET_VENV/bin/python" "$@" > "$A/logs/$label.log" 2>&1
rc=$?
echo "$label rc=$rc"
exit $rc
```

`agent_space/build.sh`:
```bash
#!/bin/bash
# Build the fork's native library for gfx950. Usage: agent_space/build.sh
set -e
P=$FLEET_VENV/bin/python
R=$($P -m rocm_sdk path --root)
cd "$(dirname "$0")/../projects/warp-1.18/src"
exec $P build_lib.py --rocm-path "$R" --hip-arch gfx950 -j 32 --no-rocm-rpath
```

`agent_space/probes/segsort_gaps.py` (`run.sh <label> 900 <path>/segsort_gaps.py cuda:0`):
```python
# wp.utils.segmented_sort_pairs with gaps, empty, reversed, negative and out-of-range segments, int and float keys,
# eager and under wp.ScopedCapture (launched three times). Every element outside the valid segments, and the scratch
# half's contract aside, must be unchanged; every valid segment must be sorted stably. Usage: python segsort_gaps.py <device>
import sys

import numpy as np

import warp as wp

device = sys.argv[1]
wp.init()
rng = np.random.default_rng(7)


def make_segments(n, num_segments):
    # random disjoint segments with gaps, plus empty, reversed, negative and past-the-end ones
    cuts = np.sort(rng.choice(np.arange(n + 1), size=2 * num_segments, replace=True))
    starts, ends = cuts[0::2].copy(), cuts[1::2].copy()
    kinds = rng.integers(0, 6, size=num_segments)
    starts[kinds == 1] = ends[kinds == 1]  # empty
    s, e = starts[kinds == 2].copy(), ends[kinds == 2].copy()
    starts[kinds == 2], ends[kinds == 2] = e + 1, s  # reversed
    starts[kinds == 3] = -1 - starts[kinds == 3]  # negative start
    ends[kinds == 4] = n + 1 + ends[kinds == 4]  # past the end
    return starts.astype(np.int32), ends.astype(np.int32)


def reference(keys, values, n, starts, ends):
    k, v = keys.copy(), values.copy()
    for s, e in zip(starts, ends):
        if s < 0 or e < s or e > n:
            continue
        order = np.argsort(k[s:e], kind="stable")
        k[s:e], v[s:e] = k[s:e][order], v[s:e][order]
    return k, v


failures = 0
cases = 0
for key_type in (int, float):
    np_type = np.int32 if key_type is int else np.float32
    for n, num_segments in ((1, 1), (20, 3), (1000, 17), (100000, 300), (1 << 20, 4000)):
        for captured in (False, True):
            if key_type is int:
                keys_np = rng.integers(-(1 << 31), (1 << 31) - 1, size=2 * n, dtype=np.int64).astype(np.int32)
            else:
                keys_np = rng.standard_normal(2 * n).astype(np.float32)
            values_np = np.arange(2 * n, dtype=np.int32)
            starts, ends = make_segments(n, num_segments)
            exp_k, exp_v = reference(keys_np[:n], values_np[:n], n, starts, ends)

            keys = wp.array(keys_np, dtype=key_type, device=device)
            values = wp.array(values_np, dtype=int, device=device)
            d_starts = wp.array(starts, dtype=int, device=device)
            d_ends = wp.array(ends, dtype=int, device=device)
            if captured:
                with wp.ScopedCapture(device) as capture:
                    wp.utils.segmented_sort_pairs(keys, values, n, d_starts, d_ends)
                for _ in range(3):
                    wp.copy(keys, wp.array(keys_np, dtype=key_type, device=device))
                    wp.copy(values, wp.array(values_np, dtype=int, device=device))
                    wp.capture_launch(capture.graph)
            else:
                wp.utils.segmented_sort_pairs(keys, values, n, d_starts, d_ends)
            got_k, got_v = keys.numpy()[:n], values.numpy()[:n]
            ok = np.array_equal(got_k, exp_k) and np.array_equal(got_v, exp_v)
            cases += 1
            if not ok:
                failures += 1
                bad = np.nonzero((got_k != exp_k) | (got_v != exp_v))[0]
                print(f"FAIL {key_type.__name__} n={n} segments={num_segments} captured={captured}: {bad.size} wrong, first {bad[:8]}")
            else:
                print(f"ok   {key_type.__name__} n={n} segments={num_segments} captured={captured}")
print(f"{cases - failures} of {cases} cases OK on {device}")
sys.exit(1 if failures else 0)
```

`agent_space/probes/segsort/segsort_endbit.hip` (`hipcc -O2 --offload-arch=gfx950 -std=c++17 segsort_endbit.hip -o segsort_endbit`, then `LD_LIBRARY_PATH=$(python -m rocm_sdk path --root)/lib ./segsort_endbit`):
```cpp
// hipCUB DeviceSegmentedRadixSort::SortPairs on DoubleBuffers, as Warp's sort.cu calls it, followed by the fixed
// copy-back (segmented_sort_copy_back_kernel and its launch shape, copied from sort.cu) instead of the old full copy, for end_bit 1 to 32.
// Segments have gaps and include empty, reversed, negative and past-the-end pairs, mapped to [0, 0) as Warp's
// validated offsets do. Checks against a host stable sort on the low end_bit bits; outside the segments nothing may
// change. Usage: ./segsort_endbit
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e)); exit(1); } } while (0)

template <typename KeyType, typename BeginOffsets, typename EndOffsets>
__global__ void segmented_sort_copy_back_kernel(
    BeginOffsets begin_offsets,
    EndOffsets end_offsets,
    int num_segments,
    int threads_per_segment,
    const KeyType* __restrict__ src_keys,
    KeyType* __restrict__ dst_keys,
    const int* __restrict__ src_values,
    int* __restrict__ dst_values
)
{
    const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int segment = int(thread / threads_per_segment);
    if (segment >= num_segments)
        return;
    const int64_t begin = begin_offsets[segment] + thread % threads_per_segment;
    const int64_t end = end_offsets[segment];
    if (dst_keys) {
#pragma unroll 4
        for (int64_t i = begin; i < end; i += threads_per_segment)
            dst_keys[i] = src_keys[i];
    }
    if (dst_values) {
#pragma unroll 4
        for (int64_t i = begin; i < end; i += threads_per_segment)
            dst_values[i] = src_values[i];
    }
}

static int run(int n, int num_segments, int end_bit, std::mt19937& rng)
{
    std::vector<int> keys(2 * n), values(2 * n), begins(num_segments), ends(num_segments);
    for (auto& k : keys) k = int(rng());
    std::iota(values.begin(), values.end(), 0);
    std::vector<int> cuts(2 * num_segments);
    for (auto& c : cuts) c = int(rng() % (n + 1));
    std::sort(cuts.begin(), cuts.end());
    for (int s = 0; s < num_segments; ++s) {
        int b = cuts[2 * s], e = cuts[2 * s + 1];
        switch (rng() % 6) {
            case 1: b = e; break;              // empty
            case 2: std::swap(b, e); b += 1; break;  // reversed
            case 3: b = -1 - b; break;         // negative
            case 4: e = n + 1 + e; break;      // past the end
        }
        // Warp's ValidatedSegmentOffset maps an invalid pair to [0, 0)
        if (b < 0 || e < b || e > n) b = e = 0;
        begins[s] = b; ends[s] = e;
    }
    const unsigned mask = end_bit == 32 ? 0xffffffffu : ((1u << end_bit) - 1);
    std::vector<int> ek(keys.begin(), keys.begin() + n), ev(values.begin(), values.begin() + n);
    for (int s = 0; s < num_segments; ++s) {
        std::vector<int> idx(ends[s] - begins[s]);
        std::iota(idx.begin(), idx.end(), begins[s]);
        // radix order of int keys over [0, end_bit): the sign bit is flipped only when it is in the range
        auto rk = [&](int i) { unsigned u = unsigned(keys[i]) ^ (end_bit == 32 ? 0x80000000u : 0u); return u & mask; };
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return rk(a) < rk(b); });
        for (size_t j = 0; j < idx.size(); ++j) { ek[begins[s] + j] = keys[idx[j]]; ev[begins[s] + j] = values[idx[j]]; }
    }

    int *d_keys, *d_vals, *d_begin, *d_end;
    CHECK(hipMalloc(&d_keys, sizeof(int) * 2 * n));
    CHECK(hipMalloc(&d_vals, sizeof(int) * 2 * n));
    CHECK(hipMalloc(&d_begin, sizeof(int) * num_segments));
    CHECK(hipMalloc(&d_end, sizeof(int) * num_segments));
    CHECK(hipMemcpy(d_keys, keys.data(), sizeof(int) * 2 * n, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_vals, values.data(), sizeof(int) * 2 * n, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_begin, begins.data(), sizeof(int) * num_segments, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_end, ends.data(), sizeof(int) * num_segments, hipMemcpyHostToDevice));
    hipcub::DoubleBuffer<int> k(d_keys, d_keys + n), v(d_vals, d_vals + n);
    size_t temp = 0;
    CHECK(hipcub::DeviceSegmentedRadixSort::SortPairs(nullptr, temp, k, v, n, num_segments, d_begin, d_end, 0, end_bit, 0));
    void* d_temp;
    CHECK(hipMalloc(&d_temp, temp));
    CHECK(hipcub::DeviceSegmentedRadixSort::SortPairs(d_temp, temp, k, v, n, num_segments, d_begin, d_end, 0, end_bit, 0));
    const bool ck = k.Current() != d_keys, cv = v.Current() != d_vals;
    if (ck || cv) {
        // the launch shape of segmented_sort_copy_back in sort.cu
        const int64_t threads_wanted = ((int64_t(n) + num_segments - 1) / num_segments + 3) / 4;
        int64_t tps = 64;
        if (threads_wanted > 256)
            tps = (threads_wanted + 255) / 256 * 256;
        else
            while (tps < threads_wanted)
                tps *= 2;
        const unsigned blocks = unsigned((int64_t(num_segments) * tps + 255) / 256);
        segmented_sort_copy_back_kernel<<<blocks, 256>>>(d_begin, d_end, num_segments, int(tps), k.Current(),
                                                         ck ? d_keys : nullptr, v.Current(), cv ? d_vals : nullptr);
    }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<int> gk(n), gv(n);
    CHECK(hipMemcpy(gk.data(), d_keys, sizeof(int) * n, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gv.data(), d_vals, sizeof(int) * n, hipMemcpyDeviceToHost));
    int wrong = 0;
    for (int i = 0; i < n; ++i) wrong += gk[i] != ek[i] || gv[i] != ev[i];
    printf("n %7d segments %5d end_bit %2d: selector %d, %d wrong\n", n, num_segments, end_bit, k.selector, wrong);
    hipFree(d_temp); hipFree(d_keys); hipFree(d_vals); hipFree(d_begin); hipFree(d_end);
    return wrong != 0;
}

int main()
{
    hipDeviceProp_t p;
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device %s\n", p.gcnArchName);
    std::mt19937 rng(11);
    int failures = 0, cases = 0;
    for (int end_bit : {1, 4, 7, 8, 14, 16, 21, 24, 28, 31, 32})
        for (auto nm : {std::pair<int, int>{20, 3}, {5000, 40}, {300000, 700}, {300000, 30000}, {1000, 1}}) {
            failures += run(nm.first, nm.second, end_bit, rng);
            ++cases;
        }
    printf("%d of %d cases OK\n", cases - failures, cases);
    return failures != 0;
}
```

`agent_space/probes/segsort_bench.py` (`segsort_bench.py <device> <label> [int,float]`; swap `warp/bin/warp.so` between builds, interleave):
```python
# Time wp.utils.segmented_sort_pairs (GPU events around the sort only, inputs restored outside the timed region),
# median of 30 after 5 warm-ups. Segments cover [0, n) with equal sizes ("cover"), the first half of each slot
# ("gaps"), or one segment over [0, n/2) and equal ones over the rest ("skew"). Usage: python segsort_bench.py <device> <label> [int,float]
import sys

import numpy as np

import warp as wp

device, label = sys.argv[1], sys.argv[2]
wp.init()
rng = np.random.default_rng(3)

key_types = {"int": int, "float": float}
for key_type in [key_types[k] for k in (sys.argv[3] if len(sys.argv) > 3 else "int,float").split(",")]:
    for n in (10_000, 1_000_000, 16_000_000):
        for num_segments in (1, 100, 10_000, n // 16):
            for layout in ("cover", "gaps", "skew"):
                bounds = np.linspace(0, n, num_segments + 1).astype(np.int32)
                starts = bounds[:-1].copy()
                ends = bounds[1:].copy() if layout == "cover" else (starts + (bounds[1:] - starts) // 2).astype(np.int32)
                if layout == "skew":
                    if num_segments == 1:
                        continue
                    # one segment over the first half, the others equal over the second half
                    rest = np.linspace(n // 2, n, num_segments).astype(np.int32)
                    starts = np.concatenate(([0], rest[:-1])).astype(np.int32)
                    ends = np.concatenate(([n // 2], rest[1:])).astype(np.int32)
                if key_type is int:
                    keys_np = rng.integers(-(1 << 31), (1 << 31) - 1, size=2 * n, dtype=np.int64).astype(np.int32)
                else:
                    keys_np = rng.standard_normal(2 * n).astype(np.float32)
                src_k = wp.array(keys_np, dtype=key_type, device=device)
                src_v = wp.array(np.arange(2 * n, dtype=np.int32), dtype=int, device=device)
                keys = wp.empty_like(src_k)
                values = wp.empty_like(src_v)
                d_starts = wp.array(starts, dtype=int, device=device)
                d_ends = wp.array(ends, dtype=int, device=device)
                times = []
                for it in range(35):
                    wp.copy(keys, src_k)
                    wp.copy(values, src_v)
                    e0 = wp.Event(device, enable_timing=True)
                    e1 = wp.Event(device, enable_timing=True)
                    wp.record_event(e0)
                    wp.utils.segmented_sort_pairs(keys, values, n, d_starts, d_ends)
                    wp.record_event(e1)
                    wp.synchronize_device(device)
                    if it >= 5:
                        times.append(wp.get_event_elapsed_time(e0, e1))
                print(
                    f"{label} {key_type.__name__:5s} n={n:9d} segments={num_segments:8d} {layout:5s} "
                    f"median_ms={np.median(times):.4f}"
                )
                sys.stdout.flush()
```

`agent_space/probes/bench_table.py` (`bench_table.py <logdir> <prefix> <base> <variant>...`, logs named `<prefix>-<variant>-r<n>.log`):
```python
# Tabulate segsort_bench.py logs: per case the minimum over repeat runs of each variant's median, and the ratio to
# the first variant. Usage: python bench_table.py <logdir> <prefix> <variant> [<variant> ...]
import glob
import re
import sys

logdir, prefix, variants = sys.argv[1], sys.argv[2], sys.argv[3:]
pat = re.compile(r"\S+ (\w+)\s+n=\s*(\d+) segments=\s*(\d+) (\w+)\s+median_ms=([\d.]+)")
data = {}
for v in variants:
    d = {}
    for path in glob.glob(f"{logdir}/{prefix}-{v}-r*.log"):
        for line in open(path):
            m = pat.match(line)
            if m:
                k = m.groups()[:4]
                d[k] = min(d.get(k, float("inf")), float(m.group(5)))
    data[v] = d
base = data[variants[0]]
print(f"| key | n | segments | layout | " + " | ".join(f"{v} ms" for v in variants) + " | " + " | ".join(f"{v}/{variants[0]}" for v in variants[1:]) + " |")
print("|---" * (4 + 2 * len(variants) - 1) + "|")
for k in base:
    cells = [f"{data[v][k]:.4f}" for v in variants]
    ratios = [f"{data[v][k] / base[k]:.2f}" for v in variants[1:]]
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | " + " | ".join(cells) + " | " + " | ".join(ratios) + " |")
```

## Ruling: gfx1201 host fault (2026-12-21)

jeff ruled (a). The Phase 3 gfx1201 check stopped on a host fault (HIP init segfault in about 1 of 3 process starts even with no GPU visible, apport core-pipe zombies, 5.7 GB of VRAM held on card c3:00.0 with no process). Once the host has no running fleet jobs: recover c3:00.0 under the standing per-card approval and rerun a 30-start `hipGetDeviceCount` check. If any start still faults, reboot the host after checking the fleet ledger and GPU holders in separate steps, then rerun the startup check and the gfx1201 one- and two-GPU full suites.

## Segmented sort check (gfx942), 67342f9f

2026-12-21, requested by jeff: the gfx942 item of "Porting session 7" ("For the gfx942, nvcc and V100 jobs"), the even-pass control for `67342f9f` "Copy back only the segments after a segmented sort". Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork. Host: mi300 fleet host, one MI300X (`gfx942:sramecc+:xnack-`, reported as 24 GiB), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept, `amd-smi process -g 0` empty at the start. Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH` (session 7's `agent_space/run.sh`, with `TREE=<dir>` for the baseline tree), under `utils/timeit.sh warp-1.18 test`.

**Verdict: no change on gfx942, as expected.** Every requested run passes at `67342f9f` with the same counts as the `5daf7903` baseline built on this host, and the copy-back kernel never launches: hipCUB's selector is 0 for Warp's 32-bit keys here (8-bit passes, 4 of them), and a kernel trace of the gaps probe shows no `segmented_sort_copy_back_kernel` dispatch.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17) came with ROCm 10.1.0 from the image; session 1's command put 10.2.0 in the venv's own site-packages: `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0"`; `python -m rocm_sdk version` 10.2.0; numpy 1.26.4. `usd-core` and `nlopt` not installed (none of these files needs them).
- Fork: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, push URL `DISABLED`, HEAD `67342f9f0173b0b19c797c33ee9ddfc4485e5088` (the tip). git-lfs is not installed in this container, so no LFS pull; these tests read no LFS asset. Baseline: `git worktree add --detach agent_space/w5daf 5daf7903` from that clone.
- Build, each tree (`agent_space/build.sh [tree]`, under `utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 96 --no-rocm-rpath` -> "Warp build succeeded" (74.5 s at `67342f9f`, 70.5 s at `5daf7903`); 44 warning lines at `67342f9f`, the known `nodiscard` set, none from `sort.cu`.
- Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty after the builds and runs.

### Results (`python -m warp.tests -s autodetect ...`, one GPU, so `cpu` + `cuda_0`)

| run | `5daf7903` (this host) | `67342f9f` |
|---|---|---|
| `-p test_utils.py --maxjobs 16` | Ran 115, OK (skipped=3) | **Ran 115 in 18.4 s, OK (skipped=3)**; 62 lines name `segmented_sort`, all ok |
| `-p "test_apic*.py" --maxjobs 16` (`test_apic.py`, `test_apic_mesh.py`, `test_apic_utility_algorithms.py`) | - | **Ran 182 in 22.4 s, OK (skipped=7)**: 5 conditional graph nodes, 2 pause/resume (the CUDA 12.4 gates, 1.14 ruling) |
| `-p test_tile_sort.py --maxjobs 16` | - | **Ran 10 in 59.3 s, OK** |
| `python -m unittest` the three gfx950 failures (`test_segmented_sort_pairs_invalid_ranges_cuda_0`, `..._invalid_inferred_range_cuda_0`, `TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range_cuda_0`) | Ran 3, OK | Ran 3, OK |
| session 7's `segsort_gaps.py cuda:0` | 20 of 20 | **20 of 20** |
| session 7's `segsort_endbit.hip`, built with the SDK's `hipcc -O2 --offload-arch=gfx942 -std=c++17` | - | 55 of 55 OK (hipCUB plus the commit's copy-back kernel and launch shape); selector **0 at end_bit 14, 16, 28, 31, 32**; 1 at 1, 4, 7, 8, 21, 24, i.e. `ceil(end_bit / 8)` passes, so the copy kernel is right on gfx942 where it runs |
| `rocprofv3 --kernel-trace --output-format csv` around `segsort_gaps.py cuda:0` at `67342f9f` | - | 20 of 20; 252 kernel dispatches, 52 of them rocPRIM segmented radix sort kernels, **0 `segmented_sort_copy_back_kernel`** |

`Warp CUDA error` lines: 0 in every log. No failure, so no reruns were needed.

Against the recorded gfx942 results: no gfx942 round before this one ran `test_utils.py` or `test_apic*.py` at `5daf7903` (session 5 ran the tile, geometry and `test_apic_mesh.py` files there; session 2 ran the Phase 1 files at `bf826edc` on two GPUs: `test_utils.py` 169 OK (skipped=6), `test_apic.py` 216 (14), `test_apic_mesh.py` 18, `test_apic_utility_algorithms.py` 34). This round's one-GPU counts are those files' `cpu` and `cuda_0` cases (169 - 54 `cuda_1` cases = 115; 268 - 86 = 182, the 268 session 7 ran on two GPUs; each log has exactly 54, 86 and 3 `cuda_0` cases, the size of each difference), and the skips are the same reasons with the `cuda_1` copies gone. `test_tile_sort.py`'s 10 match session 7's 13 on two GPUs (3 `cuda_1` cases). The `5daf7903` column above, built and run on this host, is the direct baseline; it has the same counts.

### What this leaves
The ruling's gfx942 item is done. `feature:segment-offset-validation` still owes the nvcc check of `sort.cu` and the V100 run (not changed here; surface records are the porter's). The endbit probe's odd-selector rows add wave64 gfx942 evidence for the copy kernel itself, which Warp's own calls never reach on this arch.

## Ruling: BVH ray-query remainder on gfx942 (2026-12-21)

jeff ruled (b): recover the remaining +6 % ray and +2 % sphere per-thread BVH query cost on gfx942 that session 5 traced to GH-1864's flattened multidimensional thread index in `bvh_query()`. A porter round adds a HIP-only cheaper spelling of that index (for example a uniform fast path when `blockDim.y == blockDim.z == 1`) behind `__HIP_DEVICE_COMPILE__`, keeping GH-1864's multidimensional-block behavior right on HIP (the `md_query` external-kernel check from session 5). CUDA's preprocessed output stays identical apart from `__LINE__`.

## Porting session 8 (2026-12-21, linux-gfx942 MI300X, porter): the BVH stack-index ruling

Fleet job on the mi300 host, dispatcher pin `HIP_VISIBLE_DEVICES=2` kept (one MI300X, `gfx942:sramecc+:xnack-`; `amd-smi process` showed nothing on it at the start; other jobs held GPUs 4 and 6). Lock taken with `set-state warp-1.18 linux-gfx942 porting` (no earlier holder, no warning). Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh`, below).

**Result: no commit; the ruling's premise does not hold, and this needs jeff's call (question at the end).** GH-1864's flattened index costs nothing measurable on gfx942. The +6 % ray / +2 % sphere gap is code placement: the hot traversal loop is the same instruction stream in every variant, and only the bytes in front of it differ. The unchanged 1.18 index plus 8 `s_nop` instructions in `bvh_query()` gives exactly 1.17's numbers (AABB 0.858, ray 0.950, sphere 1.315 ms). The timings repeat every 8 nops (32 bytes) and swing 5 to 8 % between offsets. With every branch-target block aligned to 64 bytes, the head, the fast-path candidate and a `threadIdx.x`-only build run at the same speed. The best fast-path spelling gets ray and AABB to 1.17's numbers, but sphere stays +0.7 % slower. That gain comes from where this one kernel's loop happens to land on this compiler, not from removing a cost. Fork `release/1.18.0.amd0` unchanged at `67342f9f`; nothing pushed to the fork; `head_sha` unchanged.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17) came with ROCm 10.1.0; `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" clang-format==22.1.5`; `python -m rocm_sdk version` 10.2.0; numpy 1.26.4.
- Fork: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src` (HEAD `67342f9f`), `fetch origin release-1.18:release-1.18 release/1.17.0.amd0:release/1.17.0.amd0`, `protect-fork warp-1.18`. git-lfs is not installed here; the benchmarks read no LFS asset.
- 1.17 release wheel: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (session 5's file), unpacked to `agent_space/w117`.
- Build (`utils/timeit.sh warp-1.18 compile -- agent_space/build.sh`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 38 --no-rocm-rpath` -> "Warp build succeeded", 44 warning lines (the known `nodiscard` set). A copy of the built package is `agent_space/head`.
- Candidates are header-only: Warp compiles kernels at run time from the package's `warp/native`, so each candidate is a copy of `head` with only the stack-index statement of `bvh_query()` replaced (`agent_space/mkvar.py`, below). The ISA comes from each run's cached `.hsaco` (`llvm-objdump -d --symbolize-operands` from the SDK).

### 1. Candidates (upstream's `benchmark_bvh.py`, per-thread rows, ms, `HIP_VISIBLE_DEVICES=2`)
Spellings in the HIP device compile (the non-HIP branch was GH-1864's text unchanged in each):
- `tid`: `&stack[threadIdx.x]` (1.17's index; wrong for multidimensional blocks; reference only)
- `sel`: GH-1864's `linear_thread_idx` computed as before, then `&stack[blockDim.y == 1 && blockDim.z == 1 ? static_cast<int>(threadIdx.x) : linear_thread_idx]`
- `br`: `if (blockDim.y == 1 && blockDim.z == 1) ptr = &stack[threadIdx.x]; else ptr = &stack[<full index, unsigned>];`
- `exp`: `br` with `__builtin_expect(..., 1)`
- `yz0`: `(threadIdx.y | threadIdx.z) == 0 ? threadIdx.x : <full index>` (per thread, also correct)
- `prod`: `blockDim.y * blockDim.z == 1 ? threadIdx.x : <full index>`
- `uns`: the full index in unsigned arithmetic, no fast path

| tree | AABB | ray | sphere | rounds |
|---|---|---|---|---|
| 1.17 wheel | 0.853-0.855 | 0.949-0.951 | 1.314-1.316 | 0-4, 8 |
| head `67342f9f` | 0.847-0.848 | 1.007-1.008 | 1.338-1.340 | 0-2, 8 |
| `tid` | 0.857-0.859 | 0.950-0.951 | 1.314-1.316 | 0-2, 8 |
| `sel` | 0.845-0.847 | 0.947-0.948 | 1.323-1.324 | 0-4, 8 |
| `br` | 0.845-0.846 | 0.947-0.948 | 1.323-1.325 | 0-2 |
| `yz0` | 0.845 | 0.947-0.948 | 1.323-1.324 | 3, 4 |
| `exp` | 0.846 | 0.948 | 1.334-1.335 | 3, 4 |
| `prod` | 0.847-0.848 | 1.008 | 1.338-1.340 | 3, 4 |
| `uns` | 0.848 | 1.008 | 1.339 | 0 |

`sel`, `br` and `yz0` against 1.17: AABB -1.0 %, ray -0.3 %, sphere +0.7 %. `prod` and `uns` gain nothing, and `exp` loses half of `sel`'s sphere gain. The spellings all do the same work, so these differences are not arithmetic. Every run's tiled-vs-per-thread check passed with the same averages (AABB 34.9, ray 16.9 hits), 1.17 and every 1.18 variant alike.

### 2. Why: code placement, not the index
- **ISA.** In the sphere kernel, `tid` has exactly 1.17's code addresses (loop label `L1` at `0x3510`). The head puts it at `0x3548` and `sel` at `0x3574`. With registers normalized, the loop bodies of `tid` and `sel` are the same instructions. The only difference is the prologue (`sel`: about 14 more instructions, a `global_load_dword` of the packed block sizes, `v_bfe_u32` of `threadIdx.y/z`, and a `v_cndmask`), which runs once per query. The traversal loop runs hundreds of times per query.
- **Alignment.** A scratch build (measurement only, never committed) passed an extra `-mllvm` option to hipRTC from an environment variable. With `-align-all-nofallthru-blocks=6` (every branch-target block on 64 bytes), two rounds: head 0.838 / 0.949-0.950 / 1.361, `sel` 0.838-0.839 / 0.949-0.950 / 1.362, `tid` 0.838 / 0.949-0.950 / 1.361-1.362. With the placement fixed, all three are the same. (`-align-loops=64` is not an option this hipRTC accepts.)
- **Nop sweep.** Head (GH-1864's index, unchanged) plus `k` `asm volatile("s_nop 0")` at the top of `bvh_query()`, HIP device compile only, `k` = 0..15, two rounds (7, 8), all within 0.003 ms between rounds:

| k (mod 8) | AABB | ray | sphere |
|---|---|---|---|
| 0 | 0.848 | 1.008 | 1.338-1.340 |
| 1 | 0.846 | 0.951-0.952 | 1.322-1.324 |
| 2 | 0.864-0.865 | 0.948 | 1.343-1.344 |
| 3 | 0.872 | 0.941 | 1.373-1.374 |
| 4 | 0.886-0.889 | 0.944-0.945 | 1.425-1.426 |
| 5 | 0.839-0.840 | 0.944 | 1.362-1.363 |
| 6 | 0.847-0.848 | 0.980-0.981 | 1.339-1.340 |
| 7 | 0.851 | 1.007 | 1.321-1.323 |

  `k` and `k + 8` agree to 0.003 ms in every row (32-byte period). **`k = 8` (and 0 + 8 of the same row) gives AABB 0.857-0.858, ray 0.950, sphere 1.315: 1.17's numbers, with GH-1864's index untouched.** No single offset is best for all three kinds (k = 5: best AABB, sphere +3.6 %; k = 3: best ray, sphere +4.5 %). Across offsets the same code spans AABB 0.839-0.889 (5.9 %), ray 0.941-1.008 (7.1 %), sphere 1.314-1.426 (8.5 %).
- So session 5's `exp_tid` result (index reverted, 1.17's numbers) happened because reverting the index restores 1.17's prologue length. It does not show that the index costs anything. Each Warp kernel has its own prologue (user code before the query, launch bounds, other inlined builtins), so where a given user kernel's loop lands is arbitrary. A spelling tuned on this benchmark buys nothing in general, and the next compiler or codegen change can reverse it.

### 3. GH-1864's behavior with `sel` (`agent_space/md`, session 5's `md_query.hip` / `md_query.py` unchanged)
Built with the SDK's `clang++ -x hip --offload-arch=gfx942 -O3 -std=c++17 -shared -fPIC -I<tree>/warp/native`:

| headers / Warp | result |
|---|---|
| `sel` | **8 of 8 identical to Warp's kernel** (8x4x2 and 64x1x1 blocks, leaf size 1 and 4; AABB 124890 hits, sphere 119644), `RESULT ok` |
| head `67342f9f` | the same, `RESULT ok` |
| 1.17 wheel's headers (control) | 64x1x1 right; 8x4x2 3772 of 4096 AABB and 3669 of 4096 sphere queries wrong (11468 / 10606 hits), then the run fails (rc 1), as in session 5 |

### 4. Not run, because nothing was committed
The ruling's test proof (`geometry/test_bvh.py`, `test_mesh*.py`, the tile BVH and mesh tests in release and debug mode) and the commit itself. If jeff picks option (a) below, the commit is the `sel` text above in place of the last statement of the `#if BVH_SHARED_STACK` block in `bvh_query()`. The non-HIP text is unchanged, so CUDA's preprocessed output stays the same apart from `__LINE__` after `bvh.h:530`. Then run those tests, a fresh benchmark round against the 1.17 wheel and `67342f9f`, and the nvcc check of `warp/native/bvh.h`.

### Native and build files touched in this round (for the nvcc check)
None. The fork is unchanged at `67342f9f`. The nvcc check owed for `sort.cu` at `67342f9f` (session 7) is unaffected.

### Surface accounting
Unchanged. `feature:bvh-mesh-hashgrid` stays as session 6 left it.

### Question for jeff (the ruling's "keep the simplest one that reaches 1.17's numbers" is not met by any spelling with a multidimensional fallback)
Which one?
- **(a)** Commit `sel` anyway as the one `[ROCm]` commit: on this benchmark with ROCm 10.2, ray -0.3 % and AABB -1.0 % against 1.17, but sphere +0.7 %. The commit message would have to say the gain is placement for these kernels. md_query passes.
- **(b)** (recommended) Close the item with no code change. Record that 1.18's per-thread ray and sphere remainder on gfx942 is code placement within a 5 to 8 % band that the same code spans at different offsets, not GH-1864's index, and that 1.17's numbers sit at one point of that band.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.18 --release`). `head_sha` `67342f9f`. Next: jeff's answer above; the nvcc check of `sort.cu` and the V100 run (session 7); the rest of Phase 3.

### Scripts
`agent_space/run.sh` is session 7's with a `TREE` override (`T=${TREE:-<fork clone>}` on `PYTHONPATH`, no `cd`). `agent_space/build.sh [tree]` is session 7's with `--hip-arch gfx942 -j ${MAX_JOBS:-38}` and an optional tree argument. `agent_space/bench.sh <round>` is session 5's, with `TREES` selecting directories under `agent_space` (default `w117 head`) and `MESH=1` adding `benchmark_mesh.py`.

`agent_space/mkvar.py` (`[SRC=<tree>] python mkvar.py <dst> <replacement file>`):
```python
# Copy the head tree to <dst> and replace GH-1864's stack index statement in bvh_query() with <new>.
# Usage: python mkvar.py <dst> <file with replacement text>
import shutil, sys
import os
src, dst, new = os.environ.get("SRC", "head"), sys.argv[1], open(sys.argv[2]).read()
shutil.copytree(src, dst, symlinks=True)
p = f"{dst}/warp/native/bvh.h"
t = open(p).read()
old = """    // threadIdx.x is only unique within a 1D block. Flatten the block coordinates
    // so external multidimensional launches still select one stack per thread.
    const int linear_thread_idx = static_cast<int>(threadIdx.x)
        + static_cast<int>(blockDim.x)
            * (static_cast<int>(threadIdx.y) + static_cast<int>(blockDim.y) * static_cast<int>(threadIdx.z));
    query.stack.ptr = &stack[linear_thread_idx];
"""
assert t.count(old) == 1
open(p, "w").write(t.replace(old, new))
```

Nop variant `k` (replacement text): `#if defined(__HIP_DEVICE_COMPILE__)`, `k` lines of `    asm volatile("s_nop 0");`, `#endif`, then the original five lines unchanged. The alignment build added, after `-enable-dfa-jump-thread=false` in `warp.cu`'s hipRTC options: `if (const char* extra = std::getenv("WARP_EXTRA_MLLVM")) { stored_options.push_back("-mllvm"); stored_options.push_back(extra); }`, in a throwaway worktree.

## Ruling: BVH stack-index shortcut (2026-12-21)

jeff ruled (b) after porting session 8: close the gfx942 ray/sphere remainder with no code change. Session 8 showed the remaining gap is code placement (an 8 `s_nop` pad at the start of `bvh_query()` alone gives 1.17's numbers, timings repeat every 32 bytes, and a 64-byte branch-target alignment build makes every variant equal), not GH-1864's stack index. The fork stays at 67342f9f for this item; no wave32 run or nvcc check is owed for it, and the release notes need no line about it.

## Segmented sort check (gfx1100), 67342f9f

2026-12-21, requested by jeff: the wave32 even-pass control for `67342f9f` "Copy back only the segments after a segmented sort", the counterpart of "Segmented sort check (gfx942), 67342f9f". Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork. Host: rx7900 fleet host, one AMD Radeon Pro W7800 48GB (`gfx1100`, reported as 45 GiB), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept, `amd-smi process -g 0` empty before and after. Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH` (session 7's `agent_space/run.sh`, unchanged), under `utils/timeit.sh warp-1.18 test`.

**Verdict: no change on gfx1100, as expected.** Every requested run passes at `67342f9f` with the counts of the gfx942 check, and the copy-back kernel never launches: hipCUB's selector is 0 for Warp's 32-bit keys here (8-bit passes, 4 of them, as session 6's section 7 found with `segsort_selector.hip`), and a kernel trace of the gaps probe shows no `segmented_sort_copy_back_kernel` dispatch.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17) came with ROCm 10.1.0 from the image; session 6's command put 10.2.0 in the venv: `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1100]==10.2.0"`, then `numpy==1.26.4`; `python -m rocm_sdk version` 10.2.0. `usd-core`, `nlopt` and `pyglet` not installed (none of these files needs them).
- Fork: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, push URL `DISABLED`, HEAD `67342f9f0173b0b19c797c33ee9ddfc4485e5088` (the tip). No LFS pull; these tests read no LFS asset.
- Build (session 7's `agent_space/build.sh` with `--hip-arch gfx1100 -j $MAX_JOBS`, `MAX_JOBS=10`, under `utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 10 --no-rocm-rpath` -> "Warp build succeeded" (build 70.4 s); 44 warning lines, the known `nodiscard` set, none from `sort.cu`.
- Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty after the build and runs.

### Results (`python -m warp.tests -s autodetect ...`, one GPU, so `cpu` + `cuda_0`)

| run | gfx942 check, `67342f9f` | gfx1100, `67342f9f` |
|---|---|---|
| `-p test_utils.py --maxjobs 16` | Ran 115, OK (skipped=3) | **Ran 115 in 18.9 s, OK (skipped=3)**; 31 `segmented_sort` cases (15 `cuda_0`), all ok |
| `-p "test_apic*.py" --maxjobs 16` | Ran 182, OK (skipped=7) | **Ran 182 in 23.3 s, OK (skipped=7)**: 5 conditional graph nodes, 2 pause/resume (the CUDA 12.4 gates) |
| `-p test_tile_sort.py --maxjobs 16` | Ran 10, OK | **Ran 10 in 61.1 s, OK** |
| `python -m unittest` the three gfx950 failures (`test_segmented_sort_pairs_invalid_ranges_cuda_0`, `..._invalid_inferred_range_cuda_0`, `TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range_cuda_0`) | Ran 3, OK | **Ran 3, OK** |
| session 7's `segsort_gaps.py cuda:0` | 20 of 20 | **20 of 20** |
| session 7's `segsort_endbit.hip`, SDK `hipcc -O2 --offload-arch=gfx1100 -std=c++17` | 55 of 55; selector 0 at 14, 16, 28, 31, 32 | **55 of 55 OK**; selector **0 at end_bit 14, 16, 28, 31, 32**, 1 at 1, 4, 7, 8, 21, 24, i.e. `ceil(end_bit / 8)` passes, the same table as gfx942; so the copy kernel is right on wave32 where it runs (odd selector) |
| `rocprofv3 --kernel-trace --output-format csv` around `segsort_gaps.py cuda:0` | 20 of 20; 252 dispatches, 52 segmented radix sort, 0 copy-back | **20 of 20; 252 kernel dispatches, 52 rocPRIM segmented radix sort kernels, 0 `segmented_sort_copy_back_kernel`** |

`Warp CUDA error` lines: 0 in every log; no `FAIL` or `ERROR` line. No failure, so no reruns were needed.

Against session 6 (gfx1100, `5daf7903`, installed wheel): its one-GPU full suite (Ran 9461, OK, skipped=145) included these files, and its two-GPU `test_utils` run was 169 OK (skipped=6); this round's 115 is that file's `cpu` and `cuda_0` cases (each log here has exactly 54, 86 and 3 `cuda_0` cases, the same as the gfx942 check, so 169 - 54 = 115), with the skips' `cuda_1` copies gone. No `5daf7903` tree was rebuilt here: on gfx1100 the old full copy-back and the new one are both no-ops for 32-bit keys (selector 0), and session 6 already passed these files at `5daf7903`.

### What this leaves
The wave32 even-pass control is done; with gfx942 it shows `67342f9f` changes nothing on the arches whose 32-bit sorts end in the primary half. `feature:segment-offset-validation` still owes the nvcc check of `sort.cu` and the V100 run (surface records unchanged; they are the porter's). The endbit probe's odd-selector rows are wave32 evidence for the copy kernel itself, which Warp's own calls never reach on gfx1100.

## Forced p2p check (gfx950), 67342f9f

2026-12-21, requested by jeff Daily: "Phase 3 check (linux-gfx950), 5daf7903" left the two-GPU run with the `check_p2p()` override owed. Not a porter round: orient run only to sync, no lock taken, no stage or platform change, fork not edited and nothing pushed (clone push URL `DISABLED`). mi355 fleet host, two AMD Instinct MI355X, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept; `amd-smi process -g 0 1` empty and both GPUs at 0 % GFX activity before the runs. Every GPU run under `ulimit -c 0`, `timeout -k 30 1800` and a fresh `WARP_CACHE_PATH`, cwd `agent_space/`, the source tree first on `PYTHONPATH` (`agent_space/run.sh <label> <seconds> <python args>`, below), under `utils/timeit.sh warp-1.18 test`.

**Verdict: the forced set passes on gfx950, identical to porting session 6's forced run on gfx1100: Ran 6510, OK (skipped=2810), 15 error lines (14 x 906, 1 x 900).** Of the 13 cases that skip with "Peer-to-Peer transfers not supported", 5 run and pass and 8 skip on the recorded HIP capability gates, the same split as warp-1.17's gfx1100 validation. No failure, so there was nothing to check against warp-1.14 to 1.17's defect records. warp-1.17's gfx950 check (`4c51188a`) had one GPU only, so this is the first forced p2p run on gfx950 in any line.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17): `python -m pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx950]==10.2.0"`, then `usd-core==26.11 nlopt==2.11.0`, then `numpy==1.26.4`; `python -m rocm_sdk version` 10.2.0.
- Fresh clone `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, detached at `67342f9f0173b0b19c797c33ee9ddfc4485e5088` (= the branch tip), `git lfs pull`, LFS `pre-push` moved to `pre-push.lfs-original`.
- Build (`utils/timeit.sh warp-1.18 compile -- agent_space/build.sh`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx950 -j 32 --no-rocm-rpath` -> "Warp build succeeded", 40 `warning:` lines (the known `hipError_t` `nodiscard` set). Banner `Warp 1.18.0+rocm10.2.amd0`, ROCm 10.2, HIP runtime 7.17, both `"AMD Instinct MI355X" (288 GiB, gfx950:sramecc+:xnack-, mempool enabled)`, `CUDA peer access: Supported fully (all-directional)`; `wp.is_peer_access_supported` and `wp.is_mempool_access_supported("cuda:0", "cuda:1")` both True.
- Why the override: `/sys/class/iommu` has `ivhd0..3` and `/sys/kernel/iommu_groups` 190 entries, so upstream's `check_p2p()` returns False here although peer access works.
- Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty after the build and at the end.

### Results (library at `67342f9f`, both GPUs, one `unittest` process per row)
| run | result | error lines |
|---|---|---|
| forced: `p2p_forced.py warp.tests.cuda.test_multigpu warp.tests.cuda.test_streams warp.tests.cuda.test_unified_memory warp.tests.test_graph warp.tests.cuda.test_async` | **Ran 6510 tests in 48.2 s, OK (skipped=2810)** | 15 (14 x 906, 1 x 900) |
| control, not forced: `python -m unittest -v` on the same five modules | Ran 3726 tests in 60.3 s, OK (skipped=31), 13 of them "Peer-to-Peer transfers not supported" | 15 (the same) |
| porting session 6, forced, gfx1100 (`5daf7903`, installed wheel) | Ran 6510 in 102.5 s, OK (skipped=2810) | 15 (`test_streams`' set) |
| warp-1.17 validation, forced, gfx1100 (`01543347`) | Ran 6510 in 118.3 s, OK (skipped=2810) | 15 |

Forcing adds the 2784 generated `test_async` p2p cases (6510 - 3726); each skips on the mempool access revocation gate. The forced run's 2810 skips by reason: 2790 "HIP cannot revoke memory pool peer access (hipMemPoolSetAccess with hipMemAccessFlagsProtNone fails)" (the 2784 plus 6 in `test_unified_memory`/`test_graph`), 2 "HIP cannot instantiate a graph with kernel nodes on more than one device", 1 multi-device pinned-copy graph gate, 1 "HIP cannot classify memory pool pointers", and in pairs: "cuda:N cannot access CPU memory" (2 + 2), memory-measurement flakiness, HIP stream priority, conditional graph nodes, and the three CPU-only APIC/fill/copy cases.

The 13 p2p-gated cases with the override:
- run and pass (5): `test_multigpu_pingpong`, `test_multigpu_pingpong_streams`, `test_unified_memory_managed_array_cross_device_graph_capture_cuda_{0,1}`, `test_graph_launch_array_access_mode_checked_peer_access_cuda_capture`;
- skip on the revocation gate (5): `test_graph_launch_array_access_mode_checked_mempool_access_cuda_capture`, `test_unified_memory_verify_uses_mempool_access_for_cuda_mempool_allocations`, `..._verify_uses_parent_allocator_for_cuda_mempool_slices`, `..._verify_uses_parent_allocator_for_default_cuda_slices`, `..._verify_uses_peer_access_for_default_cuda_allocations`;
- skip on the multi-device graph gate (2): `test_stream_arg_graph_mgpu`, `test_stream_scope_graph_mgpu`;
- skip on the mempool pointer-classification gate (1): `test_unified_memory_checked_warns_for_unowned_cuda_mempool_pointer`.

### What this leaves
The override run owed by "Phase 3 check (linux-gfx950), 5daf7903" is done at the current head. Not run: the rest of the two-GPU file session and debug mode with two GPUs (deferral `hip-debug-module-load-hang-multi-gpu`). No surface entry moved.

### Scripts
`agent_space/run.sh`:
```bash
#!/bin/bash
# run.sh <label> <seconds> <python args...>: one GPU run, no core files, a timeout, a fresh kernel cache.
label=$1; secs=$2; shift 2
A="$(cd "$(dirname "$0")" && pwd)"
ulimit -c 0
export WARP_CACHE_PATH=$(mktemp -d "$A/cache.$label.XXXX")
export PYTHONPATH="$A/../projects/warp-1.18/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$A"
timeout -k 30 "$secs" "$FLEET_VENV/bin/python" "$@" > "$A/logs/$label.log" 2>&1
rc=$?
echo "rc $rc" >> "$A/logs/$label.log"
exit $rc
```

`agent_space/p2p_forced.py` (the same patch as warp-1.16/1.17's script of that name):
```python
# Run Warp test modules in one unittest process with upstream's check_p2p() forced True.
# Usage: python p2p_forced.py <module> [<module> ...]
import sys
import unittest

import warp._src.utils

warp._src.utils.check_p2p = lambda: True  # before the test modules import it

suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(m) for m in sys.argv[1:])
res = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if res.wasSuccessful() else 1)
```

## Windows optimization level of the released wheels (2026-12-22, coordinator, laptop, no GPU)

Question from jeff: clang-cl compiles at -O0 when it is given no /O flag; were the Windows release wheels optimized? Answer: yes, every Windows release from v1.14.0+rocm10.2.0 through v1.17.0-amd0, and the 1.18 build script is the same.
- **Build script:** `warp/_src/build_dll.py` at v1.14.0+rocm10.2.0, v1.15.0+rocm10.2.0, v1.16.1-amd0, v1.17.0-amd0 and release/1.18.0.amd0 compiles host sources with ROCm's clang-cl and `/Ox` in release mode, and HIP sources with the GNU-driver `clang++.exe ... -O3`. `build_llvm.py` builds the LLVM in warp-clang.dll as CMake MinSizeRel, upstream's choice for every OS.
- **What clang-cl does with the flags** (ROCm 10.2 Windows SDK, AMD clang 24.0.0git, `-###`, with `MSYS2_ARG_CONV_EXCL="*"` because Git Bash otherwise rewrites `/Ox` into a path and every variant looks like -O0): `/Ox` and `/O2` give cc1 `-O3` (`/O2` adds `-ffunction-sections`), no flag gives no `-O` (that is -O0), `/Od` gives `-O0`.
- **GPU code in the shipped wheels:** the `.hip_fat` section of each Windows release warp.dll against the `.hip_fatbin` of the same release's Linux warp.so, all 13 translation units unbundled with clang-offload-bundler, kernel metadata from `llvm-readelf --notes` and function sizes from the symbol table. gfx1100: 1.14 2729 vs 2728 kernels, 2,817,896 vs 2,816,316 code bytes, 20 vs 20 using scratch; 1.15 5816/5815, 5,757,460/5,754,856, 56/56; 1.16 5228/5227, 4,912,640/4,911,664, 48/48; 1.17 5126/5125, 4,878,880/4,877,904, 48/48. 1.17 gfx90a: 3,979,756 vs 3,974,044 bytes, 20/20 using scratch. The one extra kernel per Windows library and the small byte differences come from ABI-dependent templates (`long` is 32-bit on Windows); of the 836 kernels whose mangled names match, 817 are identical in registers, scratch and size. An -O0 device build would be several times larger, with scratch in most kernels.
- **Host code in the shipped wheels:** `wp_volume_get_voxel_size` in warp.dll of each release (1.14 to 1.17) keeps its arguments in registers and has the std::map lookup inlined as a loop; `wp_array_scan_int_host` has no argument home-slot spills; warp-clang.dll's `_wp_assert` is shrink-wrapped. None of these has -O0 code shape.
- **Kernels compiled at run time** do not depend on the host compiler: hipRTC gets an explicit `-O<level>` from Warp's optimization level, and CPU kernels are compiled by warp-clang's own LLVM with its own level.
Scripts and extracted files: `agent_space/w118/optcheck/` (cmp.py, tot.py; not committed).

## Phase 3 check (linux-gfx1201), 67342f9f

2026-12-22, requested by jeff Daily under "Ruling: gfx1201 host fault (2026-12-21)": the first gfx1201 check (`5daf7903`) stopped on a host fault; the host has since been power-cycled (up 8 minutes at the start, both cards at 519 MB `USED_VRAM`). Not a porter round: `port/warp-1.18` checked out and `orient.sh` run only to sync, no lock taken, no stage or platform change, fork not edited and nothing pushed (clone push URL `DISABLED`). Dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (this time the right indices); one-GPU runs used a subset of it. Every GPU run under `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, cwd `agent_space/`, its own session with stdin from `/dev/null`, the source tree first on `PYTHONPATH`, and the zombie reaper of the earlier check (`agent_space/run.sh <label> <seconds> <python args>`, below), under `utils/timeit.sh warp-1.18 test`.

**Verdict: the host fault is gone, and no failure points at the port or at a new ROCm defect.** The 30-start init check had 0 bad starts; no process crashed at init, and the reaper never fired in any run. Tiles in release and debug mode, geometry and texture files pass. The full default suite ran on one GPU four times (`--maxjobs` 4, 4, 3, 2) and on two GPUs twice (`--maxjobs` 4, 2); the one-GPU run at `--maxjobs 2` is **clean: Ran 9461, OK (skipped=149)**, with exactly the 13 expected error lines. Every failure in them is one class: the parallel workers fill the 16 GiB card (`USED_VRAM` sampled at 16283-16286 MB of 16304 MB, even at `--maxjobs 3`), a process that does not expect it gets a device out-of-memory, and where that OOM hits a `hipMallocAsync` (Warp's 1-byte priming allocation in `get_context_info`, or `wp_alloc_device_async`) the process then segfaults, the signature of ROCm/rocm-systems#17242 (warp-1.17's `hip-freeasync-after-mallocasync-oom-double-free`, closed by jeff as superseded by that issue). Each failing test passes alone 3 of 3, and a probe reproduces the exact failure with a card filled by another process (below). None of the named intermittents appeared. The two-GPU run at `--maxjobs 2` still had one out-of-memory error (`test_cuda_graph_alloc_transient_stream_cuda_0`, OOM in `wp_cuda_graph_launch`, the case warp-1.17's Finding 1 also recorded), OK alone 3 of 3.

### Step 1: startup check (before any build)
`agent_space/startcheck.sh <ROCm 10.2 root> <log>`: 30 fresh `python -I hipinit.py <root>` processes (the earlier check's ctypes probe: load the job venv's ROCm 10.2 `libamdhip64.so.7`, call `hipGetDeviceCount`), each under `ulimit -c 0` and `timeout 60`, `HIP_VISIBLE_DEVICES=0,1`: **30 of 30 exit 0, each `rc 0 count 2`**. (`core_pattern` still pipes to apport.) The earlier check had 7 to 13 bad starts per 30 on this host.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17, ROCm 10.1.0 linked from the image): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1201]==10.2.0"` -> `python -m rocm_sdk version` 10.2.0, `libamdhip64.so.7.17.26434`; then `pip install usd-core nlopt build` (usd-core 26.11, nlopt 2.11.0), which pulled numpy 2.4.6 over 1.26.4, so `pip install --no-deps --force-reinstall numpy==1.26.4`: afterwards only `numpy-1.26.4.dist-info` is present, scipy 1.10.1 imports and `nlopt.opt(nlopt.LD_MMA, 2)` builds.
- git-lfs 3.4.1 from its GitHub release into `agent_space/bin` (sha256 `1772dc260961db27958088740b7e9ecebf945abad8c2d504d412448f53faf147`, the earlier check's).
- Fresh clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, push URL `DISABLED`, `git checkout 67342f9f0173b0b19c797c33ee9ddfc4485e5088` (= `origin/release/1.18.0.amd0`), `git lfs pull`, `git lfs fsck` OK, LFS `pre-push` moved to `pre-push.lfs-original`.
- Build (`agent_space/build.sh` under `utils/timeit.sh warp-1.18 compile`, 48.5 s): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1201 --no-rocm-rpath -j 24` -> "Warp build succeeded", 40 `warning:` lines, all the known `hipError_t` `nodiscard` set. Banner `Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `"cuda:0"` and `"cuda:1"` : `"AMD Radeon RX 9070 XT" (16 GiB, gfx1201, mempool enabled)`, `CUDA peer access: Not supported` (as in warp-1.15 to 1.17 on this host, so no `check_p2p()` override applies); `Device.arch` 120.
- Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty at the end.

### Results (library at `67342f9f`, `python -m warp.tests -s autodetect ...`)
| run | devices | result |
|---|---|---|
| `-p "test_tile*.py" --maxjobs 4` | HIP 0 | **Ran 1021 in 189.1 s, OK (skipped=17)**, 0 `Warp CUDA error` lines |
| `-p "test_tile*.py" --maxjobs 4 --warp-debug`, every tile file except `test_tile_struct.py` (`-k warp.tests.tile.<file>.` for the other 32 files) | HIP 1 | **Ran 992 in 298.6 s, OK (skipped=17)**, 0 error lines |
| `test_tile_struct.py` in debug mode without `test_tile_struct_constructor_assign_stack_cpu` (`agent_space/run_except.py debug warp.tests.tile.test_tile_struct test_tile_struct_constructor_assign_stack_cpu`) | HIP 1 | **Ran 28, OK** |
| `--maxjobs 4 -k warp.tests.geometry.` | HIP 0 | **Ran 433 in 73.2 s, OK (skipped=1)**: `TestDelaunay.test_flip_graph_capture_cuda_0` (conditional graph nodes) |
| `--maxjobs 4 -k warp.tests.cuda.test_texture` (`test_texture.py` 233, `test_texture_compiler.py` 56) | HIP 0,1 | **Ran 289 in 20.9 s, OK (skipped=1)**: `test_texture_interop_requires_hardware` ("No suitable devices"); `test_texture_sample_rejects_32bit_int_{cpu,cuda_0,cuda_1}` ok |
| full suite 1, `--maxjobs 4` | HIP 0 | Ran 9461 in 512.0 s, FAILED (failures=1, errors=4396, skipped=98): out-of-memory, then the runner's process pool broke ("86/243 suites completed"; 4395 tests reported as crashed). Below |
| full suite 2, `--maxjobs 4`, `PYTHONFAULTHANDLER=1`, VRAM sampled every second | HIP 0 | Ran 9461 in 803.9 s, FAILED (failures=3, skipped=149): three CPU tile cases whose child process segfaults at exit after an OOM. Below |
| full suite 3, `--maxjobs 3`, the same | HIP 0 | Ran 9461 in 996.3 s, FAILED (failures=1, skipped=149): `TestTilePrint.test_register_tile_cpu_blocks`, the same signature |
| full suite 4, `--maxjobs 2`, the same | HIP 0 | **Ran 9461 in 1889.9 s, OK (skipped=149)**, the 13 expected error lines (7 x 906, 3 x 719, 2 x 1, 1 x 2 `alloc_cache_alloc`); `USED_VRAM` still reached 16278 MB in the last 220 s |
| full suite, two GPUs, `--maxjobs 4`, the same | HIP 0,1 | Ran 13779 in 817.2 s, FAILED (failures=1, skipped=209): `TestTileSort.test_tile_sort_heap_backed_cpu_cpu`, the same signature |
| full suite, two GPUs, `--maxjobs 2`, the same | HIP 0,1 | Ran 13779 in 2393.9 s, FAILED (errors=1, skipped=209): `TestGraph.test_cuda_graph_alloc_transient_stream_cuda_0`, `RuntimeError: Graph launch error: Warp CUDA error 2: out of memory (in function wp_cuda_graph_launch, warp/native/warp.cu:5182)`, plus 1 x `2: out of memory (wp_cuda_stream_synchronize)`; the 27 expected error lines otherwise. Alone (`python -m unittest -v <id>`, HIP 0,1): **OK 3 of 3** |

- Tile skips, both modes: MathDx 8 + 4, the 64 KiB budget 4 (66688 x2, 66816, 67584 bytes needed), NVRTC 1, the 17 of the earlier gfx1201 check and of gfx1100/gfx942 for one GPU. Debug total 992 + 28 pass, 17 skip, the one upstream CPU case left out. Passing in both modes: `test_tile_sort_radix_path_cuda_0`, `test_tile_reduce_struct_texture_field{,_single_warp}_cuda_0`.
- Test counts: one GPU 9461 (`cpu` 3087, `cuda_0` 3265), two GPUs 13779 (`cpu` 3125, `cuda_0` 3265, `cuda_1` 3131), the same totals as porting session 6's gfx1100 suites. Every skip in the two-GPU junit has a recorded reason: conditional graph nodes and pause/resume (1.14 ruling), "No suitable devices" 28, MathDx 16 + 8, JAX too old 10, "Insufficient free memory" 10 (below), the shared-memory budget 8, the no-peer and no-mempool-access gates of this pair (6 "Peer-to-Peer transfers not supported", 6 + 3 + 1 + 1 + 1 access gates), Matplotlib 5, the HIP graph instantiation gate 3, C.4's PTX checks 3, warp-clang ASan 4, and the pairs and singles of session 6's list. One GPU: 149, the same reasons with the one-GPU gates, 4 of them "Insufficient free memory".
- `Warp CUDA error` lines: full suite 2 has the one-GPU set of 13 (7 x 906, 3 x 719, 2 x 1, 1 x 2 `alloc_cache_alloc` from `test_oom_failure`) plus 3 x `2: out of memory (get_context_info, warp.cu:416)`, one per failing child; the two-GPU suite has the set of 27 (14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900) plus 1 such line; suite 3 has 13 + 1; suite 4 has exactly the 13.
- Known intermittents ("For validators"): none appeared. In suites 2 and the two-GPU suite the radix-sort bit-range cases, `test_array_runtime_zero_step_*`, `test_devices_can_access_self_cuda_*`, `test_tape_copy_adjoint_stream_cuda_*`, `test_texture_sample_rejects_32bit_int_*` and the three int32 segmented-sort cases that failed on gfx950 at `5daf7903` (`test_segmented_sort_pairs_invalid_ranges`, `..._invalid_inferred_range`, `TestApicSegmentedSort.test_capture_with_invalid_segmented_sort_range`) all pass (21 and 32 such cases ok); 2813 pool-off `TestAsync` copies pass in the two-GPU suite.
- Host health during the runs: the reaper found no zombie in any run (no `*.reaped` file), no `Fatal Python error` or `Segmentation fault` in any runner log outside the children named below, `USED_VRAM` back to 519 MB on both cards after every run, no process left behind.

### The failures: device memory exhausted by the suite's workers, then ROCm/rocm-systems#17242
- Full suite 1: `Warp CUDA error 2: out of memory (wp_alloc_device_async, warp.cu:1197)` in `TestDeterministicCounter.test_counter_phase0_suppresses_strided_gap_view_cuda_0` (ERROR, `Failed to allocate 16 bytes on device 'cuda:0'`), then `2: out of memory (check_kernel_launch, deterministic.cu:75)` and `test_counter_reproducibility_cuda_0` FAIL ("counter runs differ", 1024 of 1024: the second launch did not run). Later in the run the process pool broke; run without `PYTHONFAULTHANDLER`, so which worker died is not known, but a worker whose `hipMallocAsync` failed dying afterwards is #17242's signature. This is warp-1.17's Finding 1 (porting session 5: an OOM in `wp_alloc_device_async`, then "process pool broken") at `--maxjobs 4` instead of 6. Both deterministic cases alone (`python -m unittest -v <both ids>`, HIP 1): **OK 3 of 3**.
- Full suites 2, 3 and two-GPU: the failing tests (`TestTilePrint.test_register_tile_cpu_blocks`, `TestTileSort.test_tile_sort_heap_backed_cpu_cpu`, `TestTileSort.test_tile_sort_surviving_lane_heap_backed_cpu_cpu`) each run a CPU-only kernel in a child process (`run_python_subprocess`, which hides only `CUDA_VISIBLE_DEVICES`, so the child still opens the HIP device). The child prints its result (`[1 2 3 4 5 6 7 8] = tile(...)`, `ok`), then logs `Warp CUDA error 2: out of memory (in function get_context_info, warp/native/warp.cu:416)` and dies with SIGSEGV (rc -11). `warp.cu:416` is upstream's `check_cuda(cudaMallocAsync(&dummy, 1, NULL))`, the driver-bug workaround that primes a new context's default-stream pool; followed by `cudaFreeAsync(dummy)` of the null pointer. Alone (`python -m unittest -v <three ids>`, HIP 0): **OK 3 of 3**; `test_tile_sort_heap_backed_cpu_cpu` alone with both GPUs visible: **OK 3 of 3**.
- **Probe** (`agent_space/probes/fill_vram.py` and `child.py`, below), HIP 1: one process fills the card with `hipMalloc` (256 MiB, then 16 MiB, then 1 MiB blocks until each fails: 15758 MiB held, `USED_VRAM` 16277 MB) and holds it; meanwhile `child.py` (start Warp, one CPU kernel, print, exit) under `run.sh`: **3 of 3 print `ok 8`, log the same `get_context_info, warp.cu:416` OOM line, and segfault (rc 139)**. With the holder gone: 3 of 3 `ok 8`, rc 0. So the failure needs only a full card at the moment a Warp process starts, whatever fills it.
- What fills the card: VRAM sampled once a second rose above 12 GB at about 580 s and stayed at 15.5-16.3 GB for the last 100 to 140 s of suites 2 and 3 (the tile classes run last, which is where the CPU-block children sit). warp-1.17's Finding 1 gives the mechanism: the HIP allocation cache keeps each worker's freed blocks up to the device's total memory (no environment knob for the threshold; `WARP_ENABLE_HIP_ALLOC_CACHE=0` turns it off, and then any caught OOM in a `hipMallocAsync` crashes at exit, #17242). 1.18's suite has 717 more tests than 1.17's (9461 against 8744 on one GPU) and new CPU-block tests that start child processes late in the run, so `--maxjobs 4`, which passed 1.17 on these cards, is no longer enough; `--maxjobs 3` failed the same way, and `--maxjobs 2` passed on one GPU. With two GPUs at `--maxjobs 2` each worker also holds cached memory on both cards, and the one OOM there (a graph launch) is warp-1.17 Finding 1's second case; that process did not crash, since the graph launch's OOM is not a failed `hipMallocAsync`.
- The same cache effect inside one process: `test_copy_large_stride_*` and `test_fill_large_*` need 12 GB free and skip under the suite ("Insufficient free memory"). Alone (`-k test_copy_large_stride -k test_fill_large --maxjobs 1`, HIP 0,1, three times): `test_fill_large_cuda_{0,1}` and `test_copy_large_stride_cpu_cpu` pass, the 8 cross-device copies skip, because `test_fill_large` ran first in the process and its 8.6 GB stays cached. `-k test_copy_large_stride` alone: `cpu_cpu`, `cpu_cuda0`, `cpu_cuda1`, `cuda0_cpu`, `cuda1_cpu` pass; `cuda0_cuda0`, `cuda0_cuda1`, `cuda1_cuda0`, `cuda1_cuda1` skip (each card reports 16.2-16.5 GB free in a fresh process).
- Not a port defect: the failing code paths (CPU tile kernels, the deterministic counter) are unrelated to the device memory they lose, each passes alone, and the probe fails without any test. Not a new ROCm defect: the crash after a failed `hipMallocAsync` is ROCm/rocm-systems#17242 (warp-1.17 deferral `hip-freeasync-after-mallocasync-oom-double-free`, closed as superseded by it on 2026-12-15); nothing in warp-1.14 to 1.18's notes or deferrals describes a separate defect here. The earlier check's HIP-init segfaults (with no memory pressure, at the first `hipGetDeviceCount`) did not recur.

### For jeff
1. The host repair worked: 0 of 30 bad starts, no init crash, no zombie in any GPU run of this check.
2. gfx1201 has one clean full suite at `67342f9f`: one GPU, `--maxjobs 2` (9461 OK). Both two-GPU suites (`--maxjobs` 4 and 2) failed one test each on device out-of-memory, each OK alone 3 of 3, so there is no clean two-GPU suite. Every failure seen is the OOM-then-#17242 class above and passes alone; whether that is enough for this platform's Phase 3 evidence, or a clean suite at lower parallelism is required, is your call. The suite needs less parallelism on these 16 GiB cards than "For validators" says (`--maxjobs 4`). The underlying cause is the HIP allocation cache keeping each worker's freed blocks up to the card's total memory (warp-1.17 Finding 1's note for you); a lower default threshold, or a test-runner setting that turns it down, would let the suite share a small card, and that is a port design change, not something this check could make.
3. Not run here: the GL interop under GLX (the plan's gfx1201 row; porting session 6 ran the same code path on gfx1100), the two-GPU file session and forced p2p (no peer access on this pair, so the override does not apply), and debug mode with two GPUs (deferral `hip-debug-module-load-hang-multi-gpu`).

### For validators (added)
- linux-gfx1201 (16 GiB RX 9070 XT): at `--maxjobs 4` and 3 the 1.18 suite fills the card in its last minutes; a CPU test whose child logs `out of memory (get_context_info, warp.cu:416)` and exits -11, or an OOM followed by "process pool broken", is that, not a finding. Rerun it alone. Use `--maxjobs 2` for the one-GPU suite (clean here); with two GPUs even `--maxjobs 2` hit one graph-launch OOM.
- `test_copy_large_stride_*` and `test_fill_large_*` skip under the suite on 16 GiB cards; run `-k test_copy_large_stride` alone to exercise the CPU-device pairs.

### Surface
No entry moved (a check, not a porter round). This is gfx1201 evidence at `67342f9f` for `test:tile` and `device:tile-wavefront-width` (release and debug), `feature:device-textures` (hardware sampler), the geometry entries, and `test:warp-tests-default-suite` subject to item 2 above.

### Scripts
`agent_space/startcheck.sh` (with the earlier check's `hipinit.py`, unchanged):
```bash
#!/bin/bash
# 30 fresh processes that only call hipGetDeviceCount, each under ulimit -c 0 and timeout 60.
# Usage: startcheck.sh <rocm root> <log>
ulimit -c 0
for i in $(seq 1 30); do
  out=$(timeout 60 "$FLEET_VENV/bin/python" -I "$(dirname "$0")/hipinit.py" "$1" 2>&1); rc=$?
  echo "$i exit=$rc $out" >> "$2"
done
```
`agent_space/run.sh` (the earlier check's reaper, run in the foreground loop):
```bash
#!/bin/bash
# run.sh <label> <seconds> <python args...>: one GPU run with the source tree on PYTHONPATH, no core files,
# a timeout, a fresh kernel cache, cwd outside the tree, its own session and stdin from /dev/null.
# Zombies of this run with live threads (a crash stuck in the apport core pipe) are logged to <log>.reaped and killed.
label=$1; secs=$2; shift 2
A="$(cd "$(dirname "$0")" && pwd)"
ulimit -c 0
export WARP_CACHE_PATH=$(mktemp -d "$A/cache.$label.XXXX")
export PYTHONPATH="$A/../projects/warp-1.18/src${PYTHONPATH:+:$PYTHONPATH}"
log="$A/logs/$label.log"
cd "$A"
setsid timeout -k 60 "$secs" "$FLEET_VENV/bin/python" "$@" > "$log" 2>&1 < /dev/null &
pid=$!
while kill -0 $pid 2>/dev/null; do
  for p in $(ps -eo pid,stat | awk '$2 ~ /^Z/ {print $1}'); do
    t=$(ls /proc/$p/task 2>/dev/null | sed -n 2p)
    [ -n "$t" ] || continue
    if tr '\0' '\n' < /proc/$p/task/$t/environ 2>/dev/null | grep -qx "WARP_CACHE_PATH=$WARP_CACHE_PATH"; then
      echo "$(date -Is) reaped pid $p exit_code=$(awk '{print $52}' /proc/$p/stat) threads=$(ls /proc/$p/task | wc -l)" >> "$log.reaped"
      kill -KILL $p
    fi
  done
  sleep 10
done
wait $pid; rc=$?
echo "rc $rc" >> "$log"
exit $rc
```
`agent_space/vram.sh`:
```bash
#!/bin/bash
# Sample USED_VRAM of both cards once a second until <stopfile> exists. Usage: vram.sh <out> <stopfile>
while [ ! -e "$2" ]; do
  echo "$(date +%s) $(amd-smi metric -m -g 0 1 2>/dev/null | awk '/^GPU:/{g=$2} /  USED_VRAM:/{printf "g%s=%s ", g, $2}')" >> "$1"
  sleep 1
done
```
`agent_space/probes/fill_vram.py` (run with `python -I fill_vram.py <rocm root>`, stdin from a FIFO held open while the child runs):
```python
# Fill the visible GPU with hipMalloc blocks (256 MiB, then 16 MiB, then 1 MiB, until each fails), print the
# count, then hold until stdin closes. Usage: python fill_vram.py <rocm root>
import ctypes, glob, sys
lib = ctypes.CDLL(glob.glob(sys.argv[1] + "/lib/libamdhip64.so.7")[0])
held = 0
for size in (256 << 20, 16 << 20, 1 << 20):
    while True:
        p = ctypes.c_void_p()
        if lib.hipMalloc(ctypes.byref(p), ctypes.c_size_t(size)) != 0:
            break
        held += size
print("held MiB", held >> 20, flush=True)
sys.stdin.read()
```
`agent_space/probes/child.py` (`agent_space/run.sh probe_full_<i> 120 probes/child.py`):
```python
# What the failing tests' children do: start Warp, run one CPU kernel, print ok, exit.
import warp as wp
@wp.kernel
def k(a: wp.array(dtype=int)):
    a[wp.tid()] = 1
a = wp.zeros(8, dtype=int, device="cpu")
wp.launch(k, dim=8, inputs=[a], device="cpu")
print("ok", a.numpy().sum(), flush=True)
```
`agent_space/run_except.py` is the earlier gfx950/gfx1201 checks' script of that name.

## Ruling: gfx1201 Phase 3 evidence at 67342f9f (2026-12-22)

jeff ruled (a): the "Phase 3 check (linux-gfx1201), 67342f9f" results are accepted as gfx1201's Phase 3 evidence as they stand. The one-GPU full suite is clean at `--maxjobs 2` (9461 OK); each two-GPU suite failed one test on device out-of-memory (the HIP allocation cache filling the 16 GiB card, then ROCm/rocm-systems#17242 where the OOM hits `hipMallocAsync`), and each such test passes alone 3 of 3. No two-GPU rerun at `--maxjobs 1`. Validators on 16 GiB cards run the suite at `--maxjobs 2` (see "For validators (added)" in that section).

## Release-notes check (linux-gfx90a), 67342f9f

2026-12-22, requested by jeff Daily: three bullets of the draft 1.18 release notes were carried from 1.17 without a 1.18 run. Evidence only: orient run only to sync, no lock, no stage or platform change, fork not edited or pushed. One MI250X GCD (`gfx90a:sramecc+:xnack-`, 64 GiB), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept, no GPU process before the runs. Every GPU run under `ulimit -c 0`, a `timeout` and (for Warp) a fresh `WARP_CACHE_PATH`, cwd outside the tree.

| item | verdict on gfx90a at `67342f9f` |
|---|---|
| 1. MI250 texture bullet | **still holds** |
| 2. CLOSEST with an explicit LOD, 1/512 texel | **not confirmed here, and it does not apply to MI250**: 0 of 65536 differ. The effect was measured on gfx1100, and MI250 cannot show it (below). It still needs a 1.18 run on a GPU that has the explicit-LOD instruction (gfx1100 or gfx1201) |
| 3. `__frsqrt_rn` / `__fsqrt_rn` | **still holds**: 11.04 % and 15.11 % wrong, max 1 ulp |
| texture tests | **Ran 176 in 45.8 s, OK (skipped=4)**, 0 `Warp CUDA error` lines |

### Environment
- ROCm 10.2.0 wheels, `device-gfx90a` included, were already linked into the job venv from the image (`python -m rocm_sdk version` 10.2.0; Python 3.11.18, numpy 1.26.4), so session 1's `pip install` was not needed. `usd-core` and `nlopt` not installed.
- git-lfs is not on this host: v3.8.1 from its GitHub release, sha256 checked, unpacked in the job directory.
- Fresh clone with `GIT_LFS_SKIP_SMUDGE=1`, detached at `67342f9f0173b0b19c797c33ee9ddfc4485e5088`, `git lfs pull` (72 files, `git lfs fsck` OK), push URL `DISABLED`.
- `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx90a --no-rocm-rpath -j 64`: "Warp build succeeded", 40 warning lines. `git status --porcelain --untracked-files=no` empty at the end.
- The probes and the test run shared the one GPU at the same time, so no timing here is a benchmark.

### Where the evidence was
warp-1.17's notes hold only item 2 ("Phase 3 check (linux-gfx1100), 4c51188a", Hardware-sampled textures); 1.17 was not tested on MI250. Item 1 is from warp-1.14 `notes-archive.md` (Evidence session 2, linux-gfx90a, `c9595bce`) and warp-1.15 `notes-archive.md` (`189e2531`, `d6123863` and "Validation 2026-12-01 (linux-gfx90a): d6123863"). Item 3 is from warp-1.14 `notes-archive.md` (Porting session 5, item 5, gfx950; and the wave32 snippet probe). `sdf_probe.py`, `tex_capture.py`, `tex_alias.py`, `interop3d.py` and `tex3d.cpp` were run verbatim from those notes. `tex_hw.py`, `tex_closest.py`, `rsq.hip`/`judge.py`, `snipsq2.py` and `frsqrt.py` were container-local and are lost: they were rewritten from their descriptions (random seeds differ), and the two behind items 2 and 3 are kept below.

### Item 1: hardware and software sampling on gfx90a
`c9595bce`, `189e2531` and `d6123863` are ancestors of `67342f9f`.

| check | original (1.14 / 1.15) | at `67342f9f` |
|---|---|---|
| `is_texture_hardware_supported`, `is_texture3d_hardware_supported` | True, False | True, False |
| `sdf_probe.py cuda:0`: SDF (3D linear) vs CPU, vs analytic, RGBA8 (2D) vs CPU | 5.96e-08, 1.28e-03, 2.52e-03 | 5.96e-08, 1.28e-03, 2.52e-03, PASS |
| `sdf_probe.py cpu` | 0, 1.28e-03, 0 | 0, 1.28e-03, 0, PASS |
| `tex_capture.py cuda:0`, replays 0 to 2 | 1.19e-07 each | 1.19e-07 each, PASS |
| `tex_alias.py cuda:0`, plain and captured | 0 of 2048 wrong | 0 of 2048 wrong, PASS |
| `image_sample` count: `tex_capture.py` module (3D), `sdf_probe.py` module (one 3D, one 2D) | 0, 1 | 0, 1 |
| `tex3d`: 3D texture object, linear filter / `POINT=1` | 801 / 0 | 801 / 0 (1D and 2D: 0) |
| `interop3d.py`: 2D handles / 3D handles | valid / RuntimeError | valid / RuntimeError, with the message of `e78ee32f` |
| `AMD_LOG_LEVEL=3`, `-k test_texture1d_mipmap` | no `hipMipmappedArrayCreate`, no texture-object call | none of either, and no array creation. Control: `-k test_texture_lod_ignored_without_mipmaps` (hardware) logs 6 `hipArray3DCreate` and 6 `hipTexObjectCreate` |

`tex_hw.py` (new on gfx90a: 4096 random coordinates, no LOD, LOD 0 and LOD 1, GPU against CPU):
- 1D and 2D with one level: hardware (handle bit 0 clear). CLOSEST exact; LINEAR max 1.64e-03 (1D) and 2.30e-03 (2D), the gfx1100 figures.
- 1D and 2D with 3 levels: software (handle bit 0 set). CLOSEST exact; LINEAR max 5.96e-08 (1D) and 1.39e-06 (2D).
- 3D, 1 or 3 levels: software. CLOSEST exact; LINEAR max 5.96e-07.

So "the same results as Warp's CPU textures" is exact for CLOSEST and to the last bits for LINEAR, as the 1.14 text put it.

Interop of the software textures: `cuda_array` and `cuda_texture` raise for mipmapped 1D and 2D textures and work for single-level ones; `surface_access=True` gives a valid `cuda_surface` with one level and is refused with more. Not measured here: "slower than hardware sampling", and the MI300X, MI355X and Windows parts of the bullet.

### Item 2: CLOSEST with an explicit LOD
Original (gfx1100, 1.17): 1D, 64 texels, 65536 random coordinates; without LOD 0 differ, with LOD 0 129 differ, each within 1.95e-3 (2^-9) texel of a boundary and one texel up.

gfx90a at `67342f9f` (`tex_closest.py`): **0 of 65536 differ in every case**: 1D and 2D, no LOD and LOD 0, 1 level (hardware) and 3 levels (software), random coordinates and coordinates within 2^-7 texel of a boundary. CPU: 0 as well.

This is by construction, not a change from 1.17: gfx90a has no image sample instruction with an explicit level of detail, so since `d6123863` (1.15) `texture.h` drops the LOD there and issues the plain `image_sample`. Checked with the ROCm 10.2.0 compiler: a kernel around `tex1DLod` or `tex2DLod` compiles to a bare `s_endpgm` for gfx90a and to `image_sample_l` for gfx1100; no gfx90a code object of these runs has an explicit-LOD sample.

For the release notes:
- The sentence is too broad as written: "Where textures are sampled in hardware" includes MI250's single-level 1D and 2D textures, which do not show the effect. Suggested: "On Radeon GPUs, where textures are sampled in hardware, CLOSEST filtering with an explicit LOD can pick the next texel for coordinates within 1/512 of a texel of a texel boundary." Wording is jeff's call.
- The effect itself has no 1.18 run in these notes. The `texture.h` diff from `v1.17.0-amd0` adds the 32-bit integer check and CUDA-only code and leaves the HIP sample calls alone, so no change is expected (source reading, not a run). `tex_closest.py` below on gfx1100 or gfx1201 settles it.

### Item 3: `__frsqrt_rn` and `__fsqrt_rn`
Through `wp.func_native` snippets under hipRTC, one intrinsic per module (`rsq.py`):

| form | original, gfx950, every float in [1, 4) | gfx90a, every float in [1, 4) (16777216) | gfx90a, 2^20 random over 2^-60..2^60 |
|---|---|---|---|
| `__frsqrt_rn(x)` | 1851555 (11.04 %), max 1 ulp | **1851555 (11.04 %), max 1 ulp** | 116697 (11.13 %), max 1 ulp |
| `rsqrtf(x)` | identical to `__frsqrt_rn` | identical | identical |
| `__fsqrt_rn(x)` | 2535452 (15.11 %), 1 ulp | **2535452 (15.11 %), max 1 ulp** | 161681 (15.42 %), max 1 ulp |
| `sqrtf(x)` | 0 | 0 | 0 |
| `(float)(1.0 / sqrt((double)x))` | 0 | 0 | 0 |
| `1.0f / sqrtf(x)` | 26.00 %, max 1 ulp | 4362792 (26.00 %), max 1 ulp | 283832 (27.07 %), max 1 ulp |

The 1.14 wave32 probe over 2^-60..2^60 gave 11.0 % and 27.0 % for `__frsqrt_rn` and `1.0f / sqrtf(x)`. "Warp's own kernels do not use them" also holds: outside the tests, `git grep` finds the two names and `rsqrtf` only as definitions in `cuda_crt.h` (NVIDIA's CRT header).

### Texture tests
`python -m warp.tests -s autodetect -k warp.tests.cuda.test_texture` (matches `test_texture.py` and `test_texture_compiler.py`): Ran 176, OK, 4 skipped; 108 `cuda_0` and 63 `cpu` cases ok. The 4 skips are "No suitable devices": the three 3D interop registrations and `test_texture_interop_requires_hardware`, the same four as warp-1.14 and 1.15 on this arch. All mipmap cases, `test_texture_lod_ignored_without_mipmaps` and `test_texture_sample_rejects_32bit_int` pass on `cuda_0`.

### Probe sources
`tex_closest.py`:
```python
# CLOSEST sampling, texel index stored as the texel value, against floor(u * W) computed exactly.
# Random coordinates (65536) and coordinates placed around every texel boundary; no LOD and LOD 0; 1 and 3 mip levels.
import numpy as np
import warp as wp

wp.init()
dev = wp.get_device("cuda:0")
print(dev.arch_name, "hw 1D/2D", dev.is_texture_hardware_supported, "hw 3D", dev.is_texture3d_hardware_supported)
W, H = 64, 32

@wp.kernel
def s1(t: wp.Texture1D, u: wp.array(dtype=float), a: wp.array(dtype=float), b: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = wp.texture_sample(t, u[i], dtype=float)
    b[i] = wp.texture_sample(t, u[i], dtype=float, lod=0.0)

@wp.kernel
def s2(t: wp.Texture2D, u: wp.array(dtype=wp.vec2f), a: wp.array(dtype=float), b: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = wp.texture_sample(t, u[i], dtype=float)
    b[i] = wp.texture_sample(t, u[i], dtype=float, lod=0.0)

def coords(n, size, seed):
    r = np.random.default_rng(seed)
    rnd = r.random(n, dtype=np.float32)
    k = r.integers(1, size, n)
    off = r.uniform(-2.0**-7, 2.0**-7, n)  # texels
    return {"random": rnd, "near-boundary": ((k + off) / size).astype(np.float32)}

def report(label, got, x, size):
    # x: exact u * size (size is a power of two, so float64 is exact)
    want = np.minimum(np.floor(x), size - 1)
    bad = np.nonzero(got != want)[0]
    msg = f"{label}: {len(bad)} of {len(got)} differ"
    if len(bad):
        d = np.abs(x[bad] - np.round(x[bad]))
        msg += f", max distance to boundary {d.max():.4e} texel, step min/max {(got-want)[bad].min():+.0f}/{(got-want)[bad].max():+.0f}"
    print(msg)

N = 65536
kw = dict(filter_mode=wp.TextureFilterMode.CLOSEST, address_mode=wp.TextureAddressMode.CLAMP, normalized_coords=True)
for mips in (1, 3):
    for d in (dev, wp.get_device("cpu")):
        t1 = wp.Texture1D(np.arange(W, dtype=np.float32), num_mip_levels=mips, device=d, **kw)
        img = np.tile(np.arange(W, dtype=np.float32), (H, 1))
        t2 = wp.Texture2D(img, num_mip_levels=mips, device=d, **kw)
        tag = [("software" if int(t.id) & 1 else "hardware") if d.is_cuda else "cpu" for t in (t1, t2)]
        for name, u in coords(N, W, 0).items():
            x = u.astype(np.float64) * W
            a, b = wp.zeros(N, dtype=float, device=d), wp.zeros(N, dtype=float, device=d)
            wp.launch(s1, dim=N, inputs=[t1, wp.array(u, dtype=float, device=d), a, b], device=d)
            report(f"{d} 1D mips={mips} ({tag[0]}) {name} no LOD", a.numpy(), x, W)
            report(f"{d} 1D mips={mips} ({tag[0]}) {name} LOD 0 ", b.numpy(), x, W)
            uv = np.stack([u, np.full(N, 0.51, np.float32)], 1)
            wp.launch(s2, dim=N, inputs=[t2, wp.array(uv, dtype=wp.vec2f, device=d), a, b], device=d)
            report(f"{d} 2D mips={mips} ({tag[1]}) {name} no LOD", a.numpy(), x, W)
            report(f"{d} 2D mips={mips} ({tag[1]}) {name} LOD 0 ", b.numpy(), x, W)
```

`rsq.py`:
```python
# Exhaustive accuracy of one intrinsic per module, through wp.func_native (hipRTC), over every float in [1, 4), which
# covers all normal floats (f(4x) is an exact power of two times f(x)); then 2^20 inputs over 2^-60..2^60.
import numpy as np
import warp as wp

wp.init()
dev = wp.get_device("cuda:0")
print(dev.arch_name)
LO, N = 0x3F800000, 1 << 24

def ref_sqrt(x):  # correctly rounded: 53 >= 2 * 24 + 2
    return np.sqrt(x.astype(np.float64)).astype(np.float32)

def ref_rsqrt(x):  # float64 result, with an exact integer check wherever it is close to a rounding boundary
    d = 1.0 / np.sqrt(x.astype(np.float64))
    r = d.astype(np.float32)
    lo, hi = np.nextafter(r, np.float32(0)).astype(np.float64), np.nextafter(r, np.float32(np.inf)).astype(np.float64)
    m = np.where(d < r, (lo + r) / 2, (hi + r) / 2)
    close = np.nonzero(np.abs(d - m) < 1e-14 * d)[0]
    for i in close:
        a, b = float(m[i]).as_integer_ratio()
        p, q = float(x[i]).as_integer_ratio()
        above = p * a * a < q * b * b  # 1/sqrt(x) > m
        nb = hi[i] if m[i] > r[i] else lo[i]
        r[i] = max(float(r[i]), float(nb)) if above else min(float(r[i]), float(nb))
    print(f"  (rsqrt reference: {len(close)} near-midpoint inputs settled exactly)")
    return r

def measure(expr, x):
    def native(x: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32), tid: int): ...
    f = wp.func_native("""
#if defined(__CUDA_ARCH__)
    out[tid] = %s;
#else
    out[tid] = -1.0f;
#endif
""" % expr.replace("X", "x[tid]"))(native)
    @wp.kernel(module="unique")
    def k(x: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
        f(x, out, wp.tid())
    out = wp.zeros(len(x), dtype=wp.float32, device=dev)
    wp.launch(k, dim=len(x), inputs=[wp.array(x, dtype=wp.float32, device=dev), out], device=dev)
    return out.numpy()

r = np.random.default_rng(0)
sets = {"every float in [1,4)": np.arange(LO, LO + N, dtype=np.uint32).view(np.float32),
        "2^20 over 2^-60..2^60": np.exp2(r.uniform(-60, 60, 1 << 20)).astype(np.float32)}
for label, x in sets.items():
    print(label)
    rs, rr = ref_sqrt(x), ref_rsqrt(x)
    got = {}
    for e, ref in (("__frsqrt_rn(X)", rr), ("rsqrtf(X)", rr), ("(float)(1.0 / sqrt((double)X))", rr), ("1.0f / sqrtf(X)", rr),
                   ("__fsqrt_rn(X)", rs), ("sqrtf(X)", rs)):
        g = got[e] = measure(e, x)
        d = g.view(np.int32).astype(np.int64) - ref.view(np.int32)
        print(f"  {e:34s} wrong {np.count_nonzero(d)} of {len(x)} ({100*np.count_nonzero(d)/len(x):.2f}%), ulp min/max {d.min():+d}/{d.max():+d}")
    print("  rsqrtf identical to __frsqrt_rn:", np.array_equal(got["__frsqrt_rn(X)"], got["rsqrtf(X)"]))
```

## Release-notes check (linux-gfx1100), 67342f9f

2026-12-22, requested by jeff: two bullets of the draft 1.18 release notes were carried from 1.17 without a 1.18 run. Evidence only: `orient.sh` run only to sync, no lock, no stage or platform change, fork not edited or pushed. Fleet job `rx7900-20261222-142256`; one AMD Radeon Pro W7800 48GB (`gfx1100`), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept (PCI `0000:43:00.0`). Every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH`. Other jobs were running on this host; nothing here measures time.

| item | verdict on gfx1100 at `67342f9f` |
|---|---|
| 1. `wp.GLTextureResource` not supported (ROCm/rocm-systems#15971) | **still holds**: registers, then `map()` raises `ValueError: Invalid CUDA array dimensionality, expected 2, got 3`; HIP reports `Depth 1` and rejects all three copies with `hipErrorInvalidValue` |
| 2. CLOSEST with an explicit LOD, within 1/512 texel of a boundary | **still holds**: 112 of 65536 random samples take the next texel, farthest exactly 1/512 texel from the boundary; 0 without a LOD |

### Environment
- Job venv `$FLEET_VENV`, Python 3.11.18, ROCm 10.2.0 wheels with `device-gfx1100` already linked in from the image (`python -m rocm_sdk version` 10.2.0), so session 1's `pip install` was not needed; HIP runtime 7.17.26434; numpy 1.26.4; `pyglet==2.1.19` added to the job venv.
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, HEAD `67342f9f0173b0b19c797c33ee9ddfc4485e5088`, push URL `DISABLED`. The image has no git-lfs; 3.4.1 was unpacked under the job directory, and `git lfs pull` ran after the GPU runs (none of them reads an LFS asset).
- Build: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 16 --no-rocm-rpath` -> "Warp build succeeded", 40 warnings, all the known `nodiscard` set. `git status --porcelain --untracked-files=no` empty at the end.

### 1. GL textures (ROCm/rocm-systems#15971)
1.17's notes have no GL texture reproducer: they carry warp-1.14's ruling, and only GL buffers were run in 1.17. So the original scripts were used unchanged: `gl_texture.py`, `hip_gl_image_desc.py`, `hip_gl_image_copy.py`, `gl_buffer.py` and `mesa_interop_info.py` from warp-1.14's notes, and the script in our comment on the issue (issuecomment-7143959160). The GL setup is 1.17's: GLX under Xwayland 23.2.6 and headless Weston 13.0.0 with the GL renderer, Mesa 25.2.8 (radeonsi), clients with `DISPLAY=:0 DRI_PRIME=pci-0000_43_00_0`. `mesa_interop_info.py glx`: `ret 0 pci 0000:43:00.0 vendor 1002 device 7449`, the HIP device.

| run | result |
|---|---|
| `gl_buffer.py glx interop` (control) | all four cases 0 mismatches, **RESULT PASS** |
| `gl_texture.py glx` | `registered`, then `map()`: `ValueError: Invalid CUDA array dimensionality, expected 2, got 3` (`texture.py:311`), the same error as 1.14 |
| `hip_gl_image_desc.py` | register, map and get-array `hipSuccess`; GL-mapped array `W 64 H 32 D 1`, info extent `64 x 32 x 1`; `hipArray3DCreate(Depth=0)` array `D 0`, `64 x 32 x 0` |
| `hip_gl_image_copy.py` | GL-mapped array: `hipMemcpy3D`, `hipMemcpy2DFromArray`, `hipMemcpy2DToArray` all `1 hipErrorInvalidValue`, GL read-back 8192 of 8192 mismatches; `hipArray3DCreate` array: all `hipSuccess`, 0 of 8192 |
| issue comment's script | `GL-mapped 64x32 RGBA8 array: Depth 1, hipMemcpy2DFromArray hipErrorInvalidValue, hipMemcpy2DToArray hipErrorInvalidValue`; `hipArray3DCreate`: `Depth 0`, both `hipSuccess`; the comment's gfx1201 output exactly |
| `TEX_DEPTH_SHIM=1 gl_texture.py glx`, `67342f9f`, twice (once alone) | maps as `Texture2D` 64x32, `copy_to` fails with error 1, then the sampling kernel faults: `Warp CUDA error 700: an illegal memory access` |
| the same with the `v1.17.0-amd0` release wheel | the same error 700 |

The last two rows differ from 1.14's record on gfx1201, where the shim let a kernel read every texel exactly. The 1.17 wheel fails the same way on this card, so it is not a 1.18 change; whether the difference is the arch, the driver or something else was not measured. It does not touch the bullet (the shim is test-only), but it matters for 1.14's idea of making sampling work by reporting `Depth 0`: that would not be enough on gfx1100.

A first round of these scripts was discarded. `DRI_PRIME` named amd-smi's GPU 0 (`0000:23:00.0`), but HIP device 0 is `0000:43:00.0`, so `hipGraphicsGLRegisterImage` itself returned `hipErrorInvalidValue`, and the `gl_buffer.py` control failed too. That round's GL contexts were on `0000:23:00.0`, and Weston's first starts rendered on `renderD131` (`0000:26:00.0`); neither card is pinned to this job (small windows, about a minute, no compute). The runs above used only the pinned card.

### 2. CLOSEST with an explicit LOD
1.17's `tex_closest.py` and `tex_hw.py` were never recorded, so both were rebuilt from the description in its notes (below); the seed differs, so counts are compared with the expected rate. 1D float32 texture, 64 texels, CLAMP, value = texel index, hardware handle (bit 0 clear).

| run | no LOD | LOD 0 |
|---|---|---|
| 1.17 record (gfx1100, `4c51188a`), 65536 random coordinates | 0 | 129, all one texel up, within 1.95e-3 texel |
| `67342f9f`, 65536 random coordinates | 0 | **112**, all one texel up, all below the boundary, farthest 1.953125e-03 texel = 1/512 (expected 65536 / 512 = 128 at random) |
| `67342f9f`, offsets of k/16384 texel (k = 1..256) below the 63 inner boundaries | 0 of 16128 | **2016**, exactly k = 1..32, i.e. up to and including 1/512 |
| `67342f9f`, the same offsets above | 0 of 16128 | 0 of 16128 |
| `v1.17.0-amd0` release wheel, same script | 0, 0, 0 | 112, 2016, 0: identical |

The CPU sampler matches `floor(u * W)` in every run. `tex_hw.py` (1D/2D/3D, 1 or 3 mips, 4096 coordinates, GPU against CPU): CLOSEST without a LOD 0 differences; CLOSEST with LOD 0 or 1 6 to 20 of 4096 (1.17: 5 to 29); LINEAR max 1.6e-3 (1D), 2.0e-3 (2D), 2.3e-3 (3D) (1.17: 1.6e-3, 2.3e-3, 3.2e-3). `python -m warp.tests -s autodetect -p test_texture.py --maxjobs 4`: Ran 149 in 22.3 s, OK (skipped=1, `test_texture_interop_requires_hardware`), 0 `Warp CUDA error` lines.

The bullet is right as written. The affected side is always just below a boundary.

### Scripts
Weston, Xwayland and their missing libraries (139 packages) came from a private `apt-get --download-only` (its own `Dir::State::lists`, `Dir::Cache` and `sources.list`; the image's dpkg status read only) and `dpkg -x` into `agent_space/gl/root`. Against 1.17's recipe: `XKB_CONFIG_ROOT=<root>/usr/share/X11/xkb` for Weston, `/tmp/.X11-unix` created by hand, an `execl` shim for `/usr/bin/xkbcomp` as in 1.17, and `nodeshim.c` preloaded into Weston and Xwayland, because Weston does not follow `DRI_PRIME`.

`agent_space/gl/shim/nodeshim.c`:
```c
// Preloaded into Weston: hide every DRM render node except $ONLY_RENDER_NODE, so Mesa renders on the pinned GPU.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
static int hidden(const char* p)
{
    const char* only = getenv("ONLY_RENDER_NODE");
    return only && p && !strncmp(p, "/dev/dri/renderD", 16) && strcmp(p, only);
}
#define WRAP(name) \
    int name(const char* p, int fl, ...) \
    { \
        static int (*real)(const char*, int, ...); \
        va_list ap; va_start(ap, fl); mode_t m = (fl & (O_CREAT | __O_TMPFILE)) ? va_arg(ap, mode_t) : 0; va_end(ap); \
        if (hidden(p)) { errno = ENOENT; return -1; } \
        if (!real) real = dlsym(RTLD_NEXT, #name); \
        return real(p, fl, m); \
    }
WRAP(open)
WRAP(open64)
```

`agent_space/gl/start_weston.sh`:
```bash
#!/bin/bash
# Headless Weston with the GL renderer and Xwayland, all from packages unpacked under gl/root, on the pinned GPU.
G=$(cd "$(dirname "$0")" && pwd)
R=$G/root; L=$R/usr/lib/x86_64-linux-gnu
export XDG_RUNTIME_DIR=/tmp/w118rn256xdg; mkdir -p -m 700 $XDG_RUNTIME_DIR
export DRI_PRIME=pci-0000_43_00_0
export LD_LIBRARY_PATH=$L:$L/weston
export __EGL_VENDOR_LIBRARY_FILENAMES=$R/usr/share/glvnd/egl_vendor.d/50_mesa.json
export WESTON_MODULE_MAP="headless-backend.so=$L/libweston-13/headless-backend.so;gl-renderer.so=$L/libweston-13/gl-renderer.so;xwayland.so=$L/libweston-13/xwayland.so;desktop-shell.so=$L/weston/desktop-shell.so;weston-desktop-shell=$R/usr/libexec/weston-desktop-shell;weston-keyboard=$R/usr/libexec/weston-keyboard"
export XKB_CONFIG_ROOT=$R/usr/share/X11/xkb
ulimit -c 0
echo $$ > $G/weston.pid
exec timeout 3600 env LD_PRELOAD=$G/shim/nodeshim.so ONLY_RENDER_NODE=/dev/dri/renderD128 $R/usr/bin/weston --config=$G/weston.ini --backend=headless --renderer=gl --socket=wl-gl --width=640 --height=480 --log=$G/weston.log
```

`agent_space/probes/tex_closest.py`:
```python
# CLOSEST sampling next to texel boundaries, GPU against floor(u * W). 1D float32 texture, 64 texels, the texel
# index is the value. Part 1: 65536 random coordinates, no LOD and LOD 0 (warp-1.17's probe). Part 2: 256 offsets
# of k/16384 texel on each side of every inner boundary, to bound the affected range. Usage: tex_closest.py <device>
import sys
import numpy as np
import warp as wp
wp.init()
dev = wp.get_device(sys.argv[1])
W = 64
@wp.kernel
def nolod(t: wp.Texture1D, u: wp.array(dtype=float), o: wp.array(dtype=float)):
    i = wp.tid(); o[i] = wp.texture_sample(t, u[i], dtype=float)
@wp.kernel
def lod0(t: wp.Texture1D, u: wp.array(dtype=float), o: wp.array(dtype=float)):
    i = wp.tid(); o[i] = wp.texture_sample(t, u[i], dtype=float, lod=0.0)
def report(tag, u):
    x = u.astype(np.float64) * W
    want = np.clip(np.floor(x), 0, W - 1)
    dist = np.abs(x - np.rint(x))
    for d in ("cpu", dev):
        t = wp.Texture1D(np.arange(W, dtype=np.float32), filter_mode=wp.TextureFilterMode.CLOSEST,
                         address_mode=wp.TextureAddressMode.CLAMP, device=d)
        for name, k in (("no LOD", nolod), ("LOD 0", lod0)):
            o = wp.zeros(len(u), dtype=float, device=d)
            wp.launch(k, dim=len(u), inputs=[t, wp.array(u, dtype=float, device=d), o], device=d)
            diff = o.numpy() - want; bad = diff != 0
            s = f"{tag} {d} {name}: {int(bad.sum())} of {len(u)} differ"
            if bad.any():
                s += (f", steps {sorted(set(diff[bad].tolist()))}, max distance {dist[bad].max():.6e} texel"
                      f" ({dist[bad].max() * 512:.4f}/512), below boundary {int((x < np.rint(x))[bad].sum())}")
            print(s, flush=True)
        if d is dev: print("  handle bit 0:", int(t.id) & 1 if hasattr(t, "id") else "n/a")
rng = np.random.default_rng(0)
report("random", rng.random(65536, dtype=np.float32))
k = np.arange(1, 257) / 16384
b = np.arange(1, W)[:, None]
report("below", ((b - k) / W).astype(np.float32).ravel())
report("above", ((b + k) / W).astype(np.float32).ravel())
```

`agent_space/probes/tex_hw.py`:
```python
# Random float32 1D/2D/3D textures, CLAMP, CLOSEST and LINEAR, 1 and 3 mip levels, 4096 random coordinates with no
# LOD, LOD 0 and LOD 1: GPU against Warp's CPU sampler (rebuilt from warp-1.17's description). Usage: tex_hw.py <device>
import sys
import numpy as np
import warp as wp
wp.init()
dev = wp.get_device(sys.argv[1])
print("hardware 1D/2D", dev.is_texture_hardware_supported, "3D", dev.is_texture3d_hardware_supported)
@wp.kernel
def k1(t: wp.Texture1D, c: wp.array(dtype=wp.vec3f), lod: float, o: wp.array(dtype=float)):
    i = wp.tid()
    if lod < 0.0: o[i] = wp.texture_sample(t, c[i][0], dtype=float)
    else: o[i] = wp.texture_sample(t, c[i][0], dtype=float, lod=lod)
@wp.kernel
def k2(t: wp.Texture2D, c: wp.array(dtype=wp.vec3f), lod: float, o: wp.array(dtype=float)):
    i = wp.tid(); uv = wp.vec2f(c[i][0], c[i][1])
    if lod < 0.0: o[i] = wp.texture_sample(t, uv, dtype=float)
    else: o[i] = wp.texture_sample(t, uv, dtype=float, lod=lod)
@wp.kernel
def k3(t: wp.Texture3D, c: wp.array(dtype=wp.vec3f), lod: float, o: wp.array(dtype=float)):
    i = wp.tid()
    if lod < 0.0: o[i] = wp.texture_sample(t, c[i], dtype=float)
    else: o[i] = wp.texture_sample(t, c[i], dtype=float, lod=lod)
rng = np.random.default_rng(0)
c = rng.random((4096, 3), dtype=np.float32)
for cls, k, shape in ((wp.Texture1D, k1, (64,)), (wp.Texture2D, k2, (32, 48)), (wp.Texture3D, k3, (16, 24, 20))):
    data = rng.random(shape, dtype=np.float32)
    for filt in ("CLOSEST", "LINEAR"):
        for mips in (1, 3):
            for lod in (-1.0, 0.0, 1.0):
                r = []
                for d in ("cpu", dev):
                    t = cls(data, filter_mode=wp.TextureFilterMode[filt], address_mode=wp.TextureAddressMode.CLAMP,
                            num_mip_levels=mips, device=d)
                    o = wp.zeros(4096, dtype=float, device=d)
                    wp.launch(k, dim=4096, inputs=[t, wp.array(c, dtype=wp.vec3f, device=d), lod, o], device=d)
                    r.append(o.numpy())
                e = np.abs(r[0] - r[1])
                print(f"{cls.__name__} {filt} mips {mips} lod {'none' if lod < 0 else lod}: differ > 1e-2 "
                      f"{int((e > 1e-2).sum())}, nonzero {int((e != 0).sum())} of 4096, max {e.max():.2e}", flush=True)
```

### Independent repeat (fleet job `rx7900-20261222-142216`)
The same prompt was dispatched twice, 40 seconds apart, to the same card. This second job used its own clone, build, display root and venv at `67342f9f`, and wrote its probe from 1.17's description without using the other job's script. **Both verdicts agree: item 1 still holds, item 2 still holds.** Only what it adds:

- **Item 1.** The issue comment's script (md5 `0d9a443152db6262efb28df60379d598`, the file verified in warp-1.14's notes) gives the recorded output in 3 of 3 runs. `gl_texture.py glx` stops with the same `ValueError` in `map()`, and `gl_buffer.py glx interop` is RESULT PASS with 0 mismatches. `mesa_interop_info.py glx`: `0000:43:00.0`, the HIP device.
- **Error 700 with the test-only depth shim** also reproduces here, 2 of 2 (once with two other GL clients running, once alone). Control: the same sampling kernel on a 64x32 RGBA8 `wp.Texture2D(cuda_array=...)` over a Warp-allocated array reads every texel exactly (max difference 0.0) before and after the fault. So the fault needs the GL-mapped array; its cause is not established. Unmodified Warp raises in `map()` and does not reach it.
- **Item 2 per axis**, 65536 random coordinates (seed 0), the other axes at texel centers. Without a LOD: 0 differ everywhere. The CPU: 0 differ everywhere. With LOD 0, identical for 1 and 3 mip levels, always one texel up:

| texture, axis (texels) | differ | farthest wrong sample (texel) | nearest correct sample (texel) |
|---|---|---|---|
| 1D x (64) | 112 | 1.953125e-03 | 1.972198e-03 |
| 2D x (32) | 121 | 1.945496e-03 | 1.956940e-03 |
| 2D y (48) | 132 | 1.935959e-03 | 1.972198e-03 |
| 3D x (16) | 126 | 1.950264e-03 | 1.963615e-03 |
| 3D y (24) | 134 | 1.932144e-03 | 1.991272e-03 |
| 3D z (20) | 133 | 1.936436e-03 | 1.956940e-03 |

  1/512 is 1.953125e-03, so it separates wrong from correct samples on every axis of 1D, 2D and 3D textures.
- `python -m warp.tests -s autodetect -p test_texture.py --maxjobs 8`: Ran 149, OK (skipped=1), 0 `Warp CUDA error` lines.
- Build: "Warp build succeeded", 40 warnings. `git lfs pull` with an unpacked git-lfs; no modified tracked file at the end.
- Pin: all HIP work and the GL clients ran on the pinned card, but this job's Weston composited on `renderD131` (`0000:26:00.0`, not pinned) for about two minutes, because Weston ignores `DRI_PRIME`; `nodeshim.c` above avoids that.

`agent_space/probes/tex_closest.py` of this job (per axis):
```python
# CLOSEST filtering against floor(u * W): the texel index is encoded in the value, 65536 random coordinates, CLAMP.
# 1D (64 texels), and 2D (32x48) and 3D (16x24x20) one axis at a time with the other axes at texel centers.
# Prints how many samples pick another texel, the direction, and the distance to the texel boundary (in texels).
import numpy as np
import warp as wp

wp.init()
N = 65536

@wp.kernel
def s1(t: wp.Texture1D, c: wp.array(dtype=wp.vec3), lod: float, out: wp.array(dtype=float)):
    i = wp.tid()
    if lod < 0.0:
        out[i] = wp.texture_sample(t, c[i][0], dtype=float)
    else:
        out[i] = wp.texture_sample(t, c[i][0], dtype=float, lod=lod)

@wp.kernel
def s2(t: wp.Texture2D, c: wp.array(dtype=wp.vec3), lod: float, out: wp.array(dtype=float)):
    i = wp.tid()
    if lod < 0.0:
        out[i] = wp.texture_sample(t, wp.vec2(c[i][0], c[i][1]), dtype=float)
    else:
        out[i] = wp.texture_sample(t, wp.vec2(c[i][0], c[i][1]), dtype=float, lod=lod)

@wp.kernel
def s3(t: wp.Texture3D, c: wp.array(dtype=wp.vec3), lod: float, out: wp.array(dtype=float)):
    i = wp.tid()
    if lod < 0.0:
        out[i] = wp.texture_sample(t, c[i], dtype=float)
    else:
        out[i] = wp.texture_sample(t, c[i], dtype=float, lod=lod)

d = wp.get_device("cuda:0")
print(d.name, d.arch, "hw", d.is_texture_hardware_supported, "hw3d", d.is_texture3d_hardware_supported)
cls = {1: (wp.Texture1D, s1), 2: (wp.Texture2D, s2), 3: (wp.Texture3D, s3)}
for sizes in [(64,), (32, 48), (16, 24, 20)]:  # x, y, z texel counts
    nd = len(sizes)
    T, k = cls[nd]
    for axis in range(nd):
        W = sizes[axis]
        shape = [1] * nd
        shape[nd - 1 - axis] = W  # numpy order is z, y, x
        data = np.broadcast_to(np.arange(W, dtype=np.float32).reshape(shape), sizes[::-1]).copy()
        u = np.random.default_rng(0).random(N, dtype=np.float32)
        c = np.zeros((N, 3), dtype=np.float32)
        for a in range(nd):
            c[:, a] = (sizes[a] // 2 + 0.5) / sizes[a]
        c[:, axis] = u
        x = u.astype(np.float64) * W
        ref = np.floor(x)
        below = np.ceil(x) - x  # distance to the next boundary up
        for mips in (1, 3):
            for lod in (-1.0, 0.0):
                row = f"{nd}D axis {'xyz'[axis]} W {W} mips {mips} lod {'none' if lod < 0 else lod}:"
                for dev in ("cuda:0", "cpu"):
                    t = T(data, filter_mode=wp.TextureFilterMode.CLOSEST, address_mode=wp.TextureAddressMode.CLAMP,
                          num_mip_levels=mips, device=dev)
                    out = wp.zeros(N, dtype=float, device=dev)
                    wp.launch(k, dim=N, inputs=[t, wp.array(c, dtype=wp.vec3, device=dev), lod, out], device=dev)
                    diff = out.numpy() - ref
                    bad = diff != 0
                    row += f" {dev} {int(bad.sum())} differ"
                    if bad.any():
                        near = (below > 0) & (below < 1 / 512) & (ref < W - 1)
                        row += (f" (steps {sorted(set(diff[bad].tolist()))}, max distance {below[bad].max():.6e},"
                                f" min distance of a correct sample {below[~bad & (below > 0) & (ref < W - 1)].min():.6e},"
                                f" samples within 1/512 below a boundary {int(near.sum())})")
                    row += ";"
                    if dev == "cuda:0" and t.id & 1:
                        row += " SOFTWARE HANDLE;"
                print(row, flush=True)
print("1/512 =", 1 / 512)
```

`agent_space/probes/u8_array_sample.py`:
```python
# Control for gl_texture.py's shim run: sample a 64x32 RGBA8 texture that wraps another Warp texture's cuda_array.
import numpy as np
import warp as wp
wp.init()
W, H = 64, 32
src = np.random.default_rng(1).integers(0, 256, size=(H, W, 4), dtype=np.uint8)
base = wp.Texture2D(src, device="cuda:0")
t = wp.Texture2D(cuda_array=base.cuda_array, device="cuda:0")

@wp.kernel
def sample(tex: wp.Texture2D, out: wp.array(dtype=wp.vec4f, ndim=2)):
    y, x = wp.tid()
    uv = wp.vec2f((float(x) + 0.5) / float(tex.width), (float(y) + 0.5) / float(tex.height))
    out[y, x] = wp.texture_sample(tex, uv, dtype=wp.vec4f)

s = wp.zeros((H, W), dtype=wp.vec4f, device="cuda:0")
wp.launch(sample, dim=(H, W), inputs=[t, s], device="cuda:0")
print("max |sample*255 - texel|", float(np.abs(s.numpy() * 255.0 - src).max()))
```

## Release-notes check (linux-gfx942), 67342f9f

2026-12-22, requested by jeff: rerun the known issue "many Warp processes running debug-mode kernels on two GPUs" and its `GPU_MAX_HW_QUEUES=1` workaround, which the draft 1.18 release notes carry from 1.17 without a 1.18 run. Fleet job `mi300c-20261222-142145-warp118-rncheck-gfx942-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept. `orient.sh` only to sync, no lock, no stage or platform change, nothing pushed to the fork.

**Result: changed on this host, and not enough to drop or confirm the known issue. The hang did not reproduce at `67342f9f`: 2 of 2 cold runs without the workaround pass (1481 tests, OK), and so do 2 of 2 with `GPU_MAX_HW_QUEUES=1`. But this host is not the configuration where the issue was seen: its MI300X cards are in CPX mode, so "two GPUs" here are two partitions of one card, with older firmware and another kernel. Since the runs without the workaround pass too, these runs say nothing about whether the workaround helps, only that it does no harm.** The item still needs a run on an SPX MI300X host.

### Where the original evidence is
- The reproducer is warp-1.15's, not 1.17's: "Investigation: debug-mode tile hang on GPUs 0,1 (gfx942, 5f4ca527)" in `projects/warp-1.15/notes.md` (deferral `hip-debug-module-load-hang-multi-gpu`). It is `python -m warp.tests -s autodetect --warp-debug -p "test_tile*.py"` with the runner's default 8 workers: 2 of 2 hung (h1, h2; 8 of 8 over all sessions), 2 of 2 passed with `GPU_MAX_HW_QUEUES=1` (q1a, q1b). 1.17 has no parallelism or repetition count of its own for the workaround: its notes never mention `GPU_MAX_HW_QUEUES`, and its gfx1201 sessions list the debug two-GPU session as not run. This check used 1.15's counts, 8 workers and 2 runs per setting.
- 1.17's nearest run is "Host finding: copy-engine stall with both GPUs under the tile run" (validation of 2026-12-16, SPX): the same command stalled once in debug mode, and passed once in debug mode with `HSA_ENABLE_SDMA=0`.

### Host, against the 1.15 investigation's
| | 1.15 (hang) | this host |
|---|---|---|
| compute partition | SPX (8 XCCs, 192 GiB per GPU) | **CPX** (1 XCC, reported as 24 GiB per GPU) |
| `HIP_VISIBLE_DEVICES=0,1` | two cards, PCI 05:00 and 26:00 | **two partitions of one card**, PCI 05:00.0 and 05:00.1 |
| MEC / RLC / SDMA firmware | 0xc0 / 0x45 / 0x19 | 0xa6 / 0x41 / 0x16 |
| kernel | 6.8.0-134 | 6.2.0-25 |
| amdgpu, VBIOS, `sched_policy`, CP queue slots per GPU | 6.16.13, 113-M3000100-103, 0, 24 | the same |

### Environment
- Job venv `$FLEET_VENV`, ROCm 10.2.0 with session 1's command (`pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0"`), `python -m rocm_sdk version` 10.2.0, numpy 1.26.4, `py-spy` added; no torch (1.15's venv had it, which added 5 tests there).
- Fresh clone at `67342f9f0173b0b19c797c33ee9ddfc4485e5088`, push URL `DISABLED`; git-lfs installed in the container with apt, `git lfs pull` done.
- `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 96 --no-rocm-rpath` -> "Warp build succeeded", 40 warning lines, `warp.so` sha256 `5d95fa108cbaf914cd1d819b15e91ea9bd9bb2a3a17ee5f2e4da98999e5b6c86`. Run from the source tree on `PYTHONPATH`. No modified tracked file after the runs.
- Every run: `ulimit -c 0`, `timeout -k 30 1800`, a fresh `WARP_CACHE_PATH`, one at a time, `HSA_ENABLE_SDMA` unset; `amd-smi process -g 0 1` empty at the start and end of the check.
- One difference from the original command: `test_tile_struct_constructor_assign_stack_cpu` is left out (`agent_space/scripts/suite.py`), because its known upstream debug assertion aborts a worker and breaks the runner's pool (deferral `warp-cpu-blocks-debug-broadcast-assert`).

### Runs (8 workers, both GPUs, debug, `test_tile*.py`, in this order)
| label | `GPU_MAX_HW_QUEUES` | compiler cache | result | longest gap with no test progress | compute queues per GPU (steady) |
|---|---|---|---|---|---|
| base1 | unset | cold | **Ran 1481 in 354.2 s, OK (skipped=33)** | 73 s | 27 |
| q1_1 | 1 | warm, not counted | Ran 1481 in 30.6 s, OK (skipped=33) | 0 s | 18 |
| base2 | unset | warm, not counted | Ran 1481 in 30.6 s, OK (skipped=33) | 0 s | 27 |
| q1_2 | 1 | warm, not counted | Ran 1481 in 30.2 s, OK (skipped=33) | 0 s | 18 |
| q1_3 | 1 | cold | **Ran 1481 in 351.7 s, OK (skipped=33)** | 73 s | 18 (peak 20) |
| base3 | unset | cold | **Ran 1481 in 348.4 s, OK (skipped=33)** | 74 s | 27 (peak 30) |
| q1_4 | 1 | cold | **Ran 1481 in 349.1 s, OK (skipped=33)** | 74 s | 18 (peak 20) |

0 `Warp CUDA error` lines in every run. Skips: 24 MathDx, 8 of the 64 KiB budget, 1 NVRTC.

- **The three warm runs are not counted.** A fresh `WARP_CACHE_PATH` does not empty comgr's own cache (`~/.cache/comgr`), which base1 had filled, so they barely compiled and the timing of their module loads was not the original's. The last three runs had a fresh `AMD_COMGR_CACHE_DIR` each. base1 wrote 541 of the 545 files in the shared cache, so it counts as cold.
- **The gaps are compiles, not stalls.** In q1_3, base3 and q1_4 every gap over 30 s has one busy worker in `build_cuda` (`warp/_src/build.py:105`) for `test_tile_matmul_fragment_shapes`; no sample shows a worker in `load_cuda`, where the original hang sits. base1 took no stacks; its gaps fall at the same test counts (1456, 1458, 1460).
- **The queue count is the original's, the kernel's complaint is not.** Without the workaround each GPU carries 27 compute queues against 24 slots, as in 1.15. Here the kernel logs "Runlist is getting oversubscribed due to too many **processes**", twice per run, **with the workaround as well**. In 1.15 it said "too many queues", and never with the workaround. So on this CPX host `GPU_MAX_HW_QUEUES=1` lowers the queue count and leaves the runlist oversubscribed.

### For jeff
1. Keep the known issue in the 1.18 notes for now. Its evidence is still 1.15's; this check neither confirms it for 1.18 nor shows it fixed. To settle it, repeat base and `GPU_MAX_HW_QUEUES=1` twice each on an SPX MI300X host with two whole cards (the mi300 host of the 1.17 validation is SPX), with a fresh `AMD_COMGR_CACHE_DIR` per run. I did not change this host's partition mode: it is shared.
2. The 1.17 text says "It has been seen only with debug-mode kernels". 1.17's own validation recorded the same tile command stalling with default-mode kernels too (4 of 4 runs stalled: two in default mode, a control rerun, one in debug mode; the 1.16.1 wheel stalled as well), with idle GPUs and some workers in `wp_cuda_load_module`. Its notes blame the copy engines, because `HSA_ENABLE_SDMA=0` passed; whether that is the same defect was never settled. That sentence should be checked against it before 1.18 repeats it.

### Scripts
`agent_space/scripts/suite.py`:
```python
# `python -m warp.tests` with one case left out: test_tile_struct_constructor_assign_stack_cpu, whose upstream
# debug-mode host assertion aborts its worker and breaks the runner's process pool.
import sys
import unittest

LEFT_OUT = {"test_tile_struct_constructor_assign_stack_cpu"}
_names = unittest.TestLoader.getTestCaseNames


def names(self, cls):
    found = _names(self, cls)
    for n in found:
        if n in LEFT_OUT:
            print(f"left out: {cls.__name__}.{n}", file=sys.stderr, flush=True)
    return [n for n in found if n not in LEFT_OUT]


if __name__ == "__main__":
    unittest.TestLoader.getTestCaseNames = names
    from warp._src.thirdparty.unittest_parallel import main

    main()
```
`agent_space/scripts/v3.sh` (as used for the last three runs; the first four had no `AMD_COMGR_CACHE_DIR` and no `gapstacks.txt`):
```bash
#!/bin/bash
# One run of the two-GPU debug tile suite with a stall monitor. Usage: v3.sh <label> <timeout s> [VAR=value ...]
# Every 10 s: finished tests, seconds since the last one, card GFX activity, HIP processes and compute queues per GPU.
# At 300 s without progress: Python and native stacks. At 600 s: the run's own process group is killed (rc 137).
J=$(cd "$(dirname "$0")/../.." && pwd); L=$J/agent_space/logs/$1; T=$2; shift 2
mkdir -p "$L"; export WARP_CACHE_PATH=$J/agent_space/cache/$(basename "$L"); rm -rf "$WARP_CACHE_PATH"; mkdir -p "$WARP_CACHE_PATH"
export AMD_COMGR_CACHE_DIR=$WARP_CACHE_PATH.comgr; rm -rf "$AMD_COMGR_CACHE_DIR"; mkdir -p "$AMD_COMGR_CACHE_DIR"
export PYTHONPATH=$J/projects/warp-1.18/src PATH=$FLEET_VENV/bin:$PATH VIRTUAL_ENV=$FLEET_VENV
ulimit -c 0; cd "$J/agent_space/run"
amd-smi process -g 0 1 > "$L/procs.before"; k0=$(sudo dmesg | wc -l); t0=$(date +%s)
env "$@" setsid timeout -k 30 "$T" python "$J/agent_space/scripts/suite.py" -s autodetect --warp-debug -p "test_tile*.py" > "$L/out.log" 2>&1 &
pid=$!; echo "$pid" > "$L/pid"; last=-1; tl=$t0; maxgap=0; cap=0
while kill -0 $pid 2>/dev/null; do
  sleep 10; now=$(date +%s); n=$(grep -cE " \.\.\. |\.\.\. (ok|skipped|FAIL|ERROR)" "$L/out.log")
  [ "$n" != "$last" ] && { last=$n; tl=$now; }; gap=$((now-tl)); [ $gap -gt $maxgap ] && maxgap=$gap
  q=$(for d in /sys/class/kfd/kfd/proc/*/queues/*; do [ "$(cat $d/type 2>/dev/null)" = 0 ] && echo "$(cat $d/gpuid)"; done 2>/dev/null | sort | uniq -c | awk '{printf "%s:%s ",$2,$1}')
  echo "$((now-t0)) tests=$n gap=$gap gfx=$(amd-smi metric -u -g 0 | awk '/GFX_ACTIVITY/{print $2}') kfdprocs=$(ls /sys/class/kfd/kfd/proc | wc -l) cq=$q" >> "$L/mon.log"
  [ $gap -lt 30 ] && samp=0
  if [ $gap -ge 30 ] && [ "$samp" = 0 ]; then samp=1; echo "== t=$((now-t0)) gap=$gap tests=$n"
    for p in $(pgrep -s $pid python); do ps -o pid=,stat=,pcpu=,time= -p $p; sudo "$FLEET_VENV/bin/py-spy" dump --nonblocking --pid $p 2>&1 | grep -A9 MainThread; done
  fi >> "$L/gapstacks.txt" 2>&1
  if [ $gap -ge 300 ] && [ $cap = 0 ]; then cap=1
    for p in $(ps -o pid= -g $pid -s $pid | sort -u); do
      ps -o pid=,stat=,pcpu=,args= -p $p | cut -c1-150
      sudo "$FLEET_VENV/bin/py-spy" dump --pid $p 2>&1 | head -40
      sudo timeout 60 gdb -p $p -batch -ex "bt 25" 2>/dev/null | grep '^#'
    done > "$L/stacks.txt" 2>&1
  fi
  [ $gap -ge 600 ] && { echo "HUNG: killing own group $pid" >> "$L/mon.log"; kill -KILL -- -$pid; break; }
done
wait $pid; rc=$?; t1=$(date +%s)
sudo dmesg | tail -n +$((k0+1)) > "$L/dmesg.new"
echo "$(basename "$L") [$*] rc=$rc wall=$((t1-t0))s maxgap=${maxgap}s tests=$last oversub=$(grep -c oversubscribed "$L/dmesg.new") cuda_err=$(grep -c 'Warp CUDA error' "$L/out.log") maxcq=$(grep -oE '[0-9]+:[0-9]+ ' "$L/mon.log" | sort -t: -k1,1 -k2,2n | awk -F: '{m[$1]=$2} END{for(g in m) printf "%s=%s", g, m[g]}')" | tee "$L/summary"
grep -E "^Ran |^OK|^FAILED|^(FAIL|ERROR):|left out" "$L/out.log" | sort -u | tee -a "$L/summary"
rm -rf "$WARP_CACHE_PATH" "$AMD_COMGR_CACHE_DIR"; exit 0
```

## Release-notes check (linux-gfx942, SPX), 67342f9f

2026-12-22/23, requested by jeff: item 1 of "For jeff" in "Release-notes check (linux-gfx942), 67342f9f" (that host's cards are in CPX mode), repeated on an MI300X host in SPX mode with two whole cards, plus one default-mode run for its item 2. Fleet job `mi300-20261222-150310-warp118-rncheck-gfx942spx-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept. `orient.sh` only to sync, no lock, no stage or platform change, no fork edit, no host setting changed.

**Result, item 1 (known issue and workaround): still holds at `67342f9f`. Without the workaround the debug-mode tile command hung in 2 of 2 runs; with `GPU_MAX_HW_QUEUES=1` it passed in 2 of 2 (1481 tests, OK, 340 s and 342 s).** The stuck workers have the native stack of warp-1.15's hang, and the kernel logs "Runlist is getting oversubscribed due to too many queues" in the runs without the workaround only.

**Result, item 2 (default mode): the one default-mode run did not stall (1482 tests, OK, 235 s).** That does not support "seen only with debug-mode kernels": 1.17's validation recorded default-mode stalls of the same command, and one pass here does not undo them.

### Host, against the 1.15 investigation's
| | 1.15 (hang) | this host |
|---|---|---|
| compute / memory partition | SPX (8 XCCs, 192 GiB per GPU) | SPX / NPS1, 192 GiB per GPU |
| `HIP_VISIBLE_DEVICES=0,1` | two cards, PCI 05:00 and 26:00 | two cards, PCI 0c:00.0 and 22:00.0 (different `unique_id`), KFD gpu_id 4190 and 44227 |
| MEC / RLC / SDMA firmware | 0xc0 / 0x45 / 0x19 | the same |
| kernel | 6.8.0-134 | 6.8.0-110 |
| amdgpu, VBIOS, `sched_policy`, CP queue slots per GPU | 6.16.13, 113-M3000100-103, 0, 24 | the same |
| Warp's device name | AMD Instinct MI300X | AMD Instinct MI300X HF (the name 1.17's validation host reported) |

### Environment
- Job venv `$FLEET_VENV`, ROCm 10.2.0 with session 1's command (`pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0"`), `python -m rocm_sdk version` 10.2.0, numpy 1.26.4, `py-spy` 0.4.4; no torch, no usd-core.
- Fresh clone at `67342f9f0173b0b19c797c33ee9ddfc4485e5088`, push URL `DISABLED`; git-lfs installed in the container with apt (needs `apt-get update` first), `git lfs pull`, `git lfs fsck` OK.
- `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 96 --no-rocm-rpath` -> "Warp build succeeded" (70 s), 40 warning lines, `warp.so` sha256 `466fc0b8e7087cd953b1505dcaa25b95af0b712c96fa028fbdc9f51404d938c4`. Run from the source tree on `PYTHONPATH`. No modified tracked file after the runs.
- Every run: `ulimit -c 0`, `timeout -k 30 2400`, a fresh `WARP_CACHE_PATH` and a fresh `AMD_COMGR_CACHE_DIR`, one at a time, `HSA_ENABLE_SDMA` unset; `amd-smi process -g 0 1` empty before every run and at the end.
- The debug runs leave out `test_tile_struct_constructor_assign_stack_cpu` through the CPX check's `suite.py` (deferral `warp-cpu-blocks-debug-broadcast-assert`). The default-mode run is the plain command, `python -m warp.tests -s autodetect -p "test_tile*.py"`, with that test included.

### Runs (8 workers, both GPUs, `test_tile*.py`, in this order)
| label | mode | `GPU_MAX_HW_QUEUES` | result | longest gap with no test progress | compute queues per GPU (steady) | oversubscription lines |
|---|---|---|---|---|---|---|
| base1 | debug | unset | **hung**: 1 worker stuck, no progress after t=373 s, stopped by the 40-minute limit (rc 124) | 2030 s (to the limit) | 27 | 3 |
| q1_1 | debug | 1 | **Ran 1481 in 340.1 s, OK (skipped=33)** | 65 s | 18 (peak 20) | 0 |
| base2 | debug | unset | **hung**: 6 workers stuck, no progress after t=406 s, stopped by the 40-minute limit (rc 124) | 1999 s (to the limit) | 27 | 3 |
| q1_2 | debug | 1 | **Ran 1481 in 342.3 s, OK (skipped=33)** | 65 s | 18 (peak 22) | 0 |
| default1 | default | unset | **Ran 1482 in 235.2 s, OK (skipped=33)** | 33 s | 27 | 3 |

0 `Warp CUDA error` lines in every run. Skips: 24 MathDx, 8 of the 64 KiB budget, 1 NVRTC. Both GPUs read 0 % GFX activity through both hangs. The oversubscription lines are 2 for GPU 0 and 1 for GPU 1 per run. The gaps of the passing runs are `build_cuda` compiles of `test_tile_matmul_fragment_shapes`, as in the CPX check (sampled in default1).

### The stuck workers
Each spins at about 100 % CPU, was already in the same test in the first sample (t=191 s in base1, t=213 s in base2) and in every later one (last at t=2220 s and t=2244 s). The test progress after that came from the other workers. Attaching py-spy and gdb did not end either hang. All tests are on `cuda_0`.

| run | test | Python frame | HIP call |
|---|---|---|---|
| base1 | `test_tile_shared_manual_reduction_add` (test_tile_shared_memory.py:664) | `load_cuda` (build.py:175) | `hipModuleLoadDataEx` |
| base2 | `test_tile_register_from_shared_reassign` (test_tile_shared_memory.py:1000) | `load_cuda` | `hipModuleLoadDataEx` |
| base2 | `test_tile_reduce_argmax` (test_tile_reduce.py:395) | `load_cuda` | `hipModuleLoadDataEx` |
| base2 | `test_cholesky_solve_inplace_matrix` (test_tile_solve_no_mathdx.py:530) | `load_cuda` | `hipModuleLoadDataEx` |
| base2 | `test_tile_sort_bfloat16_payload` (test_tile_sort.py:220) | `load_cuda` | `hipModuleLoadDataEx` |
| base2 | `test_tile_solve_lower_backward` (test_tile_solve.py:457) | `load_cuda` | `hipModuleLoadDataEx` |
| base2 | `test_clear_resets_count` (test_tile_stack.py:278) | `wp.full` -> `array.fill_` | `wp_memtile_device` -> `hipLaunchKernel` |

Native stack, the same in all seven from the HIP call down, and the same as 1.15's h1:
```
InterruptSignal::WaitRelaxed <- WaitAcquire <- hsa_signal_wait_scacquire <- AqlQueue::ExecutePM4
<- GpuAgent::InvalidateCodeCaches <- RegionMemory::Freeze <- ExecutableImpl::Freeze
<- AmdHsaCodeLoader::FreezeExecutable <- hsa_executable_freeze <- (libamdhip64) <- hipModuleLoadDataEx or hipLaunchKernel
```
The last row freezes an executable from inside a launch of one of `warp.so`'s own kernels, so it is a code-object load as well. The other workers were idle in `Queue.get`.

Not captured: the hardware queue state (kfd debugfs was not mounted in the container and I did not mount it). That the stuck queues are unmapped is 1.15's finding, not shown again here.

Not the trigger: each debug run also logs one GPU 0 page fault at address 0 and a few `warp-clang.so` invalid-opcode traps, in processes that are not suite workers. The passing `GPU_MAX_HW_QUEUES=1` runs log them too.

### For jeff
1. Keep the known issue and the `GPU_MAX_HW_QUEUES=1` workaround in the 1.18 notes; both now have 1.18 evidence. The CPX host's passes fit a dependence on whole cards, firmware or kernel; these runs do not separate those.
2. "It has been seen only with debug-mode kernels" should not be repeated. 1.17's "Host finding: copy-engine stall with both GPUs under the tile run" has default-mode stalls of this command. Suggested wording: "Seen mostly with debug-mode kernels; the same workload has also stalled with default-mode kernels." Limits of this check: it is one run, and it was cold (235 s, compiling throughout), while 1.17's passing default-mode run took 20.9 s and its stalls came about 25 s in, so module loads were spaced differently here. The default-mode run was oversubscribed as well (27 queues, 3 kernel lines).
3. Whether 1.17's stalls and this hang are one defect is still open. 1.17 passed with `HSA_ENABLE_SDMA=0` and has no native stacks; neither that variable in 1.18 nor `GPU_MAX_HW_QUEUES=1` in default mode was tried here.

### Scripts
`agent_space/scripts/suite.py` is the CPX check's, unchanged. `agent_space/scripts/v4.sh` (final form; two monitor-only fixes were made on the way: base1 ran with a version that printed the queue ids without separators, so its counts were recovered from the log, and base1 and q1_1 took the kernel-log start from `/proc/uptime`, which runs ahead of the kernel log's clock, so their kernel lines were counted by hand):
```bash
#!/bin/bash
# One two-GPU tile suite run with a stall monitor. Usage: v4.sh <label> <debug|default> [VAR=value ...]
# Every 10 s: test lines, seconds since the last one, GFX activity of both cards, compute queues per GPU.
# From 30 s without progress: non-blocking Python stacks (no ptrace stop), again every 300 s.
# At 600 s without progress: Python and native stacks (attaching can end a stall, so not earlier).
# The run is never stopped for a gap: only the 40-minute limit ends it (rc 124 or 137).
J=$(cd "$(dirname "$0")/../.." && pwd); L=$J/agent_space/logs/$1; mode=$2; shift 2
mkdir -p "$L"; export WARP_CACHE_PATH=$J/agent_space/cache/$(basename "$L") AMD_COMGR_CACHE_DIR=$J/agent_space/cache/$(basename "$L").comgr
[ -e "$WARP_CACHE_PATH" ] || [ -e "$AMD_COMGR_CACHE_DIR" ] && { echo "cache for $1 exists"; exit 2; }
mkdir -p "$WARP_CACHE_PATH" "$AMD_COMGR_CACHE_DIR"
export PYTHONPATH=$J/projects/warp-1.18/src PATH=$FLEET_VENV/bin:$PATH VIRTUAL_ENV=$FLEET_VENV PYTHONUNBUFFERED=1
if [ "$mode" = debug ]; then cmd=("$J/agent_space/scripts/suite.py" -s autodetect --warp-debug -p "test_tile*.py")
else cmd=(-m warp.tests -s autodetect -p "test_tile*.py"); fi
ulimit -c 0; cd "$J/agent_space/run"
amd-smi process -g 0 1 > "$L/procs.before"; uptime > "$L/load"; k0=$(sudo dmesg | tail -1 | grep -oE "[0-9]+\.[0-9]+" | head -1); t0=$(date +%s); date -u > "$L/start"
env "$@" setsid timeout -k 30 2400 python "${cmd[@]}" > "$L/out.log" 2>&1 &
pid=$!; echo "$pid" > "$L/pid"; last=-1; tl=$t0; maxgap=0; cap=0; nexts=30
while kill -0 $pid 2>/dev/null; do
  sleep 10; now=$(date +%s); n=$(grep -cE " \.\.\. |\.\.\. (ok|skipped|FAIL|ERROR)" "$L/out.log")
  [ "$n" != "$last" ] && { last=$n; tl=$now; nexts=30; }; gap=$((now-tl)); [ $gap -gt $maxgap ] && maxgap=$gap
  q=$(for d in /sys/class/kfd/kfd/proc/*/queues/*; do [ "$(cat $d/type 2>/dev/null)" = 0 ] && echo "$(cat $d/gpuid)"; done 2>/dev/null | sort | uniq -c | awk '{printf "%s:%s ",$2,$1}')
  echo "$((now-t0)) tests=$n gap=$gap gfx=$(amd-smi metric -u -g 0 1 | awk '/GFX_ACTIVITY/{printf "%s/",$2}') cq=$q" >> "$L/mon.log"
  if [ $gap -ge $nexts ]; then nexts=$((gap+300)); { echo "== t=$((now-t0)) gap=$gap tests=$n"
    for p in $(pgrep -s $pid python); do ps -o pid=,stat=,pcpu=,time= -p $p; sudo "$FLEET_VENV/bin/py-spy" dump --nonblocking --pid $p 2>&1 | grep -A12 MainThread; done; } >> "$L/gapstacks.txt" 2>&1
  fi
  if [ $gap -ge 600 ] && [ $cap = 0 ]; then cap=1
    for p in $(pgrep -s $pid python); do ps -o pid=,stat=,pcpu=,args= -p $p | cut -c1-150
      sudo "$FLEET_VENV/bin/py-spy" dump --pid $p 2>&1 | head -40
      sudo timeout 60 gdb -p $p -batch -ex "bt 25" 2>/dev/null | grep '^#'; done > "$L/stacks.txt" 2>&1
    echo "$(( $(date +%s)-t0 )) native stacks taken" >> "$L/mon.log"
  fi
done
wait $pid; rc=$?; t1=$(date +%s); pkill -KILL -s $pid
sudo dmesg | awk -v k=$k0 -F'[][ ]+' '$2+0>k' > "$L/dmesg.new"
{ echo "$(basename "$L") $mode [$*] rc=$rc wall=$((t1-t0))s maxgap=${maxgap}s tests=$last oversub=$(grep -c oversubscribed "$L/dmesg.new") cuda_err=$(grep -c 'Warp CUDA error' "$L/out.log") maxcq=$(grep -oE '[0-9]+:[0-9]+ ' "$L/mon.log" | sort -t: -k1,1 -k2,2n | awk -F: '{m[$1]=$2} END{for(g in m) printf "%s=%s ", g, m[g]}')"
grep -E "^Ran |^OK|^FAILED|^(FAIL|ERROR):|left out" "$L/out.log" | sort -u; } | tee "$L/summary"
```

## Porting session 9 (2026-12-23, windows-gfx1151 Radeon 8060S APU, porter): Phase 4

Windows laptop (Radeon 8060S APU, gfx1151, 20 CUs, 105 GiB reported device memory shared with system RAM, Windows 11), porter, requested by jeff Daily (away; the coordinator relayed the request): Phase 4. Lock taken with `set-state warp-1.18 windows-gfx1151 porting` (the stage was `porting` with no holder). Head `67342f9f`, fork clone fetched and detached there (`git lfs pull`, `git lfs fsck` OK, `git status --porcelain --untracked-files=no` empty). Python 3.12.10, ROCm 10.2.0 Windows wheels (HIP 7.17). Everything under `agent_space/w118win/` (TEMP/TMP, pip cache, packman root, kernel caches, build venv `bvenv` = `rocm[devel]==10.2.0` + numpy 2.5.5 + build 1.6.1 + psutil 7.2.2, test venv `tv`, logs; scripts `env.sh`, `build_novs.sh`, `wheel.sh`, `smoke.sh`, `runfiles.sh`, `heldrun.sh`, `cppex.sh`, `foreign.sh`, `run/loadcheck.py`, `run/mk_k2.py`, `run/whlcheck.py`, copied from `agent_space/w117/` with paths changed; not committed).

Laptop checks before any GPU work: AC power online (`BatteryStatus.PowerOnline` True), sleep-after and hibernate-after on AC both 0 (never; `powercfg /q SCHEME_CURRENT SUB_SLEEP`), Display event 4101 count 0, last boot 2026-12-21 08:30. The guard `foreign.sh` (other sessions' Python or ctest processes that look like GPU or test work) was empty before every GPU step; the only other Python process was a PR watcher (no GPU).

### 1. Build from the documented command (vswhere path)
`utils/timeit.sh warp-1.18 compile -- bash agent_space/w118win/build_novs.sh`: every VC/VS/Windows SDK variable and Visual Studio PATH entry removed, the build venv first on PATH, then `python build_lib.py --hip-arch gfx1151 -j 8` (ROCm auto-detected through the ROCm Python packages). `vswhere -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64` returned `C:\Program Files\Microsoft Visual Studio\18\Community` (MSVC 14.50.35717). packman fetched the prebuilt LLVM SDK through the corporate TLS proxy with 1.17's CA bundle (`SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` = `agent_space/w118win/win-ca.pem`). **"Warp build succeeded"**.
- Host sources by the SDK's `clang-cl.exe` (`/Ox`, `/D "WP_BUILD_DLL"`), device code by its clang (`--offload-arch=gfx1151`), links by MSVC 14.50 `link.exe`. 62 warning lines, the known kinds (40 `hipError_t` nodiscard, 6 `fopen` and 4 `getenv` CRT deprecations, MSVC C4291/C4805 in LLVM headers for warp-clang); **no `redeclared without 'dllimport'` warning** (plan A.1).
- Strict link: no `/FORCE` in either link line. warp.dll inputs: the 13 device objects plus the host objects, `amdhip64.lib hiprtc.lib`, `clang_rt.builtins-x86_64.lib`, `/IMPLIB:"...\warp\bin/warp.lib"`; warp-clang.dll: `Version.lib Ws2_32.lib ntdll.lib` plus the LLVM libraries, `/IMPLIB:"...\warp\bin\warp-clang.lib"` (plan A.3: the HIP link shares the import-library step).
- `dumpbin /dependents` (14.50): warp.dll -> `amdhip64_7.dll`, `hiprtc0717.dll`, `KERNEL32.dll`; warp-clang.dll -> `ntdll.dll`, `ADVAPI32.dll`, `ole32.dll`, `SHELL32.dll`, `KERNEL32.dll` (as 1.17).
- **Exports (plan A.1):** `dumpbin /exports warp.dll`: 2315 names, of which **2311 `wp_` functions, the same count as Linux `warp.so`** (porting session 2); the other four are `_wp_assert`, `_wp_isfinite`, `_wp_isinf`, `_wp_isnan`. All 336 `self.core.wp_*` names `context.py` binds are exported. `warp.lib` carries the same 2311 `wp_` symbols; warp-clang.dll exports 17 names.
- Files (`warp/bin/`): warp.dll 9,344,000 bytes, sha256 `b6a78028b0de53ebfed946a7ac9762b7aaa4bc6eae84bb14ff33e81051692ea2`; warp.lib 613,252 bytes, `2cc190933630e316ad8720b84d08488c70e2e36a623e0e8a7118d8b4e2ffbab3`; warp-clang.dll 61,086,720 bytes, `00b083bb730fc6b8647a1d81637d06c9ad6afd2928eed1d6d92ce02db142ecce`; warp-clang.lib 5,112 bytes, `4c6ff9ff39655d3df2c9b0386e9aea8044346321d05bbfce2cfee9254eb98068`; `warp.dll.rocm` holds the devel root and `10.2.0`.
- Plan A.7: `cpu_fiber.cpp` (Win32 fibers) and `cpu_block_runtime.cpp` (`_BitScanForward64`) compiled with ROCm's clang-cl with no warning of their own.

### 2. Windows development wheel
`python -m build --wheel -C--build-option=-Pwindows-x86_64 --outdir agent_space/w118win/dist` from the build venv (`wheel.sh`, under `utils/timeit.sh warp-1.18 compile`): **`warp_lang-1.18.0+rocm10.2.amd0-py3-none-win_amd64.whl`, 34,990,747 bytes, sha256 `e485e61e0d4d80f56936595c49f294232bdfab2ae464623662326a326ece2db8`** (gfx1151 only; a development wheel, not a release asset).
- 626 members. `warp/bin/`: warp.dll, **warp.lib**, warp-clang.dll, **warp-clang.lib** (each identical to the build's, sha256 above), `warp.dll.rocm` = `'\n10.2.0\n'` (packaging strips the devel root). setup.py's `WINDOWS_REQUIRED_LIBRARIES` check passed (the wheel built). No `.rocm` marker beside the `.lib` files or warp-clang.dll.
- METADATA: `Name: warp-lang`, `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`, `License: Apache-2.0`; LICENSE.md plus 15 `licenses/` files (appdirs, asset_pixel_jpg, cubql, dlpack, fp16, Gaia, llvm, moller, nanovdb, packman, reproducible_floating_sums, svd, unittest_parallel, usd, windingnumber), the 1.17 set; no libmathdx, nvJitLink, nvrtc or cudart member.
- **Path strings, every member including the two `.lib` files** (`run/whlcheck.py`: `D:/Develop`, `agent_space`, `w118win`, `wt-warp-1.18`, `bvenv`, `_rocm_sdk_devel`, `jdaily`, `C:/Users`, each with `/` and `\`, ASCII and UTF-16, case-insensitive): **no hit in `warp.lib` or `warp-clang.lib`**, none in warp-clang.dll. warp.dll holds four MSVC `__FILE__` strings with this checkout's path: 1.17's three (`cuda_util.cpp`, `texture.cpp`, `cuda_util.h`) plus **1.18's new `cpu_block_runtime.cpp`**. Expected for a build inside the checkout; the Phase 6 release build runs in a neutral directory as in 1.17, and its check should expect four such strings, not three. (`C:/Users` matches only the `appdirs.py` docstring.)
- Test venv `tv` (fresh, Python 3.12.10): `torch[device-gfx1151]==2.15.0+rocm10.2.0` (with rocm, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx1151 10.2.0), usd-core 26.11, psutil 7.2.2, pillow 13.0.0, Jinja2 3.1.6, then the wheel (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), numpy 2.5.5. Installed warp.dll sha256 equals the wheel member.
- From outside the tree, no PYTHONPATH, `ulimit -c 0`, fresh cache (`run/loadcheck.py`): `importlib.metadata.version("warp-lang")` = `wp.__version__` = `wp.config.version` = **`1.18.0+rocm10.2.amd0`**; banner **`Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`**, `cuda:0` "AMD Radeon(TM) 8060S Graphics" (105 GiB, gfx1151, mempool enabled), kernel cache with the long-path prefix (`\\?\D:\...\1.18.0+rocm10.2.amd0`); `amdhip64_7.dll`, `amd_comgr.dll` and `hiprtc0717.dll` load from `tv\Lib\site-packages\_rocm_sdk_core\bin`; kernel result correct; allocation cache on; mempool release threshold = total memory.

### 3. `windows_import_library_smoke` (plan A.3), against the installed wheel
Upstream CI's "Test Windows import libraries" commands verbatim (`smoke.sh`): `cmake -S tools/ci/windows_import_library_smoke -B <build> -DWARP_PACKAGE_ROOT:PATH=<tv>/Lib/site-packages/warp`, `cmake --build <build> --config Release`, `ctest --test-dir <build> --build-config Release --output-on-failure`. CMake 3.31.0 picked "Visual Studio 17 2022" (MSVC 19.44.35223, cl.exe; the headers `warp.h`, `apic.h`, `warp_clang.h` of the ROCm wheel compile with MSVC), and the build linked `warp.lib` and `warp-clang.lib` and copied both DLLs beside the executable.
- First `ctest`: **`Exit code 0xc0000135`** (DLL not found). The ROCm warp.dll imports `amdhip64_7.dll` and `hiprtc0717.dll` at load time; a Python process has them from the ROCm packages, a native program does not. (Upstream's CUDA warp.dll needs only KERNEL32 at load time.) This laptop's System32 holds the display driver's `amdhip64_7.dll` but no `hiprtc*.dll`.
- With `_rocm_sdk_core\bin` first on PATH and nothing copied: the executable ran, rc=0 (by the Windows search order the System32 `amdhip64_7.dll` comes before PATH, so that run probably used the driver's HIP runtime; not checked).
- With `amdhip64_7.dll`, `rocm_kpack.dll` (imported by amdhip64_7.dll), `hiprtc0717.dll`, `hiprtc-builtins0717.dll` and `amd_comgr.dll` from `tv\Lib\site-packages\_rocm_sdk_core\bin` copied beside the executable: **`ctest`: 100% tests passed, 0 failed out of 1** (0.13 s). The program initializes Warp (wp_init on the GPU), checks `wp_version()` and `wp_warp_clang_version()` against `WP_VERSION_STRING`, binds the CPU block runtime into warp-clang, creates and destroys an APIC state, and resolves the warp-clang object-loading imports.
- So the import libraries work with the ROCm build; what a native consumer must deploy differs from CUDA (the HIP runtime DLLs too). The docs say "Put the matching DLLs beside the executable" without naming them; see section 7 for the documentation change.

### 4. Tests new or changed since `v1.17.0-amd0`, read for the laptop rules before the suite
`git diff --stat v1.17.0-amd0 67342f9f -- warp/tests`: 162 files, +16159/-2828. The added lines were scanned for loops, threads, subprocesses, spin and `capture_while` patterns, and large sizes, and each hit read in context. **Nothing held out beyond the plan's standard list** (`test_large.py`, `test_examples.py`, `test_fill_large*`, `test_copy_large_stride*`):
- **Held out (not run): `test_tape.py::test_tape_record_func_jacobi_cuda_0` and `test_tape_record_func_jacobi_capture_cuda_0`** (new in 1.18). For `iterations` in (1, 2, 3, 100) each records a Jacobi solve of `iterations` launches of a 7-element kernel, twice per subtest, so the 100 case is about 200 back-to-back GPU launches: a repeat loop by the laptop rule, although each launch is tiny. `test_tape_record_func_jacobi_cpu` runs. The first suite start (02:41) did not yet have this filter and was stopped by me during file 3 (`test_async.py`, no result); the suite restarted from file 1 with it.
- Other loops: all on the host or small. `test_apic.py`'s `range(operation_count)` walks a saved file's records; the Delaunay, volume-validation and geometry `utils.py` loops build small meshes on the host.
- `geometry/test_delaunay.py::test_flip_grid_large` (its docstring says "stress"): one `delaunay_edge_flip` call on a 40 x 40 grid (3200 triangles), a convergence loop bounded by `max_passes=1000`, with `atomic_max` claims and no spin or retry loop; porting session 4 ran this grid 100 times on wave32 without a fault. Kept: it is not a repeat or race loop in the test.
- 2**31 extents (`test_apic.py` oversized no-tid shape, `test_template_launch_bounds.py`, `interop/test_jax.py`, `test_coloring.py`'s `max_iterations=2**31`): captured but never launched, `record_cmd=True`, expected refusals, or bounded by a CPU-side early exit; none dispatches 2**31 threads or allocates GiB. `test_tuple_tid_accepts_large_total_with_safe_extents` (2**16 x 2**16) uses `record_cmd=True`.
- Threads: `test_context.py` uses one reader thread and two events (hashing, no GPU); `test_module_parallel_load.py` as in 1.17.
- Intentional GPU traps in subprocesses: `cuda/test_texture.py::test_texture_sample_rejects_32bit_int` skips on Windows (`sys.platform == "win32"`, upstream's guard); `tile/test_tile_oob.py` as in 1.17 (Windows guard); `test_array.py`'s zero-step subprocess is 1.17's (it passed on this laptop in 1.17). The other new subprocess tests (`test_tile_print`, `test_tile_block_dim_mismatch`, `test_tile_sort` heap-backed CPU, `test_tile_reduce` empty slices, `test_tile_shared_memory` CPU limit, `test_coloring`) run CPU code or compile only.
- Largest new arrays: 65536 elements (`deterministic/test_deterministic_backward.py`).

### 5. Suite from the wheel, one file per process
`utils/timeit.sh warp-1.18 test -- bash agent_space/w118win/runfiles.sh` (1.17's runner: `python -m warp.tests -s autodetect -p <file> -m 2`, `timeout 900`, a fresh `WARP_CACHE_PATH` per file, cwd outside the tree, no PYTHONPATH, `ulimit -c 0`, the guard before each file, stop on timeout, Display 4101 or driver error; `test_fill_large`, `test_copy_large_stride_*` and the two Jacobi tape tests excluded by `-k` lists from `run/mk_k2.py`; `test_large.py` and `test_examples.py` held). Files: `git ls-files warp/tests | grep '/test_[^/]*\.py$'`, 208, minus the two held = 206.
- Starts: the first (02:41) was stopped by me during file 3 to add the tape hold (section 4). The second stopped before file 3 because the guard matched this session's own `commit-project` pre-push gate (`trunk.py ... run check.py --fast`, no GPU); the guard now ignores MOAT's tooling (checked to still report a dummy `pytest torch` Python process). Files 1-2 of the second start plus files 3-206 of a resumed run (`START=3`, 02:48-04:12) make the result.
- **206 files, every one rc=0 and OK; 9442 tests, 177 skipped, 0 failures, 0 errors.** Display 4101 count 0 at the start and after every file, no timeout, no traceback, `hipError`, `HSA_STATUS` or memory access fault in any log. 5 `Warp CUDA error` lines, all provoked by passing tests: 3 x `719: unspecified launch failure` and 1 x `1: invalid argument` in test_launch, 1 x `1: invalid argument` in test_tape. (1.17's laptop suite also had 7 x 906 legacy-stream capture refusals; 1.18's suite produced none, with every test passing.)
- Notables: test_apic 147 OK (7 skipped), test_sparse 66 OK, test_graph 46 OK (7), test_hip_alloc_cache 13 OK (3), test_texture 149 OK (3), test_texture_compiler 28 OK, test_func_inline 10 OK (2, the PTX checks), test_module_variants 9 OK, test_composite_component_adjoint 46 OK, test_cpu_block_codegen 3 OK, test_cpu_block_dim 17 OK, test_tile_print 3 OK, test_tile_block_dim_mismatch OK, test_tile_sort 10 OK, test_delaunay 32 OK (1), test_sparse_marching_cubes 42 OK, test_swept_volume 32 OK, test_render_opengl 10 OK, test_utils 115 OK (3), test_unified_memory 35 OK (14), test_kernel_attributes 21 OK (1), test_external_build 21 OK, test_launch 42 OK, test_streams 31 OK (3), test_tape 38 OK. Slowest: test_fem_examples 438 s, test_fem_shape 247 s, test_tile_matmul 206 s, test_fem_fp64 185 s, test_fem_multi_env 172 s, test_async 142 s.
- **test_core_library_binary 4 OK (skipped=1, "ELF TLS segments only apply on Linux")**: `test_windows_core_library_tls_allocation_size` and `test_pe_tls_allocation_size_includes_zero_fill` ok. PE TLS with the test's own parser (`run/tls.py`): warp.dll **480 bytes** (1.17: 384; 1.18 adds the CPU-block runtime's thread-locals), warp-clang.dll 353 (limit 64 KiB).
- Skips by reason (177): 28 no suitable devices; 21 + 6 + 2 conditional graph nodes; 13 Windows stdout capture; 10 JAX too old; 8 + 4 + 1 MathDx; 7 two CUDA devices; 6 + 1 + 1 + 1 + 1 mempool access; 5 ml_dtypes; 5 + 1 managed memory; 5 Matplotlib; 4 sanitizer build; 3 + 1 + 1 peer access; 3 multi-GPU; 3 IPC; 3 "Compiling for an AMD GPU requires the target device"; 2 CPU memory access; 2 NVRTC bug on Windows; 2 + 1 + 1 intentional host abort or trap on Windows (upstream's guards, including the new 32-bit integer texture test); 2 + 1 + 1 shared memory above 64 KiB; 2 + 2 NVRTC; 2 + 1 graph pause/resume; 1 each rmm, integrated-GPU OOM, flaky memory measurement, two AMD GPUs, CPU-only build, NLopt, `Requires CUDA`, HIP stream priority.

### 6. Held tests, each alone from the installed wheel
`heldrun.sh` (guard before each; timeout 300, 2400 for the examples), 04:13-04:20: the four `test_copy_large_stride_*` OK (2-9 s), `test_fill_large_cuda_0` OK (8 s), **all 17 `test_large.py` tests OK** (`test_large_arrays_cpu` 51 s, `test_large_launch_very_large_kernel_cuda_0` 8 s, `test_large_arrays_cuda_0` 6 s; 1.18 changed only docstrings in this file), **`test_examples.py` Ran 53, OK** (273 s; 1.18 adds the isosurface, sparse marching cubes, swept volume and fluid-checkpoint examples). 23 of 23 rc=0, Display 4101 count 0 afterwards. Not run: the two held Jacobi tape tests (section 4).

### 7. C++ examples with HIP, and the documentation change
`cppex.sh` (1.17's recipe, under `utils/timeit.sh warp-1.18 test`): kernels generated with the installed wheel (`compile_kernel.py` in 00 and 01, `capture_wave.py` in 02 and 03), then `cmake -G Ninja -DWARP_USE_HIP=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151` with the SDK's clang and `-DPython_EXECUTABLE=<tv python>`: **27 of 27 targets** (02 and 03 link `Warp::runtime` through warp.lib, 03 also warp-clang.lib), the known nodiscard warnings. **`ctest`: 100% tests passed, 0 failed out of 4** (cubin_launch_test, source_include_test, apic_visualization_smoke, apic_visualization_cpu_smoke), both before and after copying the HIP runtime DLLs beside the executables: the script puts the SDK's `bin` on PATH, which is enough.
- **Fork commit `078091a5` "[ROCm] Document the HIP runtime DLLs a Windows program needs"** (pushed, `67342f9f..078091a5`, `advance-head`): `docs/user_guide/programming_model/cpp_cuda_workflows.rst` (+5, a bullet in "Native Library Linking and Version Checks": a ROCm warp.dll imports `amdhip64_7.dll` and `hiprtc*.dll` at startup; deploy them with `hiprtc-builtins*.dll`, `amd_comgr.dll`, `rocm_kpack.dll` from the ROCm release Warp was built with; `_rocm_sdk_core/bin` in the ROCm Python packages) and `warp/examples/cpp/README.md` (+2, the AMD GPUs section: on Windows put that `bin` on PATH or copy the DLLs beside the executables before `ctest`). Documentation only: no native or build file, no compiled output changes, so the nvcc check and the evidence at `67342f9f` stand. The plan's file list named `installation.rst` for "import libraries on Windows"; upstream documents import libraries only in `cpp_cuda_workflows.rst`, so the text went there (installation.rst already names the 1.18 release file). `jargon.py --port warp-1.18` clean, `prose.py` on the body clean, signed off like the branch's other commits, title 58 characters.

### Integrity, gates and files
`git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty after the build, the wheel, the suite, the examples and the commit (untracked: build outputs and `warp/examples/cpp/*/generated/`). No native or build file touched this session. Display 4101 count 0 at the end; no reboot (last boot 2026-12-21 08:30).

### Surface accounting
Moved `owed` -> `covered` (12), each with its evidence: `build_path:build_lib-hip-windows`, `executable:windows_import_library_smoke`, `test:windows_import_library_smoke`, `packaging:native-api-header` (Linux half from session 2), `test:core-library-binary`, `feature:cpu-blocks`, `test:cpu-blocks`, `example:02_apic_visualization`, `example:03_apic_visualization_cpu`, `library:glad`, `test:apic_visualization_smoke`, `test:apic_visualization_cpu_smoke`. Now 39 covered, 11 scoped out, 64 owed; the Windows ones left (`platform:windows`, `packaging:wheel-windows`, `packaging:windows-per-rocm-build`, `test:examples`, `test:wheel-install`) wait for the gate validations and Phase 6, as in 1.17. `surface.py check warp-1.18`: fully accounted for.

### Stage and what is next
Phase 4 is complete at `67342f9f` plus the documentation commit `078091a5` (the head). Stage -> `ported` (lock released), which hands the project to Phase 5, the review at the head. Next: the review; the gate validations at the head (Linux first, this laptop last); Phase 6. Nothing here needs nvcc.

For jeff (no decision blocks Phase 4):
- The two held Jacobi tape tests (`test_tape_record_func_jacobi_cuda_0`, `..._capture_cuda_0`, about 200 back-to-back launches of a 7-element kernel) were not run on the laptop; they passed in the Linux full suites (for example gfx1100, porting session 6). Whether they may run here alone is yours to rule.
- The Phase 6 Windows release check should expect four `__FILE__` path strings in warp.dll (1.18 adds `cpu_block_runtime.cpp`), all with the neutral build directory.

## Review 2026-12-23 (linux-gfx942, reviewer)

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi300-20261223-042605-warp118-review-prompt`, one MI300X (`HIP_VISIBLE_DEVICES=0`, dispatcher pin kept). Lock taken with `set-state warp-1.18 linux-gfx942 reviewing`. Scope: the 1.18 delta `79e4ef8a..078091a5` (15 commits, 19 files, +382/-46) and the carry merge's resolutions (`git show --remerge-diff 79e4ef8a`, 20 files). Fork clone `projects/warp-1.18/src` at `078091a5`, built for gfx942 with ROCm 10.2.0 (`python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 100 --no-rocm-rpath` -> "Warp build succeeded"); integrity clean before and after. Every GPU run under `ulimit -c 0`, `timeout -k 30`; every Warp run with a fresh `WARP_CACHE_PATH`.

**Verdict: changes requested.** One code defect in the segmented-sort copy-back, one lint failure in a test file, and two lesson findings to fix before promotion.

### Fork findings

1. **`warp/native/sort.cu`, `segmented_sort_copy_back()` and its kernel (`67342f9f`): on HIP the copy-back launch is refused from 67,108,861 segments on, and the sort result is wrong.** The launch uses at least 64 threads per segment in one grid dimension, and HIP refuses more than 2^32 - 1 threads in a dimension. The port already has the remedy for this limit, `WP_LAUNCH_GRID` and `WP_GRID_THREAD_INDEX` (`cuda_util.h:22-38`), but the new kernel computes its index from `blockIdx.x` alone and launches a plain `num_blocks`. When the launch fails, `check_cuda` only records the error (`Warp CUDA error 9`), the native function returns `void`, and the Python wrapper raises nothing. The previous full copy had no such limit, so this is a regression.
   - Reach: only where the pass count is odd, which among the architectures tested is int keys on gfx950. On gfx942 Warp's own calls (32 bits, 4 passes) never run the copy, so this was measured with a probe, not through `wp.utils.segmented_sort_pairs`.
   - Probe `agent_space/probes/copyback_cap.hip`: the function and kernel text extracted from `sort.cu`, behind a hipCUB segmented sort with `end_bit` 24 (3 passes, selector 1), two int elements per segment, checked on the device:

   | segments | copy-back threads | launch | wrong elements in the result | wrong in hipCUB's own output |
   |---|---|---|---|---|
   | 1,048,576 | 67,108,864 | ok | 0 | 0 |
   | 67,108,860 | 4,294,967,040 | ok | 0 | 0 |
   | 67,108,861 | 4,294,967,104 (rounds up to 2^32) | `invalid configuration argument` | 41,475,563 of 134,217,722 | 0 |
   | 67,109,864 | 4,295,031,296 | `invalid configuration argument` | 41,476,181 of 134,219,728 | 0 |

   - Fix: `const int64_t thread = int64_t(WP_GRID_THREAD_INDEX);` in the kernel and `<<<WP_LAUNCH_GRID(num_blocks, block_dim), block_dim, 0, stream>>>` at the launch. Both macros expand to today's x-only form on CUDA. The same probe with that change (`copyback_fixed.hip`) is right at 1,048,576, 67,108,860, 67,108,861 and 100,000,000 segments.
   - Proof owed by the porter round: gfx950, `wp.utils.segmented_sort_pairs` with int keys and 67,108,861 segments (about 3 GB of device memory plus the sort's scratch), wrong before and right after; the three invalid-range tests named in `67342f9f`; and the nvcc check of `sort.cu`.

2. **`warp/tests/cuda/test_texture.py:2121` (from the port's `9adeddbf`): fails upstream's own `ruff` hook.** `ruff` 0.16.5 (the version in `.pre-commit-config.yaml`) over the port's 61 changed Python files gives one error: D401, the docstring of `wrap_seam_coords` is not imperative. This answers item 5 of porting session 3's findings. Fix: start it with "Return normalized coordinates ...". (`ruff format` also flags `tools/pre-commit-hooks/check_version_consistency.py`; that is upstream's own formatting, so leave it.)

### Lesson findings (before promotion)

3. **"Lesson for cuda-to-rocm: widening a parameter type for HIP can change which overload CUDA picks" states a CUDA result that was not measured.** It says reductions over such structs "returned wrong values on both backends". For CUDA, the record shows only which overload was selected (the mi355 `-G` PTX) and that the reduce is right on NVIDIA's 1.18.0 wheel and in the fork build at `5c5d62d4`; the fork build with the widened type was never run on an NVIDIA GPU. The wrong values were measured on gfx942. Reword: measured on AMD, and on CUDA the PTX showed the same per-field overload selected, so the same loss is expected there. The body of `da0e84b2` makes the same claim (see the message list below).

4. **"Lesson for cuda-to-rocm: check that a test reaches the code a wavefront-width fix touches" says "the project's whole test suite passed" with the broken sort.** The record shows no GPU full suite on that tree; `c89a7981` landed in Phase 0, before the first one. This review ran the tests that use `tile_sort` on a tree with `c89a7981`'s header change undone: in `test_tile_sort.py` only the new `test_tile_sort_radix_path` fails (9 of 10 pass), and `test_tile_struct.py`, `test_fabricarray.py` and `test_volume_write.py` pass. Reword to "every existing test that uses the tile sort passed". The point of the lesson stands.

### Commit messages (not blocking; for a squash if one ever happens)

- `5daf7903`: its third paragraph attributes the remaining ray and sphere difference to GH-1864's flattened thread index. Session 8 showed that it is code placement, and jeff closed the item on that basis. Do not copy the sentence into the release notes.
- `da0e84b2`: the "both backends" claim of finding 3.

### Checks run (no finding)

- Carry merge `79e4ef8a`: the resolutions match the plan's table. The remaining `__CUDA_ARCH__` gates without a HIP term are the 37 session 3 listed.
- `5daf7903`: the HIP loop is 1.17's `bvh_query_next_impl` with `prim_cur` in place of `primitive_counter`, plus 1.18's read-only loads.
- Fixes proven necessary on this GPU, each by undoing only its library change in a scratch copy of the package: without `c89a7981`, `test_tile_sort_radix_path` fails; without `da0e84b2`, both `test_tile_reduce_struct_texture_field` cases fail. All pass at the head.
- Ahead-of-time exposure to the DFA jump threading miscompile: `--cuda-device-only -S -O3` for gfx942 with and without `-mllvm -enable-dfa-jump-thread=false` gives identical ISA for all 13 `.cu` units apart from `__hip_cuid_*`, so the hipRTC-only workaround still covers everything.
- Content gates: `jargon.py --port warp-1.18` clean; `audit-commits` names none of the 17 first-parent commits; titles are 72 characters or fewer; no `Co-Authored-By` or noreply trailer; `surface.py check` fully accounted for.
- GPU, gfx942, head `078091a5`, `python -m warp.tests -s autodetect`, several files at a time on the one GPU:

| files | result |
|---|---|
| `test_utils.py`; again with `WARP_ENABLE_HIP_ALLOC_CACHE=0` | 115 OK (skipped=3), both |
| `test_apic*.py` | 182 OK (skipped=7) |
| `test_sparse.py` | 66 OK |
| `test_graph.py` | 46 OK (skipped=7) |
| `test_hip_alloc_cache.py`; again with `WARP_ENABLE_MEMPOOLS_AT_INIT=0` | 13 OK (skipped=2), both; the 1 error line is the expected out-of-memory test |
| `test_func_inline.py` | 10 OK (skipped=2) |
| `test_texture*.py` | 175 OK (skipped=9) |
| `test_tile_sort.py`, release and `--warp-debug` | 10 OK, both |
| `test_tile_reduce.py`, release and `--warp-debug` | 83 OK (skipped=3), both |
| `test_tile.py` | 157 OK |
| `test_tile_[a-m]*.py` | 460 OK (skipped=11) |
| `test_tile_[n-q]*.py`, `test_tile_s[a-n]*.py`, `test_tile_s[p-z]*.py`, `test_tile_[t-z]*.py` | 8 OK; 46 OK (skipped=1); 87 OK; 96 OK (skipped=1) |
| `geometry.test_bvh*` and `geometry.test_mesh_query*` | 88 OK |
| `geometry.test_bvh*`, `--warp-debug` | 37 OK |
| `geometry`: `test_delaunay`, `test_sparse*`, `test_swept*`, `test_volume*`, `test_mesh*` | 311 OK (skipped=1) |

Not run here: the full suite in one run (the validators' job), the C++ examples, and anything on CUDA, wave32, gfx950 or Windows.

### For the porter round
Finding 1 is a shared-code commit (no `[ROCm]` prefix is needed if it follows `67342f9f`'s form; the limit itself is HIP's, so a `[ROCm]` title also fits). It needs a gfx950 host for the proof and the nvcc check. Finding 2 is a one-line docstring commit. Findings 3 and 4 are edits in this file. The gate validations are owed at the new head in any case, so nothing here adds a run to them. No question for jeff.

## Porting session 10 (2026-12-23, linux-gfx950 MI355X, porter): the four review findings

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi355-20261223-044308-warp118-porter10-prompt`, one MI355X, dispatcher pin `HIP_VISIBLE_DEVICES=0` kept. Lock taken with `set-state warp-1.18 linux-gfx950 porting`. Answers "Review 2026-12-23 (linux-gfx942, reviewer)".

**Result: all four findings addressed; fork `be309f82c72ee5ee18ff7337397c6ff4f03783bc`, pushed to `release/1.18.0.amd0`, `advance-head` done, stage `ported` for re-review.** No question for jeff.

| finding | answer |
|---|---|
| 1, copy-back grid limit | `03b2533f` "[ROCm] Fix segmented sort copy-back above 67 million segments" (`warp/native/sort.cu` +3/-3) |
| 2, D401 docstring | `be309f82` "Make a texture test docstring imperative" (`warp/tests/cuda/test_texture.py` +1/-1); `ruff` 0.16.5 `check` and `format --check` clean on the file |
| 3, overload lesson | reworded above: wrong values measured on AMD only, CUDA known from the PTX |
| 4, wavefront-width lesson | reworded above: every existing test that uses the tile sort passed |

### Environment
- Job venv (Python 3.11.18) already carried ROCm 10.2.0; added `usd-core==26.11`, `ruff==0.16.5`, `clang-format==22.1.5` (leaves `sort.cu` unchanged); numpy stays 1.26.4. `git-lfs` was missing from the container and was installed with apt.
- Two trees, both built with session 7's command and `-j 64`, "Warp build succeeded": the fork clone with the fix, and `agent_space/base` at `078091a5`.
- Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH`.

### 1. The change
The launch goes through `WP_LAUNCH_GRID` and the kernel reads `WP_GRID_THREAD_INDEX`, as the review proposed. One addition to the proposal: `segment` is `int64_t` instead of `int`. `WP_LAUNCH_GRID` rounds up to whole rows of the y dimension, so the launch has threads past the last segment, and their segment index can pass `INT_MAX`: by arithmetic, at 2^31 - 1 segments the last thread's index is 2,214,592,379, which as an `int` is negative and would pass the `segment >= num_segments` test. At 100 million segments (last index 134,217,719) and at 2.08 billion (2,080,374,659) it still fits. That case was computed, not run (about 43 GB of arrays plus scratch).

### 2. Proof on gfx950, through `wp.utils.segmented_sort_pairs`
`agent_space/probes/segsort_many.py` (below): pseudo-random keys, two elements per segment, every key and value checked on the device.

| segments | int, `078091a5`: wrong elements | int, fixed | float, fixed (even passes, no copy) |
|---|---|---|---|
| 1,048,576 | 0 of 2,097,152 | 0 | 0 |
| 67,108,860 | 0 of 134,217,720 | 0 | 0 |
| 67,108,861 | 82,951,126 of 134,217,722 | 0 | 0 |
| 67,109,864 | 82,952,362 of 134,219,728 | 0 | 0 |
| 100,000,000 | 123,606,800 of 200,000,000 | 0 | 0 |

At `078091a5` each wrong row also prints `Warp CUDA error 9: invalid configuration argument (in function segmented_sort_copy_back, warp/native/sort.cu:714)`; the fixed build prints none. The shorter script in the commit message (`segsort_limit.py`, reversed pairs) gives 0, 134,217,722 and 200,000,000 wrong at 67,108,860, 67,108,861 and 100,000,000 segments before, and 0 for all three after.

Tests with the fixed build, one GPU, the four files and the gaps probe at the same time:

| run | result |
|---|---|
| the three invalid-range tests named in `67342f9f`, `cuda_0` | Ran 3, OK |
| `-p test_utils.py` | Ran 115, OK (skipped=3) |
| `-p "test_apic*.py"` | Ran 182, OK (skipped=7) |
| `-p test_tile_sort.py` | Ran 10, OK |
| `-p "test_texture*.py"` | Ran 175, OK (skipped=9) |
| session 7's `segsort_gaps.py cuda:0` | 20 of 20 |

Cost, session 7's `segsort_bench.py` cut to int keys, 1 and 16 million elements, 10,000 and n/16 segments, two interleaved runs per build, minimum of the two medians: fixed/`078091a5` is 0.99 to 1.03 over the 12 rows (largest: 1 million elements in 10,000 segments with gaps, 0.0483 to 0.0498 ms).

Not run: the full default suite (the gate validations are owed at this head in any case), and any second GPU.

### 3. CUDA compile check (mi355), `078091a5` -> `be309f82`
Method of warp-1.17's "CUDA compile check (mi355), 17dcc9e6" and this file's "CUDA compile check (mi355), 67342f9f". nvcc 12.8.93 (`/usr/local/cuda`), no NVIDIA GPU. It ran before the commits, on the working tree; `git diff` between that tree and `be309f82` is empty.

**Verdict: no CUDA break and no new warning.**
- `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32` -> "Warp build succeeded", exit 0, 42 s. `warp.so` 264,390,128 bytes, `warp-clang.so` 69,063,608 bytes. Diagnostics: the 13 pre-_75 deprecation warnings and the 2 missing-driver lines, as at `67342f9f`.
- `cuda_pp.sh` at both revisions: all 14 `.cu` files preprocess (28 units) and 13 objects compile. `pp_cmp.sh`: **26 IDENTICAL**, 2 DIFF (`sort.cpp1.i`, `sort.cpp4.i`). `ndiff.sh` on those two shows the same two changed lines in each and nothing else: the `thread` line (now `int64_t((size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x)))`) and the `segment` line (`int64_t`). The launch is unchanged text, since `WP_LAUNCH_GRID` expands to `num_blocks`.
- Object sizes: `sort.o` 5,644,560 -> 5,644,816 bytes. Seven other objects are 32 bytes smaller although their units are identical; the two output directories have names of different length, which is the likely cause (not checked further).
- `sort_cc.sh`, `sort.cu` alone for sm_70 and sm_90: release, strict and `-G` diagnostics identical at both revisions; both kernel instantiations 32 registers, `STACK:0 SHARED:0 LOCAL:0`, on both targets before and after.
- Not done: `cuobjdump -sass` (no `nvdisasm`), and no NVIDIA GPU run.

### Gates and what is next
`jargon.py --port warp-1.18` clean; `audit-commits` names neither new commit; integrity clean (`git status --porcelain` empty). `feature:segment-offset-validation` stays `owed` for the V100 run only. Next: re-review of `078091a5..be309f82`, then the gate validations. For the reviewer: `da0e84b2`'s message keeps the "both backends" claim of finding 3, already on the review's squash list.

### Script
`agent_space/probes/segsort_many.py`:
```python
# wp.utils.segmented_sort_pairs with many two-element segments: every element is checked on the device against the
# sorted pair computed from the input. Usage: segsort_many.py <device> <int|float> <segments...>
import sys

import warp as wp


@wp.func
def key_at(i: int):
    return wp.int32((wp.uint32(i) * wp.uint32(2654435761)) >> wp.uint32(1)) - 1073741824


@wp.kernel
def fill(keys: wp.array[wp.int32], values: wp.array[wp.int32]):
    i = wp.tid()
    keys[i] = key_at(i)
    values[i] = i


@wp.kernel
def fill_float(keys: wp.array[wp.float32], values: wp.array[wp.int32]):
    i = wp.tid()
    keys[i] = wp.float32(key_at(i))
    values[i] = i


@wp.kernel
def offsets_kernel(offsets: wp.array[wp.int32]):
    offsets[wp.tid()] = 2 * wp.tid()




@wp.kernel
def check(keys: wp.array[wp.int32], values: wp.array[wp.int32], wrong: wp.array[wp.int32]):
    i = wp.tid()
    a = (i // 2) * 2
    b = a + 1
    src = a
    if (key_at(b) < key_at(a)) == (i == a):
        src = b
    if keys[i] != key_at(src) or values[i] != src:
        wp.atomic_add(wrong, 0, 1)


@wp.kernel
def check_float(keys: wp.array[wp.float32], values: wp.array[wp.int32], wrong: wp.array[wp.int32]):
    i = wp.tid()
    a = (i // 2) * 2
    b = a + 1
    src = a
    if (wp.float32(key_at(b)) < wp.float32(key_at(a))) == (i == a):
        src = b
    if keys[i] != wp.float32(key_at(src)) or values[i] != src:
        wp.atomic_add(wrong, 0, 1)


device, kind = sys.argv[1], sys.argv[2]
dtype = wp.int32 if kind == "int" else wp.float32
bad = 0
with wp.ScopedDevice(device):
    for segments in map(int, sys.argv[3:]):
        n = 2 * segments
        keys = wp.empty(2 * n, dtype=dtype)
        values = wp.empty(2 * n, dtype=wp.int32)
        offsets = wp.empty(segments + 1, dtype=wp.int32)
        wp.launch(fill if kind == "int" else fill_float, n, [keys, values])
        wp.launch(offsets_kernel, segments + 1, [offsets])
        wp.utils.segmented_sort_pairs(keys, values, n, offsets)
        wrong = wp.zeros(1, dtype=wp.int32)
        wp.launch(check if kind == "int" else check_float, n, [keys, values, wrong])
        w = int(wrong.numpy()[0])
        bad += w != 0
        print(f"{device} {kind} segments={segments} wrong={w} of {n}", flush=True)
        del keys, values, offsets, wrong
sys.exit(1 if bad else 0)
```

## Review 2026-12-23 (linux-gfx942, reviewer): re-review at be309f82

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi300-20261223-045211-warp118-rereview-prompt`, one MI300X (`HIP_VISIBLE_DEVICES=0`, dispatcher pin kept). Lock taken with `set-state warp-1.18 linux-gfx942 reviewing`. Scope: the delta `078091a5..be309f82` (`03b2533f`, `be309f82`; 2 files, +4/-4) against findings 1 and 2 of "Review 2026-12-23 (linux-gfx942, reviewer)", and the two lessons edited for findings 3 and 4. Fresh fork clone `projects/warp-1.18/src` at `be309f82`, integrity clean. Builds in copies under `agent_space/`, gfx942, ROCm 10.2.0, the first review's command with `-j 50`, all "Warp build succeeded". Every GPU run under `ulimit -c 0`, `timeout -k 30` and its own `WARP_CACHE_PATH`.

**Verdict: review passed.** All four findings are fixed. The review found one more grid-size failure in the same API, in rocPRIM and not in the port's code; it is in the released 1.17 too and is registered as a deferral for jeff.

### Earlier findings
1. **Fixed (`03b2533f`), measured on this GPU through `wp.utils.segmented_sort_pairs`.** Warp's 32-bit sorts take an even number of passes on gfx942 and never reach the copy-back, so two scratch trees had `end_bit` changed from 32 to 24 in the three hipCUB calls of `sort.cu` (3 passes, result in the alternate buffers): `base24` from `078091a5`, `head24` from `be309f82`. 24-bit pseudo-random int keys, two elements per segment, every key and value checked on the device (`seg24.py`, below):

   | segments | `base24`: wrong elements | `head24` |
   |---|---|---|
   | 1,048,576 | 0 of 2,097,152 | 0 |
   | 67,108,860 | 0 of 134,217,720 | 0 |
   | 67,108,861 | 82,951,126 of 134,217,722 | 0 |
   | 67,109,864 | 82,952,362 of 134,219,728 | 0 |
   | 100,000,000 | 123,606,800 of 200,000,000 | 0 |

   The wrong counts equal session 10's on gfx950. The `int64_t segment` is correct, and the porter's index arithmetic was recomputed and agrees. Its case cannot be reached through Warp today, because the hipCUB sort itself fails well below 2^31 segments (next section); it costs nothing and needs no change.
2. **Fixed (`be309f82`).** `ruff` 0.16.5 `check` is clean on every Python file the port changes, and `format --check` is clean on `test_texture.py`.
3. **Fixed.** The overload lesson now limits the wrong values to the MI300X measurement and says that the CUDA build was not run on an NVIDIA GPU. Promotable as written.
4. **Fixed.** The wavefront-width lesson now says "every existing test that uses the tile sort passed", which is what the first review measured. Promotable as written.

No other plain `<<<...>>>` launch in `warp/native` has this fault: the two in `sparse.cu` that launch `row_count * threads` are refused with a message by `bsr_hip_launch_fits()`, and the rest launch about one thread per element of an `int` count.

### Not a port defect: the hipCUB sort has its own grid limit, and graph capture reaches it early
Deferral `rocprim-segmented-radix-sort-capture-grid-limit`. While a stream is capturing, rocPRIM skips its segment partitioning and launches one 256-thread block per segment in one dimension (`device_segmented_radix_sort.hpp`, the `is_graph_capture` branch and the final `dim3(segments)` launch). 16,777,216 segments make 2^32 threads, which HIP refuses. Measured with the unmodified 32-bit sort:

| tree | mode | segments | result |
|---|---|---|---|
| `be309f82`, int and float keys | captured graph | 16,777,215 | 0 wrong |
| `be309f82`, int and float keys | captured graph | 16,777,216 | error 9 at the hipCUB call, 20,737,790 of 33,554,432 wrong |
| `v1.17.0-amd0`, int keys | captured graph | 16,777,215 / 16,777,216 | 0 wrong / the same error and count |
| `be309f82`, int keys | not captured | 16,777,216; 100,000,000; 200,000,000; 500,000,000 | 0 wrong |
| `be309f82`, int keys | not captured | 536,870,911 | error 9 at the hipCUB call, 663,608,934 of 1,073,741,822 wrong |

- As with finding 1, Warp prints the error and raises nothing.
- Where the pass count is odd (int keys on gfx950), the copy-back still runs after the failed sort and copies the unwritten scratch half over the input: `base24` and `head24` both give 33,554,431 of 33,554,432 wrong at 16,777,216 captured segments. From 67,108,861 captured segments on, `03b2533f` makes that copy succeed where it used to be refused; the result was wrong either way.
- rocm-libraries `develop` carries a byte-identical header today, so a newer ROCm should not differ; none was run. A search of the ROCm/rocm-libraries issues found no report of it. NVIDIA was not tested.
- Why it does not block: the delta neither causes nor widens it, the released 1.17 behaves the same, and it needs more than 16 million segments inside a captured graph.

**Question for jeff (not blocking):** rule the deferral `defer` or `now`. `now` means sorting in chunks of fewer than 2^24 segments while capturing, in `segmented_sort_pairs_device`, plus the rocPRIM report. With `defer`, the 1.18 release notes should name the limit.

### Tests at `be309f82`
`python -m warp.tests -s autodetect -p <file>`, one GPU, the five files and the probes at the same time:

| files | result |
|---|---|
| `test_utils.py` | Ran 115, OK (skipped=3) |
| `test_apic*.py` | Ran 182, OK (skipped=7) |
| `test_tile_sort.py` | Ran 10, OK |
| `test_sparse.py` | Ran 66, OK |
| `test_texture*.py` | first run: Ran 175, **1 error** (skipped=9); two reruns: Ran 175, OK (skipped=9), both |

The error is `test_texture_sample_rejects_32bit_int_cuda_0` (route `1d`, `uint32`): its deliberately trapping child hit the 120 s limit after it had printed the expected message. This is the load intermittent in "For validators". Alone it is OK 3 of 3, and the same child ended normally in 24 of 24 runs, 6 at a time.

Not run here: the full suite (the validators' job), gfx950, wave32, Windows, and anything on CUDA. The nvcc check of this delta is session 10's.

### Gates
`jargon.py --port warp-1.18` clean; `audit-commits` names neither commit; `surface.py check` fully accounted for; the port branch is 0 commits behind `release-1.18`. Titles are 61 and 40 characters; `[ROCm]` is right on `03b2533f` (a HIP limit) and rightly absent on `be309f82`. Both bodies are ASCII with the AI disclosure, a fenced Test Plan and sign-off, and no `Co-Authored-By`/noreply trailer. `git status --porcelain` in the clone is empty.

### Next
Gate validations at `be309f82`: Linux wave64 and wave32 first, the Windows laptop last. The V100 run of `feature:segment-offset-validation` stays owed.

### Script
`agent_space/probes/seg24.py`. The 32-bit runs used the same script with `>> wp.uint32(1)` in `key_at`, and float key arrays for the float rows.
```python
# wp.utils.segmented_sort_pairs on a build whose segmented sorts use bits 0..24 (3 passes: copy-back runs on gfx942).
# seg24.py <segments> <eager|graph|sparse>; sparse: all segments empty but the first and last 500
import sys, time
import warp as wp

@wp.func
def key_at(i: int):
    return wp.int32((wp.uint32(i) * wp.uint32(2654435761)) >> wp.uint32(8))

@wp.kernel
def fill(keys: wp.array[wp.int32], values: wp.array[wp.int32]):
    i = wp.tid()
    keys[i] = key_at(i)
    values[i] = i

@wp.kernel
def offs(o: wp.array[wp.int32], s: int, sparse: int):
    i = wp.tid()
    if sparse == 0:
        o[i] = 2 * i
    elif i <= 500:
        o[i] = 2 * i
    else:
        o[i] = 1000 + 2 * wp.max(0, i - (s - 500))

@wp.kernel
def check(keys: wp.array[wp.int32], values: wp.array[wp.int32], wrong: wp.array[wp.int32]):
    i = wp.tid()
    a = (i // 2) * 2
    b = a + 1
    src = a
    if (key_at(b) < key_at(a)) == (i == a):
        src = b
    if keys[i] != key_at(src) or values[i] != src:
        wp.atomic_add(wrong, 0, 1)

s, mode = int(sys.argv[1]), sys.argv[2]
wp.config.quiet = True
with wp.ScopedDevice("cuda:0"):
    n = 2000 if mode == "sparse" else 2 * s
    keys, values = wp.empty(2 * n, dtype=wp.int32), wp.empty(2 * n, dtype=wp.int32)
    o = wp.empty(s + 1, dtype=wp.int32)
    wp.launch(offs, s + 1, [o, s, int(mode == "sparse")])
    wp.launch(fill, n, [keys, values])
    wp.synchronize()
    t = time.time()
    if mode == "graph":
        with wp.ScopedCapture() as c:
            wp.utils.segmented_sort_pairs(keys, values, n, o)
        wp.capture_launch(c.graph)
        wp.launch(fill, n, [keys, values])
        wp.capture_launch(c.graph)
    else:
        wp.utils.segmented_sort_pairs(keys, values, n, o)
    wrong = wp.zeros(1, dtype=wp.int32)
    wp.launch(check, n, [keys, values, wrong])
    print(f"segments={s} mode={mode} wrong={int(wrong.numpy()[0])} of {n} sort+check {time.time()-t:.2f}s offsets_last={o[s:].numpy()}", flush=True)
```

## Validation 2026-12-23 (linux-gfx950, validator), be309f82

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi355-20261223-050540-warp118-val-gfx950-prompt`, one AMD Instinct MI355X (288 GiB, `gfx950:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept; no KFD process on the host before the runs. No lock (validation). Every GPU run under `ulimit -c 0`, `timeout -k 30`, a fresh `WARP_CACHE_PATH` and a working directory outside the tree (`agent_space/run.sh`, under `utils/timeit.sh warp-1.18 test`).

**Verdict: completed at `be309f82c72ee5ee18ff7337397c6ff4f03783bc`.** The full default suite, the tile tests in debug mode, the allocation-cache-off set, the CPU-only suite and the segmented-sort grid-limit probe all pass on the first run, with nothing rerun. The known intermittent `test_texture_sample_rejects_32bit_int_cuda_0` passed. No question for jeff from this run (the review's question on `rocprim-segmented-radix-sort-capture-grid-limit` stays open).

### Environment and build
- Job venv (Python 3.11.18). It already saw ROCm 10.2.0 through the links to the image's interpreter, so `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx950]==10.2.0" usd-core==26.11 nlopt==2.11.0` added only the last two; then `numpy==1.26.4`. `python -m rocm_sdk version` 10.2.0. `python -m rocm_sdk test` in the venv: 27 run, 15 failures, 14 of them console scripts (`amd-smi`, `hipcc`, ...) and 1 `hipconfig` script that a linked SDK does not put in the venv's `bin`; the same command with the image's own interpreter: 27, OK. No bearing on the build, which uses the SDK root.
- Fresh clone `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src` at `be309f82`, `git lfs pull`, LFS `pre-push` moved to `pre-push.lfs-original`, `protect-fork warp-1.18`, push URL `DISABLED`.
- Build (`utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx950 -j 112 --no-rocm-rpath`, then `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64`; 50 s together, 40 `warning:` lines, all the known `hipError_t` `nodiscard` ones. `warp.so` sha256 `0a93def366dc86a293fce8c4bf12483df24d4e546b5552438f0a758b6d783083`.
- Wheel `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 37,210,227 bytes, 732 members, sha256 `63d94c0885520df20bdc7bd3dd6a5afafdc5545cab1eba826867a0caf6eca953` (a one-target gfx950 development wheel, **not a release file**; the 26-target release wheel still owes its own suite run). METADATA `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; `warp.so` RUNPATH `$ORIGIN` only; `warp.so.rocm` 10.2.0; no CUDA library member; no build path in any member.
- **Every test below ran from that wheel**, installed with `pip install --no-deps` in the job venv or with `pip install --no-deps --target` into private copies, so that parts could run at the same time; `warp.so` is byte-identical in all of them. Banner: `Warp 1.18.0+rocm10.2.amd0`, `ROCm 10.2, HIP runtime 7.17`, mempool enabled.

### Full default suite
`python -m warp.tests -s autodetect --maxjobs <n> -p <pattern>`, run as seven parts at the same time on the one GPU, together with the CPU-only suite, instead of one command. The patterns were checked first by discovery: 9459 tests in the parts, 9459 in the whole suite.

| part | maxjobs | result | error lines |
|---|---|---|---|
| `test_[a-c]*.py` | 6 | Ran 4050 in 181.8 s, OK (skipped=57) | 0 |
| `test_[d-f]*.py` | 4 | Ran 621 in 370.2 s, OK (skipped=8) | 0 |
| `test_[g-m]*.py` | 6 | Ran 1401 in 359.5 s, OK (skipped=40) | 5 |
| `test_[n-s]*.py` | 4 | Ran 1107 in 95.5 s, OK (skipped=9) | 7 |
| `test_ti*.py` (all tile files) | 8 | Ran 1021 in 216.3 s, OK (skipped=13) | 0 |
| `test_t[!i]*.py` (textures included) | 4 | Ran 363 in 37.5 s, OK (skipped=9) | 1 |
| `test_[u-z]*.py` | 6 | Ran 896 in 81.6 s, OK (skipped=13) | 0 |
| **sum** | 38 | **9459, OK (skipped=149)** | **13** |
| CPU-only suite (`HIP_VISIBLE_DEVICES=`) | 24 | Ran 4396 in 63.5 s, OK (skipped=653) | 0 |

- "Phase 3 check (linux-gfx950), 5daf7903" had the same 9459 tests, 149 skips and 13 error lines on one GPU, with 6 failures; those segmented-sort cases pass now.
- Error lines, the recorded set: 7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory`.
- Skips hold only recorded kinds of reason: "No suitable devices" 36, conditional graph nodes and pause/resume, JAX 10, MathDx 12, NVRTC, Matplotlib, torch, rmm, the one-GPU and peer/mempool gates, and the HIP capability gates. No skip names a shared-memory budget.

### Tiles in debug mode
Same runner with `--warp-debug`, in parallel parts; `test_tile_struct.py` through `run_except.py` without `test_tile_struct_constructor_assign_stack_cpu` (upstream CPU assertion, "For validators").

| part | result |
|---|---|
| `test_tile.py` | 157 OK |
| `test_tile_[a-m]*.py` | 460 OK (skipped=11) |
| `test_tile_[n-r]*.py` | 91 OK (skipped=1) |
| `test_tile_s[!t]*.py` | 130 OK (skipped=1) |
| `test_tile_st[!r]*.py` | 58 OK |
| `test_tile_struct.py`, one case left out | 28 OK |
| `test_tile_[t-z]*.py` | 96 OK |
| **sum** | **1020 run: 1007 pass, 13 skip**, 0 error lines; equal to the check at `5daf7903` |

### Allocation cache off (`WARP_ENABLE_HIP_ALLOC_CACHE=0`)
`test_utils` 115 OK (skipped=3); `test_hash_grid` 46 OK; `test_sparse` 66 OK; `test_deterministic*` 116 OK (skipped=2); `test_hip_alloc_cache` 13 OK (skipped=11); `test_graph` 46 OK (skipped=7); `test_linear_solvers` 53 OK (skipped=2); `test_core_library_binary` 4 OK (skipped=1). 0 error lines. The cache-on side is in the full suite.

### Segmented sort above the grid limit (`03b2533f`)
Session 10's `segsort_many.py` from the wheel: int keys at 1,048,576, 67,108,860, 67,108,861, 67,109,864 and 100,000,000 segments, float keys at 1,048,576, 67,108,861 and 100,000,000: 0 wrong elements in all 8, no error line.

### Gates
- Integrity: `git -C projects/warp-1.18/src status --porcelain` empty after the runs. `jargon.py --port warp-1.18`: clean. `surface.py check warp-1.18`: fully accounted for. The ROCm build is documented in `docs/user_guide/installation.rst` beside the CUDA build.
- CUDA gate: already done at this head ("Porting session 10", section 3), so not repeated.

### Not run
- The two-GPU session: one GPU was pinned. The last gfx950 two-GPU evidence is "Forced p2p check (gfx950), 67342f9f"; `plan.md` asks for the two-GPU session on gfx942 and the wave32 hosts.
- The release wheel, wave32, Windows and NVIDIA.

### Surface
No entry moved.
## Validation 2026-12-23 (linux-gfx1100, validator), be309f82

Requested by jeff Daily (away until 2027-01-04): gate validation of `be309f82c72ee5ee18ff7337397c6ff4f03783bc` (review passed at that head) on wave32. Fleet job `rx7900-20261223-050551-warp118-val-gfx1100-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0` kept: **one** AMD Radeon Pro W7800 48GB (gfx1100, wave32, 45 GiB usable, 64 KiB shared memory per block), PCI `43:00.0`, which is amd-smi GPU 2. `amd-smi process` was empty on every card before the first run, and on this card at the end. No lock (validation), no fork edit or push, no GitHub write. Every GPU run under `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, no `PYTHONPATH`, cwd `/tmp`, through `utils/timeit.sh warp-1.18 test`.

**Verdict: pass, on one GPU.** The wheel built from `be309f82` passes the full default suite, the tile tests in release and debug mode, and the one-GPU form of the two-GPU file list, with 0 failures and no rerun. No known intermittent appeared, `test_texture_sample_rejects_32bit_int` included. **The two-GPU session was not run at this head**, because the pin is one card (below).

### Environment and build
- Job venv `$FLEET_VENV` (Python 3.11.18), ROCm 10.2.0 with `rocm-sdk-devel` already present (`python -m rocm_sdk version` 10.2.0), so no ROCm install was needed. Added `usd-core` 26.11 and `nlopt` 2.11.0, then `numpy==1.26.4`. No torch, no matplotlib.
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.18.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.18/src`, HEAD `be309f82`; `git lfs pull` (72 files) with git-lfs 3.4.1 unpacked in `agent_space` (sha256 checked against its release; apt needs root here); LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`; `protect-fork warp-1.18`.
- Build (`utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 32 --no-rocm-rpath` -> "Warp build succeeded"; 40 warnings, all the known `hipError_t` `nodiscard` set (20 `warp.cu`, 16 `apic.cu`, 4 `cuBQL/builder/cuda.h`).
- Wheel: `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64` -> `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 37,004,630 bytes, sha256 `1d9b2e5839952654cc8ba96e510f12b958c55e89fc2d085dc1ddbc18a2841938` (gfx1100 only: a validation wheel, not the release file). METADATA `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; `warp.so.rocm` = `10.2.0`; RUNPATH `$ORIGIN` only. Installed with `pip install --no-deps --force-reinstall`; installed `warp.so` (`e232f0c9...0c45`) and `warp-clang.so` (`460fe925...cab5`) equal the wheel members. Every run imports it from site-packages. Banner `Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`.

### Results (head `be309f82`, installed wheel, `python -m warp.tests -s autodetect ...`)
| run | result |
|---|---|
| full default suite, `--maxjobs 8` | **Ran 9461 tests in 698.4 s, OK (skipped=145)**; junit 9316 pass, 145 skip, 0 fail, 0 error; 13 error lines |
| `-p "test_tile*.py" --maxjobs 8` | **Ran 1021 in 250.8 s, OK (skipped=17)**, 0 error lines |
| `--warp-debug -p "test_tile*.py" --maxjobs 7`, one `-k warp.tests.tile.<file>.` for each of the 32 files other than `test_tile_struct.py` | **Ran 992 in 402.0 s, OK (skipped=17)**, 0 error lines |
| `test_tile_struct.py`, debug mode, without `test_tile_struct_constructor_assign_stack_cpu` (deferral `warp-cpu-blocks-debug-broadcast-assert`) | **Ran 28, OK** |

- These four ran at the same time on the one card (about 17 GB of VRAM in use when sampled, host load at most 17 when sampled on 32 cores), so the wall times are not comparable with earlier sections.
- Same counts as this host's one-GPU suite at `5daf7903` (session 6: 9461, skipped=145, 13 error lines). Error lines are the expected one-GPU set: 7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory`. No traceback, segfault or error 700.
- Skips, main groups: conditional graph nodes and pause/resume; 28 "No suitable devices"; 12 MathDx; 10 JAX too old; 5 Matplotlib; 4 tile cases over the 64 KiB shared-memory budget; 4 NVRTC; 4 warp-clang ASan; and the gates that need two GPUs, peer access or mempool access. Every reason belongs to a capability, package or platform gate; none is a failure.
- Tile skips, the same in both modes: 12 MathDx, 1 NVRTC, 4 shared-memory budget (66688 x2, 66816, 67584 bytes).
- WMMA: `llvm-objdump -d --mcpu=gfx1100` on the release tile run's code objects shows 16 `v_wmma` in each of two `test_tile_matmul_strides` modules (`_2e88d2e`, `_2ef67ca`), as in 1.17.
- Known intermittents, all passing in the suite: 8 radix bit-range cases, 1885 `*PoolOff*` copies, `test_array_runtime_zero_step_*`, `test_devices_can_access_self_*`, `test_tape_copy_adjoint_stream_cuda_0`, and both `test_texture_sample_rejects_32bit_int_*`.

### The two-GPU file list, on one GPU
One runner per file, `--maxjobs 4`, five files at a time; `test_mempool` and `test_hip_alloc_cache` afterwards with nothing else running. All OK:

| file | result | file | result |
|---|---|---|---|
| test_peer | 4 (skipped=2) | test_unified_memory | 35 (skipped=10) |
| test_mempool | 9 (skipped=2) | test_array_fill_capture | 4 |
| test_multigpu | 5 (skipped=5) | test_capture_mode | 3 |
| test_streams | 31 (skipped=3), 7 error lines | test_utils | 115 (skipped=3) |
| test_graph | 46 (skipped=7) | test_kernel_attributes | 21 (skipped=1) |
| test_ipc | 4 | test_devices | 14 |
| test_sparse | 66 | test_hip_alloc_cache | 13 (skipped=2), 1 error line |
| test_async | 2373 | | |

This repeats coverage already in the full suite; it is **not** the two-GPU session. The `cuda_1`, cross-device and forced-p2p cases have no gfx1100 run at `be309f82`. The latest here is session 6 at `5daf7903`: 13779 tests, the 15 files and forced p2p, all OK. Since then the only library change is `warp/native/sort.cu`, the segmented sort copy-back (`67342f9f`, `03b2533f`); the rest is documentation and a test docstring.

### The delta: segmented sort above 67 million segments
Session 10's `segsort_many.py`, int and float keys, at 1,048,576, 67,108,860, 67,108,861, 67,109,864 and 100,000,000 segments: **0 wrong elements in all 10 rows**, no error line. On gfx1100 Warp's 32-bit sorts end in the primary half ("Segmented sort check (gfx1100), 67342f9f"), so this shows that nothing regressed; the proof of the copy-back fix itself is gfx950's and gfx942's. Session 7's `segsort_gaps.py cuda:0`: 20 of 20.

### Content gates
`jargon.py --port warp-1.18` clean. Documentation: the ROCm install and build are in `docs/user_guide/installation.rst` beside the CUDA build, and the install example names the `v1.18.0-amd0` wheel. Integrity: `git -C projects/warp-1.18/src status --porcelain` empty after the build and at the end; `audit-clean` OK. The CUDA compile gate at this head is recorded in session 10, section 3, so it was not repeated.

### Question for jeff (not blocking)
The plan's gfx1100 row lists the two-GPU session, and this job had one card. Is the `5daf7903` two-GPU evidence enough given the `sort.cu`-only library delta, or should a two-card job on this host run the two-GPU suite at `be309f82`, or at the release wheel, before the review PR?

## Validation 2026-12-23 (linux-gfx942, validator), be309f82

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi300-20261223-050537-warp118-val-gfx942-prompt`, one MI300X (`AMD Instinct MI300X HF`, 192 GiB, `gfx942:sramecc+:xnack-`, SPX/NPS1), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept, amdgpu 6.16.13, `amd-smi process -g 0` empty at the start and end. No lock (validation). Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH`, cwd outside the tree.

**Verdict: completed at `be309f82`, on one GPU.** The full default suite has one failure, the known pool-off copy intermittent (ROCm/rocm-systems#16355), which passes alone 3 of 3. The CPU-only suite, the tile tests in both modes, the allocation-cache-off set and warp-1.17's per-file set all pass. **Not run: the two-GPU session** that `plan.md` lists for gfx942, because the job was pinned to one GPU (question 1 below).

### Environment and build
- Job venv (Python 3.11.18): ROCm 10.2.0 was already there, as links to the image's packages, so nothing was installed; `python -m rocm_sdk version` 10.2.0. `python -m rocm_sdk test`: 15 of 27 fail, all because the linked packages put no console scripts (`hipcc`, `amdclang`, ...) in the venv's `bin`. Added `usd-core` 26.11, `nlopt` 2.11.0, `build`, then `numpy==1.26.4` again.
- Fork clone at `be309f82`, `git lfs pull`, `git lfs fsck` OK, LFS `pre-push` moved aside, `protect-fork` installed, push URL `DISABLED`.
- Build: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 100 --no-rocm-rpath` -> "Warp build succeeded", 40 warning lines, all the known `nodiscard`/`unused-value` kind. `warp.so` sha256 `9ee0f3b9516ae5d7c2b4d27fe67d5b0dacda8ed504f95d19f26358fa1a884ced`, RUNPATH `$ORIGIN`.
- Wheel: `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64` -> `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 37,196,319 bytes, sha256 `0699ceca0789c822c80f7174363961258f432f181cca84c00ad102075f2f0796`: the 709 tracked files under `warp/`, 3 files in `warp/bin`, 20 dist-info files. One gfx942 target, so a development wheel, not a release file. `Requires-Dist: rocm<10.3,>=10.2`.
- **Every test ran from this wheel**: installed in the job venv, or unpacked into a private directory first on `PYTHONPATH` (`warp.so` byte-identical in all).

### Results (one GPU, so `cpu` + `cuda_0`)
| run (`python -m warp.tests -s autodetect ...`) | result |
|---|---|
| full suite, `--maxjobs 16` | Ran 9459 in 485.3 s, FAILED (failures=1, skipped=153), 13 `Warp CUDA error` lines |
| CPU-only suite (`HIP_VISIBLE_DEVICES=`), `--maxjobs 24`, at the same time | Ran 4396 in 91.3 s, **OK (skipped=653)**, 0 error lines |
| tile, `-p "test_tile*.py" --maxjobs 8` | Ran 1021 in 41.4 s, **OK (skipped=17)**, 0 error lines |
| tile, same with `--warp-debug`, without `test_tile_struct_constructor_assign_stack_cpu` ("For validators") | Ran 1020 in 29.5 s, **OK (skipped=17)**, 0 error lines |

- The failure: `TestAsync.test_copy_c2i_d2d_SrcPoolOn_DstPoolOff_NoStream_NoGrad_Graph_AccessDstSrc`, 124928 of 1000000 (12.5 %) wrong in a pool-off destination, no error line before it: the #16355 signature. Alone 3 of 3 OK, and all 2373 `test_async.py` cases pass on their own (table below).
- Error lines, the usual one-GPU set: 7 x 906, 3 x 719, 2 x 1, 1 x 2 (`test_oom_failure`).
- Other intermittents did not appear in the full suite: `test_texture_sample_rejects_32bit_int_*`, the 8 `*bit_range*` cases, zero-step and `can_access_self` cases pass. So do `test_tile_sort_radix_path_cuda_0`, both `test_tile_reduce_struct_texture_field*` and the 41 segmented-sort cases.
- Tile skips, both modes: 12 MathDx, 4 of the 64 KiB budget, 1 NVRTC.

One file at a time, `--maxjobs 6`, all OK; the number in parentheses is skips. Left: `WARP_ENABLE_HIP_ALLOC_CACHE=0`. Right: cache on, warp-1.17's two-GPU file list on this one GPU, `check_p2p()` forced True.

| cache off | result | cache on | result | cache on | result |
|---|---|---|---|---|---|
| test_utils | 115 (3) | test_peer | 4 (2) | test_unified_memory | 35 (10) |
| test_hash_grid | 46 | test_mempool | 9 (2) | test_array_fill_capture | 4 |
| test_sparse | 66 | test_multigpu | 5 (5, needs two GPUs) | test_capture_mode | 3 |
| test_deterministic* | 116 (2) | test_streams | 31 (3) | test_utils | 115 (3) |
| test_hip_alloc_cache | 13 (11) | test_graph | 46 (7) | test_kernel_attributes | 21 (1) |
| test_graph | 46 (7) | test_ipc | 4 | test_devices | 14 |
| test_linear_solvers | 53 (2) | test_sparse | 66 | test_async | 2373 |
| test_core_library_binary | 4 (1) | test_hip_alloc_cache | 13 (2) | | |
| test_apic* | 182 (7) | | | | |

### Void runs: too many test processes on one GPU (validator's mistake)
Two earlier attempts at these smaller runs are not evidence.

1. Two copies of the batch script ran at once and shared log names and kernel caches. The tile errors came from caches deleted mid-run, but there were also wrong results that a deleted cache does not explain: 4 pool-off `test_async` copies (12.4 to 25 %), `test_radix_sort_pairs_float_bit_range_cuda_0` (2 subtests), both known under load, and one **not recorded before**, `TestHipAllocCache.test_no_reuse_across_streams_cuda_0`: 128 of 1052672 elements wrong, off by 2 at most.
   - It passes in the full suite, in the per-file run above and alone 10 of 10.
   - Not reproduced. Ten processes looping the test's body: 0 wrong in 12,281 loops, all from the one process that finished (the others stalled, item 2, and reported nothing). Six processes filling and reading a buffer at a just-freed address: 0 wrong in 76,715 loops. The 1.17.0 release wheel: 0 wrong in 21,830 (3 of 10 finished) and 77,013.
   - Not a missing wait in the test: `array.numpy()` copies on the null stream, which waits for the other streams.
   - Unexplained. The trigger of #16355 (a freed address reused while other processes use the GPU) fits, the amount lost does not (128 elements, not an eighth). No deferral registered on one sighting.
2. The release and debug tile runs side by side (8 workers each): the debug run passed (the row above), the release run **stalled** after about 1000 tests. Two workers spun at 100 % CPU for 9 minutes with GFX activity 0 %. Both had the native stack of "Release-notes check (linux-gfx942, SPX)": `hipModuleLoadDataEx` -> `hsa_executable_freeze` -> `InvalidateCodeCaches` -> `AqlQueue::ExecutePM4` -> `WaitRelaxed`. The driver listed 35 queues when sampled, against 24 hardware slots, and logged "Runlist is getting oversubscribed due to too many queues". The same command alone passes in 44 s.
   - New for deferral `hip-debug-module-load-hang-multi-gpu`: **it also happens with one GPU and default-mode kernels** once the queues are oversubscribed. That answers part of item 3 of that check's "For jeff": a default-mode stall with the same stack.
   - 10 processes of the stream probe also stopped making progress at this head (9 of 10 hit their time limit) and with the 1.17.0 release wheel (7 of 10). No stacks were taken there.

### Gates
Integrity: `git status --porcelain` in the clone empty. `jargon.py --port warp-1.18` clean. ROCm install and build are documented in `docs/user_guide/installation.rst`. `surface.py check` fully accounted for; no entry moved. CUDA compile: done at this head in porting session 10, not repeated. Not run here: the C++ examples.

### For jeff (none blocks this record)
1. The two-GPU session was not run at `be309f82` on gfx942. Is one GPU enough here, or should a job with two GPUs run warp-1.17's 15 files before the release?
2. Release notes: the known issue "many Warp processes running debug-mode kernels on two GPUs" also happens on one GPU with default-mode kernels. Suggested wording: "Many Warp processes sharing an MI300X can hang while loading kernels."

## Lesson for moat-porting: run test suites one at a time on a pinned GPU
Two test pools on one GPU are not two independent runs. On an MI300X, two 8-worker pools passed the 24 hardware queue slots, and one hung in a code-object load. Run a CPU-only suite next to a GPU suite, but GPU suites one after the other. Give a batch script a lock (`flock`), and never edit it while it runs.
## Validation 2026-12-23 (linux-gfx1201, validator), be309f82

Requested by jeff Daily (away until 2027-01-04): validate the reviewed head `be309f82c72ee5ee18ff7337397c6ff4f03783bc` (`release/1.18.0.amd0`) on gfx1201, full run, no carry-forward, warp-1.17's "Validation 2026-12-16 (linux-gfx1201, validator), 01543347" as the model. Fleet job `gfx1201-20261223-050555-warp118-val-gfx1201-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0` kept (one card); no lock (validation). Every test and probe run went through `agent_space/run.sh` ("Phase 3 check (linux-gfx1201), 67342f9f", with `PYTHONPATH` unset so the installed wheel is tested, and `PYTHONFAULTHANDLER=1`): `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, cwd outside the tree, the zombie reaper (it never fired).

**Verdict: pass.** The release wheel built from `be309f82` for gfx1201 passes the full default suite at `--maxjobs 2` on the first run (**Ran 9461, OK (skipped=149)**, only the 13 expected error lines), and the tile files in release and debug mode. No out-of-memory error outside the test that expects one, and no known intermittent appeared.

### Host and environment
- AMD Radeon RX 9070 XT (gfx1201, wave32, 16 GiB), HIP 0 = `e3:00.0` = amd-smi GPU 1. Banner `Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `(16 GiB, gfx1201, mempool enabled)`; `Device.arch` 120.
- Startup check: 30 fresh `hipGetDeviceCount` processes, 30 of 30 `exit 0`, `rc 0 count 1`.
- Job venv (Python 3.11.18): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1201]==10.2.0"`, `pip install usd-core nlopt build py-spy` (usd-core 26.11, nlopt 2.11.0), then `pip install --no-deps --force-reinstall numpy==1.26.4`; `python -m rocm_sdk version` 10.2.0.
- Fork clone at `be309f82`, push URL `DISABLED`, git-lfs 3.4.1 in `agent_space/bin`, `git lfs fsck` OK, `protect-fork warp-1.18`.

### Build and wheel
```
python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1201 -j 24 --no-rocm-rpath
python -m build --wheel -C--build-option=-Plinux-x86_64
python -m pip install --no-deps --force-reinstall dist/warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl
```
"Warp build succeeded", 40 `warning:` lines, all the known `nodiscard` set. Wheel sha256 `4f5a30f40399a153de67fb88964cbfd85119dbada2e05a477153fb5876ff19da` (gfx1201 only: a test wheel, not a release file); METADATA `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; installed `warp/bin/warp.so` RUNPATH `[$ORIGIN]` only. The first build attempt stopped before compiling, on two mistakes of this session: the script lacked a `cd` (`timeit.sh` runs from the repository root), and two processes made the first `rocm_sdk path` call at once, so the second found the devel archive already unpacked and removed.

### Results (installed wheel, HIP 0, `python -m warp.tests -s autodetect ...`)
| run | result |
|---|---|
| `-p "test_tile*.py" --maxjobs 2` (beside the next two rows) | Ran 1021 in 254.4 s, **OK (skipped=17)**, 0 error lines |
| `--warp-debug --maxjobs 2`, the 32 tile files other than `test_tile_struct.py` (`-k warp.tests.tile.<file>.` each) | Ran 992 in 342.7 s, **OK (skipped=17)**, 0 error lines |
| `test_tile_struct.py` in debug mode without `test_tile_struct_constructor_assign_stack_cpu` (`run_except.py`) | **Ran 28, OK**, 0 error lines |
| full suite `--maxjobs 2`, alone on the card | Ran 9461 in 2650.7 s, **OK (skipped=149)** |

- Tile skips, both modes: MathDx 8 + 4, the 64 KiB budget 4 (66688 x2, 66816, 67584 bytes needed), NVRTC 1, as at `67342f9f`. `test_tile_sort_radix_path_cuda_0` and `test_tile_reduce_struct_texture_field{,_single_warp}_cuda_0` pass in both modes. Debug mode leaves out the one upstream CPU case (deferral `warp-cpu-blocks-debug-broadcast-assert`).
- Full suite: the test count, the skip count and the error lines equal the clean `--maxjobs 2` run at `67342f9f`: 7 x 906, 3 x 719, 2 x 1 (invalid argument), 1 x 2 (`alloc_cache_alloc`). `USED_VRAM`, sampled once a second, peaked at 16224 of 16304 MB.
- Known intermittents: none appeared. `test_texture_sample_rejects_32bit_int_*` passed in the suite, and its `cuda_0` case 3 of 3 alone afterwards; the radix-sort bit-range, zero-step and int32 segmented-sort cases passed too.
- The 4 "Insufficient free memory" skips are `test_copy_large_stride_*` and `test_fill_large_cuda_0`, which need 12 GB free. Each alone in one process (`python -m unittest -v warp.tests.<id>`): `cpu_cuda0`, `cuda0_cpu`, `cuda0_cuda0` and `test_fill_large_cuda_0` all **OK**. Through the runner with `--maxjobs 1` the same three copies and the fill skipped, and `cpu_cpu` passed.
- `sort.cu` is the only native file changed since `67342f9f`, so session 10's `segsort_many.py` was run on the wheel: int and float keys at 1,048,576, 67,108,860, 67,108,861, 67,109,864 and 100,000,000 segments, **0 wrong elements in all 10 rows**, no error line. This was not compared with a build before the fix, and whether gfx1201's int sorts reach the copy-back was not checked.

### Not run
- Two-GPU session (the model's 15 files) and the two-GPU full suite: the job is pinned to one card, and the other showed 12.2 GB in use. The latest two-GPU evidence on gfx1201 is at `67342f9f`, accepted by jeff for Phase 3.
- GL interop under GLX (the plan's gfx1201 row): not run here at any 1.18 head; session 6 ran it on gfx1100.

### Host note: VRAM held with no process
`e3:00.0` read 570 MB `USED_VRAM` before the tests, 2110 MB after the tile runs and 2898 MB after the full suite, and stayed there with no process of this container left. `amd-smi process` listed nothing and `/sys/class/kfd/kfd/proc` was empty (a container may not see other containers' processes). `c3:00.0`, which this job never used, read 12254 MB from the start. The cause is not known; single Warp starts and the texture trap test add at most 1 MB each. It resembles the residue the 2026-12-17 check recorded on `c3:00.0`. It failed no test, but it lowers the free memory for the next suite on this card. No reset was tried: other containers may be using the cards.

### Gates and content
- CUDA gate: already recorded at this head (session 10, "CUDA compile check (mi355), `078091a5` -> `be309f82`"), not repeated.
- `jargon.py --port warp-1.18` clean; `audit-commits` names none of the 19 first-parent commits; `surface.py check` fully accounted for. The ROCm build is documented in `docs/user_guide/installation.rst`.
- Integrity: `git -C projects/warp-1.18/src status --porcelain --untracked-files=no` empty at `be309f82`; no fork edit, nothing pushed to the fork.

### For jeff
1. Is the one-GPU validation enough for this platform at `be309f82`, or do you want a two-GPU session here too (the plan's row for linux-gfx1201 names one, and GL interop under GLX)? The platform is recorded `completed` on the full one-GPU suite, which is what this job was dispatched for. A two-GPU run needs a `0,1` pin and `c3:00.0` freed.
2. Host upkeep: `c3:00.0` holds 12.2 GB and `e3:00.0` 2.9 GB with no process visible from this container. Check for holders from the host before the next gfx1201 job.

## Evidence session (linux-gfx1250, evidence only): be309f82, default and strict mode

2026-12-23, requested by jeff Daily under "Ruling: Q1 (gfx1250 hold)". Fleet job `mi450-20261223-060720-warp118-gfx1250-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0`.

**Result: NOT RUN. The GPU was in use by a process outside this container, so the session stopped at the pre-check, as the request says to. There is no gfx1250 evidence for `be309f82` yet, in either mode; the evidence Q1 asks for is still owed.** This says nothing about the port. Nothing was cloned, installed in the venv, built or run on the GPU. No lock, no platform state change, no fork push, nothing filed. No `notes-evidence-gfx1250-scripts.md` was written, because no script was run.

### What the pre-check found (14:12-14:13 UTC)
- `sudo fuser -v /dev/kfd` printed nothing (rc 1), but it cannot answer the question here: the container has its own PID namespace, so `fuser` sees only this container's processes. (`fuser` was missing; `psmisc` was installed in the container with apt.)
- `/sys/class/kfd/kfd/proc`, which lists the host's KFD processes, showed activity on the host's only GPU (KFD gpu_id 56179, gfx_target_version 120500). No process of this job had opened the GPU for compute work. Seen one after another: 3088344 (listed only, not inspected), then 3089966 (2 compute queues, 1,815,875,584 bytes of VRAM), 3091552 (2 queues, 878,071,808), 3091886 (2 queues, 1,815,875,584) and 3093692 (2 queues, 775,917,568).
- 12 samples 5 s apart, 14:12:27 to 14:13:22: a process with queues in 3 of them, and none in the last 6. `gpu_busy_percent` was 100 in one of the 3 and 75-77 in all the others, including those with no queue listed. `mem_info_vram_used` was 177,008,640 bytes with no queue-holding process. The pattern looks like a program or test loop starting short GPU processes; the owner and the program were not identified, since those PIDs are not visible from here.
- One more entry, 200042 (since 07:03:57 UTC), stayed throughout with 0 queues and 0 bytes of VRAM on this GPU.
- The GPU was not watched further to wait for a gap. A gap between those short processes would not have made it idle, and sharing it would have made failures, stalls and timings impossible to attribute.

### The pre-check to use next time
```
for p in /sys/class/kfd/kfd/proc/*; do echo "$(basename $p) queues=$(ls $p/queues | wc -l) vram=$(cat $p/vram_* | tr '\n' ' ')"; done
```
Run it several times over a minute, before each GPU step, beside `fuser`. warp-1.17's gfx1250 session recorded only the `fuser` check for foreign holders; whether that session was also in a separate PID namespace is not recorded, so nothing is concluded about its results.

### Still to do (all of the session)
Fork clone at `be309f82`, ROCm 10.2 venv, build for `gfx1250,gfx1250-strict`, banner and device checks, the full suites and the items alone in both modes, `segsort_many.py` to 100,000,000 segments, and the per-test comparison with 1.17's gfx1250 results and the four Linux validations at `be309f82`.

### Question for jeff
The GPU was busy with work from outside this container. Whose is it, and when is the GPU free, so that this job can be dispatched again? If the host cannot be freed, does the 1.18 Linux wheel wait for this run, or ship `gfx1250` and `gfx1250-strict` without it?

## Heartbeat 2026-12-23 (primary)

- Two-GPU sessions at be309f82 still running (mi300, rx7900).
- gfx1250: the MI450 host still has two host-wide GPU users (`/sys/class/kfd/kfd/proc`) and 75% busy; the evidence session is not re-dispatched yet.
- Slurm login node still in maintenance; V100 segsort parity still pending.
- Laptop: still in use by another session (catboost-1.2 Windows release build); Windows validation at be309f82 waits for it.
## Two-GPU session (linux-gfx942), be309f82

2026-12-23, requested by jeff Daily (away until 2027-01-04). It answers question 1 of "Validation 2026-12-23 (linux-gfx942, validator), be309f82". Fleet job `mi300-20261223-060624-warp118-val2gpu-prompt`, two MI300X (`AMD Instinct MI300X HF`, 192 GiB, `gfx942:sramecc+:xnack-`, SPX/NPS1), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept, `amd-smi process -g 0 1` empty at the start and end. No lock, no platform state change, no fork edit or push.

**Verdict: no regression found; the `completed` record at `be309f82` stands, now with two-GPU evidence.** The 15-file session with p2p forced and the two-GPU debug tile suite pass with 0 failures. The two-GPU full suite ran twice and was not clean either time: 7 tests failed in the first run and 2 others in the second. All 9 are on the plan's known-intermittent list, none failed in both runs, and each passes alone 3 of 3.

### Environment and build
- Job venv (Python 3.11): ROCm 10.2.0 was already there (`python -m rocm_sdk version`), so it was not installed again. Added usd-core 26.11, nlopt 2.11.0, `build` and py-spy, then numpy 1.26.4 again.
- Fork clone detached at `be309f82c72ee5ee18ff7337397c6ff4f03783bc` (the tip of `release/1.18.0.amd0`), `git lfs pull`, `git lfs fsck` OK, `protect-fork` installed, push URL `DISABLED`.
- `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath` -> "Warp build succeeded", 40 warning lines (the known `nodiscard` kind). `warp.so` sha256 `e9c34262877d3aceb2baa2297355cff357a44ca79e793831d857820bcccf5083`.
- `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64` -> `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 37,196,304 bytes, sha256 `5b1dcaed830fd682e123ca0899febacdf89457d2677b9c82df26a40b509f714c` (one target, a development wheel). Installed in the job venv without dependencies; its `warp.so` equals the build's. **Every test ran from this installed wheel.**
- Banner: both GPUs, mempool enabled, `CUDA peer access: Supported fully (all-directional)`. `check_p2p()` returns False on this host although peer access works, hence the override.
- Every GPU run: `ulimit -c 0`, `timeout -k 30`, a fresh `WARP_CACHE_PATH`, cwd outside the tree, `HSA_ENABLE_SDMA` unset, one run at a time (`flock`).

### Two-GPU files, p2p forced
`python -m warp.tests -s autodetect -p <file>.py --maxjobs 6`, one file per process, with a `sitecustomize.py` on `PYTHONPATH` that sets `warp._src.utils.check_p2p = lambda: True` (1.17's method; it reaches the worker processes too).

| file | result | `cuda_1` ok | error lines |
|---|---|---|---|
| test_peer | 5, OK (skipped=1) | 1 | 0 |
| test_mempool | 12, OK (skipped=2) | 3 | 0 |
| test_multigpu | 5, OK | (multi-device) | 0 |
| test_streams | 56, OK (skipped=4) | 24 | 15 (14 x 906, 1 x 900) |
| test_graph | 78, OK (skipped=12) | 26 | 0 |
| test_ipc | 8, OK | 4 | 0 |
| test_sparse | 103, OK (skipped=1) | 36 | 0 |
| test_async | 6317, OK (skipped=2784), 210.0 s | (cross-device) | 0 |
| test_hip_alloc_cache | 24, OK (skipped=2) | 10 | 2 (out of memory, `test_oom_failure`) |
| test_unified_memory | 54, OK (skipped=10) | 17 | 0 |
| test_array_fill_capture | 8, OK | 4 | 0 |
| test_capture_mode | 6, OK | 3 | 0 |
| test_utils | 169, OK (skipped=6) | 51 | 0 |
| test_kernel_attributes | 39, OK (skipped=2) | 17 | 0 |
| test_devices | 20, OK | 6 | 0 |

**6904 tests, 0 failures, 2824 skipped.** Against warp-1.17's session on gfx942 (6867 tests): the same skip count in every file; the 37 more tests are 1.18's in `test_sparse` (97 -> 103) and `test_utils` (138 -> 169). There is no "Peer-to-Peer transfers not supported" skip, so the override took. 2791 skips are "HIP cannot revoke memory pool peer access"; the rest are the recorded capability gates.

### Suites on both GPUs
| run | result |
|---|---|
| full suite, run 1: `python -m warp.tests -s autodetect --maxjobs 16` | Ran 13767 in 669.4 s, **FAILED (failures=7, skipped=206)**, 27 error lines |
| full suite, run 2: the same command | Ran 13767 in 680.9 s, **FAILED (failures=3, skipped=206)** (2 tests, one with 2 failing subtests), 27 error lines |
| debug tiles: `GPU_MAX_HW_QUEUES=1 python suite.py -s autodetect --warp-debug -p "test_tile*.py" --maxjobs 8` | Ran 1481 in 339.8 s, **OK (skipped=33)**, 0 error lines |

- Run 2 was added because run 1 had more copy failures than recent runs. p2p was not forced in either, as in 1.17's. Both runs hold the same 13767 test ids, and only the tests in the next table differ in status.
- Error lines, each full suite: 14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900, the usual two-GPU set.
- `suite.py` is the script in "Release-notes check (linux-gfx942), 67342f9f"; it leaves out `test_tile_struct_constructor_assign_stack_cpu`. The debug run did not hang and equals the two `GPU_MAX_HW_QUEUES=1` runs at `67342f9f` (1481, skipped=33, 340 and 342 s). Skips: 24 MathDx, 8 of the 64 KiB budget, 1 NVRTC. The hang reproducer was not run, as instructed.
- The kernel logged "Runlist is getting oversubscribed due to too many queues" once per GPU for each full suite, and not during the debug run.
- The log goes silent for two to three minutes near the end of the full suite. That is `test_large_launch_very_large_kernel_cuda_*` (up to 280 s each), seen in a Python stack, not a stall.

### The failures, each rerun alone 3 times (`python -m unittest -v <id>`, both GPUs visible)
| run | test | wrong | alone |
|---|---|---|---|
| 1 | `TestAsync.test_copy_f2s_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_Graph_AccessBoth` | 124928 of 1000000 | 3 of 3 OK |
| 1 | `TestAsync.test_copy_fi2f_d2d_SrcPoolOff_DstPoolOff_Stream0_NoGrad_NoGraph_AccessSrcDst` | 124928 of 1000000 | 3 of 3 OK |
| 1 | `TestAsync.test_copy_fi2s_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_Graph_AccessNone` | 124928 of 1000000 | 3 of 3 OK |
| 1 | `TestAsync.test_copy_i2s_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_NoGraph_AccessDstSrc` | 125184 of 1000000 | 3 of 3 OK |
| 1 | `TestAsync.test_copy_s2c_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_NoGraph_AccessSrcDst` | 124928 of 1000000 | 3 of 3 OK |
| 1 | `TestAsync.test_copy_s2c_d2d_SrcPoolOn_DstPoolOff_Stream0_NoGrad_NoGraph_AccessBoth` | 124992 of 1000000 | 3 of 3 OK |
| 1 | `TestDevices.test_devices_can_access_self_cuda_1` | `can_access` False, mempool access enabled True | 3 of 3 OK |
| 2 | `TestAsync.test_copy_i2f_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_Graph_AccessNone` | 124928 of 1000000 | 3 of 3 OK |
| 2 | `TestUtils.test_radix_sort_pairs_bit_range_to_key_width_cuda_0` (int64 keys, 1048576 pairs) | sorted values: 1006997 at `begin_bit` 32, 192 at `begin_bit` 63 | 3 of 3 OK |

- **The 7 copies** have the ROCm/rocm-systems#16355 signature: about an eighth of the elements wrong with a pool-off destination. All 6317 `test_async` cases pass in the file run above. Six in one run is one more than warp-1.14's gfx942 validation, which had five; other recorded two-GPU suites had 3 (1.16) and 1 (1.17). There was no 1.17 control beside these runs, so they do not show whether the rate changed.
- In the `i2s` case the zeros are in the *source* readback. It fits the same defect: `d2d` uses `cuda:0` on both sides, so the pool is off for both, and `src.numpy()` first copies an indexed array into a new temporary, which is then a pool-off allocation. This is read from the code (`copy_template`, `indexedarray.numpy`), not traced.
- `can_access_self_cuda_1` was seen twice in 1.17's gfx942 rounds, and the radix case in this line's session 1 (uint64 keys then). The cause of neither is known.
- The fork's change since `67342f9f` is 6 lines of the segmented sort in `sort.cu`, one line of `test_texture.py` and two documentation files. It does not touch the copies, the allocator, peer access or the radix sort.

### Gates
Modified tracked files in the clone: none. `jargon.py --port warp-1.18`: clean. `surface.py check warp-1.18`: fully accounted for; no entry moved. The CUDA compile was done at this head in porting session 10. Not repeated here: the CPU-only suite, the allocation-cache-off set, and the default-mode tile command on its own (the full suites include those tests).

### For jeff (none blocks the record)
1. Question 1 of the one-GPU validation is answered: the two-GPU session ran, and it changes nothing in the platform record.
2. Do you want a failure-rate comparison of the #16355 copies, 1.17.0 wheel against 1.18 on one MI300X host, before the release? These runs cannot tell a higher rate from chance.
## Two-GPU session (linux-gfx1100), be309f82

2026-12-23, requested by jeff Daily (away until 2027-01-04). This answers the open validator question "is one GPU enough at `be309f82`, or should the two-GPU session run" for gfx1100 by running it. Fleet job `rx7900-20261223-060629-warp118-val2gpu-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept: two AMD Radeon Pro W7800 48GB (gfx1100, wave32, 45 GiB usable), HIP 0 = `43:00.0`, HIP 1 = `46:00.0` (amd-smi GPUs 2 and 3); banner `CUDA peer access: Supported fully (all-directional)`. `amd-smi process` empty on every card before the runs, and on both of ours at the end. No lock, no platform state change (linux-gfx1100 stays `completed`), no fork edit or push, no GitHub write. Every GPU run under `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, no `PYTHONPATH`, cwd `/tmp`; the planned runs through `utils/timeit.sh warp-1.18 test`.

**Verdict: no library regression with two GPUs at `be309f82`.** The 15 files, forced p2p and the debug-mode tile files all pass on the first run. The full default suite has **one failure**, `TestDevices.test_devices_can_access_self_cuda_1`; it passes alone 3 of 3. Its cause is found: **the port's own test `TestHipAllocCache.test_peer_access` leaves device state behind**, so the failure depends on which tests share a worker (below). It is a defect in a test we ship, not in the library.

### Environment and build
- Job venv `$FLEET_VENV` (Python 3.11.18), ROCm 10.2.0 with `rocm-sdk-devel` already present (`python -m rocm_sdk version` 10.2.0), so no ROCm install. Added `usd-core==26.11`, `nlopt==2.11.0`, then `numpy==1.26.4`.
- Clone at `be309f82c72ee5ee18ff7337397c6ff4f03783bc`, push URL `DISABLED`, LFS objects pulled (72 files, `git lfs fsck` OK, git-lfs 3.4.1 with its release sha256 checked), LFS `pre-push` moved to `pre-push.lfs-original`, `protect-fork warp-1.18`.
```
python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 32 --no-rocm-rpath
python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64
python -m pip install --no-deps --force-reinstall dist/warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl
```
- "Warp build succeeded", 40 `warning:` lines. Wheel 37,219,130 bytes, sha256 `238d7e039b4e1e0442707c96024b77b9543ac4ce3503a067d1afba4d4871875b` (gfx1100 only: a test wheel, not a release file). Installed `warp.so` (`8092f221...9992`) and `warp-clang.so` (`460fe925...cab5`) equal the wheel members; RUNPATH `$ORIGIN` only. Every run imports it from site-packages.

### Results
| run | result |
|---|---|
| full default suite, both GPUs, alone: `python -m warp.tests -s autodetect --maxjobs 8` | **Ran 13779 in 889.4 s, FAILED (failures=1, skipped=198)**, 27 error lines (14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900); cases `cpu` 3031, `cuda_0` 3265, `cuda_1` 3128, other 4355 |
| 15 files, one runner per file | **4120 tests, 0 failures** (table below) |
| forced p2p: `python p2p_forced.py warp.tests.cuda.test_multigpu warp.tests.cuda.test_streams warp.tests.cuda.test_unified_memory warp.tests.test_graph warp.tests.cuda.test_async` | **Ran 6510 in 116.6 s, OK (skipped=2810)**, 15 error lines (14 x 906, 1 x 900) |
| debug tiles, both GPUs: `GPU_MAX_HW_QUEUES=1 python -m warp.tests -s autodetect --warp-debug --maxjobs 7 -p "test_tile*.py"` plus one `-k warp.tests.tile.<file>.` for each of the 32 files other than `test_tile_struct.py` | **Ran 1436 in 372.3 s, OK (skipped=33)**, 0 error lines, no hang |
| `GPU_MAX_HW_QUEUES=1 python run_except.py debug warp.tests.tile.test_tile_struct test_tile_struct_constructor_assign_stack_cpu`, beside the row above | **Ran 45 in 34.4 s, OK** |

- The full suite's test, skip, per-device and error-line counts equal session 6's two-GPU suite at `5daf7903`; the one failure is the difference. The forced p2p counts equal session 6's.
- `check_p2p()` returns False here (IOMMU entries in sysfs), hence the forced run. In it `test_multigpu_pingpong`, `test_multigpu_pingpong_streams` and `test_graph_launch_array_access_mode_checked_peer_access_cuda_capture` run and pass; 2790 of the skips are the mempool access revocation gate.
- Debug tile skips: 24 MathDx, 8 of the 64 KiB budget, 1 NVRTC. The left-out case is the upstream CPU assertion (deferral `warp-cpu-blocks-debug-broadcast-assert`). The hang reproducer without `GPU_MAX_HW_QUEUES=1` was not run, as instructed.
- Other known intermittents did not appear in the full suite.

The 15 files (`python -m warp.tests -s autodetect -p <file>.py`). Thirteen ran with `--maxjobs 2`, side by side with each other and with the forced p2p run, at most 8 workers in total; `test_mempool` and `test_hip_alloc_cache` ran afterwards, each alone, with `--maxjobs 8`:

| file | result | `cuda_1` ok | file | result | `cuda_1` ok |
|---|---|---|---|---|---|
| test_peer | 5 OK (skipped=1) | 1 | test_hip_alloc_cache | 24 OK (skipped=2), 2 error lines (OOM test) | 10 |
| test_mempool | 12 OK (skipped=2) | 3 | test_unified_memory | 54 OK (skipped=12) | 16 |
| test_multigpu | 5 OK (skipped=2) | multi-device | test_array_fill_capture | 8 OK | 4 |
| test_streams | 56 OK (skipped=4), 15 error lines | 24 | test_capture_mode | 6 OK | 3 |
| test_graph | 78 OK (skipped=13) | 26 | test_utils | 169 OK (skipped=6) | 51 |
| test_ipc | 8 OK | 4 | test_kernel_attributes | 39 OK (skipped=2) | 17 |
| test_sparse | 103 OK (skipped=1) | 36 | test_devices | 20 OK | 6 |
| test_async | 3533 OK | cross-device | | | |

Every file has session 6's test, skip and `cuda_1` counts.

### The failure: `test_devices_can_access_self_cuda_1`
`test_devices.py:66`, `assertEqual(device.can_access(warp_device), wp.is_mempool_access_enabled(warp_device, device))`: `AssertionError: False != True`. Alone (`python -m unittest -v warp.tests.test_devices.TestDevices.test_devices_can_access_self_cuda_1`): 3 of 3 OK. First sighting on gfx1100.

- **Mechanism.** With the HIP allocation cache on (the default), `Device.can_access()` follows peer access (`_is_mempool_allocator_access_enabled`, `context.py:9807`), while this upstream test compares it with mempool access. `test_peer_access` (`warp/tests/cuda/test_hip_alloc_cache.py:384`, ours) enables mempool access from `cuda:1` to `cuda:0`, which also enables peer access, and its `finally` puts back peer access only. HIP cannot revoke mempool access, so the process is left with peer off and mempool on. Any later `test_devices_can_access_self_cuda_1` in that worker fails.
- **Proof.** `python -m unittest -v warp.tests.cuda.test_hip_alloc_cache.TestHipAllocCache.test_peer_access warp.tests.test_devices.TestDevices.test_devices_can_access_self_cuda_1` fails 2 of 2; the whole `test_hip_alloc_cache` module before it fails too. After `test_peer`, `test_mempool`, `test_async`, `test_unified_memory`, `test_multigpu`, `test_graph` or `test_ipc` it passes (once each). Setting the state by hand gives the same: mempool on, OK; then peer off, FAIL; peer on again, OK.
- **Candidate fix, tried in a scratch copy only:** in the `finally`, restore peer access to `was_peer_enabled or wp.is_mempool_access_enabled(target_device, peer_device)`. The failing pair then passes (one run; the same harness with the shipped cleanup fails). Not committed: a fork change moves `head_sha`, and this job makes no fork push.
- gfx942 has the same signature: twice in warp-1.17, and in run 1 of "Two-GPU session (linux-gfx942), be309f82", which lists the cause as unknown. This cause fits those sightings, but it was not checked there.

### Void first attempt (validator's mistake)
The full suite was first started as six pattern parts side by side, 24 workers in all, each worker using both cards. All six logs stopped within 2 s of each other after about two minutes and stayed silent for about 8 minutes, with every worker at 100 % CPU and 115 and 127 queues on the two cards. They had started moving again when the runs were stopped, so it was a long stall, not a proven deadlock. No native stack: ptrace is not permitted in this container. Too many queues is the likely cause, not a proven one. It was not gfx942's silent `test_large_launch_very_large_kernel`: that test had not started, and it takes 5.5 s per card here. Nothing from this attempt is counted above. Two cases had printed ERROR, `test_fem.example_diffusion_3d_cuda_0` and `test_fem.example_adaptive_grid_cuda_0`; the run was stopped before the runner printed why. Both pass in the full suite (5.5 and 9.5 s) and on their own, 3 of 3. One pool of 8 workers then ran the whole suite in 15 minutes.

### Gates
Integrity: `git -C projects/warp-1.18/src status --porcelain` empty at the end, `audit-clean` OK. `jargon.py --port warp-1.18` clean. The CUDA gate is recorded at this head (session 10), not repeated. No surface entry moved.

### For jeff (none blocks this record)
1. Fix `test_peer_access`'s cleanup in this line before the review PR, or carry it to the next line? It is test-only, but it ships in the wheel, and it can fail the two-GPU suite of anyone running it with the cache on. Fixing it now moves the head past `be309f82`, so the review and the platform records need the delta handled. No deferral was registered, because deferring it is your ruling.
2. The question of the one-GPU gfx1100 validation is answered by this session. gfx942's is answered by "Two-GPU session (linux-gfx942), be309f82". gfx1201's section asks the same question, and these notes hold no two-GPU run there at `be309f82`.

## Porting session 11 (2026-12-23, linux-gfx1100 2x W7800, porter): test_peer_access leaks device state

Requested by jeff Daily (away until 2027-01-04). Fleet job `rx7900-20261223-065149-warp118-porter11-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept. Lock taken with `set-state warp-1.18 linux-gfx1100 porting`. Fixes the test defect found in "Two-GPU session (linux-gfx1100), be309f82". Fork: `be309f82..e52e8c16`, one commit, `warp/tests/cuda/test_hip_alloc_cache.py` +3/-0. No library, build or documentation file changed.

### Environment
Job venv (Python 3.11.18), ROCm 10.2.0 already present; added usd-core 26.11, nlopt 2.11.0, build, ruff 0.15.20, then numpy 1.26.4 again. Fresh clone, `git lfs pull` (git-lfs 3.4.1), `git lfs fsck` OK, `protect-fork`. Built at `be309f82` with `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 32 --no-rocm-rpath`: "Warp build succeeded", 40 warning lines. Tests ran from the **source tree** on `PYTHONPATH`, not from a wheel, each run with `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, cwd `/tmp`, one run at a time.

### The change
After its two-device check, `test_peer_access` calls upstream's `run_test_in_subprocess(test)` and returns in the parent; the body, with every assertion, runs in the child. The skip stays in the parent, so a one-GPU run still reports a skip.

The candidate in the two-GPU session (leave peer access on when pool access is on) was not used: it makes the two flags agree, but leaves both on for the rest of the process. HIP cannot revoke pool access, so only a separate process leaks nothing.

### Proof
| run | before (`be309f82`) | after |
|---|---|---|
| `python -m unittest -v <test_peer_access> <test_devices_can_access_self_cuda_1>`, one process | **fails 3 of 3**, `AssertionError: False != True` | **passes 5 of 5** |
| `python -m unittest warp.tests.cuda.test_hip_alloc_cache warp.tests.test_devices`, one process | not rerun here | 44, OK (skipped=2) |

- The child does the work: with its output shown it reports `Ran 1 test ... OK`, and afterwards the parent has pool access False and peer access False. With `set_mempool_access_enabled` made a no-op in the child only, the child fails its first assertion and the parent reports the failure.
- The 15 two-GPU files, `python -m warp.tests -s autodetect -p <file>.py --maxjobs 8`, one after another: **4120 tests, 0 failures**, the same test and skip counts per file as "Two-GPU session (linux-gfx1100), be309f82".

| file | result | file | result |
|---|---|---|---|
| test_hip_alloc_cache | 24 OK (skipped=2), 2 error lines (OOM test) | test_unified_memory | 54 OK (skipped=12) |
| test_devices | 20 OK | test_array_fill_capture | 8 OK |
| test_peer | 5 OK (skipped=1) | test_capture_mode | 6 OK |
| test_mempool | 12 OK (skipped=2) | test_utils | 169 OK (skipped=6) |
| test_multigpu | 5 OK (skipped=2) | test_kernel_attributes | 39 OK (skipped=2) |
| test_streams | 56 OK (skipped=4), 15 error lines | test_async | 3533 OK (185 s) |
| test_graph | 78 OK (skipped=13) | test_ipc | 8 OK |
| test_sparse | 103 OK (skipped=1) | | |

Not run: the full suite, forced p2p, debug mode, a wheel, and gfx942 (which showed the same failure).

### For the reviewer
- **Running the file as a script now fails this one case on two GPUs.** `python warp/tests/cuda/test_hip_alloc_cache.py` gives the test the id `__main__.TestHipAllocCache.test_peer_access`, which the child cannot import (`module '__main__' has no attribute 'TestHipAllocCache'`); the other cases are unaffected. This is a limit of upstream's helper: `python warp/tests/test_map.py` fails two `TestMapDebug` cases the same way. `python -m unittest` and `python -m warp.tests` work. Not worked around, to keep the change small.
- The runner sets `--warp-debug` and `-s autodetect` in its own process, not in the environment, so the child runs in the default mode. In a debug run this one test therefore checks release-mode kernels (read from `unittest_parallel.py`, not run).

### Gates
- `ruff check` and `ruff format --check` on the file: clean. `jargon.py --port warp-1.18`: clean. `audit-commits` does not name `e52e8c16`. `surface.py check warp-1.18`: fully accounted for. Fork `git status --porcelain`: empty.
- **No nvcc check: the delta is Python test code only**, so nothing nvcc compiles changed. The compile at `be309f82` (session 10) still describes the native sources.
- `classify warp-1.18 be309f82 e52e8c16` reports `class=mixed arch_independent=False inert=False` ("token count differs"), so the tooling does **not** offer a `source-class` carry-forward. `binary-equiv` would need a build comparison and `--host-checked`. No carry-forward was recorded for any platform, gfx1100 included.

### Stage and what is next
`delta-ported`, lock released. Next: review of `be309f82..e52e8c16`. The four Linux platforms are recorded at `be309f82`, so they need a rerun or a carry-forward after the review; Windows has not run at any head.

### Question for jeff
Is a build comparison (`binary-equiv --host-checked`) enough to carry the four Linux platforms to `e52e8c16`, or do you want them rerun? The delta is three lines in one test file. This is not decided here.
## Copy-failure rate, 1.17.0 vs 1.18 (linux-gfx942)

2026-12-23, evidence session requested on behalf of jeff Daily (away until 2027-01-04). It answers question 2 of "Two-GPU session (linux-gfx942), be309f82": did the rate of the pool-off copy intermittent (ROCm/rocm-systems#16355) go up from 1.17 to 1.18? Fleet job `mi300-20261223-065201-warp118-copyrate-gfx942-prompt`, two MI300X (`AMD Instinct MI300X HF`, 192 GiB, `gfx942:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=2,3` kept, amdgpu 6.16.13. No lock, no platform state change, no fork edit or push.

**Answer: no sign of an increase, but the sample is small.** In three alternating two-GPU full suites per version, 1.17.0 had 4 copy failures (1, 3, 0) and 1.18 had 2 (1, 0, 1). The released 1.17.0 source shows the defect at a similar level on the same GPUs. The counts are too small to rule out a moderate change either way. The copy tests alone never failed in 10 runs of either version, so they give no narrower rate.

### Environment and build
- Job venv (Python 3.11.18): ROCm 10.2.0 was already there, as links to the image's packages (`python -m rocm_sdk version`), so it was not installed again. Added usd-core 26.11 and nlopt 2.11.0, then numpy 1.26.4 again.
- One clone of the fork with two detached trees, push URL `DISABLED`: `v1.17.0-amd0` (`015433477f221ca798ea0d8608a981a6c0f31249`) and `be309f82c72ee5ee18ff7337397c6ff4f03783bc`. `git lfs pull`, `git lfs fsck` OK in both. No modified tracked files after the builds.
- Same commands for both trees: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath`, then `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64`. Both built, 40 warning lines each. These are one-target development wheels, not the released files.

| wheel | bytes | wheel sha256 | `warp.so` sha256 |
|---|---|---|---|
| `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` | 36,904,628 | `7b939a8816edda5b232efccb409aef92b318a301f2765aaf6a58539318ba1422` | `e229d719fe51e08110041a6a64f1a191af5f827ef51acdd55fbd6286d68654be` |
| `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` | 37,196,359 | `05671afacfce1042ae1e9b5c65aa9a90c9ea77bb1b2c28cf64022fd006b7c35e` | `cd552f3f70b8796021e160b1670fb8af9c779b23768993c84b5c0116aa637267` |

- Each wheel was unpacked with `pip install --no-deps --target` into its own directory, put first on `PYTHONPATH` for its runs. The `warp.so` there equals the build's, and `warp.__file__` and the banner were checked for both.
- Every run: `ulimit -c 0`, `timeout -k 30`, a fresh `WARP_CACHE_PATH`, cwd outside the trees, `HSA_ENABLE_SDMA` unset, one run at a time. p2p was not forced, as in the earlier full suites. The other six GPUs of the host had no processes when checked during the series.

### Two-GPU full default suite, 3 runs per version, alternating
`python -m warp.tests -s autodetect --maxjobs 16 --junit-report-xml <file>` (the earlier section's command plus the report file), in the order of the table. "Subtests" counts the runner's failure entries.

| run | version | tests, time | result | #16355 copy failures | other failing tests (subtests) |
|---|---|---|---|---|---|
| 1 | 1.17.0 | 12802, 686.7 s | FAILED (failures=2, skipped=193) | **1** | 1 (1) |
| 2 | 1.18 | 13767, 652.5 s | FAILED (failures=1, skipped=206) | **1** | 0 |
| 3 | 1.17.0 | 12802, 575.1 s | FAILED (failures=12, skipped=193) | **3** | 2 (9) |
| 4 | 1.18 | 13767, 739.7 s | OK (skipped=206) | **0** | 0 |
| 5 | 1.17.0 | 12802, 563.2 s | FAILED (failures=8, skipped=193) | **0** | 4 (8) |
| 6 | 1.18 | 13767, 581.5 s | FAILED (failures=1, skipped=206) | **1** | 0 |
| total | 1.17.0 | | | **4** in 3 runs | 7 (18) |
| total | 1.18 | | | **2** in 3 runs | 0 |

- `test_async.py` is identical in the two versions, and each run executed the same 2813 pool-off copy cases, so the counts compare directly. Every run had 27 `Warp CUDA error` lines, the usual two-GPU number, and no crashed test process or timeout.
- Counted as #16355: a `TestAsync.test_copy_*` case with a pool-off side whose readback has mismatched elements. All 6 are `d2d` with a pool-off destination and lost an eighth or a quarter of the array.

| run | version | copy case (`TestAsync.test_copy_...`) | wrong of 1000000 |
|---|---|---|---|
| 1 | 1.17.0 | `s2f_d2d_SrcPoolOn_DstPoolOff_NoStream_NoGrad_NoGraph_AccessSrcDst` | 250112 |
| 2 | 1.18 | `s2c_d2d_SrcPoolOff_DstPoolOff_NoStream_NoGrad_NoGraph_AccessNone` | 124992 |
| 3 | 1.17.0 | `fi2s_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_Graph_AccessNone` | 125184 |
| 3 | 1.17.0 | `fi2s_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_Graph_AccessNone` | 124928 |
| 3 | 1.17.0 | `i2c_d2d_SrcPoolOn_DstPoolOff_Stream0_NoGrad_NoGraph_AccessSrcDst` | 124928 |
| 6 | 1.18 | `s2f_d2d_SrcPoolOff_DstPoolOff_Stream0_NoGrad_NoGraph_AccessNone` | 124928 |

Other failures, all with 1.17.0:

| run | test | wrong |
|---|---|---|
| 1, 5 | `TestDevices.test_devices_can_access_self_cuda_1` | `False != True`, the known test-order case ("Two-GPU session (linux-gfx1100), be309f82") |
| 3 | `TestUtils.test_radix_sort_pairs_bit_range_to_key_width_cuda_1`, 2 subtests | 841807 and 599172 of 1048576 |
| 3 | `TestUtils.test_radix_sort_pairs_float_bit_range_cuda_1`, 7 subtests | 2042552, 52 and five times 64 of 2097155 |
| 5 | `TestUtils.test_radix_sort_pairs_float_bit_range_cuda_0`, 5 subtests | 1038353, 1044511 and three times 204 of 1048576 |
| 5 | `TestUtils.test_radix_sort_pairs_graph_capture_multi_stream_cuda_0` | 97953 of 100000 |
| 5 | `TestUtils.test_segmented_sort_pairs_large_segments_cuda_0` | 204 of 270662 |

- The bit-range cases are the known radix-sort intermittent. The last two tests are not named in the warp-1.14 to warp-1.18 notes as failing before; they failed in the same run as a bit-range case. The cause was not investigated. 1.18 had no sort failure here, but it did have one in the earlier two-GPU session, so three clean runs do not show that 1.18 fixed it.

### Single files alone, 10 runs per version, alternating
`python -m warp.tests -s autodetect -p <file>.py --maxjobs 16 --junit-report-xml <file>`: `test_async` and the two other files with a failure above.

| file | 1.17.0, failing runs | 1.18, failing runs | tests per run (1.17.0 / 1.18) |
|---|---|---|---|
| test_async | **0 of 10** | **0 of 10** | 3533 / 3533, 2813 of them pool-off copies |
| test_utils | 0 of 10 | 0 of 10 | 138 / 169 (6 skipped in each) |
| test_devices | 0 of 10 | 0 of 10 | 20 / 20 |

All 60 runs OK, 0 `Warp CUDA error` lines. That is 28,130 pool-off copy cases per version without a failure, against 4 and 2 in 8,439 per version inside the full suites. The runner puts one test class in one process, so a file alone does not have the 16 busy processes of the full suite, which fits the recorded trigger (other processes using the GPU). This series therefore cannot compare the versions.

### What the counts can and cannot show
- This session: 1.33 copy failures per run for 1.17.0, 0.67 for 1.18. The exact 95 % interval for the ratio 1.18 / 1.17.0 is 0.05 to 3.5 (two-sided p = 0.69).
- With the two 1.18 runs of the earlier two-GPU session added (6 and 1; another job, HIP 0,1, same command): 9 in 5 runs, 1.8 per run, ratio 1.35, interval 0.4 to 6.0 (p = 0.78). The run with 6 was not repeated in the four 1.18 runs after it.
- These intervals treat failures as independent. They come in clusters (3 in one run, 6 in another), so the real uncertainty is larger. An increase of up to about 3 times is not excluded.
- A tighter answer needs many more loaded runs, about 11 minutes per full suite.

### For jeff (none blocks the record)
1. Is this enough to close question 2 of the two-GPU session? The data give no reason to hold 1.18: the released 1.17.0 fails the same way on the same GPUs. If you want a tighter bound, the runs have to be under load; the copy tests alone cannot provide it.
2. `test_radix_sort_pairs_graph_capture_multi_stream` and `test_segmented_sort_pairs_large_segments` failed once each with 1.17.0. Should validators treat them as part of the radix-sort intermittent (rerun alone 3 times)?

### Scripts
`agent_space/run.sh`:
```bash
#!/bin/bash
# One GPU run from an unpacked wheel: no core files, a time limit, a fresh kernel cache, cwd outside the trees.
# Usage: run.sh <117|118> <label> <seconds> <python args...>
v=$1; label=$2; secs=$3; shift 3
A=$(cd "$(dirname "$0")" && pwd)
ulimit -c 0
export WARP_CACHE_PATH=$(mktemp -d "$A/cache/$label.XXXX")
export PYTHONPATH=$A/site$v${PYTHONPATH:+:$PYTHONPATH}
cd "$A/cwd"
{
  echo "start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) kfd $(ls /sys/class/kfd/kfd/proc | wc -l)"
  s=$SECONDS
  timeout -k 30 "$secs" "$FLEET_VENV/bin/python" "$@" < /dev/null > "$A/logs/$label.log" 2>&1
  rc=$?
  echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) kfd $(ls /sys/class/kfd/kfd/proc | wc -l) rc=$rc $((SECONDS-s))s"
} | sed "s/^/$label /" >> "$A/logs/runs.txt"
rm -rf "$WARP_CACHE_PATH"
```

`agent_space/full.sh`:
```bash
#!/bin/bash
# The two-GPU full default suite, 3 runs per version, alternating.
A=$(cd "$(dirname "$0")" && pwd)
exec 9> "$A/gpu.lock"; flock 9
for i in 1 2 3; do for v in 117 118; do
  "$A/run.sh" $v full-$v-$i 1800 -m warp.tests -s autodetect --maxjobs 16 --junit-report-xml "$A/xml/full-$v-$i.xml"
done; done
echo ALLDONE >> "$A/logs/runs.txt"
```

`agent_space/narrow.sh`:
```bash
#!/bin/bash
# One test file alone, N runs per version, alternating. Usage: narrow.sh <file stem> <N> <seconds>
A=$(cd "$(dirname "$0")" && pwd)
exec 9> "$A/gpu.lock"; flock 9
for i in $(seq "$2"); do for v in 117 118; do
  "$A/run.sh" $v $1-$v-$i "$3" -m warp.tests -s autodetect -p "$1.py" --maxjobs 16 --junit-report-xml "$A/xml/$1-$v-$i.xml"
done; done
echo "NARROWDONE $1" >> "$A/logs/runs.txt"
```

`agent_space/count.py`:
```python
# Count failures per run from the runner's JUnit files. Usage: python count.py <label>...
# "16355": a TestAsync copy case with a pool-off side whose readback has mismatched elements (an array comparison,
# not an exception). Everything else that failed or errored is listed as "other".
import collections, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path

A = Path(__file__).resolve().parent
for label in sys.argv[1:]:
    f = A / "xml" / f"{label}.xml"
    if not f.exists():
        print(f"{label}: NO JUNIT"); continue
    root = ET.parse(f).getroot()
    copies, other = [], []
    pooloff = passed = 0
    for c in root:
        name, cls = c.get("name"), c.get("classname")
        bad = c.find("failure") if c.find("failure") is not None else c.find("error")
        is_copy = "test_copy_" in name and "PoolOff" in name and "TestAsync" in f"{cls}.{name}"
        if is_copy and c.find("skipped") is None:
            pooloff += 1
        if bad is None:
            passed += c.find("skipped") is None
            continue
        text = (bad.get("message") or "") + "\n" + (bad.text or "")
        m = re.search(r"Mismatched elements: (\d+) / (\d+)", text)
        what = f"{m[1]}/{m[2]}" if m else text.strip().splitlines()[-1][:160] if text.strip() else "?"
        (copies if is_copy and m else other).append((f"{cls.split('.')[-1]}.{name}", what))
    log = (A / "logs" / f"{label}.log").read_text(errors="replace")
    ran = re.findall(r"^Ran (\d+) tests in ([\d.]+)", log, re.M)
    fin = re.findall(r"^(OK.*|FAILED.*)$", log, re.M)
    print(f"{label}: ran {ran[-1:]} {fin[-1:]} pool-off copy cases run {pooloff}; 16355 {len(copies)}; other {len(other)}; "
          f"Warp error lines {len(re.findall('Warp CUDA error', log))}; crashed {len(re.findall('crashed', log))}")
    for t, w in copies: print(f"    16355 {t} {w}")
    for t, w in other: print(f"    other {t} {w}")
```

## Review 2026-12-23 (linux-gfx942, reviewer): re-review at e52e8c16

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi300-20261223-090326-warp118-rereview2-prompt`, two MI300X (`AMD Instinct MI300X HF`, `gfx942:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept. Lock taken with `set-state warp-1.18 linux-gfx942 reviewing`. Scope: the delta `be309f82..e52e8c16` (one commit, `warp/tests/cuda/test_hip_alloc_cache.py` +3/-0), which answers "The failure: `test_devices_can_access_self_cuda_1`" in "Two-GPU session (linux-gfx1100), be309f82".

**Verdict: review passed, no findings.** The defect reproduces on gfx942 at `be309f82` and is gone at `e52e8c16`.

### Environment
Job venv (Python 3.11.18), ROCm 10.2.0 (`rocm[devel]` already present), usd-core 26.11, nlopt 2.11.0, numpy 1.26.4, ruff 0.15.20. Fresh fork clone, push URL `DISABLED`, `git lfs fsck` OK. `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath`: "Warp build succeeded", 40 warning lines, `warp.so` sha256 `a490e3c42bc04996c401f2dbfe6181730ddbf0da146693a9fc729f4ab00fac09`. The "before" tree is a worktree at `be309f82` with the same binaries copied in; the two `warp/` trees differ in the test file only (and in the build's object files). Tests ran from the source trees on `PYTHONPATH`, under `ulimit -c 0`, `timeout -k 30`, a fresh `WARP_CACHE_PATH` each, cwd outside the trees.

### The defect and the fix
| run, both GPUs | `be309f82` | `e52e8c16` |
|---|---|---|
| `python -m unittest -v <test_peer_access> <test_devices_can_access_self_cuda_1>`, one process | **fails 3 of 3**, `AssertionError: False != True` | **passes 5 of 5** |
| `python -m unittest warp.tests.cuda.test_hip_alloc_cache warp.tests.test_devices`, one process | 44, **1 failure** (skipped=2) | 44, OK (skipped=2) |
| state left in the process by `test_peer_access` (`cuda:0` to `cuda:1`) | pool access True, peer access False | both False |

- The test still tests something. With `set_mempool_access_enabled` made a no-op in the child, the child fails on `assertTrue(wp.is_peer_access_enabled(...))` (line 397) and the parent reports the failure with the child's output.
- With one GPU visible the test is skipped in the parent, as before.
- No other test leaves pool access on under HIP: every other use in `warp/tests` that turns it on for a device pair is behind the `is_mempool_access_revocable` skip or `test_async.py`'s access gate (read from the source).
- This also proves the cause on gfx942, which the gfx1100 section left unchecked. The gfx942 sightings (run 1 of "Two-GPU session (linux-gfx942), be309f82", runs 1 and 5 of 1.17.0 in "Copy-failure rate, 1.17.0 vs 1.18") have the same signature; they were not traced themselves. The released 1.17.0 has the same test with the same cleanup.

### The runner and debug mode
| run at `e52e8c16` | result |
|---|---|
| `python -m warp.tests -s autodetect -p test_hip_alloc_cache.py --maxjobs 8` | 24, OK (skipped=2), 2 error lines (OOM test) |
| the same with `--warp-debug` | 24, OK (skipped=2), 2 error lines; `be309f82` gives the same |

The porter's reading is right, and now measured: under `--warp-debug` the child reports `wp.config.mode` = `release`. **It does not matter here.** The test checks access flags and one cross-device read, not anything debug mode adds; its only kernel is a one-line copy. Forced to debug mode in the child, the body passes too. Upstream's helper forwards no mode for any caller: `TestMapDebug` works because its `setUpClass` sets the mode again in the child. No change asked for.

### Running the file as a script
Confirmed: `python warp/tests/cuda/test_hip_alloc_cache.py` on two GPUs gives 24 tests with 1 failure (`module '__main__' has no attribute 'TestHipAllocCache'`); at `be309f82` it passes. `python warp/tests/test_map.py TestMapDebug` fails its two `cuda_0` cases for the same reason, and `python -m unittest warp.tests.test_map.TestMapDebug` passes. The helper is byte-identical to `release-1.18`'s and `test_map.py` calls it the same way there, so this is upstream's own limit, and `python -m unittest` and `python -m warp.tests` are unaffected. Upstream does document the direct run (`AGENTS.md:44`, `uv run warp/tests/test_modules_lite.py`), so someone may meet it; it is a clear failure of this one test and hides nothing. Not a finding: upstream accepts the same limit in `test_map.py`, and the cure belongs in its shared helper.

### The 15 two-GPU files at `e52e8c16`
`python -m warp.tests -s autodetect -p <file>.py`: **4120 tests, 0 failures, 45 skipped**, the same counts per file as both gfx1100 sessions. `test_hip_alloc_cache`, `test_mempool` and `test_async` ran alone (`--maxjobs 8`); the other twelve ran four at a time with `--maxjobs 2`. p2p was not forced.

| file | result | file | result |
|---|---|---|---|
| test_hip_alloc_cache | 24 OK (skipped=2), 2 error lines | test_unified_memory | 54 OK (skipped=12) |
| test_devices | 20 OK | test_array_fill_capture | 8 OK |
| test_peer | 5 OK (skipped=1) | test_capture_mode | 6 OK |
| test_mempool | 12 OK (skipped=2) | test_utils | 169 OK (skipped=6) |
| test_multigpu | 5 OK (skipped=2) | test_kernel_attributes | 39 OK (skipped=2) |
| test_streams | 56 OK (skipped=4), 15 error lines | test_async | 3533 OK (143 s) |
| test_graph | 78 OK (skipped=13) | test_ipc | 8 OK |
| test_sparse | 103 OK (skipped=1) | | |

Not run: the full suite, forced p2p, a wheel, wave32, Windows, and anything on CUDA (the test runs on AMD GPUs only, and no file nvcc compiles changed).

### Gates
`jargon.py --port warp-1.18` clean; `audit-commits` does not name `e52e8c16`; `surface.py check warp-1.18` fully accounted for; `ruff check` and `ruff format --check` clean on the file; the port branch is 0 commits behind `release-1.18`. The commit has a 58-character title with a correct `[ROCm]`, the AI disclosure, a fenced Test Plan and no `Co-Authored-By`/noreply trailer. No modified tracked file in the clone.

### Next, and the porter's question for jeff
The four Linux platforms are recorded at `be309f82` and owe a validation at `e52e8c16`; Windows has not run at any head and goes last. The question in porting session 11 (is `binary-equiv --host-checked` enough, or a rerun?) is still jeff's to answer. My view: a rerun needs no ruling, so it can go ahead while he is away. `--host-checked` states that the delta's host-side code is unchanged, and this delta is host-side Python, so I would not make that statement for it. A two-GPU full suite is the most useful rerun, because that is where the failure appeared.

### Script
`agent_space/probe/sitecustomize.py`, first on `PYTHONPATH`, with `PROBE_LOG` naming a file:
```python
# In the child of run_test_in_subprocess only: record what mode it ran in; optionally break the call under test,
# or force debug mode, to see what the parent reports.
import atexit, os, sys
if os.environ.get("WARP_ISOLATED_TEST_ID"):
    what = os.environ.get("PROBE_CHILD", "")
    if what:
        import warp as wp
        if what == "break":
            wp.set_mempool_access_enabled = lambda *a, **k: None
        if what == "debug":
            wp.config.mode = "debug"
    def note():
        w = sys.modules.get("warp")
        with open(os.environ["PROBE_LOG"], "a") as f:
            print(os.environ["WARP_ISOLATED_TEST_ID"], "mode", w and w.config.mode, "cache", w and w.config.kernel_cache_dir,
                  [n for _, d, _ in os.walk(w.config.kernel_cache_dir) for n in d if "hip_alloc_cache" in n], file=f)
    atexit.register(note)
```

## Heartbeat 2026-12-23, later (primary)

- Head e52e8c16 (review-passed). The four Linux revalidations at e52e8c16 are running (gfx942 and gfx1100 on two GPUs, gfx950 and gfx1201 on one).
- gfx1250: the MI450 host still has one host-wide GPU process at 50% busy, so the evidence session is not dispatched. When it is, it runs at e52e8c16, not be309f82.
- Slurm login node still in maintenance.
- Laptop: still held by another session; Windows validation waits for it.
## Validation 2026-12-23 (linux-gfx950, validator), e52e8c16

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi355-20261223-091527-warp118-reval-gfx950-prompt`, one AMD Instinct MI355X (288 GiB, `gfx950:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=0` kept; no process on GPU 0 before the runs. No lock (validation). Revalidation after `be309f82..e52e8c16` (`warp/tests/cuda/test_hip_alloc_cache.py` +3/-0). Every GPU run under `ulimit -c 0`, `timeout -k 30`, a fresh `WARP_CACHE_PATH` and a working directory outside the tree (`agent_space/run.sh`, under `utils/timeit.sh warp-1.18 test`).

**Verdict: completed at `e52e8c16fc25dbf1348823e1792c98b4789a32ca`.** The full default suite, the CPU-only suite, the tile tests in debug mode, the allocation-cache-off set and the segmented-sort probe all pass on the first run, with nothing rerun. They match "Validation 2026-12-23 (linux-gfx950, validator), be309f82" per test. `test_texture_sample_rejects_32bit_int_cuda_0` passed.

**What this run does not show:** `test_peer_access`, the one test the delta changes, needs two GPUs and is skipped here, as at `be309f82`. This run proves that the rest of the suite is unchanged; the evidence for the fix itself is "Porting session 11" (gfx1100) and the re-review at `e52e8c16` (gfx942).

### Environment and build
- Job venv (Python 3.11.18), ROCm 10.2.0 (`python -m rocm_sdk version`), usd-core 26.11, nlopt 2.11.0, numpy 1.26.4, scipy 1.10.1, build 1.5.0.
- Fresh fork clone of `release/1.18.0.amd0` at `e52e8c16`, `git lfs pull`, `git lfs fsck` OK, `protect-fork` installed, push URL `DISABLED`.
- Build (`utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx950 -j 112 --no-rocm-rpath`, then `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64`. 40 `warning:` lines, the count at `be309f82`. `warp.so` sha256 `643db9ce5eaf2c547b9959db7724794ee014c7d1f343d9c9b77fe43e8c079a20`.
- Wheel `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 37,210,418 bytes, 732 members, sha256 `ce20b3642d4e86b87fd2f8b8bc1df5665215a5fbffd3a02e8c4f5415d687a733` (a one-target gfx950 development wheel, **not a release file**). `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; RUNPATH `$ORIGIN` only; `warp.so.rocm` 10.2.0.
- **Every test ran from that wheel**, installed in the job venv or with `pip install --no-deps --target` into private copies so that parts could run at the same time.
- Against the `be309f82` wheel's installed files, only `warp.so` and the changed test file differ. In `warp.so`, `.text` and `.rodata` are identical; `.hip_fatbin` differs (1,274,185 against 1,274,179 bytes), as do the build id and unwind/probe sections. `codeobj_diff.py` answers `indeterminate` ("device-code extraction failed"), so device-code equality is not claimed and no carry-forward was used. Why the section differs was not looked into.

### Full default suite
`python -m warp.tests -s autodetect --maxjobs <n> -p <pattern>`, seven parts at the same time on the one GPU beside the CPU-only suite, the same split and worker counts as at `be309f82`. Discovery check: 9459 tests in the parts, 9459 in the whole suite, every file in exactly one part.

| part | maxjobs | result | error lines |
|---|---|---|---|
| `test_[a-c]*.py` | 6 | Ran 4050 in 216.3 s, OK (skipped=57) | 0 |
| `test_[d-f]*.py` | 4 | Ran 621 in 365.9 s, OK (skipped=8) | 0 |
| `test_[g-m]*.py` | 6 | Ran 1401 in 337.6 s, OK (skipped=40) | 5 |
| `test_[n-s]*.py` | 4 | Ran 1107 in 95.0 s, OK (skipped=9) | 7 |
| `test_ti*.py` (all tile files) | 8 | Ran 1021 in 150.4 s, OK (skipped=13) | 0 |
| `test_t[!i]*.py` (textures included) | 4 | Ran 363 in 49.5 s, OK (skipped=9) | 1 |
| `test_[u-z]*.py` | 6 | Ran 896 in 104.8 s, OK (skipped=13) | 0 |
| **sum** | 38 | **9459, OK (skipped=149)** | **13** |
| CPU-only suite (`HIP_VISIBLE_DEVICES=`) | 24 | Ran 4396 in 63.0 s, OK (skipped=653) | 0 |

- Per test against `be309f82`: the same test ids in all eight logs. 9353 GPU-suite and 4322 CPU-suite results could be matched by id in both logs, and none differs. The rest (docstring tests, interleaved worker output) cannot be attributed from the text log; the runner's totals cover them (all OK), and the skip reasons are the same multiset in every part.
- Error lines, the recorded set: 7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory`.

### Tiles in debug mode
Same runner with `--warp-debug`; `test_tile_struct.py` through `run_except.py` without `test_tile_struct_constructor_assign_stack_cpu` (upstream CPU assertion, "For validators").

| part | result |
|---|---|
| `test_tile.py` | 157 OK |
| `test_tile_[a-m]*.py` | 460 OK (skipped=11) |
| `test_tile_[n-r]*.py` | 91 OK (skipped=1) |
| `test_tile_s[!t]*.py` | 130 OK (skipped=1) |
| `test_tile_st[!r]*.py` | 58 OK |
| `test_tile_struct.py`, one case left out | 28 OK |
| `test_tile_[t-z]*.py` | 96 OK |
| **sum** | **1020 run: 1007 pass, 13 skip**, 0 error lines; equal to `be309f82` |

### Allocation cache off (`WARP_ENABLE_HIP_ALLOC_CACHE=0`)
`test_utils` 115 OK (skipped=3); `test_hash_grid` 46 OK; `test_sparse` 66 OK; `test_deterministic*` 116 OK (skipped=2); `test_hip_alloc_cache` 13 OK (skipped=11); `test_graph` 46 OK (skipped=7); `test_linear_solvers` 53 OK (skipped=2); `test_core_library_binary` 4 OK (skipped=1). 0 error lines; equal to `be309f82`.

### Segmented sort above the grid limit
`segsort_many.py` from the wheel, int keys at 1,048,576, 67,108,860, 67,108,861, 67,109,864 and 100,000,000 segments, float keys at 1,048,576, 67,108,861 and 100,000,000: 0 wrong elements in all 8, no error line.

### Gates
- **CUDA compile at `e52e8c16`: passes.** `utils/timeit.sh warp-1.18 cuda-compile -- python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 64` in a separate clone, nvcc 12.8.93, no NVIDIA GPU: "Warp build succeeded", exit 0. `warp.so` 264,390,128 and `warp-clang.so` 69,063,608 bytes, the sizes at `be309f82`; the same 13 pre-_75 deprecation warnings and 2 missing-driver lines. Compile only.
- Integrity: `git -C projects/warp-1.18/src status --porcelain` empty after the runs. `jargon.py --port warp-1.18`: clean (a fresh clone first needs a local `release-1.18` branch, `git branch release-1.18 origin/release-1.18`). `surface.py check warp-1.18`: fully accounted for. The ROCm build is documented in `docs/user_guide/installation.rst` (unchanged).

### Not run
The two-GPU session (one GPU was pinned), the 26-target release wheel, wave32, Windows, and anything on an NVIDIA GPU.

### Questions for jeff
None new from this run. The question in porting session 11 (rerun or `binary-equiv` carry-forward) no longer matters for linux-gfx950, which was rerun.

### Surface
No entry moved.

## Validation 2026-12-23 (linux-gfx942, validator), e52e8c16

Requested by jeff Daily (away until 2027-01-04). Fleet job `mi300-20261223-091523-warp118-reval-gfx942-prompt`, two MI300X (`AMD Instinct MI300X HF`, 192 GiB, `gfx942:sramecc+:xnack-`, SPX/NPS1), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept, amdgpu 6.16.13, `amd-smi process -g 0 1` empty at the start and end. No lock (validation). A full rerun after the test-only delta `be309f82..e52e8c16` (`warp/tests/cuda/test_hip_alloc_cache.py` +3), including the two-GPU session. No carry-forward was used.

**Verdict: completed at `e52e8c16`.** No regression against the `be309f82` runs. The two-GPU full suite is not clean: 5 of 13767 tests failed, 4 pool-off copies (ROCm/rocm-systems#16355) and the known texture trap child, and each passes alone 3 of 3. One one-GPU tile run had a timeout in another trap test, which passes alone 20 of 20. **The failure the delta targets is gone:** `test_peer_access` and `test_devices_can_access_self_cuda_1` both pass in the two-GPU full suite.

### Environment and build
- Job venv (Python 3.11.18), ROCm 10.2.0 already there as links to the image's packages (`python -m rocm_sdk version`), so not installed again. Added usd-core 26.11, nlopt 2.11.0, `build`, py-spy 0.4.4, then numpy 1.26.4 again.
- Fresh fork clone at `e52e8c16fc25dbf1348823e1792c98b4789a32ca`, `git lfs pull`, `git lfs fsck` OK, `protect-fork` installed, push URL `DISABLED`.
- `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath` -> "Warp build succeeded", 40 warning lines as before. `warp.so` sha256 `13ac02165f9e8a238b6415e79de485d36ac0f5a2cbd4f04b210a2f12ca4f5d1f`, RUNPATH `$ORIGIN`.
- `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64` -> `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 37,196,487 bytes, sha256 `df8595785537466fc40bfbf002ddef68fa3360b789e941eab6823b335ee5d3d3` (one target, a development wheel), `Requires-Dist: rocm<10.3,>=10.2`. Installed with `--no-deps`; its `warp.so` equals the build's. **Every test ran from this installed wheel.**
- Every run: `ulimit -c 0`, `timeout -k 30`, a fresh `WARP_CACHE_PATH`, cwd outside the tree. The compiler's own cache outside `WARP_CACHE_PATH` was not cleared, which is probably why repeated tile runs are much faster (215 s, then 42 s); not checked.

### One-GPU runs and the CPU-only suite
`python -m warp.tests -s autodetect ...`. One pool per GPU, GPU 0 and GPU 1 side by side, the CPU-only suite beside them. "Per test" is a comparison of the JUnit files with "Validation 2026-12-23 (linux-gfx942, validator), be309f82".

| run | GPU | result | per test against `be309f82` |
|---|---|---|---|
| CPU-only (`HIP_VISIBLE_DEVICES=`), `--maxjobs 24` | none | Ran 4396 in 87.7 s, **OK (skipped=653)** | identical |
| tile, `-p "test_tile*.py" --maxjobs 8` | 0 | Ran 1021 in 215.0 s, **FAILED (errors=1, skipped=17)** | one test differs, below |
| the same again, nothing else running | 0 | Ran 1021 in 41.9 s, **OK (skipped=17)** | counts equal |
| the same | 1 | Ran 1021 in 215.3 s, **OK (skipped=17)** | identical |
| tile with `--warp-debug` (`suite.py`, one case left out as in "For validators") | 0 | Ran 1020 in 346.1 s, **OK (skipped=17)** | identical |

- The error: `TestTileOOB.test_cuda_shared_tile_oob_reports_tile_index_cuda_0`, `subprocess.TimeoutExpired` at the test's 120 s limit. Its child traps the GPU on purpose. Alone it passes 10 of 10 on each GPU in about 1 s, and it passes in the repeated tile run, the full suite and both debug runs. warp-1.15 has the same timeout under load on gfx942 and gfx950, where it was accepted as load-induced. The kernel log shows the GPU's queues oversubscribed before it. No stack of the child was taken.
- The kernel log's "retry page fault" at address 0 from `SQC (inst)` is what this kind of trap test leaves; it also appears when the test passes.

Allocation cache off (`WARP_ENABLE_HIP_ALLOC_CACHE=0`, GPU 1, `--maxjobs 6`), all OK with the counts of `be309f82`, 0 error lines: test_utils 115 (skipped=3), test_hash_grid 46, test_sparse 66, test_deterministic* 116 (2), test_hip_alloc_cache 13 (11), test_graph 46 (7), test_linear_solvers 53 (2), test_core_library_binary 4 (1), test_apic* 182 (7).

### Two-GPU session: the 15 files, p2p forced
`python -m warp.tests -s autodetect -p <file>.py`, `check_p2p()` forced True through `sitecustomize.py`, SDMA on. test_mempool, test_hip_alloc_cache and test_async ran alone with `--maxjobs 6`. The other twelve ran four at a time with `--maxjobs 2` (the last review's way), where the `be309f82` session ran them one at a time; the driver logged queue oversubscription during that part and nothing failed.
## Validation 2026-12-23 (linux-gfx1100, validator), e52e8c16

Requested by jeff Daily (away until 2027-01-04): revalidation of `e52e8c16fc25dbf1348823e1792c98b4789a32ca` (review passed at that head) on wave32, one-GPU and two-GPU. The delta from `be309f82` is one test file, `warp/tests/cuda/test_hip_alloc_cache.py` +3/-0. Fleet job `rx7900-20261223-091530-warp118-reval-gfx1100-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (one-GPU runs use 0 or 1 of that pair): two AMD Radeon Pro W7800 48GB (gfx1100, wave32, 45 GiB usable), `CUDA peer access: Supported fully (all-directional)`. `amd-smi process` was empty on every card before the first run and at the end. No lock (validation), no fork edit or push, no GitHub write. Every GPU run under `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, no `PYTHONPATH`, cwd `/tmp`; the planned runs through `utils/timeit.sh warp-1.18 test`.

**Verdict: completed, with one open observation.** The two-GPU full default suite, the two-GPU session and the tile tests in both modes pass with 0 failures, and `TestDevices.test_devices_can_access_self_cuda_1`, the one failure at `be309f82`, now passes. The one-GPU full suite passes on HIP 1 (`46:00.0`), but **both one-GPU suites on HIP 0 (`43:00.0`) had one radix-sort failure each**, in two different bit-range tests. Both tests are on the plan's list of load intermittents and pass alone, so by its rerun rule they are not findings against this head, but these are the first recorded on gfx1100 (see "The failures" below).

### Environment and build
- Job venv `$FLEET_VENV` (Python 3.11.18), `rocm` and `rocm-sdk-devel` 10.2.0 already present (`python -m rocm_sdk version` 10.2.0). Added `usd-core==26.11`, `nlopt==2.11.0`, then `numpy==1.26.4`. No torch, no matplotlib.
- Fresh clone at `e52e8c16`, push URL `DISABLED`, `git lfs pull` (72 files, `git lfs fsck` OK, git-lfs 3.4.1), LFS `pre-push` moved to `pre-push.lfs-original`, `protect-fork warp-1.18`.
```
python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 32 --no-rocm-rpath
python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64
python -m pip install --no-deps --force-reinstall dist/warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl
```
- "Warp build succeeded", 40 warnings, the known `hipError_t` `nodiscard` set (20 `warp.cu`, 16 `apic.cu`, 4 `cuBQL/builder/cuda.h`). Wheel 37,220,723 bytes, sha256 `8b2cd581e9f69e003e54a278bdc13927f0069ab339e60f6cf75b6d23e4cedbb1` (gfx1100 only: a validation wheel, not the release file). Installed `warp.so` (`3615d4fb...14b3`) and `warp-clang.so` (`460fe925...cab5`) equal the wheel members; RUNPATH `$ORIGIN` only; `Requires-Dist: rocm<10.3,>=10.2`; banner `Warp 1.18.0+rocm10.2.amd0`, `ROCm 10.2, HIP runtime 7.17`. The installed `warp/tests` equals the clone's. Every run imports the wheel from site-packages.
- Wall times are shorter than in the `be309f82` sections and not comparable with them: ROCm's compiler cache (`~/.cache/comgr`, shared by the jobs on this host) was warm, and some runs went side by side. A fresh `WARP_CACHE_PATH` does not empty it. The debug tile run shows it: 34 s against 372 s, with the same 426 modules compiled and debug sections in the code objects.

### One GPU (`python -m warp.tests -s autodetect ...`)
| run | card | result |
|---|---|---|
| full default suite, `--maxjobs 12`, beside the tile runs on the other card | HIP 0 | **Ran 9461 in 539.4 s, FAILED (failures=1, skipped=145)**, 13 error lines |
| full default suite, `--maxjobs 8`, alone | HIP 0 | **Ran 9461 in 349.5 s, FAILED (failures=1, skipped=145)**, 13 error lines |
| full default suite, `--maxjobs 8`, alone | HIP 1 | **Ran 9461 in 333.6 s, OK (skipped=145)**, 13 error lines |
| `-p "test_tile*.py" --maxjobs 6` | HIP 1 | **Ran 1021 in 270.5 s, OK (skipped=17)**, 0 error lines |
| `--warp-debug -p "test_tile*.py" --maxjobs 6`, one `-k warp.tests.tile.<file>.` for each of the 32 files other than `test_tile_struct.py` | HIP 1 | **Ran 992 in 417.4 s, OK (skipped=17)**, 0 error lines |
| `test_tile_struct.py`, debug mode, without `test_tile_struct_constructor_assign_stack_cpu` (deferral `warp-cpu-blocks-debug-broadcast-assert`) | HIP 1 | **Ran 28, OK** |

- Per test against "Validation 2026-12-23 (linux-gfx1100, validator), be309f82" (junit, id by id): the same ids in every run; both tile runs have the same status for every test; the two full suites on HIP 0 differ in one test each (below), and the one on HIP 1 in none.
- Error lines of the full suites: 7 x 906, 3 x 719, 2 x 1, 1 x 2, the expected one-GPU set.
- WMMA: 16 `v_wmma` in each of the two `test_tile_matmul_strides` modules `_2e88d2e` and `_2ef67ca`, as before.
- Segmented sort: `segsort_many.py`, int and float keys, at 1,048,576, 67,108,860, 67,108,861, 67,109,864 and 100,000,000 segments: 0 wrong in all 10 rows. `segsort_gaps.py cuda:0`: 20 of 20.
- The two-GPU file list was not repeated on one GPU; the session below runs it on two.

### Two-GPU session
| run | result | against "Two-GPU session (linux-gfx1100), be309f82" |
|---|---|---|
| full default suite, alone, `--maxjobs 8` | **Ran 13779 in 459.3 s, OK (skipped=198)**, 27 error lines (14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900) | same ids; one status differs: `TestDevices.test_devices_can_access_self_cuda_1` fail -> **pass** |
| 15 files, one runner per file | **4120 tests, 0 failures** | same status for every test |
| forced p2p (`p2p_forced.py`, the same five modules) | **Ran 6510 in 110.0 s, OK (skipped=2810)**, 15 error lines (14 x 906, 1 x 900) | same counts |
| debug tiles, `GPU_MAX_HW_QUEUES=1`, `--maxjobs 7`, the 32 files | **Ran 1436 in 34.4 s, OK (skipped=33)**, 0 error lines, no hang | same status for every test |
| debug `test_tile_struct.py` without the left-out case, `GPU_MAX_HW_QUEUES=1` | **Ran 45, OK** | same counts |

- The first row ran with nothing else on the cards. Unlike the earlier session, the debug tiles ran beside the 15 files and forced p2p, 16 workers in all, with no stall. `test_mempool` and `test_hip_alloc_cache` ran afterwards, each alone, `--maxjobs 8`.
- **The delta does what it says.** `test_peer_access` passes and `test_devices_can_access_self_cuda_1` passes in the full suite. In one process (`python -m unittest -v <test_peer_access> <test_devices_can_access_self_cuda_1>`), which failed 3 of 3 at `be309f82` in session 11, the pair passes 3 of 3.
- `test_texture_sample_rejects_32bit_int_{cpu,cuda_0,cuda_1}`, the 8 zero-step cases, `test_no_reuse_across_streams_cuda_{0,1}`, the pool-off copies and all 12 radix bit-range cases pass in the two-GPU suite.

| file | result | file | result |
|---|---|---|---|
| test_peer | 5 OK (skipped=1) | test_hip_alloc_cache | 24 OK (skipped=2), 2 error lines (OOM test) |
| test_mempool | 12 OK (skipped=2) | test_unified_memory | 54 OK (skipped=10) |
| test_multigpu | 5 OK | test_array_fill_capture | 8 OK |
| test_streams | 56 OK (skipped=4), 15 error lines (14 x 906, 1 x 900) | test_capture_mode | 6 OK |
| test_graph | 78 OK (skipped=12) | test_utils | 169 OK (skipped=6) |
| test_ipc | 8 OK | test_kernel_attributes | 39 OK (skipped=2) |
| test_sparse | 103 OK (skipped=1) | test_devices | 20 OK |
| test_async | 6317 OK (skipped=2784), 220.1 s | | |

**6904 tests, 0 failures, 2824 skipped, every test with the same status as in "Two-GPU session (linux-gfx942), be309f82".** 2791 skips are "HIP cannot revoke memory pool peer access". No "Peer-to-Peer transfers not supported" skip, so the override took.

### Two-GPU session: suites, one at a time
| run | result | per test against the `be309f82` session |
|---|---|---|
| full default suite, `--maxjobs 16` | Ran 13767 in 678.7 s, **FAILED (failures=4, errors=1, skipped=206)**, 27 error lines | same 13767 ids and skips; only the tests below and that session's own intermittents differ |
| debug tiles, `GPU_MAX_HW_QUEUES=1`, `suite.py --warp-debug -p "test_tile*.py" --maxjobs 8` | Ran 1481 in 30.6 s, **OK (skipped=33)** | identical |
| tile, default mode, `HSA_ENABLE_SDMA=0`, `--maxjobs 8` | Ran 1482 in 42.3 s, **OK (skipped=33)** | not run there |

| test failing in the full suite | what | alone |
|---|---|---|
| `TestAsync.test_copy_f2fi_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_Graph_AccessSrcDst` | 125184 of 1000000 wrong | 3 of 3 OK |
| `TestAsync.test_copy_s2c_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_Graph_AccessDstSrc` | 124928 of 1000000 wrong | 3 of 3 OK |
| `TestAsync.test_copy_s2f_d2d_SrcPoolOn_DstPoolOff_Stream0_NoGrad_Graph_AccessBoth` | 250112 of 1000000 wrong | 3 of 3 OK |
| `TestAsync.test_copy_s2s_d2d_SrcPoolOff_DstPoolOff_NoStream_NoGrad_NoGraph_AccessSrcDst` | 124928 of 1000000 wrong | 3 of 3 OK |
| `TestTexture.test_texture_sample_rejects_32bit_int_cuda_0` | child timed out after 120 s | 3 of 3 OK (about 6 s) |

- The four copies have the #16355 signature (a pool-off destination, one or two eighths wrong), and all 6317 `test_async` cases pass in the file run. Four in one run is inside the recorded range (0 to 6 per run for this line). None of the four failed in the two `be309f82` two-GPU runs.
- `test_devices_can_access_self_cuda_1` passes in the suite and alone 3 of 3. One run does not prove that by itself, since it failed in only one of the two earlier runs; the review's 5 of 5 ordered reproducer does.
- Error lines: 14 x 906, 6 x 719, 4 x 1, 2 x 2, 1 x 900, the usual two-GPU set. The log was silent for over 200 s near the end; the stack shows `test_large_launch_very_large_kernel` (209 and 215 s), not a stall.

### Gates
Modified tracked files in the clone: none. `jargon.py --port warp-1.18`: clean (it needs a local `release-1.18` branch in a fresh clone). `surface.py check warp-1.18`: fully accounted for; no entry moved. ROCm install and build are documented in `docs/user_guide/installation.rst`. **CUDA compile not repeated:** the delta is Python test code only, so the compile at `be309f82` (porting session 10) still describes what nvcc builds.

Not run: a separate one-GPU full suite (the two-GPU suite contains all 9459 of its test ids), the default-mode two-GPU tile run with SDMA on (it stalls on this host, see warp-1.17), and the C++ examples.

### For jeff
No question; nothing blocks this record. Porting session 11's question (carry-forward or rerun) needs no answer for gfx942: it was rerun.
| test_mempool | 12 OK (skipped=2) | test_unified_memory | 54 OK (skipped=12) |
| test_multigpu | 5 OK (skipped=2) | test_array_fill_capture | 8 OK |
| test_streams | 56 OK (skipped=4), 15 error lines | test_capture_mode | 6 OK |
| test_graph | 78 OK (skipped=13) | test_utils | 169 OK (skipped=6) |
| test_ipc | 8 OK | test_kernel_attributes | 39 OK (skipped=2) |
| test_sparse | 103 OK (skipped=1) | test_devices | 20 OK |
| test_async | 3533 OK | | |

### The failures: two radix bit-range tests, HIP 0, under suite load
| suite | test, subtest | wrong |
|---|---|---|
| HIP 0, 12 workers | `TestUtils.test_radix_sort_pairs_float_bit_range_cuda_0`, float32, `count=2097155, begin_bit=0, end_bit=32` | 2624 of 2097155 **keys** (0.125 %), max difference 948018239 in the bit patterns |
| HIP 0, 8 workers, alone | `TestUtils.test_radix_sort_pairs_bit_range_to_key_width_cuda_0`, uint64, `count=1048576, begin_bit=32` | 1026550 of 1048576 values (97.9 %) |

- The second is the recorded gfx942 signature (1.18's session 1 has the same subtest; 1.16 has int64, `begin_bit=32`, 1027285 wrong).
- The first has a pattern these notes do not describe: the test compares the sorted values first, and they were right, so only the keys, or their readback, were wrong. It is also the full key range, which goes straight to hipCUB's `SortPairs` and not through the port's partial-range float path (`radix_sort_pairs_float_range_device`).
- Alone (`python -m unittest -v`): the float test 3 of 3 on HIP 1 and 3 of 3 on HIP 0, the key-width test 3 of 3 on HIP 0. Under sort-only load, four processes per card looping the four `*bit_range*` `cuda_0` cases for 45 s: 72 rounds on HIP 1 and 32 on HIP 0, 0 failures. All 12 bit-range cases pass in the two-GPU suite.
- **The delta cannot be the cause:** no library source changed, and the changed test is skipped when one GPU is visible. `be309f82` had no such failure in one one-GPU suite (on this same card, `43:00.0`) and one two-GPU suite.
- **Not known:** the cause, and whether it follows the card. Two of two one-GPU suites on HIP 0 against none in one on HIP 1 is too few to tell. No 1.17.0 control was run.

### Void attempts (validator's mistake, then a slow host)
1. The one-GPU full suite was started on both cards at once from the one installed package, against the plan's rule. `test_module_aot.py` writes into the package directory, and `TestModuleAOT.test_disable_hashing_cpu` failed in one of them. Both were stopped, and the wheel was reinstalled.
2. Those two suites had also slowed to about 90 cases a minute, and so did one suite alone right after them. It was the host slowdown of porting session 6: `test_streams.py` on the idle card did not finish in 100 s. With everything stopped it took 53 s and 22 s (HIP 0, then HIP 1), and 4 s on each card about 20 s later. The suites above then ran at full speed. This time no other job had a process on any card, so load from another job is not needed to trigger it.

Nothing from these three stopped runs is counted. `test_disable_hashing_cpu` passes in all four completed full suites.

### Gates
`jargon.py --port warp-1.18` clean (it needs a local `release-1.18` branch in a fresh clone). `surface.py check warp-1.18` fully accounted for. Documentation: the ROCm install and build are in `docs/user_guide/installation.rst` beside the CUDA build. Integrity: `git -C projects/warp-1.18/src status --porcelain` empty after the build and at the end; `audit-clean` OK. CUDA compile gate: not repeated, because the delta is Python test code only and changes nothing nvcc compiles; the record at `be309f82` (porting session 10, section 3) covers the native sources of this head.

### Question for jeff (not blocking)
Should the radix-sort failures be chased before the release, for example with repeated full suites on both cards of this host, 1.17.0 against 1.18, as was done on gfx942 for the copies? They are wrong results from a plain sort under load, now on gfx1100 too. I recorded the platform by the plan's rerun rule. No deferral was registered.
## Validation 2026-12-23 (linux-gfx1201, validator), e52e8c16

Requested by jeff Daily (away until 2027-01-04): revalidate `e52e8c16fc25dbf1348823e1792c98b4789a32ca` (`release/1.18.0.amd0`) on gfx1201 after the test-only delta `be309f82..e52e8c16`; full run, no carry-forward. Fleet job `gfx1201-20261223-091625-warp118-reval-gfx1201-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0` kept (one card), no lock. Runs went through `agent_space/run.sh` as in "Validation 2026-12-23 (linux-gfx1201, validator), be309f82" (installed wheel, `ulimit -c 0`, `timeout -k 60`, fresh `WARP_CACHE_PATH`, cwd outside the tree).

**Verdict: pass, with an intermittent ROCm allocation failure that also occurs at `be309f82`.** One full default suite at `--maxjobs 2` is clean (**Ran 9461, OK (skipped=149)**) and every test has the same status as at `be309f82`. It was the third attempt: the first two hit a false out-of-memory from `hipMallocAsync` about 75 s in and were stopped. The failure is below Warp (see "The intermittent failure").

### Host, environment and build
- AMD Radeon RX 9070 XT (gfx1201, wave32, 16 GiB), HIP 0 = `e3:00.0` = amd-smi GPU 1; ROCm 10.2.0 / HIP runtime 7.17, amdgpu 6.12.12, kernel 6.11.0-21. The host was rebooted at 16:23 UTC, after the `be309f82` validation; both cards read 519 MB `USED_VRAM` at the start and this one again at the end.
- Startup check: 30 of 30 fresh `hipGetDeviceCount` processes exit 0. Job venv built with the same commands as the `be309f82` section; `pip list` and `libamdhip64.so.7` are identical to that job's.
- Fresh clone at `e52e8c16`, push URL `DISABLED`, `git lfs fsck` OK, `protect-fork`. Build and wheel commands as in the `be309f82` section: "Warp build succeeded", 40 warnings. Wheel sha256 `515349f8e17864d36535b0c4f33006cc20f90fa9c92a2e8b8610d9217b4ac108` (gfx1201 only, a test wheel).
- Against the `be309f82` wheel, only `test_hip_alloc_cache.py`, `RECORD` and `warp.so` differ. In `warp.so` only the build id, the compressed `.hip_fatbin`, `.eh_frame_hdr` and `.note.stapsdt` differ; the other sections, host `.text` included, are byte-identical. The device code was not compared (`codeobj_diff.py`: indeterminate).

### Results (installed wheel, HIP 0, `python -m warp.tests -s autodetect ...`)
| run | result |
|---|---|
| `-p "test_tile*.py" --maxjobs 2` (beside the next two rows) | Ran 1021 in 258.5 s, **OK (skipped=17)**, 0 error lines |
| `--warp-debug --maxjobs 2`, the 32 tile files other than `test_tile_struct.py` | Ran 992 in 337.7 s, **OK (skipped=17)**, 0 error lines |
| `test_tile_struct.py` in debug mode without `test_tile_struct_constructor_assign_stack_cpu` | **Ran 28, OK**, 0 error lines |
| full suite `--maxjobs 2`, attempts 1 and 2 | **stopped by me** after the false out-of-memory, below |
| full suite `--maxjobs 2`, attempt 3, `AMD_LOG_LEVEL=1` | Ran 9461 in 2597.5 s, **OK (skipped=149)**, the 13 expected error lines (7 x 906, 3 x 719, 2 x 1, 1 x 2 `alloc_cache_alloc`) |

- Per test (junit compared): the tile runs and the full suite have the same ids and the same status for every test as at `be309f82`. `USED_VRAM` peaked at 16270 of 16304 MB, late in the run.
- The delta: `test_peer_access` skips in the parent here (one card), so this run does not exercise its new child process.
- `test_texture_sample_rejects_32bit_int_cuda_0`: passed in the suite and 3 of 3 alone.
- The 4 "Insufficient free memory" skips: `test_copy_large_stride_{cpu_cuda0,cuda0_cpu,cuda0_cuda0}` and `test_fill_large_cuda_0` are each OK alone.
- `segsort_many.py`, int and float, the same five sizes: 0 wrong elements in all 10 rows.

### The intermittent failure: `hipMallocAsync` reports out of memory on a nearly empty card
- Attempts 1 and 2 both failed at `TestDeterministicCounter.test_counter_phase0_suppresses_strided_gap_view_cuda_0`: `error 2: out of memory (wp_alloc_device_async, warp.cu:1197)`. `test_counter_reproducibility_cuda_0` then logged `2: out of memory (check_kernel_launch)`, its kernel faulted (`HSA_STATUS_ERROR_MEMORY_FAULT`, error 700), and the GPU tests after it in that worker failed as a consequence. `USED_VRAM` was at most 4.5 GB.
- **Not caused by the delta.** Starts of the full suite that got past this point or failed: `e52e8c16` 3 failures in 10, `be309f82` 1 in 5 (this morning's clean suite included). The `be309f82` failure, in `test_async`, was the same allocation error without the fault. These counts are too small to say the rates differ or are equal.
- **What HIP says** (`AMD_LOG_LEVEL=1`, one failing start at `e52e8c16`): `Failed hsa_amd_vmem_handle_create! Failed with hsa status: 4104`, `vmheap.cpp: Failed to allocate physical memory 134217728`, then `Allocation failed : Device memory : required : 4000000 | free :15607005184 | total :17095983104`. Eight such failures in 56 ms, with `USED_VRAM` at 1.6 GB (sampled ten times a second). Failures hit both workers' kinds of test: `test_async` and the deterministic counter.
- **Not the ruling's case.** ROCm/rocm-systems#17242 and the 2026-12-22 ruling describe a card that is really full. Here the driver refuses a 128 MiB block with 15.6 GB free; only what follows a failed `hipMallocAsync` is alike. ROCm/rocm-systems#11693 is open on the same pool path and card but reports wrong data, not a refusal. The cause below HIP is not known.
- **Earlier evidence to re-read:** full suite 1 of "Phase 3 check (linux-gfx1201), 67342f9f" failed at the same two tests with the same lines and was put down to a full card. VRAM was not sampled in that run, so it may have been this.
- Alone it does not reproduce: the two counter tests 3 of 3 OK, the file 3 of 3, the deterministic files once, those with `test_async` once, and those with all `tests/cuda` files once per wheel.
- Not tried: `DEBUG_HIP_MEM_POOL_VMHEAP=0` (the workaround #11693 names), another ROCm version, or a reproducer without Warp. Registered as deferral `rocm-gfx1201-vmem-handle-create-false-oom`.

### Not run
Two-GPU session and two-GPU full suite (the job is pinned to one card), so `test_peer_access`'s fix has no gfx1201 evidence; gfx942 and gfx1100 have it. GL interop under GLX.

### Gates and content
- CUDA gate: no file nvcc compiles changed since `be309f82`, where it is recorded (session 10); not repeated.
- `jargon.py --port warp-1.18` clean; `surface.py check` fully accounted for; the ROCm build is documented in `docs/user_guide/installation.rst`. Fork clone clean at `e52e8c16`, nothing pushed to the fork.

### For validators (added)
- linux-gfx1201: `out of memory (wp_alloc_device_async, warp.cu:1197)` early in the suite with little VRAM in use is the failure above. It spoils its worker, so stop and rerun the suite; run with `AMD_LOG_LEVEL=1` and sample VRAM to tell it from a full card.

### For jeff
1. I recorded this platform `completed` on one clean full suite out of three attempts, because the failure also occurs at `be309f82` and comes from below HIP. Do you accept that, or should the release wait for the ROCm cause?
2. Should the false out-of-memory become a ROCm bug report? It first needs a reproducer without Warp and a run on newer ROCm.
3. A user on this card could meet the same failure. Is a release-note caveat wanted?

## Investigation: gfx1201 false out-of-memory

2026-12-23, linux-gfx1201, fleet job `gfx1201-20261223-103407-warp118-oom-gfx1201-prompt`, requested by jeff Daily (away until 2027-01-04). Subject: deferral `rocm-gfx1201-vmem-handle-create-false-oom`. Investigation only: no lock, no platform state, no fork change. Dispatcher pin `HIP_VISIBLE_DEVICES=0` kept, `ulimit -c 0` on every run, no reboot or GPU reset. Files were in this job's `agent_space/oom` (not kept); what is needed to repeat the result is below.

**Result: cause found; it is not memory.** The kernel driver refuses the allocation with `EADDRINUSE` (errno 98), and the ROCm runtime reports every refusal as out of memory. `hipMallocAsync` gets its memory in 128 MiB blocks requested without an address (`va=0`). The amdgpu driver on this host takes the 0 as a real address and refuses the block if the process has any registered host memory in the first 128 MiB of its address space. HIP registers host buffers for copies, and this `python` is not position-independent, so its heap starts at a random low address and sometimes lands there. Reproduced without Warp, at will. Mainline Linux has the fix from v6.18; ROCm 10.3.0rc1 and the 10.4 nightly runtimes do not avoid it.

### 1. Host state: leaked VRAM is not the cause
- 18:38 UTC, before any GPU use, from sysfs: `mem_info_vram_used` 544247808 bytes (519 MiB) on both cards, `gpu_busy_percent` 0, `/sys/class/kfd/kfd/proc` empty. So the 12.2 GB on `c3:00.0` and 2.9 GB on `e3:00.0` seen earlier today are gone. The host booted at 16:23:14 UTC (`uptime -s`), after those readings.
- What held that memory is still not known; a container may not see other containers' processes.
- It does not explain the failure: the `e52e8c16` failures came after the boot, on a card that started at 519 MiB. Around the logged refusal (`hlog3`) `USED_VRAM` was 1574 to 1749 MiB from 1.1 s before to 1 s after.
- After this work both cards again read 519 MiB.

### 2. Cause
- An `LD_PRELOAD` wrapper around `ioctl` logged the driver calls during starts of the Warp suite (`python -m warp.tests -s autodetect --maxjobs 2`). Start 1 failed after 89 s (`create_fail=4`); start 2 was stopped by me once the errno was known. Every refused call: `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU va=0 size=134217728 flags=0x90000001`, return -1, **errno 98 (`EADDRINUSE`)**. ROCr turns that into `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4104) and HIP into `hipErrorOutOfMemory`.
- Driver source, `kfd_ioctl_alloc_memory_of_gpu` in `kfd_chardev.c` (torvalds/linux): v6.11, v6.12, v6.14, v6.16 and v6.17 return `-EADDRINUSE` when an SVM range overlaps `[va_addr, va_addr + size)`, with no exception for `va_addr` 0. v6.18, v6.19 and master skip the check for "a special case that allocates VRAM without VA". The commit was not looked up. This host runs the separately packaged amdgpu 6.12.12 on kernel 6.11.0-21; its source was not read, but it behaves like the versions without the exception.
- Heap placement in the earlier logs (the pool pointer HIP prints is on the heap): the two processes that were refused had it at 57 MiB (`hlog3`) and 112 MiB (this job's start 1). The others were at 84 MiB and above. The two that passed at 84 and 95 MiB show that a low heap alone is not enough: a registered buffer has to be in the range when a new block is needed.
- Why it is intermittent: the heap start is random per process. Warp also takes its first 128 MiB block at init, before any host buffer is registered, so only a later block can be refused. Outside graph capture the port uses `hipMalloc`, which is not affected; `hipMallocAsync` runs while a graph is captured (or with the allocation cache off).

### 3. Counts (HIP 0)
Without Warp. `fixed`: a 4 MiB host buffer mapped at a chosen address, copied to the device, then `hipMallocAsync`. `heap`: the buffer comes from `malloc` and the program is linked `-no-pie`. Pool release threshold `UINT64_MAX`; one process per try, 4 at a time.

| case | runtime | processes | out of memory |
|---|---|---|---|
| `heap`, `-no-pie` (random address) | 10.2.0 | 200 | **25**; every refused buffer at 112 MiB or lower, every accepted one at 130 MiB or higher |
| `heap`, position-independent | 10.2.0 | 40 | 0 |
| `fixed` 64 MiB | 10.2.0 | 20 | **20** |
| `fixed` 256 MiB | 10.2.0 | 20 | 0 |
| `fixed` 64 MiB / 256 MiB | 10.3.0rc1 | 20 / 20 | **20** / 0 |
| `fixed` 64 MiB / 256 MiB | 10.4.0a20261223 | 20 / 20 | **20** / 0 |
| `fixed` 64 MiB, `DEBUG_HIP_MEM_POOL_VMHEAP=0` | 10.2.0 | 20 | 0 |

- The edge is the block size: buffers at 16, 64 and 120 MiB are refused, those at 128, 256 and 1024 MiB are not, once each, both with a plain copy and with `hipHostRegister`. The reproducer in the draft below gives the same at 64, 124, 128 and 256 MiB, 5 of 5 each, on all three runtimes.
- About 15.6 GB is free at every refusal.
- Runtimes: `pip install --no-deps --target <dir> --index-url https://rc.repo.amd.com/rocm/whl-next/ rocm-sdk-core==10.3.0rc1`, and `https://nightly.repo.amd.com/rocm/whl-next/` with `10.4.0a20261223`, chosen with `LD_LIBRARY_PATH`. Only the user-space runtime changes; the kernel driver was the same in every run.

Warp at `e52e8c16` (the validation's wheel), one process, 3 runs per cell. "Low": `setarch -R`, which puts the heap right after the program. "High": the same, with the heap first grown by 1 GiB.

| tests | low | high | low + `DEBUG_HIP_MEM_POOL_VMHEAP=0` |
|---|---|---|---|
| `TestAsync`, `-k c2f_d2d -k c2c_h2d` (80) | **3 of 3 fail**: OOM at `warp.cu:1197`, then segfault (rc 139) | 3 of 3 OK | 3 of 3 OK |
| `TestDeterministicCounter` alone (31) | 3 of 3 OK (it registers nothing low) | 3 of 3 OK | 3 of 3 OK |
| the pool-off `TestAsync` copies, then `TestDeterministicCounter` (408) | **3 of 3 fail** | 3 of 3 OK | not run |

- The last row is the validation's failure exactly: `test_counter_phase0_suppresses_strided_gap_view_cuda_0` ERROR with the OOM, then `test_counter_reproducibility_cuda_0` FAIL after `check_kernel_launch`. It also explains why those tests passed alone.
- One wrong turn: a small Warp script (a 4 MiB copy, then `wp.zeros` in a capture) passed at every heap address, 40 of 40 random and 6 of 6 low, because the block taken at init was enough for it.
- "Phase 3 check, 67342f9f", full suite 1, failed at the same two tests with the same lines. This is a likelier cause than the full card it was put down to, but that run logged neither errno nor VRAM.
- Not tested: a kernel or amdgpu driver with the fix (this host may not be rebooted), other GPU archs, and what `DEBUG_HIP_MEM_POOL_VMHEAP=0` costs in speed. Nothing in the cause is specific to gfx1201; which driver the other hosts run was not checked.

### 4. Existing issues (ROCm/rocm-systems, read-only search)
No match for `hsa_amd_vmem_handle_create`, `hipMallocAsync out of memory`, `already allocated by SVM`, `EADDRINUSE`, or the other terms tried. #17242 (open) is the bad state after a failed `hipMallocAsync`; the segfaults above look like it. #11693 (open, gfx1201) is about wrong data. ROCm/ROCm could not be searched (the query was refused).

### Draft bug report (for jeff; not posted)
Repository ROCm/rocm-systems, labels `bug`, `project: clr`, `project: rocr-runtime` (all exist).

Title: `[HIP] hipMallocAsync false out-of-memory when host memory is at a low address`

````markdown
My agent came up with this analysis, but I've read and approved it.

**Problem:** `hipMallocAsync` returns `hipErrorOutOfMemory` on a nearly empty device when the process has registered host memory in the first 128 MiB of its address space. A pageable copy is enough to register it. Programs that are not position-independent, including some Python builds, have a heap that starts at a random low address, so they fail intermittently.

**Cause:** the pool allocates 128 MiB blocks with `hsa_amd_vmem_handle_create`, which calls `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` with `va_addr = 0`. Before Linux v6.18 the driver compares `[0, size)` with the process's SVM ranges and returns `EADDRINUSE` if one overlaps. ROCr reports that as `HSA_STATUS_ERROR_OUT_OF_RESOURCES` and HIP as out of memory. v6.18 skips the check for VRAM allocated without an address.

**Environment:** Radeon RX 9070 XT (gfx1201), kernel 6.11.0-21, amdgpu 6.12.12. Same result with the ROCm 10.2.0, 10.3.0rc1 and 10.4.0a20261223 runtimes from the Python wheels.

**Reproducer:**

```cpp
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
int main(int argc, char** argv) {
    size_t n = 4 << 20, avail = 0, total = 0;
    void* at = (void*)(strtoull(argv[1], 0, 0) << 20);  // host buffer address in MiB
    void* host = mmap(at, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (host != at) return 2;
    memset(host, 1, n);
    void *dev = nullptr, *p = nullptr;
    hipStream_t s;
    hipMalloc(&dev, n);
    hipStreamCreate(&s);
    hipMemcpyAsync(dev, host, n, hipMemcpyHostToDevice, s);  // or hipHostRegister(host, n, 0)
    hipStreamSynchronize(s);
    hipError_t e = hipMallocAsync(&p, n, s);
    hipMemGetInfo(&avail, &total);
    printf("host buffer at %p: hipMallocAsync %s, %zu of %zu MiB free\n", host, hipGetErrorName(e), avail >> 20, total >> 20);
    fflush(stdout);
    _Exit(e != hipSuccess);
}
```

```
$ hipcc low.cpp -o low
$ ./low 124
host buffer at 0x7c00000: hipMallocAsync hipErrorOutOfMemory, 15608 of 16304 MiB free
$ ./low 128
host buffer at 0x8000000: hipMallocAsync hipSuccess, 15478 of 16304 MiB free
```

With a `malloc` buffer in a `-no-pie` program, 25 of 200 runs fail. `DEBUG_HIP_MEM_POOL_VMHEAP=0` avoids it.

**Request:** include the driver fix in the packaged amdgpu driver, and have the runtime avoid the refusal on kernels without it, or at least not report `EADDRINUSE` as out of memory.
````

Before posting: check whether the newest packaged amdgpu driver already has the v6.18 change; it could not be tested here, and the first request depends on it.

### For validators
- linux-gfx1201: to tell this failure from a full card, look for `Failed hsa_amd_vmem_handle_create! ... 4104` with `AMD_LOG_LEVEL=1` while plenty of memory is free. To provoke it, run the tests under `setarch -R`. `DEBUG_HIP_MEM_POOL_VMHEAP=0` avoids it, but it also changes the allocation path under test, so a validation run with it is not equivalent.

### For jeff
1. Post the draft report? A reproducer without Warp and the newer-ROCm runs, which question 2 of the validation above asked for, are now done.
2. Release-note caveat for 1.18? The failure needs a kernel driver without the v6.18 change and a non-position-independent Python, and it hits allocations during graph capture. It is not a defect in the port, and earlier release lines may be exposed too (not tested).
3. May this host get a kernel or amdgpu driver with the fix? That would confirm the fix and end these suite failures.

## Heartbeat 2026-12-23, evening (primary)

- Windows validation at e52e8c16 is running on the laptop (released to this line by the other session).
- gfx1201 false out-of-memory investigation collected (section above); the radix-sort comparison on gfx1100 is still running.
- gfx1250: the MI450 host still has one host-wide GPU process at about 50% busy; not dispatched.
- Slurm login node still in maintenance.

## Validation 2026-12-23 (windows-gfx1151, validator), e52e8c16

Radeon 8060S APU (gfx1151, 20 CUs), Windows 11, Python 3.12.10, ROCm 10.2.0 wheels (HIP 7.17), torch 2.15.0+rocm10.2.0 in the test venv. Fork clone checked out at `e52e8c16` (detached, `git lfs pull`, `git status --porcelain --untracked-files=no` empty before and after). Phase 4's scripts reused unchanged (`agent_space/w118win/`: `build_novs.sh`, `wheel.sh`, `smoke.sh`, `runfiles.sh`, `cppex.sh`, and `heldrun2.sh`, `heldrun.sh` less the large-copy and large-fill entries). Laptop rules kept: AC power, one GPU process at a time, per-file `timeout 900`, scratch and caches under `agent_space/w118win`, Display event 4101 count 0 before, after every file and at the end. CUDA no-regression gate: not run here (no CUDA toolkit on this host; the Linux validations carry it).

Delta since Phase 4 (`078091a5`..`e52e8c16`): `03b2533f` (sort.cu copy-back grid), `be309f82` (docstring), `e52e8c16` (test_peer_access in a subprocess; two devices needed, skips here).

| Area | Result at e52e8c16 | Phase 4 (67342f9f + docs 078091a5) |
|---|---|---|
| Build | `utils/timeit.sh warp-1.18 compile -- bash build_novs.sh` (vswhere path, no VS environment): "Warp build succeeded", 62 warning lines, no `redeclared without 'dllimport'` | same, 62 |
| warp.dll | 9,344,000 bytes, sha256 `195e961397a4550571b2160fad33bdd3bdbec981198baea56884feb10a80df5f` | same size, sha differs (sort.cu changed) |
| Wheel | `warp_lang-1.18.0+rocm10.2.amd0-py3-none-win_amd64.whl`, 34,990,623 bytes, sha256 `fde15206d994ec2989a2dd8678eb816a346678c5e39b3325946b27a977ebd34d`; installed warp.dll equals the build's; load check: banner "Warp 1.18.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", cuda:0 gfx1151, kernel result correct | 34,990,747 bytes |
| windows_import_library_smoke | `ctest` rc 0xc0000135 until the HIP runtime DLLs (amdhip64_7, rocm_kpack, hiprtc0717, hiprtc-builtins0717, amd_comgr) are copied beside the executable, then 1 of 1 passed | same behavior |
| Suite, per file, wheel, `-m 2` | 206 files, all rc=0 OK: **9442 tests, 177 skipped, 0 failures, 0 errors** | 9442 / 177 / 0 / 0 |
| Per-file comparison | identical (tests, skips, status) in every file; test_hip_alloc_cache.py: `test_peer_access` skipped "Requires two devices with memory pool access support" | |
| Held tests (alone) | 15 `test_large.py` tests OK, `test_examples.py` Ran 53 OK (231 s); 16 of 16 rc=0 | 17 + 53 + 4 copy + 1 fill |
| C++ examples (HIP, Ninja, clang) | 27 of 27 targets built; ctest 4 of 4 passed (cubin_launch_test, source_include_test, apic_visualization_smoke, apic_visualization_cpu_smoke) | same |

`Warp CUDA error` lines in the suite logs: 3 x 719 and 2 x 1 in test_launch/test_tape (provoked by passing tests, as Phase 4), plus 7 x 906 legacy-stream capture refusals in test_streams (`test_legacy_stream_wait_during_capture`, `test_readback_during_capture`, both OK; the same 906 lines 1.17's laptop suite had, Phase 4 happened to show none). No hipError, HSA_STATUS, memory access fault, traceback, timeout or Display 4101 in any log.

Not run, by the laptop rules: `test_tape_record_func_jacobi_cuda_0` and `test_tape_record_func_jacobi_capture_cuda_0` (about 200 back-to-back launches); `test_copy_large_stride_*` (4) and `test_fill_large_cuda_0` (about 8 GB); `test_large_arrays_cpu` and `test_large_arrays_cuda_0` (about 2.1 GiB allocations each). The 100-million-segment sort check of `03b2533f` is not in the Windows suite and was not run; its Linux evidence stands. `test_peer_access` itself needs two GPUs and skips here, so the subprocess change is exercised only by the Linux two-GPU sessions. `jargon.py --port warp-1.18` clean; the Windows documentation (`078091a5`) is in the head.

No question for jeff.

## Release wheel (Linux), e52e8c16

Built by a fleet job for jeff Daily on the MI355X host (Phase 6), following warp-1.17's "Release wheel (Linux), 01543347" adapted to 1.18. No lock, no state change, no fork change, no GitHub write. Scripts and logs kept outside the repository (job directory `rel/`).

- **Container runtime.** As 1.17: no docker or podman, so each image was fetched with `skopeo copy docker://... oci:...` and unpacked with `umoci raw unpack --rootless` (skopeo 1.13.3, umoci 0.4.7, proot 5.1.0, installed from apt): `quay.io/pypa/manylinux_2_28_x86_64:latest` (registry digest `sha256:70ef1f19865cfe172f19bc340a8937d119f29a00822803ae3f1880a6e5ae4de7`, a newer image than 1.17's; AlmaLinux 8.10, glibc 2.28, GCC 14.2.1 from gcc-toolset-14) and `ubuntu:22.04` (registry digest `sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f`, the same as 1.17's; 22.04.5).
  - The build ran under a native `sudo chroot --userspec=1001:1001` as the host user, with the image's own environment variables, `/dev/{null,zero,full,random,urandom,tty}` from `mknod`, and 1.17's two settings for the missing `/proc`: `LD_ORIGIN_PATH=<sdk>/lib/llvm/bin`, and `<sdk>/lib/llvm/bin` appended at the end of `PATH`. It succeeded on the first attempt.
  - The cp312 venv was created at `/w/venv` through a proot bind of `$FLEET_VENV/ml-cp312`, then moved into the rootfs at `/w/venv`. Paths inside the build are 1.17's (`/w/warp`, `/w/venv`, `/w/home`, `/w/out`).
- Source: fresh clone of AMD-Ecosystem/warp with `GIT_LFS_SKIP_SMUDGE=1`, detached at `e52e8c16fc25dbf1348823e1792c98b4789a32ca` (the tip of `origin/release/1.18.0.amd0`, checked again after the build). `git lfs pull`, then `git lfs fsck` printed "Git LFS fsck OK"; 72 LFS files; `git status --porcelain` empty. A copy went to `/w/warp` for the build; `git status --porcelain` is empty in both after it.
- Build, in the cp312 venv (Python 3.12.16) with `pip install "rocm[devel]==10.2.0" numpy build --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` (`rocm-sdk version` 10.2.0, numpy 2.5.5, build 1.6.1), 20:31:52 to 20:43:07 UTC on 2026-12-23:
```
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --no-rocm-rpath -j 48
python -m build --wheel -C--build-option=-Plinux-x86_64 -o /w/out
```
  The log shows "Warp build succeeded" and "Successfully built warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl". There were 13 device translation units (all 14 `.cu` files; `apic.cu` is included by `warp.cu`). Each compiled with the same 26 `--offload-arch` targets (gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250, gfx1250-strict, gfx908, gfx90a, gfx942, gfx950) and `--offload-compress`. The compiler warnings are all the existing `nodiscard` `hipError_t` ones (in `warp.cu` and `bvh_cubql.cu`; the log echoes those two compile commands a second time as "Output from:", they are not second compiles). The build also prints its "no ROCm-capable device" notice twice (no `/dev/kfd` in the chroot).
- Wheel: `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 44,644,207 bytes, **sha256 `07d816555f03f6f09d14cf0ac3d3676ef3fef181567a0232fd00e668833d6590`**, 624 members, WHEEL `Tag: py3-none-manylinux_2_28_x86_64`; zip integrity test clean.
- Checks (`auditwheel`, `readelf` and `objdump` from the manylinux image; the member checks with host Python):
  - `auditwheel show`: consistent with `linux_x86_64` only, because `libamdhip64.so.7` (hip_4.2 to hip_7.1 symbol versions) is external and comes from the `rocm` requirement. It constrains the tag to manylinux_2_27. `objdump -T`: the highest version is GLIBC_2.27 in both `warp.so` and `warp-clang.so`, and there is no GLIBCXX.
  - RUNPATH is `$ORIGIN` only on both libraries, with no RPATH. `warp.so` NEEDED: libamdhip64.so.7, libhiprtc.so.7, libpthread.so.0, libdl.so.2, librt.so.1, libm.so.6, libc.so.6, ld-linux-x86-64.so.2. `warp-clang.so`: the same without the two HIP libraries.
  - `warp/bin/warp.so.rocm` is 8 bytes, `\n10.2.0\n`. `warp.so` (18,054,056 bytes, sha256 `8125efc8f60383f951b2336615ae75679b1b63b3b4341b4ff970f5800c572f59`) has 13 compressed (CCOB) bundles and no uncompressed one; `warp-clang.so` is 69,145,856 bytes.
  - No CUDA library members: `libmathdx|nvjitlink|nvrtc|cudart|libcuda` match nothing. No build-path strings: a byte search of every member for `/w/warp`, `/w/home`, `/w/venv`, `/w/out`, `warp118`, `rel/w`, `rel/roots`, `_rocm_sdk_devel`, `/var/lib/jenkins` and `ml-cp312` found nothing.
  - METADATA: `Name: warp-lang`, `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`, `License: Apache-2.0`, and no `Environment :: GPU` classifier. License files: `LICENSE.md` plus the same 15 as 1.17 under `licenses/` (appdirs, asset_pixel_jpg, cubql, dlpack, fp16, Gaia, llvm, moller, nanovdb, packman, reproducible_floating_sums, svd, unittest_parallel, usd, windingnumber). There is no CUDA, NVRTC or libmathdx license in the wheel; the log's "adding license file" lines for those three are setuptools' listing, and `setup.py` keeps the files out.
- Phase 6 versioning proof at the head (clone at `e52e8c16`):
  - `cat VERSION.md` prints `1.18.0`.
  - `git grep -nE '^version: str = "[0-9]+\.[0-9]+\.[0-9]+"$' warp/config.py` prints `warp/config.py:87:version: str = "1.18.0"`.
  - `git grep -nE '^#define WP_VERSION_STRING "[0-9]+\.[0-9]+\.[0-9]+"$' warp/native/version.h` prints `warp/native/version.h:7:#define WP_VERSION_STRING "1.18.0"`.
  - `git grep -nE "[\"'][^\"']*rocm[0-9]" -- '*.py' '*.h' '*.cpp' '*.cu' ':!warp/tests'` is empty (exit 1). With the tests included, the same pattern matches only `warp/tests/test_version.py:77`, which shows the pattern works.
  - `_amd_revision: int = 0` is at `warp/config.py:464`. Wheel METADATA shows the label and the pin (above), and the banner below shows `ROCm 10.2`.
- Install and smoke test of that exact file (sha256 checked after the copy) in the `ubuntu:22.04` rootfs (Python 3.10.12 from apt), under `proot` with `/proc`, `/sys` and `/dev` bound. The apt step ran under `sudo chroot` instead of proot, which avoids the `python3-lib2to3`/`python3-distutils` postinst fix 1.17 needed. Settings: `ulimit -c 0`, the dispatcher's pin `HIP_VISIBLE_DEVICES=0` kept, fresh `WARP_CACHE_PATH=/tmp/wpcache`, clean venv at `$FLEET_VENV/u22-smoke` (mounted as `/s/venv`).
  - `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` brought rocm 10.2.0, rocm-sdk-core 10.2.0 and numpy 2.2.6.
  - `importlib.metadata.version("warp-lang")`, `warp.__version__` and `wp.config.version` are all `1.18.0+rocm10.2.amd0`.
  - Banner: "Warp 1.18.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17". The device is "AMD Instinct MI355X" (288 GiB, gfx950:sramecc+:xnack-, mempool enabled), and the kernel cache is `/tmp/wpcache/1.18.0+rocm10.2.amd0`.
  - A 2^20-element `axpy` kernel compiled in 571 ms and gave exact results (max abs error 0.0). The installed `warp.so` hashes the same as the wheel member (`8125efc8...`).
  - GPU: HIP device 0 is PCI `0000:75:00.0`, which is **amd-smi GPU 3**. `amd-smi process` listed no process on any of the 8 GPUs before the build; GPU 3 showed 0 % GFX and 283 MB used just before the smoke test, and no process, 0 % GFX and 283 MB just after it.
- Copy: `/var/lib/jenkins/fleet/shared/warp118-release/warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` with `SHA256SUMS` (`sha256sum -c` OK), in this fleet container on the MI355X host. 1.17's `warp117-release` directory is no longer in this container. No copies went to other hosts, and no "Release wheel suite" runs were dispatched.

No question for jeff from this job.
## Radix-sort intermittent, 1.17.0 vs 1.18 (linux-gfx1100)

2026-12-23, evidence session requested on behalf of jeff Daily (away until 2027-01-04). It answers the question of "Validation 2026-12-23 (linux-gfx1100, validator), e52e8c16": are the radix-sort bit-range failures new in 1.18, and do they follow the card? Fleet job `rx7900-20261223-103404-warp118-radix-gfx1100-prompt`, two AMD Radeon Pro W7800 48GB, dispatcher pin `HIP_VISIBLE_DEVICES=0,1`: HIP 0 is `43:00.0`, HIP 1 is `46:00.0`. No lock, no platform state change, no source edit, no fork push, no GitHub write.

**Not new in 1.18:** the released 1.17.0 failed the same float bit-range test in 1 of its 6 suites. 1.18 failed in 0 of 6 here (2 of 3 in the validation). **Not tied to one card:** the 1.17.0 failure was on HIP 1, the validation's two were on HIP 0. The counts are too small to compare rates between versions or cards. The failure did not reproduce in any narrowing run, so the cause is still unknown.

### Environment and build
- Job venv (Python 3.11.18), `rocm` and `rocm-sdk-devel` 10.2.0 already present (`python -m rocm_sdk version`), so not installed again. Added usd-core 26.11 and nlopt 2.11.0, then numpy 1.26.4 again.
- One clone, push URL `DISABLED`, two detached worktrees: `v1.17.0-amd0` (`015433477f221ca798ea0d8608a981a6c0f31249`) and `e52e8c16fc25dbf1348823e1792c98b4789a32ca`. `git lfs pull`, `git lfs fsck` OK. No modified tracked files after the builds.
- Both built with `build.sh` below, 40 warning lines each. gfx1100-only development wheels, not the release files.

| wheel | bytes | wheel sha256 | `warp.so` sha256 |
|---|---|---|---|
| `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` | 36,927,539 | `050504d79faae530ace317e16e62abcca468dc05a60d114b3acefd23bc2575c6` | `bdc155f8f9a9db036d641dcc9495d479d3a0ba4bef407a2e4f77c78bee7b48a6` |
| `warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` | 37,219,838 | `74031ac7243f2521106de382a68702da0c0de092747760859e2fe12a2fe0cc2b` | `8f66f7b6b58821e1808aff9879ee02bcd1eb5d22d4525a6e6f8defc3418169d2` |

- Each wheel unpacked with `pip install --no-deps --target agent_space/pkg/<tree>`, which is the whole `PYTHONPATH` of its runs. The unpacked `warp.so` equals the build's; `warp.__file__` and the banner (`ROCm 10.2, HIP runtime 7.17`) checked for both.

### One-GPU full default suite, 3 runs per version per card
`python -m warp.tests -s autodetect --maxjobs 8 --junit-report-xml <file>` through `run.sh`: one card visible, `ulimit -c 0`, `timeout -k 60 2400`, fresh `WARP_CACHE_PATH`, cwd `/tmp`. One suite at a time, nothing else of this job on either card, in the order of the table:
```
bash agent_space/series.sh 01 w117 0  02 w118 1  03 w117 1  04 w118 0  05 w118 0  06 w117 1  07 w118 1  08 w117 0  09 w117 0  10 w118 1  11 w117 1  12 w118 0
```

| run | version | card | tests, time | result | radix-sort failures: tests (subtests) | other failures |
|---|---|---|---|---|---|---|
| 1 | 1.17.0 | HIP 0 | 8744, 805.7 s (cold compiler cache) | OK (skipped=139) | 0 | 0 |
| 2 | 1.18 | HIP 1 | 9461, 861.4 s (cold compiler cache) | OK (skipped=148) | 0 | 0 |
| 3 | 1.17.0 | HIP 1 | 8744, 310.8 s | OK (skipped=139) | 0 | 0 |
| 4 | 1.18 | HIP 0 | 9461, 366.3 s | OK (skipped=148) | 0 | 0 |
| 5 | 1.18 | HIP 0 | 9461, 353.2 s | OK (skipped=148) | 0 | 0 |
| 6 | 1.17.0 | HIP 1 | 8744, 295.3 s | FAILED (failures=3, skipped=139) | **1 (2)** | 1 |
| 7 | 1.18 | HIP 1 | 9461, 345.0 s | OK (skipped=148) | 0 | 0 |
| 8 | 1.17.0 | HIP 0 | 8744, 310.5 s | OK (skipped=139) | 0 | 0 |
| 9 | 1.17.0 | HIP 0 | 8744, 305.2 s | OK (skipped=139) | 0 | 0 |
| 10 | 1.18 | HIP 1 | 9461, 334.4 s | OK (skipped=148) | 0 | 0 |
| 11 | 1.17.0 | HIP 1 | 8744, 340.8 s | OK (skipped=139) | 0 | 0 |
| 12 | 1.18 | HIP 0 | 9461, 354.8 s | OK (skipped=148) | 0 | 0 |

- Every run had the expected 13 `Warp CUDA error` lines (7 x 906, 3 x 719, 2 x 1, 1 x 2).
- Runs 1 and 2 were each version's first on this host's compiler cache (`~/.cache/comgr`): about 3300 to 3400 s of worker time went into GPU kernel compiles, against under 200 s in runs 3 and 4. They loaded the card differently from the rest, so 1.17.0 on HIP 0 and 1.18 on HIP 1 have two warm runs each, the other pairs three.
- 1.18's 148 skips against the validation's 145: three `TestCopy.test_copy_large_stride_*` cases skipped for "Insufficient free memory" (compared by test id for run 4). Same ids otherwise.

Failures of run 6 (1.17.0, HIP 1). The test uses a fixed seed (`np.random.default_rng(44)`; the key-width test uses 42), so the input is the same in every run:

| test, subtest | first wrong comparison |
|---|---|
| `TestUtils.test_radix_sort_pairs_float_bit_range_cuda_0`, float64, `count=2097155, begin_bit=63, end_bit=64` | values right, **192 of 2097155 keys wrong** (0.00916 %), max difference 4732709917836861147 in the bit patterns |
| the same test, float64, `count=2097155, begin_bit=3, end_bit=32` | 192 of 2097155 values wrong (0.00916 %), max difference 532415306; keys not compared (the values assertion comes first) |
| `TestCoreExamples.test_core.example_mesh_cuda_0` | the example's subprocess ended with return code -11 (segmentation fault) after it had started stepping |

- The "values right, keys wrong" pattern of the validation therefore also occurs with 1.17.0. The second subtest's largest difference is far above any valid index, so some of the wrong values are not indices at all: data was lost or overwritten, not just misordered. The validation's case was the full key range; both of these are partial ranges, which use the port's float path. So the failure is not limited to one of the two paths.
- `sort.cu` differs between the two versions only in the segmented sort; the radix sort code is the same.
- `example_mesh` ran alone 10 times on HIP 1 with 1.17.0 (`run.sh mesh<i> w117 1 60 -m warp.examples.core.example_mesh --device cuda:0 --stage-path <file> --num-frames 100`): 10 of 10 OK. Whether the segmentation fault is related to the sort failure is not known; the two tests overlapped in time.

### With the validation's suites added
Suites with at least one radix-sort failure, one GPU, at `e52e8c16` or 1.17.0:

| | HIP 0 | HIP 1 | total |
|---|---|---|---|
| 1.17.0 | 0 of 3 | 1 of 3 | 1 of 6 |
| 1.18 (this session) | 0 of 3 | 0 of 3 | 0 of 6 |
| 1.18 (validation; one of its HIP 0 suites had 12 workers) | 2 of 2 | 0 of 1 | 2 of 3 |
| total | 2 of 8 | 1 of 7 | 3 of 15 |

Fisher's exact test finds no difference between versions (1 of 6 against 2 of 9) or cards (2 of 8 against 1 of 7), p = 1 for both. That means the sample cannot show one, not that the rates are equal. 0 of 6 still allows a per-suite rate of up to 39 % (95 %, one-sided), so it does not show that 1.18 is better.

### Narrowing: not reproduced
Each row ran on one card, with everything in the row on that same card.

| label | version, card | what looped | load beside it | result |
|---|---|---|---|---|
| n1_alone | 1.17.0, HIP 1 | `probe.py`, 50 s | none | 5056 sorts, 0 wrong |
| n2_probes | 1.17.0, HIP 1 | `probe.py`, 50 s | three more probes | 10272 sorts in all, 0 wrong |
| n3_suite | 1.17.0, HIP 1 | `probe.py`, 290 s | full suite, 8 workers | 9680 sorts, 0 wrong; suite 438.7 s, OK (skipped=139) |
| n4_suite | 1.18, HIP 0 | `probe.py`, 330 s | full suite, 8 workers | 11632 sorts, 0 wrong; suite stopped (below) |
| u1_alone | 1.17.0, HIP 1 | the whole `TestUtils` class, 50 s | none | 5 rounds of 94 tests, 0 failures |
| u2_suite | 1.17.0, HIP 1 | the whole `TestUtils` class, 270 s | full suite, 7 workers | 21 rounds, 0 failures; suite 382.2 s, OK (skipped=139) |
| u3_suite | 1.18, HIP 0 | the whole `TestUtils` class, 270 s | full suite, 7 workers | 21 rounds of 115 tests, 0 failures; suite stopped (below) |
| f1 | 1.17.0, HIP 1 | the three bit-range tests, two processes, 90 s | `test_fem*.py`, 6 workers | 38 rounds, 0 failures; 117 FEM tests OK |
| f2 | 1.18, HIP 0 | same, 75 s | same | 30 rounds, 0 failures; 156 FEM tests OK |
| f3 | 1.18, HIP 1 | same, 75 s | same | 30 rounds, 0 failures; 156 FEM tests OK |
| f4 | 1.17.0, HIP 0 | same, 75 s | same | 31 rounds, 0 failures; 117 FEM tests OK |

- `probe.py` uses the same data recipe as the two tests, at `1 << 20` and `(1 << 21) + 3` elements (the sizes that failed), with 16 key-type and bit-range cases; it does not include run 6's two ranges (63 to 64, 3 to 32). The `TestUtils` and FEM rows run the tests themselves, so they do. On a failure the probe would have re-read the arrays to tell a bad readback from a bad sort; it never fired, so that question is open.
- The failing tests ran many more times beside a suite here than inside the 12 suites, without a failure. So a separate process on the same loaded card is not enough to trigger it at a rate these runs can see. A plausible reason is that the state of the suite's own worker process matters (what ran earlier in it), but this is not tested.
- **Two suites stopped, not counted:** the n4 and u3 suites (both 1.18 on HIP 0, with an extra process) did not finish in time. n4 had dropped to about 86 cases a minute, the host slowdown of porting session 6, and was stopped at 5369 passed cases. u3 was stopped after about 10 minutes at 7324 passed cases; its pace was not measured, so the same cause is only likely. No failure in either. Their probe and `TestUtils` loops had already finished. The slowdown stayed on the card: right after n4, `test_streams.py` took 40.7 s on HIP 0 and 4.2 s on HIP 1, then 4.3 s on HIP 0 about 15 s later. The two such suites with 1.17.0 on HIP 1 finished; version and card were not varied separately, so this does not say which matters.

### For jeff (none blocks the record)
1. The released 1.17.0 has this failure too, so it gives no reason to hold 1.18 as a regression. It is still a wrong result from a plain sort under load, on gfx942 and gfx1100. Do you want it chased as its own item? The next step I would take is to repeat full suites with a test-side check that re-reads the arrays on a mismatch, because only full suites have shown it (about 6 minutes each here, 3 failures in 15).
2. Should the `example_mesh` segmentation fault (once, 1.17.0) be tracked? I registered no deferral for either.

### Scripts
`agent_space/build.sh`:
```bash
#!/bin/bash
# build.sh <tree>: library, then wheel
set -e
P=$FLEET_VENV/bin/python; R=$($P -m rocm_sdk path --root)
unset PYTHONPATH
cd "$(dirname "$0")/$1"
$P build_lib.py --rocm-path "$R" --hip-arch gfx1100 -j 32 --no-rocm-rpath
$P -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64
```

`agent_space/run.sh`:
```bash
#!/bin/bash
# run.sh <label> <w117|w118> <card> <seconds> <python args...>: unpacked wheel, cwd outside the trees, fresh kernel cache.
label=$1; w=$2; card=$3; secs=$4; shift 4
A=$(cd "$(dirname "$0")" && pwd)
ulimit -c 0
export PYTHONPATH=$A/pkg/$w HIP_VISIBLE_DEVICES=$card
export WARP_CACHE_PATH=$(mktemp -d "$A/cache/$label.XXXX")
cd /tmp
{ date -Is; uptime; rocm-smi --showuse | grep 'use (%)'; amd-smi process; } > "$A/logs/$label.pre" 2>&1
timeout -k 60 "$secs" "$FLEET_VENV/bin/python" "$@" > "$A/logs/$label.log" 2>&1
rc=$?
{ date -Is; uptime; rocm-smi --showuse | grep 'use (%)'; } > "$A/logs/$label.post" 2>&1
rm -rf "$WARP_CACHE_PATH"
echo "$label rc=$rc $(date +%T)"
exit $rc
```

`agent_space/series.sh`:
```bash
#!/bin/bash
# series.sh <run number> <w117|w118> <card> ...: one-GPU full default suites, one after the other.
A=$(cd "$(dirname "$0")" && pwd)
while [ $# -ge 3 ]; do
  l=s$1_$2_g$3
  bash $A/run.sh $l $2 $3 2400 -m warp.tests -s autodetect --maxjobs 8 --junit-report-xml $A/logs/$l.xml
  python3 -I $A/fails.py $A/logs/$l
  shift 3
done
```

`agent_space/fails.py`:
```python
# fails.py <log prefix>...: summary line, error-line counts and every failure entry of a suite log.
import re, sys, collections
for p in sys.argv[1:]:
    t = open(p + ".log", errors="replace").read()
    print("==", p.split("/")[-1], re.findall(r"^Ran .*$", t, re.M)[-1:], re.findall(r"^(?:OK|FAILED).*$", t, re.M)[-1:],
          dict(collections.Counter(re.findall(r"Warp CUDA error (\d+)", t))))
    for b in t.split("=" * 70 + "\n")[1:]:
        head = b.split("\n", 1)[0]
        info = [l.strip() for l in b.split("\n") if re.match(r"(Mismatched|Max abs|AssertionError|\w*Error:|.*test_\w+\.py\", line)", l.strip())]
        nxt = re.findall(r"test_utils\.py\", line \d+.*\n\s*(.*)", b)
        print("  FAIL", head[:330]); print("      ", " | ".join(info)[:500]); print("      ", nxt[-1:])
```

`agent_space/probe.py`:
```python
# probe.py <seconds> <outdir>: the data and bit ranges of the two bit-range tests at their two largest sizes, in a loop.
# A wrong sort is classified before anything else touches the arrays: read back again (a lost readback turns right),
# compare the key multiset with the input (a lost upload or pass changes it), and check that values is a permutation.
import json, os, sys, time
import numpy as np
import warp as wp
from warp.tests.test_utils import _radix_sort_bits as radix_bits

secs, out = float(sys.argv[1]), sys.argv[2]
wp.init()
dev = wp.get_device("cuda:0")
cases = []
rng = np.random.default_rng(42)
for kt, nt, w in ((wp.int32, np.int32, 32), (wp.uint32, np.uint32, 32), (wp.int64, np.int64, 64), (wp.uint64, np.uint64, 64)):
    n = 1 << 20
    info = np.iinfo(nt)
    k = rng.integers(info.min, info.max, n, dtype=nt, endpoint=True)
    k[rng.integers(0, n, n // 8)] = k[0]
    cases += [(kt, k, w, b, w) for b in (1, w // 2)]
rng = np.random.default_rng(44)
for kt, nt, w in ((wp.float32, np.float32, 32), (wp.float64, np.float64, 64)):
    for n in (1 << 20, (1 << 21) + 3):
        k = (rng.standard_normal(n) * 10.0 ** rng.integers(-6, 6, n)).astype(nt)
        k[rng.integers(0, n, n // 8)] = k[0]
        cases += [(kt, k, w, 0, w), (kt, k, w, w // 2, w)]
prep = []
for kt, k, w, b, e in cases:
    u = np.uint32 if w == 32 else np.uint64
    o = np.argsort((radix_bits(k, w, negative_zero_is_zero=True) >> u(b)) & u((1 << (e - b)) - 1), kind="stable").astype(np.int32)
    prep.append((kt, k, u, b, e, o, k[o].view(u)))
print("READY", len(prep), "cases", flush=True)

def runs(bad):
    i = np.flatnonzero(bad)
    if not i.size: return None
    r = np.split(i, np.flatnonzero(np.diff(i) > 64) + 1)
    return {"wrong": int(i.size), "first": int(i[0]), "last": int(i[-1]), "runs": len(r), "largest_run": int(max(len(x) for x in r))}

sorts = bad = 0
end = time.time() + secs
while time.time() < end:
    for kt, k, u, b, e, o, ks in prep:
        n = k.size
        a = np.zeros(2 * n, dtype=k.dtype); a[:n] = k
        v = np.zeros(2 * n, dtype=np.int32); v[:n] = np.arange(n, dtype=np.int32)
        wk, wv = wp.array(a, dtype=kt, device=dev), wp.array(v, dtype=int, device=dev)
        wp.utils.radix_sort_pairs(wk, wv, n, begin_bit=b, end_bit=e)
        gv = wv.numpy()[:n].copy(); gk = wk.numpy()[:n].view(u).copy()
        sorts += 1
        if np.array_equal(gv, o) and np.array_equal(gk, ks): continue
        bad += 1
        gv2 = wv.numpy()[:n].copy(); gk2 = wk.numpy()[:n].view(u).copy()
        ok = (gv >= 0) & (gv < n)
        rec = dict(t=time.strftime("%T"), key=kt.__name__, count=n, begin=b, end=e, values=runs(gv != o), keys=runs(gk != ks),
                   reread_values=runs(gv2 != o), reread_keys=runs(gk2 != ks), values_is_permutation=bool(np.array_equal(np.sort(gv), np.arange(n))),
                   keys_multiset_same=bool(np.array_equal(np.sort(gk), np.sort(ks))), keys_follow_values=bool(ok.all() and np.array_equal(k[gv].view(u), gk)))
        print("BAD", json.dumps(rec), flush=True)
        np.savez_compressed(os.path.join(out, f"bad_{os.getpid()}_{bad}.npz"), gv=gv, gk=gk, o=o, ks=ks)
print("PROBE sorts", sorts, "bad", bad, flush=True)
```

`agent_space/narrow.sh`:
```bash
#!/bin/bash
# narrow.sh <label> <w117|w118> <card> <probe seconds> <load: none|probes|suite>: the probe on one card, under a chosen load on the same card.
A=$(cd "$(dirname "$0")" && pwd); l=$1; w=$2; c=$3; s=$4
mkdir -p $A/bad/$l
case $5 in
  suite) bash $A/run.sh ${l}_suite $w $c 2400 -m warp.tests -s autodetect --maxjobs 8 --junit-report-xml $A/logs/${l}_suite.xml & ;;
  probes) for i in 1 2 3; do bash $A/run.sh ${l}_p$i $w $c $((s+120)) $A/probe.py $s $A/bad/$l & done ;;
esac
bash $A/run.sh ${l}_p0 $w $c $((s+120)) $A/probe.py $s $A/bad/$l
wait
grep -hE '^(BAD|PROBE)' $A/logs/${l}_p?.log
[ $5 = suite ] && python3 -I $A/fails.py $A/logs/${l}_suite
true
```

`agent_space/utilsloop.py`:
```python
# utilsloop.py <seconds>: the whole TestUtils class in one process, in the suite's order, again and again.
import re, sys, time, unittest
import warp.tests.test_utils as m
end = time.time() + float(sys.argv[1]); n = bad = 0
while time.time() < end:
    r = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w")).run(unittest.defaultTestLoader.loadTestsFromTestCase(m.TestUtils))
    n += 1; bad += not r.wasSuccessful()
    for t, e in r.failures + r.errors:
        print("BAD", time.strftime("%T"), "round", n, str(t).replace("\n", " ")[-200:], re.findall(r"assert_array_equal.*|Mismatched.*|\w+Error: .+", e), flush=True)
print("UTILS rounds", n, "bad rounds", bad, "tests per round", r.testsRun, flush=True)
```

`agent_space/bitload.py`:
```python
# bitload.py <seconds>: loop the bit-range sort tests of cuda:0 in one process, printing every failure.
import re, sys, time, unittest
import warp.tests.test_utils as m
names = [n for n in unittest.defaultTestLoader.getTestCaseNames(m.TestUtils) if "bit_range" in n and n.endswith("cuda_0") and "error" not in n]
end = time.time() + float(sys.argv[1]); n = bad = 0
while time.time() < end:
    r = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w")).run(unittest.TestSuite(map(m.TestUtils, names)))
    n += 1; bad += not r.wasSuccessful()
    for t, e in r.failures + r.errors:
        print("BAD", time.strftime("%T"), "round", n, str(t).replace("\n", " ")[-200:], re.findall(r"assert_array_equal.*|Mismatched.*|\w+Error: .+", e), flush=True)
print("BITLOAD rounds", n, "bad rounds", bad, len(names), "tests", flush=True)
```

`agent_space/femload.sh`:
```bash
#!/bin/bash
# femload.sh <label> <w117|w118> <card> <seconds>: two processes loop the bit-range tests beside the FEM test files (6 workers), same card.
A=$(cd "$(dirname "$0")" && pwd)
bash $A/run.sh $1_fem $2 $3 400 -m warp.tests -s autodetect -p "test_fem*.py" --maxjobs 6 --junit-report-xml $A/logs/$1_fem.xml &
for i in 1 2; do bash $A/run.sh $1_b$i $2 $3 $(($4+100)) $A/bitload.py $4 & done; wait
grep -hE '^(BAD|BITLOAD)' $A/logs/$1_b?.log; python3 -I $A/fails.py $A/logs/$1_fem
```

`narrowu.sh` is `narrow.sh` with `utilsloop.py $s` in place of `probe.py $s $A/bad/$l` and `--maxjobs 7`. Rows n1 to n4 are `narrow.sh <label> <tree> <card> <seconds> <none|probes|suite>`, u1 to u3 the same with `narrowu.sh`, f1 to f4 `femload.sh <label> <tree> <card> <seconds>`.

## Release wheel (Windows), e52e8c16

Built 2026-12-23 on windows-gfx1151 at jeff Daily's request (Phase 6), following warp-1.17's "Release wheel (Windows), 01543347" adapted to 1.18. No lock, state change, fork change or GitHub write.

- Source: neutral build directory `D:\Develop\warp` (the 1.17 release clone, previously at `01543347`), `git fetch origin`, then detached at `e52e8c16fc25dbf1348823e1792c98b4789a32ca` (verified as the tip of `origin/release/1.18.0.amd0`). `git clean -fdx` removed the 1.17 build outputs (51 entries; nothing tracked was touched). `git lfs pull`: 72 LFS files, all present; `git lfs fsck` OK. The four git-lfs hooks (post-checkout, post-commit, post-merge, pre-push) that the checkout reinstalled were removed. `VERSION.md` = `1.18.0`, `warp/config.py:87` `version: str = "1.18.0"`, `_amd_revision: int = 0` at `warp/config.py:464`. `git status --porcelain` was empty before the build, after it and after the smoke test.
- Environment: the Phase 4 build venv `agent_space/w118win/bvenv` first on PATH (rocm-sdk-devel 10.2.0, rocm-sdk-core 10.2.0, build 1.6.1), Python 3.12.10, MSVC 14.44.35207 from the session's pre-configured environment (Build Tools 2022, as 1.17). TEMP/TMP, pip cache and kernel caches under `agent_space/release-1.18/`, packman root `agent_space/w118win/packman`, `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` = `agent_space/w118win/win-ca.pem`. Scripts in `agent_space/release-1.18/` (env.sh, build.sh, check.py, c2.py, c3.py, bund.py, smoke.py; copied from release-1.17 with names and the forbidden list updated; not committed). D: had 21 GB free before the build.
- Commands, in `D:\Develop\warp`: `python build_lib.py -j 8` ("Warp build succeeded"; warp-clang compile 11 s, device build 1219 s, 12:28 to 12:49), then `python -m build --wheel -C--build-option=-Pwindows-x86_64 --outdir D:/Develop/release-assets/warp-1.18/win` ("Successfully built"), then `sha256sum` into `SHA256SUMS`. No `/FORCE` in the log.
- File: `D:\Develop\release-assets\warp-1.18\win\warp_lang-1.18.0+rocm10.2.amd0-py3-none-win_amd64.whl`, **40,143,473 bytes, sha256 `198cd7c72adfc0f681ad1512168ab8ef4580ae39e44b5c81a4eb04ea6ef0b481`**, tag `py3-none-win_amd64`. `SHA256SUMS` beside it; `sha256sum -c` OK after the smoke test.
- Targets: build_lib reports 22 AMD GPU targets (gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a). All 13 device compiles (bvh, bvh_cubql, deterministic, hashgrid, mesh, reduce, runlength_encode, scan, sort, sparse, volume, volume_builder, warp) carry the 22 `--offload-arch` flags, `--offload-compress` and `-fmacro-prefix-map="D:\Develop\warp\="` (the log has 15 command lines because the bvh_cubql and warp compiles are echoed again under "Output from" with their warnings). warp.dll 14,587,904 bytes, sha256 `8d27ef1c17776a770c23121ba50b2c5a76beb3acb345cfb82614471e66cf112a`: 13 compressed bundles (CCOB v3, method 1 = zstd), 0 uncompressed; each extracted and listed with `clang-offload-bundler --list --type=o` (from bvenv): all 13 hold the same 22 `hipv4-amdgcn-amd-amdhsa--gfx*` targets, the list above. warp-clang.dll 61,046,784 bytes, sha256 `cd9672c29dcd8a6400c946a2b5cedaee4c0adfce2252b71fc22b1b9eeb4876d0` (its one `CCOB` and one `__CLANG_OFFLOAD_BUNDLE__` byte match are LLVM's own magic-string constants, as in 1.17).
- METADATA: Name warp-lang, `Version: 1.18.0+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`, License Apache-2.0, no NVIDIA/CUDA classifiers. License files: LICENSE.md plus the same 15 `licenses/` files as 1.17 (appdirs, asset_pixel_jpg, cubql, dlpack, fp16, Gaia, llvm, moller, nanovdb, packman, reproducible_floating_sums, svd, unittest_parallel, usd, windingnumber). 626 members; no libmathdx, nvJitLink, nvrtc or cudart member. `warp/bin/` holds warp-clang.dll, warp-clang.lib (5,112 bytes), warp.dll, warp.dll.rocm, warp.lib (613,252 bytes). The two import libraries are new relative to 1.17 and come from upstream: `setup.py` lists `(".dll", ".lib")` for Windows platforms and the four files at lines 218-221, added by upstream `4c281cffa` "Support native Windows linking from wheels [GH-1888]"; the Phase 4 wheel had the same five files.
- `warp/bin/warp.dll.rocm` = `'\n10.2.0\n'`.
- Path check (forbidden list `agent_space`, `moat`, `jdaily`, `w117`, `w118`, `wt-warp`, `release-1.16`, `release-1.17`, `release-1.18`): no case-sensitive hit in any member, the `.lib` files included; the only case-insensitive hit is `moat` in `warp/tests/assets/pixel.npy` (binary noise, as in 1.14 to 1.17). Every printable string containing `:\` in warp.dll that is a path (101 `:\` byte pairs, the rest binary noise): `D:\Develop\warp\warp\native/cpu_block_runtime.cpp`, `D:\Develop\warp\warp\native/cuda_util.cpp`, `D:\Develop\warp\warp\native/texture.cpp`, `D:\Develop\warp\warp\native\cuda_util.h`. These are the four expected MSVC `__FILE__` strings, all under `D:\Develop\warp\`: 1.17's three plus `cpu_block_runtime.cpp`, new in 1.18. No `agent_space`, no `_rocm_sdk_devel`, no UTF-16 `D:\` or `Develop`. warp-clang.dll: no checkout path; its only path-like string is the upstream LLVM literal `C:\Temp`.
- `dumpbin /dependents` (MSVC 14.44): warp.dll -> `amdhip64_7.dll`, `hiprtc0717.dll`, `KERNEL32.dll`; warp-clang.dll -> ntdll, ADVAPI32, ole32, SHELL32, KERNEL32.
- Smoke test of that exact file: new venv `D:\Develop\release-assets\warp-1.18\wv` (Python 3.12.10), `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple`; pip pulled rocm 10.2.0, rocm-sdk-core 10.2.0 (830 MB) and numpy 2.5.5. `agent_space/w118win/foreign.sh` empty before the GPU run (and the build had finished); cwd outside the tree, `ulimit -c 0`, private kernel cache (removed after). `importlib.metadata.version("warp-lang")` = `wp.__version__` = `wp.config.version` = `1.18.0+rocm10.2.amd0`. Banner "Warp 1.18.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", `cuda:0` "AMD Radeon(TM) 8060S Graphics" (105 GiB, gfx1151, mempool enabled). Installed warp.dll sha256 = wheel member (`8d27ef1c...112a`). amdhip64_7.dll, amd_comgr.dll, hiprtc0717.dll and rocm_kpack.dll load from `wv\Lib\site-packages\_rocm_sdk_core\bin`, none from System32. saxpy kernel (4096 floats) on cuda:0, compiled in 872 ms: max abs diff 0.0, sum 16777216 = expected, **SMOKE PASS**. No stress loop, test suite or large-memory test run.
- Cleanup: TEMP, pip cache, kernel caches, the extracted DLLs and bundles removed; wheel, SHA256SUMS, the smoke venv `wv`, scripts and logs kept. `D:\Develop\warp` (release clone at e52e8c16, build outputs untracked) kept. D: has 17 GB free afterwards.

## Release wheel suite (linux-gfx942), 07d81655

2026-12-23, requested by jeff Daily (away until 2027-01-04): the full suite from the Linux release wheel ("Release wheel (Linux), e52e8c16"), following warp-1.17's "Release wheel suite (linux-gfx1100), 3f1041ff" and its gfx942 counterpart. Fleet job `mi300-20261223-124610-warp118-relsuite-prompt`; `orient.sh` was used only to sync. No lock was taken, no platform state changed, there was no fork change (no warp clone in this job) and no GitHub write beyond this branch's push. One AMD Instinct MI300X (`gfx942:sramecc+:xnack-`, 192 GiB), amdgpu 6.16.13.

**Result: pass, with one known intermittent.** The full suite ran 9459 tests: FAILED (failures=1, skipped=162). The failure is a #16355 pool-off copy, which passed alone 3 of 3. The debug-mode tile run ran 1020 tests, OK (skipped=17), identical per test to the e52e8c16 validation's one-GPU run.

### Wheel and install
- `sha256sum /var/lib/jenkins/fleet/shared/warp118-release/warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` printed `07d816555f03f6f09d14cf0ac3d3676ef3fef181567a0232fd00e668833d6590`, the expected value (44,644,207 bytes). The file was used in place, not copied or modified.
- Fresh job-private venv `$FLEET_VENV/wheel-suite` (Python 3.11.18, `python3 -m venv`). Install: `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx942]==10.2.0" numpy==1.26.4 usd-core pillow` (1.16's gfx942 extras), then `pip install --no-deps <wheel>`. `pip check` was clean. Versions: warp-lang 1.18.0+rocm10.2.amd0; rocm, rocm-sdk-core, rocm-sdk-libraries and rocm-sdk-device-gfx942 10.2.0; numpy 1.26.4; usd-core 26.11; Pillow 13.0.0. No devel package, torch, JAX, matplotlib, psutil, ml_dtypes or nlopt.
- Installed `warp/bin` against the wheel members (`unzip -p <wheel> warp/bin/<f> | sha256sum`), equal on both sides: `warp.so` `8125efc8f60383f951b2336615ae75679b1b63b3b4341b4ff970f5800c572f59` (18,054,056 bytes, as recorded for the release wheel), `warp-clang.so` `e3a5bab5868a6b8186eb1114c6bc81d02fab76079312ebf69532c57963168089` (69,145,856), `warp.so.rocm` `4d83404a...74d8` (8 bytes).
- With `python -I` from a cwd outside any checkout: `importlib.metadata.version("warp-lang")`, `warp.__version__` and `warp.config.version` all print `1.18.0+rocm10.2.amd0`, and `warp.__file__` is in the venv's site-packages. Banner: "Warp 1.18.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", `"cuda:0" : "AMD Instinct MI300X HF" (192 GiB, gfx942:sramecc+:xnack-, mempool enabled)`. A 2^20-element array round trip on cuda:0 returned exact values.

### Environment
- The dispatcher pin `HIP_VISIBLE_DEVICES=2` was kept: PCI `38:00.0`, amd-smi GPU 2. `amd-smi process -g 2` showed no process before and after every run; 0 % GFX and 283 MB VRAM used before each suite.
- Every run used `ulimit -c 0`, a fresh `WARP_CACHE_PATH` under `/tmp` (deleted afterwards), no `PYTHONPATH`, `python -I` and a `timeout -k 60` backstop that never fired. GPU runs went one at a time through `<job>/rwrun/run.sh` (not committed), the two suites also under `utils/timeit.sh warp-1.18 test`. Host load average was 1.1 at the start of the full run and 5.8 at its end.

### Runs
| run | result |
|---|---|
| `python -I -m warp.tests -s autodetect --maxjobs 16 --junit-report-xml full.xml` | **Ran 9459 tests in 470.5 s, FAILED (failures=1, skipped=162)**; junit: 9296 pass, 162 skip, 1 fail, 0 error; 13 `Warp CUDA error` lines |
| `python -I suite.py -s autodetect --warp-debug -p "test_tile*.py" --maxjobs 8 --junit-report-xml tiledbg.xml` | **Ran 1020 tests in 340.7 s, OK (skipped=17)**, 0 `Warp CUDA error` lines |

- `--maxjobs` 16 and 8 are the e52e8c16 validation's values on this host. `suite.py` is that validation's, unchanged: `python -m warp.tests` without `test_tile_struct_constructor_assign_stack_cpu`, whose upstream CPU-only debug assertion aborts its worker ("For validators", deferral `warp-cpu-blocks-debug-broadcast-assert`). So that one case has no debug-mode run here; it passes in the default-mode suite.
- **Reference for the full suite.** The e52e8c16 validation ran no one-GPU full suite on this host (its full suite is two-GPU, 13767). The one-GPU count is from "Validation 2026-12-23 (linux-gfx942, validator), be309f82": 9459, failures=1, skipped=153. `be309f82..e52e8c16` changes only one test file.
  - Against that one-GPU junit: the same 9459 ids. Eleven differ in status. Nine pass there and skip here because this venv lacks a package: 5 `TestBf16MlDtypes` (ml_dtypes), 3 `test_copy_large_stride_*` (psutil) and `example_cantilever_topology_optimization_cuda_0` (NLopt). That accounts for 153 -> 162. The other two are each run's own pool-off copy failure.
  - Against the e52e8c16 two-GPU `full2.xml`: no id is new here, and all 4308 ids missing here are two-device variants (`cuda_1`, `Stream1`, `cuda1`). Besides the nine package skips, nine shared cases skip here because they need two devices, and the only other differences are intermittent failures on one side or the other.
- Debug tiles against the validation's `tiledebug_g0.xml`: identical, 1020 ids, 1003 pass, 17 skip (12 MathDx, 4 over 64 KiB of shared memory, 1 NVRTC).
- Error lines in the full run, the usual one-GPU set: 7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory`. No segfault or core.
- Time: the largest summed testcase times were TestFemExamples 422.2 s, TestCoreExamples 318.4 s, TestLarge 276.8 s and TestFemShape 242.9 s.

### The failure (known intermittent)
- `TestAsync.test_copy_i2f_h2d_SrcPoolOff_DstPoolOff_NoStream_NoGrad_NoGraph_AccessNone`: 125184 of 1000000 elements (12.5 %) wrong in a pool-off destination, reading 0 at the start of the array. This is the #16355 signature. It is a host-to-device copy; porting session 1 (`c2f_h2d`, 24.6 %) and warp-1.16 (`fi2fi_h2d`, 12.5 %) recorded that direction before, both in two-GPU suites. This is an `h2d` case in a one-GPU suite.
- Alone, 3 runs (`python -I -m unittest -v warp.tests.cuda.test_async.TestAsync.<name>`): OK each time.
- As extra evidence, all one-GPU `h2d` and `d2d` pool-off copies (`python -I -m unittest -k '*_h2d_*PoolOff*' -k '*_d2d_*PoolOff*' warp.tests.cuda.test_async`), 3 runs: Ran 1624, OK, 0 error lines, 25 s each.
- The suite-load `can_access` case: `test_devices_can_access_self_cuda_1` does not exist with one GPU. Its `cuda_0` form passed in the suite and alone 3 of 3.
- The other known intermittents passed in the suite: the 8 `*bit_range*` cases, `test_array_runtime_zero_step_*`, `test_texture_sample_rejects_32bit_int_*`, `test_cuda_shared_tile_oob_reports_tile_index_cuda_0` and `test_no_reuse_across_streams_cuda_0`.

### Cleanup
Every process exited on its own; nothing was killed. Logs, junit XMLs, `run.sh`, `suite.py` and `cmp.py` are in `<job>/rwrun/` (container-local). The venv was kept with the job.

No question for jeff from this job.

## Release wheel suite (linux-gfx1100), 07d81655

2026-12-23, requested by jeff Daily (away until 2027-01-04): the full suite from the Linux release wheel ("Release wheel (Linux), e52e8c16"), following warp-1.17's "Release wheel suite (linux-gfx1100), 3f1041ff". Fleet job `rx7900-20261223-124614-warp118-relsuite-prompt`; `orient.sh` was used only to sync. No lock was taken, no platform state changed, there was no fork change (no warp clone in this job) and no GitHub write beyond this branch's push. One AMD Radeon Pro W7800 48GB (gfx1100, wave32).

**Result: pass.** The full suite ran 9461 tests, OK (skipped=143): 9318 pass, 0 fail, 0 error. The debug-mode tile run ran 992, OK (skipped=17), plus 28 of the 29 `test_tile_struct.py` cases, OK. No known intermittent failed.

### Wheel and install
- `sha256sum /var/lib/jenkins/fleet/shared/warp118-release/warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` printed `07d816555f03f6f09d14cf0ac3d3676ef3fef181567a0232fd00e668833d6590`, the expected value (44,644,207 bytes). The file was used in place, not copied or modified.
- Fresh job-private venv `$FLEET_VENV/wheel-suite` (Python 3.11.18, `python -m venv`). Install: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,device-gfx1100]==10.2.0" numpy==1.26.4 usd-core "blosc>=1.11.1" "matplotlib>=3.7.5" "pillow>=10.4.0" "psutil>=7.1.0" "pyglet>=2.1.9" ml_dtypes nlopt`, then `pip install --no-deps <wheel>`. These are 1.16's extras plus `nlopt`, which 1.18's `examples` extra lists and `example_cantilever_topology_optimization` needs. `pip check` was clean. Versions: warp-lang 1.18.0+rocm10.2.amd0; rocm, rocm-sdk-core, rocm-sdk-libraries and rocm-sdk-device-gfx1100 10.2.0; numpy 1.26.4; usd-core 26.11; matplotlib 3.11.2; Pillow 13.0.0; psutil 7.2.2; blosc 1.11.4; pyglet 2.1.19; ml_dtypes 0.5.4; nlopt 2.7.1. No rocm-sdk-devel, torch or JAX.
- Installed `warp/bin` against the wheel members (`unzip -p <wheel> warp/bin/<f> | sha256sum`), equal on both sides: `warp.so` `8125efc8f60383f951b2336615ae75679b1b63b3b4341b4ff970f5800c572f59` (18,054,056 bytes), `warp-clang.so` `e3a5bab5868a6b8186eb1114c6bc81d02fab76079312ebf69532c57963168089` (69,145,856), `warp.so.rocm` `4d83404a...74d8` (8 bytes).
- With `python -I` from a cwd outside any checkout: `importlib.metadata.version("warp-lang")`, `warp.__version__` and `warp.config.version` all print `1.18.0+rocm10.2.amd0`, and `warp.__file__` is in the venv's site-packages. Banner: "Warp 1.18.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", `"cuda:0" : "AMD Radeon Pro W7800 48GB" (45 GiB, gfx1100, mempool enabled)`. A 2^20-element array round trip and an `axpy` kernel on cuda:0 gave exact values.

### Environment
- The dispatcher pin `HIP_VISIBLE_DEVICES=2` was kept: PCI `23:00.0`, **amd-smi GPU 0**. The e52e8c16 validation used the other two cards, `43:00.0` and `46:00.0`. `amd-smi process -g 0` showed no process before the full suite, after it, and after the debug run.
- Every run used `ulimit -c 0`, a fresh `WARP_CACHE_PATH` under `/tmp` (deleted afterwards), no `PYTHONPATH`, `python -I` and a `timeout -k 60` backstop that never fired. The full suite had the card to itself; the two debug runs ran side by side (7 workers and 1 process). The suites went through `utils/timeit.sh warp-1.18 test`.
- `test_streams.py` took 5.4 s just before the full suite (31 OK, skipped=3), so the host was not in its slow state. Another job was using a different card when this one started. Load average (1 minute) was 6.3 when the full suite started and 2.1 when it ended.

### Runs
| run | result |
|---|---|
| `python -I -m warp.tests -s autodetect --maxjobs 8 --junit-report-xml full.xml` | **Ran 9461 tests in 861.5 s, OK (skipped=143)**; junit: 9318 pass, 143 skip, 0 fail, 0 error; 13 `Warp CUDA error` lines |
| `python -I -m warp.tests -s autodetect --warp-debug -p "test_tile*.py" --maxjobs 7`, one `-k warp.tests.tile.<file>.` for each of the 32 files other than `test_tile_struct.py` | **Ran 992 tests in 372.1 s, OK (skipped=17)**, 0 error lines |
| `test_tile_struct.py`, debug mode, without `test_tile_struct_constructor_assign_stack_cpu` | **Ran 28 in 34.6 s, OK**, 0 error lines |

- `--maxjobs 8` is the value of the e52e8c16 validation's two suites that ran alone. The debug run is split as in that validation, because the left-out case stops on an upstream CPU-only debug assertion ("For validators", deferral `warp-cpu-blocks-debug-broadcast-assert`). That case has no debug-mode run here; it passes in the full suite.
- **Full suite against "Validation 2026-12-23 (linux-gfx1100, validator), e52e8c16"**, its clean one-GPU suite (HIP 1, `full1d.xml`, 9461, skipped=145): the same 9461 ids, 8 with a different status.
  - 5 `TestGradDebug` plotting tests skipped there for "Requires Matplotlib" and pass here.
  - 3 copies, `test_copy_large_stride_{cpu_cpu,cpu_cuda0,cuda0_cpu}`, passed there and skipped here for "Insufficient free memory". The test wants 12 GB from `psutil.virtual_memory().free`, which does not count page cache; the host had about 230 GiB available but only 6 to 13 GiB strictly free when sampled. Run alone afterwards (`python -I -m unittest -v -k '*large_stride*' warp.tests.test_copy`), all 4 large-stride cases ran and passed. So 145 - 5 + 3 = 143.
- **Debug tiles against that validation's `tile_dbg.xml`:** identical, 992 ids, 975 pass, 17 skip (12 MathDx, 4 over 64 KiB of shared memory, 1 NVRTC). The 28 also match.
- Error lines of the full suite: 7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory`, the expected one-GPU set. No traceback, segfault or error 700 in the full or the 32-file debug log.
- Time: the largest summed testcase times were TestFemExamples 477.2 s, TestFemShape 271.5 s, TestTileMatmul 219.8 s and TestFemFp64 204.7 s.

### Known intermittents
None failed in the suite: 1885 `*PoolOff*` copies (all 2373 `test_async` cases pass), the 8 `*bit_range*` cases, `test_devices_can_access_self_{cpu,cuda_0}`, 6 zero-step cases, `test_texture_sample_rejects_32bit_int_*`, `test_cuda_shared_tile_oob_reports_tile_index_*` and `test_no_reuse_across_streams_cuda_0`. `test_devices_can_access_self_cuda_1` and the `Stream1` two-device copies do not exist on one GPU, so their one-GPU forms were run alone, 3 times each, one process at a time:

| selection (`python -I -m unittest`) | each of 3 runs |
|---|---|
| `-k '*_d2d_*PoolOff*' warp.tests.cuda.test_async` (#16355) | Ran 1392, OK, 28 to 31 s |
| `warp.tests.test_devices.TestDevices.test_devices_can_access_self_cuda_0` | Ran 1, OK |
| `-k '*bit_range*cuda_0' warp.tests.test_utils` (radix sort, seen on this host) | Ran 4, OK, 5 s |

All 9 runs had 0 error lines. One clean suite does not settle the radix-sort intermittent, which is rare ("Radix-sort intermittent, 1.17.0 vs 1.18 (linux-gfx1100)").

### Cleanup
Every process exited on its own; nothing was killed. No `wpcache` directory of this job is left under `/tmp`. Logs, junit XMLs, `run.sh`, `all.sh`, `alone.sh` and the comparison scripts are in `<job>/rwrun/` (container-local). The venv was kept with the job.

No question for jeff from this job.

## Surface accounting at e52e8c16

2026-12-23, coordinator, requested by jeff Daily (away until 2027-01-04) before the fork review PR, as warp-1.17's "Surface accounting at 01543347". Records only: no GPU work, no fork edit, no GitHub write, no state change. `surface.json` had 64 entries in `owed` (63 with the planner's placeholder reason, plus `feature:segment-offset-validation`). **59 moved to `covered`, 5 stay `owed`.** Totals now: 98 covered, 11 scoped out, 5 owed.

Each covered entry cites sections of these notes by heading: the five "Validation 2026-12-23 (...), e52e8c16" sections, "Release wheel (Linux), e52e8c16", "Release wheel (Windows), e52e8c16", "Release wheel suite (linux-gfx942), 07d81655" and "Release wheel suite (linux-gfx1100), 07d81655", Porting sessions 1 to 11, the "CUDA compile check (mi355)" sections, the V100 sections, the Phase 3 checks, the reviews and re-reviews, the release-notes checks and the rulings. Entries carried from 1.17 by the merge cite Porting session 1's mechanical check of the merge, the carried-delta check in "CUDA compile check (mi355), bf826edc" and the first Review's check of the resolutions, then the e52e8c16 suites. Where evidence predates e52e8c16, the entry says why it holds: after 5daf7903 the fork changes only the segmented-sort copy-back in `sort.cu` (67342f9f, 03b2533f; it never launches on gfx942 or gfx1100), documentation (078091a5), a docstring (be309f82) and one HIP-only test (e52e8c16). The CUDA side of 03b2533f is "Porting session 10", section 3 (nvcc 12.8, `cuda_pp.sh`, `sort_cc.sh`), and the nvcc build at e52e8c16 is in the gfx950 validation's Gates.

Stated limits inside covered entries: `feature:gl-interop` (GLX interop ran on gfx1100 at 5daf7903 and 67342f9f, never on gfx1201, the plan's row); `feature:python-device-plumbing` and `test:interop` (torch interop only on windows-gfx1151, no torch or JAX in the Linux venvs); `test:cpu-regression` (pristine comparison at bf826edc, CPU-only suite at e52e8c16 without a pristine rerun); `test:cluster-dim` (no CUDA rerun in 1.18); `test:wheel-install` (the Windows release file ran the smoke test only, as in 1.17); `platform:wave64` (gfx90a ran only the texture check); `platform:wave32` (gfx1201 one card only, its false out-of-memory deferral open); `platform:windows` (the laptop-rule holds); `feature:radix-sort-bit-range` (the load intermittent, cause unknown, also in 1.17.0); `feature:cub-to-hipcub` and `feature:graph-capturable-sort` (the rocPRIM capture grid limit, deferral `rocprim-segmented-radix-sort-capture-grid-limit`, also in 1.17.0, awaiting jeff's defer/now ruling).

Two read-only checks made for this accounting (git reads of the release clone `D:/Develop/warp`, detached at e52e8c16; nothing built or run):
- **Workflows (`packaging:release-tag-workflows`).** `git diff --quiet 5c5d62d4 e52e8c16 -- .github`: no change since Porting session 3's check. At e52e8c16, 9 workflow files: the only `tags:` trigger is `draft-release.yml` (`push: tags: 'v*'`), its job gated `if: github.repository == 'NVIDIA/warp'`. Push filters: `ci.yml` and `codeql.yml` `main`, `release-*`; `sphinx.yml` `main`, `'release-[0-9]*.[0-9]*'`; `pr.yml` and `changelog.yml` `pull-request/[0-9]+`; `build-warp-cpp-test-env-image.yml` `main` (gated to NVIDIA/warp); `build-llvm-sdk.yml` and `build-warp-builder-images.yml` `workflow_dispatch` only. None matches `release/1.18.0.amd0`, and the fork's `v1.18.0-amd0` tag would start no job.
- **`tools/llvm` (`test:test_package`).** `git diff --stat f4c57f26 f2eaed82 -- tools/llvm` (release-1.17 to release-1.18) and `git diff --stat f2eaed82 e52e8c16 -- tools/llvm` (the port): both empty, so the plan's binding ruling applies and warp-1.17's test_package run stands.

Five stay `owed`, each with what is missing:
- `packaging:wheel-linux`: the two gfx1250 targets. "Ruling: Q1 (gfx1250 hold)" keeps the release waiting for one MI450 run at the final head in default and strict mode; it has not happened (the be309f82 evidence session stopped at the pre-check, and the host was still busy in every later heartbeat). The rest of the wheel is proven ("Release wheel (Linux), e52e8c16" and both wheel suites).
- `feature:segment-offset-validation`: the V100 run that "Ruling: segmented sort copy-back (2026-12-21)" requires (Porting session 7, "For the gfx942, nvcc and V100 jobs"). Slurm has been in maintenance since 2026-12-21. Everything on AMD and the nvcc compile is done.
- `test:nvidia-libmathdx`: the same missing V100 run. The only NVIDIA GPU evidence for the fork is "CUDA GPU check of the fork at 5c5d62d4" (tile, texture and inline files), which still holds for everything except `sort.cu`; the shared-code segmented-sort change has only compile evidence on CUDA (no NVIDIA GPU has run it).
- `test:cuda-nvcc-compile`: the plan's one CUDA 13.4 compile at the final head (Validation plan, mi355 row). Every nvcc 12.8 check is done, through e52e8c16.
- `feature:cmake-build-hip`: the optional CMake build's configure-time stop on a ROCm-only host is not shown at any 1.18 head (plan, Build classification). The check is warp-1.17's ("Last two surface items at 01543347"): `cmake -S <src at e52e8c16> -B <tmp> -G Ninja` with no nvcc and no CUDA variables, the ROCm SDK first on PATH, expecting "No CUDA Toolkit was found, but ROCm was".

The last two need only a job (a CUDA 13.4 compile on a host with that toolkit, and a configure on the laptop); no ruling.

### Checks
`python utils/surface.py check warp-1.18`: `surface: 1 project(s) fully accounted for`.
`python utils/moatlib.py pr-ready warp-1.18`: `warp-1.18: PR-ready=False`, blocking only on the five owed entries (`surface-owed=packaging:wheel-linux`, `test:cuda-nvcc-compile`, `test:nvidia-libmathdx`, `feature:cmake-build-hip`, `feature:segment-offset-validation`). No gate, platform or integrity blocker: all five platforms are completed at e52e8c16.

### Questions for jeff
1. **gfx1250 (Q1).** The MI450 host is still in use by another container, so no 1.18 run exists at any head. Under your ruling (a) the release waits. Keep waiting, ship `gfx1250` and `gfx1250-strict` unrun (option (b) of Q1), or leave them out of the 1.18 wheel (option (c))?
2. **V100 parity for the segmented-sort change.** Your 2026-12-21 ruling asks for a V100 run of the changed cases with the fork's CUDA build. Slurm has been in maintenance since then. Wait for it, or accept the compile-only CUDA evidence for 67342f9f and 03b2533f? Both `feature:segment-offset-validation` and `test:nvidia-libmathdx` stay owed until you rule or the run happens.
3. Still open from earlier sections, unchanged here: the defer/now ruling on `rocprim-segmented-radix-sort-capture-grid-limit` (re-review at be309f82), the gfx1201 false out-of-memory questions ("Investigation: gfx1201 false out-of-memory"), and whether to chase the radix bit-range intermittent ("Radix-sort intermittent, 1.17.0 vs 1.18 (linux-gfx1100)").

## CMake configure check (windows-gfx1151), e52e8c16

2026-12-23, primary session, for the owed surface entry `feature:cmake-build-hip`. CPU only, no GPU use. Source: the release clone `D:\Develop\warp` detached at `e52e8c16fc25dbf1348823e1792c98b4789a32ca`. `CUDA_PATH`, `CUDA_HOME` and `CUDACXX` unset, no `nvcc` on PATH (`which nvcc`: none), the Phase 4 build venv `agent_space/w118win/bvenv` (ROCm 10.2 SDK, `rocm-sdk.exe`) first on PATH, a fresh build directory under `agent_space`:

```
cmake -S D:/Develop/warp -B <tmp>/b -G Ninja
```

Result: configure stops as intended. The message ends "build supports NVIDIA GPUs and CPUs only; build Warp for AMD GPUs with build_lib.py (see docs/user_guide/installation.rst), or configure a CPU-only CMake build with -DWARP_ENABLE_CUDA=OFF.", raised from `CMakeLists.txt:52 (warp_check_rocm_only_host)`, then "-- Configuring incomplete, errors occurred!". `git status --porcelain` in the clone stayed empty; the build directory was removed. `feature:cmake-build-hip` moved to `covered` citing this section.

## Heartbeat 2026-12-23 15:24 (primary)

- Fleet: no running warp-1.18 jobs before this heartbeat; all earlier jobs already noted.
- MI450 (linux-gfx1250): host-wide `/sys/class/kfd/kfd/proc` showed 0 processes over six samples 5 s apart (gpu_busy_percent stuck at 38 with no process, read as stale). Dispatched the gfx1250 evidence run at e52e8c16 as job mi450-20261223-152420-warp118-gfx1250-prompt (agent_space/warp118-gfx1250-prompt.txt, default and strict, segmented sort to 100M segments).
- Slurm login node: still in maintenance; the V100 parity runs (67342f9f, 03b2533f) and `test:nvidia-libmathdx` stay owed.
- Laptop: Windows work for this line is complete at e52e8c16; nothing needs it.
## CUDA compile check (mi355, CUDA 13.4), e52e8c16

2026-12-23, requested by jeff Daily (away until 2027-01-04): the plan's one compile at the final head with CUDA 13.4, 1.18's new default toolkit (owed entry `test:cuda-nvcc-compile`). Method as this file's "CUDA compile check (mi355)" sections. `port/warp-1.18` checked out and `orient.sh` run only to sync; no lock, no stage or platform change, no fork push, no GPU used. Host: mi355 fleet host, nvcc 13.4.92 (CUDA 13.4.3), g++ 13.3.0, job venv Python 3.11.18, no NVIDIA GPU.

**Verdict: no CUDA 13.4 break and no warning.** The fork at `e52e8c16fc25dbf1348823e1792c98b4789a32ca` builds with CUDA 13.4.3, with the same diagnostics as pristine `release-1.18` (`f2eaed82`) built with it. The fork's change to the CUDA preprocessed units is the same under 13.4 as under 12.8, except for the toolkit version constant in two lines of `warp.cu`. Compile only: nothing was run on an NVIDIA GPU, and libmathdx was not used.

### Toolkit
NVIDIA's `cuda_13.4.3_linux.run` (4,191,013,652 bytes, md5 `d79b49d3ab39f5d45d48d91b31275de4`, equal to NVIDIA's published `md5sum.txt`), from `developer.download.nvidia.com/compute/cuda/13.4.3/local_installers/`. Upstream's `deps/cuda-toolkit-deps.packman.xml` pins 13.4.2, one patch release older.
```
sh cuda_13.4.3_linux.run --silent --toolkit --extract=<jobdir>/cuda134 --tmpdir=<jobdir>/w/tmp
```
`--extract` leaves one directory per component, which `--cuda-path` cannot use. The toolkit components (`cuda_nvcc`, `cuda_crt`, `cuda_cudart`, `cuda_nvrtc`, `libnvptxcompiler`, `libnvvm`, `cccl`, `cuda_cuobjdump`, `cuda_nvdisasm` and the libraries) were merged with `cp -al <component>/. <jobdir>/cuda134-root/`, and the builds used that directory. The listings of `/usr/local/cuda` and `/etc/ld.so.conf.d` are the same before and after.

### 1. Builds
Fresh clone (`GIT_LFS_SKIP_SMUDGE=1`, then `git lfs pull`; push URL `DISABLED`), with worktrees for pristine `release-1.18` and for a 12.8 build of the head. In each:
```
python build_lib.py --cuda-path <jobdir>/cuda134-root --no-use-libmathdx -j 32    # /usr/local/cuda for the 12.8 row
```

| tree | toolkit | result | `warp.so` | nvcc warnings |
|---|---|---|---|---|
| fork `e52e8c16` | 13.4.92 | "Warp build succeeded", exit 0, 24 s | 199,604,632 | 0 |
| pristine `f2eaed82` | 13.4.92 | "Warp build succeeded", exit 0, 27 s | 199,379,352 | 0 |
| fork `e52e8c16` | 12.8.93 | "Warp build succeeded", exit 0, 43 s | 264,390,128 (as at `be309f82`) | 13 |

`warp-clang.so` is 69,063,608 bytes in all three.

- **Warnings that differ from 12.8:** 13.4 adds none. The 13 "offline compilation for architectures prior to ..._75" warnings are gone, because `build_dll.py` passes no target older than Turing for CUDA 13. The 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import remain in all three.
- **Targets with 13.4:** sm_75, 80, 86, 89, 90, 100, 120, plus compute_75 and compute_121 PTX. With 12.8: also sm_52, 60, 61 and 70, and compute_120 PTX in place of compute_121. This is upstream's selection.
- Build output, fork against pristine with 13.4: the only difference after path normalization is the printed argument `Namespace` (the port's extra options).

### 2. Preprocessed units (`cuda_pp.sh`), sm_90, no libmathdx
`cuda_pp.sh` and `sort_cc.sh` with the hard-coded `/usr/local/cuda/bin/nvcc` replaced by `${CUDA_ROOT:-/usr/local/cuda}/bin/nvcc`; `pp_cmp.sh` unchanged. Run at `release-1.18` and `e52e8c16` with 13.4 and with 12.8: all four times 28 units and 13 objects.

- `pp_cmp.sh release-1.18 e52e8c16`: 28 DIFF with 13.4 and 28 DIFF with 12.8, as expected, because the port changes headers that every unit includes (the carried-delta check in "CUDA compile check (mi355), bf826edc").
- `dd.sh` (below) compares the two deltas, `release-1.18` -> `e52e8c16` under 13.4 against the same under 12.8, with paths, `__LINE__` values and whitespace normalized. **26 units have exactly the same changed lines.** `warp.cpp1.i` and `warp.cpp4.i` differ in 2 lines each, which hold only the toolkit version: `13040 >= 12040 && wp_cuda_driver_version() >= 12040` against `12080 >= 12040 && ...`. So the port has no CUDA-visible change that depends on the 13.x headers, and the 12.8 sections' reading of the delta holds for 13.4.

### 3. `sort.cu` alone (`sort_cc.sh`), 13.4
- sm_70, the script's first target, cannot be built: "nvcc fatal : Unsupported gpu architecture 'compute_70'", at both revisions. CUDA 13 has no Volta target. sm_75 was used in its place, with sm_90.
- sm_75 and sm_90, release and `-G`: no diagnostics at either revision. `strict`: the same warnings with the same counts at both revisions once line numbers are normalized; none names `segmented_sort_copy_back`.
- `cuobjdump -res-usage`, release, both instantiations of `segmented_sort_copy_back_kernel`: 38 registers on sm_75 and 32 on sm_90, `STACK:0 SHARED:0 LOCAL:0`.

Integrity: `git status --porcelain --untracked-files=no` empty in all three trees at the end.

Not done: no `cuobjdump -sass` comparison, no NVRTC probe of generated kernels with 13.4, no build with libmathdx, no NVIDIA GPU run. `test:nvidia-libmathdx` and `feature:segment-offset-validation` stay owed for the V100 run.

`test:cuda-nvcc-compile` moved from `owed` to `covered`, citing this section. No questions for jeff from this check.

### Script
`agent_space/scripts/dd.sh <unit>`, run from `agent_space` with `cuda_pp.sh` output in `pp/<134|128>_<rev>`:
```
#!/bin/bash
# Per unit: changed-line counts of pristine -> fork under 13.4 and 12.8 (paths, __LINE__ and whitespace normalized), and lines only one toolkit's delta has.
norm() { sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g; s#("tree/warp/native/[a-z_]+\.(cu|h)", (unsigned\(|\(unsigned int\))?)[0-9]+#\1L#g; s/[[:space:]]+/ /g; s/^ //; s/ $//' "$1"; }
d() { diff <(norm pp/$1_release-1.18/$2) <(norm pp/$1_e52e8c16/$2) | grep '^[<>]' | sort; }
d 134 $1 > dd/$1.134; d 128 $1 > dd/$1.128
echo "$1 134=$(wc -l < dd/$1.134) 128=$(wc -l < dd/$1.128) only134=$(comm -23 dd/$1.134 dd/$1.128 | wc -l) only128=$(comm -13 dd/$1.134 dd/$1.128 | wc -l)"
```

## Evidence session (linux-gfx1250, evidence only): e52e8c16, default and strict mode

2026-12-23/24, requested by jeff Daily under "Ruling: Q1 (gfx1250 hold)": one gfx1250 run at the final head `e52e8c16fc25dbf1348823e1792c98b4789a32ca`, default and strict modes, on the shared MI450 host, repeating warp-1.17's "Evidence session (linux-gfx1250, evidence only): 01543347, default and strict mode". Fleet job `mi450-20261223-152420-warp118-gfx1250-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=0` kept, `ulimit -c 0` on every GPU run. Evidence only: no lock, no platform state change, no fork push, nothing filed, no source change. This is the run that "Evidence session (linux-gfx1250, evidence only): be309f82, default and strict mode" could not make. Scripts: `notes-evidence-gfx1250-scripts.md`.

**Verdict for jeff: the run Q1 asks for is done, and no failure in it points at the port.** Four full suites ran to completion, two per mode. Two results need your attention: the default-mode translator defect now fails 21 tests instead of 3, and a synthetic strict-mode load took the GPU down (questions 1 and 2).
- **Strict mode:** every test passes except `example_torch` (the torch wheel has no strict code objects, as on 1.14-1.17) and, in run 2 only, one radix-sort bit-range test, a recorded load intermittent.
- **Default mode:** 21 tests fail in both runs, all because ROCm's load-time translator refuses a module over `s_set_pc_i64`, the defect known since 1.14. All 21 pass in strict mode, which loads the same source untranslated. `example_sph` also hit its 600 s limit once, from GPU contention.
- **Segmented sort:** 0 wrong elements up to 100,000,000 segments, int and float, both modes. A probe confirms that int keys take the odd-pass copy-back on gfx1250, so this does exercise `03b2533f`.
- **Explained:** warp-1.17's unclassified `test_tape_copy_adjoint_stream` failure came back. It is a missing stream wait in upstream's test, not ROCm and not the port (section 6).
- **New: a strict-mode load made of five processes took the GPU down, 2 of 2 tries** (section 7). The suites and the items did not do this.

### 1. Setup
- Host-wide idle check: `fuser` sees only this container, so `idle_wait.sh` also reads `/sys/class/kfd/kfd/proc` and refuses if a process there has queues. It ran before each step or group of runs; it never found one. During the suites the host-wide process count never exceeded this job's own `/dev/kfd` holders (sampled every 20 s). At the start `amd-smi` showed 38 % GFX activity and about 1044 W with no process; the dispatcher had read the 38 % as stale ("Heartbeat 2026-12-23 15:24 (primary)"). It read 0 % after the first GPU loss of section 7.
- Fork `release/1.18.0.amd0` cloned to `projects/warp-1.18/src` at `e52e8c16`, `git lfs pull`, `git lfs fsck` OK, push URL `DISABLED`, `protect-fork warp-1.18`. `git-lfs` was missing in the container and was installed with apt.
- Job venv (Python 3.11.18): ROCm 10.2.0 was already present (`python -m rocm_sdk version`); `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[devel,device-gfx1250]==10.2.0" "torch[device-gfx1250]==2.15.0+rocm10.2.0" numpy==1.26.4 usd-core py-spy` added torch 2.15.0+rocm10.2.0, usd-core 26.11 and py-spy 0.4.4. No nlopt, no matplotlib.
- Build (`utils/timeit.sh warp-1.18 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1250,gfx1250-strict -j 128 --no-rocm-rpath` -> "Warp build succeeded", 59 `warning:` lines (1.17: 60). `.hip_fatbin` holds 13 bundles, each with `gfx1250`, `gfx1250-strict` and the host entry. NEEDED `libamdhip64.so.7`, `libhiprtc.so.7`, libm, libc, ld-linux; RUNPATH `$ORIGIN`. `warp.so` sha256 `49250fb6e855c34318ee85fe601ecebce4dea00b6b94e743e5ecf1fc71656030`.
- Tests ran from a scratch directory with `PYTHONPATH=<clone>` and a fresh `WARP_CACHE_PATH` (the suites and scripts assert that `warp` comes from the clone), as in 1.17's session. **This is a two-target development build, not the 26-target release wheel.**

### 2. Host facts and device checks
- One GPU, `gfx1250`, "AMD Radeon Graphics", device id 0x75c1, 432 GiB; amdgpu 7.2.4.31300009, kernel 6.14.0-37-generic, amd-smi 27.2.0. Firmware as in 1.17's session: CP_MEC1 2650, SDMA0 9342262, TA_RAS 1B.44.00.0C, PM 02.125.20.00, VCN 09.10.D0.1A.
- Banner: `Warp 1.18.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `"cuda:0" : "AMD Radeon Graphics" (432 GiB, gfx1250, mempool enabled)`; with `HSA_DISABLE_GFX12_STRICT=0`, `gfx1250-strict`.
- `dev.py`: kernel and radix sort correct, five alloc/free cycles return one pointer at both sizes, in both modes and with `WARP_ENABLE_HIP_ALLOC_CACHE=0` (flags False). Kernel files `.gfx1250.hsaco` (`0x449, gfx1250, sramecc`) and `.gfx1250-strict.hsaco` (`0x4eb, gfx1250-strict, sramecc`).
- Translator (`HSA_HOTSWAP_VERBOSE=1`): `outcome=translated` for every object in default mode (the library's is 7,942,568 bytes, `changed=4869`), 1238 `synthesized s_endpgm boundary` warnings; in strict mode only the install line.

### 3. Full suites
`python -m warp.tests -s autodetect --junit-report-xml suite.xml`, 8 workers, one suite at a time, under `utils/timeit.sh warp-1.18 test` with `stallwatch.sh` beside it. The same 9521 test ids in all four.

| run (UTC) | result | pass / skip / not passing |
|---|---|---|
| default 1 (23:29-23:40) | Ran 9521 in 653.7 s, FAILED (failures=1, errors=20, skipped=148) | 9352 / 148 / 21 |
| strict 1 (23:40-23:51) | Ran 9521 in 658.6 s, FAILED (failures=1, skipped=181) | 9339 / 181 / 1 |
| default 2 (23:52-00:06) | Ran 9521 in 842.8 s, FAILED (failures=1, errors=21, skipped=148) | 9351 / 148 / 22 |
| strict 2 (00:06-00:15) | Ran 9521 in 521.1 s, FAILED (failures=2, skipped=181) | 9338 / 181 / 2 |

- **No device stall** (1.14-1.16's), no broken pool, no 719 cascade. The watcher fired once, in default run 2, on `example_sph` (below).
- `Warp CUDA error` lines in every run: 7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory`, the set recorded on the other platforms. Default mode adds 20 x `209: no kernel image is available for execution on the device`, the translator failures.
- The 33 extra skips in strict mode are the torch-backed tests (`Torch is unavailable on Warp device 'cuda:0': AcceleratorError: CUDA error: invalid device function`).

**The 21 default-mode failures, the same in both runs.** Diagnostic: `[hsa-hotswap-rj] error: translation diagnostic ... severity=error kind=translator-legalization guest_offset=<below> mnemonic=s_set_pc_i64 message=indirect branch or call target recovery is not implemented for relocated kernel text`, `outcome=translation_failed`, then error 209 and `Exception: Failed to load CUDA module ...`.

| tests | module (code object bytes) | guest_offset | against 1.17 |
|---|---|---|---|
| fem `test_deformed_geometry_cuda_0` | `_test_geo_sides_ef646d7e` (271,472) | `.text+0x3f710` | failed there too |
| fem `test_quad_mesh`, `test_triangle_mesh`, `test_nanogrid` (`_cuda_0`) | `_test_geo_sides_97eaca48` (213,304), `_71f8e78c` (212,280), `_91a8ffc6` (222,264) | `.text+0xd3cc` | **new**; not in 1.17's failure list |
| `test_texture2d_array_cuda_0`, `test_texture3d_array_cuda_0`, O0 subtests | `sample_texture2d_array_kernel_7dda196f` (271,712), `sample_texture3d_array_kernel_7d08108a` (282,224) | `.text+0x2364` | failed there too |
| `test_texture_sample_rejects_32bit_int_cuda_0`, one subtest | the O0 `sample_texture2d_array_kernel_7dda196f` again, in the child process | `.text+0x2364` | **new test in 1.18**; the module never loads, so the expected trap message is missing |
| 14 `TestTextureCompiler` `*_o0_cuda_0` cases (`cubin` and `ptx`) | `test_texture_compiler_cubin_0`, `_ptx_0` (1,130,816 each) | `.text+0x2364` | **new test file in 1.18** |

The offsets of the two `test_texture_compiler` objects and of the array samplers are read from the log's distinct diagnostics; identical objects are reported once. Every failing object contains `s_set_pc_i64` (`setpc.sh`: 4 to 206), but so do objects that translate and load, so the instruction alone does not predict a failure. The O3 builds of the same texture kernels pass.

**Failures seen in one run only:**
- `example_sph_cuda_0`, default run 2: `subprocess.TimeoutExpired ... timed out after 600 seconds`. It is contention. Alone it takes 9.6 s (default, 3 of 3) and 9.0 s (strict, 3 of 3); in the other suites it took 111, 122 and 291 s; beside `test_large`'s very large kernel in `load.sh`, 153 s. 1.17's slow `example_sph` (5 min 20 s) fits the same explanation.
- `test_radix_sort_pairs_float_bit_range_cuda_0`, strict run 2: `assert_array_equal(wp_values...)`, 1,048,104 of 1,048,576 elements, subtest `count=1048576, begin_bit=4, end_bit=28`. The load intermittent of "Radix-sort intermittent, 1.17.0 vs 1.18 (linux-gfx1100)", also in released 1.17.0. The three bit-range tests alone: 5 of 5 OK in each mode.

### 4. Segmented sort to 100 million segments
- `segsort_many.py`, int and float keys, at 1,048,576, 67,108,860, 67,108,861, 67,109,864 and 100,000,000 segments: **0 wrong elements in all 10 rows in default mode and all 10 in strict mode**, no error line.
- That the fix is exercised was checked, not assumed: `segsort_selector.hip` reports `keys.selector 1` at `end_bit` 32 on both `gfx1250` and `gfx1250-strict` (and 1 at 16, 0 at 8 and 24), the odd-pass pattern of gfx950. Float keys were not probed. The build without `03b2533f` was not run here.

### 5. Items per file
38 test files through `one.sh`, each in its own runner process with a fresh cache: 1.17's 24 files plus 14 more, mostly for what 1.18 changed. **Difference from 1.17's session:** the files ran in four lanes side by side (`lanes.sh`) to save time, not alone, so the times are not comparable; `test_large`'s very large kernel slowed whatever ran beside it.
- **Strict: 38 of 38 files OK.**
- **Default: 34 of 38 OK.** `test_texture.py` (Ran 147, failures=1, errors=2), `test_texture_compiler.py` (Ran 28, errors=14) and `test_fem_geometry.py` (Ran 33, errors=4) are exactly the 21 tests above. `test_tape.py` (Ran 40, failures=1) is section 6.
- Counts, the same in both modes: test_kernel_attributes 21, test_cuda_max_registers 6, test_cuda_smem_spilling 8, test_launch 42, test_tile_shared_memory 46, test_tile_composite_row 32, test_tile_low_precision_stack 1, test_tile_matmul_strides 12, test_tile_sort 10, test_tile_reduce 83, test_tile_oob 5, test_tile_construction 51, test_tile_block_dim_mismatch 1, test_utils 115, test_sparse 66, test_array 149, test_fabricarray 35, test_bvh 37, test_mesh_query_aabb 31, test_swept_volume 32, test_volume_validation 33, test_sparse_marching_cubes 42, test_volume_write 23, test_apic_utility_algorithms 23, test_func_inline 10, test_module_aot 29, test_module_variants 9, test_hip_alloc_cache 13, test_streams 31, test_unified_memory 35, test_cluster_dim 18, test_version 11, test_large 17, test_async 2373, and the four files above.

### 6. `test_tape_copy_adjoint_stream_cuda_0`: a race in upstream's test
- Seen once here (default-mode lanes, beside `test_large`): `Mismatched elements: 1048576 / 1048576 (100%)`, x 4.0, expected 3.0, at `test_tape.py:937`. The same values as 1.17's once-seen failure. It passed in all four suites, and alone 5 of 5 per mode.
- **Reproduced at will** by looping the test's body beside `test_large_launch_very_large_kernel_cuda_0` (`load.sh`, `tapeload.py`): 37 of 138 iterations wrong in default mode. In strict mode 63 wrong before the two aborted runs ended (iteration totals lost). So it does not depend on the translator.
- **Cause, from the source:** `wp.copy(dst, x, stream=stream)` also copies `x.grad` into `dst.grad` on `stream`, and nothing in the test orders `stream` against the default stream around the forward copy. When that gradient copy runs late, it overwrites the 1.0 the backward pass has put in `dst.grad` with whatever `x.grad` holds, 0 or 2, and `x.grad` ends as 2 or 4. Those are the only wrong values seen.
- **Tested** (`loadsync.sh`, `tapesync.py`, default mode, the three variants at once under the same load):

| ordering added to the test body | iterations | wrong gradient | wrong loss |
|---|---|---|---|
| none (as upstream) | 39 | 18 | 38 |
| default stream waits for `stream` after the copy | 31 | 0 | 29 |
| that, and `stream` waits for the default stream before the copy | 27 | 0 | 0 |

- So cross-stream waits work on this GPU, and the failure is the missing waits. `test_tape.py` and `tape.py` are identical to `release-1.18`, and the port's one change to `wp.copy` applies only to copies between devices. Not run on NVIDIA; the missing ordering is not specific to HIP, but whether it ever shows there is unknown.

### 7. Strict-mode load that takes the GPU down
- `load.sh` starts `test_large_launch_very_large_kernel_cuda_0` and, 15 s later, two `tapeload.py` loops, `example_sph` and the radix bit-range tests, five processes in all.
- **Strict mode, 2 of 2 runs:** 70 s (00:31:11 UTC) and 106 s (about 00:36:55) after the start, every process still running failed at the same moment. The very large kernel's process got `Warp CUDA error 719: unspecified launch failure (in function wp_memcpy_d2h, warp/native/warp.cu:1533)` and the 719 lines that follow; the others died with `Bus error` (rc 135).
- **Default mode:** 0 of 1 with this exact mix, and 0 of 1 with the `loadsync.sh` mix (no `example_sph`, no radix tests).
- It looks like a driver reset of the GPU (all processes lose it at once; the GFX activity stuck at 38 % read 0 % after the first). **Not confirmed:** the kernel log is not readable from this container. In the second run a one-second log showed only this job's processes on the GPU host-wide.
- The GPU came back by itself both times: `dev.py` passes in both modes after the first and in strict mode after the second, and the solo reruns of sections 3 and 6 came after the second.
- Not seen in the two strict suites, nor in the strict lanes, which ran the same very large kernel beside other tests. Which process or combination triggers it was not narrowed, and 1.17 was not tried: each occurrence takes a shared GPU away from everyone, so I stopped at two.

### 8. Against 1.17 on gfx1250 and the 1.18 validations at e52e8c16
- **1.17 on gfx1250 (`01543347`):** its junit files are gone from this host, so the comparison is with its recorded failures, not test by test. Its three default-mode failures fail here too; the 18 others are the three fem tests and the 15 texture tests in the table. Strict mode: `example_torch` in both. Neither line stalled.
- **1.18 on the other platforms:** their junit files are on their own hosts, so again against recorded results. One-GPU full suites: gfx950 9459 OK (skipped=149); gfx1100 9461, OK on one card and one radix bit-range failure per suite on the other; gfx1201 9461 OK (skipped=149) on its third attempt. gfx942 ran its full suite on two GPUs: 5 of 13767 failed, 4 pool-off copies and the texture trap child. None of the 21 translator failures is on those lists apart from the trap test, which failed on gfx942 for a different reason (load timeout). No pool-off copy failed here. The count here (9521) is higher than their one-GPU counts; this venv has torch and theirs, where recorded, do not, but the 60 to 62 extra ids were not itemized.
- `test_peer_access`, the test `e52e8c16` changes, needs two GPUs and skips here.

### 9. Classification
| result | mode | class |
|---|---|---|
| 21 module-load failures | default | ROCm translator (`s_set_pc_i64`), deferral `rocm-gfx1250-a0-translator-failures` (warp-1.14's, ruled `defer`; not edited) |
| `example_torch` | strict | PyTorch wheel has no strict code objects |
| radix bit-range, once | strict | recorded load intermittent |
| `example_sph` timeout, once | default | GPU contention |
| `test_tape_copy_adjoint_stream`, once in the items | either | missing stream wait in upstream's test |
| GPU lost under `load.sh`, 2 of 2 | strict | unknown; below or in the driver by its symptoms, trigger not narrowed |

### Questions for jeff
1. **Does this satisfy the Q1 hold?** The run is done in both modes and shows no port defect. The surface entry `packaging:wheel-linux` was left as it is.
2. **Should the strict-mode GPU loss be narrowed before the release?** It needs a time when nobody else uses the MI450, and access to the host's kernel log. The first two steps would be the released 1.17.0 under the same load, then removing one process at a time.
3. **Should the race in `test_tape_copy_adjoint_stream` be reported upstream or fixed on the fork?** Two waits in the test body remove it. Nothing was changed or filed.

### Integrity and cleanup
`git status --porcelain` in the fork clone empty at `e52e8c16`; `jargon.py --port warp-1.18` clean. No process of this job holds the GPU at the end (`fuser` and the host-wide list both empty). Logs, junit files, stall stacks and caches stay in the job's `agent_space/f/run/` until the job is cleaned.

## Heartbeat 2026-12-24 (primary)

- Fleet: no running warp-1.18 jobs; the gfx1250 evidence job (mi450-20261223-152420) is collected and noted.
- Slurm login node: still closed for maintenance; V100 parity (67342f9f, 03b2533f) and `test:nvidia-libmathdx` stay owed.
- Laptop: not needed by this line.
- No other step can proceed without jeff: review PR, release-note rulings and the three gfx1250 questions are queued for 2027-01-04.

- 2026-12-24T05:23Z heartbeat: unchanged (no jobs, Slurm still in maintenance, nothing can move without jeff).

- 2026-12-24T08:23Z heartbeat: unchanged (no jobs, Slurm still in maintenance, nothing can move without jeff).

- 2026-12-24T11:23Z heartbeat: unchanged (no jobs, Slurm still in maintenance, nothing can move without jeff).

- 2026-12-24T14:23Z heartbeat: unchanged (no jobs, Slurm still in maintenance, nothing can move without jeff).

- 2026-12-24T17:23Z heartbeat: unchanged (no jobs, Slurm still in maintenance, nothing can move without jeff).

- 2026-12-24T20:23Z heartbeat: unchanged (no jobs, Slurm still in maintenance, nothing can move without jeff).

## Heartbeat 2026-12-24, Slurm partly back (primary)

- The login node no longer shows the maintenance banner and `sinfo` lists both V100 nodes idle, but `srun` refuses every request ("Invalid node name specified" with `-w`, "Requested node configuration is not available" by gres type) and `scontrol show node` answers "not found" for both. The controller does not know the nodes yet, so nothing can be allocated; this is the cluster's state after maintenance, not ours.
- Ready to run as soon as an allocation works: `agent_space/w118/v100_fork.sh <sha> <tile>` (the fork's CUDA 12.9 build with libmathdx, then the three invalid-range tests, `segsort_gaps.py`, `segsort_many.py` int and float to 100,000,000 segments, `-p test_utils.py`, `-p "test_apic*.py"`, `-p test_tile_sort.py`, and at the head `-p "test_tile*.py"`), at `5daf7903` (before the copy-back change) and `e52e8c16` (the head), one bounded `srun` per sha. The two probes are extracted verbatim from this file (Porting session 7 and the gfx950 validation of 2026-12-23).
- Watcher re-armed on a one-minute test allocation, not on the banner.

- 2026-12-24T23:23Z heartbeat: no jobs; V100 still not allocatable ("Requested node configuration is not available"); watcher running; nothing else can move without jeff.

- 2026-12-25T02:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running).

- 2026-12-25T05:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running).

- 2026-12-25T08:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running).

- 2026-12-25T11:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running).
- 2026-12-25T14:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-25T17:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-25T20:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-25T23:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-26T02:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-26T05:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-26T08:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-26T11:23Z heartbeat: unchanged (no jobs, V100 not allocatable, watcher running, no laptop message).
- 2026-12-26T14:23Z heartbeat: no jobs, no laptop message. sinfo now lists both V100 nodes idle in defq, but srun still refuses (type request: "Requested node configuration is not available"; pinned node: "Invalid node name specified"), so the controller and sinfo disagree; still blocked on Slurm, watcher running.
- 2026-12-26T17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-26T20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-26T23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T14:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-27T23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T14:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-28T23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T14:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-29T23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T14:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-30T23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T14:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2026-12-31T23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 14:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 17:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 20:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-01 23:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-02 02:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-02 05:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-02 08:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
- 2027-01-02 11:23Z heartbeat: unchanged (no jobs, srun still refuses V100, watcher running, no laptop message).
