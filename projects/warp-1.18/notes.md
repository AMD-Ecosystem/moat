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
- **Debug mode:** every GPU radix-path sort traps on upstream's `assert(value == num_elements_to_sort)` (`tile_radix_sort.h:787`), the 1.17 release wheel included (finding 1 under porter session 1). Until it is resolved, `test_tile_sort_radix_path_cuda_*` traps the GPU in a debug-mode tile run, and the sticky error (719) then fails every later test in that worker: leave the two cases out of debug runs (as warp-1.17 dropped `struct_tile_sort` with a `sitecustomize.py` filter) and do not count them as a port regression.

Added by porter session 2 (2026-12-17):
- Install `usd-core` and `nlopt` with pip, then pin `numpy==1.26.4` again where the environment's scipy needs numpy < 1.27: nlopt's wheel pulls numpy 2.x but runs on 1.26.4.
- `test_graph.py` takes about 80 s with `WARP_ENABLE_HIP_ALLOC_CACHE=0` against 10 s with the cache (gfx942); not a hang.
- `test_hip_alloc_cache.py` runs correctly with `WARP_ENABLE_MEMPOOLS_AT_INIT=0` from `5a89b827` on; before it, 15 of its cases failed under that variable (a test assumption, not a library defect).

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
For `validation.md` (or wherever the skill lists what a wave64 run must cover). A library can choose between two device implementations by size: here a tile sort uses a bitonic network up to 2048 elements and a radix sort above that. The radix sort's warp-group bookkeeping was wrong on 64-wide wavefronts after an upstream merge, and every sort through it returned wrong order on MI300X, yet the project's whole test suite passed, because none of its GPU tests sorted more than 1025 elements. Before relying on a suite as evidence for a wavefront-width change, find the size or option that selects each implementation and check that some GPU test crosses it; if none does, add one (here: 2049 elements at block sizes 32, 64 and 256), and show it failing without the fix.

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
