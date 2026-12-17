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
