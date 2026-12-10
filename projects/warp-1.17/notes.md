# warp-1.17 notes

## Intake (2026-12-10)

Release line of NVIDIA/warp for upstream's `release-1.17` (1.17.0, tag `v1.17.0` at the branch tip `f4c57f26`, PyPI 2026-08-31), depending on `warp-1.16` (released `v1.16.1-amd0`). jeff Daily ruled on 2026-12-10, asked whether to jump to 1.20 or go in order: "Next in order: 1.17"; 1.18, 1.19 and 1.20 follow as their own lines. Upstream since 1.16: 1.17 changes 25 native files (+1312/-651), 1.18 51, 1.19 45, 1.20 52.

The release-line rulings of warp-1.16 apply unchanged: tag `v{version}-amd{rev}` (first tag `v1.17.0-amd0`), release title "Warp 1.17.0 for AMD GPUs", wheel version `1.17.0+rocm<X.Y>.amd<rev>` stamped at build time, no ROCm version in the source, `wp.config.version` and the banner report the full label (warp-1.16 Q1-Q3 and the tag-naming ruling of 2026-12-04).

Recorded (`--by jeffdaily`): `set-delivery fork-release --tag-format v{version}-amd{rev}`, `set-fork-branch release/1.17.0.amd0`, `set-fork-url https://github.com/AMD-Ecosystem/warp`, `set-license-spdx Apache-2.0` (evidence LICENSE.md at `f4c57f26`). `mirror-branch` created `release-1.17` and `release/1.17.0.amd0` in the fork, both at upstream's `f4c57f26`.

For the planner:
- Carry the 1.16 port onto 1.17 the way 1.16 carried 1.15 (merge `release/1.16.1.amd0` at `27b3dd28`, tag `v1.16.1-amd0`; take-up and base rulings of the earlier lines still binding).
- Keep warp-1.16's validator notes ("For validators") and its known intermittents; the plan's validation section should name them.
- Close the surface accounting (every `owed` item moved to `covered` with evidence) before the review PR, which warp-1.16 had to do at the end.

## For validators: read before running the suite

Carried from warp-1.16 (its "For validators" section and plan): linux-gfx1201 full suite with `--maxjobs 6` or lower; on linux-gfx942 rerun alone the radix partial-bit-range and rocm-systems#16355 pool-off async copy intermittents before calling a failure (1.17 rewrites the sort's scratch handling, so a bit-range failure that reproduces alone is a port finding); force `check_p2p()` for two-GPU sessions on hosts without IOMMU sysfs entries. The full list is in `plan.md`, Validation plan, "For validators".

## Intake screen and planning (2026-12-10, windows-gfx1151 host, intake and planner)

Intake: a release line of an already-adopted fork, so the screen is a formality. `set-intake warp-1.17 fork` (duplicate effort: the previous line `release/1.16.1.amd0`, this project's dependency; viable yes), then `screened` (the fork exists). `utils/licenses.py scan-nvidia warp-1.17` on the fork clone: the same 4 licence-notice files as 1.14-1.16 (`README.md`, `licenses/cuda-LICENSE.txt`, `licenses/libmathdx-LICENSE.txt`, `licenses/nanovdb-LICENSE.txt`), no proprietary source. Git LFS: the clone carried LFS's `pre-push`; moved to `.git/hooks/pre-push.lfs-original`, then `protect-fork warp-1.17` installed the fork guard.

Planning: lock taken with `set-state warp-1.17 windows-gfx1151 planning` (`MOAT_PLATFORM=windows-gfx1151`); `set-ext-type warp-1.17 python-build-nvrtc`. Fork clone `projects/warp-1.17/src`: `GIT_LFS_SKIP_SMUDGE=1 git clone --reference D:/Develop/warp --dissociate --no-checkout https://github.com/AMD-Ecosystem/warp`, local `release-1.16` (`d331b0a6`), `release-1.17` (`f4c57f26`), `release/1.16.1.amd0` (`27b3dd28`, tag `v1.16.1-amd0`), `release/1.17.0.amd0` (`f4c57f26`, checked out); `D:/Develop/warp` not modified. No build or GPU run.

No version question this time: upstream's `release-1.17` tip `f4c57f26` is tag `v1.17.0` and its version files say `1.17.0`, matching the port branch name and the first tag `v1.17.0-amd0`.

Trial merge (scratch clone `agent_space/trial-warp117` from the fork clone, push URL `DISABLED`, never pushed): `git merge --no-commit release/1.16.1.amd0` straight into `release/1.17.0.amd0` -> 18 conflicting files; after `git merge -s ours release-1.16` (`git diff --stat release-1.17 HEAD` empty) -> 9, all content conflicts: `build_lib.py`, `setup.py`, `warp/_src/build.py`, `warp/native/builtin.h`, `warp/native/sort.cu`, `warp/native/tile_reduce.h`, `warp/tests/geometry/test_bvh.py`, `warp/tests/tile/test_tile_matmul_strides.py`, `warp/tests/unittest_suites.py`; each has its resolution in the plan. `release-1.16`'s 15 commits not on 1.17: 4 cherry-marked `=`, 8 version/changelog, 3 present on 1.17 under other ids (`54f6d5ec` = `2421faf0`; `8712da82` + `8fffdc12` = `ee184d6c`). Merge base of the two upstream branches `b64fbe5b`.

HIP facts checked on the ROCm 10.2.0 SDK headers on this host (`D:/Develop/aih12w/b312` venv, `rocm-sdk-devel` 10.2.0, HIP 7.17.26434; `agent_space/rv13` holds no devel SDK): `hipStreamGetId` (`hip_runtime_api.h:3359`), `hipFuncGetAttribute` (`:7427`) with `HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`/`LOCAL_SIZE_BYTES`/`NUM_REGS` (`driver_types.h:607-613`), `hipThreadExchangeStreamCaptureMode` (`:9008`, already mapped by the port); all three functions are exported by the ROCm 10.2.0 Windows `amdhip64_7.dll`. No ROCm 10.2 HIP header declares `__trap` (1.17's new `slice_assert_step_nonzero` calls it under `__CUDA_ARCH__`, which the port defines under hipRTC). clr source (`agent_space/rocm-sys`, rocm-systems `8a0a4db`, 2026-10-30): `hipStreamGetId` returns a process-unique monotonic id (`GenerateStreamId`); `hipFuncGetAttributes` fills `numRegs` from used VGPRs and `localSizeBytes` from the private segment (`hip_global.cpp:138-141`).

`surface.json`: `python utils/surface.py generate warp-1.17` (39 CUDA files, 20 components; same floor as 1.16), extended with `agent_space/w117/mksurface.py` to 96 components: warp-1.16's 84 ids kept (descriptions updated where 1.17 changed the code), 12 added (`feature:graph-capturable-sort`, `feature:kernel-properties-query`, `feature:kernel-register-options`, `feature:external-build-options`, `feature:launch-extent-validation`, `feature:tile-composite-row`, `feature:optim-linear-capturable`, `platform:windows-arm64`, `test:core-library-binary`, `test:kernel-attributes`, `test:external-build`, `test:tile-shared-memory-messages`); 10 scoped out by the carried rulings (conditional graph nodes, Clang-CUDA JIT, the eight CMake library/option ids under 1.15 Q4 (b)); 86 owed (three name the plan question they wait on; `platform:windows-arm64` stays owed until Q3 is ruled); the two cuBQL CMake targets stay in `removed_from_floor`. `python utils/surface.py check warp-1.17`: fully accounted for.

Four questions for jeff are in `plan.md` (Q1 register options on HIP, Q2 kernel properties on HIP, Q3 Windows ARM64 scope, Q4 gfx1250 hold). None blocks the Phase 0 merge, so the stage moves to `planned`.

## Ruling on plan Q1 (jeff, 2026-12-10): register options ignored on HIP

Option (a). `cuda_max_registers` and `enable_cuda_smem_spilling` have no effect on AMD GPUs: kernels that set them compile and run with the options ignored, as upstream does for older CUDA toolkits and `llvm_cuda`; each option's docstring gets one sentence saying so. jeff on (b), the AMD VGPR cap: "though compelling, seems potentially fragile" (the units differ by wavefront size and AGPRs, so the same number would not mean the same occupancy). The tests stay as shipped (codegen text plus kernel runs).

## Ruling on plan Q2 (jeff, 2026-12-10): kernel properties through hipFuncGetAttribute

Option (a). `wp.get_cuda_kernel_properties()` and the static shared-memory query are implemented on HIP through `hipFuncGetAttribute` (wrapper through `hip_driver_result()`): `register_count` = `HIP_FUNC_ATTRIBUTE_NUM_REGS` (vector registers per lane), `local_memory_size` = `HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` (scratch per lane), static shared memory = `HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`. One docstring sentence states the AMD meaning of the two keys. No AMD-only keys. The 1.17 shared-memory overflow messages use the static query on HIP too.

## Ruling on plan Q3 (jeff, 2026-12-10): Windows ARM64 scoped out

Option (a). `platform:windows-arm64` moved from `owed` to `scoped_out` in `surface.json` with the reason: ROCm has no Windows ARM64 release, upstream's ARM64 build is CPU-only, and the fork keeps it unchanged. No HIP work and no test.

## Ruling on plan Q4 (jeff, 2026-12-10): the gfx1250 hold applies

Option (a). The release waits for one gfx1250 run at the final head on the shared MI450 host, default and strict mode, as for 1.14-1.16 (1.16 Q6). MI450 host failures stay out of the release notes.
