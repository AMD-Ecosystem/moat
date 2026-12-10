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

Added by porting session 1 (2026-12-10): at `a4494aa9` the new 1.17 test `test_fabricarray_struct_tile_sort` raises `Warp CUDA error 700` on gfx942 and hangs its worker, which spoils every later class on that worker and holds the suite until the runner's one-hour limit. Until it is fixed, run the full suite without its two cases (porting session 1, finding 1, has the recipe) and run `test_fabricarray.py` on its own.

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

## Porting session 1 (2026-12-10, linux-gfx942 MI300X, porter): Phase 0

Requested by jeff Daily: Phase 0 of `plan.md` only (the two carry merges, then the first-build commits C.1, A.1 link symbols, A.4), stopping before Phase 1 because Q1 and Q2 decide Phase 1's behavior. Two MI300X (`gfx942:sramecc+:xnack-`, 64 KiB shared memory per block), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept; `amd-smi process -g 0 1` empty before the runs; every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <timeout> <python args>`, under `utils/timeit.sh warp-1.17 test`). Lock taken with `set-state warp-1.17 linux-gfx942 porting`.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17) came with ROCm 10.1.0 linked in from the image's environment through a `.pth` (`venv-base-links`). A plain upgrade would have uninstalled 10.1.0 through those links, i.e. from the shared image environment, so ROCm 10.2.0 went into the job venv's own site-packages with `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0"`, which shadows the linked 10.1.0 (the image's environment was left as it was). `rocm-sdk init`; `python -m rocm_sdk version` 10.2.0; `python -m rocm_sdk test` 27 OK. Also `ruff==0.15.20`, `clang-format==22.1.5` (the `.pre-commit-config.yaml` pins).
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src`, local `release-1.16` (`d331b0a6`), `release-1.17` (`f4c57f26`), `release/1.16.1.amd0` (`27b3dd28`, tag `v1.16.1-amd0`); git-lfs 3.4.1 `git lfs pull`; LFS's `pre-push` moved to `.git/hooks/pre-push.lfs-original`, then `protect-fork warp-1.17` (`moat-fork-hook v6`).
- Build (`agent_space/build.sh` under `utils/timeit.sh warp-1.17 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath`. A.9 on this host: the build fetched upstream's new prebuilt LLVM SDK through packman with no problem (`warp-clang: 1.17.0 (LLVM 22.1.8)`).

### Commits (pushed to `release/1.17.0.amd0`, `f4c57f26..a4494aa9`)
| sha | title |
|---|---|
| `afe26400` | Record release-1.16 as superseded by release-1.17 (`merge -s ours`; `git diff --stat release-1.17 HEAD` empty) |
| `0f5d5d00` | [ROCm] Merge the 1.16 HIP port into 1.17 (141 files, +7585/-676 against `release-1.17`) |
| `7a26a396` | [ROCm] Map cudaStreamGetId to hipStreamGetId (A.4) |
| `08353348` | [ROCm] Add cuFuncGetAttribute_f for HIP (A.1 link symbols) |
| `a4494aa9` | [ROCm] Trap on a zero slice step in HIP device code (C.1) |

`advance-head warp-1.17 a4494aa9...`. Integrity clean (`git status --porcelain --untracked-files=no` empty). `jargon.py --port warp-1.17`: clean. `audit-commits warp-1.17`: no finding on the five commits above; its 115 lines are all upstream commits that the merges bring in (titles over 72 characters, no AI disclosure or Test Plan in NVIDIA's own commits), as the plan expected.

Cherry-mark check before step 1 (`git log --cherry-mark --left-only release-1.16...release-1.17`): 15 commits, 4 `=`, 8 version/changelog, 3 under other ids (`54f6d5ec` = `2421faf0`; `8712da82` + `8fffdc12` = `ee184d6c`), as the plan says.

Merge resolutions: exactly the plan's 9 conflicting files, each resolved as its table says. Details beyond the table:
- `warp/tests/geometry/test_bvh.py` had 4 hunks, not 2: the two registration blocks conflicted too. The tiled BVH query tests run on every device as 1.17 has them (1.17 moved them from `cuda_devices` to `devices`); the two dense tiled query tests from the port's GH-2181 backport (`fa21adcb`, cherry-picked onto the 1.15 line; 1.17 does not have the fix) stay on `cuda_devices`. The backport's native change to the tiled traversal merged cleanly.
- `unittest_suites.py`: the four imports in isort order (`test_cuda_max_registers`, `test_cuda_smem_spilling`, `test_hip_alloc_cache`, `test_kernel_attributes`); all four classes registered.
- `ruff check` / `ruff format --check` on the six Python files and `clang-format --dry-run` on the three native files: clean.

First build failures, all as the plan predicted, each fixed in its own commit:
1. `cuda_util.h:294: 'cudaStreamGetId' was not declared` -> A.4, one `hip_compat.h` line.
2. `builtin.h:2034: use of undeclared identifier '_wp_assert'` in the HIP device pass of the AOT `.cu` files (`sort.cu`, `volume.cu`): there `__CUDA_ARCH__` is undefined, so 1.17's `slice_assert_step_nonzero` took its host branch. Under hipRTC (`__CUDA_ARCH__` defined to 1) it would have reached `__trap()` instead. C.1: device branch on `defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)`, `__builtin_trap()` under HIP, the `tile.h:562-568` pattern.
3. `warp.cu:6206/6226/6228: use of undeclared identifier 'cuFuncGetAttribute_f'`: the port had guarded the declaration in `cuda_util.h` out of HIP builds (`#if !WP_ENABLE_HIP`), because only the CUDA-only cluster probe used it. A.1 removes that guard, defines `cuFuncGetAttribute_f` in the HIP section of `cuda_util.cpp` as `hip_driver_result(hipFuncGetAttribute(pi, attrib, hfunc))`, and maps `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`, `_NUM_REGS`, `_LOCAL_SIZE_BYTES`. That only makes the library link. It adds no docstring and makes no decision on what `wp.get_cuda_kernel_properties()` should mean on AMD (Q2). (The guard removal was folded into the A.1 commit locally before the push.)

Build after the three commits: "Warp build succeeded". The only other output is two existing cuBQL `-Wdeprecated` warnings on `cudaMemPoolSetAttribute`.

Design-rule check: `git diff release-1.16 release-1.17 -- warp/native | grep '^+.*__CUDA_ARCH__'` finds a single new gate, the C.1 one. Every boolean `#if defined(__CUDA_ARCH__)` left in `warp/native` (outside cuBQL and NanoVDB) is either an `#elif` after a HIP branch or a host-only check, as in 1.16.

### Phase 0 proof (gfx942, head `a4494aa9`)
- Banner from the source build: `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`, both GPUs, `CUDA peer access: Supported fully`; `wp.config.version` = `warp.__version__` = `1.17.0+rocm10.2.amd0`; native `wp_version()` `1.17.0`; kernel cache directory `.../1.17.0+rocm10.2.amd0`. `_amd_revision: int = 0`; `VERSION.md`, `config.py`'s `version`, and `version.h` all say `1.17.0`, with no label.
- `-s autodetect -p <file>`: test_version 11 OK, test_devices 20 OK, test_codegen 252 OK, test_launch 62 OK. The 8 `Warp CUDA error` lines in test_launch come from its `*_block_dim_failure` tests, which expect the launch to fail and pass.
- Development wheel (`python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64`): `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 36,688,128 bytes, sha256 `fe0457d1738a8bac16ae2c01450d98fbb6a062a67854935fd09beb6b710038cb`, 596 files. METADATA: `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`, no NVIDIA CUDA classifier, no `cuda-LICENSE`/`libmathdx-LICENSE`. Packaged marker `warp/bin/warp.so.rocm` = `b'\n10.2.0\n'`, and no member path contains the build path. WHEEL `Tag: py3-none-manylinux_2_28_x86_64`. 1.17's new `p.os == machine_os()` library filter in `setup.py` still packages `warp.so.rocm` (plan risk 7). This is evidence for the check only. It is not a release file.
- CPU-only suite (`HIP_VISIBLE_DEVICES= python -m warp.tests -s autodetect --maxjobs 24 --junit-report-xml <xml>`; worktrees `agent_space/pristine117` at `f4c57f26` and `agent_space/portcpu117` at `a4494aa9`, each `python build_lib.py --no-cuda -j 56` -> "Warp build succeeded"; compared by `classname.name` with `agent_space/cmpx.py`):

| run | result |
|---|---|
| pristine `release-1.17`, CPU-only build | Ran 3827 tests in 90.7 s, **OK (skipped=576)** |
| port `a4494aa9`, CPU-only build | Ran 3882 tests in 91.2 s, **OK (skipped=609)** |
| port `a4494aa9`, ROCm build (gfx942), no GPU visible | Ran 3882 tests in 91.8 s, **OK (skipped=611)** |

  Every test that passes on pristine also passes on the port's CPU-only build. None is absent and none fails. The ROCm build with no GPU visible differs in two tests that skip, exactly as in 1.16: `TestClusterDim.test_aot_cluster_dim_below_sm90_errors` ("Compiling for an AMD GPU requires the target device", the 1.16 `is_hip` guard) and `TestCudaProfiler.test_noop_on_cpu_build` ("Requires a CPU-only build"). No run printed a `Warp CUDA error` line.
- GPU regression baseline against the released 1.16 wheel: see the next subsection.
- **Not done here: the nvcc build and `cuda_pp.sh`.** This host has no CUDA toolkit. That line goes to the coordinator, the mi355 host with nvcc 12.8: `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32` at `a4494aa9`, plus `cuda_pp.sh release-1.17 a4494aa9`. Native/build files touched for nvcc: `hip_compat.h` (HIP only), `cuda_util.cpp` (HIP section only), `cuda_util.h` (the removed guard exposes a declaration CUDA already had), `builtin.h` (`slice_assert_step_nonzero`: the CUDA branch is unchanged, and the predicate only adds `|| defined(__HIP_DEVICE_COMPILE__)`), and through the merge `build_lib.py`, `setup.py`, `sort.cu`, `tile_reduce.h`.

### GPU regression baseline against the 1.16 release wheel (gfx942, both GPUs)
The 1.16 release wheel was fetched with `gh release download v1.16.1-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`. Its sha256, `836a2c1edae1b515820d48d9d69984af53b2d69e180ad7ea147f4b7beca62268`, is the released value recorded in warp-1.16's notes. It was unpacked with `unzip` into `agent_space/w116` and imported through `PYTHONPATH` (banner `Warp 1.16.1+rocm10.2.amd0`). Every run: `python -m warp.tests -s autodetect --maxjobs 16 --junit-report-xml <xml>`, compared with `agent_space/cmpx.py` (by `classname.name`, then by name).

| run | result |
|---|---|
| 1.16.1 release wheel | Ran 12357 tests in 608.9 s, FAILED (failures=1, skipped=215): `TestAsync.test_copy_s2c_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_Graph_AccessSrcDst`, 125184 of 1000000 (12.5 %), the #16355 signature; 27 `Warp CUDA error` lines |
| 1.17 at `a4494aa9`, run 1 | **spoiled**: `TestFabricArray.test_fabricarray_struct_tile_sort_cuda_0` raised `Warp CUDA error 700: an illegal memory access` (first at `wp_memcpy_d2h`) and that worker printed 7923 error lines. Later test classes on the same worker then failed (205 TestSpatial, 32 TestTileStruct, 22 TestSnippets, 18 TestTileSolve, 16 TestSGD, ...), and the worker spun on the CPU with both GPUs idle. Stopped by hand after 45 minutes; no junit report. |
| 1.17 at `a4494aa9`, run 2, without the two struct tile-sort cases | **Ran 12796 tests in 678.6 s, FAILED (failures=7, skipped=230)**; 27 `Warp CUDA error` lines, the same kinds as the 1.16 wheel's (906 capture-dependency, 719/1 from the expected-failure launch tests, 2 out of memory from the opt-in cache fill test, 1 x 900) |

Run 2 drops the two cases with `agent_space/dropts/sitecustomize.py`, put first on `PYTHONPATH`. It wraps `unittest.TestLoader.getTestCaseNames` to drop names containing `struct_tile_sort`. The source tree was not modified.

Per test against the 1.16 wheel: of the 12141 tests that passed there, two did not pass in run 2, and **neither is a 1.17 regression**:
- `TestAsync.test_copy_c2s_d2d_SrcPoolOn_DstPoolOff_NoStream_NoGrad_NoGraph_AccessBoth`: 124928 of 1000000 (12.5 %) in a pool-off destination. This is the #16355 intermittent (the 1.16 wheel run hit a sibling case). It passed alone 3 times (`-m unittest warp.tests.cuda.test_async.TestAsync.<name>`).
- `TestVolume.test_volume_write_cpu` (subtest `volume_name='vec3f', codec='zip'`): 160 of 5195840 values differ after an NanoVDB save and load on the CPU. That is CPU-only code that neither 1.17 nor the port changes (`git diff release-1.16 release-1.17` and `git diff release-1.17 a4494aa9` on `test_volume.py`, `volume.cpp`, `volume.h`: empty). `-p test_volume.py` alone: 93 OK, 3 runs. The CPU case also passed in the 1.16 wheel run and in all three CPU-only suites above. It was seen once under the full GPU suite's load; worth a look if it recurs.
- 4 tests that pass on the 1.16 wheel are absent in 1.17 (`TestModuleContamination.test_function_validation_failure_contamination_{cpu,cuda_0,cuda_1}`, `TestOptions.test_cpu_isa_output_name_differentiation`). Pristine `release-1.17` does not have them either, so upstream removed them.
- No test that ran on 1.16 newly skips. The 15 new skips are all new 1.17 tests: 8 conditional graph nodes (1.14 ruling), 2 graph capture pause/resume, 2 "NVRTC has no cluster-capable target", 1 "NVRTC does not support sm_94" (the AOT test's arch check that the plan's section E names), and 2 Windows-only (PE TLS, long paths). 443 tests are new in 1.17.

The other 5 failures of run 2 are new 1.17 tests. They are Phase 1 and Phase 3 work and were not fixed in this round (see next subsection).

### Findings for the next rounds (not fixed here; Phase 0 stops before Phase 1)
1. **`test_fabricarray_struct_tile_sort` (new in 1.17, not in the plan) faults the GPU and hangs the worker** (Phase 3). The kernel `fa_struct_tile_sort_kernel` loads 8 `int` keys and 8 `FabricArrayTilePayload` structs (a `fabricarray[float]`, an `indexedfabricarray[float]` and an `int`) into shared tiles with `block_dim=32`, then calls `wp.tile_sort(keys, values)`. On gfx942 (wave64, so half a wavefront) this gives `Warp CUDA error 700` on `cuda_0`, after which the process never finishes. It reproduces alone (`-p test_fabricarray.py`: hung, killed after 10 minutes). The rest of test_fabricarray, 43 tests, passes without the two cases (`agent_space/fa_minus_tilesort.py`). Not characterized further (block_dim 64, a plain struct payload, debug mode), because a 700 on a shared card was not worth risking while the suites ran. **Validators and later rounds must run the full suite without these two cases until it is fixed, or the runner hangs until its one-hour limit.**
2. **`TestBvh.test_bvh_query_runtime_kind_cuda_{0,1}`** (new 1.17 kind-erased query, C.3, Phase 3): reproduces alone. The first check (ray query through the runtime-chosen `BvhQuery` against the static `bvh_query_ray`) finds 41 of 100 hit flags missing on the erased path; it only loses hits and never adds one. `test_bvh_query_erased_func_param` and the static sphere/capsule tests pass.
3. **`TestKernelAttributes.test_cuda_kernel_properties_accepts_external_constant_params_cuda_{0,1}`**: `register_count` is 0 from `hipFuncGetAttribute(HIP_FUNC_ATTRIBUTE_NUM_REGS)` for that kernel, and the test asserts > 0. The other 37 tests in the file pass or skip (2 skips). This is Phase 1, where Q2 decides what the query reports on HIP and how it is documented.
4. **`TestModuleParallelLoad.test_force_load_restores_cuda_context_on_failure`** (new in 1.17, not in the plan; Phase 1): the test sets the current context to `None`, makes a module load fail, and asserts `wp_cuda_context_get_current()` is `None` afterwards. On HIP it returns the primary context, because the port's `cuCtxGetCurrent_f` (`cuda_util.cpp:155-169`) maps "no current context" to the current device's primary context (HIP always has a current device). Reproduces alone. Needs a HIP decision in Phase 1 (a capability skip naming the reason, or a context-emulation change); the test's real subject, that the caller's context is restored after the failure, should still be covered on HIP.
5. Phase 1 should also re-derive the "NVRTC does not support sm_94" skip, the AOT arch check that section E of the plan names.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.17 --release`) so the next round can be dispatched on any platform. Not `ported`: Phase 0 is done on gfx942 apart from the CUDA compile, and Phases 1-6 are open. Next:
- the nvcc build and `cuda_pp.sh` at `a4494aa9` on the mi355 host;
- Q1 and Q2 rulings from jeff, then Phase 1 (findings 3-5 above with A.1-A.7);
- Phase 2;
- Phase 3, including findings 1 and 2.

## CUDA compile check (mi355), a4494aa9

2026-12-10, requested by jeff Daily: Phase 0's "nvcc build and `cuda_pp.sh`" line, which the gfx942 porter could not run (no CUDA toolkit there). Method as warp-1.16's "Check on linux-gfx950". Not a porter round: orient run only to sync, no lock taken (the lock record stays as it is), no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `a4494aa9` builds with nvcc. Its CUDA path differs from pristine `release-1.17` only by the carried 1.16 port and, from the Phase 0 commits, by `__LINE__` values. Nothing here for the next porter round.

### Clone
`GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`. Fetched local `release-1.17` (`f4c57f26`), `release-1.16` (`d331b0a6`), `release/1.17.0.amd0` (`a4494aa9`) and `release/1.16.1.amd0` (`27b3dd28`). Push URL set to `DISABLED`. Detached at `a4494aa94ab680de712111c5786c7695e14ff5a2`, then `git lfs install --local --skip-repo` and `git lfs pull` (git-lfs 3.4.1), and LFS's `pre-push` removed. Integrity: `git status --porcelain --untracked-files=no` was empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 41 s. `warp.so` is 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes. `warp-clang` used LLVM from packman. Gencodes: sm_52 through sm_90, sm_100, sm_120, plus compute_75 and compute_120 PTX. Diagnostics, the same kinds as every earlier warp check: 13 nvcc "offline compilation for architectures prior to '<compute/sm/lto>_75'" warnings, and 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import. Host `.cpp` units compile with `-Werror`, and nothing else was printed.

### 2. Preprocessed units (`cuda_pp.sh`)
I used warp-1.14's `cuda_pp.sh` (`notes-session20-scripts.md`; a `diff` against the notes copy is empty). It runs at sm_90, without libmathdx, and keeps the device (`.cpp1.ii`) and host (`.cpp4.ii`) units. I ran it at `release-1.17`, `afe26400`, `0f5d5d00`, `7a26a396`, `08353348`, `a4494aa9`, and on the 1.16 pair `release-1.16` / `27b3dd28`. At every revision all 14 `.cu` files preprocess (28 units) and 13 objects compile. `apic.cu` is included by `warp.cu`, as on 1.16. Build paths are normalized. The per-step comparison is `pp_cmp.sh` (warp-1.14).

| step | result |
|---|---|
| `release-1.17` -> `afe26400` (`merge -s ours`) | 28 identical |
| `afe26400` -> `0f5d5d00` (1.16 port merge) | 28 differ, see the carried-delta check below |
| `0f5d5d00` -> `7a26a396` (A.4, `hip_compat.h`) | 28 identical |
| `7a26a396` -> `08353348` (A.1) | 2 identical (`apic`), 26 line-only |
| `08353348` -> `a4494aa9` (C.1) | 14 device units identical; the 14 host units differ in one line each, a `__LINE__` value |

- **Carried-delta check.** For each of the 28 units I compared the sorted `diff` lines of `release-1.17` -> `0f5d5d00` with those of `release-1.16` -> `27b3dd28` (`delta_cmp.sh -L`; `__LINE__` values after `"tree/warp/native/<file>", ` are replaced with `L`, including the `unsigned(N)` form). **All 28 are the same.** So is `release-1.17` -> `a4494aa9` against the same 1.16 pair: 28 the same, 4,724 diff lines in total. The merge therefore gives the CUDA path exactly the 1.16 port's changes. Those were checked on 1.16 by this host's nvcc compile at `4b8b464d` and by the two-V100 GPU run at `27b3dd28`. Without the `__LINE__` normalization, 27 of 28 differ, only because 1.17's headers moved the line numbers.
- **A.1 declaration** (`08353348`). The only CUDA-visible change is the removal of the two `#if !WP_ENABLE_HIP` / `#endif` lines around `cuFuncGetAttribute_f` in `cuda_util.h`. The declaration was already active under CUDA. The 26 line-only units differ only in `cuda_util.h` `check_cu`/`check_cuda` `__LINE__` values, all shifted by exactly 2 (182 occurrences). The `cuda_util.cpp` and `hip_compat.h` additions sit in HIP sections and reach no CUDA unit.
- **C.1 predicate** (`a4494aa9`). Every device unit is identical, so the CUDA `__trap()` branch of `slice_assert_step_nonzero` is unchanged. In each host unit the only difference is `_wp_assert("slice step cannot be zero", "tree/warp/native/builtin.h", unsigned(2034))` -> `unsigned(2038)`, from the 4 inserted preprocessor lines. `pp_cmp.sh` reports these 14 as DIFF only because its line regex expects `, N)` and not `unsigned(N))`. `warp.o` has the same size (766,480 B) and the same `nm -S --defined-only` (names, sizes, types) at `0f5d5d00` and `a4494aa9`, and all 13 object sizes match between the two.
- Not done: `cuobjdump -sass` (this CUDA 12.8 install has no `nvdisasm`, as recorded on 1.16).

### Scripts
`agent_space/scripts/cuda_pp.sh` and `pp_cmp.sh` are warp-1.14's, verbatim. New:

`agent_space/scripts/delta_cmp.sh`:
```
#!/bin/bash
# For each preprocessed unit, compare the sorted diff lines of A1 -> B1 with those of A2 -> B2
# (build paths normalized; with -L also __LINE__ values). Usage: delta_cmp.sh [-L] <A1> <B1> <A2> <B2>
L=0; [ "$1" = -L ] && { L=1; shift; }
norm() { sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g' "$1" | if [ $L = 1 ]; then sed -E 's#("tree/warp/native/[a-z_]+\.(cu|h)", (unsigned\()?)[0-9]+#\1L#g'; else cat; fi; }
d() { diff <(norm "$1") <(norm "$2") | grep '^[<>]' | sort; }
for f in "$1"/*.i; do
  b=$(basename "$f")
  if cmp -s <(d "$1/$b" "$2/$b") <(d "$3/$b" "$4/$b"); then echo "SAME $b $(d "$1/$b" "$2/$b" | wc -l)"
  else echo "DIFFERENT $b $(d "$1/$b" "$2/$b" | wc -l) vs $(d "$3/$b" "$4/$b" | wc -l)"; fi
done
```
Phase 0's "nvcc build and `cuda_pp.sh`" at `a4494aa9`: done.
