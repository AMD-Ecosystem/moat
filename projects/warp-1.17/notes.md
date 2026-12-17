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

Added by porting session 1 (2026-12-10): at `a4494aa9` the new 1.17 test `test_fabricarray_struct_tile_sort` raises `Warp CUDA error 700` on gfx942 and hangs its worker, which spoils every later class on that worker and holds the suite until the runner's one-hour limit. Until it is fixed, run the full suite without its two cases (porting session 1, finding 1, has the recipe) and run `test_fabricarray.py` on its own. Fixed by porting session 4 (`2df21085`): from `4c51188a` on, run the full suite with every case included.

Added by porting session 2 (2026-12-10): two once-seen suite-load failures on gfx942 at `58b71c06`, both passing alone; rerun each alone before calling a failure: `TestArray.test_array_runtime_zero_step_cuda_*` (its subprocess has a 120 s timeout) and `TestDevices.test_devices_can_access_self_cuda_1`.

Added by porting session 4 (2026-12-10): add the `usd-core` package to the test environment, or `test_mesh_query_aabb.py`, `test_mesh_query_point.py` and `test_mesh_query_ray.py` skip 27 tests ("Requires usd-core"). From `4c51188a`, hipRTC compiles every kernel with `-mllvm -enable-dfa-jump-thread=false` (session 4, finding 2), so per-thread BVH and mesh query timings are a few percent slower than at earlier heads by design.

Added by porting session 5 (2026-12-11): the linux-gfx1201 host's two pinned cards are now 16 GiB Radeon RX 9070 XTs, not 32 GiB R9700s; run the full suite there with `--maxjobs 4`, because at 6 the workers run the card out of device memory (session 5, finding 1).

Added by the linux-gfx942 validation of 2026-12-16: on the mi300 host, `-p "test_tile*.py" --maxjobs 8` with both GPUs visible stalls (workers spinning in copy-engine calls, GPUs idle, no output). The released 1.16.1 wheel does the same, so it is the host, not the port. Run that tile command with `HSA_ENABLE_SDMA=0`, or one GPU at a time, and stop any run with a log that has not grown for two minutes ("Validation 2026-12-16 (linux-gfx942, validator)", host finding).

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
## Porting session 2 (2026-12-10, linux-gfx942 MI300X, porter): Phase 1

Requested by jeff Daily: Phase 1 of `plan.md` (A.1 per Q2 (a), A.2 per Q1 (a), A.3-A.7) plus session 1's findings 3-5; findings 1-2 (struct tile_sort fault, kind-erased BVH query) left for Phase 3 untouched. Two MI300X, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (`amd-smi process -g 0 1` empty before the runs); every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh`, under `utils/timeit.sh warp-1.17 test`). Lock re-taken with `set-state warp-1.17 linux-gfx942 porting` (no earlier holder: session 1 had released it).

### Environment
Same recipe as session 1, in this job's own directory: ROCm 10.2.0 into the job venv with `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" ruff==0.15.20 clang-format==22.1.5` (`rocm-sdk init`; `python -m rocm_sdk test` OK). Fork clone `projects/warp-1.17/src` with `GIT_LFS_SKIP_SMUDGE=1 git clone --reference <session 1 clone> --dissociate --branch release/1.17.0.amd0`, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.17`. Build: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath` -> "Warp build succeeded". CPU-only build of the final head in a worktree (`python build_lib.py --no-cuda -j 32`): "Warp build succeeded" (it compiles the changed `warp.cpp` stub).

### Commits (pushed to `release/1.17.0.amd0`, `a4494aa9..58b71c06`)
| sha | title | plan item |
|---|---|---|
| `f7a558c7` | [ROCm] Pass extra CUDA include directories to hipRTC | A.3 |
| `70960295` | [ROCm] Document kernel properties and register options on AMD GPUs | A.1 (Q2), A.2 (Q1) |
| `eeb0e77a` | [ROCm] Adapt the kernel attribute tests to AMD GPUs | finding 3, section E arch check |
| `db8513c3` | [ROCm] Check context restore after a failed module load on HIP | finding 4 |
| `e6557399` | [ROCm] Check the AMD GPU artifact in compile_aot_module test | finding 5 |
| `58b71c06` | [ROCm] Test a sort captured outside Warp with the allocation cache | A.5 |

`advance-head warp-1.17 58b71c06...`. Integrity clean (`git status --porcelain --untracked-files=no` empty). `jargon.py --port warp-1.17`: clean. `prose.py` on the six bodies: clean. `audit-commits warp-1.17`: no finding on the six commits. `ruff format`/`ruff check` on the six Python files and `clang-format --dry-run` on `warp.cu`, `warp.h`, `warp.cpp`: clean.

**Native and build files touched (for the coordinator's nvcc build and `cuda_pp.sh` at `58b71c06`):** `warp/native/warp.h`, `warp/native/warp.cpp` and `warp/native/warp.cu`, all in `f7a558c7` and all on `wp_hip_compile_program` only: two parameters (`int num_include_dirs, const char** include_dirs`) after `include_dir` in the declaration, in the CPU-only stub in `warp.cpp`, in the HIP definition and in the non-HIP stub at the end of `warp.cu` (the `#else` of `WP_ENABLE_HIP`, which the CUDA build compiles); the HIP definition adds one `-I` loop. No CUDA code path changes, so the preprocessed CUDA units should differ from `a4494aa9` only in that stub's signature. Python: `warp/_src/build.py` (HIP branch), `warp/_src/context.py` (ctypes argtypes, docstrings). Session 1's list for `a4494aa9` still stands for the earlier heads.

### A.1 kernel properties (Q2 (a)) and finding 3
The native part was already in session 1's `08353348` (`cuFuncGetAttribute_f` = `hip_driver_result(hipFuncGetAttribute(...))`, the three attributes mapped). This round added the docstring sentence to `wp.get_cuda_kernel_properties()`: on AMD GPUs `register_count` counts vector registers per lane, 0 for a kernel that uses none, and `local_memory_size` is scratch per lane. No AMD-only keys.

Finding 3, why `register_count` was 0 for `external_constant_params_attribute_kernel`: its body (`value = params.value`) is dead code, and the external-constant-params entry point has no grid-stride loop, so hipRTC emits a lone `s_endpgm`. Probe `agent_space/probes/regs.py` plus `llvm-readelf --notes` / `llvm-objdump -d --mcpu=gfx942` on the cached `.hsaco`: `ecp_empty` `.vgpr_count: 0`, `.sgpr_count: 6`, code `s_endpgm`, query `{'register_count': 0, 'local_memory_size': 0}`; an empty ordinary kernel (`plain_empty`, grid-stride loop and the tile allocator init left) `.vgpr_count: 2`, query 2; `plain_tid` 12. So HIP reports the code object's real VGPR count and the query is correct; no native change. The test now checks `>= 0` for that kernel on HIP only (`eeb0e77a`), the CUDA assertion is unchanged, and the docstring says 0 is possible.

Same commit, the plan's section E arch check: `test_cuda_kernel_properties_avoids_cluster_configuration` skipped on `device.arch < 90`, which on gfx942 (arch 94) went on to the NVRTC target search and skipped with "NVRTC has no cluster-capable target". Now `if not device.is_cluster_launch_supported` (CUDA: `not is_hip and arch >= 90`, the same test there), skipping on HIP with "Device does not support thread block clusters."

### A.2 register options (Q1 (a))
No code change: hipRTC defines no `__CUDACC_VER_MAJOR__`, so `WP_MAXNREG`/`WP_ENABLE_SMEM_SPILLING` expand to nothing. One sentence each in the `@wp.kernel` docstring ("It has no effect on AMD GPUs." / "The option has no effect on AMD GPUs.") and the same in the kernel option table of `docs/user_guide/configuration.rst`, which repeats the docstrings. `test_cuda_max_registers.py` 7 OK, `test_cuda_smem_spilling.py` 9 OK.

### A.3 HIP extra include directories
`build.py` already built the `cuda_include_dirs` array for NVRTC; the HIP branch now passes it to `wp_hip_compile_program`, which adds `-I<dir>` after `-I<warp/native>` in list order (NVRTC's order). Hand test `agent_space/probes/incdirs.py`: headers in two directories outside the tree (`inc_a/probe_a.h` includes `inc_b/probe_b.h`), `extra_cuda_preamble='#include "probe_a.h"'`, a `wp.func_native` calling the header's function: values `3 * i` on cuda:0 (compiled), cuda:1 and CPU. `test_external_build.py` 25 OK.

### A.4 hipStreamGetId
No code change beyond session 1's mapping. Probe `agent_space/probes/streamid.py` (ctypes on the venv's `libamdhip64.so.7`, ROCm 10.2.0): null stream id 1, per-thread stream id 2; 20000 create/destroy cycles (alternating blocking and non-blocking flags) plus 64 live streams: every id unique, ids increase monotonically (3 to 20066), so the sort's global cache keyed by stream id cannot see a reused id. `get_stream_id()` is a runtime-API call on both backends and is only called outside capture (its comment), so a failure leaves the same last-error state as `cudaStreamGetId` does on CUDA; not changed.

### A.5 allocation cache with the explicit stream
Read-through of the merged `wp_alloc_device_async(context, size, stream, tag)`, `alloc_cache_*` and 1.17's `sort.cu`:
- Outside capture the sort's global buffer uses `wp_alloc_device` (current stream) and is served by the cache as before.
- Ephemeral buffers in a registered top-level capture are allocated on the capturing stream, so the cache is bypassed (capture rule 1) and the in-capture free takes the 1.16 Q8 path.
- `cached_side_alloc`'s async branch allocates on the per-context side stream, which is not capturing, so it reaches the cache. The cache files freed blocks under the context's current stream, so a side-stream request is always a miss, which the cache fills with `hipMalloc` in relaxed capture mode (`alloc_cache_hip_malloc`), legal while another stream captures. At graph destruction the block comes back through `wp_free_device_async` (`is_async = true`), which finds it in `cache.blocks` and returns it to the cache (or `deferred_free` during another capture, then the cache); it never reaches `hipFreeAsync`.
- On HIP the async side branch is reached only from an unregistered capture: the child-graph case needs `capture_while`/`capture_if`, which skip on HIP (1.14 ruling). No 1.17 test captures a sort outside Warp, so `58b71c06` adds `test_sort_side_alloc_during_unregistered_capture` to `test_hip_alloc_cache.py`: `hipStreamBeginCapture` (global mode) directly, `wp.utils.radix_sort_pairs` of 50000 pairs inside, instantiate and launch twice, compare with a stable `np.argsort`. Passes on cuda_0 and cuda_1 (printing upstream's leak warning for unregistered captures, hence `check_output=False`). `test_hip_alloc_cache.py`: 24 run, OK (2 skips, the opt-in OOM fill).
- **For Phase 2 (B.1, plan risk 2), measured here:** the same case with the cache off (`WARP_ENABLE_HIP_ALLOC_CACHE=0`, `agent_space/probes/sortcap_nocache.py`) gives `Warp CUDA error 900: operation not permitted when stream is capturing (in function wp_alloc_device_async, warp/native/warp.cu:1172)` and wrong results: the side allocation reaches `hipMallocAsync`, the deferred `hip-mallocasync-refused-during-blocking-stream-capture` defect. The plan's synchronous `wp_alloc_device_default` branch on HIP is still to do; the new test only runs with the cache on.

### A.6 launch extent
No change. 1.17 rejects 1-D extents above `2**31` in Python for scalar `wp.tid()` kernels (`codegen._SCALAR_TID_MAX_EXTENT`). The port's HIP cap in `wp_cuda_launch_kernel` limits a grid-stride launch to `0xFFFFFFFF / block_dim` blocks, which only binds above 2^32 - 1 threads, so every extent the Python check allows launches uncapped; larger extents (allowed for kernels without scalar `tid`) still loop, and the lean 3-D path keeps `grid_x * block_dim <= 2^24`. `test_launch.py` 62 OK (its 8 error lines are the expected block_dim failures), `test_large.py` 22 OK on gfx942. Still owed: `test_large.py` on the Windows APU (plan A.6, Phase 5).

### A.7 the 64 KiB skips under 1.17's messages
Each guarded case run on cuda:0 with the skip helper patched out (`agent_space/probes/noskip.py`; source not modified) fails on the 64 KiB device with 1.17's budget message, which reports the static size HIP returns:
| case | request | static (HIP) | available |
|---|---|---|---|
| `test_tile_shared_mem_large` (forward, block 256) | 65536 | 1024 | 64512 |
| `test_tile_assign_2d` (backward, block 32) | 65536 | 128 | 65408 |
| `test_tile_reduce_axis_tier2` (backward, block 64) | 65536 | 528 | 65008 |
| `test_tile_matmul_fragment_shapes_float64` largest shape (backward, block 16) | 81920 | 64 | 65472 |

All four need more than 64 KiB of dynamic memory alone, so the skips stand as they are. The helper's static estimate (`4 * block_dim + 1024`) is above every measured static size (conservative). `test_tile_shared_memory.py` 79 run, OK (2 skips, "Needs 67584 bytes"), including `TestTileSharedMemoryMessages`. The 160 KiB case (gfx950) stays with the validators per the plan.

### Finding 4: context restore on a failed load
`test_force_load_restores_cuda_context_on_failure` clears the current context and expects `None` afterwards; under the port's emulation HIP always has a current device, so "none" reads back as the device's primary context. Kept the subject on HIP (`db8513c3`): make `cuda:1`'s context current, fail a load on `cuda:0`, check `cuda:1`'s context is current again; skip with a reason on a one-GPU HIP host. Mutation check: with `force_load()`'s `wp_cuda_context_set_current(saved_context)` removed, the HIP test fails (`246642736 != 246642800`); restored, it passes (`test_module_parallel_load.py` 11 OK). CUDA path unchanged (`assertEqual(..., None)`).

### Finding 5: the sm_94 AOT skip
On HIP `nvrtc_supported_archs` is empty and explicit `arch=` targets are NVRTC compute capabilities (`build_cuda` refuses an AMD compile without a target device), so "NVRTC does not support sm_94" was the wrong reason. `e6557399`: on HIP compile for the device only and check one `.hsaco` artifact whose name has the device's target (`gfx942_sramecc+_xnack-`); the CUDA branch is unchanged. `test_module_aot.py` 41 run, OK (3 skips, all NVRTC-only tests).

### Phase 1 proof (gfx942, head `58b71c06`, `-s autodetect -p <file>`)
| file | result |
|---|---|
| test_kernel_attributes | 39, OK (skipped=2) |
| test_cuda_max_registers | 7, OK |
| test_cuda_smem_spilling | 9, OK |
| test_external_build | 25, OK |
| test_launch | 62, OK |
| test_tile_shared_memory | 79, OK (skipped=2) |
| test_hip_alloc_cache | 24, OK (skipped=2) |
| test_mempool | 12, OK (skipped=2) |
| test_streams | 56, OK (skipped=4); 15 error lines from its expected-failure capture tests (906 x14, 900 x1) |
| test_graph | 78, OK (skipped=13) |
| test_large | 22, OK |
| test_module_parallel_load | 11, OK |
| test_module_aot | 41, OK (skipped=3) |

Full suite without the two struct tile-sort cases (`agent_space/dropts` first on `PYTHONPATH`, `--maxjobs 16`): **Ran 12798 tests in 757.6 s, FAILED (failures=4, errors=1, skipped=229)**, 27 `Warp CUDA error` lines (the same count as session 1's run 2). Against session 1's run 2 at `a4494aa9`: findings 3, 4 and 5 now pass (`test_cuda_kernel_properties_accepts_external_constant_params_cuda_{0,1}`, `test_force_load_restores_cuda_context_on_failure`, `test_compile_aot_module_returns_cuda_artifact_paths`); nothing is absent. Failures left:
- `TestBvh.test_bvh_query_runtime_kind_cuda_{0,1}`: finding 2, Phase 3, unchanged (41 of 100).
- `TestAsync.test_copy_i2f_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_Graph_AccessDstSrc`: 124928 of 1000000 (12.5 %), the #16355 signature; passed alone 3 times.
- `TestArray.test_array_runtime_zero_step_cuda_0`: its subprocess (`_trigger_runtime_zero_step`) hit the test's 120 s timeout under suite load; passed alone 3 times (about 1.3 s each), and `cuda_1` passed in the same run. Watch it in Phase 3 (C.1 is the trap it exercises).
- `TestDevices.test_devices_can_access_self_cuda_1`: `device.can_access(cuda:0)` False while `is_mempool_access_enabled` True, once; passed alone 3 times and `test_devices.py` (20) passed as a file. Probably state left by an earlier test in the same worker; no Phase 1 change touches peer or mempool access. Watch for a recurrence.

`surface.json`: `feature:kernel-properties-query`, `feature:kernel-register-options`, `feature:external-build-options`, `test:kernel-attributes`, `test:external-build`, `test:tile-shared-memory-messages` moved to `covered` with this evidence; `feature:launch-extent-validation` stays owed for the Windows `test_large.py` run. `surface.py check warp-1.17`: fully accounted for.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.17 --release`). Phase 1 is done on gfx942 apart from the CUDA compile. Next:
- the nvcc build and `cuda_pp.sh` at `58b71c06` on the mi355 host (native files above);
- Phase 2: B.1's synchronous side allocation on HIP (the cache-off 900 above), `sparse.cu`, `sort.cpp` TLS;
- Phase 3, including findings 1 and 2.
## CUDA compile check (mi355), 58b71c06

2026-12-10, requested by jeff Daily: Phase 0's "nvcc build and `cuda_pp.sh`" line again, for the Phase 1 head (porting session 2 changed `warp.h`, `warp.cpp` and `warp.cu`; the gfx942 host has no CUDA toolkit). Method as warp-1.16's "Check on linux-gfx950" and the a4494aa9 check above. Not a porter round: orient run only to sync, no lock taken (the lock record stays with linux-gfx942), no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `58b71c06` builds with nvcc. Against `a4494aa9`, the CUDA path changes only by the two new `wp_hip_compile_program` parameters (`int num_include_dirs, const char** include_dirs`) in the `warp.h` declaration and the non-HIP stub in `warp.cu`, plus the `__LINE__` values those added lines shift. Nothing here for the next porter round.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL set to `DISABLED`, local `release-1.17` (`f4c57f26`) and `release/1.17.0.amd0` (`58b71c06`, the tip) fetched, detached at `58b71c06e3c48367dabd866d1b7272f4c08a45e7` (`a4494aa9` is an ancestor), `git lfs install --local --skip-repo`, `git lfs pull` (git-lfs 3.4.1), LFS `pre-push` removed. `git diff --stat a4494aa9 58b71c06 -- warp/native build_lib.py warp/_src/build_dll.py`: `warp.cpp` +2, `warp.cu` +6, `warp.h` +2, matching session 2's list. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 41 s. `warp.so` 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes, both the same as at `a4494aa9`. Gencodes as before: sm_52 through sm_90, sm_100, sm_120, plus compute_75 and compute_120 PTX. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else. Host `.cpp` units, including the changed `warp.cpp`, compile with `-Werror`.

### 2. Preprocessed units (`cuda_pp.sh`)
warp-1.14's `cuda_pp.sh` (the copy in warp-1.14 `notes.md`; `diff` against it empty) and `pp_cmp.sh` (`notes-session20-scripts.md`; `diff` empty), sm_90, no libmathdx, run on `a4494aa9` and `58b71c06` from this clone. Both: all 14 `.cu` files preprocess (28 units) and 13 objects compile (`apic.cu` is included by `warp.cu`).

- `pp_cmp.sh a4494aa9 58b71c06`: 2 IDENTICAL (`apic`), 26 DIFF. The 26 are every unit that includes `warp.h`, which carries the declaration.
- With build paths and `__LINE__` values normalized (`sig_check.sh` below, the same `L` substitution as `delta_cmp.sh -L`): no unit removes a line. 24 units add exactly 2 lines, `int num_include_dirs,` and `const char** include_dirs,` in the `warp.h` declaration. `warp.cpp1.i` and `warp.cpp4.i` add exactly 4 lines, those two in the declaration and the same two in the non-HIP `wp_hip_compile_program` stub at the end of `warp.cu`. No other line is added anywhere. The HIP definition and its `-I` loop reach no CUDA unit.
- `__LINE__` values in the `warp` units, without normalization (35 changed lines in each): of the 379 `warp.cu` values, 342 are unchanged (all up to line 5172, before the HIP definition at 5226), 7 move by +4 (5571 to 5726: the NVRTC compile path between the HIP definition, which gained 4 lines, and the stub) and 30 by +6 (from 6083, after the stub's 2 lines). This matches the source diff exactly.
- Objects: all 13 have the same size at both revisions (`warp.o` 766,640 B), and `warp.o`'s `nm -S --defined-only` (size, type, name) is identical; `wp_hip_compile_program` stays a 0x31-byte `T` symbol. (The a4494aa9 check above recorded 766,480 B for `warp.o`. That check built in another job directory with a different path length, and these objects embed source paths.)
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

### Scripts
`cuda_pp.sh` and `pp_cmp.sh` are warp-1.14's, verbatim. New, `agent_space/scripts/sig_check.sh`:
```
#!/bin/bash
# Per preprocessed unit: diff A -> B with build paths and __LINE__ values normalized; print the
# counts of removed lines, added lines, and added lines other than the two new wp_hip_compile_program
# parameters. Usage: sig_check.sh <dirA> <dirB>
norm() { sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g; s#("tree/warp/native/[a-z_]+\.(cu|h)", (unsigned\()?)[0-9]+#\1L#g' "$1"; }
for f in "$1"/*.i; do
  b=$(basename "$f")
  d=$(diff <(norm "$f") <(norm "$2/$b") | grep '^[<>]')
  rm=$(grep -c '^<' <<<"$d"); add=$(grep -c '^>' <<<"$d")
  other=$(grep '^>' <<<"$d" | grep -vcE '^>     (int num_include_dirs,|const char\*\* include_dirs,)$')
  echo "$b removed=$rm added=$add other=$other"
done
```
Output: `apic.cpp{1,4}.i removed=0 added=0 other=0`, `warp.cpp{1,4}.i removed=0 added=4 other=0`, the other 24 `removed=0 added=2 other=0`.

Phase 1's nvcc build and `cuda_pp.sh` at `58b71c06`: done.

## Porting session 3 (2026-12-10, linux-gfx942 MI300X, porter): Phase 2

Requested by jeff Daily: Phase 2 of `plan.md` only (B.1 graph-capturable sorts on HIP, B.2 `sparse.cu` capturable compaction, B.3 `sort.cpp` TLS), proof with the allocation cache on and off; Phase 3 not started (findings 1-2 stay as recorded). Two MI300X, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (`amd-smi process -g 0 1` empty before the runs); every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh`, under `utils/timeit.sh warp-1.17 test`). Lock re-taken with `set-state warp-1.17 linux-gfx942 porting` (no earlier holder: session 2 had released it).

### Environment
Session 2's recipe in this job's directory: `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" ruff==0.15.20 clang-format==22.1.5` into the job venv (`rocm-sdk init`, `python -m rocm_sdk version` 10.2.0); fork clone `GIT_LFS_SKIP_SMUDGE=1 git clone --reference <session 2 clone> --dissociate --branch release/1.17.0.amd0`, `git lfs pull`, LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`, `protect-fork warp-1.17`. Build: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath` -> "Warp build succeeded" (71 s incremental).

### Commit (pushed to `release/1.17.0.amd0`, `58b71c06..64af4d11`)
| sha | title | plan item |
|---|---|---|
| `64af4d11` | [ROCm] Allocate a sort's capture side buffer without the memory pool | B.1 |

`advance-head warp-1.17 64af4d11...`. Integrity clean (`git status --porcelain --untracked-files=no` empty). `jargon.py --port warp-1.17`: clean. `prose.py` on the body: clean. `audit-commits warp-1.17`: no finding on `64af4d11`. `ruff format --check`/`ruff check` on the test file and `clang-format --dry-run` on `sort.cu`: clean.

**Native and build files touched (for the coordinator's nvcc build and `cuda_pp.sh` at `64af4d11`):** `warp/native/sort.cu` only, in `acquire_temp_buffer`: the `cached_side_alloc(...)` call is now inside `#if WP_ENABLE_HIP` / `#else` / `#endif`, with the CUDA arm the unchanged original line (`cached_side_alloc(size, mempool_supported, ...)`). The preprocessed CUDA units should differ from `58b71c06` only in `__LINE__` values after that point in `sort.cu`. Python: `warp/tests/cuda/test_hip_alloc_cache.py` (test registration and docstring).

### B.1 graph-capturable sorts on HIP
Change (`64af4d11`): in a child-graph or unregistered capture, `acquire_temp_buffer` now calls `cached_side_alloc(size, false, ...)` on HIP, i.e. the synchronous branch upstream uses for devices without memory pools: `wp_alloc_device_default` (`hipMalloc`) in relaxed capture mode, recorded as `is_async = false` and freed with `wp_free_device_default` (`hipFree`, deferred while any capture is active) when the graph is destroyed. The same reason and wording as the 1.15 deterministic-mode capture buffers (`det_buffer_allocation_scope`, `ScopedMempool(device, False)` on HIP); deferral `hip-mallocasync-refused-during-blocking-stream-capture` (warp-1.15) is the HIP defect behind it. With the cache on, the old path only worked because the side-stream request always missed the cache and the miss path used `hipMalloc`; now both settings take the same path and never touch the cache for this buffer.

The registered top-level path (ephemeral graph allocation on the capturing stream, freed in-capture) is unchanged and takes the 1.16 Q8 path (no free node; the graph keeps the block until relaunch with `AutoFreeOnLaunch` or destruction), as the plan expected; covered by the relaunch loops below.

Evidence:
- Before (`58b71c06` build), cache off: `agent_space/probes/sortcap_nocache.py` (session 2's probe) -> `Warp CUDA error 900: operation not permitted when stream is capturing (in function wp_alloc_device_async, warp/native/warp.cu:1172)`, "Warp sort error: Failed to acquire radix sort buffer", wrong results. After: passes, cache off and on.
- `test_sort_side_alloc_during_unregistered_capture` (session 2's test) is now registered for every HIP mempool device regardless of the cache (it was behind `add_cache_test`, so it skipped with the cache off). **Mutation check**: with the `sort.cu` guard reverted and rebuilt, `WARP_ENABLE_HIP_ALLOC_CACHE=0 -p test_hip_alloc_cache.py` -> FAILED (failures=2), the two cases, each printing the error 900 above; with the guard -> OK.
- Matrix probe `agent_space/probes/sortcap_matrix.py` (int keys, float keys over bits 0-24 through the port's bit-range path with +0/-0 keys, segmented sort; 100000 pairs each; uncaptured warm-up checked first): (a) `wp.ScopedCapture`, launched 5 times, graph deleted, then uncaptured sorts; (b) unregistered `hipStreamBeginCapture` (global mode), `hipGraphInstantiate` flags 0, launched 5 times; (c) the same raw capture registered with `wp.ScopedCapture(..., external=True)`. On cuda:0 and cuda:1, cache on and off: 3 OK each (4 runs). (b) prints upstream's unregistered-capture leak warning, as designed. The float bit-range temporaries (`ScopedTemporary`) inside these captures are stream-ordered allocations on the capturing stream, which HIP allows, and need no change.

Phase 2 proof set (`-s autodetect -p <file>`, head `64af4d11`):

| file | cache on (default) | `WARP_ENABLE_HIP_ALLOC_CACHE=0` |
|---|---|---|
| test_utils | 138, OK (skipped=6) | 138, OK (skipped=6) |
| geometry/test_hash_grid | 66, OK | 66, OK |
| test_sparse | 97, OK (skipped=1) | 97, OK (skipped=1) |
| deterministic/test_deterministic_* | 185, OK (skipped=4) | 185, OK (skipped=4) |
| cuda/test_hip_alloc_cache | 24, OK (skipped=2) | 14, OK (skipped=11) |
| test_graph | 78, OK (skipped=13) | 78, OK (skipped=13) |
| test_linear_solvers | 82, OK (skipped=4) | 82, OK (skipped=4) |
| test_core_library_binary | 4, OK (skipped=1) | 4, OK (skipped=1) |

No `Warp CUDA error` line in any run except the two expected out-of-memory lines from `test_hip_alloc_cache`'s OOM tests (cache on). Skips, all carried rulings: test_utils 4 "Conditional graph nodes not supported" (`test_radix_sort_pairs_capture_while` and `test_radix_sort_pairs_capture_if_forked_stream`, both GPUs) + 2 "Graph capture pause/resume not supported"; deterministic 4 and linear_solvers 4 conditional graphs; test_sparse 1 = `test_capturability_cuda_1` (the carried pinned-host copy on a non-zero device skip); test_hip_alloc_cache cache on: the 2 opt-in OOM fill skips, cache off: the 11 cache-only tests (`test_sort_side_alloc_during_unregistered_capture` runs and passes on both GPUs); core_library_binary 1 Windows-only. So the child-graph (`capture_while`) case of B.1 is unreachable on HIP by the 1.14 ruling; the unregistered and external cases are covered.

### B.2 `sparse.cu` capturable compaction
No change needed. 1.17's tail invalidation in `bsr_compress_inplace_compact_counts_kernel` (64-bit grid-stride loop) is plain device code, no warp intrinsics; the port's HIP changes to that file (64-bit ballot masks in `bsr_compress_select_sorted_runs`, 16-byte aligned dynamic shared memory, `wp_hip_memcpy_d2d_async`) do not touch it. 1.17's new `test_bsr_stale_compact_tail`, `test_bsr_compress_trailing_capacity` and `test_bsr_compress_trailing_capacity_capturability` pass on cuda_0 and cuda_1 with the cache on and off (the table above). wave32 still owed (Phase 4).

### B.3 `sort.cpp` TLS
`readelf -lW warp/bin/warp.so` (gfx942 HIP build): `PT_TLS` MemSiz `0xb8` (184 bytes), limit 64 KiB; `test_linux_core_library_tls_allocation_size` passes. The port's own `thread_local`s are `g_hip_current_context` and `g_hip_context_stack` in `cuda_util.cpp` (8 + 24 bytes); 1.17's per-thread histogram vector in `sort.cpp` is 24 bytes. `warp-clang.so` `PT_TLS` 0x68. The PE check is Phase 5 (Windows).

### Full suite (regression check, cache on)
Without the two struct tile-sort cases (`agent_space/dropts` first on `PYTHONPATH`, `--maxjobs 16`): **Ran 12798 tests in 727.0 s, FAILED (failures=5, skipped=229)**, 27 `Warp CUDA error` lines (same count as sessions 1 and 2). Per test against session 2's run at `58b71c06` (`cmpx.py`): same 12564 pass + 229 skip, nothing absent; the only tests not passing here that passed there are three `TestAsync` pool-off copies with the #16355 signature (`test_copy_i2f_h2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_NoGraph_AccessNone` 12.5 %, `test_copy_s2c_d2d_SrcPoolOn_DstPoolOff_NoStream_NoGrad_NoGraph_AccessNone` 12.5 %, `test_copy_s2f_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_NoGraph_AccessBoth` 25 %), each passing alone 3 times (`-m unittest warp.tests.cuda.test_async.TestAsync.<name>`). The other two failures are finding 2 (`TestBvh.test_bvh_query_runtime_kind_cuda_{0,1}`, 41 of 100, Phase 3, unchanged). Session 2's once-seen `test_array_runtime_zero_step_cuda_0` and `test_devices_can_access_self_cuda_1` passed in this run.

### Surface
No entry moved. `feature:graph-capturable-sort`, `feature:radix-sort-bit-range`, `feature:cub-to-hipcub`, `feature:sparse`, `feature:deterministic-mode`, `feature:optim-linear-capturable`, `feature:graph-capture` have gfx942 evidence above and still owe wave32 (Phase 4); `test:core-library-binary` owes the Windows PE run (Phase 5).

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.17 --release`). Phase 2 is done on gfx942 apart from the CUDA compile. Next:
- the nvcc build and `cuda_pp.sh` at `64af4d11` on the mi355 host (native file above; `58b71c06` was checked by the coordinator in the meantime, no break);
- Phase 3, including findings 1 and 2.

## CUDA compile check (mi355), 64af4d11

2026-12-10, requested by jeff Daily: Phase 0's "nvcc build and `cuda_pp.sh`" line again, for the Phase 2 head (porting session 3 changed `warp/native/sort.cu`; the gfx942 host has no CUDA toolkit). Method as warp-1.16's "Check on linux-gfx950" and the two checks above. Not a porter round: orient run only to sync, no lock taken (the lock record stays with linux-gfx942, which took it for the next round), no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `64af4d11` builds with nvcc. Against `58b71c06`, the CUDA path changes only by `__LINE__` values in the two `sort` units: the `#if WP_ENABLE_HIP` arm of `acquire_temp_buffer` reaches no CUDA unit and the `#else` arm is the unchanged `cached_side_alloc(size, mempool_supported, ...)` line. Nothing here for the next porter round.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL set to `DISABLED`, local `release-1.17` (`f4c57f26`) and `release/1.17.0.amd0` (`64af4d11`, the tip) fetched, detached at `64af4d11018531edecbf35539c29fb59334638c3` (`58b71c06` is an ancestor), `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `git diff --stat 58b71c06 64af4d11`: `warp/native/sort.cu` +6, `warp/tests/cuda/test_hip_alloc_cache.py` +6/-4, matching session 3's list; no build file changed. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 41 s. `warp.so` 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes, the same as at `a4494aa9` and `58b71c06`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else. Host `.cpp` units compile with `-Werror`.

### 2. Preprocessed units (`cuda_pp.sh`)
warp-1.14's `cuda_pp.sh` (the copy in warp-1.14 `notes.md`) and `pp_cmp.sh` (`notes-session20-scripts.md`; `diff` against the notes copy empty), sm_90, no libmathdx, run on `58b71c06` and `64af4d11` from this clone. Both: all 14 `.cu` files preprocess (28 units) and 13 objects compile (`apic.cu` is included by `warp.cu`).

- `pp_cmp.sh 58b71c06 64af4d11`: **26 IDENTICAL, 2 LINE-ONLY** (`sort.cpp1.i`, `sort.cpp4.i`), no DIFF.
- In each `sort` unit, with build paths normalized: 5 lines removed and 5 added, each pair differing only in its `sort.cu` `__LINE__` value, all by +6: 220 -> 226, 356 -> 362, 594 -> 600, 633 -> 639, 689 -> 695. The values before the insertion point (113, 119, 122, 124; the guard starts at line 178) are unchanged. This is exactly the 6 lines the source diff adds (`#if WP_ENABLE_HIP`, two comment lines, the HIP call, `#else`, `#endif`). No other line changes, so the HIP call does not reach the CUDA unit and the CUDA call is unchanged.
- Objects: all 13 have the same size at both revisions (`sort.o` 5,591,752 B, `warp.o` 766,448 B). `sort.o`'s `nm -S --defined-only` (size, type, name, 712 symbols) differs in one line only, the per-unit anonymous-namespace hash in `_ZN4cuda3std3__439_GLOBAL__N__<hash>_7_sort_cu_7aaddaa06ignoreE` (`e38efc1b` -> `2fa76aba`; nvcc derives it from the unit); with that hash masked it is identical.
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

### What this covers from the plan
Phase 0's "nvcc build and `cuda_pp.sh`" at `64af4d11`: done. All native-file changes through Phase 2 are now nvcc-checked.
## Porting session 4 (2026-12-10, linux-gfx942 MI300X, porter): Phase 3

Requested by jeff Daily: Phase 3 of `plan.md` (C.1-C.6) plus session 1's findings 1 (struct tile sort fault) and 2 (kind-erased BVH query), causes before fixes, no skip without a measured HIP reason and jeff's ruling. Two MI300X, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept (`amd-smi process -g 0 1` empty before the runs); every GPU run under `ulimit -c 0`, a `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh`, under `utils/timeit.sh warp-1.17 test`). Lock re-taken with `set-state warp-1.17 linux-gfx942 porting` (no earlier holder: session 3 had released it). gfx950 and gfx1100 runs of Phase 3 are separate jobs.

### Environment
Session 3's recipe in this job's directory: `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" ruff==0.15.20 clang-format==22.1.5` (`rocm-sdk init`, `python -m rocm_sdk version` 10.2.0); fork clone `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src`, `git lfs pull`, LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`, `protect-fork warp-1.17`. Build: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath` -> "Warp build succeeded". New this round: `pip install usd-core` into the job venv. Without it the three mesh query files skip 27 tests ("Requires usd-core"); earlier sessions' geometry counts had those skips.

### Commits (pushed to `release/1.17.0.amd0`, `64af4d11..4c51188a`)
| sha | title | item |
|---|---|---|
| `2df21085` | Move bytes with memcpy in the generic tile shuffles | finding 1 |
| `4c51188a` | [ROCm] Disable DFA jump threading in hipRTC kernel compiles | finding 2 (C.3) |

`advance-head warp-1.17 4c51188a...`. Integrity clean (`git status --porcelain --untracked-files=no` empty). `jargon.py --port warp-1.17`: clean. `prose.py` on both bodies: clean. `audit-commits warp-1.17`: no finding on either commit (its 115 lines are the upstream commits, as before). `clang-format --dry-run` on `tile_reduce.h`, `tile_radix_sort.h`, `warp.cu` and `ruff format --check`/`ruff check` on `test_fabricarray.py`: clean.

**Native and build files touched (for the coordinator's nvcc build and `cuda_pp.sh` at `4c51188a`):**
- `warp/native/tile_radix_sort.h` and `warp/native/tile_reduce.h` (`2df21085`, shared code, reaches CUDA): in the generic `warp_shuffle_xor<T>` and `warp_shuffle_down<T>` templates, `*reinterpret_cast<T*>(input) = val` / `return *reinterpret_cast<T*>(output)` become `memcpy(input, &val, sizeof(T))` / `T result; memcpy(&result, output, sizeof(T)); return result;`, and the `buffer_align` constant and the two `alignas(buffer_align)` are removed; comments updated. Both templates sit under `#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)`, so they are in runtime-compiled kernels (NVRTC) and in the device pass of AOT units that include the tile headers. The CUDA device code changes here (the NVRTC side has `memcpy` from `cuda_crt.h`, as `builtin.h`'s bfloat16 conversions already use); the V100 run of the tile tests should cover it (plan's validation table).
- `warp/native/warp.cu` (`4c51188a`): `wp_hip_compile_program` only, inside `WP_ENABLE_HIP`; two `stored_options.push_back` lines and a comment. No CUDA unit should change except `__LINE__` values after that point in `warp.cu`.
- Python: `warp/tests/test_fabricarray.py` (new kernel, function and registration).

### Finding 1: `test_fabricarray_struct_tile_sort` (error 700, hung worker)
Characterized in one process with a timeout, sort and dereference separated (`agent_space/probes/fa_sort.py`: sort only, read the sorted structs back to the host as raw words, no descriptor dereferenced on the GPU):
- plain struct (three `uint64` and an `int`) at block_dim 32: correct.
- `FabricArrayTilePayload` tile load/store without the sort: correct.
- `FabricArrayTilePayload` through `wp.tile_sort` (block_dim 32): the `int` tag and the `indexedfabricarray_t::indices` pointer move correctly, but **both `fabricarray_t::buckets` pointers come back 0** (the outer `values.buckets` and `indexed_values.fa.buckets`). The test's second kernel then dereferences a null bucket pointer: that is the 700, and the hang is the worker after it.

Cause: the struct shuffle Warp generates calls `wp::warp_shuffle_xor` per field. `array_t` and `indexedarray_t` have dedicated overloads, `fabricarray_t` does not, so it takes the generic template, which stores the value through `T*` into an `unsigned int` buffer and reads the words back. That is a strict-aliasing violation, and Clang drops the pointer stores. Proof: with a temporary `-fno-strict-aliasing` in the hipRTC options (rebuilt, original header), the sort is correct. With the header using `__builtin_memcpy` instead and no option, it is also correct. The `warp_shuffle_down` twin in `tile_reduce.h` (used by `tile_reduce`) has the same defect: `agent_space/probes/fa_reduce.py`, a `tile_reduce` over 64 such structs with a "pick the larger tag" `wp.func`, returns the right tag with zeroed `buckets` at block_dim 32, 64 and 128 on the original header, and correct descriptors after the fix. NVRTC is not known to exploit the aliasing here (the test passes upstream on CUDA), so this is latent UB in upstream code that Clang (HIP) exposes.

Fix (`2df21085`, shared code, no `[ROCm]` prefix): `memcpy` in both templates, matching `builtin.h`'s bit casts; the over-alignment only served the casts and is removed. New test `test_fabricarray_struct_tile_reduce` (block_dim 32, 64, 128) compares the reduced descriptor bytes on the host before dereferencing them, so a regression fails instead of faulting. **Mutation check:** with `tile_reduce.h` reverted, the new test fails cleanly (`AssertionError`, bucket pointer bytes zero, no `Warp CUDA error`); restored, it passes.

Evidence at the fix: `test_fabricarray.py` 47 OK (45 before plus the new test on two GPUs), 0 error lines; `test_tile_sort.py` 6 OK, `test_tile_reduce.py` 105 OK (4 skips, MathDx), `test_tile_struct.py` 45 OK.

### Finding 2: `test_bvh_query_runtime_kind` (41 of 100 hits lost)
`agent_space/probes/bvh_kind.py` runs all four comparisons (the test stops at the first). CPU: all four match. Both GPUs: **only the ray kind** is wrong (static 47, erased 6, 41 missing, 0 extra); AABB 78/78, capsule 89/89, sphere 75/75. `test_bvh_query_erased_func_param` (a ray query through `bvh_query_next_dynamic` without a runtime branch) passes. Generated code: the kernel builds `var_0 = bvh_query_ray(...)` or `var_2 = bvh_query_aabb(...)` in two `if` blocks, merges them with `wp::where`, and loops on `bvh_query_next_dynamic(var_4, ...)`, which switches on `query.kind`. The source is correct C++.

Optimization levels (`wp.config.optimization_level`; note that `--warp-debug`/`mode="debug"` still compiles at -O3 on HIP): -O0 and -O1 correct, -O2 and -O3 wrong. `-fno-strict-aliasing` (temporary rebuild) changes nothing. A temporary `WARP_HIPRTC_EXTRA` hook in `wp_hip_compile_program` (scratch builds only, never committed) passed `-mllvm -opt-bisect-limit=N`: the module runs 17626 passes, limit 13069 gives 47, 13070 gives 6, and pass 13070 is **`dfa-jump-threading` on `bvh_query_runtime_ray_or_aabb_e5f809ff_cuda_kernel_forward`**. With only `-mllvm -enable-dfa-jump-thread=false` at -O3, every kind matches on both GPUs. The pass threads the loop around the switch on the loop-invariant kind (the `where` merge makes the kind a phi of two constants, the shape the pass targets). `printf` instrumentation inside `bvh_query_next_dynamic` changed the result (47 with an exit `printf`), as a miscompile would. Toolchain: ROCm 10.2.0 SDK `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`; `opt --help-hidden` lists `--enable-dfa-jump-thread`, and the bisect shows it runs by default at -O2/-O3 for gfx942.

IR test case (container-local, `agent_space/dfa/`): `before_module.ll` (14714 lines, the whole module printed before the pass with `-print-module-scope`, verifies with `opt -passes=verify`); `opt -passes=dfa-jump-threading` on it reproduces the threaded kernel (152 phis, as in the hipRTC dump). A hand-written standalone HIP reproducer of the same loop-and-switch shape (`agent_space/dfa/repro.hip`, `hipcc -O3`) did **not** trigger the defect, so there is no reduced reproducer yet.

How far the pass reaches: a full suite from a scratch build at `2df21085` with `-mllvm -print-changed=quiet -mllvm -filter-passes=dfa-jump-threading` (the filter takes the pass argument name; the class name prints nothing) shows the pass changing 123 functions, 36 distinct names: `bvh_query_next_impl<AABB/RAY/CAPSULE/SPHERE>` (52 of the 123), `mesh_query_next_impl`/`mesh_query_descend_impl` (20), `deterministic::is_reachable_counter_element` (18), the erased BVH kernel, and fem test kernels (`node_unity_test`, `finite_difference_test`, `grad_field`, `fill_element_node_indices`, `dispatch_bilinear_kernel_fn`, `_rigid_deformation_field`, `eval_grad_inner`). All of those pass their tests with the pass on; only the erased ray query was observed wrong. (`-pass-remarks` cannot be used for counting: remarks go to the hipRTC log, which Warp prints only on failure.)

Fix (`4c51188a`): `-mllvm -enable-dfa-jump-thread=false` for every hipRTC compile, chosen over a narrow workaround because the pass also rewrites user kernels and the other traversal loops, and a miscompile there is silent. Measured cost (scratch build, pass on vs off, `HIP_VISIBLE_DEVICES=0`, two runs each, the runs agree to under 1 %), `benchmark_bvh.py` per-thread queries: AABB 0.816 -> 0.854 ms (+4.6 %), ray 0.866 -> 0.950 ms (+9.7 %), sphere 1.273 -> 1.316 ms (+3.4 %); tiled queries unchanged within noise at every block_dim. `benchmark_mesh.py` per-thread AABB 3.154 -> 3.221 ms (+2.1 %), tiled unchanged.

**For jeff (not blocking; the committed fix is correctness-first):** options if the per-thread BVH cost matters more than the coverage:
- (a) as committed: the pass off for every runtime-compiled kernel; costs the numbers above.
- (b) narrow: keep the pass, and make the kind opaque to it on HIP only, e.g. an empty `asm volatile("" : "+v"(kind))` optimization barrier before the switch in `bvh_query_next_dynamic` (and `mesh_query`'s erased iterator). That restores the per-thread speed but only covers the shape seen, and leaves user kernels exposed to the same compiler defect.
- (c) either of these plus a compiler bug report on ROCm/llvm-project; the draft is below, held for jeff. Registered as deferral `rocm-llvm-dfa-jump-threading-miscompile`.

Draft compiler issue (not posted; needs a reduced reproducer before filing, and jeff's approval):
====
Title: [AMDGPU] DFAJumpThreading miscompiles a loop over a switch on a loop-invariant phi

AMD clang 24.0.0git (ROCm 10.2.0, llvm-project bdc35841c97f) at -O2/-O3 for gfx942 miscompiles a kernel that builds one of two query structs in two branches, merges them, and then loops calling an inlined dispatcher that switches on the struct's kind field. The traversal loses results (6 of 47 hits) and reports no wrong ones. -O0 and -O1 are correct, -fno-strict-aliasing has no effect, -opt-bisect-limit names dfa-jump-threading on the kernel as the first pass that changes the result, and -mllvm -enable-dfa-jump-thread=false gives the correct result at -O3. The module before the pass is attached; `opt -passes=dfa-jump-threading` reproduces the transform.
====

Evidence at the fix: the probe matches on all four kinds on both GPUs; `test_bvh.py` 50 OK.

### C.1 zero-step slicing trap, and session 2's timeout watch
The trap path (session 1's `a4494aa9`: `__builtin_trap()` under `__HIP_DEVICE_COMPILE__`) reports on HIP as on CUDA in kind: the device `printf` "slice step cannot be zero", then `Warp CUDA error 700: an illegal memory access` from `wp_cuda_context_synchronize` and the later context calls (CUDA reports a trap differently, the test only requires "Warp CUDA error"). The child process exits 0. `agent_space/probes/zero_step_time.py` times the child exactly as `test_array_runtime_zero_step` runs it: cold kernel cache 2.3 s (the module has one kernel, 1.07 s to compile), warm 1.1 s, measured while a full suite was loading both GPUs. So session 2's 120 s timeout was not compile time. Twenty children back to back (`zero_step_loop.py`, alternating cuda:0/cuda:1) during the final full suite: all 20 printed the message and a `Warp CUDA error`, exit 0, 0.8 to 1.3 s each (median 1.1 s). Nothing here comes near 120 s; the one timeout in session 2 stays unexplained and was not seen again (watch item kept). The test passed on both GPUs and the CPU in all three full suites of this session.

### C.2 trivially default `half`/`bfloat16`
Every default-initialized `half`/`bfloat16` the port adds (`git diff release-1.17 HEAD -- warp/native`) is in the HIP 16-bit atomic helpers in `builtin.h` (`atomic_add`/`min`/`max` for float16/bfloat16), and each assigns `.u` before any read; the port's other paths value-initialize (`V {}`), which still zeroes. No change. `test_tile_low_precision_stack.py` and `test_tile_composite_row.py` pass in release and debug mode (50 cases in the release tile run).

### C.3 sphere/capsule queries and the shared mesh stack
Static sphere and capsule queries were already correct; the kind-erased path is finding 2. Shared memory on the 64 KiB device (`agent_space/probes/both_queries.py`, each kernel in its own module): a kernel with a mesh AABB query and a mesh sphere query uses the one mesh slab and runs at block_dim 64, 128 and 256. A kernel with a mesh query and a BVH query holds two slabs (`32 * 4 * block_dim` bytes each) and runs at 64 and 128; at 256 hipRTC refuses it at compile time, "local memory (66560) exceeds limit (65536)". On CUDA the same kernel at 256 needs 64 KiB of static shared memory, over the 48 KiB static limit, so this is upstream's limit, reached later on AMD, not a HIP regression. No change.

### C.4 / C.6 textures
`WP_WORKAROUND_CUDA_TEXTURE_CUBIN` is never defined on HIP, so the divergent-handle path is not compiled. The new lane-varying-handle cases `test_texture2d_array` and `test_texture3d_array` (both optimization levels) pass on cuda_0, cuda_1 and the CPU through the software sampler. C.6: every merged `sample_*` helper (hardware, software and CPU) dispatches on `lod < 0.0f`, and the CPU clamp treats a negative LOD as level 0. `test_texture.py` 209 OK; its 9 skips are the interop tests gated on hardware image support ("No suitable devices"), which gfx942 lacks, as in 1.16; hardware 1D/2D stays owed to gfx90a.

### C.5 composite-row tiles
No port change needed: `test_tile_composite_row.py` passes in the release and debug tile runs on the 64 KiB device.

### Phase 3 proof (gfx942, head `4c51188a`)
| run | result |
|---|---|
| `-p "test_tile*.py" --maxjobs 8` | Ran 1227 tests in 203.8 s, OK (skipped=26), 0 error lines |
| `--warp-debug -p "test_tile*.py" --maxjobs 8` | Ran 1227 tests in 337.6 s, OK (skipped=26), 0 error lines |
| geometry, 10 files `-p <file>` (with usd-core) | test_bvh 50, test_grouped_bvh 19, test_hash_grid 66, test_marching_cubes 24, test_mesh 23, test_mesh_query_aabb 42, test_mesh_query_point 13, test_mesh_query_ray 16, test_volume 93, test_volume_write 39: all OK, no skips, 0 error lines |
| test_texture | 209, OK (skipped=9, image-support interop) |
| test_array | 218, OK |
| test_fabricarray | 47, OK |

Tile skips, all carried: 18 MathDx ("MathDx is not enabled" 2, "Warp was not built with MathDx support" 16) and 8 of the 64 KiB budget (66688 x4, 66816 x2, 67584 x2 bytes needed), the session 2 A.7 cases.

Full suite with every case included (`-s autodetect --maxjobs 16`, junit `agent_space/suite_final.xml`): **Ran 12802 tests in 659.4 s, FAILED (failures=1, skipped=193)**, 27 `Warp CUDA error` lines (the same count and kinds as sessions 1-3). The failure is `TestAsync.test_copy_i2f_d2d_SrcPoolOff_DstPoolOff_Stream1_NoGrad_Graph_AccessDstSrc`, 125184 of 1000000 (12.5 %), the #16355 signature; it passed alone 3 times (`-m unittest warp.tests.cuda.test_async.TestAsync.<name>`). Finding 2 (`test_bvh_query_runtime_kind_*`), `test_mesh_query_runtime_kind_*`, the zero-step cases and all four struct tile sort/reduce cases pass. 12802 = session 3's 12798 plus the two struct sort cases it had to drop plus the two new reduce cases.

Earlier full suites from the scratch build at `2df21085` (finding 1 fixed, no DFA change, both struct cases included): Ran 12802 tests in 732.9 s and in 750.1 s, each FAILED (failures=3, skipped=193): finding 2 on both GPUs plus one #16355 pool-off copy each time (`test_copy_fi2fi_d2d_SrcPoolOff_DstPoolOff_Stream0_NoGrad_NoGraph_AccessSrcDst`, `test_copy_fi2s_d2d_SrcPoolOn_DstPoolOff_Stream1_NoGrad_Graph_AccessBoth`), 27 error lines, the 4 struct tile sort/reduce cases OK. The skip count is 193 against sessions 2-3's 229-230 because usd-core is now installed.

### Surface
No entry moved: `feature:tile-composite-row`, `feature:bvh-mesh-hashgrid`, `feature:device-textures`, `runtime:device-compile-predicate` and the tile/texture/geometry test entries have gfx942 evidence above and still owe gfx950, wave32 and (textures) gfx90a hardware sampling.

### Lesson for cuda-to-rocm: strict-aliasing word buffers in shuffle helpers
A generic warp shuffle that stores a value through `T*` into an `unsigned int` buffer and reads the words back is undefined behavior that NVCC/NVRTC tolerated in practice and Clang (HIP) exploits: the pointer-typed fields of the value came back zero (here Fabric array descriptors, so a later kernel faulted with an illegal address). Copy the bytes with `memcpy`. Diagnose with `-fno-strict-aliasing` (if the result changes, it is aliasing UB).

### Lesson for cuda-to-rocm: bisect a HIP miscompile through hipRTC
hipRTC accepts `-mllvm` options. When a runtime-compiled kernel is correct at -O0/-O1 and wrong at -O2/-O3, `-mllvm -opt-bisect-limit=N` (binary search on N, about 15 compiles) names the first pass that breaks it, `-mllvm -print-before=<pass> -mllvm -print-module-scope -mllvm -filter-print-funcs=<kernel>` captures an IR test case that `opt -passes=<pass>` replays, and `-mllvm -print-changed=quiet -mllvm -filter-passes=<pass-arg-name>` shows every function the pass changes across a test suite (pass remarks go to the hipRTC log instead). The pass this names is the first one whose output changes the result, which can be a trigger rather than the defect: confirm that pass's output is itself wrong (for example, execute its IR on the host, or bisect the backend steps that run after it) before reporting it. Here ROCm 10.2's LLVM runs DFA jump threading by default for AMD GPUs; the bisect named it, but its output was correct. It turned a loop over a switch on a merged struct field into a two-entry (irreducible) loop, and the mandatory AMDGPU FixIrreducible step miscompiled that loop (llvm/llvm-project#232399, fixed by 2edd62c274ea; `opt -passes=fix-irreducible` on the captured IR reproduces it on x86). Turning DFA jump threading off avoids the defect only by not creating that loop shape.

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.17 --release`). Phase 3 is done on gfx942 apart from the CUDA compile. Next:
- the nvcc build and `cuda_pp.sh` at `4c51188a` on the mi355 host (files above; `2df21085` changes CUDA device code), and the tile tests plus `test_fabricarray.py` on the V100;
- Phase 3 on gfx950 and gfx1100 (separate jobs), including the new reduce test and the DFA option on wave32;
- jeff: the DFA option choice (a)/(b) and whether to file the compiler issue once reduced;
- Phase 4.

## CUDA compile check (mi355), 4c51188a

2026-12-10, requested by jeff Daily: Phase 0's "nvcc build and `cuda_pp.sh`" line again, for the Phase 3 head (porting session 4 changed `tile_radix_sort.h`, `tile_reduce.h` and `warp.cu`; the gfx942 host has no CUDA toolkit). Method as warp-1.16's "Check on linux-gfx950" and the three checks above. Not a porter round: orient run only to sync, no lock taken (the lock record stays as session 4 left it), no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `4c51188a` builds with nvcc. Against `64af4d11`, every device unit changes only in the two generic shuffle templates (the intended `memcpy` change of `2df21085`), and `warp.cu` changes only by `__LINE__` values (`+4` after the hipRTC option, which stays inside `WP_ENABLE_HIP`). No host unit other than `warp`'s changes. Nothing here for the next porter round.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL set to `DISABLED`, local `release-1.17` (`f4c57f26`) and `release/1.17.0.amd0` (`4c51188a`, the tip) fetched, detached at `4c51188a03b0d00807eeab74866da77d23167395` (`64af4d11` is an ancestor), `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `git diff --stat 64af4d11 4c51188a`: `tile_radix_sort.h` +7/-7, `tile_reduce.h` +9/-10, `warp.cu` +4, `warp/tests/test_fabricarray.py` +74, matching session 4's list; no build file changed. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 44 s. `warp.so` 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes, the same as at `a4494aa9`, `58b71c06` and `64af4d11`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else. Host `.cpp` units compile with `-Werror`.

### 2. Preprocessed units (`cuda_pp.sh`)
warp-1.14's `cuda_pp.sh` (copied from warp-1.14 `notes.md`, "Scripts from this session") and `pp_cmp.sh` (`notes-session20-scripts.md`), sm_90, no libmathdx, run on `64af4d11` and `4c51188a` from this clone. Both: all 14 `.cu` files preprocess (28 units) and 13 objects compile (`apic.cu` is included by `warp.cu`).

- `pp_cmp.sh 64af4d11 4c51188a`: **13 IDENTICAL** (every host `.cpp4.i` except `warp`'s), **1 LINE-ONLY** (`warp.cpp4.i`), **14 DIFF** (every device `.cpp1.i`: `apic`, `bvh`, `bvh_cubql`, `deterministic`, `hashgrid`, `mesh`, `reduce`, `runlength_encode`, `scan`, `sort`, `sparse`, `volume`, `volume_builder`, `warp`). All 14 device units include the tile headers through `builtin.h`.
- The 14 device diffs, with build paths and `__LINE__` values normalized, are byte-identical to each other (same `diff` lines, md5 of the `<`/`>` lines `82b837e5` in all 14): 10 lines removed and 12 added, in two hunks, `warp_shuffle_xor<T>` and `warp_shuffle_down<T>`. In each: the `buffer_align` line and the two `alignas(buffer_align) Word ...[word_count] = {};` become plain `Word input[word_count] = {};` / `Word output[word_count] = {};`, `*reinterpret_cast<T*>(input) = val;` becomes `memcpy(input, &val, sizeof(T));`, and `return *reinterpret_cast<T*>(output);` becomes `T result; memcpy(&result, output, sizeof(T)); return result;`. Nothing else changes in any device unit (the comment edits do not survive preprocessing).
- `warp`: in both units every `"tree/warp/native/warp.cu", N` with N >= 5250 was shifted by +4 in the `64af4d11` copy (`agent_space/scripts/shift_check.py`, below); the host unit is then identical to `4c51188a`'s (35 changed lines, all such shifts; the last value before the insertion, 5172, is unchanged), and the device unit differs only by the shuffle hunks above (same md5 `82b837e5`). The 4 added lines (the comment and the `-mllvm`/`-enable-dfa-jump-thread=false` pushes) reach no CUDA unit; `wp_hip_compile_program` appears in `warp.cpp4.i` only as the declaration and the non-HIP stub, unchanged.
- Objects: all 13 have the same size at both revisions (`sort.o` 5,591,752 B, `warp.o` 766,480 B; the 64af4d11 check recorded 766,448 B for `warp.o` at the same revision, so object size varies between runs; within this run the two revisions agree). `nm -S --defined-only` (sorted, with nvcc's per-unit anonymous-namespace hashes masked, including the `_<n>_scan_cu_<hash>_<n>` form in `scan.o`) is identical for all 13. `cuobjdump -symbols` finds no `shuffle` symbol in any object: the generic templates are not instantiated in the AOT units, so their compiled form is exercised only by runtime-compiled (NVRTC) tile kernels. That is the V100 tile run's coverage (plan's validation table), not this check's.
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

`cuda_pp.sh` and `pp_cmp.sh` are warp-1.14's, verbatim. New, `agent_space/scripts/shift_check.py`:
```
# Add $3 to every "tree/warp/native/warp.cu", N with N >= $2 in file $1 (build paths normalized); print result.
import re, sys
start, delta = int(sys.argv[2]), int(sys.argv[3])
t = re.sub(r'"[^"]*tree/warp/native/', '"tree/warp/native/', open(sys.argv[1]).read())
def f(m):
    n = int(m.group(2)); return m.group(1) + str(n + delta if n >= start else n)
sys.stdout.write(re.sub(r'("tree/warp/native/warp\.cu", )(\d+)', f, t))
```
Used as `python3 -I shift_check.py pp_64af4d11/warp.cpp4.i 5250 4 | diff - <(sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g' pp_4c51188a/warp.cpp4.i)` (empty), and the same for `warp.cpp1.i`.

### What this covers from the plan
Phase 0's "nvcc build and `cuda_pp.sh`" at `4c51188a`: done. All native-file changes through Phase 3 are now nvcc-checked. Still owed for `2df21085`'s CUDA device change: the tile tests and `test_fabricarray.py` on the V100 (NVRTC instantiation of the two templates).

## Ruling on the DFA jump threading workaround (jeff, 2026-12-10)

Option (a), as committed in `4c51188a`: `-mllvm -enable-dfa-jump-thread=false` for every hipRTC compile, accepting the measured per-thread BVH/mesh query cost (2 to 10 percent on MI300X). jeff asked that the code explain why where the pass is turned off. The current comment in `wp_hip_compile_program` names the miscompile only; **the next porter round adds a follow-up commit (no amend) that expands it** to say: the pass threads a loop around a switch on a value that is constant per kernel and dropped results (found by `test_bvh_query_runtime_kind`; correct at -O0/-O1, `-opt-bisect-limit` names this pass); it is disabled for every kernel, not just the BVH query, because it also rewrites user kernels and every BVH/mesh traversal loop and a miscompile there is silent; the cost; and that it can be re-enabled once a ROCm compiler release fixes the pass, verified with that test. Option (c) (compiler report) stays open as deferral `rocm-llvm-dfa-jump-threading-miscompile`, waiting on a reduced reproducer.

## CUDA GPU check of the fork at 4c51188a (2026-12-10, one V100)

Coordinator, for jeff Daily: porting session 4's `2df21085` changes CUDA device code (the generic `warp_shuffle_xor`/`warp_shuffle_down` templates now copy with `memcpy`), so the fork's own CUDA build ran the affected tests on a GPU. Fresh fetch of `4c51188a` (clean tree, LFS smudge skipped), `python build_lib.py --cuda-path /usr/local/cuda-12.9 -j 16` ("Warp build succeeded"; CUDA 12.9, libmathdx on: `wp_is_mathdx_enabled()` = 1), `pip install -e .`, one Tesla V100-SXM2-32GB (sm_70), bounded `srun`, a fresh `WARP_CACHE_PATH` per file (`agent_space/cuda117/run.sh`).

`python -m warp.tests -s autodetect -p <file>`: test_fabricarray 32 OK (the new struct tile sort and reduce cases included); test_tile_sort 4 OK; test_tile_reduce 70 OK; test_tile_struct 28 OK; test_bvh 33 OK; test_cluster_dim 18 OK (skipped=8; owed from the 1.16 review); all tile tests (`-p "test_tile*.py" --maxjobs 8`) 793 OK (skipped=1). No CUDA regression from `2df21085` or `4c51188a`.
## Phase 3 check (linux-gfx950), 4c51188a

2026-12-10, requested by jeff Daily: plan.md's Phase 3 proof also asks for gfx950; porting session 4 ran it on gfx942 at the same head. Not a porter round: orient run only to sync, no lock taken (`porting` stays null), no stage or platform change, nothing pushed to the fork. Host: mi355 fleet host, one AMD Instinct MI355X (`gfx950:sramecc+:xnack-`, 288 GiB, `max_shared_memory_per_block` 163840), dispatcher pin `HIP_VISIBLE_DEVICES=1` kept, so every two-GPU case skips here. While the environment was being set up, `amd-smi process` showed another workload (not visible from this container) on all eight cards, about 241 GB each; it was gone by the time of the full suite (`USED_VRAM` 284 MB, `GFX_ACTIVITY` 0 %). Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <timeout> <python args>`, under `utils/timeit.sh warp-1.17 test`).

**Verdict: Phase 3 holds on gfx950.** Every requested run passed, the full suite had no failures (not even the known intermittents), the four BVH kinds match through the runtime-kind query at every optimization level, and the four 64 KiB-budget skips (plus one silently skipped fragment shape) run and pass on the 160 KiB device. Nothing to rerun and nothing for the porter.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17, ROCm 10.1.0 linked in from the image as in session 1): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx950]==10.2.0" usd-core`, then `rocm-sdk init`. `python -m rocm_sdk version` 10.2.0; usd-core 26.11; numpy 1.26.4. Compiler `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`, the same as session 4's.
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL `DISABLED`, detached at `4c51188a03b0d00807eeab74866da77d23167395`, `git lfs install --local --skip-repo`, `git lfs pull` (git-lfs 3.4.1), LFS `pre-push` removed. `git status --porcelain --untracked-files=no` empty after the build and at the end.
- Build (`utils/timeit.sh warp-1.17 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx950 -j 42 --no-rocm-rpath` -> "Warp build succeeded" ("Building for AMD GPU targets: gfx950"). Compiler output: 40 `-Wunused-value` warnings (`hipError_t` declared `nodiscard`, return value ignored), 20 in `warp.cu`, 16 in `apic.cu`, 4 in `cuBQL/builder/cuda.h`; nothing else.
- Banner: `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`, `"cuda:0" : "AMD Instinct MI355X" (288 GiB, gfx950:sramecc+:xnack-, mempool enabled)`; device arch 95.

### Results (head `4c51188a`, one GPU)
| run | result |
|---|---|
| `-s autodetect -p "test_tile*.py" --maxjobs 8` | Ran 798 tests in 134.7 s, OK (skipped=9), 0 error lines |
| `-s autodetect --warp-debug -p "test_tile*.py" --maxjobs 8` | Ran 798 tests in 220.4 s, OK (skipped=9), 0 error lines |
| geometry, 10 files, `-s autodetect -p <file>` (usd-core installed) | test_bvh 33, test_grouped_bvh 13, test_hash_grid 47, test_marching_cubes 16, test_mesh 16, test_mesh_query_aabb 28, test_mesh_query_point 9, test_mesh_query_ray 11, test_volume 59, test_volume_write 22: all OK, no skips, 0 error lines |
| test_texture | 139, OK (skipped=9), 0 error lines |
| test_array | 147, OK, 0 error lines |
| test_fabricarray | 32, OK, 0 error lines; `test_fabricarray_struct_tile_sort_cuda_0` and `test_fabricarray_struct_tile_reduce_cuda_0` pass |
| full default suite, `-s autodetect --maxjobs 16` | **Ran 8742 tests in 430.9 s, OK (skipped=140)**, 13 `Warp CUDA error` lines |

Counts are lower than session 4's because this host shows one GPU (no `cuda_1` cases). The tile skips are all MathDx (8 "Warp was not built with MathDx support", 1 "MathDx is not enabled"); session 4's 8 budget skips on gfx942 (4 per GPU) are gone. The texture skips are the 9 interop/surface tests gated on hardware image support ("No suitable devices to run the test."), the same set as gfx942. In the array, BVH and mesh files, `test_array_runtime_zero_step_{cpu,cuda_0}`, `test_bvh_query_runtime_kind_{cpu,cuda_0}`, `test_bvh_query_erased_func_param_{cpu,cuda_0}` and `test_mesh_query_runtime_kind_{cpu,cuda_0}` pass.

Full suite error lines, all from tests that expect the failure and passed: 7 x 906 (capture-dependency tests), 3 x 719 and 2 x 1 (`invalid argument` in `wp_cuda_launch_kernel`, the expected-failure launch tests), 1 x 2 (`out of memory in alloc_cache_alloc`, from `TestHipAllocCache.test_oom_failure_cuda_0`). Neither known intermittent appeared: no #16355 pool-off async copy failure and no radix sort bit-range failure, so there was nothing to rerun. Session 2's once-seen `test_array_runtime_zero_step_cuda_0` timeout did not happen again. Full-suite skips, by reason: the carried rulings and capability gates (21 conditional graph nodes plus 5 + 2 + 1 conditional/pause-resume variants, the "No suitable devices" image-support tests, 8 + 1 MathDx), the one-GPU gates (7 "Requires at least two CUDA devices", 3 "Multi-GPU not available", and the peer/mempool-access variants), and optional packages (JAX too old 10, Matplotlib 5, torch 2, rmm 1). None names a shared-memory budget.

### 64 KiB-budget tile skips that run on gfx950
Every `skip_if_shared_memory_exceeded` case runs and passes in both tile runs (release and `--warp-debug`):
| test | needs (dynamic + `4 * block_dim + 1024`) | gfx942 | gfx950 |
|---|---|---|---|
| `TestTileView.test_tile_assign_2d_cuda_0` (block 32) | 66688 | skip | pass |
| `TestTileLoadAssign.test_tile_assign_2d_cuda_0` (the same function) | 66688 | skip | pass |
| `TestTileReduce.test_tile_reduce_axis_tier2_cuda_0` (block 64) | 66816 | skip | pass |
| `TestTileSharedMemory.test_tile_shared_mem_large_cuda_0` (block 256) | 67584 | skip | pass |

Also, `test_tile_matmul_fragment_shapes_float64` drops its largest shape (32, 64, 32) on a 64 KiB device without a skip (a `continue` when `shared_memory_fits` is false; 81920 dynamic bytes for the backward pass, session 2's A.7 table). On gfx950 the shape fits and runs at every block size (16, 32, 48, 64, 96); the test passed (30.0 s release). The other three dtypes fit on both devices.

### Finding 2 probe: four BVH kinds through the runtime-kind query
`agent_space/probes/bvh_kind.py` (new on this host; session 4's probe is container-local on the gfx942 host): it imports the test's kernels from `warp.tests.geometry.test_bvh`, builds `_runtime_kind_test_bvh` (100 random bounds, seed 123), and runs all four comparisons of `test_bvh_query_runtime_kind` without stopping at the first. Each comparison is static kernel against erased kernel, with missing and extra hits counted separately. It runs on the CPU and cuda:0 at the default level twice, and on cuda:0 at `wp.config.optimization_level` 0, 1, 2 and 3, one process per level (each recompiles; a first attempt that changed the level inside one process compiled once and is discarded).

| kind | static | erased (CPU, cuda:0 default x2, cuda:0 O0-O3) |
|---|---|---|
| ray | 47 | 47, missing 0, extra 0 |
| aabb | 78 | 78, missing 0, extra 0 |
| capsule | 89 | 89, missing 0, extra 0 |
| sphere | 75 | 75, missing 0, extra 0 |

All MATCH. The counts are those of session 4's gfx942 probe. So with `4c51188a`'s `-mllvm -enable-dfa-jump-thread=false` the ray kind is correct on gfx950 at -O2/-O3 as well. Whether gfx950 would also miscompile without the option was not tested: that needs a scratch build with the option removed, which this check did not make.

### Surface
No entry moved here (this is a check, not a porter round). The gfx950 evidence above is for `feature:tile-composite-row`, `feature:bvh-mesh-hashgrid`, `feature:device-textures`, `runtime:device-compile-predicate` and the tile, texture and geometry test entries; wave32 (gfx1100) and the gfx90a hardware texture sampling are still owed.

## Phase 3 check (linux-gfx1100), 4c51188a

2026-12-10, requested by jeff Daily: plan.md's Phase 3 proof also asks for gfx1100 (wave32); porting session 4 ran it on gfx942 at the same head. Not a porter round: orient run only to sync, no lock taken (`porting` stays null), no stage or platform change, nothing pushed to the fork. Host: rx7900 fleet host, dispatcher pin `HIP_VISIBLE_DEVICES=3` kept (one AMD Radeon Pro W7800 48GB, gfx1100, `amd-smi process` showed no process on it before the runs), so every two-GPU case skips. Every GPU run under `ulimit -c 0`, `timeout` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <timeout> <python args>`, under `utils/timeit.sh warp-1.17 test`).

**Verdict: Phase 3 holds on gfx1100.** Every requested run passed, the full suite had no failures (neither known intermittent appeared, so nothing was rerun), the four BVH kinds match through the runtime-kind query at every optimization level, and the texture tests ran on the hardware sampler, including the 17 interop/CUDA-array/surface tests that skip on gfx942 and gfx950. The DFA miscompile of finding 2 reproduces on gfx1100 when the option is removed, so `4c51188a`'s option is needed on wave32 too. Nothing for the porter.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17, ROCm 10.1.0 linked in from the image as in session 1): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1100]==10.2.0" usd-core`, then `rocm-sdk init`. `python -m rocm_sdk version` 10.2.0; `python -m rocm_sdk test` 27 OK; usd-core 26.11; numpy 1.26.4. Compiler `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`, the same as session 4 and the gfx950 check.
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src`, detached at `4c51188a03b0d00807eeab74866da77d23167395`, `git lfs pull` (git-lfs 3.4.1), LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`, `protect-fork warp-1.17`. `git status --porcelain --untracked-files=no` empty after the build and at the end.
- Build (`utils/timeit.sh warp-1.17 compile`, 68 s): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 10 --no-rocm-rpath` -> "Warp build succeeded". Compiler output: the same 40 `-Wunused-value` warnings as on gfx950 (`hipError_t` declared `nodiscard`, return value ignored: 20 in `warp.cu`, 16 in `apic.cu`, 4 in `cuBQL/builder/cuda.h`); nothing else.
- Banner: `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`, `"cuda:0" : "AMD Radeon Pro W7800 48GB" (45 GiB, gfx1100, mempool enabled)`; device arch 110, `is_hip` True.

### Results (head `4c51188a`, one GPU)
| run | result |
|---|---|
| `-s autodetect -p "test_tile*.py" --maxjobs 8` | Ran 798 tests in 221.8 s, OK (skipped=13), 0 error lines |
| `-s autodetect --warp-debug -p "test_tile*.py" --maxjobs 8` | Ran 798 tests in 355.7 s, OK (skipped=13), 0 error lines |
| geometry, 10 files, `-s autodetect -p <file>` (usd-core installed) | test_bvh 33, test_grouped_bvh 13, test_hash_grid 47, test_marching_cubes 16, test_mesh 16, test_mesh_query_aabb 28, test_mesh_query_point 9, test_mesh_query_ray 11, test_volume 59, test_volume_write 22: all OK, no skips, 0 error lines |
| test_texture | 141, OK (skipped=1), 0 error lines |
| test_array | 147, OK, 0 error lines |
| test_fabricarray | 32, OK, 0 error lines; `test_fabricarray_struct_tile_sort_cuda_0` and `test_fabricarray_struct_tile_reduce_cuda_0` pass |
| full default suite, `-s autodetect --maxjobs 8` | **Ran 8744 tests in 655.1 s, OK (skipped=139)**, 13 `Warp CUDA error` lines |

Counts match gfx950's one-GPU runs (session 4's gfx942 counts include `cuda_1`). Tile skips: 9 MathDx (8 "Warp was not built with MathDx support", 1 "MathDx is not enabled") and the 4 cases of the 64 KiB budget (66688 x2, 66816, 67584 bytes needed; gfx1100 has 64 KiB per block like gfx942), the session 2 A.7 cases. `test_array_runtime_zero_step_{cpu,cuda_0}`, `test_bvh_query_runtime_kind_{cpu,cuda_0}`, `test_mesh_query_runtime_kind_{cpu,cuda_0}` and the radix sort bit-range cases pass in the file runs and in the full suite.

Full suite error lines, all from tests that expect the failure and passed: 7 x 906 (capture-dependency tests), 3 x 719 and 2 x 1 (`invalid argument`, the expected-failure launch tests), 1 x 2 (out of memory, the allocation-cache OOM test); the same 13 as gfx950. Neither known intermittent appeared (no #16355 pool-off async copy failure, no radix sort bit-range failure), and session 2's once-seen zero-step timeout did not recur. Full-suite skips by reason: carried rulings and capability gates (21 conditional graph nodes plus 5 + 2 + 2 + 1 + 1 conditional and pause/resume variants, 8 + 1 MathDx, 4 shared-memory budget, 27 "No suitable devices"), one-GPU gates (7 "Requires at least two CUDA devices", 3 "Multi-GPU not available", "Requires two AMD GPUs because HIP always has a current device", and the peer/mempool-access variants), and optional packages (JAX too old 10, Matplotlib 5, torch 2 + 1, rmm 1).

### Hardware-sampled textures
gfx1100 reports `is_texture_hardware_supported` and `is_texture3d_hardware_supported` True, and its hipRTC compiles take the `WP_TEXTURE_HW_SAMPLING` path (`__HIP_NO_IMAGE_SUPPORT` undefined; the gfx90a software fallbacks do not apply). In `test_texture.py` the only skip is `test_texture_interop_requires_hardware`, which runs only on devices without texture hardware. The 17 interop, CUDA-array and surface tests that skip on gfx942/gfx950 ("No suitable devices") run and pass here, among them `test_texture{2d,3d}_cuda_interop_handles_cuda_0`, `test_texture{2d,3d}_cuda_array_copy_api{,_graph_capture,_graph_capture_explicit_stream,_rejects_indexedarray}_cuda_0`, `test_texture{2d,3d}_cuda_surface_property_api_cuda_0`, `test_texture2d_cuda_surface_property_graph_capture_stability_cuda_0` and `test_texture2d_mipmapped_cuda_array_current_limitation_cuda_0`. The lane-varying-handle cases from 1.17 (C.4), `test_texture2d_array_cuda_0` and `test_texture3d_array_cuda_0` (O0 and O3 subtests), pass on hardware handles, as do the mipmap cases (`test_texture{1d,3d}_mipmap_cuda_0`, `test_texture2d_mipmap_full_chain_cuda_0`, `test_texture2d_mipmap_lod_selects_constant_level_cuda_0`, `test_texture_mipmap_matches_cpu_cuda_0`) and `test_texture_lod_ignored_without_mipmaps_cuda_0` (C.6).

Probe `agent_space/probes/tex_hw.py`: random float32 data, 1D (64), 2D (32x48), 3D (16x24x20) textures, CLAMP, CLOSEST and LINEAR, 1 or 3 mip levels, 4096 random coordinates, sampled with no LOD and with LOD 0 and 1, GPU against the CPU sampler. Every GPU handle has bit 0 clear (hardware texture object, not a software-tagged handle).
- LINEAR, every dimension, mip count and LOD: max |GPU - CPU| 1.6e-3 (1D), 2.3e-3 (2D), 3.2e-3 (3D), 8.7e-4 to 1.2e-3 at LOD 1; within the test's 2e-2 AMD hardware tolerance, the reduced-precision filter weights.
- CLOSEST without LOD (`tex1D/2D/3D`): exact, 0 differences.
- CLOSEST with an explicit LOD (`tex*DLod`): 5 to 29 of 4096 samples pick the neighboring texel. `agent_space/probes/tex_closest.py` (texel index encoded in the value, 65536 random coordinates, 1D, 64 texels): without LOD 0 differ; with LOD 0, 129 differ, every one within 1.95e-3 (2^-9) texel of a texel boundary and always one texel up; the CPU sampler matches floor(u * W) exactly. This is the hardware's sub-texel coordinate precision in the explicit-LOD sample instruction, not a port fault; the shipped tests keep coordinates away from texel boundaries (the "avoid ties" comments in `test_texture.py`) and pass. Worth one sentence in the release notes' texture caveats if hardware CLOSEST sampling at exact boundaries comes up; not a blocker.

### Finding 2 probe: four BVH kinds through the runtime-kind query
`agent_space/probes/bvh_kind.py` (written on this host; session 4's is container-local). Part 1 imports the test's kernels and `_runtime_kind_test_bvh` from `warp.tests.geometry.test_bvh` and runs all four comparisons of `test_bvh_query_runtime_kind` without stopping at the first (static against erased, missing and extra counted separately). Part 2 adds 4096 random queries per kind, one per thread (2000 random boxes; static kernel with one concrete query per branch against an erased kernel whose query merges four branches; `max_dist` 1.0 on every loop as the capsule needs), comparing per-thread hit counts GPU against GPU and GPU against CPU. One process per `wp.config.optimization_level` (`PROBE_OPT_LEVEL`).

At `4c51188a` (DFA pass off), CPU and cuda:0, default level and each of O0-O3: part 1 MATCH on all four kinds (ray 47, aabb 78, capsule 89, sphere 75, missing 0, extra 0, the counts of session 4's gfx942 probe); part 2 identical everywhere (ray 2253, aabb 2703, capsule 98834, sphere 28897 hits, 0 threads differing).

Pass-on control, so the option's need on wave32 is measured: a scratch copy of the clone (`agent_space/dfa-on`, push URL `DISABLED`, never committed) with only the two `stored_options` lines of `-mllvm -enable-dfa-jump-thread=false` removed from `wp_hip_compile_program`, rebuilt with the same command. On cuda:0 at O2 and O3, part 1's **ray kind fails exactly as on gfx942: static 47, erased 6, 41 missing, 0 extra**; aabb, capsule and sphere match; O0 and O1 match. Part 2's four-way merge does not trigger it (all identical with the pass on too), so the defect needs the test's shape (two branches merged). So the DFA jump threading miscompile is not wave64-specific, and the option is needed on gfx1100 as well; this adds the wave32 data point to deferral `rocm-llvm-dfa-jump-threading-miscompile`.

### Surface
No entry moved here (this is a check, not a porter round). The gfx1100 evidence above covers wave32 for `feature:tile-composite-row`, `feature:bvh-mesh-hashgrid`, `feature:device-textures` (hardware sampling on an RDNA3 device, including the interop tests), `runtime:device-compile-predicate` and the tile, texture and geometry test entries; gfx90a hardware 1D/2D texture sampling is still owed.

## Porting session 5 (2026-12-10/11, linux-gfx1201, porter): DFA comment, Phase 4 on wave32

Requested by jeff Daily: (1) a follow-up commit that expands the comment where `wp_hip_compile_program` disables DFA jump threading, as his ruling of 2026-12-10 describes; (2) Phase 4 of `plan.md` on gfx1201: full suite, two-GPU session, tile tests in release and debug mode, the 64 KiB runs, GL interop under GLX, and the Q7 `tools/llvm` `test_package` run. Lock taken with `set-state warp-1.17 linux-gfx1201 porting` (no earlier holder: session 4 had released it). Dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept. Every GPU run under `ulimit -c 0`, `timeout -k 60` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <timeout> <devices> <python args>`, under `utils/timeit.sh warp-1.17 test`), with a watchdog (`agent_space/watchdog.py`: 600 s without log growth, then py-spy stacks and SIGTERM to the tree; it never fired). A trivial HIP kernel probe (`agent_space/probe/probe`, malloc, memset, fill, sync, compare) passed on both cards before the first run, between rounds and at the end.

**Verdict.** The comment commit is pushed (`07ebc0ac`). Phase 4 passes on gfx1201 at `07ebc0ac`: full suite OK on both cards at `--maxjobs 4`, tile tests OK in release and debug mode, two-GPU session 4083 tests with 0 failures, GL buffer interop under GLX zero-copy and identical to the copy fallback, and Q7 `test_package` passes. Two findings, neither a port defect: this host's cards are 16 GiB, and at the documented `--maxjobs 6` the suite runs out of device memory (finding 1; validators here should use `--maxjobs 4`), and a ROCm runtime double free after a `hipMallocAsync` out-of-memory (finding 2, registered as a deferral).

### Host
The two pinned cards are **AMD Radeon RX 9070 XT** (gfx1201, wave32, **16 GiB**, 64 KiB shared memory per block, image support), not the 32 GiB Radeon AI PRO R9700s the warp-1.16 gfx1201 checks recorded, although the PCI addresses match (HIP index 0 = `e3:00.0` = amd-smi GPU 1; HIP index 1 = `c3:00.0` = amd-smi GPU 0; `hipDeviceGetPCIBusId` confirms it). 24-core Threadripper PRO 7965WX (48 threads), so `MAX_JOBS=24`. The banner says `CUDA peer access: Not supported` between the two; `amd-smi process` was empty on both before every run.

### Environment
- Job venv `$FLEET_VENV` (Python 3.11.17): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1201]==10.2.0" usd-core py-spy pyglet==2.1.19 ruff==0.15.20 clang-format==22.1.5`, `rocm-sdk init`; `python -m rocm_sdk version` 10.2.0. Later `conan==2.30.0`.
- git-lfs is not installed in this image: `git-lfs-linux-amd64-v3.4.1.tar.gz` from the git-lfs GitHub release unpacked in `agent_space/tools` and put on PATH for every git command in the fork clone (the clone's LFS filter needs it even to commit).
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src`, local `release-1.17`, `release-1.16`, `release/1.16.1.amd0`; `git lfs install --local --skip-repo`, `git lfs pull`, `git lfs fsck` OK; LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`; `protect-fork warp-1.17`.
- Build (`agent_space/build.sh` under `utils/timeit.sh warp-1.17 compile`, 54 s): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1201 -j 24 --no-rocm-rpath` -> "Warp build succeeded", 40 warning lines (the known `hipError_t` `nodiscard` set). Banner `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `"cuda:0" : "AMD Radeon RX 9070 XT" (16 GiB, gfx1201, mempool enabled)`; device arch 120.

### Commit (pushed to `release/1.17.0.amd0`, `4c51188a..07ebc0ac`)
| sha | title |
|---|---|
| `07ebc0ac` | [ROCm] Explain why hipRTC compiles without DFA jump threading |

Comment only, per jeff's ruling: the pass threads a loop around a switch on a value that is constant per kernel and drops results; found by `test_bvh_query_runtime_kind` (correct at -O0/-O1, `-opt-bisect-limit` names the pass), seen on gfx942 and gfx1100; off for every kernel because it also rewrites user kernels and every BVH/mesh traversal loop, where a miscompile is silent; cost 2 to 10 percent on per-thread BVH/mesh queries, tiled queries unchanged; re-enable once a ROCm compiler release fixes the pass, checked with that test. Seven comment lines within the 120-column limit, `clang-format --dry-run` clean. Validated before the push by the gfx1201 build and `-p test_bvh.py` (33 tests, OK). `jargon.py --port warp-1.17`: clean; `prose.py` on the body: clean; signed off as the branch's other commits; integrity clean. `advance-head warp-1.17 07ebc0ac...`.

**Native and build files touched (for the coordinator's nvcc check at `07ebc0ac`):** `warp/native/warp.cu` only, the comment above the two `-mllvm`/`-enable-dfa-jump-thread=false` pushes in `wp_hip_compile_program` (inside `WP_ENABLE_HIP`; 2 comment lines become 7). No code change; on CUDA only `__LINE__` values after that point in `warp.cu` move (+5). No build file changed.

### Phase 4 results (head `07ebc0ac`, source build, `-m warp.tests -s autodetect ...`)
| run | card | result |
|---|---|---|
| `-p "test_tile*.py" --maxjobs 6` | HIP 1 (`c3`) | Ran 798 tests in 173.1 s, **OK (skipped=13)**, 0 error lines |
| `--warp-debug -p "test_tile*.py" --maxjobs 6` | HIP 1 | Ran 798 tests in 269.6 s, **OK (skipped=13)**, 0 error lines |
| full suite `--maxjobs 4` (cache on, the default) | HIP 0 (`e3`) | Ran 8744 tests in 1065.8 s, **OK (skipped=140)**, 13 error lines |
| full suite `--maxjobs 4` (cache on) | HIP 1 | Ran 8744 tests in 1028.1 s, **OK (skipped=141)**, 13 error lines |
| full suite `--maxjobs 6` (cache on) | HIP 1 | Ran 8744 tests in 543.6 s, **OK (skipped=140)**, 13 error lines |
| full suite `--maxjobs 6`, four more rounds | both | each hit device out-of-memory: finding 1 |

- Tile skips (both modes, both cards): 8 + 1 MathDx and the 4 cases of the 64 KiB budget (66688 x2, 66816, 67584 bytes needed), the set gfx942 and gfx1100 keep (session 2, A.7). `test_tile_composite_row.py`, `test_tile_low_precision_stack.py` and `test_tile_shared_memory.py` pass in both modes. These are the 64 KiB runs on wave32: gfx1201 has 64 KiB per block.
- Error lines in each passing full suite, all from tests that expect them: 7 x 906 (capture-dependency tests), 3 x 719 and 2 x `1: invalid argument` (`wp_cuda_launch_kernel`, the expected-failure launch tests), 1 x `2: out of memory` (`alloc_cache_alloc`, `TestHipAllocCache.test_oom_failure`). The same 13 as gfx950 and gfx1100 at `4c51188a`.
- Skips (junit, `--maxjobs 4` on HIP 0) are gfx1100's set at `4c51188a` apart from free memory: 27 "No suitable devices", 21 + 5 + 2 + 2 + 1 + 1 conditional-node and pause/resume, 10 JAX too old, 8 + 1 MathDx, 7 + 3 one-GPU, the peer/mempool-access variants, 5 Matplotlib, 4 shared-memory budget, 3 warp-clang ASan, 4 "Insufficient free memory" (`test_copy_large_stride`; 5 on HIP 1, the one-skip difference between the cards, and absent on gfx1100's 48 GiB card). Neither gfx942 intermittent appeared (radix sort partial bit range, #16355 pool-off async copy), and session 2's zero-step timeout did not recur. `test_bvh_query_runtime_kind_{cpu,cuda_0}`, `test_mesh_query_runtime_kind_*`, `test_array_runtime_zero_step_*` and the four struct tile sort/reduce cases pass.
- Texture: gfx1201 has image support, so the hardware sampler runs; the 27 "No suitable devices" skips are the gfx1100 set (the software-sampler-only and interop-requires-no-hardware cases).

### Two-GPU session (both cards visible, `HIP_VISIBLE_DEVICES=0,1`, one file at a time, `--maxjobs 6`)
Banner `"cuda:0"` and `"cuda:1"` : `"AMD Radeon RX 9070 XT" (16 GiB, gfx1201, mempool enabled)`, `CUDA peer access: Not supported`. No `check_p2p()` override: without peer access the generated p2p cases do not apply.

| file | result | `cuda_1` |
|---|---|---|
| test_peer | Ran 5, OK (skipped=1) | 1 pass |
| test_mempool | Ran 12, OK (skipped=1) | 3 pass |
| test_multigpu | Ran 5, OK (skipped=2) | (multi-device) |
| test_streams | Ran 56, OK (skipped=4) | 24 pass, 1 skip |
| test_graph | Ran 78, OK (skipped=13) | 26 pass, 6 skip |
| test_ipc | Ran 8, OK | 4 pass |
| test_sparse | Ran 97, OK (skipped=1) | 34 pass, 1 skip |
| test_async | Ran 3533, OK (152.3 s) | (cross-device cases) |
| test_hip_alloc_cache | Ran 24, OK (skipped=3) | 10 pass, 1 skip |
| test_unified_memory | Ran 54, OK (skipped=13) | 16 pass, 3 skip |
| test_array_fill_capture | Ran 8, OK | 4 pass |
| test_capture_mode | Ran 6, OK | 3 pass |
| test_utils (1.17's capturable sorts) | Ran 138, OK (skipped=6) | 41 pass, 3 skip |
| test_kernel_attributes | Ran 39, OK (skipped=2) | 17 pass, 1 skip |
| test_devices | Ran 20, OK | 6 pass |

4083 tests, 0 failures. Error lines: 14 x 906, 2 x `2: out of memory` (`test_oom_failure` per device), 1 x 900 (`test_synchronize_during_capture_cuda_1`, which passes), the set of warp-1.16's gfx1201 two-GPU session. The skips are the capability gates of a pair without peer or mempool access (as in 1.16), the HIP stream-priority and pinned-copy graph skips, conditional nodes, and the opt-in cache OOM fill. Not run: the debug-mode two-GPU session (deferred `hip-debug-module-load-hang-multi-gpu`).

### GL interop under GLX (plan Phase 4, gfx1201 row)
The warp-1.14/1.16 recipe, rebuilt because the older job directories are gone and this image has no apt lists: `weston` 13.0.0, `xwayland` 23.2.6 and their missing libraries resolved from the noble, noble-updates and noble-security `Packages.xz` indexes (`agent_space/resolve.py`, which skips what `dpkg -l` has), 141 `.deb` files fetched from `archive.ubuntu.com` (`libegl-mesa0` at the image's Mesa 25.2.8-0ubuntu0.24.04.4 from Launchpad, since the archive now carries .5), each `dpkg -x` into `agent_space/gl/root`; nothing went into the image's paths. Three differences from 1.16's container: (a) the Wayland socket path under the job directory is over 108 bytes, so `XDG_RUNTIME_DIR=/tmp/w117xdg`; (b) the image now has no libEGL, so Weston and the EGL comparison runs use the unpacked one (`LD_LIBRARY_PATH` plus `__EGL_VENDOR_LIBRARY_FILENAMES=<root>/usr/share/glvnd/egl_vendor.d/50_mesa.json`); GLX clients use the image's own libGL; (c) the image has no `/usr/bin/xkbcomp` or `/usr/share/X11/xkb`, which Xwayland hard-codes ("XKB: Failed to compile keymap"), and user namespaces are refused, so `weston.ini` launches a wrapper that adds `-xkbdir <root>/usr/share/X11/xkb` and preloads a 20-line `execl` shim (`agent_space/gl/shim/xkbshim.c`) that rewrites `/usr/bin/xkbcomp` to the unpacked one. Weston: `Using rendering device: /dev/dri/renderD128`, `GL renderer: AMD Radeon RX 9070 XT (radeonsi, gfx1201, LLVM 20.1.2, DRM 3.63, 6.11.0-21-generic)`, `xserver listening on display :0`. Clients: `HIP_VISIBLE_DEVICES=1 DISPLAY=:0 DRI_PRIME=pci-0000_c3_00_0`, source build at `07ebc0ac`, scripts `gl_buffer.py`, `render.py`, `mesa_interop_info.py` from warp-1.14's notes, unchanged (`agent_space/gl/gl_runs.sh`). `mesa_interop_info.py glx`: `ret 0 pci 0000:c3:00.0 vendor 1002 device 7550`, the HIP device; EGL device 1 is also `c3:00.0`.

| run | result |
|---|---|
| `gl_buffer.py glx interop` (`fallback_to_copy=False`) | `NONE: resource True`, mapped 65536 bytes, kernel read 0 / GL read-back 0 mismatches; READ_ONLY 0 / GL buffer changed 0; WRITE_DISCARD 0; REMAP x3 0; **RESULT PASS**, no warning, no `Warp CUDA error` |
| `gl_buffer.py glx fallback` | interop path registers, **RESULT PASS** |
| `gl_buffer.py 1 fallback` (headless EGL, same GPU) | `resource False`, one copy-fallback `UserWarning`, 4 x `Warp CUDA error 1: invalid argument (wp_cuda_graphics_register_gl_buffer, warp.cu:6585)`, all cases 0 mismatches, **RESULT PASS** (HIP has no EGL interop, as before) |
| `render.py glx` (OpenGLRenderer, hidden `XlibWindow`, `get_pixels` into `cuda:0`, 3 frames) | `register_gl_buffer: {'registered': 8, 'failed': 0}`, frame means 0.7862 / 0.7833 / 0.7839 |
| `render.py 1` (headless EGL) | `{'registered': 0, 'failed': 8}` (copy fallback), same frame means |

The GLX and EGL frame-2 images are identical (`np.array_equal`, max abs diff 0) and not blank (73,618 of 76,800 pixels differ from the corner pixel); the frame means and the non-background count equal warp-1.16's gfx1201 records on the same scene. So zero-copy GL buffer interop under GLX holds at `07ebc0ac` on gfx1201. GL texture interop stays unsupported (1.14 ruling).

### Q7: LLVM SDK `test_package` (`tools/llvm`)
`git diff release-1.17 07ebc0ac -- tools/llvm .github/workflows/build-llvm-sdk.yml` is empty: the port does not touch the recipe. Run once at `07ebc0ac` on this host (no GPU work beside it), following `tools/llvm/README.md` "Building locally", as warp-1.16's gfx1100 check did (`agent_space/llvm_test_package.sh` under `utils/timeit.sh warp-1.17 compile`):
```bash
pip install conan==2.30.0            # into $FLEET_VENV; cmake 3.31.6 and ninja 1.13.0 already on PATH
export CONAN_HOME=<job>/agent_space/conan-home CC=<gcc-14> CXX=<g++-14>
conan profile detect --force
conan create tools/llvm --version 22.1.8 \
  -pr:h tools/llvm/profiles/linux-x86_64 -pr:b default \
  -c tools.build:jobs=24 \
  -c 'tools.build:compiler_executables={"c":"<gcc-14>","cpp":"<g++-14>"}'
```
- The `linux-x86_64` profile pins `compiler.version=14` and this image has only gcc 13.3, so, as in 1.16, gcc 14 was used to match the recipe's pin: Ubuntu's `gcc-14`/`g++-14` 14.2.0-4ubuntu2~24.04.1 and their 6 dependent packages fetched from `archive.ubuntu.com` and unpacked into `agent_space/gcc14/root` (the relocated driver finds its own `cc1plus`, headers and libraries; a test program compiled and ran). Upstream's bit-exact path (the pinned manylinux_2_28 container) needs Docker, which this container lacks.
- Result: **pass.** Source `llvm-project-22.1.8.src.tar.xz` from the GitHub release (checksum checked by the recipe); 3716 ninja steps; `Package '508d0e6b4753524244d586381a59c6350ffd9c86' created` (revision `a38d2c1a10feef3aa6809a6b5864a137`; gcc 14, libstdc++, cppstd 17, Release, x86_64), the same package id as warp-1.16's run. Conan built `tools/llvm/test_package` and ran it: **`clang clang version 22.1.8: JIT add(2, 3) == 5`**. Wall time 386 s for the whole run. The run left `tools/llvm/test_package/build/` and `CMakeUserPresets.json` untracked in the fork clone; removed, and the tree is clean.

### Finding 1: the documented `--maxjobs 6` runs this host's 16 GiB cards out of device memory
Four of five full suites at `--maxjobs 6` hit a device out-of-memory in a test that does not expect one; at `--maxjobs 4` both cards passed:
- HIP 0, cache on: `Warp CUDA error 2: out of memory (wp_alloc_device_async)` in `test_array_from_data_cuda_0` (a 12-element array) 4.5 minutes in, then the runner's process pool broke ("process pool broken ... 28/230 suites completed"), so 5878 tests were reported as errors. Run without `PYTHONFAULTHANDLER`, so which worker died is not known.
- HIP 0, cache on, repeated: Ran 8744, 1 error, `test_cuda_graph_alloc_transient_stream_cuda_0`, `Graph launch error: Warp CUDA error 2: out of memory (wp_cuda_graph_launch)`.
- HIP 1, cache on, repeated: `out of memory (wp_cuda_graph_launch)` in `test_nanogrid_rebuild_capture_cuda_0`, one in `wp_cuda_stream_synchronize`, then one worker reported `Warp CUDA error 700: an illegal memory access` for every later test (1067 such lines; 468 x 201 from `wp_cuda_context_pop_current`), and the run ended with rc 130.
- HIP 0, `WARP_ENABLE_HIP_ALLOC_CACHE=0`: Ran 8744, 2 failures: `example_diffray` (its child process ran out of memory allocating 89 MB, then aborted at exit; finding 2) and `test_disable_hashing_cpu` (below).
- Device memory sampled with `amd-smi metric -m` (5 s, then 1 s): with the cache on, `USED_VRAM` reaches 15.5-16.3 GB of 16.3 GB at `--maxjobs 6` and also at `--maxjobs 4`; with the cache off the 5 s samples peaked at 7.7 GB, but that run still had one OOM between samples. The HIP allocation cache keeps each process's freed blocks up to the device's total memory (its documented default threshold), while upstream leaves the CUDA pool's release threshold at 0, so each worker holds more memory between tests than on CUDA. That raises the pressure, but the cache-off OOM shows that six workers' own peaks on 16 GiB are enough. Warp's suite was last run here on 32 GiB R9700s (1.16) and elsewhere on 48 GiB or larger cards.
- **For validators:** on this host's 16 GiB RX 9070 XT cards, run the full suite with `--maxjobs 4`. Not a port defect.
- **For jeff (no decision needed now):** the cache's default threshold (the device's total memory) suits one process per GPU; several Warp processes on one small GPU can starve each other in a way they would not on CUDA. A lower default threshold would change the documented behavior and its performance rationale, so it is noted, not changed.
- `test_disable_hashing_cpu` (cache-off run): `res` came back 2s instead of 0s. The test rewrites the shared source file `warp/tests/aot/aux_test_hash_reload.py` and a shared cache directory, so its CPU and `cuda_0` cases racing in two workers explains it; `-p test_module_aot.py` passed alone twice (29 tests, OK, skipped=3). An upstream test race under parallel load.

### Finding 2: ROCm double free at exit after a `hipMallocAsync` out-of-memory (deferral `hip-freeasync-after-mallocasync-oom-double-free`)
Reproduced alone on HIP 0. `agent_space/probes/oom_loop2.py <grad> <release>` allocates 89 MB arrays until one fails and exits: with `WARP_ENABLE_HIP_ALLOC_CACHE=0`, every variant (with or without `requires_grad`, with or without freeing everything first) segfaults at exit (rc 139); with the cache on (`hipMalloc` path) it exits 0. Without Warp, `mallocasync_oom.hip` (below; SDK `hipcc --offload-arch=gfx1201 -O2`) shows the same: `hipMallocAsync` 89 MB blocks on a stream until `hipErrorOutOfMemory` (at block 182), `hipFreeAsync` the 182 blocks, synchronize, return from `main` -> **`free(): double free detected in tcache 2`**, abort (rc 134). The control with the same 182 blocks and no failed allocation exits 0, as do 100 and 181. So it is a HIP runtime defect after a failed pool allocation, not the port. Warp's default (cache on) avoids it; with the cache off, any caught device OOM ends the process with a crash at exit. Registered for jeff with `deferred.py add rocm-bug-report --component clr` (unruled); no issue drafted yet.
```cpp
// hipMallocAsync 89 MB blocks on a stream until it fails, optionally free them, then exit.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
  int release = argc > 1 ? atoi(argv[1]) : 0;
  hipStream_t s; (void)hipStreamCreate(&s);
  std::vector<void*> v;
  for (int i = 0; i < 1000; ++i) {
    void* p = nullptr;
    hipError_t e = hipMallocAsync(&p, 89456640, s);
    if (e != hipSuccess) { printf("failed at %d: %s\n", i, hipGetErrorName(e)); (void)hipGetLastError(); break; }
    v.push_back(p);
  }
  (void)hipStreamSynchronize(s);
  if (release) { for (void* p : v) (void)hipFreeAsync(p, s); (void)hipStreamSynchronize(s); printf("released\n"); }
  printf("exiting\n"); fflush(stdout);
  return 0;
}
```
Run as `HIP_VISIBLE_DEVICES=0 ./mallocasync_oom 1` on an idle 16 GiB card (the block count depends on free memory).

### Surface
Moved `test:test_package` from `owed` to `covered` (Q7 above). Everything else stays owed: the gfx1201 evidence above adds wave32 runs for the tile, texture (hardware sampler), geometry, graph-capture, mempool, streams, IPC, sparse, sort and GL interop entries, and the Windows phase and the gate validations are still to come.

### Processes and leftovers
Stopped only my own processes, by PID: Weston and its three children (Xwayland, `weston-keyboard`, `weston-desktop-shell`), and my VRAM sampler loops. One of my early commands, `pkill -f 'full1.vram'`, matched its own shell and the wrapper subshell that writes the run's rc file, so that suite's rc file was not written (the run itself finished, `== full1 end ... rc=0` in its log). Nothing else was touched. At the end, both cards pass the probe and `amd-smi process` is empty on both. Logs, junit XMLs and scripts stay in `agent_space/` (container-local).

### Stage and what is next
Stage stays `porting`, lock released (`port-lock warp-1.17 --release`). Phase 4 is done on gfx1201 at `07ebc0ac`. Next:
- the nvcc build and `cuda_pp.sh` at `07ebc0ac` on the mi355 host (`warp.cu` comment only, so expected to be `__LINE__` shifts only);
- Phase 4 on gfx1100 at `07ebc0ac` (full suite from the wheel, two-GPU session; Q7 is now done here);
- jeff: deferral `hip-freeasync-after-mallocasync-oom-double-free` (report or not), and the note on the cache threshold in finding 1;
- Phase 5 on Windows gfx1151, last.

## DFA miscompile root cause (reproducer job, mi300, 2026-12-10)

Fleet job `mi300-20261210-151020-rocm-llvm-dfa-jump-threading-repro-mi300`, plan `rocm-llvm-dfa-jump-threading-repro-mi300.md` (claude-shared plans; full sources and commands there). A 212-line Warp-free `dfa_repro.hip` prints `hits=5 expected=13 WRONG` at `hipcc -O3 --offload-arch=gfx942` on ROCm 10.2.0 and 10.1.0 and OK at -O1 or with `-mllvm -enable-dfa-jump-thread=false`; the Warp-derived kernel gives Warp's 6 of 47. **DFA jump threading is the trigger, not the defect**: its output is correct (checked by executing the IR on x86); it makes the traversal loop a two-entry cycle, and the mandatory AMDGPU `fix-irreducible` step miscompiles that (`ControlFlowHub::reconnectPhis` moves the PHI entry of an edge it does not redirect, so the traversal resumes with a stale stack). Upstream llvm/llvm-project#232399 (open), fixed by llvm/llvm-project#237917 `2edd62c274ea` (merged 2026-11-04; verified by building `opt` at it and its parent). Upstream LLVM 23.1.7 is affected; the ROCm nightly 10.4.0a20261210 (`e2b7ad284046`) carries the fix and gives the right answer. A 115-line IR test reproduces with `opt -passes=fix-irreducible` alone on x86.

Consequences for this line:
- The workaround stays right for ROCm 10.2 (jeff's ruling (a)): the defect is in a mandatory backend step, and any pass that creates this loop shape can trigger it.
- **The code comment from `07ebc0ac` blames the wrong pass.** The next porter round corrects it (new commit): DFA jump threading creates a two-entry loop that ROCm 10.2's FixIrreducible miscompiles (upstream LLVM issue 232399, fixed in LLVM commit 2edd62c274ea); turning the pass off avoids creating that shape; re-enable it for ROCm compilers that carry the fix, checked with `test_bvh_query_runtime_kind`.
- The compiler report becomes a backport request (draft in the plan, for jeff). Deferral `rocm-llvm-dfa-jump-threading-miscompile` amended.

### Ruling: no compiler backport request (jeff, 2026-12-15)
jeff: no backport request for the DFA/FixIrreducible miscompile; the fix is upstream and in ROCm 10.4. At most, gate the workaround on the compiler version. Next porter round: (1) correct the `wp_hip_compile_program` comment to name FixIrreducible (llvm/llvm-project#232399, fixed by 2edd62c274ea) instead of DFA jump threading itself; (2) pass `-enable-dfa-jump-thread=false` only when the loaded hipRTC reports a version below 10.4 (`hiprtcVersion`); (3) verify `test_bvh_query_runtime_kind` on ROCm 10.2 (option passed, passes) and on a ROCm 10.4 nightly (option not passed, passes), and that the nightly's `hiprtcVersion` reports 10.4; (4) nvcc check of the round. The deferral `rocm-llvm-dfa-jump-threading-miscompile` is then closable as fixed upstream (a person's call).

## Porting session 6 (2026-12-15, linux-gfx942 MI300X, porter): DFA comment correction and the version-gate question

Fleet job `mi300-20261215-111425-warp117-porter-dfa-gate-prompt`, one GPU (`HIP_VISIBLE_DEVICES=3`, pinned by the dispatcher). Scope set by jeff: (1) correct the comment, (2) gate `-enable-dfa-jump-thread=false` on a compiler version per the 2026-12-15 ruling, or keep it unconditional and record why if no reliable check exists, (3) prove the gate. **Outcome: no reliable version check exists, so the option stays unconditional; (1) is done, (2) stopped there as the prompt directs, and (3) does not apply.** A decision for jeff is below.

### Environment
ROCm 10.2.0 into the job venv (`--ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" usd-core clang-format==22.1.5 ruff==0.15.20`). Fork clone `GIT_LFS_SKIP_SMUDGE=1 git clone --reference <session 4 clone> --dissociate --branch release/1.17.0.amd0`, `git lfs pull`, LFS `pre-push` moved aside, `protect-fork warp-1.17`, local `release-1.17` branch from `origin/release-1.17` (`jargon.py --port` needs it). Build: `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 56 --no-rocm-rpath` -> "Warp build succeeded". The 10.4 nightly was not installed: its versions were read from the downloaded `rocm-sdk-core` wheel (`pip download --no-deps --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/`), with its own libraries loaded through ctypes.

### What each version check reports (measured)
`hiprtcVersion` and `hipRuntimeGetVersion` were called through ctypes on the libraries themselves (`libhiprtc.so.7`, `libamdhip64.so.7`, `libamd_comgr.so.3` of each SDK), on the GPU:

| SDK | hiprtcVersion | hipRuntimeGetVersion | comgr | compiler (comgr's LLVM) |
|---|---|---|---|---|
| ROCm 10.2.0 (stable) | 9.0 | 71726434 (7.17.26434) | 3.5 | `bdc35841c97f` |
| ROCm 10.4.0a20261210 (nightly) | 9.0 | 71826491 (7.18.26491) | 3.5 | `e2b7ad284046` |

`hiprtcVersion` is a constant 9.0 (it is not the HIP version, and not 7.17 as the ruling assumed), and comgr's 3.5 does not move either. Only the HIP runtime version moves.

### Which ROCm builds carry 2edd62c274ea
Released `rocm-sdk-core` versions on the stable index: 10.0.0, 10.1.0, 10.2.0. **No ROCm 10.3 was ever released**; the nightly line was 10.3.0aYYYYMMDD from 2026-10-23 to 2026-12-03 and 10.4.0a from 2026-12-04. The HIP version comes from the wheel's `hip_version.h`, and the compiler commit comes from the `AMD clang version ... llvm-project.git <sha>` string in `libamd_comgr.so.3` (the compiler hipRTC uses). "fix" is `gh api repos/ROCm/llvm-project/compare/2edd62c274ea...<sha>` (read-only): `ahead` means yes, `diverged` means no.

| SDK | HIP | comgr LLVM | fix |
|---|---|---|---|
| 10.2.0 | 7.17.26434 | bdc35841c97f | no |
| 10.3.0a20261023 | 7.17.26423 | 2792f8ceeb5a | no |
| 10.3.0a20261104 | 7.18.26441 | 36c1564ff815 | no |
| 10.3.0a20261106 | 7.18.26443 | 4b5cc0619e61 | no |
| 10.3.0a20261113 | 7.18.26452 | caa9e462a14a | no |
| 10.3.0a20261116 | 7.18.26455 | e974ae2ed237 | no |
| 10.3.0a20261117 | 7.18.26456 | 6c98155189a4 | **yes** (first) |
| 10.3.0a20261118 | 7.18.26461 | 6c98155189a4 | yes |
| 10.3.0a20261119 | 7.18.26461 | f1eda33bf9fe | yes |
| 10.3.0a20261120 | 7.18.26463 | 424729dba653 | yes |
| 10.3.0a20261126 | 7.18.26472 | d196b6e0be62 | yes |
| 10.3.0a20261203 | 7.18.26482 | d196b6e0be62 | yes |
| 10.4.0a20261204 | 7.18.26483 | d196b6e0be62 | yes |
| 10.4.0a20261210 | 7.18.26491 | e2b7ad284046 | yes |

Why this is not a reliable gate: HIP 7.18 spans affected and fixed compilers. The HIP patch number is a HIP build stamp, not a compiler identifier: 26461 shipped with two different LLVM commits, and an early 10.3 nightly (26423) sorts below 10.2.0 (26434). A threshold such as HIP >= 7.18.26456 would happen to separate the nightlies above, but nothing ties a future release's HIP patch to its compiler (a release branch cut from before 2026-11-17 could carry a higher patch and no fix). The ROCm 10.4 release's HIP version is also unknown. Kept unconditional, per the prompt.

### Commit (pushed to `release/1.17.0.amd0`, `07ebc0ac..e2000a04`)
| sha | title |
|---|---|
| `e2000a04` | [ROCm] Name FixIrreducible as the hipRTC miscompile's cause |

The comment above the two `-mllvm`/`-enable-dfa-jump-thread=false` pushes in `wp_hip_compile_program` now says: DFA jump threading is correct itself but makes two-entry loops; the AMDGPU FixIrreducible step in ROCm 10.2's compiler miscompiles them (llvm/llvm-project#232399, fixed by 2edd62c274ea); found by `test_bvh_query_runtime_kind`; off for every kernel because the pass also rewrites user kernels and every BVH/mesh traversal loop; cost 2 to 10 percent per-thread, tiled unchanged; it stays off for every compiler because neither `hiprtcVersion` nor the HIP runtime version tells a fixed compiler from an affected one. Still 7 lines (7 removed, 7 added), all under 120 columns, `clang-format --dry-run` clean. `jargon.py --port warp-1.17`: clean; `prose.py` on the body: clean; signed off like the branch's other commits. `advance-head warp-1.17 e2000a04c17b831f19e27dfccf1425f1e20328f5`.

Validation before the push (ROCm 10.2.0, gfx942, fresh `WARP_CACHE_PATH`, `ulimit -c 0`, `timeout`): `python -m warp.tests -s autodetect -p test_bvh.py` -> 33 tests OK. With `WARP_DEBUG=1 ... -p test_bvh.py -k runtime_kind`, the hipRTC option list shows `-mllvm` / `-enable-dfa-jump-thread=false` on both compiles; under `WARP_DEBUG` the CUDA case reports FAIL only through the harness's unexpected-output check (the debug prints), which is expected and not a wrong result.

**Native and build files touched (for the coordinator's nvcc check at `e2000a04`):** `warp/native/warp.cu` only, the comment inside `WP_ENABLE_HIP` in `wp_hip_compile_program`. No code change, and the line count is unchanged, so `__LINE__` values do not move. No build file changed.

### For jeff (decision; not acted on)
The ruling's gate (`hiprtcVersion` below 10.4) cannot be built: `hiprtcVersion` reports 9.0 on every SDK measured. The choices:
- (a) as pushed: keep the option for every compiler until a ROCm release with the fix ships and its HIP version is known; then gate on HIP runtime version > that of the last affected release (for example HIP >= 7.19 if ROCm 10.4 ships as 7.19), verified with `test_bvh_query_runtime_kind` on that release.
- (b) gate now on the HIP runtime version at patch granularity (`hipRuntimeGetVersion() >= 71826456`): correct for every nightly measured above, but it relies on the HIP build stamp, which is not tied to the compiler.
- (c) gate on the ROCm version Warp records at build time (the rocm marker, >= 10.4): every 10.4 nightly carries the fix and the ROCm Python packages enforce that the runtime matches the build's ROCm, but a build against a system ROCm can run with other libraries, and this needs a new parameter from Python to `wp_hip_compile_program`.
Recommendation: (a). The deferral `rocm-llvm-dfa-jump-threading-miscompile` is closable as fixed upstream (2edd62c274ea, in ROCm nightlies from 10.3.0a20261117); a person's call.

### Stage and what is next
Stage `porting`, lock released. Next: the coordinator's nvcc check at `e2000a04` (comment only), then Phase 5 on Windows gfx1151 as planned. The comment-only delta does not change compiled output.

### Ruling: DFA workaround stays on for every compiler (jeff, 2026-12-15)
After the gate round (fork e2000a04, comment fix only) measured that neither `hiprtcVersion` (9.0 in ROCm 10.2.0 and the 10.4 nightly) nor the HIP runtime version (7.18 spans fixed and unfixed nightlies; no released ROCm carries 2edd62c274ea) identifies a fixed compiler, jeff chose (a): keep `-enable-dfa-jump-thread=false` unconditional. Revisit when a ROCm release carrying the fix ships: gate on that release's HIP version and check with `test_bvh_query_runtime_kind`.

## CUDA compile check (mi355), e2000a04

2026-12-15, requested by jeff Daily: the fork moved from `4c51188a` (last nvcc-checked) to `e2000a04` through two comment-only commits in `warp/native/warp.cu` (`07ebc0ac`, `e2000a04`), and a real nvcc build is owed before the round goes further. Method as "CUDA compile check (mi355), 4c51188a". Not a porter round: orient run only to sync (it offered `porter`, not taken), no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `e2000a04` builds with nvcc. Against `4c51188a`, 26 of 28 preprocessed units are identical and `warp.cu`'s two differ only by `__LINE__` values (`+5` after the comment); all 13 objects agree in size and symbols. Nothing here for the next round.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL set to `DISABLED`, local `release-1.17` and `release/1.17.0.amd0` (`e2000a04`, the tip) fetched, detached at `e2000a04c17b831f19e27dfccf1425f1e20328f5`, `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `git log 4c51188a..e2000a04`: `07ebc0ac` and `e2000a04` only. `git diff --stat 4c51188a e2000a04`: `warp/native/warp.cu` +7/-2, one hunk at line 5250 inside `wp_hip_compile_program` (the 2-line DFA comment becomes 7 lines; net +5), no code line and no build file changed. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 49 s. `warp.so` 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes, the same as at `4c51188a`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else. Host `.cpp` units compile with `-Werror`.

### 2. Preprocessed units (`cuda_pp.sh`)
warp-1.14's `cuda_pp.sh` and `pp_cmp.sh` (as in the `4c51188a` check), sm_90, no libmathdx, run on `4c51188a` and `e2000a04` from this clone. Both: all 14 `.cu` files preprocess (28 units) and 13 objects compile.

- `pp_cmp.sh pp_4c51188a pp_e2000a04`: **26 IDENTICAL**, **2 LINE-ONLY** (`warp.cpp1.i`, `warp.cpp4.i`), **0 DIFF**.
- `warp`: in both units every `"tree/warp/native/warp.cu", N` with N >= 5252 shifted by +5 in the `4c51188a` copy is identical to `e2000a04`'s: `python3 -I shift_check.py pp_4c51188a/warp.cpp4.i 5252 5 | diff - <(sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g' pp_e2000a04/warp.cpp4.i)` empty, and the same for `warp.cpp1.i` (35 changed lines in each unit before the shift; the last value below the comment is 5172 and the first above it 5579, so no value falls inside the edited lines). Neither the old nor the new comment text, nor the `-enable-dfa-jump-thread` option, appears in any CUDA unit (`WP_ENABLE_HIP` code).
- Objects: all 13 have the same size at both revisions (`warp.o` 766,480 B, `sort.o` 5,591,752 B, as at `4c51188a`). `nm -S --defined-only`, sorted, identical for all 13 after masking nvcc's per-unit anonymous-namespace hashes (`sed -E 's/__N__[0-9a-f]{8}_/__N__H_/g; s/_cu_[0-9a-f]{8}(_[0-9]+)?/_cu_H/g'`; this also covers the `_cu_<hash>` form without a trailing number, which appears in every unit using `cuda::std`).
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

### What this covers
All native-file changes through `e2000a04` are nvcc-checked. Unchanged from the `4c51188a` check: the V100 tile tests for `2df21085`'s NVRTC-instantiated shuffle templates are recorded separately ("CUDA GPU check of the fork at 4c51188a"); the comment-only delta does not affect them.

## Porting session 7 (windows-gfx1151)

2026-12-16, Windows laptop (Radeon 8060S APU, gfx1151, 20 CUs, 105 GiB reported device memory shared with system RAM, Windows 11), porter, requested by jeff Daily: Phase 5. (The request named this "Porting session 6"; that heading already belongs to the 2026-12-15 linux-gfx942 round, hence 7.) Lock taken with `set-state warp-1.17 windows-gfx1151 porting`. Head `e2000a04`; no fork change this session, so no push and no `advance-head`. Python 3.12.10, ROCm 10.2.0 Windows wheels (HIP 7.17.26434). Everything under `agent_space/w117/` (TEMP/TMP, pip cache, packman root, kernel caches, build venv `bvenv` = `rocm[devel]==10.2.0` + numpy + build + psutil, test venv `tv`, logs, scripts `env.sh`, `build.sh`, `build_novs.sh`, `run_src.sh`, `runfiles.sh`, `heldrun.sh`, `cppex.sh`, `run/mkca.py`, `run/pmpull.py`, `run/tls.py`; not committed). warp-1.16's `agent_space/warp-win/` (devel venv, packman cache, CA bundle) no longer exists, so both venvs were made fresh. TdrDelay and TdrDdiDelay 0x3c; Display event 4101 count 0 at the start and after every run, including both hangs below; no TDR, no reboot.

**Verdict: Phase 5 is not complete.** The build, the strict link, the vswhere path, the banner, the PE TLS test, the Phase 5 source-build files and the development wheel all pass. The suite from the wheel stopped at file 60 of 194 on a hang in `test_apic.py`. The hang reproduced once (file run, `-m 2`) and did not reproduce alone. Both hangs happened while other sessions' GPU test runs were sharing this GPU, so GPU work stopped there, as the laptop rules require. Not run: suite files 61-194, the held tests (`test_large.py`, `test_examples.py`, `test_fill_large_cuda_0`, the four `test_copy_large_stride_*`) and the C++ examples.

### 1. Build from the documented command
- Environment issue, not the port (plan risk A.9): the first `python build_lib.py --hip-arch gfx1151 -j 8` compiled and linked warp.dll and then failed with "Failed to fetch the prebuilt Clang/LLVM SDK from GitHub Releases". Run by hand, packman's pull showed `SSLCertVerificationError ... unable to get local issuer certificate` for `github.com/NVIDIA/warp/releases/download/llvm-sdk-22.1.8-warp.1/...windows-x86_64-vs142-static-mt-warp.1.tar.xz`. The laptop was on the corporate network, whose TLS inspection packman's Python does not trust. Fix, environment only: a CA bundle built from the Windows ROOT and CA certificate stores plus certifi (`run/mkca.py`, 95 entries) through `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE`. packman's `pull` then fetched and checksum-verified `clang+llvm-warp 22.1.8-windows-x86_64-vs142-static-mt-warp.1` in 4.7 s. No build file changed, and no `--llvm-path` was needed.
- `python build_lib.py --hip-arch gfx1151 -j 8` with the build venv first on PATH, ROCm from `rocm-sdk path --root` (auto-detected), under `utils/timeit.sh warp-1.17 compile`: **"Warp build succeeded"**, twice:
  - (a) from this shell, which inherits a VS 2022 BuildTools developer environment (MSVC 14.44.35207, not registered with vswhere): `find_host_compiler` reports "Visual Studio environment already configured", 152 s.
  - (b) `build_novs.sh`, with every VC/VS/Windows SDK variable and Visual Studio PATH entry removed, so the 1.17 code path runs (plan A.8): `vswhere -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath` returned `C:\Program Files\Microsoft Visual Studio\18\Community`, and the environment script configured MSVC 14.50.35717 (that installation's default toolset), 123 s. This is the build everything below tested.
- Build (b): host sources are compiled by the SDK's `clang-cl.exe`, device code by its clang (`--offload-arch=gfx1151`), and the link by MSVC 14.50 `link.exe`. 50 warning lines, the known kinds (`cudaGetLastError` nodiscard, CRT deprecations). warp.dll 9,260,544 bytes (sha256 `30c33ac3c009a8dcb7f02be2c92efa7e9a5c90b812b0843fad71d69ad903084c`); warp-clang.dll 61,085,696 bytes. `warp.dll.rocm` holds the devel root and `10.2.0`.
- Strict link: no `/FORCE` in either link line. The warp.dll inputs are `amdhip64.lib hiprtc.lib` plus `clang_rt.builtins-x86_64.lib`, and `ntdll.lib` appears only on the warp-clang.dll link. `dumpbin /dependents` (14.50): warp.dll -> `amdhip64_7.dll`, `hiprtc0717.dll`, `KERNEL32.dll`; warp-clang.dll -> `ntdll.dll`, `ADVAPI32.dll`, `ole32.dll`, `SHELL32.dll`, `KERNEL32.dll`.
- Load check from the source tree (`run/loadcheck.py`): banner **`Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`**, `cuda:0` "AMD Radeon(TM) 8060S Graphics" (105 GiB, gfx1151, mempool enabled). The kernel cache path has the long-path prefix (`\\?\D:\...\1.17.0+rocm10.2.amd0`). `hiprtc0717.dll`, `amd_comgr.dll` and `amdhip64_7.dll` load from the venv's `_rocm_sdk_core\bin`. The kernel result is correct, the allocation cache is on, and the release threshold is total memory.
- Integrity: `git -C projects/warp-1.17/src status --porcelain --untracked-files=no` was empty after both builds, the wheel and the tests.

### 2. Phase 5 items from the source build (`run_src.sh`: `python -m warp.tests -s autodetect -p <file> -m 2`, fresh cache, cwd outside the tree, 09:00-09:02, no other GPU process running)
| file | result |
|---|---|
| test_core_library_binary | Ran 4, OK (skipped=1, "ELF TLS segments only apply on Linux"); `test_windows_core_library_tls_allocation_size` and `test_pe_tls_allocation_size_includes_zero_fill` ok. PE TLS measured with the test's own parser (`run/tls.py`): warp.dll **384 bytes**, warp-clang.dll 353 (limit 64 KiB) |
| test_kernel_cache | Ran 18, OK |
| geometry/test_volume_write | Ran 22, OK |
| test_graph | Ran 46, OK (skipped=7) |
| test_apic | **Ran 134, OK (skipped=7), 24 s** |
| cuda/test_hip_alloc_cache | Ran 13, OK (skipped=3: integrated-GPU OOM, opt-in OOM recovery, two-device peer); `test_sort_side_alloc_during_unregistered_capture` ok |
| cuda/test_kernel_attributes | Ran 21, OK (skipped=1, clusters) |
| test_external_build | Ran 21, OK |
| test_launch | Ran 41, OK |
| test_utils, `WARP_ENABLE_HIP_ALLOC_CACHE=0` | Ran 94, OK (skipped=3: 2 conditional graph nodes, 1 pause/resume); 0 `Warp CUDA error` (Phase 2's synchronous side allocation on Windows, cache off) |
| cuda/test_hip_alloc_cache, cache off | Ran 13, OK (skipped=11, the cache-only tests) |

Long-path probe (`run/longpath.py`, 238-character base): cache dir 263 characters with the prefix; one kernel compiled, loaded and run correctly on `cpu` and `cuda:0`; 6 cache files, the longest 313 characters. As in 1.16, this host has `LongPathsEnabled` = 1, so the probe cannot isolate the prefix from the system setting.

### 3. Windows development wheel
- `python -m build --wheel -C--build-option=-Pwindows-x86_64 --outdir agent_space/w117/dist` from the build venv: **`warp_lang-1.17.0+rocm10.2.amd0-py3-none-win_amd64.whl`, 34,608,787 bytes, sha256 `8e27cbce34b92b5aa86d9bbe2408a39b70039cfccd8136d2dabf95039eae1967`**. This is a gfx1151-only development wheel from the documented build, not a release asset (Phase 6 builds those).
- Contents: 596 members. `warp/bin/` holds warp.dll (sha256 equal to the build's), warp-clang.dll (`e376220a942d6a59be2396d8d5d6d3a0da727cdbd07b20bb617b48a93c32ff61`) and `warp.dll.rocm` = `'\n10.2.0\n'`. METADATA: `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`, `Requires-Dist: numpy`, License Apache-2.0, LICENSE.md plus 15 `licenses/` files (1.17 adds `llvm-LICENSE.txt`; no cuda or libmathdx notice), no libmathdx/nvJitLink/nvrtc/cudart binary.
- Fresh test venv `tv` (Python 3.12.10): `torch[device-gfx1151]==2.15.0+rocm10.2.0` (pulls rocm and rocm-sdk-core 10.2.0), usd-core 26.11, psutil 7.2.2, pillow 13.0.0, then the wheel (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), numpy 2.5.5. From outside the tree, with no PYTHONPATH, `wp.__version__` = `wp.config.version` = `importlib.metadata.version("warp-lang")` = **`1.17.0+rocm10.2.amd0`**. The installed warp.dll sha256 equals the wheel member, the HIP DLLs load from `tv\Lib\site-packages\_rocm_sdk_core\bin`, and the banner and kernel are as above.

### 4. Suite from the wheel: stopped at file 60
Test modules new or changed since 1.16 (`git diff v1.16.1-amd0 e2000a04 -- warp/tests`, 69 files) were scanned for loops, large sizes, atomics and threads before the run. Nothing was held out beyond 1.16's list. The 2**31 extents in `test_template_launch_bounds.py` and `test_jax.py` use `record_cmd=True` or expect the launch to be refused, so they never dispatch. `test_tile_composite_row`'s 2000-iteration delay loop runs in one 64-thread block. The other loops repeat 2 to 20 small launches, and `test_linear_solvers`' `4_194_304` is an expected offset, not an allocation size. `test_module_parallel_load` uses 4 threads on CPU kernels.

`runfiles.sh` (1.16's: one file per process, `-p <file> -m 2`, `timeout 900`, fresh cache per file, `ulimit -c 0`, stop on timeout, TDR or driver error; `test_fill_large` and `test_copy_large_stride_*` excluded by `-k`, `test_large.py` and `test_examples.py` held), 194 files listed (`git ls-files warp/tests | grep '/test_[^/]*\.py$'`, 196, minus the two held), started 09:03:30.
- **Files 1-59: every one rc=0 and OK; 3966 tests, 100 skipped, 0 failures, 0 errors, 0 `Warp CUDA error` lines.** Notables: test_async 2373 OK (255 s), test_texture 141 OK (1 skipped), test_kernel_attributes 21 OK (1), test_hash_grid 47 OK, test_module_aot 29 OK (3). Slowest: test_fem_examples 657 s, test_fem_shape 440 s, test_fem_fp64 284 s, test_mat_basics 262 s.
- Skips by reason, files 1-59 (some reasons are spelled two ways): 26 no suitable devices; 19 + 5 conditional graph nodes; 10 "JAX version too old"; 7 two CUDA devices; 6 + 1 + 1 mempool access; 5 + 1 managed memory; 3 + 1 peer access; 3 multi-GPU; 3 IPC; 2 CPU memory access; 2 "NVRTC bug on Windows"; 2 + 1 NVRTC; 2 CUDA graph pause/resume; 1 each rmm, integrated-GPU OOM, opt-in OOM recovery, Windows stdout capture, two-device mempool, HIP stream priority, clusters, "Compiling for an AMD GPU requires the target device".
- **File 60, `test_apic.py`: timeout (rc=124, 901 s), run stopped.** The worker hung in `test_save_load_padded_bsr_transpose_cuda_rebuild_cuda_0` (a padded `bsr_set_transpose` captured with `apic=True`, `capture_save`, `capture_load`, two `capture_launch` + `synchronize_device`). The worker process spent about 3 cores of CPU time for 13 minutes with flat memory (about 322 MB), which looks like a host spin on a GPU wait. No TDR event, no `Warp CUDA error`, no driver error. The runner then reported all 134 as errors ("process pool broken").

Concurrent GPU use on the laptop, not from this session and left untouched: a CuPy pytest (`D:\Develop\cupy-wintest\venv312n`, `test_ndarray_elementwise_op.py`, `test_polynomial.py`) from 09:53:43 to about 10:21:50, so it ran through the first hang (test_apic started 10:02:56). Then spconv pytests (`agent_space/spconv_port_venv`, from 10:19:47 and 10:23:51) and a TheRock torch pytest (`D:\Develop\agent_space\therock10723\venv215`, from 10:26:52).

Bounded triage after the stop, each from the installed wheel with a fresh cache:
- the hung test alone (`-p test_apic.py -m 1 -k test_save_load_padded_bsr_transpose_cuda_rebuild_cuda_0`, timeout 300, 10:22, the first spconv run active): **Ran 1, OK, 3.4 s**;
- the whole file as the suite runs it (`-p test_apic.py -m 2`, timeout 300, 10:22:30, the spconv runs active): **hung again at the same test**, rc=124 at 301 s, no TDR.

What is known: the same warp.dll passed the whole file (134 OK, 24 s) from source at 09:00 on an idle GPU. It hangs at the same test when the file runs with `-m 2` while another process uses the GPU, and passes alone. What is not known: whether another GPU process is required for the hang, or whether a worker that ran earlier test_apic cases hangs there on an idle GPU too. Next step: on an idle laptop (no other GPU job), run `-p test_apic.py -m 2` from the wheel once. If it passes, the hang needs a second GPU process (then reproduce once with one known light GPU load beside it, and look at the graph relaunch path: rocm-systems#16265 synchronization on Windows, the no-free-node rule). If it hangs, bisect the worker's preceding cases. Then restart the suite at file 60 (`START=60 bash runfiles.sh`), and run the held tests and the C++ examples.

### 5. Surface
Moved to `covered` with the evidence above: `build_path:build_lib-hip-windows` (both MSVC routes, the vswhere path, strict link, banner) and `test:core-library-binary` (Windows PE TLS here plus gfx942's Linux run in session 3). Everything else stays `owed`: the C++ example ids, `library:glad`, `test:apic_visualization_*_smoke` and `feature:cmake-build-hip` (C++ examples not run); `feature:launch-extent-validation` (`test_large.py` not run on the APU); `feature:apic` (the hang above); `test:examples`, `platform:windows`, `packaging:wheel-windows` and `packaging:windows-per-rocm-build` (suite, held tests and Phase 6). `surface.py check warp-1.17`: fully accounted for.

### Fixes and content gates
No source or build change, and no native or build file touched, so the nvcc check at `e2000a04` still stands. `jargon.py --port warp-1.17`: clean.

### Stage and what is next (session 7)
Stage stays `porting`, lock released (`port-lock warp-1.17 --release`). Phase 5 blocks on the test_apic hang above and on an idle laptop to continue. For jeff: the laptop needs a window with no other session's GPU job for the rest of Phase 5 (the idle-GPU `test_apic` run, the remaining 135 suite files, about 1.5 to 2 h, then the held tests and the C++ examples). Every scheduling decision on this host is a person's.

### Continuation (2026-12-16, 12:05-14:40): GPU exclusive, a Windows fix, Phase 5 complete
jeff arranged exclusive use of the GPU (the coordinator relayed it); only a non-GPU PR watcher ran. Lock retaken with `set-state warp-1.17 windows-gfx1151 porting`. A guard (`agent_space/w117/foreign.sh`) ran before every suite file and every held test. It lists other sessions' Python or ctest processes whose command line looks like a GPU or test workload. Its first version also stopped on a `gh_guard.py` shim call (a GitHub API query, no GPU), so it now ignores `pr_watch2`, `gh_guard` and `moatlib`. It found no real GPU job for the rest of the session.

**1. `test_apic.py` on an idle GPU** (`-p test_apic.py -m 2` from the `e2000a04` wheel): Ran 134, OK (skipped=7), 24 s. The morning's test_apic hangs happened only while other sessions' GPU jobs ran; the root cause turned out to be the same as item 2, and test_apic passes in every run at `17dcc9e6`.

**2. Suite from file 60 at `e2000a04`:** files 60-140 rc=0 and OK. Then **`test_sparse.py` (file 141) hung on the idle GPU** in `test_bsr_compress_trailing_capacity_capturability_cuda_0` (a new 1.17 test). It hit the 900 s limit, with no TDR and the worker spinning on the host. Characterized within about 20 minutes, each run from the installed wheel with a 60 or 120 s limit:
- The test alone (`-k`) also hangs (rc=124 at 121 s), so it is deterministic and does not need a second GPU process.
- Probe `agent_space/w117/run/sparse_probe.py` (the test's steps with timestamps):
  - Either subtest alone (`inplace` False or True) passes.
  - Both in one process: the second hangs in `wp.capture_launch` right after "captured", and still hangs with `WARP_ENABLE_HIP_ALLOC_CACHE=0`.
  - Variants that pass: delete the first graph before the second capture (`del` + `gc.collect()`); keep the first graph alive; `wp.synchronize_device()` between the end of the second capture and its launch; a raw `hipDeviceSynchronize()` (ctypes on `amdhip64_7.dll`) at the same point.
- Cause, from the code: the test's `with wp.ScopedCapture(...) as capture` rebinds `capture` after the second capture has begun, so the first graph is released during it. `wp_cuda_graph_exec_destroy`/`wp_cuda_graph_destroy` defer that, and frees requested during a capture are deferred too. At the end of the capture, `run_deferred_actions()` destroys the old exec and graph and frees graph allocations with `cudaFreeAsync(ptr, NULL)`. On Windows the launch of the new graph, which the port's `wp_hip_graph_launch` follows with `hipStreamSynchronize`, then never completes while that work is pending. Linux passes the same test (gfx942, gfx950, gfx1100, gfx1201 sessions).
- **Fix, commit `17dcc9e6` "[ROCm] Wait for deferred work after a graph capture on Windows"** (pushed, `e2000a04..17dcc9e6`, `advance-head`): in `wp_cuda_graph_end_capture`, under `#if WP_ENABLE_HIP && defined(_WIN32)`, `if (run_deferred_actions() > 0) check_cu(cuCtxSynchronize_f());`. This mirrors `wp_cuda_context_synchronize`, which already synchronizes again when deferred actions ran. Other platforms keep the plain call. The cost is one synchronization only at the end of a capture that deferred a free or a graph destruction. The probe passes with no sync in the script; from the source build, test_sparse 62 OK, test_apic 134 OK (7), test_graph 46 OK (7), test_hip_alloc_cache 13 OK (3). `clang-format --dry-run` (22.1.5) clean; `jargon.py --port warp-1.17` clean; `prose.py` on the body clean; signed off like the branch's other commits.
- **Native and build files touched (for the coordinator's nvcc check at `17dcc9e6`):** `warp/native/warp.cu` only, inside `wp_cuda_graph_end_capture`. The new code is under `WP_ENABLE_HIP && _WIN32`. The CUDA preprocessed units should differ from `e2000a04` only in `__LINE__` values after line 4224 (+7 lines), and Linux HIP builds compile the same code as before.
- ROCm defect registered for a person's ruling: deferral `hip-windows-graph-launch-hang-after-deferred-graph-destroy` (`rocm-bug-report`, clr; needs a Warp-free reproducer before filing).

**3. Rebuild and new wheel at `17dcc9e6`** (`build_novs.sh`, vswhere path, VS 18 / MSVC 14.50.35717): "Warp build succeeded", 50 warning lines, no `/FORCE`. warp.dll sha256 `54dfda7a1106613a82e4d09ff01450a945533ccce6e8270aa3e7c29da76f9305`. **Development wheel `warp_lang-1.17.0+rocm10.2.amd0-py3-none-win_amd64.whl`, 34,608,873 bytes, sha256 `00d4b1d4ae5e535df25f9c0c87a296af9736c52c062a318ac77aaac76b494ec9`** (gfx1151 only, not a release asset; supersedes the `e2000a04` wheel above). The fresh venv `tv` (the `e2000a04` one kept as `tv_e2000a04`) has the same packages as before. `wp.__version__` = `wp.config.version` = METADATA = `1.17.0+rocm10.2.amd0`, the installed warp.dll is identical to the build, the HIP DLLs load from the venv, and the banner reads `ROCm 10.2, HIP runtime 7.17`. Integrity: `git status --porcelain --untracked-files=no` empty after the build, the wheel, the suite and the examples.

**4. Full suite from the `17dcc9e6` wheel, all 194 files** (`runfiles.sh` as before plus the guard), 13:05-14:18 (about 73 min): **194 files, every one rc=0 and OK; 8728 tests, 168 skipped, 0 failures, 0 errors.** Display 4101 count 0 throughout. The 12 `Warp CUDA error` lines are all provoked on purpose by passing tests (the same set as 1.16): 7 x 906 (legacy-stream capture refusals), 3 x 719 and 2 x `1: invalid argument` (in test_launch, test_streams and test_tape). No traceback, `hipError`, `HSA_STATUS` or memory access fault in any log. Notables: test_apic 134 OK (7), test_sparse 62 OK, test_async 2373 OK, test_texture 141 OK (1), test_utils 94 OK (3), test_hip_alloc_cache 13 OK (3), test_unified_memory 35 OK (14), test_torch 45 OK, test_kernel_attributes 21 OK (1), test_cuda_max_registers 6 OK, test_cuda_smem_spilling 8 OK, test_external_build 21 OK, test_launch 41 OK, test_template_launch_bounds 59 OK, test_module_parallel_load 11 OK (1), test_linear_solvers 53 OK (2), test_tile_composite_row 32 OK, test_tile_low_precision_stack 1 OK, test_tile_shared_memory 40 OK (1), test_core_library_binary 4 OK (1), test_version 11 OK, test_cuda_profiler 8 OK (1). Slowest: test_fem_examples 477 s, test_fem_shape 268 s, test_tile_matmul 218 s, test_fem_fp64 202 s, test_fem_multi_env 196 s.
- Skips by reason (168): 27 no suitable devices; 21 + 5 + 2 + 1 conditional graph nodes; 11 Windows stdout capture; 10 "JAX version too old"; 8 + 1 + 1 MathDx; 7 two CUDA devices; 6 + 1 + 1 + 1 + 1 mempool access; 5 ml_dtypes; 5 + 1 managed memory; 5 tile OOB (upstream's Windows guard) + 2 intentional host abort or trap on Windows; 5 Matplotlib; 3 sanitizer build; 3 + 1 + 1 peer access; 3 multi-GPU; 3 IPC; 2 + 1 + 1 shared memory above 64 KiB ("Needs 66688/66816/67584 bytes ..., device has 65536"); 2 CPU memory access; 2 + 2 + 1 NVRTC; 2 + 1 graph pause/resume; 3 CPU-only paths; 1 each rmm, integrated-GPU OOM, opt-in OOM recovery, flaky memory measurement, CPU-only build, `Requires CUDA`, two AMD GPUs, HIP stream priority, clusters, ELF TLS on Linux only, "Compiling for an AMD GPU requires the target device".

**5. Held tests**, each alone from the installed wheel (`heldrun.sh` plus the guard; timeout 300, 2400 for the examples): the four `test_copy_large_stride_*` OK (3-9 s), `test_fill_large_cuda_0` OK (7 s), **all 22 `test_large.py` tests OK** (`test_large_arrays_cpu` 56 s, `test_large_launch_very_large_kernel_cuda_0` 9 s, `test_large_arrays_cuda_0` 7 s, the lean 3-D cases 3 s each), **`test_examples.py` Ran 48, OK** (270 s). `test_large.py` is unchanged since 1.16, and `test_examples.py` gained 7 lines.

**6. C++ examples with HIP** (`cppex.sh`, 1.16's recipe, under `utils/timeit.sh warp-1.17 test`): the first attempt stopped at the `glad-generate` step with `ModuleNotFoundError: No module named 'jinja2'`. CMake had found the system Python 3.14, which lacks jinja2: environment, not the port. Passing `-DPython_EXECUTABLE=<tv python>` (3.12.10, which has jinja2) fixed it. Kernels were generated with the installed wheel (`compile_kernel.py` in 00 and 01, `capture_wave.py` in 02 and 03), then `cmake -G Ninja -DWARP_USE_HIP=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151` with the SDK's clang: **27 of 27 targets**, the known nodiscard warnings; `ctest`: **100% tests passed, 0 failed out of 4** (cubin_launch_test 0.26 s, source_include_test 0.26 s, apic_visualization_smoke 0.27 s, apic_visualization_cpu_smoke 0.17 s). The examples' `generated/` directories are untracked output.

**Surface:** moved to `covered` with this evidence: the 7 C++ example ids (`example:00_cubin_launch`, `example:01_source_include`, `example:02_apic_visualization`, `example:03_apic_visualization_cpu`, `library:glad`, `test:apic_visualization_smoke`, `test:apic_visualization_cpu_smoke`) and `feature:launch-extent-validation` (test_large.py on the APU). With the morning's two, 17 covered, 11 scoped out and 68 owed. The 68 owed wait for the platform gate validations at the head and for Phase 6: `platform:windows`, `packaging:wheel-windows` and `packaging:windows-per-rocm-build` for the release wheel, `test:examples` and `feature:apic` for the gate validations, and `feature:cmake-build-hip` (the optional CMake build's configure-time stop, not the examples) for the review. `surface.py check warp-1.17`: fully accounted for.

**Stage:** Phase 5 is complete at `17dcc9e6`, so the stage moves to `ported` (lock released). The head moved, so every platform's earlier evidence describes `e2000a04` or older. The fix compiles only on Windows HIP, so the Linux runs are unaffected in substance, but the gates need validation at `17dcc9e6`. Next:
- the coordinator's nvcc check at `17dcc9e6`;
- per the plan's fix-round rule, the changed native file on the V100 is not needed, because the change is not compiled for CUDA;
- the gate validations at the head (Linux first, this laptop last);
- Phase 6;
- jeff: deferral `hip-windows-graph-launch-hang-after-deferred-graph-destroy` (whether to build a Warp-free reproducer and file it).

## CUDA compile check (mi355), 17dcc9e6

2026-12-16, requested by jeff Daily: the fork moved from `e2000a04` (last nvcc-checked) to `17dcc9e6`, one commit ("[ROCm] Wait for deferred work after a graph capture on Windows") that adds a `#if WP_ENABLE_HIP && defined(_WIN32)` block in `wp_cuda_graph_end_capture` in `warp/native/warp.cu`, and a real nvcc build is owed before the round goes further. Method as "CUDA compile check (mi355), e2000a04". Not a porter or reviewer round: `orient.sh` run only to sync (on `main` it stopped at the trunk guard; then `port/warp-1.17` checked out from origin and `orient.sh --read-only`, which offered `reviewer`, not taken), no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `17dcc9e6` builds with nvcc. Against `e2000a04`, 26 of 28 preprocessed units are identical and `warp.cu`'s two differ only by `__LINE__` values (`+7` from line 4225 on); the new block reaches no CUDA unit, and all 13 objects agree in size and symbols. Nothing here for the next round.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL set to `DISABLED`, local `release-1.17` and `release/1.17.0.amd0` (`17dcc9e6`, the tip) fetched, detached at `17dcc9e627b46ee58c8f274f2d568735f400a538`, `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `git log e2000a04..17dcc9e6`: `17dcc9e6` only. `git diff --stat e2000a04 17dcc9e6`: `warp/native/warp.cu` +7, one hunk at line 4221: the existing `run_deferred_actions();` (old line 4224) is wrapped as `#if WP_ENABLE_HIP && defined(_WIN32)` / comment / `if (run_deferred_actions() > 0) check_cu(cuCtxSynchronize_f());` / `#else` / `run_deferred_actions();` / `#endif`. No build file changed. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile`:
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 40 s. `warp.so` 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes, the same as at `e2000a04`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else. Host `.cpp` units compile with `-Werror`.

### 2. Preprocessed units (`cuda_pp.sh`)
warp-1.14's `cuda_pp.sh` and `pp_cmp.sh` and the `shift_check.py` of the `4c51188a` check, verbatim, sm_90, no libmathdx, run on `e2000a04` and `17dcc9e6` from this clone. Both: all 14 `.cu` files preprocess (28 units) and 13 objects compile.

- `pp_cmp.sh pp_e2000a04 pp_17dcc9e6`: **26 IDENTICAL**, **2 LINE-ONLY** (`warp.cpp1.i`, `warp.cpp4.i`), **0 DIFF**. No unit other than `warp.cu`'s changes.
- `warp`: in both units every `"tree/warp/native/warp.cu", N` with N >= 4225 shifted by +7 in the `e2000a04` copy is identical to `17dcc9e6`'s: `python3 -I shift_check.py pp_e2000a04/warp.cpp4.i 4225 7 | diff - <(sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g' pp_17dcc9e6/warp.cpp4.i)` empty, and the same for `warp.cpp1.i` (99 changed lines in each unit before the shift; the last value below the block is 4219, the `cudaStreamEndCapture` check in the same function, unchanged, and the first above it 4235 in the `e2000a04` copy). `wp_cuda_graph_end_capture` in `17dcc9e6`'s `warp.cpp4.i` keeps upstream's `if (g_captures.empty()) { run_deferred_actions(); }`; `run_deferred_actions() > 0` appears in no unit at either revision.
- Objects: all 13 have the same size at both revisions (`warp.o` 766,480 B, `sort.o` 5,591,752 B, as at `e2000a04`). `nm -S --defined-only`, sorted, identical for all 13 after masking nvcc's per-unit anonymous-namespace hashes (`sed -E 's/__N__[0-9a-f]{8}_/__N__H_/g; s/_cu_[0-9a-f]{8}(_[0-9]+)?/_cu_H/g'`).
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

### What this covers
All native-file changes through `17dcc9e6` are nvcc-checked. The new block is `WP_ENABLE_HIP`-only, so the V100 results recorded in "CUDA GPU check of the fork at 4c51188a" are unaffected.

## Lesson for cuda-to-rocm: on Windows, a graph launch can hang after graph teardown that ran between the end of its capture and its first launch
For `windows.md` (HIP graphs on Windows). Seen in one library (Warp) on ROCm 10.2's Windows runtime and not yet reduced to a reproducer without it. The sequence: a graph exec and graph are destroyed (and graph allocations freed with `hipFreeAsync`) after `hipStreamEndCapture` of a new graph and before that new graph's first launch; the launch then never completes, with the host spinning and no TDR. Warp reaches it because it defers destruction and frees requested during a capture and runs them when the capture ends, so a `with capture(...) as g` loop that rebinds `g` releases the old graph mid-capture. Destroying the old graph before the new capture begins, or keeping it alive, does not hang, and the same sequence completes on Linux. A device synchronize between that teardown and the launch avoids it. Synchronize every device whose teardown ran (deferred work can belong to other devices than the capture's), and only when teardown actually ran, so captures without it pay nothing. Evidence: warp-1.17 notes, Porting session 7 (windows-gfx1151), continuation, and Porting session 8.

## Review 2026-12-16 (linux-gfx942, reviewer)

Requested by jeff Daily. Fleet job `mi300-20261216-143746-warp117-review-prompt`, one MI300X (`HIP_VISIBLE_DEVICES=3`, dispatcher pin kept). Lock taken with `set-state warp-1.17 linux-gfx942 reviewing`. Scope: the 1.17 delta `0f5d5d00..17dcc9e6` (15 commits, 18 files, +237/-35) and the carry merge's resolutions (`git show --remerge-diff 0f5d5d00`, 9 files). Fork clone `projects/warp-1.17/src` at `17dcc9e6`, built for gfx942 with ROCm 10.2.0 (`python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 56 --no-rocm-rpath` -> "Warp build succeeded"); integrity clean. Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH`.

**Verdict: changes requested.** Two fork findings (one comment that is wrong, one Windows synchronization whose scope is narrower than the work it waits for) and two lesson findings that must be fixed before promotion.

### Fork findings

1. **`warp/native/sort.cu:179-180` (`64af4d11`): the comment is false next to the code it sits in.** It says "HIP refuses stream-ordered allocations on every stream while a blocking stream is captured". Three lines above, the `use_graph_allocs` branch makes exactly such an allocation (`wp_alloc_device_async(..., stream, ...)` on the capturing stream) and HIP accepts it. Checked on this GPU (`agent_space/probes/capalloc.py`): Warp's capture stream has `hipStreamGetFlags` 0 (blocking), and `wp.zeros` inside `wp.ScopedCapture` on a mempool device allocates, captures and launches correctly. The deferral `hip-mallocasync-refused-during-blocking-stream-capture` states the defect correctly: "hipMallocAsync on any other, uncaptured stream". Fix: reword to "on any stream outside the capture" (or "on another, uncaptured stream"). `warp/_src/deterministic.py:98-99` carries the same sentence from the 1.15 line; correct it in the same commit so the two stay identical. Comment-only; the code change is right (both cache settings now take the synchronous branch, and the side buffer is freed non-async at graph destruction).

2. **`warp/native/warp.cu:4224-4231` (`17dcc9e6`): the Windows synchronize waits on one device, while the deferred work it waits for can belong to every device.** `run_deferred_actions()` is called with no context, so `free_deferred_allocs`, `destroy_deferred_graphs` and `process_deferred_graph_destroy_callbacks` act on the items of every context, each under its own `ContextGuard` (`warp.cu:897-1040`). `cuCtxSynchronize_f()` on HIP is `hipDeviceSynchronize()` (`cuda_util.cpp:208`), which waits only for the current device, the capture's context restored by the guard at `warp.cu:4095`. With two GPUs on Windows, a capture on `cuda:0` that ends while a graph or graph allocation of `cuda:1` is pending tears that down on `cuda:1` and waits only on `cuda:0`. By the fix's own diagnosis, the next graph launch on `cuda:1` can then hang. (Source-verified. The hang itself was not reproduced: the Windows fleet host has one GPU.) Fix: synchronize each context that had deferred work. For example, collect the distinct `context` values from the four deferred lists before `run_deferred_actions()`, then `ContextGuard` plus `cuCtxSynchronize_f()` for each, or move this into a Windows-only helper next to `run_deferred_actions`. Reword the comment and the next commit's message to match. As written, the comment says "the frees and graph destructions deferred during this capture". The count also includes graph-destroy callbacks queued at any earlier time (`on_graph_destroy`) and other contexts' items, so "the deferred work this call ran" is accurate. Placement is otherwise right. This is the only call site that runs deferred work without a following synchronize: `wp_cuda_context_synchronize` (`warp.cu:3430`) already synchronizes, and external captures return before it (`warp.cu:4211`), as upstream. The guard keeps Linux and CUDA unchanged, as the mi355 `cuda_pp.sh` check showed.

### Lesson findings (before promotion)

3. **"Lesson for cuda-to-rocm: bisect a HIP miscompile through hipRTC" (porting session 4) blames the wrong pass.** Its last sentence says ROCm 10.2's DFA jump threading "miscompiled a loop over a switch". The root-cause job (section "DFA miscompile root cause") showed that DFA jump threading is correct: it creates a two-entry loop, and the AMDGPU FixIrreducible step miscompiles that loop (llvm/llvm-project#232399, fixed by 2edd62c274ea). The lesson's own method produced the wrong attribution, because `-opt-bisect-limit` names the first pass whose output changes the result, which can be a trigger rather than the defect. Rewrite the last sentence with the real cause and add the caveat: confirm the named pass's output is wrong (for example, run its IR on the host, as the root-cause job did, or bisect the backend steps after it) before reporting it as the defect.

4. **"Lesson for cuda-to-rocm: on Windows, synchronize before launching a graph ..." generalizes beyond the evidence.** It says that a program that destroys a graph exec and graph (or frees graph allocations with `hipFreeAsync`) and then launches another graph can hang. The porter's own probe contradicts that broad form: destroying the first graph before the second capture (`del` + `gc.collect()`) passes. What was observed is narrower: teardown that runs after `hipStreamEndCapture` and before the first launch of the graph just captured. No Warp-free reproducer exists yet (deferral `hip-windows-graph-launch-hang-after-deferred-graph-destroy`). Restate it as that sequence, say it was seen in one library on ROCm 10.2 Windows and not yet reduced, and keep finding 2's per-device point in the advice ("synchronize every device whose teardown ran").

### Checks run (no finding)

- Carry merge `0f5d5d00`: the nine conflict resolutions (`--remerge-diff`) match the plan's table and session 1's notes. `setup.py` no longer uses `platform`, and `re` is still used (`get_rocm_requirement`, `_amd_revision`). In `test_bvh.py`, the tiled queries are on `devices` as in 1.17, and the port's dense cases stay on `cuda_devices`.
- `e2000a04` comment: accurate against the root-cause notes and the session 6 measurements. **AOT exposure (new check):** DFA jump threading also runs in the hipcc AOT pipeline (`-opt-bisect-limit=-1` lists `dfa-jump-threading`), but none of the 13 AOT `.cu` units is changed by it on gfx942. With `-mllvm -enable-dfa-jump-thread=false` versus without, `--cuda-device-only -S -O3` gives ISA that differs only in the `__hip_cuid_*` symbol, so the hipRTC-only workaround leaves no AOT kernel exposed.
- `2df21085` (shared code): no other type-punned shuffle remains in the tile headers (`half`/`bfloat16` move `.u`, pointers split into words, `shape_t`/arrays per field). `T result;` needs a default-constructible `T`, as every type reaching the generic template already provides. The CUDA side is covered by the V100 run at `4c51188a`. The title correctly has no `[ROCm]`.
- `64af4d11` code path: correct, as stated in finding 1.
- CUDA path: every other native change is under `WP_ENABLE_HIP`, or is the `wp_hip_compile_program` signature in the non-HIP stub. This agrees with the five mi355 `cuda_pp.sh` checks.
- Test adaptations (`eeb0e77a`, `db8513c3`, `e6557399`): CUDA assertions unchanged, HIP variants keep each test's subject.
- Content gates: `jargon.py --port warp-1.17` clean. All 15 commit titles are 72 characters or fewer, `[ROCm]` is used exactly on the ROCm-specific ones, each body has the AI disclosure and a Test Plan, and there is no `Co-Authored-By`/noreply trailer.
- GPU, gfx942, `-s autodetect -p <file> --maxjobs 4` from the source build at `17dcc9e6`: test_bvh 33 OK; test_fabricarray 32 OK; test_sparse 62 OK; test_hip_alloc_cache 13 OK (skipped=2; its 1 error line is the expected OOM test); test_utils 94 OK (skipped=3); test_graph 46 OK (skipped=7).

### For the porter round
Findings 1 and 2 are fork commits: one comment-only commit for 1, and one code commit for 2 that needs the Windows build, `test_sparse.py`/`test_apic.py`/`test_graph.py` on gfx1151, and the mi355 `cuda_pp.sh` check. Findings 3 and 4 are edits in this file. Nothing in this review asks for a Linux GPU re-run beyond the gate validations already owed at the new head.

## Porting session 8 (windows-gfx1151): review fixes

2026-12-16, Windows laptop (gfx1151), porter, requested by jeff Daily: fix the four findings of "Review 2026-12-16 (linux-gfx942, reviewer)". Lock taken with `set-state warp-1.17 windows-gfx1151 porting` (its push first failed on PATH and was pushed by hand). Fork clone at `17dcc9e6` before the round. Same environment and scripts as session 7 (`agent_space/w117/`).

**Paused before the GPU tests.** At the start of the round the coordinator reported another session's spconv validation running on this GPU (about 1 to 1.5 h) and ruled: do the non-GPU parts, start no GPU test, and do not push the code fix until its GPU tests pass. So both fork commits below are **committed locally on `release/1.17.0.amd0` and not pushed**; `head_sha` stays `17dcc9e6` and no `advance-head` was run.

### Fork commits (local, unpushed)
- `eaa9b12b` "[ROCm] Say which streams HIP refuses stream-ordered allocations on" (finding 1, comment-only): `warp/native/sort.cu` (the HIP branch of the side allocation) and `warp/_src/deterministic.py` now read "While a blocking stream is captured, HIP refuses stream-ordered allocations on any stream outside the capture, whatever the capture mode, ...". The two comments stay word-for-word the same.
- `01543347` "[ROCm] Wait on every device with deferred teardown after a capture" (finding 2, on top of `17dcc9e6`, no amend): in `warp/native/warp.cu`, a Windows-HIP-only helper `get_deferred_action_contexts()` next to `run_deferred_actions()` returns the distinct `context` values of the four deferred lists (free, module, graph, graph-destroy callbacks; the last under `g_graph_destroy_mutex`). In `wp_cuda_graph_end_capture`, under `#if WP_ENABLE_HIP && defined(_WIN32)`, the contexts are collected before `run_deferred_actions()`, and if it ran anything each is synchronized with `ContextGuard` + `cuCtxSynchronize_f()` (the guard pattern `free_deferred_allocs` uses). The comment now says what is true: "On Windows the HIP runtime can hang the next graph launch while the graph destructions and frees run here are still pending, so wait for them on every device they belong to." The `#else` path is unchanged. Because the call is inside `if (g_captures.empty())`, every list item collected is processed by that call (the free, module and graph lists run only when no capture is active), so the set matches the work that ran. One residual window, noted for the reviewer: a graph-destroy callback that the runtime appends on its own thread between the collection and `run_deferred_actions()` is processed without its context being in the set (it would be synchronized only if it shares a device with another item); closing that would mean changing the shared deferred-action functions, which the review did not ask for.
- `clang-format` 22.1.5 on the `warp.cu` diff (`clang-format-diff -p1`): clean. `jargon.py --port warp-1.17`: clean. `prose.py` on both bodies: clean. Titles 66 characters each, both `[ROCm]`, signed off like the branch's other commits, "Authored with Claude.", Test Plan in fences.

### Build at `01543347` (no GPU test yet)
`utils/timeit.sh warp-1.17 compile -- bash agent_space/w117/build_novs.sh` (`python build_lib.py --hip-arch gfx1151 -j 8`, vswhere path, VS 18 / MSVC 14.50): **"Warp build succeeded"**, 62 lines matching "warning" (the same count as every session 7 build log), none in the new code, no `/FORCE`. warp.dll sha256 `06a7c9e4d7b7e2624b610e0fc924dfacd38f119e99b79b54cb29551dff26402c`. Integrity: `git status --porcelain --untracked-files=no` empty after the commits (the C++ examples' `generated/` directories are untracked output).

### Native files touched this round (for the coordinator's nvcc check)
- `warp/native/sort.cu`: comment lines only, inside `#if WP_ENABLE_HIP`.
- `warp/native/warp.cu`: the new helper (after `run_deferred_actions`, about line 1052) and the block in `wp_cuda_graph_end_capture` (about line 4249), both under `#if WP_ENABLE_HIP && defined(_WIN32)`. CUDA preprocessed units should differ from `17dcc9e6` only in `__LINE__` values: `warp.cu` +25 after line 1051 and +30 after the end-capture block; `sort.cu` units identical.
- Not native: `warp/_src/deterministic.py` (comment only).

### Lessons (findings 3 and 4)
- "bisect a HIP miscompile through hipRTC" (session 4): the last sentence now names FixIrreducible as the defect (llvm/llvm-project#232399, fixed by 2edd62c274ea), says DFA jump threading's output was correct and it only created the two-entry loop, and adds the caveat that `-opt-bisect-limit` names the first pass whose output changes the result, which can be a trigger, so confirm that pass's output is wrong before reporting it.
- The Windows graph lesson is retitled and narrowed to the observed sequence (teardown after `hipStreamEndCapture` and before the new graph's first launch), says it was seen only in Warp on ROCm 10.2 Windows and is not reduced, notes that destroying the old graph before the new capture does not hang, and advises synchronizing every device whose teardown ran.

### Still owed in this round (resume here when the GPU is free)
1. Laptop guard (`agent_space/w117/foreign.sh`) before each run; then from the source build at `01543347`, one file per process, fresh `WARP_CACHE_PATH`, timeout 900: `test_sparse.py` (confirm `test_bsr_compress_trailing_capacity_capturability_cuda_0` passes; it hung without the sync), `test_apic.py`, `test_graph.py`, `cuda/test_hip_alloc_cache.py` (`run_src.sh`).
2. If all pass: push `release/1.17.0.amd0` (`17dcc9e6..01543347`), `advance-head warp-1.17 01543347...`, record the counts here, stage `ported`, release the lock.
3. If anything fails: the code commit stays unpushed; record the failure and leave the stage at `porting`.

Stage stays `porting`; lock released (`port-lock warp-1.17 --release`) for the pause.

### Resumed: GPU tests, push, head (2026-12-16, 15:10-15:12)
The coordinator reported the GPU free (spconv finished). Lock retaken with `set-state warp-1.17 windows-gfx1151 porting`. `foreign.sh` showed only `fleet.py wait` processes (remote-job watchers, no GPU use). From the source build at `01543347` (`run_src.sh`: `python -m warp.tests -s autodetect -p <file> -m 2`, timeout 900, fresh `WARP_CACHE_PATH`, cwd outside the tree, `ulimit -c 0`, under `utils/timeit.sh warp-1.17 test`):

| file | result |
|---|---|
| test_sparse.py | **Ran 62, OK**, 21 s; `test_bsr_compress_trailing_capacity_capturability_cuda_0` ok (the test that hung without the sync) |
| test_apic.py | Ran 134, OK (skipped=7), 15 s |
| test_graph.py | Ran 46, OK (skipped=7), 8 s |
| test_hip_alloc_cache.py | Ran 13, OK (skipped=3), 5 s; `test_sort_side_alloc_during_unregistered_capture_cuda_0` ok |

0 `Warp CUDA error` lines, Display 4101 count 0 before and after each file. (A first attempt ran nothing: `timeit.sh` found no MOAT Python without `env.sh`, and `-p cuda/test_hip_alloc_cache.py` matches no suite, "Ran 0"; both are invocation mistakes, re-run as above.)

`pr-state`: none. Pushed `release/1.17.0.amd0` `17dcc9e6..01543347` (plain push), `advance-head warp-1.17 015433477f221ca798ea0d8608a981a6c0f31249`. Integrity: `git status --porcelain --untracked-files=no` empty.

**Stage `ported`, lock released.** Next: the coordinator's nvcc check at `01543347` (files above), then the reviewer for the delta `17dcc9e6..01543347` and the edited lessons, then the gate validations at the new head (Linux first, this laptop last).

## CUDA compile check (mi355), 01543347

2026-12-16, requested by jeff Daily: the fork moved from `17dcc9e6` (last nvcc-checked) to `01543347` through the two review-fix commits of porting session 8: `eaa9b12b` (comments only, in `warp/native/sort.cu` inside `#if WP_ENABLE_HIP`, and `warp/_src/deterministic.py`) and `01543347` (Windows-HIP-only code in `warp/native/warp.cu`: the `get_deferred_action_contexts()` helper after line 1051, +25, and the per-context synchronize in `wp_cuda_graph_end_capture`, +5). A real nvcc build is owed before the round goes further. Method as "CUDA compile check (mi355), 17dcc9e6". Not a porter or reviewer round: `port/warp-1.17` checked out from origin and `orient.sh` run only to sync, no lock taken, no stage or platform change, nothing pushed to the fork, no GPU used. Host: mi355 fleet host, nvcc 12.8.93 (`/usr/local/cuda`), g++ 13.3.0, job venv Python 3.11.17, no NVIDIA GPU.

**Verdict: no CUDA break.** The fork at `01543347` builds with nvcc. Against `17dcc9e6`, 26 of 28 preprocessed units are identical (both `sort.cu` units among them) and `warp.cu`'s two differ only by `__LINE__` values (+25 from line 1052, +30 from line 4229); the new code reaches no CUDA unit, and all 13 objects agree in size and symbols. Nothing here for the next round.

### Clone
Fresh: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/warp agent_space/warp117`, push URL set to `DISABLED`, local `release-1.17` and `release/1.17.0.amd0` (`01543347`, the tip) fetched, detached at `015433477f221ca798ea0d8608a981a6c0f31249`, `git lfs install --local --skip-repo`, `git lfs pull`, LFS `pre-push` removed. `git log 17dcc9e6..01543347`: `eaa9b12b`, `01543347`. `git diff --stat 17dcc9e6 01543347`: `warp/_src/deterministic.py` 4, `warp/native/sort.cu` 4, `warp/native/warp.cu` 38 (+34/-4); no build file changed. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.

### 1. nvcc build
From the clone, under `utils/timeit.sh warp-1.17 compile` (as `bash -c "cd <clone> && ..."`, because `timeit.sh` runs from the MOAT root; a first attempt without the `cd` found no `build_lib.py`, exit 2, nothing built):
```
python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32
```
-> **"Warp build succeeded"**, exit 0, 42 s. `warp.so` 263,878,128 bytes and `warp-clang.so` 69,059,544 bytes, the same as at `17dcc9e6`. Diagnostics: the 13 nvcc "offline compilation for architectures prior to ..._75" warnings and the 2 "Could not find or load the NVIDIA CUDA driver" lines from the post-build import, nothing else. Host `.cpp` units compile with `-Werror`.

### 2. Preprocessed units (`cuda_pp.sh`)
The `cuda_pp.sh`, `pp_cmp.sh` and `shift_check.py` of the `17dcc9e6` check, verbatim, sm_90, no libmathdx, run on `17dcc9e6` and `01543347` from this clone. Both: all 14 `.cu` files preprocess (28 units) and 13 objects compile.

- `pp_cmp.sh pp_17dcc9e6 pp_01543347`: **26 IDENTICAL** (including `sort.cpp1.i` and `sort.cpp4.i`), **2 LINE-ONLY** (`warp.cpp1.i`, `warp.cpp4.i`), **0 DIFF**.
- `warp`: shifting the `17dcc9e6` copy by +25 for every `"tree/warp/native/warp.cu", N` with N >= 1052 and then by +5 for N >= 4254 (that is, +30 for original N >= 4229) gives `01543347`'s unit exactly, for both units: `python3 -I shift_check.py pp_17dcc9e6/warp.cpp4.i 1052 25 > s1; python3 -I shift_check.py s1 4254 5 | diff - <(sed -E 's#"[^"]*tree/warp/native/#"tree/warp/native/#g' pp_01543347/warp.cpp4.i)` empty, and the same for `warp.cpp1.i` (245 changed lines in each unit before the shift). In the `17dcc9e6` units the nearest values around the first insertion are 981 and 1088, and around the second 4219 (the `cudaStreamEndCapture` check, now 4244) and 4242 (now 4272); no value falls on the removed lines 4225-4228. `get_deferred_action_contexts` and `deferred_context` appear in no unit, and `wp_cuda_graph_end_capture` in `01543347`'s `warp.cpp4.i` keeps upstream's `if (g_captures.empty()) { run_deferred_actions(); }`.
- Objects: all 13 have the same size at both revisions (`warp.o` 766,480 B, `sort.o` 5,591,752 B, as at `17dcc9e6`). `nm -S --defined-only`, sorted, identical for all 13 after masking nvcc's per-unit anonymous-namespace hashes (`sed -E 's/__N__[0-9a-f]{8}_/__N__H_/g; s/_cu_[0-9a-f]{8}(_[0-9]+)?/_cu_H/g'`).
- Not done: `cuobjdump -sass` (no `nvdisasm` in this CUDA 12.8 install, as before).

### What this covers
All native-file changes through `01543347` are nvcc-checked. Both commits are `WP_ENABLE_HIP`-only in native code (and a comment in Python), so the V100 results recorded in "CUDA GPU check of the fork at 4c51188a" are unaffected.

## Review 2026-12-16 (linux-gfx942, reviewer): re-review at 01543347

Requested by jeff Daily. Fleet job `mi300-20261216-152326-warp117-rereview-prompt`, one MI300X (`HIP_VISIBLE_DEVICES=3`, dispatcher pin kept). Lock taken with `set-state warp-1.17 linux-gfx942 reviewing`. Scope: the delta `17dcc9e6..01543347` (`eaa9b12b`, `01543347`; 3 files, +38/-8) against findings 1 and 2 of "Review 2026-12-16 (linux-gfx942, reviewer)", and the two lessons edited for findings 3 and 4. Fresh fork clone `projects/warp-1.17/src` at `01543347`, integrity clean. No build here: every native line of the delta is a comment inside `#if WP_ENABLE_HIP` or code under `#if WP_ENABLE_HIP && defined(_WIN32)`, so a Linux build compiles exactly what it compiled at `17dcc9e6`. The Windows code was not compiled or run on this host. What is said about it below is source-verified only, except for the HIP runtime callback behavior, which was measured on this GPU.

**Verdict: review passed.** All four findings are fixed. The remaining gap the porter named is real, but it is narrow, it is not shown to trigger the hang, and it does not block a fork release.

### Earlier findings
1. **Fixed (`eaa9b12b`).** `warp/native/sort.cu:179-180` and `warp/_src/deterministic.py:98-99` now say that HIP refuses stream-ordered allocations "on any stream outside the capture", which matches the probe in the first review and the `use_graph_allocs` branch above the sort comment. The two comments are word-for-word identical. The commit is comment-only. A Test Plan of `git diff HEAD~1 --stat` is adequate for that.
2. **Fixed (`01543347`), source-verified.** `get_deferred_action_contexts()` (`warp.cu:1052-1075`) collects the `context` of every item on the four deferred lists, the callback list under `g_graph_destroy_mutex`. In `wp_cuda_graph_end_capture` (`warp.cu:4249-4261`), the code collects first, then runs `run_deferred_actions()`, then calls `ContextGuard` + `cuCtxSynchronize_f()` (`hipDeviceSynchronize` on the guarded device) for each collected context. The porter's coverage claim holds. The block is inside `if (g_captures.empty())`, so `free_deferred_allocs`, `unload_deferred_modules` and `destroy_deferred_graphs` all run their whole lists (`warp.cu:897-985`), and the callback list is processed regardless of captures. Every collected context therefore had work run in this call. No collected context is NULL: `deferred_free`, the module path (`warp.cu:6219`), `wp_cuda_graph_*destroy` (`warp.cu:5198`, `5213`) and the callback info (`warp.cu:4225`) all substitute `get_current_context()`. Two more checks found nothing: the guards leave the current context where `free_deferred_allocs` already leaves it (restore policy `always_restore`, default false, as upstream), and `<algorithm>`/`<vector>` are included. The new comment and the commit message describe the code accurately. The mi355 `cuda_pp.sh` check shows that nothing reaches CUDA.
3. **Fixed.** The hipRTC bisect lesson (session 4) now names FixIrreducible (llvm/llvm-project#232399, fixed by 2edd62c274ea) as the defect and DFA jump threading as the correct pass that created the two-entry loop. It adds the caveat that the bisect names a trigger, which may not be the defect, and says how to confirm a defect. All of this matches "DFA miscompile root cause".
4. **Fixed.** The Windows graph lesson now describes only the observed sequence: teardown after `hipStreamEndCapture` and before the new graph's first launch. It says the hang was seen in one library on ROCm 10.2 Windows and has not been reduced, and it carries the per-device advice. Session 7 confirms each of its claims: deleting the old graph before the new capture passes, keeping it alive passes, Linux passes the same test on four archs, the host spins, and there is no TDR. Promotable as written.

### The remaining gap: callbacks that arrive after the contexts are collected
**It is real.** The HIP runtime does not always call a graph's user-object destructor in the thread that destroys the graph. I measured this on this GPU (ROCm 10.1.0 `libamdhip64.so.7.16`, ctypes, `agent_space/probes/userobj.py`). The probe captured 64 `hipMemsetD32Async` into a graph, attached a user object, instantiated, and destroyed graph and exec:
- exec idle (never launched): the destructor runs synchronously inside `hipGraphExecDestroy`, on the calling thread;
- exec still running: `hipGraphExecDestroy` returns at once (stream query 600, not ready). The destructor runs about 1 ms after the work completes, on another runtime thread (tid 1953153, not the main thread 1953150).

The Windows runtime is built from the same clr source, but that it behaves the same is an inference, not measured. Here is how the asynchronous case reaches the window. A graph exec is destroyed while still running, either directly with no capture active or by an earlier deferred destroy. Its `on_graph_destroy` (`warp.cu:1079`) can then append to `g_deferred_graph_destroy_list` after `get_deferred_action_contexts()` drops the mutex and before `process_deferred_graph_destroy_callbacks` takes it. That call then frees the graph's allocations with `cudaFreeAsync(ptr, NULL)` (`warp.cu:1460-1462`, through `wp_free_device_async`), and its device is synchronized only if another collected item shares it. A single GPU is also exposed. If nothing else was pending, `contexts` is empty and the callback still makes `run_deferred_actions()` return 1, so the loop synchronizes no device at all.

**It does not matter for a fork release, for four reasons:**
- *The window is narrow.* On a single GPU the exposed case needs all three other lists empty, which leaves a window of a few instructions. Multi-GPU needs a still-running graph on a second device to finish inside the window. Multi-GPU Windows HIP has no test host at all.
- *The callback case does not cover the observed hang.* The common case is the one the hang came from: a rebinding loop whose old graph was idle when it was destroyed. There the destructor runs synchronously inside `destroy_deferred_graphs`, so its frees are processed in the same call on a context that was collected from `g_deferred_graph_list`.
- *A callback-only free is not shown to trigger the hang.* The observed trigger included a graph and exec destroy. A callback carries only frees, and whether a lone `hipFreeAsync` hangs the next launch is unknown.
- *The same exposure already exists outside this function.* A teardown from another host thread after the end of the capture and before the launch has it too, and no synchronize in `wp_cuda_graph_end_capture` can close that.

**Closing it does need more than the review asked, but not changes to the shared functions.** The porter's premise, that it needs changes to the shared deferred-action functions, is too strong. Two other routes exist:
- *A local fix inside the same Windows-only block.* When `run_deferred_actions() > 0`, synchronize every device's primary context (`g_devices`, `wp_cuda_device_get_primary_context`) and delete the helper. This is simpler and race-free. Its cost is that on multi-GPU Windows it also waits for unrelated work on other devices, and only when deferred work ran.
- *Holding the mutex across the run.* This is not an option: `g_graph_destroy_mutex` is a non-recursive `std::mutex`, and an idle-graph destructor runs synchronously on the same thread inside `destroy_deferred_graphs`, so holding it there would deadlock.

Neither route is needed for this release. If a later round touches this block, the all-devices variant is the one to take. Not a finding. No deferral is registered, because it is a refinement of a workaround for the open ROCm defect, which is already tracked under `hip-windows-graph-launch-hang-after-deferred-graph-destroy`.

### Gates
`jargon.py --port warp-1.17`: clean. Both titles are 66 characters and carry `[ROCm]`, correctly, because both touch HIP-only code or comments. Each body has the AI disclosure, a fenced Test Plan and DCO sign-off, and no `Co-Authored-By`/noreply trailer. `git status --porcelain --untracked-files=no`: empty.

### Next
Gate validations at `01543347`: Linux wave64 and wave32 first, the Windows laptop last. The Linux evidence from `17dcc9e6` describes the same compiled code, so carry-forward (`source-class`, arch-independent delta) is open to the validators to judge.

## Validation 2026-12-16 (linux-gfx1100, validator), 01543347

Requested by jeff Daily: gate validation of `01543347` (review passed at that head) on wave32. Fleet job `rx7900-20261216-153118-warp117-val-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=2,3` kept: two AMD Radeon Pro W7800 48GB (gfx1100, wave32, 45 GiB usable, 64 KiB shared memory per block), HIP index 0 = PCI `23:00.0`, 1 = `26:00.0` (amd-smi numbers these GPU 0 and 1, so amd-smi's indices do not follow `HIP_VISIBLE_DEVICES`); banner `CUDA peer access: Supported fully (all-directional)`. `amd-smi process` was empty on every card before the first run and at the end. No lock (validation), no fork edit, no GitHub write. Every GPU run under `ulimit -c 0`, `timeout -k 60` and a fresh `WARP_CACHE_PATH` (`agent_space/run.sh <label> <timeout> <devices> <python args>`, under `utils/timeit.sh warp-1.17 test`), cwd outside the tree. 48 GiB cards, so `--maxjobs 8` as in the `4c51188a` gfx1100 check (the `--maxjobs 4` rule is for gfx1201's 16 GiB cards).

**Verdict: pass.** The release-built wheel from `01543347` passes the full default suite on both cards, the tile tests in release and debug mode, and the two-GPU session, with 0 failures and no rerun needed. The counts and error lines match the `4c51188a` gfx1100 check and gfx1201's Phase 4 at `07ebc0ac`. Neither known intermittent appeared: no #16355 `test_copy_i2f_d2d_*` or pool-off async copy mismatch, and no radix-sort bit-range failure. The CUDA gate at this head is already recorded ("CUDA compile check (mi355), 01543347"), so it was not repeated.

### Environment and build
- Job venv `$FLEET_VENV` (Python 3.11.17): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1100]==10.2.0" usd-core py-spy`; `python -m rocm_sdk version` 10.2.0. numpy 1.26.4, usd-core 26.11.
- Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src`, detached at `015433477f221ca798ea0d8608a981a6c0f31249`, `git lfs pull`, LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`, `protect-fork warp-1.17`.
- Build (`utils/timeit.sh warp-1.17 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1100 -j 16 --no-rocm-rpath` -> "Warp build succeeded"; 40 warnings, all the known `hipError_t` `nodiscard` set (20 `warp.cu`, 16 `apic.cu`, 4 `cuBQL/builder/cuda.h`), nothing else.
- Wheel: `python -m build --wheel -C--build-option=-Plinux-x86_64` -> `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` (gfx1100 only, a validation wheel, not the release file), sha256 `31b964ce0f96981d9165b19aad595354e95a872ad118e40d84b0676f07bb874f`; METADATA `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; installed with `pip install --no-deps --force-reinstall`; every run below imports it from site-packages. `readelf -d warp/bin/warp.so`: RUNPATH `$ORIGIN` only. Banner `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `"cuda:0"`, `"cuda:1"` : `"AMD Radeon Pro W7800 48GB" (45 GiB, gfx1100, mempool enabled)`.
- Integrity: `git -C projects/warp-1.17/src status --porcelain --untracked-files=no` empty after the build and at the end.

### Results (head `01543347`, installed wheel, `python -m warp.tests -s autodetect ...`)
| run | devices | result |
|---|---|---|
| `-p "test_tile*.py" --maxjobs 8` | HIP 2 | Ran 798 tests in 235.1 s, **OK (skipped=13)**, 0 error lines |
| `--warp-debug -p "test_tile*.py" --maxjobs 8` | HIP 3 | Ran 798 tests in 370.4 s, **OK (skipped=13)**, 0 error lines |
| full default suite, `--maxjobs 8` (cache on, the default) | HIP 2,3 | **Ran 12814 tests in 1836.7 s, OK (skipped=185)**, 0 failures, 27 error lines |
| two-GPU session, 15 files, one per process, `--maxjobs 8` | HIP 2,3 | 4083 tests, 0 failures (table below) |
| p2p-gated tests with `check_p2p` forced (extra evidence) | HIP 2,3 | Ran 6510 tests in 118.3 s, OK (skipped=2810) |

- Tile skips (both modes): 8 + 1 MathDx and the 4 cases of the 64 KiB budget (66688 x2, 66816, 67584 bytes needed), the same 13 as at `4c51188a` here and on gfx1201. `test_tile_composite_row.py`, `test_tile_low_precision_stack.py`, `test_tile_shared_memory.py` and `test_tile_matmul_strides.py` pass in both modes. WMMA: `llvm-objdump -d --mcpu=gfx1100` on the release run's cached code objects shows 16 `v_wmma` instructions in each of two `test_tile_matmul_strides` modules (`_2e88d2e`, `_2ef67ca`), so the strided-matmul tests reach the gfx11 matrix-core path; `tile_matmul_strided_view_fp16_kernel` has none.
- Full suite: 2644 `cpu`, 3013 `cuda_0` and 2880 `cuda_1` cases. Error lines, all from tests that expect them and passed: 14 x 906 (capture dependency), 6 x 719 and 4 x `1: invalid argument` (expected-failure launch tests), 2 x `2: out of memory` (`test_oom_failure` per device), 1 x 900 (`test_synchronize_during_capture_cuda_1`). That is the one-GPU set of 13 per device, plus the 900 that gfx1201's two-GPU session also showed. Skips by reason (junit): 42 + 10 + 4 + 4 + 2 + 2 conditional graph nodes and pause/resume; 27 "No suitable devices"; 16 + 2 MathDx; 13 "Peer-to-Peer transfers not supported" (below); 10 JAX too old; 8 shared-memory budget (the 4 tile cases per device); 5 Matplotlib; 4 "cannot access CPU memory"; 3 HIP multi-device graph instantiation; 3 warp-clang ASan; 2 each for the opt-in cache OOM fill, cluster dims, HIP mempool access revocation, stream priority, torch missing, memory-measurement flakiness, two-arch NVRTC and the CPU-only copy/fill cases; and 1 each for Windows-only, CPU-build-only, rmm, NVRTC, the torch allocator and the AOT sm90 cluster case. None is a failure, and none is new against the earlier checks once the second device is counted. `test_bvh_query_runtime_kind_*`, `test_mesh_query_runtime_kind_*`, `test_array_runtime_zero_step_*`, `test_fabricarray_struct_tile_{sort,reduce}_*`, the radix-sort bit-range cases and the `test_copy_i2f_d2d_*` cases pass on both devices.
- Comparison with the earlier phases: Phase 3 here (`4c51188a`, one W7800) ran 8744 tests, OK (skipped=139), with 13 error lines; Phase 4 on gfx1201 (`07ebc0ac`) ran 8744 per card, OK. Two cards add 4070 `cuda_1` cases, and every one-GPU gate in the 139 (`Requires at least two CUDA devices`, `Multi-GPU not available` and the like) now runs. Tile counts are identical (798, skipped=13, both modes).

### Two-GPU session (`agent_space/twogpu.sh`)
| file | result | `cuda_1` ok | error lines |
|---|---|---|---|
| test_peer | Ran 5, OK (skipped=1) | 1 | 0 |
| test_mempool | Ran 12, OK (skipped=2) | 3 | 0 |
| test_multigpu | Ran 5, OK (skipped=2) | (multi-device) | 0 |
| test_streams | Ran 56, OK (skipped=4) | 24 | 15 (14 x 906, 1 x 900) |
| test_graph | Ran 78, OK (skipped=13) | 26 | 0 |
| test_ipc | Ran 8, OK | 4 | 0 |
| test_sparse | Ran 97, OK (skipped=1) | 34 | 0 |
| test_async | Ran 3533, OK (472.8 s) | (cross-device) | 0 |
| test_hip_alloc_cache | Ran 24, OK (skipped=2) | 10 | 2 (OOM test) |
| test_unified_memory | Ran 54, OK (skipped=12) | 16 | 0 |
| test_array_fill_capture | Ran 8, OK | 4 | 0 |
| test_capture_mode | Ran 6, OK | 3 | 0 |
| test_utils | Ran 138, OK (skipped=6) | 41 | 0 |
| test_kernel_attributes | Ran 39, OK (skipped=2) | 17 | 0 |
| test_devices | Ran 20, OK | 6 | 0 |

The same 4083 tests as gfx1201's two-GPU session, with the same `cuda_1` counts in every file. Skip counts differ by one in three files: test_mempool 2 (gfx1201 1), test_unified_memory 12 (13) and test_hip_alloc_cache 2 (3). This pair has peer and mempool access and gfx1201's has none, which flips capability gates both ways; the individual reasons were not compared. Not run: the debug-mode two-GPU session (deferred `hip-debug-module-load-hang-multi-gpu`).

### Peer-to-peer tests and the IOMMU gate
This host exposes IOMMU entries (`/sys/class/iommu/ivhd0..3`), so upstream's `check_p2p()` returns False and the 13 p2p-gated tests skip in the suite. That is upstream's intended behavior on an IOMMU host, not a port gate; the plan's override is for hosts with no IOMMU sysfs entries. As extra evidence only, `agent_space/p2p_forced.py` (`warp._src.utils.check_p2p = lambda: True` before the test modules import it) ran `test_multigpu`, `test_streams`, `test_unified_memory`, `test_graph` and `test_async` on both cards: Ran 6510, OK (skipped=2810), 15 error lines (`test_streams`' expected set). Of the 13: `test_multigpu_pingpong`, `test_multigpu_pingpong_streams`, `test_unified_memory_managed_array_cross_device_graph_capture_cuda_{0,1}` and `test_graph_launch_array_access_mode_checked_peer_access_cuda_capture` run and pass. The other 8 skip on HIP capability gates carried from earlier lines: the mempool access revocation gate (`hipMemPoolSetAccess` with `hipMemAccessFlagsProtNone`), which also covers the 2790 generated `test_async` mempool-access cases; the multi-device graph instantiation gate; and the mempool pointer-classification gate.

### Content gates
`jargon.py --port warp-1.17`: clean. Documentation: the ROCm build and install are in `docs/user_guide/installation.rst`, beside the CUDA build. One observation for Phase 6, not a gate: its install example still names the `v1.16.1-amd0` wheel URL. Integrity clean. No GitHub Actions change.
## Validation 2026-12-16 (linux-gfx1201, validator), 01543347

Requested by jeff Daily: validate the reviewed head `015433477f221ca798ea0d8608a981a6c0f31249` (`release/1.17.0.amd0`) on gfx1201 as the role and plan define, full run (no carry-forward). Fleet job on the gfx1201 host, dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept; no lock (validation). Every GPU run under `ulimit -c 0`, `timeout -k 60`, a fresh `WARP_CACHE_PATH`, cwd outside the tree, a log watchdog (600 s without output, then py-spy and SIGTERM; it never fired) and `utils/timeit.sh warp-1.17 test`; the scripts are session 5's `run.sh`/`watchdog.py`/`vram.sh`, changed only to test the installed wheel (`PYTHONPATH` unset). A trivial HIP probe (malloc, memset, fill, compare) passed on both cards before the runs and at the end; `amd-smi process` was empty on both before every run and nothing else used the GPUs.

**Verdict: pass.** The release wheel built from `01543347` for gfx1201 passes the full default suite (card 0 clean at `--maxjobs 3`; card 1 at `--maxjobs 4` with one error that my own concurrent second suite caused), the tile tests in release and debug mode, and the two-GPU session, with the same test ids, skips and expected error lines as Phase 4 at `07ebc0ac`. The failures seen at `--maxjobs 4` on card 0 are device out-of-memory on these 16 GiB cards (session 5 finding 1), and each failing file passes alone.

### Host and environment
- Two AMD Radeon RX 9070 XT (gfx1201, wave32, 16 GiB); HIP 0 = `e3:00.0` (amd-smi GPU 1), HIP 1 = `c3:00.0` (amd-smi GPU 0). Banner `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`, both devices `(16 GiB, gfx1201, mempool enabled)`, `CUDA peer access: Not supported`, `Device.arch` 120.
- Job venv (Python 3.11.17; the image's base links carried ROCm 10.1.0): `python -m pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx1201]==10.2.0" usd-core py-spy build`, then `pyglet==2.1.19`; `python -m rocm_sdk version` 10.2.0. No torch, JAX or Matplotlib, as in session 5 (same skips).
- Fork clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src` at `01543347`, git-lfs 3.4.1 from its GitHub release on PATH, `git lfs pull`, `git lfs fsck` OK, LFS `pre-push` moved aside, `protect-fork warp-1.17`; local `release-1.17` fetched for `jargon.py`.

### Build and wheel
```
python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx1201 -j 24 --no-rocm-rpath
python -m build --wheel -C--build-option=-Plinux-x86_64
python -m pip install --no-deps --force-reinstall dist/warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl
```
"Warp build succeeded", 40 `hipError_t` `nodiscard` warnings (the known set, as in session 5). Wheel `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` (gfx1201 only, a test wheel and not a release file), sha256 `8c41ec6b3227be9dc9ab506e3034c2ae95c8b8445b8990da8b6f1752fddffc80`; METADATA `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; installed `warp/bin/warp.so` RUNPATH `[$ORIGIN]` only. Every run below imports `warp` from the installed wheel in the job venv.

### Results (installed wheel, `python -m warp.tests -s autodetect ...`)
| run | card | result |
|---|---|---|
| `-p "test_tile*.py" --maxjobs 4` | HIP 1 | Ran 798 in 181.0 s, **OK (skipped=13)**, 0 error lines |
| `--warp-debug -p "test_tile*.py" --maxjobs 4` | HIP 1 | Ran 798 in 292.0 s, **OK (skipped=13)**, 0 error lines |
| full suite `--maxjobs 4` (beside the tile runs on HIP 1) | HIP 0 | Ran 8744, process pool broken after 72/230 suites (device OOM): see below |
| full suite `--maxjobs 4` (beside the next row) | HIP 0 | Ran 8744 in 1251.7 s, errors=2, skipped=141: `test_cuda_graph_alloc_transient_stream_cuda_0` (OOM), `test_disable_hashing_cuda_0` (race, below) |
| full suite `--maxjobs 4` (beside the previous row) | HIP 1 | Ran 8744 in 1233.8 s, errors=1, skipped=141: `test_disable_hashing_cpu` (race, below) |
| full suite `--maxjobs 3`, alone | HIP 0 | Ran 8744 in 844.0 s, **OK (skipped=141)** |

- Tile: the 13 skips are Phase 4's (8 + 1 MathDx, the 4 cases over the 64 KiB per-block budget). `test_tile_composite_row.py`, `test_tile_low_precision_stack.py` and `test_tile_shared_memory.py` pass in both modes.
- Full suite against session 5's `--maxjobs 4` junit at `07ebc0ac` (`full0j4.xml`, still on this host): the same 8744 test ids, none only on one side. The only differences in status are the errors explained here and `test_copy_large_stride_cpu_cpu` skipped for "Insufficient free memory" (141 skips, as session 5's HIP 1 run). The clean `--maxjobs 3` run's error lines are the 13 expected ones (7 x 906, 3 x 719, 2 x `1: invalid argument`, 1 x `2: out of memory` from `alloc_cache_alloc` in `test_oom_failure`), Phase 4's set.
- Device OOM at `--maxjobs 4` on HIP 0 (session 5 finding 1, not a port defect). First run: 115 x `out of memory (wp_alloc_device_async)` while `test_async` ran beside other suites, failures in `test_counter_reproducibility_cuda_0`, `test_array_from_data_cuda_0` and `test_graph_fill_vecmat_cuda_0`, then a worker died and the runner marked 158 suites crashed (4480 errors). Second run: one `Graph launch error: ... out of memory (wp_cuda_graph_launch)`. `amd-smi metric -m` at 1 s: `USED_VRAM` peaked at 16289 MB (HIP 0) and 16276 MB (HIP 1) of 16304 MB at `--maxjobs 4`, and at 16294 MB even at `--maxjobs 3`, so this suite runs these cards at their memory limit and whether an allocation fails is a matter of timing. Session 5 had both cards pass at `--maxjobs 4` once each.
- Reruns alone on the failing files (`-p <file> --maxjobs 4`, 0 error lines each): `test_module_aot.py` on HIP 0 and HIP 1 (29, OK, skipped=3, each), `test_graph.py` on HIP 0 (46, OK, skipped=7), `test_array.py` (147, OK), `test_deterministic_counter.py` (29, OK).
- `test_disable_hashing_*` is a harness artifact of this session, not session 5's in-suite race: the test writes its AOT binaries to `warp/tests/aot/test_module_aot_cache` inside the installed package, not under `WARP_CACHE_PATH`, and my two full suites ran at once from the same installed wheel, so they deleted each other's `.hsaco`/`.o` (`FileNotFoundError: Binary file not found`). Both cases passed in the `--maxjobs 3` run and alone.
- The plan's known intermittents did not appear in any run: no `test_copy_i2f_d2d_*` mismatch (#16355; nothing to rerun), no radix sort partial-bit-range failure.

### Two-GPU session (`HIP_VISIBLE_DEVICES=0,1`, one file at a time, `--maxjobs 4`)
| file | result | `cuda_1` |
|---|---|---|
| test_peer | Ran 5, OK (skipped=1) | 1 pass |
| test_mempool | Ran 12, OK (skipped=1) | 3 pass |
| test_multigpu | Ran 5, OK (skipped=2) | (multi-device) |
| test_streams | Ran 56, OK (skipped=4) | 24 pass, 1 skip |
| test_graph | Ran 78, OK (skipped=13) | 26 pass, 6 skip |
| test_ipc | Ran 8, OK | 4 pass |
| test_sparse | Ran 97, OK (skipped=1) | 34 pass, 1 skip |
| test_async | Ran 3533, OK (170.7 s) | (cross-device cases) |
| test_hip_alloc_cache | Ran 24, OK (skipped=3) | 10 pass, 1 skip |
| test_unified_memory | Ran 54, OK (skipped=13) | 16 pass, 3 skip |
| test_array_fill_capture | Ran 8, OK | 4 pass |
| test_capture_mode | Ran 6, OK | 3 pass |
| test_utils | Ran 138, OK (skipped=6) | 41 pass, 3 skip |
| test_kernel_attributes | Ran 39, OK (skipped=2) | 17 pass, 1 skip |
| test_devices | Ran 20, OK | 6 pass |

4083 tests, 0 failures, every file and every `cuda_1` count identical to Phase 4. Error lines 14 x 906, 2 x `2: out of memory` (`test_oom_failure` per device), 1 x 900, Phase 4's set. Debug-mode two-GPU session not run (deferred `hip-debug-module-load-hang-multi-gpu`).

### Comparison with Phase 3/4
Phase 4 on this host at `07ebc0ac` (source build) and this run at `01543347` (wheel) agree test by test once memory pressure is accounted for. Between the two heads the native delta is the Windows-only end-of-capture synchronize and comments, so this was expected; the run shows the release wheel packaging gives the same result as the source build.

### Gates and content
- CUDA gate: already recorded at this head ("CUDA compile check (mi355), 01543347"), not repeated.
- `jargon.py --port warp-1.17`: clean. Documentation: the ROCm build is in `docs/user_guide/installation.rst` (`--rocm-path`, `--hip-arch`, the CMake stop) as in 1.16. For the release round, not a gate: the `pip install` example there still names the `v1.16.1-amd0` release file.
- Integrity: `git -C projects/warp-1.17/src status --porcelain --untracked-files=no` empty at `01543347`; no fork edit, nothing pushed to the fork.

### For validators (added)
- Run one full suite at a time per installed Warp package. `test_module_aot.py` writes into the package's own `warp/tests/aot/test_module_aot_cache`, which a fresh `WARP_CACHE_PATH` does not isolate, so two suites from one install race there.
- On this host's 16 GiB cards, `--maxjobs 4` still reaches the memory limit (peaks 16.28-16.29 GB of 16.30 GB) and sometimes fails an allocation; `--maxjobs 3` peaked at the same level and passed. Rerun any OOM-marked failure alone before treating it as a finding.
## Validation 2026-12-16 (linux-gfx942, validator)

Requested by jeff Daily. Fleet job `mi300-20261216-153112-warp117-val-prompt`, two MI300X (`AMD Instinct MI300X HF`, 192 GiB, `gfx942:sramecc+:xnack-`), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept; `amd-smi process -g 0 1` empty before the runs. amdgpu 6.16.13. No lock (validation). Every GPU run under `ulimit -c 0`, `timeout -k 30` and a fresh `WARP_CACHE_PATH`, cwd outside the tree (`agent_space/run.sh <label> <timeout> <python args>`, under `utils/timeit.sh warp-1.17 test`). Later runs also went through `agent_space/watchdog.sh`, which stops a run whose log has not grown for 120-150 s, after dumping every worker's Python stack (a `faulthandler` SIGUSR1 `sitecustomize` first on `PYTHONPATH`).

**Verdict: completed at `01543347`.** The full default suite, the tile tests in both modes, the two-GPU session and the allocation-cache-off set all pass. Their counts equal Phases 2-4 apart from known intermittents. One host-level stall is not a port defect (next subsection but one).

### Environment and build
- Job venv (Python 3.11.17): `pip install --ignore-installed --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.0" usd-core` (it shadows the linked 10.1.0, as in session 1), `rocm-sdk init`, `python -m rocm_sdk version` 10.2.0, `python -m rocm_sdk test` OK.
- Fork clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/1.17.0.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.17/src` at `015433477f22`, `git lfs pull`, LFS `pre-push` moved to `.git/hooks/pre-push.lfs-original`, `protect-fork warp-1.17`, push URL `DISABLED`.
- Build (`utils/timeit.sh warp-1.17 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 112 --no-rocm-rpath` -> "Warp build succeeded" (build 67.6 s). The only warnings are the existing `-Wunused-value` lines on `hipError_t` returns in `warp.cu`, none in the Windows-only code of `01543347`. `warp.so` sha256 `defb72feedd716af86545fa87a1619db6314ef6ded834368b0a560dbd57be7a6`.
- Wheel: `python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64` -> `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 36,690,241 bytes, 596 files, sha256 `03ca63d67f74fa3b1143857e1c7b573f1ddb9e45b019b82d01c645c7f6b6221d` (a one-target gfx942 development wheel; not a release file). METADATA `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`; `warp/bin/warp.so` RUNPATH `$ORIGIN` only; `warp.so.rocm` = `\n10.2.0\n`. Installed into the job venv with `pip install --no-deps`; its `warp.so` is byte-identical to the build's. **Every test below ran from the installed wheel.** Banner: `Warp 1.17.0+rocm10.2.amd0`, `ROCm 10.2, HIP runtime 7.17`, both GPUs `mempool enabled`, `CUDA peer access: Supported fully (all-directional)`.
- Integrity: `git -C projects/warp-1.17/src status --porcelain --untracked-files=no` empty. `jargon.py --port warp-1.17`: clean. Docs: the ROCm build is documented in `docs/user_guide/installation.rst` beside the CUDA build (unchanged since the review). CUDA gate: already done at this head ("CUDA compile check (mi355), 01543347"), so not repeated.

### Results (head `01543347`)
| run | result | earlier (Phases 2-4) |
|---|---|---|
| full suite `python -m warp.tests -s autodetect --maxjobs 16` (both GPUs) | Ran 12802 tests in 643.2 s, FAILED (failures=1, skipped=193); 27 `Warp CUDA error` lines | session 4 at `4c51188a`: 12802, failures=1 (#16355), skipped=193, 27 lines |
| ...the failure | `TestDevices.test_devices_can_access_self_cuda_1` (`can_access` False against `is_mempool_access_enabled` True). Passes alone 3 of 3 (`-m unittest warp.tests.test_devices.TestDevices.test_devices_can_access_self_cuda_1`), and `-p test_devices.py` gives 20 OK | session 2's once-seen suite-load case ("For validators") |
| tile `-p "test_tile*.py" --maxjobs 8`, both GPUs, `HSA_ENABLE_SDMA=0` | Ran 1227 tests in 20.9 s, **OK (skipped=26)**, 0 error lines | session 4: 1227, OK (skipped=26) |
| tile `--warp-debug`, same, `HSA_ENABLE_SDMA=0` | Ran 1227 tests in 56.7 s, **OK (skipped=26)**, 0 error lines | session 4: 1227, OK (skipped=26) |
| tile, `HIP_VISIBLE_DEVICES=0` only, SDMA on | Ran 798, **OK (skipped=13)**, 0 error lines | |
| tile, `HIP_VISIBLE_DEVICES=1` only, SDMA on | Ran 798, **OK (skipped=13)**, 0 error lines | |
| tile, both GPUs, SDMA on (default and debug) | **stalled** (4 runs, next subsection) | |
| CPU-only suite (`HIP_VISIBLE_DEVICES=`, `--maxjobs 24`) | Ran 3884 tests in 82.3 s, **OK (skipped=599)**, 0 error lines | session 1 at `a4494aa9`: 3882, OK (skipped=611) |

- Full-suite error lines, all from tests that expect them: 14 x 906 (capture dependency), 6 x 719 and 4 x `1: invalid argument` (expected-failure launch tests), 2 x `2: out of memory` (`test_oom_failure`), 1 x 900. Skips are session 4's set: 42 + 10 + 4 + 4 + 2 + 2 conditional-node and pause/resume, 35 "No suitable devices", 16 + 2 MathDx, 13 "Peer-to-Peer transfers not supported" (`check_p2p()` on this host's IOMMU entries; the two-GPU session forces it), 10 JAX, 8 of the 64 KiB budget, and the carried HIP capability skips. Neither gfx942 intermittent appeared: the radix-sort bit-range tests (26 pass) and the #16355 pool-off copies.
- Tile skips (both modes): 16 + 2 MathDx and 8 of the 64 KiB budget (66688 x4, 66816 x2, 67584 x2), session 4's set. `test_tile_composite_row.py`, `test_tile_low_precision_stack.py`, `test_tile_shared_memory.py` (including `TestTileSharedMemoryMessages`) ran and passed in both modes.

Two-GPU session (both GPUs, one file per process, `-s autodetect -p <file> --maxjobs 6`, `check_p2p()` forced with `agent_space/p2p/sitecustomize.py` setting `warp._src.utils.check_p2p = lambda: True`, SDMA on):

| file | result |
|---|---|
| test_peer | 5, OK (skipped=1) |
| test_mempool | 12, OK (skipped=2) |
| test_multigpu | 5, OK |
| test_streams | 56, OK (skipped=4) |
| test_graph | 78, OK (skipped=12) |
| test_ipc | 8, OK |
| test_sparse | 97, OK (skipped=1) |
| test_hip_alloc_cache | 24, OK (skipped=2) |
| test_unified_memory | 54, OK (skipped=10) |
| test_array_fill_capture | 8, OK |
| test_capture_mode | 6, OK |
| test_utils (capturable sorts) | 138, OK (skipped=6) |
| test_kernel_attributes | 39, OK (skipped=2) |
| test_devices | 20, OK |
| test_async (peer cases included) | 6317, OK (skipped=2784), 187.2 s |

6867 tests, 0 failures; 190 `cuda_1` tests ran (15 skipped). No "Peer-to-Peer transfers not supported" skip, so the override took. Error lines: 14 x 906, 2 x OOM, 1 x 900 (gfx1201 session 5's set). Skips are the carried HIP capability rulings: 2784 + 7 "HIP cannot revoke memory pool peer access", the pinned-copy graph on device 1, multi-device kernel-node graphs, stream priorities, conditional nodes, the opt-in OOM fill, clusters, and two "Requires devices without peer/mempool access" (this pair has both).

Allocation cache off (`WARP_ENABLE_HIP_ALLOC_CACHE=0`, both GPUs, `-p <file> --maxjobs 6`), the Phase 2 set: test_utils 138 OK (skipped=6); test_hash_grid 66 OK; test_sparse 97 OK (skipped=1); `test_deterministic*.py` 185 OK (skipped=4); test_hip_alloc_cache 14 OK (skipped=11); test_graph 78 OK (skipped=13); test_linear_solvers 82 OK (skipped=4); test_core_library_binary 4 OK (skipped=1). 0 error lines. Every count equals session 3's cache-off column. `test_sort_side_alloc_during_unregistered_capture_cuda_{0,1}` passes with the cache off (this table) and on (two-GPU session). The cache-on side of the set is in the full suite and the two-GPU session.

### Host finding: copy-engine stall with both GPUs under the tile run (not a port defect)
`-p "test_tile*.py" --maxjobs 8` with both GPUs visible and SDMA on (the default) stalled in **4 of 4 runs**: twice default mode (at about 25 s each time, the first stopped by hand after 10 min), once more as the control below, and once in debug mode (after about 8 min). The stall looks the same each time. Four to six workers spin at 100% CPU in user mode (no syscalls, no context switches), both GPUs show `GFX_ACTIVITY` 0%, and no kernel compiles after the stall. No error line is printed, and the processes never exit. The SIGUSR1 stacks put each spinning worker inside a native HIP call that goes through a copy engine, never a kernel launch: `wp_cuda_load_module` (code-object upload) x3, `wp_memset_device`, `wp_memcpy_h2d` and `wp_memcpy_d2h` (one 6-worker sample; the control run's stuck workers were in `copy` too).

What separates it:
- `HSA_ENABLE_SDMA=0` (blit kernels instead of the DMA engines), same command, both GPUs: passes, default and debug mode (table above). SDMA on, same command, immediately after: stalls again.
- One GPU at a time, SDMA on: passes on each card.
- **The released 1.16.1 wheel** (`gh release download v1.16.1-amd0`, sha256 `836a2c1e...`, the recorded release value, unpacked first on `PYTHONPATH`, banner `Warp 1.16.1+rocm10.2.amd0`): its tile run, both GPUs, SDMA on, **stalls the same way** (watchdog after 120 s without output, at the same matmul tests as the first 1.17 stall). Code this round never touched stalls here, so it is a property of this host's driver, firmware or card state, not of `01543347`. Session 4 ran the same command on this host's GPUs 0,1 at `4c51188a` and passed. Since then the Linux-compiled code has not changed (the delta is comments and `_WIN32`-only code), which agrees.
- The device-side trap test (`test_tile_oob`'s `test_cuda_shared_tile_oob_reports_tile_index`, in flight before the first stalls) is not the trigger: run alone next to a process that loops kernels and synchronizes on the same GPU, that process kept its rate (about 45000 iterations/s) through the trap.
- The full suite with `--maxjobs 16` (which includes all the tile tests) passed with SDMA on, and so did the two-GPU session. The stall depends on load and timing.

Not chased further. Without ptrace (`ptrace_scope` 1) or dmesg no native stack or kernel log is available, and the stop rules apply. Not reduced to a HIP-only reproducer, and no deferral registered: whether it is one host's state or a ROCm driver defect is unknown until another MI300X host is tried. **For jeff:** try the 1.16.1 wheel's tile command on another gfx942 host (or this one after a reboot or a card recover) before calling it a ROCm bug; if it reproduces there, it becomes a `rocm-bug-report` deferral (the amdgpu/SDMA component).

### Lesson for cuda-to-rocm: telling a stalled copy engine from a hung kernel
When several independent test processes on the same GPUs stop at the same moment, spinning on the CPU while the GPU shows no activity, dump their Python stacks (`faulthandler.register(signal.SIGUSR1, all_threads=True)` from a `sitecustomize` works without ptrace) and look at which runtime calls they are blocked in. If every one is a copy or something that does a copy (a module/code-object load, a memset, H2D or D2H), and none is a kernel launch or a synchronize after a launch, suspect the DMA (SDMA) engines rather than a kernel: rerun with `HSA_ENABLE_SDMA=0`, which moves copies onto blit kernels. To decide whether it is your change or the machine, run the same workload with a build that predates the change (the previous release); if that stalls too, it is the host, driver or firmware. A device-side trap in another process is a tempting suspect when an out-of-bounds test ran just before; check it by running the trap next to a process that loops kernels and timing that process.

### Surface
No entry moved.

## Validation 2026-12-16 (windows-gfx1151, validator), 01543347

Windows laptop, Radeon 8060S APU (gfx1151, 20 CUs, 105 GiB shared), ROCm 10.2.0 Windows wheels (HIP 7.17), Python 3.12.10, fork clone at `01543347` (clean: `git status --porcelain --untracked-files=no` empty). Scripts and environment under `agent_space/w117/`, as in "Porting session 7 (windows-gfx1151)". The laptop guard `foreign.sh` ran before every file and held test. It also matched two remote-job dispatchers (`fleet.py wait`, `fleet.py run`; no local GPU use), which stopped the first start and one mid-run; it now ignores them and the run resumed at file 191. No TDR (Display 4101 count 0 throughout), timeout or driver error.

- Build, `utils/timeit.sh warp-1.17 compile -- bash agent_space/w117/build_novs.sh` (`python build_lib.py --hip-arch gfx1151 -j 8`, vswhere path): "Warp build succeeded", 62 warning lines, same count as session 8's build, no `/FORCE`. warp.dll sha256 `6060fdf6ede4b95715a5adb1b26b2ff41a0851599f1a1ed16033cf651027c8aa` (differs from session 8's `06a7c9e4...`; the build is not byte-reproducible, same source).
- Wheel: `python -m build --wheel -C--build-option=-Pwindows-x86_64` from the build venv: `warp_lang-1.17.0+rocm10.2.amd0-py3-none-win_amd64.whl`, 34,609,605 bytes, sha256 `ba30e11f4a564803cabd3d15c9afc66c7b55abed8e0b420bb2544cbb03350b2e` (gfx1151 only, a validation wheel, not a release asset). Fresh venv `tv`, `torch[device-gfx1151]==2.15.0+rocm10.2.0`, usd-core, psutil, pillow, the wheel. Installed warp.dll equals the build's; banner `ROCm 10.2, HIP runtime 7.17`, `cuda:0` AMD Radeon(TM) 8060S Graphics gfx1151, mempool enabled.
- Suite from the wheel, `utils/timeit.sh warp-1.17 test -- bash agent_space/w117/runfiles.sh` (one file per process, `python -m warp.tests -s autodetect -p <file> -m 2`, timeout 900, fresh `WARP_CACHE_PATH`, cwd outside the tree): **194 files, every one rc=0 and OK; 8728 tests, 168 skipped, 0 failures, 0 errors.** Identical to session 7 at `17dcc9e6`. 12 `Warp CUDA error` lines, all provoked by passing tests (7 x 906 legacy-stream capture refusals, 3 x 719 and 2 x `1: invalid argument` in launch-failure tests), the same set as session 7. No traceback, `hipError`, `HSA_STATUS` or memory access fault in any log.
- Held tests, each alone (`heldrun.sh`): the four `test_copy_large_stride_*` OK (3-9 s), `test_fill_large_cuda_0` OK (7 s), the 17 `test_large.py` test ids OK (the same set `heldrun.sh` ran in session 7; that session's "22" over-counted it), `test_examples.py` Ran 48, OK (233 s). 23 of 23 rc=0.
- C++ examples (`cppex.sh`, CMake with `-DPython_EXECUTABLE` set to the venv Python): 27 of 27 targets built; `ctest` 100% passed, 0 failed out of 4.
- The delta under test (`17dcc9e6..01543347`: all-device synchronize after a capture with deferred teardown) is exercised by test_sparse (`test_bsr_compress_trailing_capacity_capturability_cuda_0`), test_apic, test_graph and test_hip_alloc_cache, all OK in the suite.
- CUDA gate: not run on this host (no CUDA toolkit); recorded at this head by the coordinator's nvcc check and the other validators.
- `python3 utils/jargon.py --port warp-1.17`: clean.

## Release wheel (Linux), 01543347

Built by a fleet job for jeff Daily on the MI355X host (Phase 6), following warp-1.16's "Release wheel (Linux), 27b3dd28" adapted to 1.17. No lock, no state change, no fork change, no GitHub write. Scripts kept outside the repository (job directory `rel/`).

- **Container runtime (differs from 1.16).** This fleet container has no docker or podman, and AppArmor refuses every mount, even inside an unprivileged user namespace. Each image was therefore fetched with `skopeo copy docker://... oci:...` and unpacked with `umoci raw unpack --rootless`: `quay.io/pypa/manylinux_2_28_x86_64:latest` (registry digest `sha256:a68affc83eb85ea2d53c3ae9a72166148da53633b0a0e78b09b4ada08d958f5e`, local OCI index entry `sha256:3bfd0235...`, AlmaLinux 8.10, glibc 2.28, GCC 14.2.1 from gcc-toolset-14) and `ubuntu:22.04` (registry digest `sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f`, 22.04.5, glibc 2.35).
  - A first attempt under `proot` failed: `clang-linker-wrapper` segfaulted at every device link (proot printed "break adjusted to free malloc space" each time). The build ran instead under a native `sudo chroot --userspec=1001:1001` into the manylinux rootfs, as the host user, with `/dev/{null,zero,full,random,urandom,tty}` made by `mknod`. The chroot has no `/proc`, which needs two environment settings that change no tool choice and no output: `LD_ORIGIN_PATH=<sdk>/lib/llvm/bin`, because glibc reads the main executable's `$ORIGIN` from `/proc/self/exe` and otherwise cannot find `libclang-cpp.so.24.0git` ("error while loading shared libraries", exit 127, second attempt), and `<sdk>/lib/llvm/bin` appended at the end of `PATH`, because `clang-linker-wrapper` otherwise reports "Unable to find 'clang' in path" (third attempt). Nothing else in the image provides `clang`, `lld` or the offload tools, so the appended entry shadows nothing.
  - The cp312 venv lives at `$FLEET_VENV/ml-cp312` (the fleet guard allows pip only into the job's own venv), was created at `/w/venv` through a proot bind, and was then moved into the rootfs at `/w/venv`, so every path inside the build is the same as in 1.16 (`/w/warp`, `/w/venv`, `/w/home`, `/w/out`).
- Source: fresh clone of AMD-Ecosystem/warp with `GIT_LFS_SKIP_SMUDGE=1`, detached at `015433477f221ca798ea0d8608a981a6c0f31249` (the tip of `origin/release/1.17.0.amd0`). `git lfs pull`, then `git lfs fsck` printed "Git LFS fsck OK"; 68 LFS files; `git status --porcelain` empty. A copy of that clone went to `/w/warp` for the build, and `git status --porcelain` there is still empty after it.
- Build, in a cp312 venv (Python 3.12.16) with `pip install "rocm[devel]==10.2.0" numpy build --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` (`rocm-sdk version` 10.2.0, numpy 2.5.5, build 1.6.1), 00:00:09 to 00:11:32 UTC on 2026-12-17:
```
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --no-rocm-rpath -j 48
python -m build --wheel -C--build-option=-Plinux-x86_64 -o /w/out
```
  The log shows "Warp build succeeded" and "Successfully built warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl". There were 13 device translation units (all 14 `.cu` files; `apic.cu` is included by `warp.cu`). Each compiled with the same 26 `--offload-arch` targets (gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a, gfx942, gfx950, gfx1250, gfx1250-strict) and `--offload-compress`. The only warnings were the existing `nodiscard` `hipError_t` ones, setuptools' `project.license` table deprecation, and the build's own "no ROCm-capable device" notice (there is no `/dev/kfd` in the chroot).
- Wheel: `warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, 44,287,641 bytes, **sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486`**, 596 members, WHEEL `Tag: py3-none-manylinux_2_28_x86_64`.
- Checks (run in the manylinux rootfs on the unpacked wheel):
  - `auditwheel show`: consistent with `linux_x86_64` only, because `libamdhip64.so.7` (hip_4.2 to hip_7.1 symbol versions) is external and comes from the `rocm` requirement. It constrains the tag to manylinux_2_27. `objdump -T`: the highest version is GLIBC_2.27 in both `warp.so` and `warp-clang.so`, and there is no GLIBCXX.
  - RUNPATH is `$ORIGIN` only on both libraries, with no RPATH. `warp.so` NEEDED: libamdhip64.so.7, libhiprtc.so.7, libpthread.so.0, libdl.so.2, librt.so.1, libm.so.6, libc.so.6, ld-linux-x86-64.so.2. `warp-clang.so`: the same without the two HIP libraries.
  - `warp/bin/warp.so.rocm` is 8 bytes, `\n10.2.0\n`. `warp.so` (17,890,216 bytes, sha256 `e02f2cd0...885c`) has 13 compressed (CCOB) bundles; `warp-clang.so` is 69,145,856 bytes.
  - No CUDA library members: `libmathdx|nvjitlink|nvrtc|cudart|libcuda` match nothing. No build-path strings: a byte search of every member for `/w/warp`, `/w/home`, `/w/venv`, `/w/out`, `warp117`, `rel/w`, `_rocm_sdk_devel`, `/var/lib/jenkins` and `ml-cp312` found nothing.
  - METADATA: `Name: warp-lang`, `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`, `License: Apache-2.0`, and no `Environment :: GPU` classifier. License files: `LICENSE.md` plus 15 under `licenses/`: appdirs, asset_pixel_jpg, cubql, dlpack, fp16, Gaia, llvm, moller, nanovdb, **packman**, reproducible_floating_sums, svd, unittest_parallel, usd, windingnumber. There is no CUDA, NVRTC or libmathdx license. `packman-LICENSE.txt` is new relative to 1.16's 14: upstream added it in 1.17 (`7460a3e0` "Add Packman license record", Apache-2.0 for `tools/packman/`, present in upstream `release-1.17` and meant to ship in its wheels). The port's `setup.py` excludes only the three NVIDIA runtime licenses, so the file stays, as upstream intends.
- Phase 6 versioning proof at the head (clone at `01543347`):
  - `cat VERSION.md` prints `1.17.0`.
  - `git grep -nE '^version: str = "[0-9]+\.[0-9]+\.[0-9]+"$' warp/config.py` prints `warp/config.py:137:version: str = "1.17.0"`.
  - `git grep -nE '^#define WP_VERSION_STRING "[0-9]+\.[0-9]+\.[0-9]+"$' warp/native/version.h` prints `warp/native/version.h:7:#define WP_VERSION_STRING "1.17.0"`.
  - `git grep -nE "[\"'][^\"']*rocm[0-9]" -- '*.py' '*.h' '*.cpp' '*.cu' ':!warp/tests'` is empty (exit 1). With the tests included, the same pattern matches only `warp/tests/test_version.py:77`, which shows the pattern works.
  - `_amd_revision: int = 0` is at `warp/config.py:517`. Wheel METADATA shows the label and the pin (above), and the banner below shows `ROCm 10.2`.
- Install and smoke test of that exact file (sha256 checked after the copy) in the `ubuntu:22.04` rootfs (glibc 2.35, Python 3.10.12 from apt), under `proot` with `/proc`, `/sys` and `/dev` bound; the chroot cannot provide `/sys` or `/dev/kfd`. Setting up the rootfs needed one fix: under proot's fake root, the `python3-lib2to3`/`python3-distutils` postinst scripts see a nonexistent `/usr/bin/python3.11` as executable, so their version lists were cut to `3.10` in that private rootfs. Settings: `ulimit -c 0`, the dispatcher's pin `HIP_VISIBLE_DEVICES=0` kept, fresh `WARP_CACHE_PATH=/tmp/wpcache`, and a clean venv (at `$FLEET_VENV/u22-smoke`, mounted as `/s/venv`).
  - `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` brought rocm 10.2.0, rocm-sdk-core 10.2.0 and numpy 2.2.6.
  - `importlib.metadata.version("warp-lang")`, `warp.__version__` and `wp.config.version` are all `1.17.0+rocm10.2.amd0`.
  - Banner: "Warp 1.17.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17". The device is "AMD Instinct MI355X" (288 GiB, gfx950:sramecc+:xnack-, mempool enabled), and the kernel cache is `/tmp/wpcache/1.17.0+rocm10.2.amd0`.
  - A 2^20-element `axpy` kernel compiled in 580 ms and gave exact results (max abs error 0.0). The installed `warp.so` hashes the same as the wheel member (`e02f2cd0...`).
  - GPU: HIP device 0 here is PCI `0000:75:00.0`, which is **amd-smi GPU 3**; HIP's order differs from amd-smi's. The idle check before the run looked at amd-smi GPU 0 (`05:00.0`: no process, 0 % GFX, 283 MB used). Before the build, `amd-smi process` listed no process on any of the 8 GPUs. Right after the run, GPU 3 showed no process, 0 % GFX and 283 MB used.
- Copy: `/var/lib/jenkins/fleet/shared/warp117-release/warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` with `SHA256SUMS` (`sha256sum -c` OK), in this fleet container on the MI355X host. No copies went to other hosts, and no "Release wheel suite" runs were dispatched.

## Release wheel (Windows), 01543347

Built 2026-12-16 on windows-gfx1151 at jeff Daily's request (Phase 6), following warp-1.16's "Release wheel (Windows), 27b3dd28" adapted to 1.17. No lock, state change, fork change or GitHub write. An earlier attempt was cut off by a laptop reboot mid-build and left a partial build (warp-clang only); this build started from scratch.

- Source: neutral build directory `D:\Develop\warp`, a clone of AMD-Ecosystem/warp detached at `015433477f221ca798ea0d8608a981a6c0f31249` (the tip of `origin/release/1.17.0.amd0`). 68 LFS files, all present; `git lfs fsck` OK. The four git-lfs hooks (post-checkout, post-commit, post-merge, pre-push) were removed. `git clean -fdx` removed the partial build outputs (warp-clang.dll/.exp/.lib, the `.obj`/`.o` files, `_build/`, `__pycache__/`); nothing tracked was touched. `git status --porcelain` was empty before the build, after it and after the smoke test. `D:\Develop\warp-1.16-release` is still clean at `27b3dd28`.
- Environment: the Phase 5 build venv `agent_space/w117/bvenv` first on PATH (rocm-sdk-devel 10.2.0, ROCm found through `rocm-sdk path --root`, build 1.6.1), Python 3.12.10, MSVC 14.44.35207 from the session's pre-configured environment (Build Tools 2022, as 1.16; the Phase 5 builds used VS 18 / MSVC 14.50 through vswhere). TEMP/TMP, pip cache and kernel caches under `agent_space/release-1.17/`, packman root `agent_space/w117/packman`, `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` = `agent_space/w117/win-ca.pem`. Scripts in `agent_space/release-1.17/` (env.sh, build.sh, check.py, c2.py, c3.py, bund.py, smoke.py; copied from release-1.16 with the forbidden list updated; not committed).
- Commands, in `D:\Develop\warp`: `python build_lib.py -j 8` ("Warp build succeeded"; warp-clang compile 12 s, device build 1480 s, 21:49 to 22:13), then `python -m build --wheel -C--build-option=-Pwindows-x86_64 --outdir D:/Develop/release-assets/warp-1.17/win` ("Successfully built"), then `sha256sum` into `SHA256SUMS`. No `/FORCE` in the log.
- File: `D:\Develop\release-assets\warp-1.17\win\warp_lang-1.17.0+rocm10.2.amd0-py3-none-win_amd64.whl`, **39,720,838 bytes, sha256 `6344220cc30b57360df042a7ea8657685737aa35ceca36183a0c870dd0421263`**, WHEEL `Tag: py3-none-win_amd64`. `SHA256SUMS` beside it; `sha256sum -c` OK after the smoke test.
- Targets: build_lib reports 22 AMD GPU targets (gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a). All 13 device compiles (bvh, bvh_cubql, deterministic, hashgrid, mesh, reduce, runlength_encode, scan, sort, sparse, volume, volume_builder, warp) carry the 22 `--offload-arch` flags (286 in all), `--offload-compress` and `-fmacro-prefix-map="D:\Develop\warp\="`. warp.dll 14,472,704 bytes, sha256 `04f6933d8d813e95044ede866b369331b5ab854ac5705ac4010efb0a030f2a10`: 13 compressed bundles (CCOB v3, method 1 = zstd), 0 uncompressed; each extracted and listed with `clang-offload-bundler --list --type=o` (from bvenv): all 13 hold the same 22 `hipv4-amdgcn-amd-amdhsa--gfx*` targets, the list above. warp-clang.dll 61,045,248 bytes, sha256 `b55138ec0db4202fd73c2f98b72c1233fc1dd2da03917c31ae83c2ddc9ec9908` (its one `CCOB` and one `__CLANG_OFFLOAD_BUNDLE__` byte match are LLVM's own magic-string constants, not bundles). warp.dll is smaller than 1.16's (24,096,768) with the same 13 bundles and 22 targets; the gfx1151-only Phase 5 builds were 9.3 MB.
- METADATA: Name warp-lang, `Version: 1.17.0+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`, License Apache-2.0, no NVIDIA/CUDA classifiers. License files: LICENSE.md plus 15 `licenses/` files (appdirs, asset_pixel_jpg, cubql, dlpack, fp16, Gaia, llvm, moller, nanovdb, packman, reproducible_floating_sums, svd, unittest_parallel, usd, windingnumber), the same set as the Linux release wheel. 596 members; no libmathdx, nvJitLink, nvrtc or cudart member; `warp/bin/` holds warp-clang.dll, warp.dll, warp.dll.rocm.
- `warp/bin/warp.dll.rocm` = `'\n10.2.0\n'` (the build tree's copy holds the devel root and `10.2.0`; packaging strips the root, as in 1.16).
- Path check (forbidden list `agent_space`, `moat`, `jdaily`, `w117`, `wt-warp`, `release-1.16`, `release-1.17`): no case-sensitive hit in any member; the only case-insensitive hit is `moat` in `warp/tests/assets/pixel.npy` (binary noise, as in 1.14 to 1.16). Every printable string containing `:\` in warp.dll that is a path: `D:\Develop\warp\warp\native/cuda_util.cpp`, `D:\Develop\warp\warp\native/texture.cpp`, `D:\Develop\warp\warp\native\cuda_util.h`, the same three MSVC `__FILE__` strings as 1.15 and 1.16 (the other `:\` byte pairs of 114 are binary noise); no `agent_space`, no `_rocm_sdk_devel`, no UTF-16 `D:\` or `Develop`. warp-clang.dll: no checkout path; its only path-like string is the upstream LLVM literal `C:\Temp`.
- `dumpbin /dependents` (MSVC 14.44): warp.dll -> `amdhip64_7.dll`, `hiprtc0717.dll`, `KERNEL32.dll`; warp-clang.dll -> ntdll, ADVAPI32, ole32, SHELL32, KERNEL32.
- Smoke test of that exact file: new venv `D:\Develop\release-assets\warp-1.17\wv` (Python 3.12.10), `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple`; pip pulled rocm 10.2.0, rocm-sdk-core 10.2.0 and numpy 2.5.5 (the 830 MB rocm-sdk-core download resumed three times on a flaky connection and completed). `agent_space/w117/foreign.sh` empty before the GPU run; cwd outside the tree, `ulimit -c 0`, private kernel cache (removed after). `importlib.metadata.version("warp-lang")` = `wp.__version__` = `wp.config.version` = `1.17.0+rocm10.2.amd0`. Banner "Warp 1.17.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", `cuda:0` "AMD Radeon(TM) 8060S Graphics" (105 GiB, gfx1151, mempool enabled). Installed warp.dll sha256 = wheel member (`04f6933d...2a10`). amdhip64_7.dll, amd_comgr.dll, hiprtc0717.dll and rocm_kpack.dll load from `wv\Lib\site-packages\_rocm_sdk_core\bin`, none from System32. saxpy kernel (4096 floats) on cuda:0: max abs diff 0.0, sum 16777216 = expected, **SMOKE PASS**. (`wp.config.quiet` now prints a 1.17 deprecation warning; harmless.) No stress loop or large-memory test run.
- Cleanup: TEMP, pip cache, kernel caches and the extracted DLLs removed; wheel, SHA256SUMS, the smoke venv `wv`, scripts and logs kept. `D:\Develop\warp` (release clone at 01543347, build outputs untracked) and `D:\Develop\warp-1.16-release` kept.

## Release wheel suite (linux-gfx942), 3f1041ff

2026-12-17, requested by jeff Daily: the full suite from the Linux release wheel ("Release wheel (Linux), 01543347"), following warp-1.16's "Release wheel suite (linux-gfx942), 836a2c1e". No lock, no state change, no fork change, no GitHub write; `orient.sh` used only to sync. Fleet job `mi300-20261216-181629-warp117-relsuite-prompt`, dispatcher pin `HIP_VISIBLE_DEVICES=2` (amd-smi GPU 2, no process at the start or end).

**Result: not run, blocked by host disk space.** The container's root filesystem (3.5 TB overlay, shared by every fleet job on the mi300 host) had 2.6 GB free. `pip install "rocm[libraries,device-gfx942]==10.2.0" numpy==1.26.4 usd-core pillow` into the fresh venv failed with `OSError: [Errno 28] No space left on device` after unpacking 1.2 GB of `_rocm_sdk_libraries`. That venv needs about 6 GB on this host (warp-1.16's release wheel venvs hold 1.6 GB `_rocm_sdk_core` plus 4.4 GB `_rocm_sdk_libraries`). Freeing space would mean deleting other jobs' directories (several old warp-1.16, open3d and catboost job directories hold 19 to 43 GB each, and `/tmp` holds 64 GB), which is a person's decision, so no GPU run was attempted. The partial venv was deleted afterwards (free space 4.0 GB).

Checked before stopping:
- `sha256sum` of the wheel in `/var/lib/jenkins/fleet/shared/warp117-release/` = `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486`, as required; used in place.
- `pip install --no-deps <wheel>` into the venv (Python 3.11.17) installed `warp-lang 1.17.0+rocm10.2.amd0`. The installed `warp/bin` matches the wheel members (`unzip -p`, sha256): `warp.so` `e02f2cd0aa9c5e9d434968ae5d8685c4d039bb73b7bb1dc50d9e8351f798885c` (17,890,216 bytes, as recorded for the release wheel), `warp-clang.so` `128b34c934c43bcc54de2bf37065609069f39f70a9f05a7e97245fb4d456fc09` (69,145,856), `warp.so.rocm` `\n10.2.0\n` (8 bytes). No banner or version print from Python: without the `rocm` package the import cannot load HIP.

**For jeff:** free space on the mi300 host (about 8 GB covers the venv, pip's temporary files and the kernel cache), then re-dispatch this job unchanged. The plan for the rerun stays as requested: `--maxjobs 16` (the 01543347 validation's value on this host), one GPU, full default suite and `--warp-debug -p "test_tile*.py"`. Compare the tile run with that validation's one-GPU tile runs (798, OK, skipped=13). The 01543347 validation ran the full suite only on two GPUs (12802), so for the full suite the one-GPU comparison is Phase 3's 8744 tests (gfx1100, `4c51188a`) and 8742 (gfx950).

## Release wheel suite (linux-gfx1100), 3f1041ff

Requested by jeff Daily on 2026-12-17: run the full suite from the exact Linux release wheel ("Release wheel (Linux), 01543347"), following warp-1.16's "Release wheel suite (linux-gfx1100), 836a2c1e". Release evidence at the validated head. Fleet job `rx7900-20261216-181633-warp117-relsuite-prompt`; `orient.sh` was used only to sync. No lock was taken, no platform state changed, there was no fork change (no warp clone in this job) and no GitHub write. One Radeon Pro W7800 48GB (gfx1100, wave32). **Result: pass.** The full suite ran 8744 tests, OK (skipped=134): 8610 pass, 0 fail, 0 error. The debug-mode tile run ran 798, OK (skipped=13). Neither known intermittent appeared. As extra evidence, their one-GPU forms passed when run alone 3 times.

### Wheel and install
- `sha256sum /var/lib/jenkins/fleet/shared/warp117-release/warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` printed `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486`, the expected value (44,287,641 bytes). The file was used in place: not copied, rebuilt or modified.
- Fresh job-private venv `$FLEET_VENV/wheel-suite` (Python 3.11.17, `python -m venv`; the fleet guard refuses pip into a venv outside `$FLEET_VENV`). Install: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,device-gfx1100]==10.2.0" numpy==1.26.4 usd-core "blosc>=1.11.1" "matplotlib>=3.7.5" "pillow>=10.4.0" "psutil>=7.1.0" "pyglet>=2.1.9" ml_dtypes`, then `pip install --no-deps <wheel>`. `pip check` was clean. Versions: warp-lang 1.17.0+rocm10.2.amd0; rocm, rocm-sdk-core, rocm-sdk-libraries and rocm-sdk-device-gfx1100 10.2.0; numpy 1.26.4; usd-core 26.11; matplotlib 3.11.2; Pillow 13.0.0; psutil 7.2.2; blosc 1.11.4; pyglet 2.1.19; ml_dtypes 0.5.4. No rocm-sdk-devel, torch or JAX.
- From a cwd outside any checkout, with `python -I`: `importlib.metadata.version("warp-lang")`, `warp.__version__` and `warp.config.version` all print `1.17.0+rocm10.2.amd0`, and `warp.__file__` is in the venv's site-packages. Installed `warp/bin` against the wheel members (`unzip -p <wheel> warp/bin/<f> | sha256sum`): `warp.so` `e02f2cd0aa9c5e9d434968ae5d8685c4d039bb73b7bb1dc50d9e8351f798885c` (17,890,216 bytes) on both sides, `warp-clang.so` `128b34c934c43bcc54de2bf37065609069f39f70a9f05a7e97245fb4d456fc09` (69,145,856) on both sides, and `warp.so.rocm` `4d83404a...74d8` = `\n10.2.0\n`. Banner: "Warp 1.17.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", `"cuda:0" : "AMD Radeon Pro W7800 48GB" (45 GiB, gfx1100, mempool enabled)`, PCI `23:00`. A 2^20-element array round trip on cuda:0 returned exact values.

### Environment
- The dispatcher pin `HIP_VISIBLE_DEVICES=2` was kept. HIP device 2 is PCI `23:00.0`, which is **amd-smi GPU 0**; amd-smi GPU 2 (`43:00.0`) carried another container's process, so it is not the pinned card. Before and after every run, `amd-smi process -g 0` showed "No running processes detected", and this is logged at the top and bottom of each run log. Each run had `ulimit -c 0`, a fresh empty `WARP_CACHE_PATH` under `/tmp` (deleted afterwards), no `PYTHONPATH` and a `timeout -k 60` backstop (it never fired). Runs went one at a time through `utils/timeit.sh warp-1.17 test`, with `MOAT_PYTHON` set as 1.16 needed. Host load average was 10.6 at the start and 23 at the end of the full run (other jobs on the host).

### Runs
| run | result |
|---|---|
| `python -I -m warp.tests -s autodetect --maxjobs 8 --junit-report-xml full.xml` | **Ran 8744 tests in 830.8 s, OK (skipped=134)**; junit: 8610 pass, 134 skip, 0 fail, 0 error |
| `python -I -m warp.tests -s autodetect --warp-debug -p "test_tile*.py" --maxjobs 8` | **Ran 798 tests in 369.1 s, OK (skipped=13)**, 0 `Warp CUDA error` lines |

- `--maxjobs 8` matches "Validation 2026-12-16 (linux-gfx1100, validator), 01543347". That validation ran the full suite on two GPUs (12814), so per-id comparisons used two references. The first is its `full2.xml`. The second is this host's one-GPU full suite from "Phase 3 check (linux-gfx1100), 4c51188a" (8744, skipped=139), whose junit is still on the host.
  - Against the one-GPU `4c51188a` junit, the same 8744 test ids appear, none only on one side. The only status differences are 5 `TestGradDebug` plotting tests that were skipped there for "Requires Matplotlib" and pass here, because this venv has matplotlib. That accounts for 139 -> 134.
  - Against the validation's two-GPU `full2.xml`, no id is new here. The 4070 ids missing here are its `cuda_1` and cross-device cases. 17 shared ids differ in status: the 5 matplotlib passes, 3 `test_copy_large_stride_*` "Insufficient free memory" skips (also skipped at `4c51188a`), and 9 cases that need two devices and skip here (multi-GPU, peer and mempool access, the two-AMD-GPU current-device case).
  - Debug tile run against the validation's `tile_dbg.xml`: identical, with 798 ids, 785 pass, 13 skip and no status difference. Skips: 8 + 1 MathDx, and 4 that need over 64 KiB of shared memory (66688 x2, 66816, 67584 bytes).
- The full suite logged 13 `Warp CUDA error` lines, the expected one-GPU set: 7 x 906 legacy-stream capture refusals, 3 x 719 and 2 x `1: invalid argument` (expected-failure launch tests), and 1 x `2: out of memory` (the allocation-cache OOM test). Neither log had a traceback, segfault, error 700, `wp_cuda_stream_is_blocking` or `radix_sort_pairs_device` line.
- Known intermittents: none appeared in the suite. All 2373 `test_async` cases passed (1885 of them pool-off), all 8 radix `*bit_range*` cases passed, and `test_devices_can_access_self_cuda_0` and `test_array_runtime_zero_step_{cpu,cuda_0}` passed. The once-seen case `test_devices_can_access_self_cuda_1` does not exist on one GPU. The #16355 ids named earlier in these notes are `Stream1` two-device variants, which a one-GPU run does not generate (`unittest` reports them as `_FailedTest`, not loaded). As extra evidence, the one-GPU forms were run alone 3 times, each time with `python -I -m unittest -k '*_d2d_*PoolOff*' warp.tests.cuda.test_async` (Ran 1392, OK, 0 error lines, 29-32 s) and `-m unittest warp.tests.test_devices.TestDevices.test_devices_can_access_self_cuda_0` (OK). All 6 runs passed.
- Time: the largest summed testcase times were TestFemExamples 466.9 s, TestFemShape 274.2 s and TestTileMatmul 229.4 s. The full run took 830.8 s, against 655.1 s at `4c51188a` on a quieter host.

### Cleanup
Every process exited on its own and nothing was killed. No `wpcache` directory is left under `/tmp`. Logs, junit XMLs, `run.sh` and `cmp.py` are in `<job>/rwrun/` (container-local). The venv `$FLEET_VENV/wheel-suite` was kept with the job.

## Release wheel suite (linux-gfx942), 3f1041ff

2026-12-17, requested by jeff Daily: the rerun of the attempt above that host disk space blocked (that section's "For jeff" plan, unchanged). It follows warp-1.16's "Release wheel suite (linux-gfx942), 836a2c1e" and runs the full suite from the Linux release wheel ("Release wheel (Linux), 01543347"). Fleet job `mi300-20261216-214752-warp117-relsuite-prompt`; `orient.sh` was used only to sync. No lock was taken, no platform state changed, there was no fork change (no warp clone in this job) and no GitHub write. The host now has 520 GB free. One AMD Instinct MI300X (`gfx942:sramecc+:xnack-`, 192 GiB), amdgpu 6.16.13.

**Result: pass, with two known intermittents.** The full suite ran 8742 tests: FAILED (failures=2, skipped=152). Both failures are recorded gfx942 intermittents under suite load: one #16355 pool-off async copy and one radix-sort partial-bit-range subtest. Each passed alone 3 of 3 times, and so did its whole group (below). The debug-mode tile run ran 798 tests, OK (skipped=13), with the same ids and statuses as the 01543347 validation's one-GPU tile runs.

### Wheel and install
- `sha256sum /var/lib/jenkins/fleet/shared/warp117-release/warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl` printed `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486`, the expected value (44,287,641 bytes). The file was used in place, not copied or modified.
- Fresh job-private venv `$FLEET_VENV/wheel-suite` (Python 3.11.17, `python3 -m venv`). Install: `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx942]==10.2.0" numpy==1.26.4 usd-core pillow` (1.16's gfx942 extras), then `pip install --no-deps <wheel>`. `pip check` was clean. Versions: warp-lang 1.17.0+rocm10.2.amd0; rocm, rocm-sdk-core, rocm-sdk-libraries and rocm-sdk-device-gfx942 10.2.0; numpy 1.26.4; usd-core 26.11; Pillow 13.0.0. No devel package, torch, JAX, matplotlib, psutil or ml_dtypes.
- With `python -I` from a cwd outside any checkout: `importlib.metadata.version("warp-lang")`, `warp.__version__` and `warp.config.version` all print `1.17.0+rocm10.2.amd0`, and `warp.__file__` is in the venv's site-packages. The installed `warp/bin` was checked against the wheel members (`unzip -p <wheel> warp/bin/<f> | sha256sum`). `warp.so` is `e02f2cd0aa9c5e9d434968ae5d8685c4d039bb73b7bb1dc50d9e8351f798885c` (17,890,216 bytes) on both sides, `warp-clang.so` is `128b34c934c43bcc54de2bf37065609069f39f70a9f05a7e97245fb4d456fc09` (69,145,856) on both sides, and `warp.so.rocm` is `4d83404a...74d8` (8 bytes) on both sides. Banner: "Warp 1.17.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", `"cuda:0" : "AMD Instinct MI300X HF" (192 GiB, gfx942:sramecc+:xnack-, mempool enabled)`. A 2^20-element array round trip on cuda:0 returned exact values.

### Environment
- The dispatcher pin `HIP_VISIBLE_DEVICES=2` was kept. HIP device 2 is PCI `38:00` (`Device.pci_bus_id`), which is amd-smi GPU 2. Before the first run it showed no process, 0 % GFX and 283 MB VRAM used. `amd-smi process -g 2` printed "No running processes detected" at the start and end of every run (logged in each run log).
- Every run used `ulimit -c 0`, a fresh empty `WARP_CACHE_PATH` under `/tmp` (deleted afterwards), no `PYTHONPATH`, `python -I` and a `timeout -k 60` backstop that never fired. Runs went one at a time through `<job>/rwrun/run.sh <label> <timeout> <python args>` (not committed); the two suites also ran under `utils/timeit.sh warp-1.17 test`. Host load average was 1.2 at the start of the full run and 12.9 at its end (other jobs on the host), and 21.5 at the end of the tile run.
- A first start of each suite was stopped by hand within seconds and restarted, because the agent harness's 10-minute limit on background commands was too short for the suite. No result came from those starts.

### Runs
| run | result |
|---|---|
| `python -I -m warp.tests -s autodetect --maxjobs 16 --junit-report-xml full.xml` | **Ran 8742 tests in 454.7 s, FAILED (failures=2, skipped=152)**; junit: 8588 pass, 152 skip, 2 fail, 0 error |
| `python -I -m warp.tests -s autodetect --warp-debug -p "test_tile*.py" --maxjobs 16 --junit-report-xml tiledbg.xml` | **Ran 798 tests in 323.9 s, OK (skipped=13)**, 0 `Warp CUDA error` lines |

- `--maxjobs 16` is the value "Validation 2026-12-16 (linux-gfx942, validator)" used on this host. That validation ran the full suite only on two GPUs (`full1.xml`, 12802). Its one-GPU runs were the default-mode tile runs on each card (`tile_g0.xml`, `tile_g1.xml`: 798, OK, skipped=13).
- Full suite against the validation's `full1.xml` (per id, junit): no id is new here. All 4060 ids missing here are two-device variants: 2870 `cuda_1`, 1160 `TestAsync` `Stream1`, and 30 `TestCopy` `cuda1` cases. Of the shared ids, 19 differ in status. Two are the failures below. Nine need two devices and skip here: three `TestMultiGPU` and two `TestCustomAllocator` cases, the peer and mempool-access cases in `TestPeer`, `TestHipAllocCache` and `TestUnifiedMemory`, and the two-AMD-GPU `TestModuleParallelLoad` case. Five `TestBf16MlDtypes` cases skip because ml_dtypes is not installed, and three `test_copy_large_stride_*` cases skip because psutil is not installed; both packages were in the validation venv but are not 1.16's extras.
- Against the gfx1100 one-GPU run of this wheel (8744), gfx942 runs 2 fewer tests, the same offset as 1.16 (8428 against 8430) and as Phase 3 on gfx950 (8742).
- Debug tile run against the validation's `tile_g0.xml`: identical, 798 ids, 785 pass, 13 skip, no status difference. Skips: 8 + 1 MathDx and 4 that need over 64 KiB of shared memory (66688 x2, 66816, 67584 bytes).
- The full suite logged 13 `Warp CUDA error` lines, the expected one-GPU set (the same as 1.16's gfx942 wheel run and this wheel's gfx1100 run): 7 x 906 legacy-stream capture refusals, 3 x 719 and 2 x `1: invalid argument` (expected-failure launch tests), 1 x `2: out of memory` (the allocation-cache OOM test). No segfault or core. The only tracebacks besides the two failures are multiprocessing semaphore-cleanup warnings at shutdown.
- Skips (152, junit): 35 no suitable devices, 21 + 5 + 2 + 2 + 1 + 1 conditional-node and pause/resume, 10 JAX too old, 8 + 1 MathDx, 7 + 3 + 1 one-GPU, 6 + 3 + 1 + 1 + 1 + 1 + 1 mempool and peer access, 5 ml_dtypes, 5 Matplotlib, 3 psutil, 3 warp-clang ASan, 4 shared memory over 64 KiB, 2 NVRTC two archs, 2 CPU memory access, 2 torch absent, and 15 single carried HIP, CPU-only and Windows-only skips.
- Time: the largest summed testcase times were TestFemExamples 412.2 s, TestLarge 278.3 s, TestFemShape 247.1 s and TestCoreExamples 233.1 s. The full run took 454.7 s, against 469.9 s for 1.16's gfx942 wheel run.

### The two failures (known intermittents)
- `TestAsync.test_copy_s2c_d2d_SrcPoolOff_DstPoolOff_NoStream_NoGrad_Graph_AccessDstSrc`: 124928 of 1000000 elements (12.5 %) wrong in a pool-off destination, with the values otherwise correct. This is the #16355 signature (`hip-mi300-xcd-lost-writes-after-free-realloc`), the same count as porting session 1's case. Alone, 3 runs (`python -I -m unittest -v warp.tests.cuda.test_async.TestAsync.<name>`): OK each time. As extra evidence, `python -I -m unittest -k '*_d2d_*PoolOff*' warp.tests.cuda.test_async` was run 3 times: Ran 1392, OK, 0 error lines, 17-25 s each.
- `TestUtils.test_radix_sort_pairs_float_bit_range_cuda_0`, subtest float32 `count=2097155, begin_bit=16, end_bit=32`: 236 of 2097155 values (0.011 %) out of place, all still valid indices. This is the radix partial-bit-range intermittent under load: the float32 `count=2097155` subtest recorded on gfx942 for 1.15 and 1.16 and on gfx1201. Alone, 3 runs (`python -I -m unittest -v warp.tests.test_utils.TestUtils.test_radix_sort_pairs_float_bit_range_cuda_0`): OK each time. As extra evidence, the whole bit-range group (`python -I -m unittest -k '*bit_range*' warp.tests.test_utils`) was run 3 times: Ran 8, OK each time. It did not reproduce alone, so by the "For validators" rule it is not a finding against 1.17's sort scratch rewrite.
- The suite-load `can_access` case: `test_devices_can_access_self_cuda_1` does not exist with one GPU. Its one-GPU form passed in the suite and passed alone 3 of 3 times (`python -I -m unittest -v warp.tests.test_devices.TestDevices.test_devices_can_access_self_cuda_0`).

### Cleanup
Every process exited on its own; nothing was killed apart from the two harness-limited starts above, and the cache directory of each was removed. No `wpcache` directory is left under `/tmp`. Logs, junit XMLs, `run.sh` and `cmp.py` are in `<job>/rwrun/` (container-local). The venv `$FLEET_VENV/wheel-suite` was kept with the job.

### Windows warp.dll size versus 1.16 (coordinator, 2026-12-17)
1.17's warp.dll is 14,472,704 bytes against 1.16's 24,096,768. The device code is the same size: both hold 13 CCOB bundles, 6,468,398 compressed bytes in 1.17 against 6,559,121 in 1.16. The whole difference is in `.rdata` (0x383000 against 0xC91000): 1.16's DLL carries one 9,437,362-byte run of zero bytes, and 1.17's has no zero run of 4 KiB or more. zlib-compressed, the two DLLs are 7.87 MB and 7.99 MB. So 1.17 lost a zero-filled block that 1.16 stored in the file, not code or kernels. The wheel's checks and the smoke test pass, so this needs no change.

## Surface accounting at 01543347

2026-12-17, coordinator, requested by jeff Daily before the fork review PR. `surface.json` had 68 entries in `owed` with a placeholder reason. 66 moved to `covered`, each with evidence citing a section of these notes by heading: the four "Validation 2026-12-16 ... 01543347" sections, "Release wheel (Linux|Windows), 01543347", the passing "Release wheel suite (linux-gfx942), 3f1041ff" rerun and "Release wheel suite (linux-gfx1100), 3f1041ff", Porting sessions 1-8, the CUDA compile checks (mi355), "CUDA GPU check of the fork at 4c51188a", the Phase 3 checks, both Reviews and the rulings. Where the evidence predates 01543347 (gfx950 and gfx1100 Phase 3 at 4c51188a, GL interop at 07ebc0ac, the V100 run at 4c51188a), the entry says why it still holds: the later commits are comments or Windows-HIP-only code, per the CUDA compile checks at e2000a04, 17dcc9e6 and 01543347 and the two Reviews. Stated limits inside the entries: `test:nvidia-libmathdx` (the V100 ran the files the shared-code change touched plus all tile tests and test_cluster_dim; test_kernel_attributes, test_module_parallel_load and test_module_aot were not run on NVIDIA, their CUDA assertions unchanged per the review), `test:cpu-regression` (pristine comparison at a4494aa9, CPU-only suite OK at 01543347 without a pristine rerun), and the texture entries (gfx90a, an extra platform, not run).

Two stay `owed` because no section of these notes re-checks them at the 1.17 head:
- `packaging:release-tag-workflows`: no `tags:` trigger grep or read of 1.17's new `ci.yml` `refs/tags` conditions and `changelog.yml` is recorded (plan section D).
- `feature:cmake-build-hip`: the optional CMake build's configure-time stop (`warp_check_rocm_only_host` before `project()`) is not shown on a ROCm-only host after the merge (plan, Build classification).

`surface.py check warp-1.17`: fully accounted for. `moatlib.py pr-ready warp-1.17`: PR-ready=False, blocking only on those two owed entries.

## Last two surface items at 01543347 (coordinator, 2026-12-17)

- **Workflows (`packaging:release-tag-workflows`).** `.github/workflows` at `015433477f22` (9 files): the only `tags:` trigger is `draft-release.yml` (`push: tags: 'v*'`), whose job is gated `if: github.repository == 'NVIDIA/warp'`, so the fork's `v1.17.0-amd0` tag starts no job. `ci.yml` (push to `main`/`release-*`, `workflow_call`, `workflow_dispatch`, a schedule gated to NVIDIA/warp), `codeql.yml` (`main`/`release-*`), `sphinx.yml` (`main`/`release-[0-9]*.[0-9]*`), `pr.yml` and `changelog.yml` (`pull-request/[0-9]+`) and `build-warp-cpp-test-env-image.yml` (`main`, gated to NVIDIA/warp) do not match `release/1.17.0.amd0`; the `refs/tags` conditions in `ci.yml` and `sphinx.yml` sit in workflows no tag push triggers. Same result as 1.16's review.
- **CMake (`feature:cmake-build-hip`).** `warp_check_rocm_only_host()` is still called before `project(... CUDA)` (`CMakeLists.txt:45`, `tools/cmake/WarpDependencies.cmake:106`). On the laptop, with no `nvcc` on PATH, `CUDA_PATH`/`CUDA_HOME`/`CUDACXX` unset and the ROCm 10.2 SDK venv first on PATH, `cmake -S <src at 015433477f22> -B <tmp> -G Ninja` stops at configure with "No CUDA Toolkit was found, but ROCm was (...rocm-sdk.exe). The CMake build supports NVIDIA GPUs and CPUs only; build Warp for AMD GPUs with build_lib.py ...". The release notes keep 1.16's sentence.

## Evidence session (linux-gfx1250, evidence only): 01543347, default and strict mode

2026-12-17, requested by jeff Daily under "Ruling on plan Q4 (jeff, 2026-12-10): the gfx1250 hold applies": one gfx1250 run at the final head `015433477f221ca798ea0d8608a981a6c0f31249`, default and strict modes, on the shared MI450 host, repeating warp-1.16's "Evidence session (linux-gfx1250, evidence only): 27b3dd28, default and strict mode" adapted to 1.17. Evidence only: orient run only to sync (on `port/warp-1.17`), no lock taken, no platform state changed, nothing pushed to the fork (clone push URL `DISABLED`, `protect-fork warp-1.17`), no GitHub write, nothing filed, no source change. The dispatcher set no `HIP_VISIBLE_DEVICES`; the host has one GPU and `sudo fuser -v /dev/kfd` showed no holder at the start. Every GPU run pinned `HIP_VISIBLE_DEVICES=0` and `ulimit -c 0`, and every step first checked that no `/dev/kfd` holder belonged to anything but this job (`idle_wait.sh`, refusing rather than waiting); no foreign holder appeared. Scripts: `notes-evidence-gfx1250-scripts.md`.

**Verdict for jeff.** Nothing found here points at the port. **The device stall that stopped all three 1.16 full suites (and 1.14's and 1.15's) did not occur: four full suites ran to completion, two per mode**, on firmware that has changed since 1.16 (below). Every test passes on gfx1250 in strict mode except `example_torch` (torch has no strict code objects, as on 1.14-1.16). In default mode the ROCm translator's `s_set_pc_i64` defect, the same one as 1.14-1.16, now fails three tests instead of one: fem `test_deformed_geometry_cuda_0` as before, and the `optimization_level=0` subtests of `test_texture2d_array_cuda_0` and `test_texture3d_array_cuda_0`, which 1.17 extended to two optimization levels (porting session 4, C.4). Both texture tests pass in strict mode and on every other platform. One once-seen failure, upstream's `test_tape_copy_adjoint_stream_cuda_0` in default run 2 (gradient 4 instead of 3), did not reproduce in 1,120 further tries, alone and under load.
- For the release: by jeff's 1.15 rule, MI450 host failures (translator defects, hangs) stay out of the release notes. Nothing here is a port defect to fix.

### Setup
- Fork `AMD-Ecosystem/warp` `release/1.17.0.amd0` cloned to `projects/warp-1.17/src` (`GIT_LFS_SKIP_SMUDGE=1`), `git rev-parse HEAD` = `015433477f221ca798ea0d8608a981a6c0f31249`, `git lfs install --local --skip-repo`, `git lfs pull`, `git lfs fsck` OK, LFS `pre-push` removed, push URL `DISABLED`, `protect-fork warp-1.17`. Integrity: `git status --porcelain --untracked-files=no` empty after the build and at the end.
- Job venv (`$FLEET_VENV`, Python 3.11.17): `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[devel,device-gfx1250]==10.2.0" "torch[device-gfx1250]==2.15.0+rocm10.2.0" numpy==1.26.4 usd-core py-spy` (1.16's command plus py-spy), `rocm-sdk init`; `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000; torch 2.15.0+rocm10.2.0, numpy 1.26.4, usd-core 26.11, py-spy 0.4.4. (The venv's image-linked ROCm 10.1.0 device packages remain installed beside; pip warns about them, nothing loads them.)
- Build (`build.sh` under `utils/timeit.sh warp-1.17 compile`, 46.8 s): `python build_lib.py --rocm-path "$(rocm-sdk path --root)" --hip-arch gfx1250,gfx1250-strict -j 128 --no-rocm-rpath`, "Warp build succeeded", 60 `warning:` lines (1.16: 59). 15 `--offload-arch=gfx1250` and 15 `--offload-arch=gfx1250-strict` in the log; `.hip_fatbin` of `warp.so` split at the `CCOB` magic (`split.py`): 13 bundles, each listing (`clang-offload-bundler --list`) `hip-amdgcn-amd-amdhsa--gfx1250`, `hip-amdgcn-amd-amdhsa--gfx1250-strict` and the host entry. `readelf -d warp/bin/warp.so`: NEEDED `libamdhip64.so.7`, `libhiprtc.so.7`, libm, libc, ld-linux; RUNPATH `[$ORIGIN]`.
- Every test ran from a scratch directory outside the tree with `PYTHONPATH=<clone>` (asserted against `warp.__file__`) and a fresh `WARP_CACHE_PATH` per run, as on 1.15 and 1.16.

### 1. Host facts, banner, device checks
- One GPU: amd-smi `TARGET_GRAPHICS_VERSION gfx1250`, "AMD Radeon Graphics", device id 0x75c1; amdgpu driver 7.2.4.31300009, kernel 6.14.0-37-generic, amd-smi 27.1.0 (all as 1.16). **Firmware changed since 1.16's session**: CP_MEC1 2650 (1.16: 2630), SDMA0 9342262 (8992071), TA_RAS 1B.44.00.0C (1B.44.00.0B); PM 02.125.20.00 and VCN 09.10.D0.1A unchanged.
- Banner: `Warp 1.17.0+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17` / `"cuda:0" : "AMD Radeon Graphics" (432 GiB, gfx1250, mempool enabled)`; strict mode (`HSA_DISABLE_GFX12_STRICT=0`): `(432 GiB, gfx1250-strict, mempool enabled)`.
- `dev.py` (fresh cache each): default mode: allocation-cache flags True, five alloc/free cycles of 4 MiB and of 1000 B each return one pointer, a JIT kernel and the library's radix sort are correct, kernel `wp___main___8c14237.gfx1250.hsaco` with ELF flags `0x449, gfx1250, sramecc`. With `WARP_ENABLE_HIP_ALLOC_CACHE=0`: flags False, the reused pointer is a pool address. Strict mode: same results, kernel `.gfx1250-strict.hsaco`, flags `0x4eb, gfx1250-strict, sramecc`. Same as 1.16.
- Translator: with `HSA_HOTSWAP_VERBOSE=1`, `[hsa-hotswap-rj] installed eager gfx1250 B0-to-A0 hook` and `outcome=translated` per code object (the library's object is now 7,715,712 bytes, `changed=4215`; 1.16: 8,203,552, `changed=4453`); `dev.py` alone logs 1238 `synthesized s_endpgm boundary` warnings (1.16: 1320). Strict mode: only the install line, nothing translated.

### 2. Default mode full suite (two runs)
`suite.sh default` = `python -m warp.tests -s autodetect --junit-report-xml suite.xml` (8 processes, 232 suites, 8799 tests), under `utils/timeit.sh warp-1.17 test`, with `stallwatch.sh` dumping `py-spy` stacks if the log stopped growing for 240 s.
| run | result | junit |
|---|---|---|
| default 1 (05:31-05:42) | Ran 8799 tests in 664.2 s, FAILED (errors=3, skipped=138), rc 3 | 8658 pass, 138 skip, 3 not passing |
| default 2 (06:13-06:21) | Ran 8799 tests in 496.1 s, FAILED (failures=1, errors=3, skipped=138), rc 4 | 8657 pass, 138 skip, 4 not passing |

- **No stall, no broken pool, no 719 cascade** in either run; the watcher never fired. `test_tile_load_4d_cuda_0` (the test stuck in two of 1.16's three runs) passed in both, as did the rest of `TestTileLoad`.
- `test_deformed_geometry_cuda_0` (both runs): `[hsa-hotswap-rj] error: translation diagnostic ... severity=error kind=translator-legalization guest_offset=.text+0x3f710 mnemonic=s_set_pc_i64 message=indirect branch or call target recovery is not implemented for relocated kernel text`, `input_bytes=271504`, `Warp CUDA error 209: no kernel image is available for execution on the device (in function wp_cuda_load_module ...)`, `Exception: Failed to load CUDA module 'warp.tests.fem.test_fem_geometry._test_geo_sides_ef646d7e'`. Same offset and size as 1.16.
- **`test_texture2d_array_cuda_0` and `test_texture3d_array_cuda_0` (both runs), new on gfx1250:** the `(optimization_level=0)` subtest fails with the same translator diagnostic at `guest_offset=.text+0x2364`, `mnemonic=s_set_pc_i64`, inputs 256,040 bytes (`sample_texture2d_array_kernel_7dda196f`) and 264,496 bytes (`sample_texture3d_array_kernel_7d08108a`), then error 209 and `Exception: Failed to load CUDA module 'sample_texture2d_array_kernel_7dda196f' (device='cuda:0', block_dim=256, module_hash=7dda196)` (3d: `..._7d08108a`, `7d08108`). The O3 modules of the same kernels (25,328 and 35,056 bytes) translate and pass. `llvm-objdump -d --mcpu=gfx1250` on the O0 objects: 69 `s_set_pc_i64` and 176/186 `s_swap_pc_i64` (unoptimized code keeps its function calls); the O3 objects: 2 and 12. Reproduces alone (`test_texture.py`, section 4). In 1.16 these two test ids existed with one optimization level and passed on gfx1250; 1.17 runs each at O0 and O3 (porting session 4, C.4). Classification: the ROCm translator defect, not the port: strict mode, which loads the same source untranslated, passes both.
- **`test_tape_copy_adjoint_stream_cuda_0` (default run 2 only, once):** `AssertionError: Arrays are not equal ... Mismatched elements: 1048576 / 1048576 (100%) ... x: array([4., 4., 4., ..., 4., 4., 4.], dtype=float32) y: array([3., 3., ...])` at `test_tape.py:829` (`assert_np_equal(x.grad.numpy(), np.full(n, 3.0))`). An upstream 1.17 test (`4cb14232`, "Fix tape-recorded copy adjoint ... [GH-1728]"): a forward `wp.copy` on a non-current stream recorded on a tape, then `tape.backward`; the gradient got the copy adjoint's contribution twice (2 + 1 + 1). It passed in default run 1 and both strict runs. Reruns: `-m unittest -k test_tape_copy_adjoint_stream_cuda_0 warp.tests.test_tape` 10 of 10 OK per mode; `-p test_tape.py` (37 tests) 3 of 3 OK per mode; `tapeloop.py` (the test body in a loop) 200 of 200 correct per mode alone, and 3 x 300 = 900 of 900 correct in default mode while `test_async.py` and `test_large.py` ran beside it (both OK). Not seen on gfx942, gfx1100 or gfx1201 at this head. Unclassified once-seen failure; not chased further (stop rules; no source change in this session).
- `Warp CUDA error` lines otherwise exactly 1.16's expected set in each run: 3 x 719 and 2 x `1: invalid argument` from `wp_cuda_launch_kernel` (block_dim launch-failure tests), 7 x 906 capture refusals, 1 x `2: out of memory` from `alloc_cache_alloc`. 29,536 and 24,474 `synthesized s_endpgm boundary` warnings (1.16: 27,249).
- Skips (138, junit, both runs): 35 no suitable devices, 21 + 2 + 1 conditional graph nodes, 10 JAX too old, 8 + 1 + 1 MathDx, 7 two CUDA devices, 6 + 1 + 1 + 1 mempool access, 5 CUDA conditional-node toolkit gates, 5 Matplotlib, 3 + 1 + 1 peer access, 3 multi-GPU, 3 sanitizer build, 2 + 1 pause/resume, 2 NVRTC architectures, 2 CPU memory access, 3 port CPU-only gates (copies, fills, indexed fill), 2 Windows-only, and 1 each of the opt-in OOM fill, stream priority, rmm, memory-measurement flakiness, CPU-only build, NVRTC not available, AMD target needs the device, thread block clusters, two AMD GPUs for the current-device case, `Requires CUDA`.

### 3. Strict mode (`HSA_DISABLE_GFX12_STRICT=0`, two runs)
| run | result | junit |
|---|---|---|
| strict 1 (05:43-05:58) | Ran 8799 tests in 936.2 s, FAILED (failures=1, skipped=169), rc 1 | 8629 pass, 169 skip, 1 failure |
| strict 2 (06:21-06:30) | Ran 8799 tests in 538.5 s, FAILED (failures=1, skipped=169), rc 1 | 8629 pass, 169 skip, 1 failure |

- The one failure in both: `test_core.example_torch_cuda_0` (`1 != 0 : Failed with return code 1`; the torch wheel has no gfx1250-strict code objects, as on 1.14-1.16). The 31 extra skips against default mode are the torch-backed tests (`Torch is unavailable on Warp device 'cuda:0': AcceleratorError: CUDA error: invalid device function`), as in 1.16.
- **No stall, no 719 cascade.** In strict run 2 the watcher fired once at 06:29:43 (log idle 240 s): one worker waiting on the `example_sph --device cuda:0` subprocess, whose stack (`py-spy dump --native`) was in `rocr::core::InterruptSignal::WaitRelaxed` under `copy` (`context.py:14315`) from `array.numpy` in `Example.render` (`example_sph.py:370`), `GFX_ACTIVITY` 44-66 %. It was not stuck: it finished at about 06:30:31 after 5 min 20 s and passed, and the suite ended 10 s later. The other seven workers were idle at the end of the queue.
- 0 translator diagnostics (nothing is translated in strict mode); `Warp CUDA error` lines the same expected set as default mode.

### 4. Items alone (`items.sh`, each file through `one.sh`, fresh cache, GPU otherwise idle)
The 1.17 port items (plan phases A-C and the review rounds) plus 1.16's list:
| file | default mode | strict mode |
|---|---|---|
| test_kernel_attributes.py (Q2 kernel properties) | Ran 21, OK (skipped=1) | Ran 21, OK (skipped=1) |
| test_cuda_max_registers.py (Q1 register options) | Ran 6, OK | Ran 6, OK |
| test_cuda_smem_spilling.py (Q1) | Ran 8, OK | Ran 8, OK |
| test_launch.py (A.6 launch extent) | Ran 41, OK | Ran 41, OK |
| test_tile_shared_memory.py (A.7 64 KiB messages) | Ran 40, OK | Ran 40, OK |
| test_tile_composite_row.py (C.5) | Ran 32, OK | Ran 32, OK |
| test_tile_low_precision_stack.py | Ran 1, OK | Ran 1, OK |
| test_tile_matmul_strides.py | Ran 12, OK | Ran 12, OK |
| test_utils.py (B.1 capturable sorts, radix bit ranges) | Ran 94, OK (skipped=3) | Ran 94, OK (skipped=3) |
| test_sparse.py (B.2) | Ran 62, OK | Ran 62, OK |
| test_array.py (C.1 zero-step slicing) | Ran 148, OK | Ran 148, OK (skipped=1, torch) |
| test_fabricarray.py (finding 1, struct tile sort) | Ran 32, OK | Ran 32, OK |
| test_bvh.py (finding 2, runtime kind; C.3) | Ran 33, OK | Ran 33, OK |
| test_mesh_query_aabb.py (C.3) | Ran 28, OK | Ran 28, OK |
| test_texture.py (C.4/C.6) | Ran 139, **FAILED (errors=2, skipped=9)**: the two O0 texture-array subtests above | Ran 139, OK (skipped=9) |
| test_module_aot.py | Ran 29, OK (skipped=3) | Ran 29, OK (skipped=3) |
| test_hip_alloc_cache.py (A.5) | Ran 13, OK (skipped=2) | Ran 13, OK (skipped=2) |
| test_streams.py (A.4) | Ran 31, OK (skipped=3) | Ran 31, OK (skipped=3) |
| test_unified_memory.py | Ran 35, OK (skipped=10) | Ran 35, OK (skipped=10) |
| test_volume_write.py | Ran 22, OK | Ran 22, OK |
| test_cluster_dim.py | Ran 18, OK (skipped=9) | Ran 18, OK (skipped=9) |
| test_version.py | Ran 11, OK | Ran 11, OK |
| test_large.py | Ran 17, OK, 206.8 s | Ran 17, OK, 207.7 s |
| test_async.py | Ran 2373, OK, 50.7 s | Ran 2373, OK, 53.0 s |

Times match 1.15's alone figures (test_large 209.6 s, test_async 50.3 s); 1.16's default items ran beside a stuck worker and were slower.

### 5. Against 1.16 on gfx1250 and the 1.17 validations at 01543347
- **1.16 gfx1250 at 27b3dd28**, per test (`cmp116.py`, against 1.16's default-mode junit still in that job's directory on this host): 8471 common ids, 328 only in 1.17 (319 pass, 9 skip in default run 1; new tests in TestTileCompositeRow, TestTemplateLaunchBounds, TestExternalBuild, TestKernelAttributes, TestCodeGen, TestGradDebug, TestTape and others), 3 only in 1.16 (two `TestModuleContamination` function-validation cases and `test_cpu_isa_output_name_differentiation`, removed upstream). Status changes on common ids: 458 not passing in 1.16 (the crashed tile suites of its stalled run) pass in both 1.17 runs; 2 not passing in 1.16 are skips in 1.17 (MathDx gates, which 1.16's broken pool had marked crashed); 2 pass in 1.16 and fail in both 1.17 runs (the texture-array tests above). `test_deformed_geometry_cuda_0` fails in both lines. Strict mode: 1.16's strict per-test result (8299 ok, 1 FAIL `example_torch`, 1 ERROR radix bit-range once) against 1.17's two clean runs: `example_torch` unchanged, the radix test passed in both 1.17 strict runs and alone (`test_utils.py` 94 OK).
- **The stall:** 1.16 3 of 3 full suites (1.15 2 of 2, 1.14 its cascade); 1.17 0 of 4 here, at 8 workers each, with the same driver and ROCm wheels and newer CP/SDMA firmware. Whether the firmware or the 1.17 code made the difference is not established; nothing in the port's 1.16-to-1.17 delta touches the copy or synchronization paths the stuck 1.16 processes were waiting in.
- **gfx942 at 01543347** (two GPUs, 12802, failures=1, `test_devices_can_access_self_cuda_1`, a once-seen suite-load case), **gfx1100 at 01543347** (two GPUs, 12814, OK) and **gfx1201 at 01543347** (8744 per card, OK at `--maxjobs 3`): their junit XMLs stayed on those hosts, so the comparison is against their recorded failure lists. None of their failures occurred here (test_devices has no second device here). The texture-array tests pass there at both optimization levels (gfx942 through the software sampler, gfx1100 and gfx1201 on hardware handles) and pass here in strict mode, so the gfx1250 default-mode failure is the translator. `test_tape_copy_adjoint_stream` is not recorded as failing on any of them. The gfx1250 count (8799) is above the one-GPU 8744 of gfx1201 by the torch-backed tests and the optional packages installed here.

### 6. Classification
- **`s_set_pc_i64` translation failure (default mode only): ROCm translator**, unchanged since 1.14 (warp-1.14 item 5 has the HIP reproducer). It now hits three test modules: fem `test_deformed_geometry` (as before) and the new O0 builds of the 2-D and 3-D texture-array samplers (larger, call-heavy unoptimized code). Not the port.
- **`example_torch_cuda_0` (strict mode): PyTorch wheel environment**, no strict code objects.
- **`test_tape_copy_adjoint_stream_cuda_0` (default run 2, once)**: unclassified once-seen failure in an upstream test; 0 of 1,120 reproductions alone and under load, in either mode.
- **The device-level stall of 1.14-1.16**: did not occur in 4 full suites. Not reclassified: the change in firmware since 1.16 is a candidate, unproven.

### Deferral `rocm-gfx1250-a0-translator-failures` (warp-1.14's; not edited)
Still only the `s_set_pc_i64` module-load failure, now with two more 1.17 modules affected (the O0 texture-array samplers), on the same driver and the ROCm 10.2.0 wheels. Whether to file it is jeff's call.

### Processes and cleanup
Every PID started is in the job's `agent_space/f/pids.txt` (container-local). Nothing was stopped or killed in this session: every run ended on its own, and the one watcher alert (strict run 2, `example_sph`) cleared without intervention. No process of this job holds `/dev/kfd` at the end (`sudo fuser -v /dev/kfd` empty). Logs, junit XMLs, stall stacks and kernel caches stay in the job directory's `agent_space/f/run/` until the job is cleaned.

## Released: v1.17.0-amd0 (2026-12-17)

- Review PR https://github.com/AMD-Ecosystem/warp/pull/48 approved by jeff (`/moat approve 015433477f22`); `upstream.py --finish-release --apply --name warp-1.17` pushed the annotated tag `v1.17.0-amd0` at `01543347`, closed PR 48 unmerged and froze `release/1.17.0.amd0`.
- Draft release "Warp 1.17.0 for AMD GPUs" created by jeff with the approved notes (`agent_space/release-1.17/release-notes.md`); `upstream.py --release-assets --apply` through the mi300 host attached both wheels, GitHub's digests matching the approved body: Linux `3f1041ff...3486` (44,287,641 bytes), Windows `6344220c...1263` (39,720,838 bytes).
- Published by jeff 2026-12-17T18:50:07Z, marked latest: https://github.com/AMD-Ecosystem/warp/releases/tag/v1.17.0-amd0. Both install URLs in the notes were downloaded afterwards without credentials; size and sha256 match.
