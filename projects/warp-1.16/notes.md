# warp-1.16 notes

## Intake (2026-12-04)

Release line of NVIDIA/warp for upstream's `release-1.16`, depending on `warp-1.15`. Jeff Daily ruled on 2026-12-04, after the warp-1.15 release: "I don't want new releases of Warp just when new ROCm versions come out." A release tag changes only when the source changes. When a new ROCm minor comes out, each live line is validated at its released commit on that ROCm; a pass adds that ROCm's wheels to the existing release once jeff approves the files (names and sha256), and a needed source fix is a real patch release (`v1.16.0-amd1`). warp-1.14 and warp-1.15 (tags `+rocm10.2.0`) are left alone for now; this line establishes the procedure.

Recorded (`--by jeffdaily`, from that ruling): `set-fork-url https://github.com/AMD-Ecosystem/warp`, `set-fork-branch release/1.16.0.amd0`, `set-delivery fork-release --tag-format v{version}-amd{rev}` (first tag `v1.16.0-amd0`, no ROCm version in it), `set-license-spdx Apache-2.0` (evidence LICENSE.md on `release-1.16`). `mirror-branch` created `release-1.16` and `release/1.16.0.amd0` in the fork, both at upstream's `d331b0a61e74`.

For the planner:
- Carry the 1.15 port onto 1.16 the way 1.15 carried 1.14 (merge `release/1.15.0.amd0`, with the take-up and base rulings of the development-line project still binding).
- No ROCm version in the source: `VERSION.md` and `warp/config.py` carry upstream's `1.16.0`; `setup.py` stamps the wheel's local label `+rocm<X.Y>` and the `rocm>=X.Y,<X.Y+1` pin from the build's `.rocm` marker instead of refusing a mismatch with `VERSION.md` (1.15's `get_rocm_requirement`). Decide how `wp.config.version` and the banner report the build's ROCm so they agree with the wheel metadata.
- The Windows `warp.dll` imports `hiprtc0717.dll` by name (ROCm 10.2's HIP 7.17), so each ROCm minor needs its own Windows build; Linux imports only `libamdhip64.so.7` and `libhiprtc.so.7`.
- The review PR body lists every release file in backticks with its sha256 on one line, which `upstream.py --release-assets` requires.


## Intake screen and planning (2026-12-04, windows-gfx1151 host, intake and planner)

Intake: a release line of an already-adopted fork, so the screen is a formality. `set-intake warp-1.16 fork` (duplicate effort: the previous line `release/1.15.0.amd0`, this project's dependency; viable yes), then `screened` (the fork exists, so no `awaiting-fork`). `utils/licenses.py scan-nvidia warp-1.16` on the fork clone: the same 4 licence-notice files as 1.14 and 1.15 (`README.md`, `licenses/cuda-LICENSE.txt`, `licenses/libmathdx-LICENSE.txt`, `licenses/nanovdb-LICENSE.txt`), no proprietary source. Git LFS: the clone carried LFS's `pre-push` (git-lfs 3.7.1 on this host); moved to `.git/hooks/pre-push.lfs-original`, then `protect-fork warp-1.16` installed the fork guard. 1.16 adds no LFS-tracked file.

Planning: lock taken with `set-state warp-1.16 windows-gfx1151 planning` (`MOAT_PLATFORM=windows-gfx1151`; `detect_arch.sh` finds no hipInfo here). Fork clone `projects/warp-1.16/src` (clone of AMD-Ecosystem/warp with `GIT_LFS_SKIP_SMUDGE=1`, `--reference` the warp-1.15 clone then `--dissociate`; local `release-1.15`, `release-1.16`, `release/1.15.0.amd0`). No build or GPU run.

Finding that changes the record: upstream's `release-1.16` (and so the fork's `release-1.16` and `release/1.16.0.amd0`, both at `d331b0a61e74`) is already **1.16.1** (`VERSION.md`, CHANGELOG `[1.16.1] - 2026-08-24`); upstream tags `v1.16.0` at `86ec8b78` and has no `v1.16.1` tag. The tag the tooling derives from the branch name is `v1.16.0-amd0`. Plan Q1 asks jeff to choose (recommendation: rename the port branch to `release/1.16.1.amd0`).

Trial merge (scratch clone `agent_space/trial-warp116`, push URL invalid, never pushed): `git merge --no-commit release/1.15.0.amd0` (at `2f71adb7`, tag `v1.15.0+rocm10.2.0`) straight into `release/1.16.0.amd0` -> 27 conflicting files; after `git merge -s ours release-1.15` (tree identical to `release-1.16`) -> 9: the three version files, three NanoVDB headers 1.16 deleted and the port had edited (delete/modify), and three tests (`test_cluster_dim.py`, `test_streams.py`, `test_graph.py`). Each is listed with its resolution in the plan. `release-1.15`'s 27 commits not on 1.16: 17 cherry-marked `=`, 8 version/changelog, 2 present on 1.16 under other ids (`d3e3e883` = `d76f3fa1`, `09378f90` = `ced43005`).

HIP fact checked on the ROCm 10.2 SDK headers on this host (HIP 7.17, `pt-gloo-win-venv` `_rocm_sdk_devel`): `hipProfilerStart()`/`hipProfilerStop()` are declared (`hip_runtime_api.h:7941, 7949`) and marked deprecated in favour of rocTX (plan Q4).

`surface.json`: `python utils/surface.py generate warp-1.16` (39 CUDA files, 20 components; new in the floor: `test:test_package` from upstream's `tools/llvm/`), extended to 86 components (1.15's ids kept; `packaging:version-1.15.0+rocm10.2.0` replaced by `packaging:version-rocm-independent`; added `packaging:windows-per-rocm-build`, `feature:cuda-profiler-control`, `feature:tile-slicing-strided-matmul`, `test:cuda-profiler`); 74 owed, 10 scoped out by binding rulings (conditional graph nodes, Clang-CUDA JIT, the eight CMake library/option ids under 1.15 Q4 (b)), the two cuBQL CMake targets removed from the floor as in 1.15; `test:test_package` is owed pending plan Q7. `python utils/surface.py check warp-1.16`: fully accounted for.

Seven questions for jeff are in `plan.md` (Q1-Q7). None blocks the Phase 0 merge, so the stage moves to `planned`; Q1-Q3 must be answered before Phase 0's versioning commit.

## Tag and release naming (jeff, 2026-12-04)

Ruled after "rocm.0" read as a ROCm version to the average reader: the tag names our port's source revision as `v{version}-amd{rev}` (`v1.16.1-amd0`, then `-amd1` for a fix release), matching the port branch `release/<version>.amd<rev>`; the GitHub release title is "Warp <version> for AMD GPUs" (", update N" for a fix release); only the wheel version names ROCm (`<version>+rocm<X.Y>`, stamped at build time). Re-recorded: `set-delivery fork-release --tag-format v{version}-amd{rev} --by jeffdaily`. Plan Q2's options are read against this: the wheel's revision suffix must not reintroduce a ROCm-looking `.0`.

## Ruling on plan Q1 (jeff, 2026-12-04): port 1.16.1

Option (a). Upstream `release-1.16` is 1.16.1 at `d331b0a6` (VERSION.md, config.py and version.h say 1.16.1; upstream has no v1.16.1 tag). Recorded `set-fork-branch warp-1.16 release/1.16.1.amd0 --by jeffdaily`; `mirror-branch` created `release/1.16.1.amd0` on the fork at `d331b0a6`, and the old name `release/1.16.0.amd0` (same commit, no commits of ours) was deleted from the fork after `git ls-remote` showed all three branches at `d331b0a61e74`. First tag `v1.16.1-amd0`; release title "Warp 1.16.1 for AMD GPUs".

## Ruling on plan Q2 (jeff, 2026-12-04): wheel version always carries the revision

Option (b), for every release line: the wheel version is `<VERSION.md>+rocm<X.Y>.amd<rev>` (`1.16.1+rocm10.2.amd0` for the first release, `1.16.1+rocm10.2.amd1` for a fix release tagged `v1.16.1-amd1`), so every wheel maps to exactly one tag. `setup.py` stamps `rocm<X.Y>` from the build's `.rocm` marker; `<rev>` is an integer constant in the port's `setup.py` that a fix release increases. pip orders `rocm10.2.amd0` < `rocm10.2.amd1` < `rocm10.3.amd0`. Recorded for all lines on main in 09e44bae (moat-checkup skill naming rule).

## Ruling on plan Q3 (jeff, 2026-12-04): runtime reports the full label

Option (b). At import `warp/config.py` appends `+rocm<X.Y>.amd<rev>` (ROCm minor from the `.rocm` marker next to the library, `<rev>` from the same constant the wheel uses, so put it where both `setup.py` and `config.py` read it), so `wp.config.version`, `warp.__version__`, the banner, `get_info` and the wheel metadata agree for an installed wheel and a source build. `_verify_library_version` and `wp_init`'s check compare the part before `+` (the native `version.h` keeps upstream's `1.16.1`). The kernel cache directory, named from `wp.config.version`, then separates ROCm minors. Considered and accepted: code that splits `wp.__version__` on dots into integers breaks on the label, as it already does on the released 1.14/1.15 wheels (`1.15.0+rocm10.2.0` in `config.py` and `version.h`) and on `torch.__version__`; PEP 440 comparisons (`packaging`, MuJoCo Warp's `check_version("warp-lang>=...", installed=wp.__version__)`) accept it.

## Ruling on plan Q4 (jeff, 2026-12-07): profiler control is a silent no-op on HIP

Option (c). `wp.cuda_profiler_start`/`wp.cuda_profiler_stop` and `ScopedCudaProfiler` return successfully and do nothing on HIP devices, on Linux and Windows alike; their docstrings say in one sentence that the calls do nothing on AMD GPUs and that `rocprofv3` profiles the whole run. The 1.16 tests check that the calls succeed on HIP rather than skip. Reason: users of Warp should not hit an unsupported API and raise for nothing. Facts behind it: CUDA's `cuProfilerStart`/`Stop` only mark a collection range for an attached profiler (Nsight Systems `--capture-range=cudaProfilerApi`, Nsight Compute `--profile-from-start off`) and succeed as no-ops without one; NVTX is separate (Warp uses it only via `ScopedTimer(use_nvtx=True)` and the optional `nvtx` Python package). ROCm 10.2's `hipProfilerStart`/`Stop` are deprecated and documented to return `hipErrorNotSupported`; rocTX's `roctxProfilerResume(0)`/`roctxProfilerPause(0)` (`librocprofiler-sdk-roctx.so.1`, honoured by `rocprofv3 --selected-regions`) are the equivalent on Linux, but TheRock's Windows wheels ship no rocprofiler-sdk or rocTX (`rocm_sdk/_dist_info.py` gives them no DLL pattern). Precedent: jeff's cupy ruling 2026-11-05 (Windows HIP: no-op returning success), llm.c (`hipSuccess` no-ops), RXMesh (the error turned fatal and hung teardown, so it was guarded out). rocTX region control stays possible later if asked for.

## Plan Q5 settled by tooling (2026-12-07)

No ruling needed: main now records validations of a released commit per ROCm minor and a person's approval of that ROCm's files (`moatlib.py record-rocm-validation`, `approve-rocm-assets`, main `cabeea6f`), and `upstream.py --release-assets` attaches them. This line's first release is ROCm 10.2 only, so Phases 0-6 do not use it.

## Ruling on plan Q6 (jeff, 2026-12-07): the gfx1250 hold applies

Option (a), as for 1.14 and 1.15: the release waits for one gfx1250 run on the shared MI450 host at the final head, default and strict modes, because `gfx1250` and `gfx1250-strict` ship in the wheel. MI450 host failures (translator defects, hangs) stay out of the release notes. The host is shared: use it only when no process holds `/dev/kfd`, and coordinate with the other sessions that announce jobs on it.

## Ruling on plan Q7 (jeff, 2026-12-07): exercise the LLVM SDK tooling once

Option (b). Upstream's new `tools/llvm/` (Conan recipe and `test_package` smoke test for the LLVM/Clang SDK that `warp-clang` links; `build-llvm-sdk.yml` is `workflow_dispatch` only) gets one build and `test_package` run on a ROCm Linux host at the port head, recorded in notes with exact commands, versions and the result, as evidence that nothing in the port disturbs it. It stays CPU-only and outside `build_lib.py`; no HIP change is expected. If it fails for a reason unrelated to the port (Conan or network), record the failure and bring it to jeff rather than working around it.

## Porting session 1 (2026-12-07, linux-gfx942 MI300X, porter): Phase 0, Phases 1-3 on wave64

Requested by jeff Daily. One MI300X (`gfx942:sramecc+:xnack-`, 64 KiB shared memory per block), dispatcher pin `HIP_VISIBLE_DEVICES=6` kept; `ulimit -c 0` on every GPU run; `amd-smi process -g 6` empty before runs. Lock taken with `set-state warp-1.16 linux-gfx942 porting`. Fork commits pushed to `release/1.16.1.amd0` (`d331b0a6..d661b685`), `advance-head` to `d661b685`; integrity clean (`git status --porcelain --untracked-files=no` empty); `jargon.py --port warp-1.16` clean at the head.

### Environment
- Job venv began with ROCm 10.1.0. Installed into `$FLEET_VENV` from `https://stable.repo.amd.com/rocm/whl-next/` (PyPI extra index): `rocm[devel,device-gfx942]==10.2.0`, `usd-core`, then `ruff==0.15.20` and `clang-format==22.1.5` (the versions `.pre-commit-config.yaml` pins); `rocm-sdk init`; `rocm_sdk version` 10.2.0 (HIP 7.17). pip warned only about the stale 10.1.0 `rocm-sdk-device-*` packages.
- Clone: `git clone --branch release/1.16.1.amd0 https://github.com/AMD-Ecosystem/warp projects/warp-1.16/src`, local `release-1.15`, `release-1.16`, `release/1.15.0.amd0` fetched; git-lfs 3.4.1 `git lfs pull` and `git lfs fsck` OK. git-lfs reinstalled its `pre-push` during the pull, so it was removed again before `protect-fork warp-1.16` installed the fork hook (`moat-fork-hook v6`).
- Build (`agent_space/build.sh` under `utils/timeit.sh warp-1.16 compile`): `python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch gfx942 -j 37 --no-rocm-rpath` -> "Warp build succeeded".
- Runs: `agent_space/run.sh <label> <timeout> <python args>` under `utils/timeit.sh warp-1.16 test`, from the source tree (`PYTHONPATH` = the clone), fresh `WARP_CACHE_PATH` per run.

### Commits
| sha | title |
|---|---|
| `67227c65` | Record release-1.15 as superseded by release-1.16 (`merge -s ours`; `git diff release-1.16 HEAD` empty) |
| `45d422df` | [ROCm] Merge the 1.15 HIP port into 1.16 (9 conflicts, exactly the trial's) |
| `9f27775f` | [ROCm] Take the ROCm label of the version from the build (Phase 0 versioning) |
| `9656e745` | [ROCm] Build 1.16's stream flag and profiler calls for HIP (Phase 1) |
| `7b87963d` | [ROCm] Use the bit-scan intrinsics in the volume builder on HIP (Phase 2) |
| `d661b685` | Run test_tile_shared_mem_func on 64 KiB shared-memory devices again (Phase 3) |

Merge resolutions as planned: version files take 1.16's `1.16.1`; the three NanoVDB headers 1.16 deleted are deleted (nothing includes them; `grep` finds only a comment in `NanoVDB.h`); `test_cluster_dim.py` 1.16 docstrings + the port's capability check and NVRTC skip (the docstring wrapped to stay within ruff's 120 columns); `test_streams.py` all three registrations; `test_graph.py` docstring + the port's conditional-graph skip. A first attempt at the merge took 1.16's whole `warp/config.py` and so dropped the port's `enable_hip_alloc_cache` (the build's `clear_kernel_cache` step showed `AttributeError: module 'warp.config' has no attribute 'enable_hip_alloc_cache'`); the merge was redone locally before any push, resolving only the version line. Trap for the next carry: `config.py` conflicts only on the version line, so never take one side of the whole file.

### Phase 0: versioning (Q2, Q3 rulings)
- `VERSION.md`, `warp/config.py` `version`, `warp/native/version.h`: `1.16.1`, no label (`git grep -n rocm10 -- VERSION.md warp/config.py warp/native/version.h` empty).
- `<rev>` is `_amd_revision: int = 0` in `warp/config.py`. `config.py` appends `+rocm<X.Y>.amd<rev>` at import from `warp/bin/<lib>.rocm` (second line); `setup.py` `get_rocm_requirement()` returns `(rocm>=X.Y,<X.(Y+1), +rocmX.Y.amd<rev>)`, reading `_amd_revision` from `config.py` by regex, refusing a `VERSION.md` with a `+` label; `BinaryDistribution.parse_config_files` appends the label once (setuptools parses the configuration more than once, and the file-derived version ends with a newline, so it strips and guards on `+`). `build_lib.py` writes `version.h` from `config.version.partition("+")[0]`, and both Python version checks (`_verify_library_version`, `wp_init`'s argument) compare the part before `+`; native `wp_init` is untouched. `test_version.py`: `test_dll_versions_match_python_version` compares without the label, new `test_local_label_is_ignored`. Installation guide: label explained, example `v1.16.1-amd0/warp_lang-1.16.1+rocm10.2.amd0-...whl`.
- Banner from the source build: `Warp 1.16.1+rocm10.2.amd0 initialized:` / `ROCm 10.2, HIP runtime 7.17`; `wp.config.version` = `warp.__version__` = `1.16.1+rocm10.2.amd0`; native `wp_version()` `1.16.1`; kernel cache directory `.../1.16.1+rocm10.2.amd0`.
- Wheel (`python -m build --wheel --no-isolation -C--build-option=-Plinux-x86_64`): `warp_lang-1.16.1+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl`, METADATA `Version: 1.16.1+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`, no NVIDIA CUDA classifiers, no cuda/libmathdx licence files, packaged marker `\n10.2.0\n`. With the marker moved aside: `warp_lang-1.16.1-py3-none-manylinux_2_28_x86_64.whl`, `Version: 1.16.1`, CUDA classifiers kept.
- `get_rocm_requirement` checks (`agent_space/req_check.py`, function extracted from `setup.py` by `ast`; upstream's AGENTS.md keeps packaging meta-tests out of `warp/tests`): marker `10.2.0` -> `('rocm>=10.2,<10.3', '+rocm10.2.amd0')`; `10.10.1` -> `('rocm>=10.10,<10.11', '+rocm10.10.amd0')`; wheel-style `\n10.3\n` -> `+rocm10.3.amd0`; no version line -> "does not record the ROCm version"; `VERSION.md` `1.16.1+rocm10.2` -> "already has a local label".
- Tests: test_version 11 OK, test_devices 14 OK, test_codegen 160 OK, test_launch 36 OK.
- Not done in this session (Phase 0 proof still owed): the 1.15-pattern regression baseline against the 1.15 release wheel, the CPU-only suite against pristine `release-1.16`, the full default suite, and the nvcc build plus `cuda_pp.sh` (needs the mi355 host; a fleet worker cannot dispatch). Native/build files touched for nvcc: `cuda_util.cpp` (HIP section only), `hip_compat.h` (HIP only), `volume_builder.h` (the `__CUDA_ARCH__` branch now passes `(long long)word`, the type CUDA's `__ffsll`/`__clzll` take), `build_lib.py`, `setup.py`.

### Phase 1: runtime delta
- Merged tree's only build errors: `warp.cu:3924-3925` `cudaStreamGetFlags`/`cudaStreamNonBlocking` (1.16's `wp_cuda_stream_is_blocking`); mapped in `hip_compat.h`. The 1.15 static helper `is_capturing_blocking_stream` is kept as is.
- Profiler per Q4 (c): `cuProfilerStart_f`/`cuProfilerStop_f` in the HIP section of `cuda_util.cpp` return `CUDA_SUCCESS` with no HIP call; one sentence each in the `cuda_profiler_start`/`cuda_profiler_stop` docstrings, `ScopedCudaProfiler`, and the profiling guide. `test_cuda_profiler.py` already exercises the real calls on any GPU (`test_smoke_on_cuda` runs on HIP), so no test change.
- A.3 (frees during conditional-body capture vs the allocation cache), read, no change: allocations made while a stream captures bypass the cache (`warp.cu` `wp_alloc_device_async`: `!wp_cuda_stream_is_capturing(stream)`), so a graph allocation is never in `cache.blocks`; 1.16's new `deferred_free` of graph allocations whose reference is gone goes through `free_deferred_allocs`, where `alloc_cache_free` returns false for a pointer not in `cache.blocks`, so it reaches `hipFreeAsync`.
- Runs (gfx942, head `9656e745`): test_graph 46 OK (7 skipped), test_hip_alloc_cache 12 OK (2), test_mempool 9 OK (2), test_apic 134 OK (7), test_apic_utility_algorithms 19 OK, test_kernel_cache 14 OK, test_tile_shared_memory 32 OK (2), test_conditional 54 OK, test_cuda_profiler 8 OK (1: CPU-only build), test_streams 31 OK (3).
- Not done: A.7 Windows long-path and `ntdll.lib` link (Phase 5); test_jax (no ROCm JAX in the venv).

### Phase 2: AOT delta
- `volume_builder.h`: predicate widened to `|| defined(__HIP_DEVICE_COMPILE__)`. First build failed: `call to '__ffsll' is ambiguous` (HIP declares `long long` and `unsigned long long` overloads; `uint64_t` is `unsigned long`); fixed with a `(long long)` argument.
- Read, no change: `volume_builder.cu` launches are 1-D with 128 threads, so HIP's 2^32-1 threads-per-dimension limit is reached only past about 4.29e9 points; the hipCUB sort is over bits 0..64 of `uint64_t` (full width, outside the rocPRIM partial-range defect); `radix_sort_reserve_u64` sizes for `uint64_t` keys with `SortPayload<4>`, the types its sort uses.
- Runs (head `7b87963d` tree): test_volume 59 OK, test_hash_grid 47 OK, test_grouped_bvh 13 OK, `test_fem*` 117 OK (384 s), test_utils 85 OK, `test_deterministic*` 100 OK (2), test_bvh 21 OK, test_mesh_query_point 9 OK. **test_volume_write: 21 of 22 pass run one by one; `test_volume_allocate_capture_cuda_0` segfaults** (and takes the worker down, so the file reports 22 errors under `-m warp.tests`). See Q8 below.

### Phase 3: device-header delta (wave64 part)
- `-s autodetect -p "test_tile*.py"`: **Ran 753 tests in 197.7 s, OK (skipped=14)**, 0 `Warp CUDA error`; skips 9 MathDx, 5 shared memory over 64 KiB. Includes `test_tile_matmul_strides.py` (the matrix-core path reads operands through the layouts' compile-time strides, `tile_matmul_mma.h:298-300`, so no fallback was needed), the four `test_tile_load_*.py`, `test_tile_view.py` (tile slicing, `tile_slice_indexed`), `test_tile_solve*.py` (the `tile_lower_solve` adjoint takes the `__shared__` scratch under hipRTC's `__CUDA_ARCH__`), `crt.h`'s new declarations (hipRTC provides them; no build or test issue).
- 64 KiB skips re-derived under 1.16's backward accounting by running each with `shared_memory_fits` forced true (`agent_space/noskip.py`): `test_tile_shared_mem_large`, `test_tile_reduce_axis_tier2`, `test_tile_reduce_axis_tier2_single_warp`, `test_tile_assign_2d` still fail to launch (`Warp CUDA error 1: invalid argument (in function wp_cuda_launch_kernel, warp/native/warp.cu:6400)`), so they keep their skips; `test_tile_shared_mem_func` passes, so its skip is removed (`d661b685`). test_tile_shared_memory after: 32 OK (1 skipped) twice, and 32 OK (1) with `--warp-debug`.
- Not done: debug-mode full tile run, gfx950 and wave32 (Phase 3's other platforms, Phase 4).

### Q8 for jeff: test_volume_allocate_capture crashes in hipGraphLaunch (ROCm defect)
1.16's new `test_volume_allocate_capture` allocates three rebuildable volumes inside one capture and replays the graph twice; the second `wp.capture_launch` segfaults inside `hipGraphLaunch` (`libamdhip64.so.7`, frames from `wp_cuda_graph_launch`). It is independent of the allocation cache (`WARP_ENABLE_HIP_ALLOC_CACHE=0` crashes too) and of the volume code: any one volume alone replays six times, any two crash; plain Warp arrays reproduce it (`agent_space/vw/rep2.py`: in one capture, per round `p = alloc`, `t = alloc`, `del t`, two rounds -> crash on replay 2). A HIP program with no Warp code reproduces it (`agent_space/vw/rep.hip`, `hipcc --offload-arch=gfx942`): stream capture of, per round, `hipMallocAsync(p[r])`, kernel, `hipMallocAsync(t)`, kernel, `hipFreeAsync(t)`, instantiate with `hipGraphInstantiateFlagAutoFreeOnLaunch` (what Warp uses, `warp.cu:4225`), launch 3 times:
- 2 rounds (two never-freed allocations plus freed ones): launch 0 correct, launch 1 segfaults. Same with the temporary freed before `p[r]`, with three rounds, and with Warp's own free path (explicit `hipGraphAddMemFreeNode` plus `hipStreamUpdateCaptureDependencies`).
- 1 round (one never-freed allocation plus a freed one): 3 launches OK.
- 2 or 4 never-freed allocations and no freed one: OK.
- Without `AutoFreeOnLaunch`: launch 1 returns `invalid argument`, as CUDA specifies for a relaunch with unfreed graph allocations.
ROCm 10.2.0 (HIP 7.17.26434), gfx942. Not a port defect and nothing the port changed. Options for jeff: (a) skip `test_volume_allocate_capture` on HIP with the reason and register a deferral for the ROCm issue (and draft the `ROCm/rocm-systems` issue with the reproducer for his approval); (b) a Warp-side workaround (e.g. on HIP, free a relaunched graph's outstanding allocations before `hipGraphLaunch` instead of relying on `AutoFreeOnLaunch`), larger and needs design; (c) leave the test failing until a fixed ROCm. I did not add a skip or a workaround. The reproducer (`./rep <free mode 0|1> <rounds> <autofree 0|1> <order 0: temp after p, 1: temp before p, 2: no temp>`; `./rep 0 2 1 0` crashes, `./rep 0 1 1 0` and `./rep 0 2 1 2` pass) is below. Before filing, check whether a newer ROCm nightly still crashes.

```cpp
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e)); exit(1); } } while (0)
__global__ void fill(int* a, int v, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = v + i; }
const int N = 1 << 16;
// mode 0: hipFreeAsync on the capturing stream; mode 1: explicit free node + capture dependency update (as Warp does)
static void captured_free(hipStream_t s, void* p, int mode) {
    if (mode == 0) { CK(hipFreeAsync(p, s)); return; }
    hipStreamCaptureStatus st; unsigned long long id; hipGraph_t g; const hipGraphNode_t* deps; size_t nd;
    CK(hipStreamGetCaptureInfo_v2(s, &st, &id, &g, &deps, &nd));
    std::vector<hipGraphNode_t> d(deps, deps + nd);
    hipGraphNode_t fn;
    CK(hipGraphAddMemFreeNode(&fn, g, d.data(), d.size(), p));
    CK(hipStreamUpdateCaptureDependencies(s, &fn, 1, hipStreamSetCaptureDependencies));
}
int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int mode = argc > 1 ? atoi(argv[1]) : 0;
    int rounds = argc > 2 ? atoi(argv[2]) : 2;
    int autofree = argc > 3 ? atoi(argv[3]) : 1;
    int order = argc > 4 ? atoi(argv[4]) : 0;
    hipStream_t s; CK(hipStreamCreate(&s));
    hipGraph_t g; hipGraphExec_t ge;
    int* p[2];
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int r = 0; r < rounds; ++r) {
        int* t;
        if (order == 1) { CK(hipMallocAsync((void**)&t, N * sizeof(int), s)); fill<<<N / 256, 256, 0, s>>>(t, 100 + r, N); captured_free(s, t, mode); }
        CK(hipMallocAsync((void**)&p[r], N * sizeof(int), s));
        fill<<<N / 256, 256, 0, s>>>(p[r], r, N);
        if (order == 2) continue;
        if (order == 0) { CK(hipMallocAsync((void**)&t, N * sizeof(int), s)); fill<<<N / 256, 256, 0, s>>>(t, 100 + r, N); captured_free(s, t, mode); }
    }
    CK(hipStreamEndCapture(s, &g));
    CK(hipGraphInstantiateWithFlags(&ge, g, autofree ? hipGraphInstantiateFlagAutoFreeOnLaunch : 0));
    for (int i = 0; i < 3; ++i) {
        CK(hipGraphLaunch(ge, s));
        CK(hipStreamSynchronize(s));
        int h[2]; CK(hipMemcpy(h, p[rounds - 1], sizeof(h), hipMemcpyDeviceToHost));
        printf("launch %d: p1 = %d %d\n", i, h[0], h[1]);
    }
    printf("OK mode %d\n", mode);
    return 0;
}
```

### Stage and what is next
Stage stays `porting`, lock held by linux-gfx942 (this job has stopped; the next linux-gfx942 porter resumes with `set-state warp-1.16 linux-gfx942 porting`, a porter on another platform needs a person's `port-lock warp-1.16 --take <platform>`). Not `ported`, because Phase 0's regression proofs and Phases 4-6 are open and Q8 needs a ruling. Next: Q8 ruling; the nvcc compile and `cuda_pp.sh` on the mi355 host at `d661b685`; full default suite and the 1.15 regression baseline on gfx942; gfx950; Phase 4 on gfx1100/gfx1201 (with the Q7 `tools/llvm` `test_package` run); Phase 5 Windows; Phase 6 wheels.

## Lesson for cuda-to-rocm: graph memory nodes with AutoFreeOnLaunch crash on relaunch

For `faults-memory-streams.md`. On ROCm 10.2 (HIP 7.17, gfx942), a graph captured with stream-ordered allocations and instantiated with `hipGraphInstantiateFlagAutoFreeOnLaunch` segfaults inside the second `hipGraphLaunch` when it holds two or more allocations the graph never frees together with at least one allocation it frees. One unfreed allocation plus freed ones, or only unfreed ones, relaunch correctly. Symptom: the first replay is correct, the second crashes in the HIP runtime with no error code. A test that allocates several persistent buffers inside one capture and also uses temporaries (warp-1.16's `test_volume_allocate_capture`) hits it. Seen on warp-1.16; check a newer ROCm before working around it.

