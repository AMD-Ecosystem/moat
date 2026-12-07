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

