# aihwkit-1.2 notes

Release line of the `aihwkit` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v1.2` on https://github.com/AMD-Ecosystem/aihwkit copies tag `v1.2.0` (`upstream_tag`), and the port lives
on `release/1.2.0.amd0`. The port is the `aihwkit` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v1.2.0`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx942)

Plan in `plan.md`; surface floor in `surface.json` (56 CUDA files, 15 generated components, 13 added: the two replayed commits, Linux and Windows HIP build paths, version label, torch requirement, runtime library discovery, six wheels).

Fork state (`git ls-remote`): `mirror-v1.2` = `release/1.2.0.amd0` = `v1.2.0` = `e6211c80db3d`; dev line `moat-port` = `f708ce69` (tag `rocm-20261110`).

Replay finding: of the dev line's six commits past `v1.2.0`, two are port commits (`42e0465`, `70577b5`); `4bc09a0` is IBM's merge of upstream into the PR branch (upstream side in the tag) and the three sync merges carry upstream content past the tag. `git cherry-pick 42e0465` onto `v1.2.0` conflicts in `CMakeLists.txt` (upstream #792 C++ standard detection, `RPU_CUDA_ARCHITECTURES` 120, `WIN32 /O2`) and `src/rpucuda/cuda/rpu_cub.h` (CCCL 3.0 shim); both were already resolved on the dev line (`ea1185e`, `eb4d017`). Taking those resolutions, the replayed tree outside `docs/` is identical to `git diff 350ff34 f708ce6` (checked with `diff` of the two diffs, empty). Docs take `42e0465`'s own hunk, which merges clean; `f708ce6`'s doc rows target #836's tables, absent at the tag.

Matrix finding: torch 2.15 has no cp310 wheel on TheRock's index (`https://stable.repo.amd.com/rocm/whl-next/torch/`, last cp310 is 2.14.0+rocm10.1.0) or on download.pytorch.org (2.15 ROCm wheels cp311+). `torch-2.15.0+rocm10.2.0` and `torchvision-0.29.0+rocm10.2.0` exist for cp311-cp314 on linux_x86_64 and win_amd64. The plan builds cp311-cp313 and asks jeff about 3.10 and 3.14 (plan Open question 1).

The ROCm SDK wheel carries OpenBLAS on Linux too (`_rocm_sdk_core/lib/host-math/lib/librocm-openblas.so.0`), so the wheel links that instead of apt's `libopenblas-dev`.

### Questions for jeff (from plan.md, headless run: none decided)

1. Python coverage given no torch 2.15 cp310 wheel: cp311-cp313 (planned), add cp314, or a cp310 wheel on torch 2.14.
2. Linux wheel tag `linux_x86_64` (no container-capable fleet host for manylinux_2_28).
3. Exact `torch==2.15.0+rocm10.2.0` requirement vs a range plus `rocm>=10.2,<10.3`.
4. `RPU_USE_TORCH_BUFFERS` ON (upstream default, never run on HIP) vs OFF (dev line's validated configuration).
5. The Windows CMake and runtime-discovery commits are new; offer them to the dev line's next sync round.

## Porting 2026-12-04 (porter, linux-gfx90a, fleet job, headless)

Host: MI250X (gfx90a, wave64), Ubuntu 24.04, Python 3.11.17, job venv with `rocm[devel]==10.2.0` and `torch[device-gfx90a]==2.15.0+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`.

### Replay (plan commits 1-2): done, pushed

`release/1.2.0.amd0` on the fork: `e6211c8` (v1.2.0) -> `9ff373e` -> `057d7e3`; `head_sha` advanced to `057d7e3a31e7`.

1. `9ff373e` [ROCm] Add AMD GPU (HIP) support to the RPUCuda backend: `git cherry-pick -x 42e0465`; conflicts in `CMakeLists.txt` and `src/rpucuda/cuda/rpu_cub.h` resolved by taking both files from `f708ce6` (the dev line's resolved tip) and putting the gfx90a `CMAKE_HIP_ARCHITECTURES` pin back so 70577b5 still replays as its own commit. `git diff v1.2.0 350ff34 -- CMakeLists.txt src/rpucuda/cuda/rpu_cub.h` is empty, so those `f708ce6` copies carry nothing from upstream past the tag. Message = 42e0465's, minus the two sentences v1.2.0 already makes true (the new `RPU_CXX_STANDARD` default 17, the rpu_linearstep_device.h ctor fix), plus one paragraph saying how the conflicts were resolved, and `-DRPU_CXX_STANDARD=20` dropped from its Test Plan command (the tag detects the standard). Author/date kept.
2. `057d7e3` [ROCm] Auto-detect the HIP architecture instead of pinning gfx90a: `git cherry-pick -x 70577b5`; context conflict resolved with `f708ce6`'s CMakeLists.txt.

Check: `diff <(git diff v1.2.0 HEAD -- . ':!docs') <(git diff 350ff34 f708ce6 -- . ':!docs')` is empty (IDENTICAL). `docs/source/developer_install.rst` carries 42e0465's own hunk (merged clean). `python3 utils/jargon.py --port aihwkit-1.2`: clean (needed a local `mirror-v1.2` branch in the clone first: `git branch mirror-v1.2 origin/mirror-v1.2`).

### Source build and GPU run at 057d7e3 (phase 1): pass

```
USE_HIP=ON USE_CUDA=0 python setup.py build_ext -j"$MAX_JOBS" --inplace -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so \
  -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
```

(`R=$(rocm-sdk path --root)` = `.../site-packages/_rocm_sdk_devel`). 189 s. Do not export `VIRTUAL_ENV`: the top-level CMakeLists overwrites `CMAKE_PREFIX_PATH` with it. Torch C++ standard detected from the headers (C++20) with no flag.

`cuda.is_compiled()` True. `PYTHONPATH=src python -m pytest -q -p no:cacheprovider` with `ulimit -c 0`, HIP_VISIBLE_DEVICES=0:

| Files | Result | Dev line ref (ea1185e, torch 2.16) |
|---|---|---|
| test_specific_tiles + test_simulator_tiles + test_bindings_tiles | 576 passed, 1 failed, 60 skipped | 577 / 60 |
| test_torch_tiles + test_inference_tiles | 406 passed, 55 skipped | 406 / 55 |
| test_layers_linear + test_layers_convolution | 566 passed, 216 skipped | 566 / 216 |
| test_analog_ctx | 179 passed, 29 skipped | 179 / 29 |

The one failure is the known stochastic CPU flake `TileTest_Inference::test_program_weights` (plan risk 7); it passed 3/3 in isolation. So the replay matches the dev line's counts exactly on torch 2.15 / ROCm 10.2.

Environment trap (cost one run, now in the recipe): torch 2.15.0+rocm10.2.0 from TheRock ships its device code as separate kpack packages. `pip install torch==2.15.0+rocm10.2.0` alone imports, `torch.cuda.is_available()` is True, and every kernel launch then fails with `hipErrorInvalidKernelFile` (`AMD_LOG_LEVEL=1`: "Could not find device type specific kpack code objects ... libtorch_hip.so"); rocBLAS failed the same way until `rocm-sdk-device-gfx90a==10.2.0` replaced the 10.1 device package linked in from the image. Install `torch[device-gfx<arch>]==2.15.0+rocm10.2.0` (extra -> `amd-torch-device-gfx<arch>`). This matters for the wheel's install command (plan commit 7) and the torch requirement (Open question 3): a plain `torch==...` requirement gives the user a torch with no kernels for their GPU unless something else (the `rocm-bootstrap` dependency torch declares?) pulls the device package. Not investigated further here. The first test run with the missing kpack (45+29+... failures, a crash in the first group) is in stats.jsonl as an exit-0 `test` phase; ignore it.

### Open question 4 evidence: RPU_USE_TORCH_BUFFERS=ON does not compile on HIP

The same build with `-DRPU_USE_TORCH_BUFFERS=ON` (upstream's default) fails in 5 device TUs (maximizer.cu, update_management_helper.cu, noise_manager.cu, rpucuda_mixedprec_device_base.cu, weight_clipper_cuda.cu): `error: no member named 'cub' in the global namespace`. Cause: `src/rpucuda/cuda/cuda_buffer.h:11-14` does `#define RPU_CUB_NS_QUALIFIER ::cub::` under `RPU_TORCH_CUDA_BUFFERS`, overriding the `hipcub::` that `rpu_cub.h` selects. The dev line (`moat-port`) has the same line, so ON was never buildable there either. A fix would guard that define (`hipcub::` under `USE_HIP`), and then ON still needs a GPU run (torch's caching allocator under HIP). Not fixed: whether ON is a porting item before release or the wheels ship OFF is jeff's call (Open question 4). The `test` phase in stats.jsonl right after the failed ON compile ran the stale OFF `.so` and is not ON evidence. The in-tree `.so` is the OFF build.

### Plan risk 4 measurement: all-target fat binary (RPU_GPU only, no wheel)

Separate CMake tree (`agent_space/build_fat`), same options as above but `-DCMAKE_HIP_ARCHITECTURES="$ARCHS"` (the 25 `dist_amdgpu_targets` of ROCm 10.2 Linux: gfx1010-1036, gfx1100-1103, gfx1150-1153, gfx1200/1201, gfx1250, gfx908, gfx90a, gfx942, gfx950) and `-DCMAKE_HIP_FLAGS=--offload-compress`, `-j128`. Builds clean. The first run was killed by the job's background time limit after about 20 min; the resumed `cmake --build` took 57 min of wall time (user 104 min), almost all of it three TUs (`bit_line_maker.cu`, `maximizer.cu`, `noise_manager.cu`) compiling their 25 device targets serially in one clang process each (about 55 min apiece, restarted on resume). Another fleet job was sharing the host for part of this, so treat the times as upper bounds. The wheel build needs per-TU device parallelism: try `--offload-jobs=<n>` in `CMAKE_HIP_FLAGS` as warp-1.14 did (8x there), not measured here. Results: `libRPU_GPU.a` 47.5 MB, `bit_line_maker.cu.o` 6.1 MB; `llvm-objdump --offloading` lists all 25 targets in `bit_line_maker.cu.o`, wave64 (gfx90a/942/950/908) and wave32 (gfx10xx/11xx/12xx) code objects from the one source, and `.hip_fatbin` starts with `CCOB` (compressed). Not linked into `rpu_base` or run on the GPU (that is the wheel step).

### Stopped at open questions (headless: not decided)

- Commit 3 (`+rocm<AIHWKIT_ROCM_VERSION>` local version label in setup.py): not made. It fixes the wheel's version string, and this job was told wheel naming is open for jeff. The draft is ready: `get_version()` appends `+rocm{AIHWKIT_ROCM_VERSION}` parallel to `+cu{AIHWKIT_CUDA_VERSION}`, raising `ValueError` if both are set; `VERSION.txt` unchanged. Needs: jeff confirms the label `1.2.0+rocm10.2.<rev>` (from the recorded tag format) and the Linux platform tag (Open question 2).
- Commit 4 (torch requirement): Open question 3. Confirmed the METADATA trap: the build prints `SetuptoolsWarning: install_requires overwritten in pyproject.toml (dependencies)`, so `setup.py`'s `TORCH_VERSION_SPECIFIER` never reaches METADATA. Add to the question: the requirement probably needs the `device-gfx<arch>` extra or something like it (kpack trap above), which an exact pin alone does not provide.
- Commit 5 (Windows CMake) and the Windows wheels: Windows, Open question 5; not started.
- Commit 6 (runtime discovery from an installed wheel): depends on building and installing a release wheel (naming, Python set and torch requirement all open), so it was not attempted. A clean venv per Python is also not possible in this fleet job: the fleet guard allows pip installs only into the job's own `$FLEET_VENV` (Python 3.11). cp312/cp313 wheel builds and clean-venv install tests need a job that allows that, or a separate venv per Python.
- Commit 7 (docs): depends on final asset names.
- Python set (Open question 1): only cp311 was available here; nothing built per Python.

Stage left at `porting` (lock held by linux-gfx90a), not `ported`: the plan's release commits are incomplete, so review now would be premature. The next porter round resumes with `set-state aihwkit-1.2 <arch> porting` after jeff answers the open questions.

## Release ruling 2026-12-04: tags and versions carry no ROCm version

jeff, 2026-12-04: a release tag changes only when the source changes; a new ROCm minor never by itself cuts a new release. For this line:
- The tag format is `v{version}+rocm.{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}`).
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the wheel's local version label (`+rocm<X.Y>`, e.g. `+rocm10.2`) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
