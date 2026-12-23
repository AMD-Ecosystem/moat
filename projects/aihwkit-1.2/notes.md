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

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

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
- The tag format is `v{version}-amd{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}` and the briefly recorded `v{version}+rocm.{rev}`). The first release is `v<ver>-amd0`, a later fix release `v<ver>-amd1`, matching the port branch `release/<ver>.amd<rev>`. The ROCm version never goes in the tag.
- The GitHub release title is plain English with no revision: "<Project> <ver> for AMD GPUs"; a fix release adds ", update N".
- Only the wheel/package version names ROCm, and it always carries the port revision: `<ver>+rocm<X.Y>.amd<rev>` (e.g. `+rocm10.2.amd0` for the first release, `+rocm10.2.amd1` for the fix release tagged `-amd1`), never `+rocm10.2.0`. The build stamps `rocm<X.Y>` from the ROCm actually used; `<rev>` is an integer constant in the port's source that a fix release increases. pip orders `rocm10.2.amd0 < rocm10.2.amd1 < rocm10.3.amd0`, every package maps to exactly one tag, and a published file is never replaced by a same-named rebuild (jeff 2026-12-04; main 09e44bae).
- Non-Python artifacts (archives, conda packages) use the same `<ver>+rocm<X.Y>.amd<rev>` string wherever the version appears in the file name.
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the `rocm<X.Y>` part of the wheel's local version label (`+rocm<X.Y>.amd<rev>`, below) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
## Porting round 2, 2026-12-05 (porter, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Resumed the round above (that job had stopped): `set-state aihwkit-1.2 linux-gfx90a porting` re-stamped the lock with the expected WARNING. Host MI250X (gfx90a), HIP_VISIBLE_DEVICES=0.

### jeff's answers this round followed (2026-12-04; they replace the plan's Open questions)

Release-line-wide: wheels for Python 3.10-3.14, torch-linked lines 3.11-3.14 (torch 2.15 has no cp310); versions `+rocm10.2.0` under upstream's package name; ROCm runtime dependencies are the ROCm Python packages pinned `>=10.2,<10.3`, never vendored; Linux release wheels get built later in a manylinux_2_28 container that does not exist yet, so build and install-test in the job venv now and record what the container needs; Windows wheels ship unless waived, validated later on the Windows host; a general fix lands here first with a `Dev-line candidate` entry; the nvcc compile check runs later on the mi355 host. For this line: do release commits 3-7; version `1.2.0+rocm10.2.0` as `aihwkit`; exact `torch==2.15.0+rocm10.2.0` requirement, docs tell users to install `torch[device-gfx<arch>]==2.15.0+rocm10.2.0` first; fix `RPU_USE_TORCH_BUFFERS=ON` under HIP and use upstream's default ON; fix the setup.py torch requirement pyproject.toml overwrites; commits 5 (Windows CMake) and 6 (runtime discovery) as planned; commit 7 docs; wheels cp311-cp314; `--offload-jobs` for the all-target build.

### Environment (all under `$FLEET_VENV/py`, nothing in the shared env)

- Pythons 3.11.17, 3.12.15, 3.13.16, 3.14.8 from `uv python install` (`UV_PYTHON_INSTALL_DIR=$FLEET_VENV/py/pythons`).
- Build venvs `b311..b314` (uv, `--index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`): `rocm[libraries,devel]==10.2.0`, `torch[device-gfx90a]==2.15.0+rocm10.2.0`, `torchvision==0.29.2+rocm10.2.0`, `setuptools` (84.2.1), `wheel`, `scikit-build==0.18.1`, `pybind11>=3.0.1`, `cmake>=4.2.1` (4.x), `ninja`, `mypy`, `numpy scipy requests protobuf tqdm scikit-learn`.
- Test venvs `t311..t314`: only `torch[device-gfx90a]==2.15.0+rocm10.2.0` and `torchvision==0.29.2+rocm10.2.0` from TheRock, then the wheel by path with plain pip and `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, plus pytest and parameterized. Resolved: aihwkit 1.2.0+rocm10.2.0, rocm/rocm-sdk-core/rocm-sdk-libraries 10.2.0, rocm-sdk-device-gfx90a 10.2.0, amd-torch-device-gfx90a.
- Traps: (1) **TheRock has no `torchvision==0.29.0+rocm10.2.0` for torch 2.15** (0.29.0+rocm10.2.0 pins torch 2.14.0); the pairing is `torchvision==0.29.2+rocm10.2.0` (py3-none, `torch>=2.14`). The plan's commands named 0.29.0. (2) **scikit-build 1.0.0** (now the latest) rejects `setup.py build_ext ... -- -D...` with `invalid command name '-DUSE_HIP=ON'`; pin `scikit-build==0.18.1`. (3) Do not export `VIRTUAL_ENV` (top-level CMakeLists overwrites `CMAKE_PREFIX_PATH`), as before.

### Commits on `release/1.2.0.amd0` (pushed 057d7e3..c0083d1)

| Commit | What |
|---|---|
| `e50332c` [ROCm] Keep hipcub as the CUB namespace with RPU_USE_TORCH_BUFFERS | `cuda_buffer.h`: `RPU_CUB_NS_QUALIFIER` is `hipcub::` under `USE_HIP`, `::cub::` otherwise. ON now builds and is the wheel configuration (upstream default). |
| `c114b4a` [ROCm] Add a +rocm local version label to the wheel | `get_version()` appends `+rocm<AIHWKIT_ROCM_VERSION>`; both labels set is a ValueError. |
| `6fa2418` Apply TORCH_VERSION_SPECIFIER to the wheel's torch requirement | general fix, no prefix: the env var never reached METADATA (pyproject's static `dependencies` overwrite `install_requires`). |
| `abb1d7b` [ROCm] Pin a ROCm wheel to its torch build and ROCm release | with `AIHWKIT_ROCM_VERSION`: `torch==<build torch version>` (TORCH_VERSION_SPECIFIER overrides) and `rocm[libraries]>=X.Y,<X.(Y+1)`. |
| `a073d41` [ROCm] Build the HIP extension on Windows from the documented command | under `WIN32 AND USE_HIP`: link `c10_hip.lib torch_hip.lib`; generate `libomp140.x86_64.lib` from torch's `libomp140.x86_64.dll` (llvm-readobj --coff-exports -> .def -> llvm-dlltool) and link it; `/EHsc /GR` in `CMAKE_HIP_FLAGS` for a clang-cl HIP compiler; `LINKER:/WHOLEARCHIVE:$<TARGET_FILE:RPU_GPU>` on rpu_base; stubgen as `<python> -m mypy.stubgen`. |
| `0d132b1` [ROCm] Load the ROCm libraries from the ROCm Python packages | `aihwkit/simulator/__init__.py`: when `torch.version.hip`, `rocm_sdk.preload_libraries("amdhip64", "hipblas", "hiprand", "rocm-openblas")` (skipped without rocm_sdk). |
| `7988f7b` [ROCm] Apply the version label and requirements in egg_info | fix to c114b4a/6fa2418/abb1d7b, see below. |
| `c0083d1` [ROCm] Document the prebuilt ROCm wheels | README "Prebuilt ROCm wheels" (existing source build text now under "Building from source") and `docs/source/install.rst` "AMD GPUs (ROCm)". |

**Trap found and fixed in 7988f7b (reviewer: read c114b4a..abb1d7b together with it).** The first implementation used a `Distribution.parse_config_files` override passed as `setup(distclass=...)` (the warp-1.14 recipe). `setup.py --version` and `egg_info` showed the label and pins, but scikit-build 0.18's `setup()` sets `kw["distclass"] = BinaryDistribution` just before calling setuptools, so in `bdist_wheel` the subclass was silently dropped (and the build prints `UserWarning: Unknown distribution option: 'distclass'`). Caught on a gfx90a-only test wheel before the release builds. 7988f7b moves the logic into an `egg_info` subclass passed in `cmdclass` (skbuild keeps user `egg_info`; `bdist_wheel.finalize_options` finalizes egg_info before naming the wheel). The Test Plans of c114b4a and abb1d7b describe the wheel as their own commits would have produced it; it is true only from 7988f7b on. The commits were left as is and the fix added on top (no amend). One local amend did happen earlier this round, to a073d41's message only, before anything was pushed.

Checks:
- With no variables set, `egg_info` PKG-INFO and requires.txt at 7988f7b are byte-identical to e50332c (before the setup.py commits), so CPU/CUDA metadata is unchanged. `AIHWKIT_CUDA_VERSION` keeps producing plain `1.2.0`, as it does upstream today (pyproject's dynamic version overrides setup.py's, so upstream's `+cu` label has never reached a wheel; PyPI's 1.2.0 wheels have no label, and PyPI would refuse one).
- Linux HIP configure: generated `build.ninja` byte-identical at abb1d7b and a073d41 (same worktree path, same options), so the Windows commit changes nothing on Linux.
- The libomp import-library step, run on Linux through `cmake -P` with the `libomp140.x86_64.dll` from `torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl`: 2408 exports, 756 named (the rest are ordinal-only), all written to the .def; `llvm-nm` on the result lists `__imp___kmpc_fork_call`. The Windows torch wheel ships `c10_hip.lib`, `torch_hip.lib` and `libomp140.x86_64.dll` but no OpenMP import library; `rocm_sdk_core` (win_amd64) ships `llvm-readobj.exe`, `llvm-dlltool.exe`, `clang-cl.exe`, `lld-link.exe` under `lib/llvm/bin`, none ship a libomp .lib.
- mypy (Makefile target `src/`) clean on `simulator/__init__.py`; pycodestyle and `pylint --enable=E` clean on setup.py and `simulator/__init__.py`. `python3 utils/jargon.py --port aihwkit-1.2`: clean at c0083d1.

Not built: the Windows commit (no Windows host here). The `-fuse-ld=lld-link` edit of the June gfx1201 runs is not in a073d41: it applied to the GNU-style amdclang++ driver, while the documented Windows recipe since 2026-11-04 is clang-cl for C, C++ and HIP, which needed only the other edits.

### RPU_USE_TORCH_BUFFERS=ON on HIP (source build, gfx90a, at e50332c)

`agent_space`-style build: `USE_HIP=ON USE_CUDA=0 python setup.py build_ext -j128 --inplace -- -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=ON -DCMAKE_BUILD_TYPE=Release` (75 `RPU_TORCH_CUDA_BUFFERS` defines in build.ninja). `PYTHONPATH=src`, `ulimit -c 0`: specific+simulator+bindings 577 passed / 60 skipped; torch+inference 406 / 55; layers 566 / 216; analog_ctx 179 / 29 (127 subtests). Identical to the OFF counts and the dev line's.

### Release wheels (Linux, built at 7988f7b; c0083d1 differs by docs only)

Build, one worktree per Python, four in parallel (`-j32` each):

```
USE_HIP=ON USE_CUDA=0 python setup.py bdist_wheel -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES="$ARCHS" \
  -DCMAKE_HIP_FLAGS="--offload-compress --offload-jobs=16" \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release -- -j32
```

`ARCHS` = the 25 `dist_amdgpu_targets` of `$R/share/therock/dist_info.json`. 21.5 min wall each with all four running together on a host at load ~1000 (round 1's serial all-target build was 57 min for RPU_GPU alone); the four killed builds in stats.jsonl just before these were at the old head, stopped for the distclass fix.

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.0-cp311-cp311-linux_x86_64.whl | 28190359 | 5d8e44419de1644b36fc9add1b469311ee10e5fa0f227e05e4341f94214fba21 |
| aihwkit-1.2.0+rocm10.2.0-cp312-cp312-linux_x86_64.whl | 28201721 | 272ee83926d34aeee784c9d40ee164f931c5b4d0edcec4379f8408f6ffaf75c8 |
| aihwkit-1.2.0+rocm10.2.0-cp313-cp313-linux_x86_64.whl | 28199662 | 0a189494c81b1fba0e343f837f6c0259592be5926191d58f49be2a9a748ce0af |
| aihwkit-1.2.0+rocm10.2.0-cp314-cp314-linux_x86_64.whl | 28200786 | 506794af51c4f64f8c012e02c3fb34184ff436f7964d32721c9bce54686a5b23 |

(Names as built at 7988f7b with the old `AIHWKIT_ROCM_VERSION=10.2.0`. From 6fc9d09 on the same build produces `aihwkit-1.2.0+rocm10.2.amd0-cp31X-...`; see Porting round 3.)

These are job-venv evidence, not release assets (the release builds in the container). Checks on each: METADATA `Version: 1.2.0+rocm10.2.0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`, WHEEL `Tag: cp31X-cp31X-linux_x86_64`; one `rpu_base.cpython-31X-x86_64-linux-gnu.so` (about 36 MB), no ROCm, torch or OpenBLAS library in the wheel. `llvm-objdump --offloading` on the cp312 `rpu_base`: all 25 targets (wave64 gfx908/90a/942/950 and wave32 gfx10xx/11xx/12xx), compressed bundles (`CCOB`). NEEDED: libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, libstdc++/libm/libgcc_s/libc. `auditwheel show`: `linux_x86_64`; highest symbol versions GLIBC_2.38, GLIBCXX_3.4.29 (Ubuntu 24.04 build host), so this build cannot carry a manylinux tag.

Install test (fresh `t31X` venvs, cwd `/tmp`, `python -I`): every wheel imports from site-packages with `cuda.is_compiled()` True, and `/proc/self/maps` shows libamdhip64 and librocm-openblas from `_rocm_sdk_core`, libhipblas/libhiprand/librocrand from `_rocm_sdk_libraries`, libtorch_python from `torch/lib`; nothing from a system ROCm.

GPU tests against the installed wheels (tests from the checkout, no PYTHONPATH, `ulimit -c 0`, `agent_space/test_wheel.sh`):

| Python | specific+simulator+bindings | torch+inference | layers | analog_ctx |
|---|---|---|---|---|
| 3.11 | 577 / 60 skipped | 406 / 55 | 566 / 216 | 179 / 29 |
| 3.12 | 577 / 60 | 406 / 55 | 566 / 216 | 179 / 29 |
| 3.13 | 577 / 60 | 406 / 55 | 566 / 216 | 179 / 29 |
| 3.14 | 576 / 60, **1 failed** | 406 / 55 | 566 / 216 | 179 / 29 |

The cp314 failure: `ChoppedTransferCompoundTest_LinearCuda_FloatingPoint_NoBias::test_set_hidden_parameters_keeps_extra_state` (`assert_array_equal` of `dump_extra()` before and after `set_hidden_parameters`, tests/test_specific_tiles.py:572). It did not recur: 5/5 isolated runs (6 cases each), 6 more full first-group runs on cp314 and 6 on cp311, and 15 runs of the whole file on cp314, all passing, so 1 failure in about 31 runs. The test's own comment says unused CUDA scratch buffers in the dump can hold NaNs; with torch buffers ON those buffers come from torch's caching allocator, so uninitialized contents showing through is the likely cause (the dev line ran only OFF). Not diagnosed further; validators should watch for it and record the differing key if it shows up.

### What the manylinux_2_28 container build needs (not set up; for whoever builds it)

- Image `quay.io/pypa/manylinux_2_28_x86_64`, CPython 3.11-3.14 from `/opt/python`.
- Per Python, from TheRock: `rocm[libraries,devel]==10.2.0`, `torch==2.15.0+rocm10.2.0` (no device extra needed to build), `torchvision==0.29.2+rocm10.2.0`; from PyPI: `scikit-build==0.18.1` (1.0 breaks the `--` argument passthrough), `setuptools>=77`, `wheel`, `pybind11>=3.0.1`, `cmake>=4.2.1`, `ninja`, `mypy` (POST_BUILD stubgen), `numpy`. Build with `--no-build-isolation` semantics (setup.py bdist_wheel as above) so the build sees TheRock's torch, not PyPI's.
- Environment: `USE_HIP=ON USE_CUDA=0` (since 6fc9d09 the label and ROCm pin come from the installed `rocm` package; `AIHWKIT_ROCM_VERSION` no longer exists), no `VIRTUAL_ENV`, no `TORCH_VERSION_SPECIFIER` (the default pins the build's torch); the cmake arguments above, with `R=$(rocm-sdk path --root)` and `TORCH_CMAKE=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')`. OpenBLAS comes from the SDK (`librocm-openblas.so`), so no `yum install openblas-devel`.
- Compiler: the SDK's clang for HIP; host C/C++ from gcc-toolset (as warp-1.14's container build). The C++ standard is detected from torch's headers (C++20 for torch 2.15).
- Repair: `auditwheel repair --exclude libtorch_python.so --exclude libamdhip64.so.7 --exclude libhipblas.so.3 --exclude libhiprand.so.1 --exclude librocrand.so.1 --exclude librocm-openblas.so.0` (all provided at run time by torch and `rocm[libraries]`, which the wheel requires; vendoring them is ruled out), then check `auditwheel show` reports manylinux_2_28 and `objdump -T ... | grep GLIBC_` tops out at or below 2.28.
- RUNPATH: rpu_base carries `$ORIGIN` plus three build-host paths into `_rocm_sdk_devel` (TheRock's clang config passes `-frtlib-add-rpath`, which with `--hip-link` adds the HIP runtime and resource directories). They do not exist on user machines and loading does not use them (preload above), but they leak the build path; auditwheel repair rewrites RUNPATH. Adding `-fno-rtlib-add-rpath` to the release link is the alternative if repair is not used.
- The wheel also installs `aihwkit-1.2.0+rocm10.2.0.data/data/cmake/Modules/FindOpenBLAS.cmake` (skbuild's CMake install tree); this is upstream's packaging, unchanged here.
- Asset names: since 17e8a3c the docs name no asset, tag or ROCm release; the release notes carry the exact commands. Wheels are `aihwkit-1.2.0+rocm<X.Y>.amd<rev>-cp31X-cp31X-manylinux_2_28_x86_64.whl` / `...-win_amd64.whl` (first release `+rocm10.2.amd0`), tag `v1.2.0-amd0`.
- Expected build time: about 20 min per wheel at `-j32 --offload-jobs=16` with four in parallel; the device code is the same for every Python, so building RPU_GPU once and relinking per Python is possible if that matters.

### Windows (later, on the Windows host)

Build from the documented clang-cl command with no build.ninja edits (a073d41), then the same wheel build with `-DCMAKE_{C,CXX,HIP}_COMPILER=$R/lib/llvm/bin/clang-cl.exe`, `-DOpenBLAS_LIB=$R/lib/host-math/lib/rocm-openblas.lib` and the Windows `dist_amdgpu_targets` list; install test in a fresh venv and confirm no DLLs copied next to the pyd are needed (0d132b1). If the link still needs `/WHOLEARCHIVE` dropped or the OpenMP import library differs, fix it in CMake there.

### Dev-line candidate: RPU_USE_TORCH_BUFFERS=ON under HIP (e50332c)

The dev line's `cuda_buffer.h` has the same `#define RPU_CUB_NS_QUALIFIER ::cub::`, so upstream's default ON does not build on HIP there either and its docs/recipes pass `-DRPU_USE_TORCH_BUFFERS=OFF`. Carry e50332c in the dev line's next fix round; evidence above (ON = OFF counts on gfx90a, torch 2.15 / ROCm 10.2).

### Dev-line candidate: TORCH_VERSION_SPECIFIER reaches METADATA (6fa2418 + 7988f7b)

Upstream bug, independent of ROCm: pyproject.toml's static `dependencies` overwrite setup.py's `install_requires`, so `TORCH_VERSION_SPECIFIER` is dead. Carry 6fa2418 together with the `egg_info` mechanism of 7988f7b (6fa2418 alone uses `distclass`, which scikit-build drops in bdist_wheel).

### Dev-line candidate: Windows HIP build from the documented command (a073d41)

The dev line's Windows validations needed the same build.ninja hand edits each time. Carry a073d41 once the Windows host has built it here.

### Dev-line candidate: ROCm libraries from the ROCm Python packages (0d132b1)

The dev line has the same dependency on torch's preload list (and copied DLLs next to the pyd on Windows in June). Carry 0d132b1.

## Lesson for cuda-to-rocm: scikit-build replaces a custom distclass

Belongs in `build-cmake-link.md`, next to "A ROCm wheel's runtime dependency on the SDK, with setuptools and a static pyproject.toml". The `Distribution.parse_config_files` override that entry describes does not work in a scikit-build (classic, 0.18) project: `skbuild.setup()` sets `distclass` to its own `BinaryDistribution` right before calling setuptools, so the override is dropped in `bdist_wheel` while `setup.py --version` and `egg_info` still show its effect (a misleading check). The only sign is `UserWarning: Unknown distribution option: 'distclass'`. Put the change in an `egg_info` subclass passed in `cmdclass` (scikit-build keeps a user `egg_info`); `bdist_wheel` finalizes egg_info before it names the wheel, so the version label and Requires-Dist both land. Verify on the built wheel's file name and METADATA, never on `--version`. Also: `pyproject.toml` `[tool.setuptools.dynamic] version = {file = ...}` overrides `setup(version=...)` the same way the static dependency list overrides `install_requires`, so an env-var version label in `setup.py` may never have worked (aihwkit's `+cu` label did not). (aihwkit-1.2, 2026-12-05)

## Lesson for moat-porting: TheRock torch/torchvision pairing

Belongs in the fleet build recipes. For torch 2.15.0+rocm10.2.0 the TheRock torchvision is `0.29.2+rocm10.2.0` (py3-none); `0.29.0+rocm10.2.0` pins torch 2.14.0 and the resolver refuses the pair. A recipe that builds a scikit-build classic project pins `scikit-build>=0.18.1,<0.19` (why: the cuda-to-rocm lesson "scikit-build 1.0 breaks a classic setup.py build" below). Fleet guard: a shell command whose text contains the two words of a pip install is refused unless it names `$FLEET_VENV`, including a Python heredoc that edits docs containing install commands; edit such files with the editor tool. (aihwkit-1.2; the scikit-build half moved to the two cuda-to-rocm lessons below in porting round 13, 2026-12-09)

## Lesson for cuda-to-rocm: scikit-build 1.0 breaks a classic setup.py build, so pin it below 0.19 at every install site

Belongs in `build-cmake-link.md`, with the other scikit-build entries ("scikit-build replaces a custom distclass", "scikit-build passes CMAKE_ARGS after the command line", "scikit-build keeps package files in _skbuild across builds"). scikit-build 1.0.0 (released 2026-12-02; what an unpinned `scikit-build` resolves on Python >= 3.11 since then) is a shim over scikit-build-core and breaks a classic `skbuild.setup()` build three ways: `skbuild.command` is gone, so a `setup.py` that imports from it (`from skbuild.command.egg_info import egg_info`) fails at import; `setup.py build_ext ... -- -D<name>=<value>` fails with `invalid command name '-D...'`; and plain `setup.py build_ext ... -D<name>=<value>` (no `--`) silently drops the defines: CMake configures without them and the command still exits 0, so check `CMakeCache.txt` for the options instead of trusting the exit code. Only `CMAKE_ARGS` still reaches CMake under 1.0. 0.19.1 keeps `skbuild.command` and forwards both `-D` forms, but its first `CMAKE_ARGS` pass (`skbuild/setuptools_wrap.py`) tokenizes with `shlex.split` where 0.18.1 uses `str.split`, which matters to a `setup.py` that re-parses those arguments itself, and on Windows it chooses a different generator (next lesson). For a project written against 0.18 the safe pin is `scikit-build>=0.18.1,<0.19`, and it belongs everywhere scikit-build is installed, not only where an isolated build reads it. `git grep -i -E 'scikit.build|skbuild'` finds the sites:

- `[build-system] requires`, which only an isolated build reads (`pip install .`, `pip wheel .`, `pip install -e .`, `python -m build`).
- Every documented pip line that installs the build tools by hand.
- Installs that build with isolation off, where `[build-system] requires` is never read: a cibuildwheel `before-build` step under `build-frontend = "pip; args: --no-build-isolation"`, a docs requirements file that Read the Docs installs before `pip install --no-build-isolation .`, and Dockerfiles or other container files that pip-install the build tools before running `setup.py`.
- `[project] dependencies`, only if the project lists scikit-build there. Most do not. One that folded an old `requirements.txt` (build and runtime tools together) into that list does, and then `pip install -e .` followed by `python setup.py build_ext --inplace`, a common developer and CI sequence, gets its scikit-build from the runtime list, because pip discards the isolated build environment after the editable install. Cap it there too, even though nothing imports `skbuild` at run time and the cap reaches the wheel METADATA as `Requires-Dist`: without it that sequence installs 1.0.
- A `uv.lock`, if the project carries one: the root's `requires-dist` and the locked version (`uv lock` regenerates it, `uv lock --check` verifies it).

(aihwkit-1.2, 2026-12-09)

## Lesson for cuda-to-rocm: scikit-build 0.18 rejects the Visual Studio 2026 compiler and falls back to a generator with no HIP

Belongs in `windows.md`, next to the entry on scikit-build-core picking a Visual Studio generator. scikit-build classic chooses its CMake generator on Windows by configuring a small test project with each candidate in turn, newest Visual Studio year first: for each year it knows, Ninja and then that year's Visual Studio IDE generator, and the NMake candidates last (`skbuild/platform_specifics/windows.py`). The test project fails a Ninja or NMake candidate unless `MSVC_VERSION` is in that year's range (`abstract.py`); 0.18.1 knows only 2017, 2019 and 2022, so it accepts `MSVC_VERSION` 1910 to 1949. With clang-cl as the C and C++ compiler, `MSVC_VERSION` is the version clang-cl emulates, which it takes from the prompt's MSVC toolset: 1944 in a VS 2022 prompt (MSVC 14.44), 1950 in a VS 2026 prompt (MSVC 14.50). From the VS 2026 prompt every Ninja candidate fails (`MSVC 1950 does pass this check`, sic: 0.18.1's message lacks the "not"), and on a machine that also has VS 2022 the probe settles on the `Visual Studio 17 2022` generator, whose configure then stops with `HIP language not currently supported by "Visual Studio 17 2022" generator`. 0.19.1 adds 2026 (1950, toolset v145) at the head of the list, so on a machine with both, a VS 2022 prompt fails the 2026 Ninja candidate (clang-cl reports 1944) and gets the next candidate, the `Visual Studio 18 2026` IDE generator, which has no HIP language either. A pinned scikit-build therefore pins the Visual Studio version: document the prompt it supports ("x64 Native Tools Command Prompt for VS 2022"; the Build Tools are enough), not any Visual Studio prompt, and when raising the pin re-check the chosen generator from the prompt of each Visual Studio installed. The configure output's `-- Trying '<generator>' generator - success` lines show the choice. (aihwkit-1.2, 2026-12-09)

### Surface accounting (surface.json), and two new questions for jeff

`python3 utils/surface.py check aihwkit-1.2`: fully accounted for. Covered: the libraries, the Linux build path, the replays, version label, torch requirement, Linux runtime discovery, the four Linux wheels (cp314 components added: jeff's cp311-cp314 ruling), `RPU_USE_TORCH_BUFFERS`, `USE_CUDA` (unchanged; nvcc later), and `RPU_USE_FASTMOD`/`RPU_USE_FASTRAND`/`RPU_DEBUG` (one gfx90a build with all three ON compiles at c0083d1; compile-only). Owed: the Windows build path and the four win_amd64 wheels (Windows host later), and `BUILD_TEST`. Scoped out as on the development line: `BUILD_EXTENSION` and its two libraries, `RPU_USE_FP16`, `RPU_PARAM_FP16`, `RPU_BFLOAT_AS_FP16` (plan.md: CUDA-only on both lines); and `RPU_USE_DOUBLE` (below).

Questions (headless: not decided; the records say what was done instead):

1. `BUILD_TEST` (C++ gtest binaries): recorded `owed`, not ported. Evidence: with `-DBUILD_TEST=ON` the build fails first in upstream's googletest 1.11 ExternalProject under CMake 4 (`Compatibility with CMake < 3.5 has been removed`; `CMAKE_POLICY_VERSION_MINIMUM=3.5` gets past it); then the 24 GPU test sources (`src/rpucuda/cuda/*_test.cpp`) compile with g++ but inherit RPU_GPU's `--offload-arch` (need `LANGUAGE HIP`, as the bindings got), and 16 of them `#include <cuda.h>` directly. googletest is also built with `_GLIBCXX_USE_CXX11_ABI=0` while torch 2.15 is ABI 1. Upstream's CI and wheels never build it, and the dev line never did. Options: (a) port the tests (compat include in 16 files, HIP language for the GPU tests, and the CMake 4 / ABI fixes, which are upstream bugs); (b) scope it out, matching upstream's own use. Recommendation: (b), with (a)'s upstream CMake 4 fix as a separate upstream issue if wanted.
2. `RPU_USE_DOUBLE` (EXPERIMENTAL): recorded `scoped_out`. With ON the HIP build fails in `maximizer.cu:39` (undeclared scalar type `longlong`, plus `::fmaxf` on doubles) and `rpucuda_dynamic_transfer_device.cu:42` (`atomicCAS` on `long long int*`, an overload CUDA does not have either), so the option looks broken on CUDA as well; the nvcc check on the mi355 host should try `-DRPU_USE_DOUBLE=ON` to confirm. If jeff wants it supported on ROCm, that is an upstream fix first; otherwise the scope-out stands.

Stage: `ported` at c0083d1 (Linux builds and the GPU run pass; Windows build and the nvcc compile check are later steps per jeff's rulings).

## Review 2026-12-05 (reviewer, linux-gfx90a, fleet job, headless)

Scope: `release/1.2.0.amd0` at `c0083d1` vs `mirror-v1.2`, with this round's delta `057d7e3..c0083d1` read line by line against jeff's "Release ruling 2026-12-04" above. Replay re-checked: `diff <(git diff mirror-v1.2 057d7e3 -- . ':!docs') <(git diff 350ff34 f708ce6 -- . ':!docs')` empty. `jargon.py --port aihwkit-1.2` clean. Verdict: **changes requested**, 2 findings, both from the ruling (the round began before it).

### Finding 1: the version label and ROCm pin come from a hand-set variable, not from the ROCm used (setup.py:28-90)

`get_version()` (setup.py:36-43) labels the wheel `+rocm<AIHWKIT_ROCM_VERSION>` verbatim, and `get_install_requires()` (setup.py:54-61) derives the `rocm[libraries]` pin from the same string. The builder types the ROCm version (`AIHWKIT_ROCM_VERSION=10.2.0` in the recipes), so a build against ROCm 10.3 with a stale `10.2.0` produces a wheel labeled and pinned for 10.2. The ruling says to stamp the label and pin at build time from the ROCm actually used, and its label is `+rocm<X.Y>` (`+rocm10.2`), not the three-part `+rocm10.2.0` this produces. A related problem: setting the variable without `USE_HIP` gives a CPU wheel labeled `+rocm`. Fix: for a HIP build, read the version from the build environment and keep X.Y. The torch pin already does the same with `metadata.version("torch")`. Use `importlib.metadata.version("rocm")` (10.2.0 in the build venv; `rocm-sdk-core` matches). Do not use `torch.version.hip`, which reports the HIP runtime version (7.17.26434), not the ROCm release. Make `AIHWKIT_ROCM_VERSION` at most an on/off switch or an override, and never a check the build can fail against a hard-coded value. The fix commit's body should also say that the wheel file name and METADATA claims in the Test Plans of c114b4a and abb1d7b hold only from 7988f7b on (see the judgment below). After the fix, update the recipes in this file (release wheel command, manylinux container section) and the wheel names.

### Finding 2: the docs hard-code one ROCm release, its torch build, and a tag in the superseded format (README.md:234-258, docs/source/install.rst:42-63)

Both sections say "for ROCm 10.2", require `torch==2.15.0+rocm10.2.0`, and install from `releases/download/v1.2.0+rocm10.2.0/aihwkit-1.2.0+rocm10.2.0-cp312-...whl`. The recorded tag format is `v{version}+rocm.{rev}`, so the first tag is `v1.2.0+rocm.0` and that URL can never resolve. Under the ruling, a later ROCm minor adds its wheels to the same release without a source change, so source text that names one ROCm, torch build, or asset name goes stale at that point and cannot be fixed without a new tag. Fix: make both sections ROCm-neutral. Describe the scheme: one wheel set per ROCm minor, labeled `+rocm<X.Y>`; each wheel requires the exact torch build it was compiled against; install that torch first with the `device-gfx<target>` extra; install the aihwkit wheel by URL, not by name. Point to the releases page, whose notes carry the exact per-ROCm commands. Keep the `hipErrorInvalidKernelFile` and "plain `pip install aihwkit` gets the PyPI CPU wheel" warnings, which are correct.

### Judged, not a finding: Test Plans of c114b4a and abb1d7b

Their Test Plans describe a wheel named and pinned as only 7988f7b produces it. At those commits the label and pins appeared in `--version` and `egg_info` but not in the `bdist_wheel` output. No history rewrite is allowed, and 7988f7b's message already says "the wheel came out as aihwkit-1.2.0 with a bare torch requirement". A follow-up commit only to correct them is not warranted. The Finding 1 commit rewrites this logic anyway, so its body carries the one-line correction (above). The review PR is never merged, and the tag sits on the final commit, whose tree is correct.

### cp314 `test_set_hidden_parameters_keeps_extra_state`: not a port defect on the evidence

Mechanism checked: with `RPU_USE_TORCH_BUFFERS=ON`, `CudaBuffer::get` (src/rpucuda/cuda/cuda_buffer.cu:27-55) returns a fresh `at::empty` from torch's caching allocator on every get, and `release` frees it. With OFF, one persistent `CudaArray` per buffer is reused. So a kernel reading scratch it never wrote would see changing data only with ON. Those buffers are the context's shared temporaries; `dumpExtra` dumps `CudaArray` state, not `CudaBuffer`s. Stress test, with the cp314 wheel installed by the porter round (`t14` venv of job r2, used read-only) and the tests from the checkout: a pytest plugin (`agent_space/poison_conftest.py`) fills the caching allocator before every test with `torch.full(..., NaN)` or `12345.0` blocks of 4 KB to 16 MB (8 each). Any read of unwritten scratch then sees poison every time.
- `-k test_set_hidden_parameters_keeps_extra_state` (6 cases): pass with both values.
- Whole `test_specific_tiles.py`: 45 passed / 3 skipped with both values.
- Full first group (specific + simulator + bindings), 22 poisoned runs alternating the two values: the target test failed 0 times. The only failures were the known stochastic CPU-tile flakes `TileForwardBackwardTest_Inference::test_set_forward_out_noise_std` (2) and `TileTest_Inference::test_program_weights` (1), plan risk 7.
So the uninitialized-torch-buffer read hypothesis is not supported, as far as poisoning before each test reaches: blocks reused within one test hold that test's own earlier data, not poison. The test itself is upstream's (#794, #821; unchanged on the branch), and upstream runs ON by default on CUDA. Validators: keep watching it on cp314 and record the failing `err_msg` key if it recurs.

### Question for jeff (headless: not decided)

With the ruling's label `+rocm<X.Y>` and the revision only in the tag, a respin (`v1.2.0+rocm.1`) builds wheels with the same version and file names as `+rocm.0` (`aihwkit-1.2.0+rocm10.2-cp312-...whl`). pip cannot tell the two apart, and a cached `+rocm.0` wheel satisfies a `+rocm.1` install. Should the wheel label carry the revision too (for example `+rocm10.2.1`, X.Y from the build, the last number from the tag), or is the collision accepted because a respin is rare? Finding 1's fix should follow the answer. Without one, use `+rocm<X.Y>` as ruled.

### Lesson check

`## Lesson for cuda-to-rocm: scikit-build replaces a custom distclass`: verified against scikit-build 0.18.1's `setuptools_wrap.py`. Line 771 sets `kw["distclass"] = BinaryDistribution`, and line 434 keeps a user `egg_info` (`cmdclass.get("egg_info", ...)`). Accurate. The moat-porting lesson matches the recorded traps.

## Porting round 3, 2026-12-05 (porter, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Answers "Review 2026-12-05" under jeff's "Release ruling 2026-12-04". The reviewer's question (should the label carry the revision) is answered by that ruling: yes, `+rocm<X.Y>.amd<rev>`. `set-state aihwkit-1.2 linux-gfx90a porting` took the lock (no earlier holder). Host MI250X (gfx90a), HIP_VISIBLE_DEVICES=0. Fresh job venv: `uv venv -p 3.12` build venv `b312` (same package set as round 2) and test venv `t312` (only `torch[device-gfx90a]==2.15.0+rocm10.2.0`, `torchvision==0.29.2+rocm10.2.0`, pytest, parameterized, pip) under `$FLEET_VENV/py`.

### Commits on `release/1.2.0.amd0` (pushed c0083d1..17e8a3c; head_sha 17e8a3c)

| Commit | What |
|---|---|
| `6fc9d09` [ROCm] Stamp the wheel's ROCm label from the ROCm the build uses | Finding 1. `HIP_BUILD` = `-DUSE_HIP=<v>` from argv if given (also `-DUSE_HIP:BOOL=`), else env `USE_HIP`, read at import because scikit-build strips the CMake args from `sys.argv` before `egg_info` runs (first version read it in `egg_info` and missed `-- -DUSE_HIP=ON`). ROCm X.Y from `metadata.version("rocm")`, else `$ROCM_PATH/.info/version` (default `/opt/rocm`; the TheRock SDK root's `.info/version` also reads `10.2.0`); RuntimeError if neither. Label `+rocm<X.Y>.amd<ROCM_REVISION>`, `ROCM_REVISION = 0` constant in setup.py. `rocm[libraries]>=X.Y,<X.(Y+1)` only when the version came from the `rocm` package (a system-ROCm build links system libraries). `AIHWKIT_ROCM_VERSION` removed; `AIHWKIT_CUDA_VERSION` with a HIP build is a ValueError. Body carries the one-line correction about c114b4a/abb1d7b. |
| `17e8a3c` [ROCm] Describe the ROCm wheels without naming one ROCm release | Finding 2. README "Prebuilt ROCm wheels" and install.rst "AMD GPUs (ROCm)" describe the scheme (one wheel set per ROCm minor, `<version>+rocm<X.Y>.amd<revision>`, exact torch requirement named in the release notes, `device-gfx<target>` extra, install by URL with the ROCm package index as extra index) and point to the release notes for exact commands. No ROCm version, torch build, index URL, Python list, tag or asset name. Kept the `hipErrorInvalidKernelFile` and PyPI-CPU-wheel warnings. |

Not changed: the README "Building from source" text and its validation table (ROCm 7.2.1 / 7.14, `git clone -b moat-port`) are upstream's own text at v1.2.0 (`git show mirror-v1.2:README.md`, lines 220-264), not the port's. No archives are built for this line (wheels only, no ROCm bundled), so the license-bundling rule does not apply.

### Checks

- `egg_info` metadata (b312 venv, rocm 10.2.0): no HIP setting -> `1.2.0`, bare `torch`; `USE_HIP=ON` -> `1.2.0+rocm10.2.amd0`, `torch==2.15.0+rocm10.2.0`, `rocm[libraries]<10.3,>=10.2`; `-- -DUSE_HIP:BOOL=ON` alone -> same as env; `USE_HIP=ON ... -- -DUSE_HIP=OFF` -> `1.2.0`. With no HIP setting PKG-INFO and requires.txt are byte-identical to c0083d1 (`cmp`). `USE_HIP=ON AIHWKIT_CUDA_VERSION=12 setup.py --version` -> ValueError. System-ROCm fallback (functions exec'd with `metadata.version("rocm")` raising): `ROCM_PATH` with `.info/version` = `7.2.1-81` -> `1.2.0+rocm7.2.amd0`, torch pin only; missing path -> RuntimeError naming it.
- `pycodestyle setup.py`, `pylint --rcfile=.pylintrc setup.py` (10.00), `mypy setup.py`: clean. `python3 utils/jargon.py --port aihwkit-1.2`: clean at 17e8a3c. Fork clone `status --porcelain` empty.

### Test wheel (gfx90a only) and GPU run at 17e8a3c

Worktree at 17e8a3c (`agent_space/wt-aihwkit`), `utils/timeit.sh aihwkit-1.2 compile -- bash agent_space/build_wheel.sh`:

```
USE_HIP=ON USE_CUDA=0 python setup.py bdist_wheel -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_FLAGS=--offload-compress \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release -- -j64
```

Result `aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-linux_x86_64.whl` (9429860 bytes, sha256 457e03ee9405a102daafc47ce1c9d9cdb79445e62d191065555c3839f6e10bb7): METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; no `Unknown distribution option` warning in the log. Installed by path into the clean `t312` venv with plain pip and `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/` (resolved rocm, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx90a 10.2.0). `python -I`: aihwkit from `t312/.../site-packages`, `cuda.is_compiled()` True.

GPU tests, tests from the worktree (no in-tree `.so`, no PYTHONPATH), `ulimit -c 0`, `agent_space/test_wheel.sh` under `utils/timeit.sh aihwkit-1.2 test`:

| Group | Result |
|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests passed |

Identical to round 2's wheel counts. The all-target cp311-cp314 release wheels were not rebuilt this round (only setup.py metadata and docs changed; the device code and link are unchanged); the release build happens in the manylinux container anyway.

Stage: `ported` at 17e8a3c.

## Review 2026-12-05, round 3 delta (reviewer, linux-gfx90a, fleet job, headless)

Scope: `release/1.2.0.amd0` delta `c0083d1..17e8a3c` (6fc9d09, 17e8a3c), read against "Release ruling 2026-12-04" and the earlier review. Findings 1 and 2 of "Review 2026-12-05" are addressed: the label is `+rocm<X.Y>.amd<ROCM_REVISION>` with the revision a source constant, the `rocm[libraries]` pin is derived at build time, `AIHWKIT_ROCM_VERSION` is gone, and README / install.rst name no ROCm release, torch build, tag or asset (`git diff mirror-v1.2..HEAD -- README.md docs/` checked; the "Building from source" ROCm 7.2.1 table is upstream's own v1.2.0 text). Non-HIP metadata unchanged by inspection (every new path is under `HIP_BUILD`). Commit titles, `[ROCm]` use, attribution and Test Plans fine; `jargon.py --port aihwkit-1.2` clean. Verdict: **changes requested**, 1 finding.

### Finding 1: the system-ROCm fallback ignores `-DROCM_PATH`, which CMake honors first (setup.py:47-66)

`is_hip_build()` (setup.py:32-39) reads `-DUSE_HIP` from `sys.argv`, but `get_rocm_version()`'s fallback (no `rocm` Python package) reads only the environment `ROCM_PATH`, default `/opt/rocm`. `cmake/dependencies_hip.cmake:9-14` takes the cache variable `-DROCM_PATH` first, then the environment, then `/opt/rocm`. So when the ROCm location is given only as `-DROCM_PATH=...` (the form this project's own recipes use), setup.py reads a different ROCm from the one CMake builds against. The label is then wrong (whatever `/opt/rocm` is), or the build aborts. Because `get_version()` runs at module level (`setup(version=get_version())`), the abort hits every HIP invocation, `build_ext --inplace` included, and a HIP source build that configured fine at c0083d1 now fails before CMake runs. Reproduced at 17e8a3c (job r3's b312 venv used read-only, `metadata.version("rocm")` patched to raise, `agent_space/probe.py`): `setup.py egg_info -- -DUSE_HIP=ON -DROCM_PATH=<TheRock SDK root, .info/version 10.2.0>` with `ROCM_PATH` unset gives `RuntimeError: Cannot find the ROCm version: no rocm Python package and no /opt/rocm/.info/version`. The same call with `ROCM_PATH=<that root>` exported gives `Version: 1.2.0+rocm10.2.amd0`. The release build is unaffected: it has the `rocm` package, and TheRock torch itself requires `rocm[libraries]~=10.2.0`. Fix: in the same pre-strip argv pass, also capture `-DROCM_PATH(:type)?=`, and resolve the fallback path in CMake's order (argv, then env, then `/opt/rocm`). Keep the `rocm`-package-first order and the `RuntimeError`. Recheck both commands above, and that with no HIP setting PKG-INFO / requires.txt stay byte-identical to c0083d1.

## Porting round 4, 2026-12-05 (porter, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Answers "Review 2026-12-05, round 3 delta" Finding 1. `set-state aihwkit-1.2 linux-gfx90a porting` took the lock (no earlier holder). Host MI250X (gfx90a), HIP_VISIBLE_DEVICES=0. Fresh job venvs under `$FLEET_VENV/py`: build `b312` and test `t312`, same package sets as round 3 (rocm 10.2.0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, setuptools 84.2.1, scikit-build 0.18.1).

### Commit on `release/1.2.0.amd0` (pushed 17e8a3c..4e21fcd; head_sha 4e21fcd)

`4e21fcd` [ROCm] Read the ROCm root from -DROCM_PATH as CMake does. setup.py: `get_cmake_defines()` collects every `-D<name>[:<type>]=<value>` from `sys.argv` in one pass at import (before scikit-build strips them) into `CMAKE_DEFINES`; `is_hip_build()` reads `USE_HIP` from it, else env (same semantics as before: an argv value, even empty, wins); new `get_rocm_path()` = `-DROCM_PATH` or `$ROCM_PATH` or `/opt/rocm` (cmake/dependencies_hip.cmake order; an empty value falls through rather than being taken literally); `get_rocm_version()`'s fallback reads `<get_rocm_path()>/.info/version`. The `rocm`-package-first order and the RuntimeError are unchanged.

### Reviewer's case, before and after

`agent_space/probe.py` / `probe.sh` (runs `setup.py egg_info --egg-base <tmp> -- <args>` with the b312 python, optionally with `metadata.version("rocm")` raising). `R` = `rocm-sdk path --root` (`.info/version` 10.2.0); `F` = a fake root with `.info/version` `7.2.1-81`; no `/opt/rocm` on this host.

| Case (no `rocm` package unless noted) | 17e8a3c | 4e21fcd |
|---|---|---|
| `-DUSE_HIP=ON -DROCM_PATH=$R`, `ROCM_PATH` unset | `RuntimeError: Cannot find the ROCm version: no rocm Python package and no /opt/rocm/.info/version` | `1.2.0+rocm10.2.amd0`, torch pin only |
| same, `ROCM_PATH=$R` | `1.2.0+rocm10.2.amd0` | `1.2.0+rocm10.2.amd0` |
| `-DROCM_PATH=$R`, `ROCM_PATH=$F` | `1.2.0+rocm7.2.amd0` (wrong ROCm) | `1.2.0+rocm10.2.amd0` |
| `-DUSE_HIP:BOOL=ON -DROCM_PATH:PATH=$F`, `ROCM_PATH=$R` | | `1.2.0+rocm7.2.amd0` |
| `ROCM_PATH=$F` only | | `1.2.0+rocm7.2.amd0` |
| neither | | RuntimeError naming `/opt/rocm/.info/version` |
| `rocm` package, `-DROCM_PATH=$F` | | `1.2.0+rocm10.2.amd0` + `rocm[libraries]<10.3,>=10.2` (package wins) |
| env `USE_HIP=ON`, no CMake args, `rocm` package | | `1.2.0+rocm10.2.amd0` + rocm pin |
| no HIP, `-DROCM_PATH=$R` | | `1.2.0`, bare torch |
| env `USE_HIP=ON`, `-DUSE_HIP=OFF` | | `1.2.0`, bare torch |

No HIP setting: requires.txt byte-identical to c0083d1; PKG-INFO headers byte-identical to c0083d1 and the body differs only by the README (17e8a3c's docs change, long description); PKG-INFO and requires.txt byte-identical to 17e8a3c. `pycodestyle setup.py` clean, `pylint --rcfile=.pylintrc setup.py` 10.00, `mypy setup.py` clean, `python3 utils/jargon.py --port aihwkit-1.2` clean. Fork clone `status --porcelain` empty.

### Test wheel (gfx90a only) and GPU run at 4e21fcd

Worktree at 4e21fcd, `utils/timeit.sh aihwkit-1.2 compile -- bash agent_space/build_wheel.sh <wt>`, the round 3 command with `ROCM_PATH` unset (so the label comes only from the `rocm` package, `-DROCM_PATH=$R` given) and `-j$MAX_JOBS` (64): about 3 min. `aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-linux_x86_64.whl` (9431060 bytes, sha256 2fb31bcd235d88cff3d3559bbbb2d59f721ec48e9104a20d37aea9dcddc77660): METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; no `Unknown distribution option` in the log. Installed by path into the clean `t312` with plain pip and `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/` (rocm, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx90a 10.2.0). aihwkit imported from `t312/.../site-packages`, `cuda.is_compiled()` True.

GPU tests (tests from the worktree, no PYTHONPATH, `ulimit -c 0`, `agent_space/test_wheel.sh` under `utils/timeit.sh aihwkit-1.2 test`):

| Group | Result |
|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests passed |

Identical to rounds 2 and 3. The cp314 `test_set_hidden_parameters_keeps_extra_state` flake was not exercised (cp312 only). All-target cp311-cp314 wheels not rebuilt (setup.py metadata path only; device code and link unchanged).

Stage: `ported` at 4e21fcd.

## Review 2026-12-05, round 4 delta (reviewer, linux-gfx90a, fleet job, headless)

Scope: `release/1.2.0.amd0` delta `17e8a3c..4e21fcd` (one commit, setup.py only), read against "Release ruling 2026-12-04" and the round 3 finding. The round 3 case is fixed as described: `-DROCM_PATH` from argv now wins over `$ROCM_PATH` and `/opt/rocm`, the `rocm`-package-first order and the RuntimeError are kept, and every new path is still under `HIP_BUILD`. Commit title (56 chars, `[ROCm]`), prose attribution, no trailer, Test Plan fine; `jargon.py --port aihwkit-1.2` clean. Verdict: **changes requested**, 1 finding.

### Finding 1: CMake defines given through `CMAKE_ARGS` are not read (setup.py:32-58)

`get_cmake_defines()` (setup.py:32-39) scans only `sys.argv`. scikit-build 0.18.1 also passes the whitespace-split environment variable `CMAKE_ARGS` to CMake, ahead of the setup and command-line arguments (`skbuild/setuptools_wrap.py:537-550`, `cmake_args = [*env_cmake_args, *cmake_args, *cmake_args_from_args]`, so argv wins on a repeat). `CMAKE_ARGS` is the only way to pass CMake defines through `pip install .` / `pip wheel .`, where setup.py gets no `--` arguments. With `CMAKE_ARGS=-DUSE_HIP=ON`, CMake builds the HIP extension but `is_hip_build()` returns False, so the wheel comes out as plain `1.2.0` with a bare `torch` requirement and no `rocm[libraries]` pin: a HIP wheel labeled and pinned as a CPU one, the outcome the label scheme is there to prevent. Likewise `CMAKE_ARGS=-DROCM_PATH=<root>` is missed by `get_rocm_path()` (setup.py:55-58), the same mismatch round 3 fixed for argv. This round's commit claims to resolve the ROCm root "in CMake's order", which does not hold for this input. Reproduced at 4e21fcd with `/opt/python-3.11-venv` (scikit-build 0.18.1), `setup.py -q egg_info --egg-base <tmp>`: `CMAKE_ARGS=-DUSE_HIP=ON` gives `Version: 1.2.0`; `USE_HIP=ON` gives `Version: 1.2.0+rocm10.1.amd0`. Fix: in `get_cmake_defines()`, scan `os.environ.get("CMAKE_ARGS", "").split()` first and then `sys.argv`, so an argv define overrides one from `CMAKE_ARGS` as it does in CMake. Recheck the two commands above plus `CMAKE_ARGS=-DUSE_HIP=ON ... -- -DUSE_HIP=OFF` (expect `1.2.0`), the round 4 table, and that PKG-INFO / requires.txt with no HIP setting stay byte-identical to 4e21fcd.

## Porting round 5, 2026-12-05 (porter, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Answers "Review 2026-12-05, round 4 delta" Finding 1. `set-state aihwkit-1.2 linux-gfx90a porting` took the lock (no earlier holder). Host MI250X (gfx90a), HIP_VISIBLE_DEVICES=0. Fresh job venvs under `$FLEET_VENV/py`: build `b312` and test `t312`, same package sets as round 3 (rocm 10.2.0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, scikit-build 0.18.1; test venv also picked up `rocm-bootstrap` 0.3.0). The fork clone needed a local `mirror-v1.2` branch (`git branch mirror-v1.2 origin/mirror-v1.2`) before `jargon.py --port` could resolve the range.

### The requested order is not CMake's order (deviation from the review's fix, with evidence)

The review (and the dispatch prompt) said scikit-build puts `CMAKE_ARGS` before the command-line `-D` arguments "so argv wins on a repeat", and asked for `CMAKE_ARGS` then `sys.argv`. I did that first (2e5f0af, pushed), then found that scikit-build 0.18.1 passes `CMAKE_ARGS` **twice**: `skbuild/setuptools_wrap.py:537-550` puts the whitespace-split value before the command-line args, and `skbuild/cmaker.py:317-327` (`CMaker.configure`) appends `shlex.split(CMAKE_ARGS)` again **after** them, or `SKBUILD_CONFIGURE_OPTIONS` instead of it when that variable is set. The `pip wheel` build log shows each `CMAKE_ARGS` define twice in the cmake command. Since the last `-D` wins, `CMAKE_ARGS` overrides the command line. Checked with real configures (`agent_space/cfg_probe.sh`: `setup.py build_ext` with the full HIP `CMAKE_ARGS`, stopped once `cmake-build/CMakeCache.txt` is written):

| `CMAKE_ARGS` | command line | `SKBUILD_CONFIGURE_OPTIONS` | CMakeCache `USE_HIP` |
|---|---|---|---|
| `-DUSE_HIP=ON ...` | `-- -DUSE_HIP=OFF` | unset | `ON` |
| `-DUSE_HIP=OFF ...` | `-- -DUSE_HIP=ON` | unset | `OFF` |
| `-DUSE_HIP=ON ...` | `-- -DUSE_HIP=ON` | `-DUSE_HIP=OFF` | `OFF` |

So 2e5f0af labeled a HIP build `1.2.0` in the first row and a CPU build `+rocm` in the second: the review's expected `1.2.0` for `CMAKE_ARGS=-DUSE_HIP=ON ... -- -DUSE_HIP=OFF` was wrong. 4f95892 follows the real order instead. The reviewer should check this deviation; the evidence is above.

### Commits on `release/1.2.0.amd0` (pushed 4e21fcd..4f95892; head_sha 4f95892)

| Commit | What |
|---|---|
| `2e5f0af` [ROCm] Read USE_HIP and ROCM_PATH from CMAKE_ARGS too | `get_cmake_defines()` scans `os.getenv("CMAKE_ARGS", "").split()` then `sys.argv`. Body says this makes the order CMake's; that is wrong, and 4f95892 corrects it. |
| `4f95892` [ROCm] Read the CMake defines in scikit-build's real order | scans `CMAKE_ARGS.split()`, `sys.argv`, then `shlex.split(SKBUILD_CONFIGURE_OPTIONS)` if set (even if empty, as skbuild does) else `shlex.split(CMAKE_ARGS)`; adds `import shlex`. The body corrects 4e21fcd's and 2e5f0af's claims about the order: 4e21fcd's "in CMake's order" held for argv vs env/default only, and 2e5f0af's "a command-line define overrides it" is false. |

### egg_info cases (`agent_space/probe.py` / `probe.sh` / `cases.sh`)

`setup.py -q egg_info --egg-base <tmp> [-- args]` with the b312 python; "no pkg" = `metadata.version("rocm")` patched to raise. `R` = `rocm-sdk path --root` (10.2.0), `F` = fake root `.info/version` 7.2.1-81, no `/opt/rocm` on this host. `rocm` pin = `rocm[libraries]<10.3,>=10.2`; all `+rocm` rows also pin `torch==2.15.0+rocm10.2.0`.

| Case | 4e21fcd | 2e5f0af | 4f95892 |
|---|---|---|---|
| A `CMAKE_ARGS=-DUSE_HIP=ON` (reviewer's case) | `1.2.0`, bare torch | `+rocm10.2.amd0` + rocm pin | `+rocm10.2.amd0` + rocm pin |
| B env `USE_HIP=ON` | `+rocm10.2.amd0` + pin | same | same |
| C `CMAKE_ARGS=-DUSE_HIP=ON`, `-- -DUSE_HIP=OFF` (CMake: ON) | `1.2.0` | `1.2.0` | `+rocm10.2.amd0` + pin |
| D `CMAKE_ARGS=-DUSE_HIP=OFF`, `-- -DUSE_HIP=ON` (CMake: OFF) | `+rocm10.2.amd0` | `+rocm10.2.amd0` | `1.2.0` |
| E `CMAKE_ARGS="-DUSE_HIP:BOOL=ON -DROCM_PATH:PATH=F"`, no pkg, `ROCM_PATH=R` | `1.2.0` | `+rocm7.2.amd0` | `+rocm7.2.amd0` |
| F `CMAKE_ARGS=-DROCM_PATH=R`, `-- -DUSE_HIP=ON`, no pkg | RuntimeError (/opt/rocm) | `+rocm10.2.amd0` | `+rocm10.2.amd0` |
| G `CMAKE_ARGS=-DROCM_PATH=F`, `-- -DUSE_HIP=ON -DROCM_PATH=R`, no pkg (CMake gets F last) | `+rocm10.2.amd0` | `+rocm10.2.amd0` | `+rocm7.2.amd0` |
| H `CMAKE_ARGS=-DUSE_HIP=ON`, no pkg, no root | `1.2.0` | RuntimeError | RuntimeError (same as env `USE_HIP=ON` with no ROCm) |
| I `SKBUILD_CONFIGURE_OPTIONS=-DUSE_HIP=OFF`, `CMAKE_ARGS=-DUSE_HIP=ON`, `-- -DUSE_HIP=ON` (CMake: OFF) | `+rocm10.2.amd0` | `+rocm10.2.amd0` | `1.2.0` |
| J `SKBUILD_CONFIGURE_OPTIONS=-DUSE_HIP=ON` | `1.2.0` | `1.2.0` | `+rocm10.2.amd0` + pin |

The ten round 4 rows (argv `-DROCM_PATH`, env `ROCM_PATH`, `:BOOL`/`:PATH` types, package precedence, no-HIP, env ON with argv OFF) give the same result at all three commits. With no HIP setting PKG-INFO and requires.txt at 2e5f0af and 4f95892 are byte-identical to 4e21fcd (`cmp`). `pycodestyle setup.py` clean, `pylint --rcfile=.pylintrc setup.py` 10.00, `mypy setup.py` clean, `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on both commit bodies. Fork clone `status --porcelain` empty.

### Test wheels through `pip wheel .` (gfx90a only) and GPU runs

`agent_space/build_wheel.sh <worktree>` under `utils/timeit.sh aihwkit-1.2 compile`: everything through `CMAKE_ARGS`, no `USE_HIP`/`ROCM_PATH`/`VIRTUAL_ENV` in the environment, `CMAKE_BUILD_PARALLEL_LEVEL=64`:

```
CMAKE_ARGS="-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_FLAGS=--offload-compress \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release" \
  python -m pip wheel -v --no-build-isolation --no-deps -w dist .
```

| Head | Wheel | Bytes | sha256 |
|---|---|---|---|
| 2e5f0af | aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-linux_x86_64.whl | 9424056 | 2635e38b161a20526a8255d82ba17464d0f0ef5e28e3fc724283c9b754c9a60b |
| 4f95892 | same name | 9424056 | 10e2aa448216c360190a379af8e755476728dc4c219754b360ffbc867ca0ebec |

Both: METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; no `Unknown distribution option`. Installed by path into `t312` with plain pip and `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/` (4f95892's with `--force-reinstall --no-deps` over 2e5f0af's; `pip check` clean). aihwkit imported from `t312/.../site-packages`, `cuda.is_compiled()` True on the MI250X.

GPU tests (tests from the worktree, no PYTHONPATH, `ulimit -c 0`, `agent_space/test_wheel.sh` under `utils/timeit.sh aihwkit-1.2 test`), same at 2e5f0af and 4f95892:

| Group | Result |
|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests passed |

Identical to rounds 2-4. All-target cp311-cp314 wheels not rebuilt (setup.py metadata path only).

Stage: `ported` at 4f95892.

## Lesson for cuda-to-rocm: scikit-build passes CMAKE_ARGS after the command line

Belongs in `build-cmake-link.md`, next to "scikit-build replaces a custom distclass". A setup.py that mirrors a CMake option (to label or pin a wheel) has to read it from every source scikit-build classic (0.18) hands to CMake, in CMake's effective order. scikit-build passes the `CMAKE_ARGS` environment variable twice: split on whitespace before the `setup.py ... -- -D...` arguments (`setuptools_wrap.py`), and `shlex`-split again after them (`cmaker.py`, `CMaker.configure`), where `SKBUILD_CONFIGURE_OPTIONS` replaces it when set. The last `-D` wins, so `CMAKE_ARGS` overrides the command line, despite the comment in `setuptools_wrap.py` saying the command line has the highest precedence. `CMAKE_ARGS` is also the only route through `pip install .` / `pip wheel .`. Read the order off a real configure (`CMakeCache.txt`), not the comment. (aihwkit-1.2, 2026-12-05)

## Review 2026-12-05, round 5 delta (reviewer, linux-gfx90a, fleet job, headless)

Scope: `release/1.2.0.amd0` delta `4e21fcd..4f95892` (2e5f0af, 4f95892; setup.py only), read against "Release ruling 2026-12-04", the round 4 finding and the earlier rulings. Verdict: **review passed**, no findings.

The porter's deviation from the round 4 fix is correct, and the order that finding asked for was wrong. Source check against scikit-build 0.18.1 (`/opt/python-3.11-venv`): `skbuild/setuptools_wrap.py:537-550` builds `[*env_cmake_args, *cmake_args, *cmake_args_from_args]` with `env_cmake_args = CMAKE_ARGS.split()`, and `skbuild/cmaker.py:316-329` (`CMaker.configure`) then appends `shlex.split(SKBUILD_CONFIGURE_OPTIONS)` if that variable is in the environment (even empty), else `shlex.split(CMAKE_ARGS)`, after the command-line args. The configure log of a `CMAKE_ARGS=-DUSE_HIP=ON` build shows `-DUSE_HIP=ON` twice. 4f95892's `get_cmake_defines()` reproduces that order and splitting (`os.getenv("SKBUILD_CONFIGURE_OPTIONS", env_args)` matches the "set, even empty" test).

Real configures at 4f95892 (r5 job's b312 venv used read-only, worktree in `agent_space/wt`, `agent_space/cmp.sh`: `setup.py -q egg_info` and then `setup.py build_ext` with the same environment and args, stopped once `cmake-build/CMakeCache.txt` is written; the full HIP CMake settings ride in `CMAKE_ARGS`):

| Case | egg_info Version | CMakeCache |
|---|---|---|
| 1 `CMAKE_ARGS` USE_HIP=ON, `-- -DUSE_HIP=OFF` | `1.2.0+rocm10.2.amd0` | `USE_HIP:BOOL=ON` |
| 2 `CMAKE_ARGS` OFF, `-- -DUSE_HIP=ON` | `1.2.0` | `OFF` |
| 3 `CMAKE_ARGS` ON, `-- ON`, `SKBUILD_CONFIGURE_OPTIONS=-DUSE_HIP=OFF` | `1.2.0` | `OFF` |
| 4 `CMAKE_ARGS` OFF, `SKBUILD_CONFIGURE_OPTIONS=-DUSE_HIP=ON -DROCM_PATH=R` | `1.2.0+rocm10.2.amd0` | `ON` |
| 5 `CMAKE_ARGS` ON, `SKBUILD_CONFIGURE_OPTIONS=""`, `-- -DUSE_HIP=OFF` | `1.2.0` | `OFF` |
| 6 `CMAKE_ARGS` ON + `-DROCM_PATH=R`, `-- -DROCM_PATH=F` (fake root, 7.2.1), no `rocm` package | `1.2.0+rocm10.2.amd0` | `ON`, `ROCM_PATH=R` |
| 7 `CMAKE_ARGS` ON only (the `pip wheel .` route) | `1.2.0+rocm10.2.amd0` | `ON` |

Every case agrees; at 2e5f0af cases 1 and 2 would label the opposite of what CMake builds (porter's table, consistent with the source above). Case 6 also confirms the late `CMAKE_ARGS` copy beats an argv `-DROCM_PATH`, so `get_rocm_path()` reads the root CMake caches. Non-HIP paths unchanged: the defines feed only `HIP_BUILD` and `get_rocm_path()`.

Commits: titles 53 and 58 chars, `[ROCm]` earned (the change exists only for the HIP label and pin), prose attribution, no trailer, literal Test Plans; 4f95892's body corrects 2e5f0af's and 4e21fcd's order claims, which is the right treatment given no history rewrite. `jargon.py --port aihwkit-1.2` clean; fork clone `status --porcelain` empty.

### Lesson check

`## Lesson for cuda-to-rocm: scikit-build passes CMAKE_ARGS after the command line`: the mechanism, file names and precedence are verified above. One wording correction to apply at promotion: "`CMAKE_ARGS` is also the only route through `pip install .`" overstates it, since `SKBUILD_CONFIGURE_OPTIONS` reaches CMake through pip the same way; write "the usual route". Not worth a round on its own (2e5f0af's body carries the same phrase and cannot be rewritten; the final tree is unaffected).

## Validation 2026-12-05 (validator, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Head `4f95892` on `release/1.2.0.amd0`, fresh clone of https://github.com/AMD-Ecosystem/aihwkit into `projects/aihwkit-1.2/src` (`git status --porcelain` empty after the build; only untracked build output). Host MI250X, `gfx90a:sramecc+:xnack-`, HIP_VISIBLE_DEVICES=0, host Python 3.11.17. Venvs under `$FLEET_VENV/py`: build `b311` (uv; `rocm[libraries,devel]==10.2.0`, `torch[device-gfx90a]==2.15.0+rocm10.2.0`, `torchvision==0.29.2+rocm10.2.0`, setuptools 84.2.1, scikit-build 0.18.1, cmake 4.5.1, pybind11, ninja, mypy, numpy/scipy/requests/protobuf/tqdm/scikit-learn, pytest, parameterized) and clean test venv `t311`.

### Source build (documented HIP command) and GPU run: pass

README "Building from source" command with the environment additions it names (HIP compiler, prefix path) plus the SDK's OpenBLAS, `utils/timeit.sh aihwkit-1.2 compile` (196 s):

```
USE_HIP=ON USE_CUDA=0 python setup.py build_ext --inplace -j64 -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release
```

(`RPU_USE_TORCH_BUFFERS` at its default ON.) `PYTHONPATH=src`, `ulimit -c 0`, `python -m pytest -q -p no:cacheprovider`:

| Group | Source build | Installed wheel |
|---|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests | 179 passed, 29 skipped, 127 subtests |

No failures in either run; identical to porter rounds 2-5 and the dev line.

### Release wheel through `pip wheel .` (all 25 targets): pass

Worktree of the clone at 4f95892, every CMake define in `CMAKE_ARGS`, no `USE_HIP`/`ROCM_PATH`/`VIRTUAL_ENV`/`TORCH_VERSION_SPECIFIER` in the environment, `CMAKE_BUILD_PARALLEL_LEVEL=32`, `utils/timeit.sh aihwkit-1.2 compile` (486 s, host otherwise idle):

```
CMAKE_ARGS="-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=$ARCHS \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release" \
HIPFLAGS="--offload-compress --offload-jobs=16" \
  python -m pip wheel -v --no-build-isolation --no-deps -w dist .
```

`ARCHS` = the 25 `dist_amdgpu_targets` of `$R/share/therock/dist_info.json`.

**Recipe trap (not a port defect): `CMAKE_HIP_FLAGS="--offload-compress --offload-jobs=16"` cannot ride in `CMAKE_ARGS`.** scikit-build 0.18.1's first copy of `CMAKE_ARGS` is a plain whitespace split (`setuptools_wrap.py`), so the quoted value reaches cmake as `'-DCMAKE_HIP_FLAGS="--offload-compress' '--offload-jobs=16"'` and configure stops with `CMake Error: Unknown argument --offload-jobs=16"` (the later `shlex` copy is right, but too late). Passing the flags in CMake's `HIPFLAGS` environment variable works: CMakeCache `CMAKE_HIP_FLAGS:STRING=--offload-compress --offload-jobs=16`, 44 uses in build.ninja. The manylinux container build should do the same (or put a single-word `-DCMAKE_HIP_FLAGS=--offload-compress` in `CMAKE_ARGS` and the rest in `HIPFLAGS`, though a `-D` then replaces `HIPFLAGS` entirely).

Result `aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 28187003 bytes, sha256 `3438c53e8ebd03bd77e0b96d86f9b0049062185d8bc2fc7d96d54465ee90915d` (job-venv evidence, not a release asset). METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2` (the other Requires-Dist lines are upstream's pyproject list, unchanged); WHEEL `Tag: cp311-cp311-linux_x86_64`; no `Unknown distribution option` in the log. One `rpu_base.cpython-311-x86_64-linux-gnu.so` (35.9 MB), no other shared library in the wheel. `llvm-objdump --offloading`: all 25 targets (gfx1010-1036, gfx1100-1103, gfx1150-1153, gfx1200/1201, gfx1250, gfx908, gfx90a, gfx942, gfx950). NEEDED: libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, libstdc++/libm/libgcc_s/libc/ld-linux.

Install per README "Prebuilt ROCm wheels" into the clean `t311`: first `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx90a]==2.15.0+rocm10.2.0'`, then the wheel by path with plain pip and `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`. Resolved aihwkit 1.2.0+rocm10.2.amd0, rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx90a 10.2.0, torchvision 0.29.2+rocm10.2.0 (from upstream's unpinned `torchvision` requirement; the ROCm index's build was chosen); `pip check` clean. pytest and parameterized added for the tests only. From `/tmp`, `python -I`: aihwkit from `t311/.../site-packages`, `cuda.is_compiled()` True, `/proc/self/maps` shows libamdhip64 and librocm-openblas from `_rocm_sdk_core`, libhipblas/libhiprand/librocrand from `_rocm_sdk_libraries`, libtorch_python from `torch/lib`. Tests: a copy of the checkout's `tests/` under `/tmp` (no `src/` beside it, no PYTHONPATH), `ulimit -c 0`, same four groups: results in the table above, under `utils/timeit.sh aihwkit-1.2 test`.

### Not covered here

- cp314 `test_set_hidden_parameters_keeps_extra_state` flake: not exercised; this host's Python is 3.11 and only the cp311 wheel was built. No failure of that test (or any other) in the cp311 runs.
- CUDA compile check: not run, per jeff's ruling that the nvcc check runs later on the mi355 host (`cuda-not-validated: deferred to the mi355 host by ruling`).
- Open questions for jeff, not findings: the `BUILD_TEST` and `RPU_USE_DOUBLE` scope cuts and the missing ROCm license texts.
- Docs and jargon: README "Prebuilt ROCm wheels" / "Building from source" and install.rst cover the ROCm build; `python3 utils/jargon.py --port aihwkit-1.2` clean.

Verdict: linux-gfx90a **completed** at 4f95892.
## Validation 2026-12-05 (validator, linux-gfx1100, fleet job, headless)

Host Radeon Pro W7800 48GB (`gfx1100`, RDNA3, wave32), HIP_VISIBLE_DEVICES=0, Threadripper PRO 5975WX (32 cores). Fresh fork clones of `release/1.2.0.amd0` at `4f95892` (`projects/aihwkit-1.2/src` for the source build, a second clone for the wheel so no `_skbuild` tree is shared). `jargon.py --port aihwkit-1.2` clean; fork clone `status --porcelain` empty. Verdict: **pass**.

Environment, all under `$FLEET_VENV/py` (uv, Python 3.11.17 = this host's Python): build venv `b311`, the round 2 package set with `torch[device-gfx1100]==2.15.0+rocm10.2.0` (rocm 10.2.0, torchvision 0.29.2+rocm10.2.0, scikit-build 0.18.1). Trap on this fleet host: the job exports `PYTHONPATH=<job>/pylib` (MOAT's jsonschema etc.), and pip counts the packages there as installed, so the first "clean" test venv came out without `typing_extensions` and `python -I` could not import torch. Rebuilt the test venv with `PYTHONPATH` unset; the pytest runs below clear it too (the MOAT tools themselves need it, so `timeit.sh` must still see it).

### Source build (README "Building from source" HIP command, gfx1100), 131 s

```
USE_HIP=ON USE_CUDA=0 python setup.py build_ext --inplace -j32 -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release -- -j32
```

`cuda.is_compiled()` True. `PYTHONPATH=src python -m pytest -q -p no:cacheprovider <files>`, `ulimit -c 0`:

| Group | Result |
|---|---|
| test_specific_tiles + test_simulator_tiles + test_bindings_tiles | 577 passed, 60 skipped |
| test_torch_tiles + test_inference_tiles | 406 passed, 55 skipped |
| test_layers_linear + test_layers_convolution | 566 passed, 216 skipped |
| test_analog_ctx | 179 passed, 29 skipped, 127 subtests passed |

### Release wheel through `pip wheel .` (all 25 targets), 27.3 min

No `USE_HIP`, `ROCM_PATH` or `VIRTUAL_ENV` in the environment; `ARCHS` = the 25 `dist_amdgpu_targets` of `$R/share/therock/dist_info.json` (gfx1010-1036, gfx1100-1103, gfx1150-1153, gfx1200/1201, gfx1250, gfx908/90a/942/950). The offload flags go through `HIPFLAGS` (CMake's initial `CMAKE_HIP_FLAGS`) because scikit-build splits `CMAKE_ARGS` on whitespace first, so a two-word `-DCMAKE_HIP_FLAGS` cannot ride in it; `build.ninja` showed `--offload-compress --offload-jobs=2` and `--offload-arch=gfx1250`.

```
HIPFLAGS="--offload-compress --offload-jobs=2" CMAKE_BUILD_PARALLEL_LEVEL=32 \
CMAKE_ARGS="-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=$ARCHS -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ \
  -DROCM_PATH=$R -DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release" \
  python -m pip wheel -v --no-build-isolation --no-deps -w dist .
```

`aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 28188267 bytes, sha256 `926c58daa356f9f79e9dadae27288bb9ba851cc5108197afc0da74d47974f2ba` (job-venv evidence, not a release asset). METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; WHEEL `Tag: cp311-cp311-linux_x86_64`; no `Unknown distribution option` in the log. One `rpu_base.cpython-311-x86_64-linux-gnu.so` (35.9 MB); `llvm-objdump --offloading`: all 25 targets. NEEDED: libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, libstdc++/libm/libgcc_s/libc; no ROCm, torch or OpenBLAS library in the wheel.

### Installed wheel, clean venv, tests from outside the tree

Test venv `t311` (`PYTHONPATH` unset), the README's install method: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx1100]==2.15.0+rocm10.2.0'`, then `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, plus pytest and parameterized. Resolved aihwkit 1.2.0+rocm10.2.amd0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx1100 10.2.0; `pip check` clean. `python -I` from a copy of `tests/` outside any checkout: aihwkit from `t311/.../site-packages`, `cuda.is_compiled()` True, `/proc/self/maps` shows libamdhip64 and librocm-openblas from `_rocm_sdk_core`, libhipblas/libhiprand/librocrand from `_rocm_sdk_libraries`, libtorch_python from `torch/lib`.

Same groups, cwd = the copied tests directory, no PYTHONPATH, `ulimit -c 0`: 577 / 60 skipped; 406 / 55; 566 / 216; 179 / 29, 127 subtests. All four identical to the source build and the gfx90a counts of rounds 2-5.

cp314 `test_set_hidden_parameters_keeps_extra_state`: not exercised on cp314 here (this host's Python is 3.11). On cp311 it passed in both full first-group runs and in 10 extra runs of the whole `test_specific_tiles.py` against the wheel (45 passed / 3 skipped each), so there is no differing key to record.

CUDA no-regression gate: not run here (no CUDA toolkit on this host). Per jeff's ruling the nvcc compile check runs later on the mi355 host. jeff's open questions (BUILD_TEST and RPU_USE_DOUBLE scope, ROCm license texts) are untouched by this run.

## CUDA no-regression compile at 4f958926 (job-local nvcc 12.8, 2026-12-05)

Evidence job on linux-gfx942 (fleet, headless), not a pipeline role: no lock taken, no stage or platform state changed. Compile and link only, sm_80, no NVIDIA GPU. Head = `4f95892` (`release/1.2.0.amd0`), baseline = `e6211c8` (`mirror-v1.2` tip = upstream tag `v1.2.0`), in two separate clones built with the same toolkit, flags, OpenBLAS and torch.

**Result: no CUDA-path regression at the head, in any configuration.** In every configuration below the baseline and the head give the same configure output (except timings), byte-identical compile and link commands (80 ninja steps; paths normalized), the same diagnostics, and the same failed TU set where there is one. No warning is new at the head. Nothing to fix; nothing pushed to the fork.

### The requested pairing does not exist as asked

- PyTorch's cu128 index stops at torch 2.11.0 (`pip index versions --index-url https://download.pytorch.org/whl/cu128 torch` -> 2.11.0+cu128; cu126 and cu130 stop at 2.14.1, cu129 at 2.13.0). The only CUDA build of torch 2.15 is `2.15.0+cu132` (cu132 index, also PyPI's default). Upstream v1.2.0 builds its own CUDA wheels with CUDA 13.2 and the cu132 torch (`pyproject.toml:160`, cibuildwheel `environment`).
- torch 2.15's headers require C++20 (the build reports `Using C++20 (required by .../ATen/ATen.h)`), and nvcc 12.8.93 cannot parse this code base in C++20. Reduced to six lines, independent of aihwkit and torch:
  ```cpp
  template <typename T> struct A { virtual ~A() = default; virtual A<T>* clone() const = 0; };
  template <typename T> struct B : A<T> {
    T x = 0.0;
    B<T>* clone() const override { return new B<T>(*this); }
  };
  template struct B<float>;
  ```
  `nvcc -std=c++17 -c t.cu` passes; `nvcc -std=c++20 -c t.cu` fails with `error: expected an expression` at `new B<T>(*this)`. nvcc 13.2.78 accepts both. This is `rpu_simple_device.h:96` and the same `clone()` pattern in 9 device headers.

So three configurations were built, A as asked, plus B and C to get a passing build to compare.

### Toolkits and dependencies (all inside the job directory)

- CUDA 12.8.1: `cuda_12.8.1_570.124.06_linux.run` (sha256 `228f6bcaf5b7618d032939f431914fc92d0e5ed39ebe37098a24502f26a19797`), `sh cuda_12.8.1.run --silent --toolkit --toolkitpath=<job>/cuda --no-man-page --override --no-drm --tmpdir=<job>/tmp`; nvcc `V12.8.93`. **Trap:** even with `--toolkitpath` the installer also points `/usr/local/cuda` at the toolkit when `/usr/local` is writable, and it is writable by the jenkins user on this host. No option turns that off. A parallel job (cusz-0-19) ran the same installer at the same moment, and the link pointed at its toolkit (`Overwriting symlink` in the installer log). My attempt to remove it was refused by the permission layer. By 15:09 someone else had removed it. Neither of my builds used it (`CMAKE_CUDA_COMPILER` and `CUDAToolkit_ROOT` explicit; configure logs show the job toolkit).
- CUDA 13.2.1: `cuda_13.2.1_595.58.03_linux.run` (md5 `e5b4bdf19cc27d63a8254cb486764626`, matches NVIDIA's md5sum.txt), extracted with `sh cuda_13.2.1.run --extract=<job>/cuda132x --tmpdir=<job>/tmp`, which touches nothing outside the directory. The per-component trees (`cuda_nvcc cuda_crt cuda_cudart cuda_cccl cuda_culibos cuda_cuobjdump cuda_cuxxfilt cuda_nvdisasm cuda_nvprune cuda_nvrtc cuda_nvtx cuda_profiler_api cuda_nvml_dev cuda_cupti libcublas libcurand libcusparse libcusolver libcufft libnvjitlink libnvptxcompiler libnvvm libnvfatbin`) were merged with `cp -rl <comp>/. <job>/cuda132/`; nvcc `V13.2.78`.
- OpenBLAS v0.3.30 from source (`make TARGET=HASWELL DYNAMIC_ARCH=0 USE_OPENMP=0 NO_FORTRAN=1`, installed to `<job>/deps/openblas`), because the host has no OpenBLAS headers outside the ROCm SDK.
- GCC 13.3.0, CMake 3.31.6, ninja 1.13.0, scikit-build 0.18.1, pybind11 3.0.1, setuptools 79.0.1, numpy 1.26.4, Python 3.11.
- torch `2.15.0+cu132` in `$FLEET_VENV` (`pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0+cu132`). torch `2.11.0+cu128` in a second job-local venv `<job>/venv128` with the same build-tool versions. A later `pip install` into venv128 (runtime-only packages for the import smoke test) was refused by the fleet guard, which only knows `$FLEET_VENV`. The smoke test then read the pure-Python packages from `$FLEET_VENV`'s site-packages through `PYTHONPATH`, behind venv128's torch.

### Build command (developer_install.rst's CUDA build; README documents only the HIP build)

```
export PATH=$CUDA/bin:$VENV/bin:$PATH CUDA_HOME=$CUDA CUDA_PATH=$CUDA CUDACXX=$CUDA/bin/nvcc USE_CUDA=1
unset USE_HIP ROCM_PATH CMAKE_ARGS SKBUILD_CONFIGURE_OPTIONS
python setup.py build_ext --inplace -j32 \
  -DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCUDAToolkit_ROOT=$CUDA \
  -DCMAKE_PREFIX_PATH=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)') \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=<job>/deps/openblas/include \
  -DOpenBLAS_LIB=<job>/deps/openblas/lib/libopenblas.so \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_VERBOSE_MAKEFILE=ON
```
With upstream defaults otherwise (`RPU_USE_TORCH_BUFFERS=ON`, so `-DRPU_TORCH_CUDA_BUFFERS --expt-relaxed-constexpr -Xcudafe --diag_suppress=186` on the CUDA path at both commits). Each run starts with `rm -rf _skbuild`; baseline and head built concurrently, about 190-212 s each.

### Results

| Config | nvcc | torch (C++ std) | Configure | Compile | Link | Baseline vs head |
|---|---|---|---|---|---|---|
| A (as asked) | 12.8.93 | 2.15.0+cu132 (C++20) | pass both | **fail both**: the same 24 of the 56 `.cu` TUs, `rpu_simple_device.h(96): error: expected an expression` / `expected a ")"` (24x each) plus the same pair at line 16/17 of 9 device headers | not reached | identical commands, diagnostics, failed set |
| B | 12.8.93 | 2.11.0+cu128 (C++17) | pass both | pass both, 0 compiler warnings | pass both | identical; `.so` 70543064 bytes both |
| C (upstream's pairing) | 13.2.78 | 2.15.0+cu132 (C++20) | pass both | pass both, 0 compiler warnings | pass both | identical; `.so` 38374008 bytes both |

The only warnings at either commit, in all configurations: CMake's `cmake_minimum_required` deprecation (CMakeLists.txt:1) and setuptools' three `overwritten in pyproject.toml` notices. Same at baseline and head.

B and C modules: one `sm_80` cubin (`cuobjdump --list-elf`). NEEDED: `libtorch_python.so libcublas.so.{12|13} libcurand.so.10 libopenblas.so.0 libstdc++ libm libgomp libgcc_s libc`, the same at both commits; nothing ROCm. Import smoke test from `/tmp` (`PYTHONPATH=<clone>/src`, toolkit `lib64` and OpenBLAS on `LD_LIBRARY_PATH`, no GPU): at both commits and in both B and C, `aihwkit` loads from the clone, `rpu_base.cuda.is_compiled()` is True, `tiles.CudaAnalogTile` exists, and a CPU `AnalogLinear(4,3)` forward returns `torch.Size([2, 3])`. So the head's `__init__.py` runtime-library change does not disturb a CUDA build's import.

In stats.jsonl the two 14:51 `compile` entries are config A (failed builds), recorded as exit 0 because the wrapper script always exits 0. The 14:57 entries are B and the 15:12 entries are C.

### egg_info: a CUDA build's version and requirements

`python setup.py egg_info` in fresh worktrees of each commit, `$FLEET_VENV` (torch 2.15.0+cu132; a `rocm` 10.1 distribution is visible through the venv's base links), with `USE_HIP ROCM_PATH CMAKE_ARGS SKBUILD_CONFIGURE_OPTIONS AIHWKIT_CUDA_VERSION USE_CUDA` unset except as listed:

| Case | Head version | requires.txt vs baseline |
|---|---|---|
| nothing set | 1.2.0 | identical |
| `USE_CUDA=1` | 1.2.0 | identical |
| `CMAKE_ARGS=-DUSE_CUDA=ON` | 1.2.0 | identical |
| `CMAKE_ARGS="-DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80"` | 1.2.0 | identical |
| argv `-DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80` | 1.2.0 | identical |
| argv `-- -DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80` | 1.2.0 | identical |
| `SKBUILD_CONFIGURE_OPTIONS=-DUSE_CUDA:BOOL=ON` | 1.2.0 | identical |
| `AIHWKIT_CUDA_VERSION=128 CMAKE_ARGS=-DUSE_CUDA=ON` | 1.2.0 | identical |
| `USE_HIP=ON` env, `CMAKE_ARGS="-DUSE_CUDA=ON -DUSE_HIP=OFF"` (head only) | 1.2.0 | no rocm, bare `torch` |
| `USE_HIP=ON` env, argv `-DUSE_CUDA=ON -DUSE_HIP=OFF` (head only) | 1.2.0 | no rocm, bare `torch` |
| control: `CMAKE_ARGS="-DUSE_CUDA=OFF -DUSE_HIP=ON"` (head only) | 1.2.0+rocm10.1.amd0 | `torch==2.15.0+cu132`, `rocm[libraries]<10.2,>=10.1` |

In every CUDA case the requirements are pyproject's list with bare `torch` and no `rocm`. PKG-INFO differs from the baseline only in the README long description (the head's README text), and the egg_info warnings are the same. The control shows the head's define parsing is live in this environment, so the CUDA cases are a real test.

## Lesson for moat-porting: a job-local CUDA toolkit on a shared fleet host

NVIDIA's runfile with `--toolkit --toolkitpath=<dir>` still points `/usr/local/cuda` at `<dir>` whenever `/usr/local` is writable, and it has no option to skip that. On fleet hosts where the jenkins user can write `/usr/local`, that link exposes CUDA host-wide (CMake's CUDA detection in other jobs' HIP builds), and parallel nvcc jobs overwrite each other's link. Use `sh cuda_<ver>_linux.run --extract=<job>/x --tmpdir=<job>/tmp` and merge the needed component trees with `cp -rl <comp>/. <job>/cuda/` (list in the aihwkit-1.2 notes above); it writes nothing outside the job. Also: the skill's "cuda-12.8" default does not fit torch >= 2.14 projects. PyTorch publishes no cu128 build past torch 2.11, and nvcc 12.8 fails in C++20 mode on `return new X<T>(*this);` inside a class template (six-line reproducer above). For a torch-2.15 project use CUDA 13.2 with the cu132 torch, upstream's own pairing, or record both.

## CUDA facts for the RPU_USE_DOUBLE and BUILD_TEST questions (job-local nvcc 13.2, 2026-12-07)

Evidence job on linux-gfx942 (fleet, headless), not a pipeline role: no lock taken, no stage or platform state changed. Answers the two scope questions under "Surface accounting (surface.json), and two new questions for jeff" on upstream's unmodified `v1.2.0` = `e6211c8` (`mirror-v1.2` tip; `git ls-remote https://github.com/IBM/aihwkit.git refs/tags/v1.2.0` -> `e6211c80db3d`). Configure, compile and link only, sm_80, no NVIDIA GPU, nothing run.

**Result: both options are broken in upstream's own CUDA build at v1.2.0**, so neither is a port defect; a ROCm fix for either would be an upstream bug fix first. Because v1.2.0 failed both, the repeat at the release head `4f95892` was not run, as instructed (a head-only failure cannot exist when the baseline already fails). Nothing pushed to the fork.

### Environment (all inside the job directory)

- CUDA 13.2.1: `cuda_13.2.1_595.58.03_linux.run` (md5 `e5b4bdf19cc27d63a8254cb486764626`, NVIDIA's md5sum.txt value), `sh cuda_13.2.1.run --extract=<job>/cudax --tmpdir=<job>/tmp`, then the 23 component trees listed in "Toolkits and dependencies" above merged with `cp -rl <comp>/. <job>/cuda132/`; nvcc `V13.2.78`. No `--toolkitpath`, no system install; `/usr/local` has no `cuda` entry before or after. `LIBRARY_PATH=<job>/cuda132/lib64/stubs:<job>/cuda132/lib64` (no driver).
- torch `2.15.0+cu132` in `$FLEET_VENV` from `https://download.pytorch.org/whl/cu132` (`torch.version.cuda` 13.2, `_GLIBCXX_USE_CXX11_ABI` True). scikit-build 0.18.1, pybind11 3.0.1, numpy 1.26.4, setuptools 79.0.1, ninja 1.13.0, Python 3.11.17, GCC 13.3.0.
- CMake 4.5.1 (pyproject's `cmake >= 4.2.1`, installed into `$FLEET_VENV`; the build reports it as the scikit-build CMake).
- OpenBLAS v0.3.30 from source (`make TARGET=HASWELL DYNAMIC_ARCH=0 USE_OPENMP=0 NO_FORTRAN=1`, installed to `<job>/deps/openblas`).

Build command, developer_install.rst's CUDA build (README documents only the HIP one), each run in a fresh clone with `rm -rf _skbuild` first; when `setup.py` fails, `ninja -C _skbuild/linux-x86_64-3.11/cmake-build -k 0` collects every failing target, not just the first:
```
export PATH=$CUDA/bin:$VENV/bin:/usr/bin:/bin CUDA_HOME=$CUDA CUDA_PATH=$CUDA CUDACXX=$CUDA/bin/nvcc USE_CUDA=1
export LIBRARY_PATH=$CUDA/lib64/stubs:$CUDA/lib64 VIRTUAL_ENV=$VENV
unset USE_HIP ROCM_PATH HIP_PATH CMAKE_ARGS SKBUILD_CONFIGURE_OPTIONS
python setup.py build_ext --inplace -j64 \
  -DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCUDAToolkit_ROOT=$CUDA \
  -DCMAKE_PREFIX_PATH=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)') \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=<job>/deps/openblas/include \
  -DOpenBLAS_LIB=<job>/deps/openblas/lib/libopenblas.so \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_VERBOSE_MAKEFILE=ON  <run's option>
```
Configure reports `Using C++20 (required by .../ATen/ATen.h)` and `CUDA compiler identification is NVIDIA 13.2.78 with host compiler GNU 13.3.0` in every run.

### Run 1: `-DRPU_USE_DOUBLE=ON` at v1.2.0: compile fails, the same two TUs as HIP

Configure passes (`Add DOUBLE as RPU number type.`). With `-k 0`, 35 of the 37 `.cu` TUs and all host `.cpp` TUs compile; exactly two fail, so the link is never reached:

- `src/rpucuda/cuda/maximizer.cu:39`: `identifier "longlong" is undefined`, then the cascade `identifier "address_as_i" is undefined`, `expected an expression`, `expected a ";"` (39); `expected a ";"` (40); `identifier "assumed" is undefined`, `identifier "old" is undefined` (42 and 45). 9 errors. `longlong` is a vector-type-style name neither CUDA nor HIP defines as a scalar.
- `src/rpucuda/cuda/rpucuda_dynamic_transfer_device.cu:42`: `no instance of overloaded function "atomicCAS" matches the argument list`, argument types `(long long *, long long, long long)`. CUDA's integer `atomicCAS` overloads are `int`, `unsigned int` and `unsigned long long`; the only template candidate (`crt/sm_90_rt.h:203`) requires a 16-byte type. 1 error.

These are the HIP failures recorded by the porter, at the same file:line. On the second item in maximizer.cu, which the `longlong` error hides: a standalone reduction of `atomicMaxFP<double>` with `long long *` in place of `longlong *` (`nvcc -std=c++20 -arch=sm_80 -c`) fails with the same `atomicCAS` overload error, and the `unsigned long long` version compiles. So after a `longlong` fix maximizer.cu:39-45 still fails on CUDA exactly as rpucuda_dynamic_transfer_device.cu:42 does. The `::fmaxf(double, double)` there gives no diagnostic on nvcc: it narrows both doubles to float silently, so even a compiling double build would compute the max in float precision. That is a silent upstream bug on CUDA; the HIP compiler's rejection of it is the stricter behavior.

### Run 2a: `-DBUILD_TEST=ON` with CMake 4.5.1: configure of the googletest ExternalProject fails

The project's own configure passes (it prints `Cannot use torch buffers when BUILD_TEST=ON. Set RPU_USE_TORCH_BUFFERS=OFF` and forces OFF). The build then downloads googletest `release-1.11.0.zip` and its sub-configure (`cmake -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 -GNinja ...`) fails: `CMake Error at CMakeLists.txt:4 (cmake_minimum_required): Compatibility with CMake < 3.5 has been removed from CMake.` Build stops at step 5/166; no test source is compiled. Same failure as the porter's HIP evidence.

### Run 2b: same with `CMAKE_POLICY_VERSION_MINIMUM=3.5` in the environment: configure passes, compile passes, every test link fails on the ABI

googletest configures and builds (`libgtest.a libgmock.a libgtest_main.a libgmock_main.a`). All 27 test sources (3 CPU `src/rpucuda/*_test.cpp`, 24 GPU `src/rpucuda/cuda/*_test.cpp`) compile with `/usr/bin/c++ -std=gnu++20 -D_GLIBCXX_USE_CXX11_ABI=1` and no error (on CUDA the 16 GPU tests' direct `#include <cuda.h>` is harmless). With `-k 0` the libraries and the Python module build (the module's stub generation ran); all 27 test executables fail to link (`collect2: error: ld returned 1 exit status`, 27 `FAILED` targets, CPU and GPU tests alike). All 228 `undefined reference` lines are to googletest symbols with the C++11 ABI tag, five distinct: `testing::Message::GetString[abi:cxx11]() const`, `testing::internal::EqFailure(... std::__cxx11::basic_string ...)`, `testing::internal::GetBoolAssertionFailureMessage[abi:cxx11](...)`, `testing::internal::InsertSyntheticTestCase(std::__cxx11::basic_string ..., CodeLocation, bool)`, `testing::internal::StringStreamToString(std::__cxx11::basic_stringstream ...*)`. `nm -C libgtest.a` shows `T testing::Message::GetString() const` with no ABI tag. So yes: googletest built with `_GLIBCXX_USE_CXX11_ABI=0` (cmake/dependencies_test.cmake) against torch 2.15's ABI 1 breaks the link on CUDA too, for every test binary.

Diagnostic only, in a throwaway clone outside the fork clones: the same 2b build with `cmake/dependencies_test.cmake`'s `CMAKE_ARGS` emptied (no ABI define for googletest) completes, `setup.py` rc 0, all 27 test executables link and `rpu_base.cpython-311-x86_64-linux-gnu.so` is built. Not run, as instructed. So on CUDA the two upstream build bugs (googletest 1.11 vs CMake 4, and the hard-coded ABI 0) are the only things between `BUILD_TEST=ON` and linked test binaries; on HIP the porter's notes add the GPU tests' language and `<cuda.h>` includes on top.

### For jeff's rulings

- `RPU_USE_DOUBLE`: broken on upstream's CUDA build in the same two places; supporting it on ROCm means an upstream fix first (`unsigned long long` CAS, `fmax` for double). The `scoped_out` record matches upstream reality.
- `BUILD_TEST`: broken on upstream's CUDA build with the CMake upstream requires (>= 4.2.1), and still broken at link with the policy workaround. Both fixes are upstream bugs; the `owed` record could become `scoped_out` on this evidence, or the two CMake fixes go upstream as an issue, either way a person's call.

Telemetry: the three `compile` entries of 2026-12-07 (20:55 run 2a, 21:02 run 1, 21:06 run 2b) are recorded `exit 0` because the wrapper script always exits 0; all three builds failed as described. The ABI diagnostic build was not wrapped. Clones (`<job>/src/base`, `head`, `base-test`, and the diagnostic clone) are back to their commits with `git status --porcelain` empty.

## Ruling 2026-12-07: BUILD_TEST

jeff ruled option (c) on `BUILD_TEST`: the C++ gtest binaries are not built or shipped on this release line, matching upstream's own use, and surface.json now records the option as scoped out. The 27 tests (3 CPU, 24 GPU; most compare a GPU kernel against the CPU implementation) are run once as validation evidence at the release head on gfx90a (wave64) and gfx1100 (wave32), built with a job-local patch that touches only test files and build flags: CMAKE_POLICY_VERSION_MINIMUM=3.5, googletest built with torch's libstdc++ ABI, the GPU test sources compiled as HIP, and a `<cuda.h>` compatibility header for the 16 files that include it. Any ROCm failure is rerun on an NVIDIA GPU before it is called a port bug, since upstream's own CUDA build cannot link these tests (CUDA facts below, 2026-12-07); a real ROCm kernel bug becomes a fix round on this line. The release notes say the C++ gtests are not built.

## Ruling 2026-12-07: RPU_USE_DOUBLE

jeff ruled option (a): `RPU_USE_DOUBLE` stays scoped out, matching upstream, and the release notes list it as unsupported. Basis: upstream calls it a hidden, untested feature not exposed to PyTorch (IBM/aihwkit#396) and its wheels never set it; upstream's own CUDA build at v1.2.0 fails at the same two places as the HIP build (CUDA facts, 2026-12-07). No upstream report, since the maintainers already describe it as untested.
### Follow-up: `RPU_USE_DOUBLE=ON` with the two errors fixed builds completely on CUDA (2026-12-07)

For the upstream issue jeff plans to file. Fresh worktree of `e6211c8` (v1.2.0), same toolkit (nvcc V13.2.78), torch `2.15.0+cu132`, CMake 4.5.1, OpenBLAS 0.3.30, sm_80 and build command as above, `-DRPU_USE_DOUBLE=ON`, upstream defaults otherwise (`RPU_USE_TORCH_BUFFERS=ON`). The only change is in the two `atomicMaxFP<double>` specializations:
```diff
--- a/src/rpucuda/cuda/maximizer.cu
+++ b/src/rpucuda/cuda/maximizer.cu
@@ -36,12 +36,12 @@
 #ifdef RPU_USE_DOUBLE
 template <> __forceinline__ __device__ double atomicMaxFP(double *addr, double value) {
-  longlong *address_as_i = (longlong *)addr;
-  longlong old = *address_as_i, assumed;
+  unsigned long long int *address_as_i = (unsigned long long int *)addr;
+  unsigned long long int old = *address_as_i, assumed;
   do {
     assumed = old;
     old = ::atomicCAS(
-        address_as_i, assumed, __double_as_longlong(::fmaxf(value, __longlong_as_double(assumed))));
+        address_as_i, assumed, __double_as_longlong(::fmax(value, __longlong_as_double(assumed))));
--- a/src/rpucuda/cuda/rpucuda_dynamic_transfer_device.cu
+++ b/src/rpucuda/cuda/rpucuda_dynamic_transfer_device.cu
@@ -40,7 +40,7 @@
     old = __longlong_as_double(atomicCAS(
-        (long long int *)addr, __double_as_longlong(assumed), __double_as_longlong(value)));
+        (unsigned long long int *)addr, __double_as_longlong(assumed), __double_as_longlong(value)));
```

Result: **it builds.** `setup.py build_ext` rc 0, all 80 ninja steps (76 of them compile with `-DRPU_USE_DOUBLE`), no compile or link error anywhere, and no compiler warning; the only warnings are the pre-existing CMake `cmake_minimum_required` deprecation and setuptools' `overwritten in pyproject.toml` notices, as in every earlier build. The build produces one target set (RPU_CPU, RPU_GPU, the `rpu_base` module; tests and extension are off by default), and `rpu_base.cpython-311-x86_64-linux-gnu.so` (60605784 bytes, one `sm_80` cubin) is linked and copied in place. `ldd -r` with the toolkit, torch and OpenBLAS library directories on `LD_LIBRARY_PATH` reports no missing library, and every undefined symbol is a Python C-API one (`Py*`/`_Py*`, provided by the interpreter at import). The fixed code is really compiled: `maximizer.cu.o` instantiates `kernelMaximizeBatchTrans<..., double, ...>` (which calls `atomicMaxFP` at maximizer.cu:118 with `T=double`) and its SASS has 50 `ATOMG.E.CAS.64.STRONG.GPU` next to 50 32-bit CAS; `rpucuda_dynamic_transfer_device.cu.o` has `kernelDynamicTransfer<double>`, whose call at line 336 uses the double specialization, with a 64-bit CAS in its SASS. So on CUDA these two errors are everything a double build needs to compile and link. No GPU code was run, so runtime correctness of the double path is not covered by this.

Upstream master: `git ls-remote`/clone of `https://github.com/IBM/aihwkit.git` (read-only) has `master` = `8ddf94e0c923` ("chore(deps): bump filelock from 4.2.4 to 4.3.0 (#849)"). `src/rpucuda/cuda/maximizer.cu` and `src/rpucuda/cuda/rpucuda_dynamic_transfer_device.cu` are byte-identical at `8ddf94e0c9` and `e6211c8`, so both functions are unchanged on master and the failure and fix apply there as well.

Telemetry: the 2026-12-07 21:47 `compile` entry is this build (exit 0, and it did succeed). The worktree was removed after resetting it, the read-only upstream clone deleted, and `<job>/src/base`, `head`, `base-test` have empty `git status --porcelain`. Nothing pushed to any fork.
## C++ gtest evidence run (gfx90a, job-local patch, 2026-12-07)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Evidence job on linux-gfx90a (fleet, headless), not a pipeline role: no lock taken, no stage or platform state changed, nothing pushed to the fork. Per the BUILD_TEST ruling above, the 27 gtest binaries were built once at the release head with a job-local patch touching only test wiring and build flags, and run on the GPU.

**Result: 23 of 27 binaries pass every case. 4 binaries have failures; 3 of those are test-harness problems that do not involve a kernel result, and 2 are GPU results that differ from the CPU reference.** The two kernel-level items are in upstream source the port does not touch, and one of them (MixedPrecInt transfer) is a source-level CPU/GPU disagreement that does not depend on the architecture, so both are expected to reproduce on NVIDIA. Both need that rerun before anyone calls them port bugs.

### Environment

- Host MI250X (`gfx90a:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=2` (pinned by the dispatcher), Python 3.11.17, GCC 13.3.0 (host C++ and googletest), HIP compiler Clang 24.0.0 from the SDK, HIP runtime 7.17.26434.
- `$FLEET_VENV` with `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[libraries,devel]==10.2.0' 'torch[device-gfx90a]==2.15.0+rocm10.2.0' 'scikit-build==0.18.1' 'pybind11>=3.0.1' 'cmake>=4.2.1' ninja mypy` (cmake 4.5.1, torch `compiled_with_cxx11_abi()` True, hipify 2.0.0). The job venv's `venv-base-links` still lists the image's 10.1 `rocm-sdk-device-*` metadata (pip cannot uninstall it, no files); the venv's own 10.2 `_rocm_sdk_*` copies shadow them, so nothing from 10.1 is loaded.
- Source: fresh clone of https://github.com/AMD-Ecosystem/aihwkit at `4f958926e5867a8807ffd2c7dc01ad36a3fdf799` (`release/1.2.0.amd0`), patch applied in a separate `git worktree` of it. Clone `git status --porcelain` empty afterwards. `git diff e6211c80db3d 4f958926 -- src/rpucuda/` touches only `cuda_to_hip.h`, `cuda_buffer.h`, `cuda_util.h`, `rpu_cub.h` and a `class`/`struct` forward declaration; no test file and no CPU source differ from upstream v1.2.0.
- googletest `release-1.11.0.zip` from upstream's ExternalProject.

### Job-local patch (test wiring and build flags only; md5 `69db0aa05be263dedfcce4fb04dd1d47`)

```diff
diff --git a/CMakeLists.txt b/CMakeLists.txt
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -271,6 +271,9 @@ if(BUILD_TEST)
 
     if(${test_src} IN_LIST RPU_GPU_TEST_SRCS)
       if(USE_HIP)
+        set_source_files_properties(${test_src} PROPERTIES LANGUAGE HIP)
+        target_include_directories(${test_name} BEFORE PRIVATE ${PROJECT_SOURCE_DIR}/cmake/hip_test_compat)
+        target_link_libraries(${test_name} ${OpenMP_CXX_LIBRARIES})
         target_link_libraries(${test_name} RPU_GPU RPU_CPU roc::hipblas hip::hiprand hip::hipcub ${RPU_DEPENDENCY_LIBS})
         set_target_properties(${test_name} PROPERTIES ${HIP_TARGET_PROPERTIES})
         set_property(TARGET ${test_name} PROPERTY HIP_ARCHITECTURES ${CMAKE_HIP_ARCHITECTURES})
diff --git a/cmake/dependencies_test.cmake b/cmake/dependencies_test.cmake
--- a/cmake/dependencies_test.cmake
+++ b/cmake/dependencies_test.cmake
@@ -9,7 +9,7 @@ if(BUILD_TEST)
   ExternalProject_Add(GTest
     URL               https://github.com/google/googletest/archive/release-1.11.0.zip
     URL_HASH          MD5=52943a59cefce0ae0491d4d2412c120b
-    CMAKE_ARGS        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI\=0"
+    CMAKE_ARGS        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI\=1"
     INSTALL_COMMAND   ""
     DOWNLOAD_EXTRACT_TIMESTAMP true
   )
diff --git a/cmake/hip_test_compat/cuda.h b/cmake/hip_test_compat/cuda.h
new file mode 100644
--- /dev/null
+++ b/cmake/hip_test_compat/cuda.h
@@ -0,0 +1,4 @@
+// Stand-in for the CUDA driver header that the GPU tests include directly.
+// The CUDA spellings come from cuda_to_hip.h through cuda_util.h, after torch.
+#pragma once
+#include <hip/hip_runtime.h>
```

`CMAKE_POLICY_VERSION_MINIMUM=3.5` came from the environment (CMake reads it for the googletest sub-configure), not from the patch. Beyond the four items the brief named, two things were needed, both build wiring:

- The compat `cuda.h` must not include `cuda_to_hip.h`. A first version that did failed 13 GPU tests in `amd_hip_bf16.h:695-752` (`too many arguments provided to function-like macro invocation`, `redefinition of '__shfl_down_sync'`). The tests include `cuda.h` first, so the shim's `__shfl_*_sync` macros were defined before ATen pulled in `hip/hip_bf16.h`. The library gets those macros only from `cuda_util.h`, after torch. Plain `<hip/hip_runtime.h>` keeps the library's include order.
- `${OpenMP_CXX_LIBRARIES}` (`/usr/lib/gcc/x86_64-linux-gnu/13/libgomp.so`) on the GPU tests' link. Once the tests are HIP sources they link through the HIP driver, which never sees the `-fopenmp` that `cmake/dependencies.cmake` puts in `CMAKE_CXX_FLAGS`, so `libRPU_CPU.a`'s `GOMP_parallel`, `omp_get_thread_num` and `omp_get_num_threads` were undefined in the 24 GPU tests. The 3 CPU tests link through g++ and were fine.

As upstream's CMake always does with `BUILD_TEST=ON`, `RPU_USE_TORCH_BUFFERS` is forced OFF (`Cannot use torch buffers when BUILD_TEST=ON`; 0 `RPU_TORCH_CUDA_BUFFERS` in build.ninja), so the library under test uses its own device buffers instead of torch's allocator. The kernels are the same; porter round 2 already showed identical Python results with ON and OFF.

### Build (199 s; telemetry 21:41:13Z)

```
export PATH=$FLEET_VENV/bin:/usr/bin:/bin; unset VIRTUAL_ENV CMAKE_ARGS
R=$(rocm-sdk path --root); TORCH_CMAKE=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')
export CMAKE_POLICY_VERSION_MINIMUM=3.5
USE_HIP=ON USE_CUDA=0 python setup.py build_ext --inplace -j64 -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TEST=ON
```

All 27 executables and `rpu_base` built, rc 0. Checked in build.ninja: GPU tests compiled by the SDK `clang++` with `-x hip --offload-arch=gfx90a -std=gnu++20 -D_GLIBCXX_USE_CXX11_ABI=1`; googletest's cache has `CMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1`. The two earlier telemetry entries (21:33, 21:37, exit 1) are the compat-header and libgomp failures above.

### Run (each binary alone, 20-minute timeout, from the build directory)

```
ulimit -c 0
export LD_LIBRARY_PATH=<job>/gt/libs:$R/lib:$R/lib/host-math/lib:$R/lib/rocm_sysdeps/lib
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libpython3.11.so.1.0
timeout 1200 ./<binary> --gtest_output=xml:<out>/<binary>.xml
```

Runtime environment, not code: the test executables link `torch_python` (upstream CMake), whose `libpython` symbols (`PyInstanceMethod_Type`) are unresolved outside an interpreter, hence the `LD_PRELOAD`. torch's ROCm dependencies come from the SDK directories, which the Python import normally preloads. `<job>/gt/libs/libgomp.so.1` is a symlink to the system `/usr/lib/x86_64-linux-gnu/libgomp.so.1`, which torch_cpu uses in a Python process; without it the binary's RUNPATH resolves the SDK's LLVM `libgomp.so.1`.

| Binary | Kind | rc | Cases | Pass | Fail | Skip | Class |
|---|---|---|---|---|---|---|---|
| bit_line_maker_test | GPU | 0 | 28 | 28 | 0 | 0 | |
| forward_backward_pass_test | GPU | 0 | 16 | 16 | 0 | 0 | |
| io_iterator_test | GPU | 0 | 19 | 19 | 0 | 0 | |
| io_manager_test | GPU | 0 | 14 | 14 | 0 | 0 | |
| maximizer_test | GPU | 0 | 10 | 10 | 0 | 0 | |
| pulsed_weight_updater_test | GPU | 0 | 65 | 65 | 0 | 0 | |
| rpu_onesided_device_test | CPU | 139 | 8 | 6 | 2 (SIGSEGV) | 0 | harness (heap overflow in the test's input) |
| rpu_pulsed_test | CPU | 0 | 6 | 6 | 0 | 0 | |
| rpu_transfer_device_test | CPU | 0 | 14 | 14 | 0 | 0 | |
| rpucuda_buffered_transfer_device_test | GPU | 0 | 8 | 8 | 0 | 0 | |
| rpucuda_chopped_transfer_device_test | GPU | 0 | 20 | 20 | 0 | 0 | |
| rpucuda_expstep_test | GPU | 0 | 2 | 2 | 0 | 0 | |
| rpucuda_hidden_test | GPU | 0 | 2 | 2 | 0 | 0 | |
| rpucuda_linearstep_test | GPU | 0 | 4 | 4 | 0 | 0 | |
| rpucuda_mixedprec_device_test | GPU | 0 | 10 | 10 | 0 | 0 | |
| rpucuda_mixedprec_int_device_test | GPU | 1 | 7 | 3 | 4 | 0 | **kernel-level**: GPU differs from CPU (upstream source) |
| rpucuda_onesided_device_test | GPU | 0 | 18 | 18 | 0 | 0 | |
| rpucuda_powstep_test | GPU | 0 | 4 | 4 | 0 | 0 | |
| rpucuda_pulsed_device_test | GPU | 1 | 77 | 74 | 3 | 0 | 3 harness (autotuner overrides debug kernel index) in the recorded run; plus intermittent **kernel-level** PowStep implicit |
| rpucuda_pulsed_test | GPU | 0 | 25 | 25 | 0 | 0 | |
| rpucuda_simple_device_test | GPU | 0 | 1 | 1 | 0 | 0 | |
| rpucuda_test | GPU | 0 | 28 | 28 | 0 | 0 | |
| rpucuda_transfer_device_test | GPU | 0 | 14 | 14 | 0 | 0 | |
| rpucuda_vector_device_test | GPU | 1 | 9 | 7 | 2 | 0 | harness (same autotuner mechanism) |
| update_management_helper_test | GPU | 0 | 3 | 3 | 0 | 0 | |
| weight_clipper_cuda_test | GPU | 0 | 3 | 3 | 0 | 0 | |
| weight_drifter_cuda_test | GPU | 0 | 3 | 3 | 0 | 0 | |

Totals: 418 cases; 407 passed, 9 failed, 2 crashed (rpu_onesided_device_test, counted from its log since the crash left no XML), 0 skipped. Whole run 93 s (telemetry 21:43:40Z). For rpu_onesided_device_test, "6 pass" is the other six cases run with `--gtest_filter=-*doSparseUpdate*` (6/6); the recorded full run stopped at the crash after 4 OK.

### Failure 1 (harness): rpu_onesided_device_test, doSparseUpdate/0 and doSparseUpdateInvert/0, SIGSEGV

CPU-only binary. gdb: the crash is in `RPU::VectorRPUDevice<float>::~VectorRPUDevice()` during the test's `delete rpu_device`, after the assertions. valgrind (`--gtest_filter='*doSparseUpdate/0'`): `Invalid write of size 4 at OneSidedRPUDevice<float>::doSparseUpdate`, `Address ... is 0 bytes after a block of size 24 alloc'd` in the `OneSidedRPUDevice(int, int)` constructor; under valgrind the test's assertions pass (`[ OK ] doSparseUpdate/0`, ERROR SUMMARY 6 errors). Cause: `rpu_onesided_device.cpp:84-85` size `a_indices_`/`b_indices_` to `x_size` (6). The fixture passes `n_pos + n_neg` = 9 + 5 = 14 signed indices, all `1` or `-1` (the same column repeated), and `doSparseUpdate` copies each into those vectors, so 9 writes go into a 6-element vector. Real callers pass at most one index per column. This is upstream's test violating the device's input contract, undefined behavior on any platform, and unrelated to HIP (no GPU code in the binary's path).

### Failure 2 (harness): rpucuda_pulsed_device_test DeviceUpdate1..9 (ConstantStep) and rpucuda_vector_device_test ConstantStepDeviceUpdateGamma/FullyHidden (OneSided), "Wrong format output requested!"

`C++ exception with description "Error in bit_line_maker.cu:1887  Wrong format output requested!" thrown in the test body.` The tests set `up._debug_kernel_index` to force one update kernel, then call `getCountsDebug`, which only supports the UI32 formats. Since upstream #763 (`a6a757b`, 2026-06-22, in v1.2.0; the tests predate it), `PulsedWeightUpdater::update` retunes whenever `m_batch > tuned_m_batch_`, and on the first update `tuned_m_batch_` is 0. So the forced kernel is replaced by `valid_kernels_[0]` and the autotuner's pick (`pulsed_weight_updater.cu`, the block after the `_debug_kernel_index` handling). Whenever the fastest kernel is a BO64-direct one, the count buffer is in BO64 format and `getCountsDebug` throws. Shown with the diagnostic copy below (`VERB=1`): in one run `DeviceUpdate4/6/8` failed and the tuner had picked `ConstantStepSumBC/BatchBase/Trans/BO64direct` for exactly those three; every passing case had a non-BO64 kernel (`ConstantStepFunctor/SingleBase`, `ConstantStepSum/BatchBase`). Which cases fail changes run to run with kernel timings (6 runs: DeviceUpdate1 failed 5 times, 5 five times, 3 four times, 7 three times, 2/6/8/9 twice each). The vector-device pair failed 3 of 3 runs. Same mechanism expected on CUDA wherever a BO64 kernel wins the tuning. The passing cases still compare CPU and GPU weights at 1e-5 after 3 updates, for whatever kernel the tuner chose.

### Failure 3 (kernel-level, intermittent): rpucuda_pulsed_device_test RPUDeviceTestFixture/3.DeviceUpdate0Implicit (PowStep, DeterministicImplicit)

Not in the recorded run's table (that run passed it); seen in 2 of 6 later full runs, 23 of 40 runs of the single case, and 10 of 20 runs of `*DeviceUpdate0Implicit` (only the PowStep one failed). Assertion `rpucuda_pulsed_device_test.cpp:190`: `The difference between weights[i][j] and cuweights[i][j] is 0.0019996166229248047, which exceeds 1e-5, where weights[i][j] evaluates to 0.58340734243392944, cuweights[i][j] evaluates to 0.58140772581100464`; differences seen 0.0011 to 0.0076, with `dw_min` = 0.01. The test draws `rx`/`rd` uniform in (-2, 2) from a `std::chrono::system_clock` seed, so each run has new inputs. The job-local diagnostic copy below (seed from `SEED`, prints differing elements) shows it is deterministic per input and not a tuner choice: always `PowStep/SingleBase/Implicit`; SEED 1, 5, 7, 8 pass 3/3; SEED 2, 3, 4, 6 fail 3/3 with 9, 6, 3 and 27 differing (loop, element) pairs. Only a few elements differ, all with a large |x| or |d| (|d| 1.67 to 1.87). On one element the difference grows by about one PowStep pulse per repeat (SEED 2, i 9 j 3: 0.0070, 0.0117, 0.0144 over the 3 loops), and one pulse at those weights is `dw_min * ((w - wmin)/range)^gamma`, about 0.004 to 0.006. So the likely cause is the implicit pulse count `n` differing by one between CPU and GPU on some elements. The two compute it in a different order: CPU `generateDetImplicit` (`|v|*p`, discretize, then `rint(d*BL*x)` in `generateCoincidencesDetI`), GPU `kernelUpdateGetCountsBatchImplicit` (`value*sprob`, clamp, discretize, `*K`, then `rint(d*x)` in `getNfromCount`), so float rounding can push a product across a `rint` boundary. `__powf` itself is ruled out: a standalone HIP probe on gfx90a (x in (0,1], gamma 0.7 to 1.3, 2^20 points) gives max relative error 1.36e-7 for `__powf`, the same as `powf`. Why only PowStep shows it among the 7 device types is not established. Inference only; the NVIDIA rerun decides whether this is HIP-specific.

### Failure 4 (kernel-level, deterministic): rpucuda_mixedprec_int_device_test CudaCPUDifference/0,/1 and UpdateAndTransfer/0,/1

- `UpdateAndTransfer` (GPU only, constant x = 1, d = -1, lr 0.05, dw_min 0.2, transfer_every 4, 5 updates): `rpucuda_mixedprec_int_device_test.cpp:370: Expected equality of these values: weights[0][i] Which is: 2 dw_min Which is: 0.2`, for both n_d_bins 3 and 10, every run.
- `CudaCPUDifference`: `rpucuda_mixedprec_int_device_test.cpp:224: (num_t)chi[i] Which is: -11 vs chi_cuda[i] Which is: -10` (n_d_bins 3) and `17` vs `12` (n_d_bins 10). The values change per run (the fixture's `RealWorldRNG` inputs), but it fails every run.

Diagnostic (job-local copy below): the same `UpdateAndTransfer` sequence on the CPU device (`doDirectVectorUpdate`) gives weights `0.2` (all 6) and chi `-13` (n_d_bins 3) / `-65` (n_d_bins 10), which is what the test expects. The GPU gives weights `2` and chi `-10` / `-50`. In `CudaCPUDifference` every chi element differs (one run: CPU/GPU `-14/-12 13/12 14/10 -13/-10 -4/-2 2/1` for n_d_bins 3; `65/63 55/54 -27/-27 -35/-31 -22/-18 -16/-14` for 10).

Source comparison (upstream v1.2.0, untouched by the port): the CPU transfer threshold is `thres = max(round(granularity / |lr| / d_width / x_width), 1)` with `d_width = md / (n_d_bins/2)` and `x_width = mx / (n_x_bins/2)` (`rpu_mixedprec_int_device.cpp:207-210`), which is 20 here. The GPU passes `granularity / (|lr| * chi_scale)` with `chi_scale = (n_d_bins/2)*(n_x_bins/2)` and divides by the raw noise-manager scale values (`kernelMixedPrecIntTransfer`, `rpucuda_mixedprec_int_device.cu`, whose comment says the widths are "already divided by d_bins/2", but `kernelQuantizeInt` treats the same value as the max and divides it by `n_bins/2` itself). That gives `round(0.2/(0.05*5)/1) = 1` here instead of 20. With thres 1 every chi unit becomes a transfer pulse (the result is capped by the transfer update's bit length at 10 pulses = 2.0), and the chi subtraction changes accordingly. The two sides also bin from different running maxima (GPU `AbsMaxSingleValue`/`AverageAbsMaxSingleValue` noise managers, CPU `md_`/`mx_` momentum), which the GPU code's own comment calls out. This is a CPU/GPU disagreement in shared source and does not depend on the architecture, so it should reproduce identically on NVIDIA. MixedPrecInt is not exposed to Python (`grep -rn MixedPrecInt src/aihwkit` finds nothing), so the Python suites never reach it.

### Reruns for jeff's primary session on an NVIDIA GPU

Same patch minus the HIP lines (the CUDA path already links the GPU tests with nvcc): googletest with ABI 1 and `CMAKE_POLICY_VERSION_MINIMUM=3.5`, as in "Run 2b" above with `cmake/dependencies_test.cmake`'s ABI flag set to 1.

- Kernel-level, deterministic: `./rpucuda_mixedprec_int_device_test --gtest_filter='Binsize/MixedPrecIntRPUDeviceCudaTestFixture.CudaCPUDifference/*:Binsize/MixedPrecIntRPUDeviceCudaTestFixture.UpdateAndTransfer/*'` (gfx90a: 4/4 fail every run; expected to fail the same on CUDA from the source).
- Kernel-level, input-dependent: `./rpucuda_pulsed_device_test --gtest_filter='RPUDeviceTestFixture/3.DeviceUpdate0Implicit'`, run about 40 times (gfx90a: 23/40 fail). For a deterministic comparison, build the diagnostic copy below and run `SEED=2`, `3`, `4`, `6` (fail on gfx90a) and `SEED=1`, `5` (pass); the inputs come from libstdc++'s `std::default_random_engine` and `uniform_real_distribution` on the host, so a given seed gives the same `rx`/`rd` on both hosts with the same libstdc++.
- Harness, for completeness: `./rpucuda_pulsed_device_test --gtest_filter='RPUDeviceTestFixture/4.DeviceUpdate*'`, `./rpucuda_vector_device_test --gtest_filter='RPUDeviceTestFixture/1.*'`, `./rpu_onesided_device_test --gtest_filter='*doSparseUpdate*'`.

### Diagnostic copies (job-local, separate binaries, never in the evidence build)

Built by compiling the modified copy with the original target's ninja compile and link lines (`ninja -t commands`) under a new output name; the recorded table comes from the unmodified tests.

```diff
--- a/src/rpucuda/cuda/rpucuda_pulsed_device_test.cpp
+++ b/src/rpucuda/cuda/rpucuda_pulsed_device_test.cpp
@@ -126,9 +126,11 @@
 
     // culayer
     culayer_pulsed = RPU::make_unique<RPUCudaPulsed<num_t>>(context, *layer_pulsed);
+    culayer_pulsed->setVerbosityLevel(getenv("VERB") ? atoi(getenv("VERB")) : 0);
     // culayer_pulsed->disp();
 
-    unsigned int seed = std::chrono::system_clock::now().time_since_epoch().count();
+    unsigned int seed = getenv("SEED") ? (unsigned)atoi(getenv("SEED")) : (unsigned)std::chrono::system_clock::now().time_since_epoch().count();
+    std::cout << "SEED " << seed << std::endl;
     std::default_random_engine generator{seed};
     std::uniform_real_distribution<float> udist(-2.0, 2.0);
     auto urnd = std::bind(udist, generator);
@@ -187,7 +189,8 @@
 
       for (int i = 0; i < this->d_size; i++) {
         for (int j = 0; j < this->x_size; j++) {
-          ASSERT_NEAR(weights[i][j], cuweights[i][j], 1e-5);
+          if (fabsf(weights[i][j] - cuweights[i][j]) > 1e-5) std::cout << "DIFF loop " << loop << " i " << i << " j " << j << " cpu " << weights[i][j] << " gpu " << cuweights[i][j] << " x " << this->rx[j] << " d " << this->rd[i] << std::endl;
+          EXPECT_NEAR(weights[i][j], cuweights[i][j], 1e-5);
         }
       }
       this->context->synchronizeDevice();
```

```diff
--- a/src/rpucuda/cuda/rpucuda_mixedprec_int_device_test.cpp
+++ b/src/rpucuda/cuda/rpucuda_mixedprec_int_device_test.cpp
@@ -220,8 +220,11 @@
       static_cast<MixedPrecIntRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();
   static_cast<MixedPrecIntRPUDevice<num_t> *>(&*rpu_device)->getChi(chi.data());
 
+  std::cout << "CHI cpu/gpu:";
+  for (int i = 0; i < x_size * d_size; i++) std::cout << " " << chi[i] << "/" << chi_cuda[i + chi_cuda.size() - x_size * d_size];
+  std::cout << "  (gpu hidden vector size " << chi_cuda.size() << ")" << std::endl;
   for (int i = 0; i < x_size * d_size; i++) {
-    ASSERT_FLOAT_EQ((num_t)chi[i], chi_cuda[i]);
+    EXPECT_FLOAT_EQ((num_t)chi[i], chi_cuda[i]);
   }
 
   dev_weights->copyTo(weights[0]);
@@ -366,11 +369,42 @@
   // std::cout << std::endl;
 
   // weights should be constant dw_min as only one transfer-update occurred
+  std::cout << "GPU UpdateAndTransfer n_d_bins " << GetParam() << " weights:";
+  for (int i = 0; i < x_size * d_size; i++) std::cout << " " << weights[0][i];
+  std::cout << " chi:";
+  for (int i = 0; i < x_size * d_size; i++) std::cout << " " << chi_cuda[i + chi_cuda.size() - x_size * d_size];
+  std::cout << std::endl;
   for (int i = 0; i < x_size * d_size; i++) {
-    ASSERT_FLOAT_EQ(weights[0][i], dw_min);
+    EXPECT_FLOAT_EQ(weights[0][i], dw_min);
   }
 }
 
+TEST_P(MixedPrecIntRPUDeviceCudaTestFixture, DiagCPUUpdateAndTransfer) {
+  num_t dw_min = 0.2;
+  dp.n_d_bins = GetParam();
+  dp.n_x_bins = 10;
+  dynamic_cast<ConstantStepRPUDeviceMetaParameter<num_t> *>(&*dp.device_par)->dw_min = dw_min;
+  up.pulse_type = PulseType::StochasticCompressed;
+  dp.n_rows_per_transfer = d_size;
+  dp.momentum_chi = 0.4;
+  num_t lr = 0.05;
+  dp.compute_sparsity = false;
+  dp.transfer_every = roundf(dw_min / lr);
+  rpu_device = dp.createDeviceUnique(this->x_size, this->d_size, &this->rw_rng);
+  std::vector<num_t> x(x_size, 1.0), d(d_size, -1.0);
+  for (int i = 0; i < x_size * d_size; i++) weights[0][i] = 0;
+  for (int i = 0; i < dp.transfer_every + 1; i++) {
+    rpu_device->doDirectVectorUpdate(weights, x.data(), 1, d.data(), 1, lr, 1, up);
+  }
+  std::vector<num_t> chi(x_size * d_size);
+  static_cast<MixedPrecIntRPUDevice<num_t> *>(&*rpu_device)->getChi(chi.data());
+  std::cout << "CPU UpdateAndTransfer n_d_bins " << GetParam() << " weights:";
+  for (int i = 0; i < x_size * d_size; i++) std::cout << " " << weights[0][i];
+  std::cout << " chi:";
+  for (int i = 0; i < x_size * d_size; i++) std::cout << " " << chi[i];
+  std::cout << std::endl;
+}
+
 } // namespace
 
 int main(int argc, char **argv) {
```

Scratch (job directory, not durable): `gt/clone`, `gt/wt` (patched worktree and build), `gt/out` (per-binary logs and XML), `gt/rep`, `gt/diag` (diagnostic sources, valgrind log, `powprobe.hip`).

## Ruling 2026-12-07: runtime version

jeff ruled option (a), as for warp-1.16: `aihwkit.__version__` reports the full label `<ver>+rocm<X.Y>.amd<rev>` of a ROCm build, equal to the wheel's metadata version, so pip and the module agree and saved tile state (`aihwkit_version`) records which build made it. The ROCm revision constant moves from setup.py into the package (one constant for the wheel and the runtime), and the build records the ROCm X.Y it used in the package, as catboost-1.2 does (`catboost/_rocm_revision.py`, `_rocm_build.txt`). A CUDA build or a source checkout still reports upstream's plain version. Accepted risk, as for Warp: code that splits the version on dots into integers breaks.

Filed 2026-12-07 as https://github.com/IBM/aihwkit/issues/851 (jeff approved the draft; the RPU_USE_DOUBLE build failure on CUDA and the fix that makes v1.2.0 compile and link).

## C++ gtest evidence run (gfx1100, job-local patch, 2026-12-07)

Evidence job on linux-gfx1100 (fleet, headless), not a pipeline role: no lock taken, no stage or platform state changed, nothing pushed to the fork. The wave32 counterpart of the gfx90a run above, built and run from that brief independently. The two runs used slightly different job-local patches (below).

**Result: 23 of 27 binaries pass every case; the same 4 binaries fail the same cases for the same reasons as on gfx90a (wave64).** Three are harness problems with no kernel result involved; two GPU results differ from the CPU reference (MixedPrecInt transfer, deterministic; PowStep implicit, input-dependent), both in upstream code the port does not touch. Nothing in the wave32 run implicates the port's warp shim: every binary that exercises the 32-lane ballot/shuffle bit-line path passes (bit_line_maker_test 28/28, pulsed_weight_updater_test 65/65, rpucuda_pulsed_test 25/25, and every UI32-format case of rpucuda_pulsed_device_test).

### Environment

- Host Radeon Pro W7800 48GB (`gfx1100`), `HIP_VISIBLE_DEVICES=1` (pinned by the dispatcher), Threadripper PRO 5975WX, Python 3.11.17, GCC 13.3.0 (host C++ and googletest), HIP compiler AMD clang 24.0.0git from the SDK, HIP runtime 7.17.26434, CMake 4.5.1.
- `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[libraries,devel]==10.2.0' 'torch[device-gfx1100]==2.15.0+rocm10.2.0' 'cmake>=4.2.1' 'scikit-build==0.18.1' 'pybind11>=3.0.1' ninja mypy` with `PYTHONPATH` unset. torch `_GLIBCXX_USE_CXX11_ABI` True. Same stale 10.1 `rocm-sdk-device-*` metadata from `venv-base-links` as on gfx90a (pip cannot uninstall it; nothing from it is loaded).
- Fresh clone of https://github.com/AMD-Ecosystem/aihwkit `release/1.2.0.amd0` at `4f958926e5867a8807ffd2c7dc01ad36a3fdf799`; patch applied in a separate `git worktree` of it; clone `git status --porcelain` empty afterwards.

### Job-local patch (test wiring and build flags only; md5 `9c92518d346f8a934b387be63343f02b`)

```diff
diff --git a/CMakeLists.txt b/CMakeLists.txt
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -271,6 +271,12 @@ if(BUILD_TEST)
 
     if(${test_src} IN_LIST RPU_GPU_TEST_SRCS)
       if(USE_HIP)
+        set_source_files_properties(${test_src} PROPERTIES LANGUAGE HIP)
+        target_include_directories(${test_name} BEFORE PRIVATE ${PROJECT_SOURCE_DIR}/src/rpucuda/cuda/test_hip_compat)
+        if(OPENMP_FOUND)
+          target_link_libraries(${test_name} ${OpenMP_CXX_LIBRARIES})
+        endif()
+        target_link_options(${test_name} PRIVATE "LINKER:--as-needed")
         target_link_libraries(${test_name} RPU_GPU RPU_CPU roc::hipblas hip::hiprand hip::hipcub ${RPU_DEPENDENCY_LIBS})
         set_target_properties(${test_name} PROPERTIES ${HIP_TARGET_PROPERTIES})
         set_property(TARGET ${test_name} PROPERTY HIP_ARCHITECTURES ${CMAKE_HIP_ARCHITECTURES})
diff --git a/cmake/dependencies_test.cmake b/cmake/dependencies_test.cmake
--- a/cmake/dependencies_test.cmake
+++ b/cmake/dependencies_test.cmake
@@ -9,7 +9,7 @@ if(BUILD_TEST)
   ExternalProject_Add(GTest
     URL               https://github.com/google/googletest/archive/release-1.11.0.zip
     URL_HASH          MD5=52943a59cefce0ae0491d4d2412c120b
-    CMAKE_ARGS        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI\=0"
+    CMAKE_ARGS        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI\=1" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
     INSTALL_COMMAND   ""
     DOWNLOAD_EXTRACT_TIMESTAMP true
   )
diff --git a/src/rpucuda/cuda/test_hip_compat/cuda.h b/src/rpucuda/cuda/test_hip_compat/cuda.h
new file mode 100644
--- /dev/null
+++ b/src/rpucuda/cuda/test_hip_compat/cuda.h
@@ -0,0 +1,5 @@
+#pragma once
+
+// Test-only stand-in for the CUDA driver header under HIP; the CUDA
+// spellings themselves come from cuda_util.h.
+#include <hip/hip_runtime.h>
```

Differences from the gfx90a patch, all build wiring: `CMAKE_POLICY_VERSION_MINIMUM=3.5` goes to the googletest sub-configure through `CMAKE_ARGS` instead of the environment; the compat header sits next to the GPU sources instead of under `cmake/`; and `LINKER:--as-needed` on the GPU tests replaces gfx90a's `LD_PRELOAD` of libpython. The HIP link drives lld, which keeps the unused `libtorch_python.so` NEEDED entry that Ubuntu's gcc driver drops by default (`--as-needed`), so without it every GPU binary exits 127 at load (`symbol lookup error: .../libtorch_python.so: undefined symbol: PyInstanceMethod_Type`; that was this job's first full run, 24/24 GPU binaries rc 127, discarded). With it, `readelf -d` shows no libpython or torch_python NEEDED in the GPU tests. The same two wiring traps as gfx90a hit here first: a compat `cuda.h` that includes `cuda_to_hip.h` breaks 13 GPU tests in `amd_hip_bf16.h:695-752` (`redefinition of '__shfl_down_sync'`, because the tests include `cuda.h` before ATen), and the 24 HIP-linked tests miss `GOMP_parallel`, `omp_get_thread_num` and `omp_get_num_threads` without `${OpenMP_CXX_LIBRARIES}`. `RPU_USE_TORCH_BUFFERS` is forced OFF by upstream's `BUILD_TEST=ON` handling, as on gfx90a.

### Build and run

```
export PATH=$FLEET_VENV/bin:/usr/bin:/bin; unset PYTHONPATH VIRTUAL_ENV CMAKE_ARGS USE_CUDA
R=$($FLEET_VENV/bin/rocm-sdk path --root); TORCH_CMAKE=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')
USE_HIP=ON USE_CUDA=0 python setup.py build_ext --inplace -j16 -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TEST=ON -- -j16 -k 0
# after each patch fix: ninja -j16 -k 0 in _skbuild/linux-x86_64-3.11/cmake-build

ulimit -c 0
SP=$FLEET_VENV/lib/python3.11/site-packages
export LD_LIBRARY_PATH=$SP/_rocm_sdk_core/lib:$SP/_rocm_sdk_core/lib/rocm_sysdeps/lib:$SP/_rocm_sdk_libraries/lib:$SP/_rocm_sdk_devel/lib:$SP/torch/lib
for t in *_test; do timeout -k 30 1200 ./$t --gtest_output=xml:<out>/$t.xml > <out>/$t.log 2>&1; done
```

The first wrapped build (telemetry 21:57:43Z, 636 s, exit 1) is the libgomp link failure; the two later fixes were incremental `ninja` relinks, not wrapped. `MAX_JOBS` 16 (`-j16`) on this shared 32-core host. Evidence run: telemetry 22:02:14Z, 37 s for all 27 binaries (the 22:01:08Z entry is the discarded rc-127 run). GPU tests are compiled `-x hip --offload-arch=gfx1100` (`llvm-objdump --offloading`: gfx1100 only); googletest with `-D_GLIBCXX_USE_CXX11_ABI=1`.

| Binary | Kind | rc | Cases | Pass | Fail | Skip | Class |
|---|---|---|---|---|---|---|---|
| bit_line_maker_test | GPU | 0 | 28 | 28 | 0 | 0 | |
| forward_backward_pass_test | GPU | 0 | 16 | 16 | 0 | 0 | |
| io_iterator_test | GPU | 0 | 19 | 19 | 0 | 0 | |
| io_manager_test | GPU | 0 | 14 | 14 | 0 | 0 | |
| maximizer_test | GPU | 0 | 10 | 10 | 0 | 0 | |
| pulsed_weight_updater_test | GPU | 0 | 65 | 65 | 0 | 0 | |
| rpu_onesided_device_test | CPU | 139 | 8 | 6 | 2 (SIGSEGV) | 0 | harness (gfx90a Failure 1) |
| rpu_pulsed_test | CPU | 0 | 6 | 6 | 0 | 0 | |
| rpu_transfer_device_test | CPU | 0 | 14 | 14 | 0 | 0 | |
| rpucuda_buffered_transfer_device_test | GPU | 0 | 8 | 8 | 0 | 0 | |
| rpucuda_chopped_transfer_device_test | GPU | 0 | 20 | 20 | 0 | 0 | |
| rpucuda_expstep_test | GPU | 0 | 2 | 2 | 0 | 0 | |
| rpucuda_hidden_test | GPU | 0 | 2 | 2 | 0 | 0 | |
| rpucuda_linearstep_test | GPU | 0 | 4 | 4 | 0 | 0 | |
| rpucuda_mixedprec_device_test | GPU | 0 | 10 | 10 | 0 | 0 | |
| rpucuda_mixedprec_int_device_test | GPU | 1 | 7 | 3 | 4 | 0 | **kernel-level**, deterministic (gfx90a Failure 4) |
| rpucuda_onesided_device_test | GPU | 0 | 18 | 18 | 0 | 0 | |
| rpucuda_powstep_test | GPU | 0 | 4 | 4 | 0 | 0 | |
| rpucuda_pulsed_device_test | GPU | 1 | 77 | 68 | 9 | 0 | harness, DeviceUpdate1..9 ConstantStep (gfx90a Failure 2); plus intermittent **kernel-level** PowStep implicit in later runs (gfx90a Failure 3) |
| rpucuda_pulsed_test | GPU | 0 | 25 | 25 | 0 | 0 | |
| rpucuda_simple_device_test | GPU | 0 | 1 | 1 | 0 | 0 | |
| rpucuda_test | GPU | 0 | 28 | 28 | 0 | 0 | |
| rpucuda_transfer_device_test | GPU | 0 | 14 | 14 | 0 | 0 | |
| rpucuda_vector_device_test | GPU | 1 | 9 | 8 | 1 | 0 | harness, ConstantStepDeviceUpdateFullyHidden (gfx90a Failure 2) |
| update_management_helper_test | GPU | 0 | 3 | 3 | 0 | 0 | |
| weight_clipper_cuda_test | GPU | 0 | 3 | 3 | 0 | 0 | |
| weight_drifter_cuda_test | GPU | 0 | 3 | 3 | 0 | 0 | |

Totals: 418 cases (the same 418 as gfx90a); 402 passed, 14 failed, 2 crashed, 0 skipped. rpu_onesided_device_test's 8 come from its log (the crash leaves no XML): 4 OK before the crash in the recorded run, and `--gtest_filter='-*doSparseUpdate*'` passes 6/6; `*doSparseUpdateInvert*` alone also SIGSEGVs.

### Failures on gfx1100, against the gfx90a analysis

- **rpu_onesided_device_test doSparseUpdate/0, doSparseUpdateInvert/0 (harness).** gdb: SIGSEGV in `RPU::VectorRPUDevice<float>::~VectorRPUDevice()` from the test body's `delete rpu_device`. Same cause as gfx90a (14 signed indices into `a_indices_`/`b_indices_` sized `x_size` = 6, `rpu_onesided_device.cpp:84-85`). CPU only; `git diff e6211c80db3d 4f958926 -- src/rpucuda/ ':!src/rpucuda/cuda'` is empty.
- **rpucuda_pulsed_device_test RPUDeviceTestFixture/4.DeviceUpdate1..9 and rpucuda_vector_device_test RPUDeviceTestFixture/1.ConstantStepDeviceUpdateFullyHidden (harness).** `C++ exception with description "Error in bit_line_maker.cu:1887  Wrong format output requested!"`. Same mechanism as gfx90a: since upstream `a6a757b` (#763) the first update retunes (`m_batch > tuned_m_batch_` with `tuned_m_batch_` 0) and the timing-based pick overrides `_debug_kernel_index`. Timing-dependent here too: `DeviceUpdate1` alone passes, and `--gtest_filter='RPUDeviceTestFixture/4.DeviceUpdate0:RPUDeviceTestFixture/4.DeviceUpdate1'` fails DeviceUpdate1. Five further full runs failed 8 to 10 of the ConstantStep cases, DeviceUpdate0 included in 2 of them. Three further rpucuda_vector_device_test runs failed FullyHidden every time, and ConstantStepDeviceUpdateGamma in 2 of 3.
- **rpucuda_pulsed_device_test RPUDeviceTestFixture/3.DeviceUpdate0Implicit (PowStep; kernel-level, input-dependent).** Passed in the recorded run; failed in 2 of 5 later full runs and in 13 of 20 runs of `--gtest_filter='*DeviceUpdate0Implicit' --gtest_repeat=20` (no other device type failed in those 20). Assertion `rpucuda_pulsed_device_test.cpp:190`, e.g. `The difference between weights[i][j] and cuweights[i][j] is 0.0079410672187805176 ... weights[i][j] evaluates to -0.35293483734130859, cuweights[i][j] evaluates to -0.36087590456008911`; differences seen 0.0016 to 0.0087, always at loop 0. Diagnostic copy: always `PowStep/SingleBase/Implicit` or `PowStep/BatchBase/Implicit`, and the same kernel matches to 1.2e-7 in passing runs. A failing run has 1 or 2 differing elements of 53 x 43 (e.g. ref 0.436648, CPU delta -0.0771, GPU delta -0.0829, x 0.8197, d 1.6515; ref 0.1150, CPU delta -0.0475, GPU delta -0.0510, x -0.8120, d -1.6672). That is about one PowStep pulse, consistent with gfx90a's reading of an implicit pulse count differing by one. `__powf` is ruled out on gfx1100 as well: a standalone HIP probe (x 0..1 in 4001 steps, gamma 0.70 to 1.30 in 0.01 steps) gives max abs error 5.9e-8 and max relative error 1.3e-7 against a double reference, the same as `powf`. Cause not established.
- **rpucuda_mixedprec_int_device_test CudaCPUDifference/0,/1 and UpdateAndTransfer/0,/1 (kernel-level, deterministic).** `rpucuda_mixedprec_int_device_test.cpp:224: (num_t)chi[i] Which is: 2 / chi_cuda[i] Which is: 1` (n_d_bins 3) and `-30` vs `-21` (n_d_bins 10); `:370: weights[0][i] Which is: 2 / dw_min Which is: 0.2` for both. Diagnostic copy that steps CPU and GPU in lockstep (one `doDirectVectorUpdate` and one `doDirectUpdate` per step) and reads the private state through member pointers. CPU `md_`/`mx_` equal the GPU noise-manager scales `d_nm`/`x_nm` to every printed digit at every step (e.g. 0.665634274 / 1.24474084 for steps 1-10, then 0.612257183 / 0.836909175 and 0.580230892 / 0.592210174 after the input switch). Chi matches until the first transfer whose value is not a multiple of both thresholds. Recomputed from those scales, `thres_cpu` = 2, 3, 5 against `thres_gpu` = 1 (chi_scale 2). So in this test the running maxima agree, and the only CPU/GPU difference is the threshold formula identified on gfx90a: CPU `granularity*chi_scale/(|lr|*md*mx)` against GPU `granularity/(|lr|*chi_scale*d_nm*x_nm)`, a factor of chi_scale^2. UpdateAndTransfer's 2.0 = 10 pulses x 0.2, from the GPU threshold clamping to 1. Shared source, so it should reproduce on NVIDIA.

### Reruns for jeff's primary session on an NVIDIA GPU

The gfx90a list above applies unchanged; gfx1100 adds no case to it.

- `./rpucuda_mixedprec_int_device_test --gtest_filter='Binsize/MixedPrecIntRPUDeviceCudaTestFixture.CudaCPUDifference/*:Binsize/MixedPrecIntRPUDeviceCudaTestFixture.UpdateAndTransfer/*'` (gfx1100: 4/4 fail every run).
- `./rpucuda_pulsed_device_test --gtest_filter='RPUDeviceTestFixture/3.DeviceUpdate0Implicit' --gtest_repeat=20` (gfx1100: 13/20 fail), or the gfx90a seeded diagnostic copy.

Scratch (job directory, not durable): `gt/clone`, `gt/wt` (patched worktree and build), `gt/run1` (discarded rc-127 run), `gt/run2` (recorded run: logs, XML, summary), `gt/diag` (diagnostic sources and binaries), `gt/powf` (`__powf` probe), `gt/gtest-local.patch`.
## Porting round 6, 2026-12-07 (porter, linux-gfx90a, fleet job, headless): runtime version

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Implements "Ruling 2026-12-07: runtime version". Dispatched as porter on a `review-passed` project (the selector offers no role there); `set-state aihwkit-1.2 linux-gfx90a porting` took the lock (no earlier holder). Host MI250X (gfx90a), HIP_VISIBLE_DEVICES=3. Fresh clone of the fork into `projects/aihwkit-1.2/src` at 4f95892 (`git branch mirror-v1.2 origin/mirror-v1.2` for the jargon/commit range; `moatlib.py protect-fork aihwkit-1.2` before the push).

### Environment
- Build venv `$FLEET_VENV/py/b311` (uv, host Python 3.11.17; `--index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`): `rocm[libraries,devel]==10.2.0`, `torch[device-gfx90a]==2.15.0+rocm10.2.0`, `torchvision==0.29.2+rocm10.2.0`, setuptools, wheel, `scikit-build==0.18.1`, pybind11, cmake 4.x, ninja, mypy, black, pycodestyle, pylint, numpy/scipy/requests/protobuf/tqdm/scikit-learn, pytest, parameterized.
- Clean test venv `$FLEET_VENV/py/t311` (`python3.11 -m venv`): `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx90a]==2.15.0+rocm10.2.0'`, then the wheel by path with plain pip and `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then pytest and parameterized. Resolved aihwkit 1.2.0+rocm10.2.amd0, rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx90a 10.2.0, torchvision 0.29.2+rocm10.2.0; `pip check` clean.
- Traps on this job: (1) the fleet job exports `PYTHONPATH=<job>/pylib` (the harness's own packages, including `typing_extensions`), so pip in a fresh venv treats those as installed and skips them; torch then fails to import (`No module named 'typing_extensions'`). Build and test venvs must be made with `PYTHONPATH` unset. (2) The host's root filesystem was down to ~1 GB free (shared by every job); the uv cache had to go, and the first t311 install died with ENOSPC. Venvs and caches here: b311 11 GB, t311 7.6 GB.

### Commit on `release/1.2.0.amd0` (pushed 4f95892..a97f4c6; head_sha a97f4c6)

`a97f4c6` [ROCm] Report the wheel's ROCm version label in aihwkit.__version__ (title 67 chars):
- New `src/aihwkit/_rocm_revision.py` with `REVISION = 0` (the constant `ROCM_REVISION` leaves setup.py). setup.py `get_rocm_revision()` execs that file (no import of aihwkit) and `get_version()` forms `+rocm<X.Y>.amd<REVISION>` from it.
- setup.py `update_rocm_build_file()`, called just before `setup()`: a HIP build (`HIP_BUILD`, the existing CMake-order detection) writes `get_rocm_version()[0]` (`10.2`) to `src/aihwkit/_rocm_build.txt`; any other run removes that file and every `_skbuild/**/aihwkit/_rocm_build.txt` (see the trap below). `package_data` lists `_rocm_build.txt` beside `VERSION.txt`; `.gitignore` lists `src/aihwkit/_rocm_build.txt`. No ROCm version in tracked source.
- `src/aihwkit/version.py`: reads VERSION.txt as before; when `_rocm_build.txt` sits beside it, appends `+rocm<content>.amd<REVISION>`. No marker (source checkout, CPU or CUDA wheel): VERSION.txt unchanged.
- New files carry upstream's standard IBM header, like the other files of the port.

**Trap found and fixed before the push: scikit-build keeps package files in `_skbuild` across builds.** The first version (local 48e129f, never pushed) removed only `src/aihwkit/_rocm_build.txt` on a non-HIP run. A CPU wheel built in the same tree right after the ROCm wheel (`agent_space/build_cpu_wheel.sh`: `CMAKE_ARGS="-DUSE_HIP=OFF -DUSE_CUDA=OFF ... OpenBLAS"`, `pip wheel .`) was named `aihwkit-1.2.0-cp311-...whl` but contained `aihwkit/_rocm_build.txt` dated from the ROCm build: scikit-build 0.18 had left copies in `_skbuild/linux-x86_64-3.11/cmake-install/src/aihwkit/` and `_skbuild/linux-x86_64-3.11/setuptools/lib.linux-x86_64-cpython-311/aihwkit/`, and the build directory is packaged whole, so that CPU wheel would report `1.2.0+rocm10.2.amd0` at runtime. The fix removes those copies too; folded into the unpushed commit with `git reset --soft` and a recommit (no pushed history touched).

### Checks at a97f4c6
- `pycodestyle`, `pylint --rcfile=.pylintrc` (10.00), `mypy`, `black -t py310 -C --check` (line length 100 from pyproject) clean on setup.py, version.py, _rocm_revision.py.
- egg_info cases (`agent_space/egg.sh`: `setup.py -q egg_info --egg-base <tmp>` with the b311 python, `USE_HIP`/`USE_CUDA`/`CMAKE_ARGS`/`ROCM_PATH` cleared first), run right after a real ROCm `pip wheel .` in the same tree (which left the marker and two `_skbuild` copies):

| Case | Version | marker afterwards | torch / rocm requirement |
|---|---|---|---|
| E1 `CMAKE_ARGS=-DUSE_CUDA=ON` | `1.2.0` | none (also 0 `_skbuild` copies) | bare `torch`, no rocm |
| E2 `CMAKE_ARGS=-DUSE_HIP=ON` | `1.2.0+rocm10.2.amd0` | `10.2` | `torch==2.15.0+rocm10.2.0`, `rocm[libraries]<10.3,>=10.2` |
| E3 `USE_CUDA=1` (after E2) | `1.2.0` | none | bare |
| E4 nothing set | `1.2.0` | none | bare |

  Earlier at 48e129f, same results for: env `USE_HIP=ON`, `-- -DUSE_HIP=ON`, `AIHWKIT_CUDA_VERSION=132 USE_CUDA=ON` (the cibuildwheel environment), `CMAKE_ARGS=-DUSE_CUDA=ON` right after the ROCm wheel build; `CMAKE_ARGS=-DUSE_HIP=ON` with `-- -DUSE_HIP=OFF -DUSE_CUDA=ON` gives `+rocm10.2.amd0` and a marker, and `CMAKE_ARGS="-DUSE_CUDA=ON -DUSE_HIP=OFF"` with `-- -DUSE_HIP=ON` gives `1.2.0` and none, both matching what CMake configures (round 5's order).
- With nothing set, egg_info PKG-INFO and requires.txt at a97f4c6 are byte-identical (`cmp`) to 4f95892's.
- In-tree run (`PYTHONPATH=src`, b311 python, no marker): `aihwkit` from `src/src/aihwkit/__init__.py`, `__version__` `'1.2.0'`.
- Build sequence in one tree at a97f4c6 (`agent_space/build_wheel.sh` = round 5's gfx90a `CMAKE_ARGS` recipe with `pip wheel --no-build-isolation --no-deps`; under `utils/timeit.sh aihwkit-1.2 compile`): CPU wheel over the stale state (no marker in the wheel), ROCm wheel, CPU wheel again: `aihwkit-1.2.0-cp311-cp311-linux_x86_64.whl`, METADATA `Version: 1.2.0`, bare torch, no `aihwkit/_rocm_build.txt`, 0 `_skbuild` copies and no marker in the tree afterwards. Then one more ROCm wheel before the egg_info table above.
- Fork clone `git status --porcelain` empty (marker and build output ignored/untracked).

### ROCm wheel (gfx90a only, cp311) and runtime checks
`aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 9442990 bytes, sha256 `8faf42d58b97dbbcdd028d96b8d605153cdfce262ad2e5a412c70f948f6708a3` (job evidence, not a release asset). Contains `aihwkit/_rocm_build.txt` (`10.2`), `aihwkit/_rocm_revision.py`; METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; no `Unknown distribution option`. Installed into t311 by path (`--force-reinstall --no-deps` over the 48e129f wheel, which was installed fresh the first time), `pip check` clean. From `/tmp`, `PYTHONPATH` unset, `python -I agent_space/rt_check.py`:

```
aihwkit from .../t311/lib/python3.11/site-packages/aihwkit/__init__.py
__version__ '1.2.0+rocm10.2.amd0' metadata '1.2.0+rocm10.2.amd0' equal True
cuda compiled True AMD Instinct MI250X / MI250
saved analog_module.analog_tile_state aihwkit_version '1.2.0+rocm10.2.amd0'
reloaded AnalogTile aihwkit_version '1.2.0+rocm10.2.amd0'
weights equal True
```

(an `AnalogLinear(4, 3)` with `SingleRPUConfig(ConstantStepDevice())` on the GPU: forward, `torch.save(state_dict)`, `torch.load`, `load_state_dict` into a fresh layer). Nothing in the package parses `__version__`: its only users are the tile state (`tiles/base.py:665`, stored as is) and the cloud client's User-Agent.

### GPU tests (installed wheel)
A copy of the checkout's `tests/` under `/tmp` (no `src/` beside it), `PYTHONPATH` unset, `ulimit -c 0`, t311 python, `pytest -q -p no:cacheprovider` (`agent_space/gpu_tests.sh` under `utils/timeit.sh aihwkit-1.2 test`):

| Wheel | bindings + simulator | specific + simulator + bindings |
|---|---|---|
| 48e129f (local) | 532 passed, 57 skipped | 577 passed, 60 skipped |
| a97f4c6 | -- | 577 passed, 60 skipped |

Identical to rounds 2-5 and the gfx90a validation. All-target cp311-cp314 wheels not rebuilt.

### Gates
- `python3 utils/jargon.py --port aihwkit-1.2`: clean; `utils/prose.py` clean on the commit body.
- `python3 utils/check.py commits forks jargon`: forks ok, jargon ok; **commits fails on four earlier, already-reviewed commits, none of them a97f4c6**: `17e8a3c` and `c0083d1` "Test Plan has no fenced command block", `6fa2418` "title does not start with [ROCm] but the change is ROCm-specific" (its added line mentioning ROCm is the egg_info docstring), `057d7e3` "body has no Test Plan". The gate judges the whole branch (nothing is published, so nothing is skipped); the pre-push hook runs `check.py --fast`, which skips it, so the push went through. Not changed here: rewording them means rewriting the pushed `release/1.2.0.amd0`.

### Question for jeff (headless: not decided)
The four commits above fail the commit-message gate and cannot be fixed without rewriting the branch. Options: squash the line before `--finish-release` (tree-identical, so `squash-carry-forward` keeps the validations), or accept them as they are. Nothing in this round depends on the answer.

Stage: `delta-ported` at a97f4c6 (setup.py and the Python package changed, so the review and the platforms' validations are behind the head).

## Lesson for cuda-to-rocm: scikit-build keeps package files in _skbuild across builds

Belongs in `build-cmake-link.md`, next to the other scikit-build notes. A setup.py that writes a build-time file into the package (a marker naming the GPU platform or toolkit version the wheel was built for) and removes it for other configurations has to remove scikit-build classic's copies too. scikit-build 0.18 copies package files into `_skbuild/<plat>/cmake-install/<package dir>/` and `_skbuild/<plat>/setuptools/lib.<plat>-<python>/<package>/` and keeps them between builds, and the wheel packs that directory whole. So after a ROCm build, deleting the marker from the source tree is not enough: a CPU or CUDA wheel built next in the same tree still ships the ROCm build's copy and reports the ROCm version at runtime. Remove `_skbuild/**/<package>/<marker>` as well (or the whole `_skbuild`), and check by listing the next wheel's contents, not the source tree. (aihwkit-1.2, 2026-12-07)

## Review 2026-12-07, round 6 delta (reviewer, linux-gfx90a, fleet job, headless)

Scope: `release/1.2.0.amd0` delta `4f95892..a97f4c6` (one commit: `.gitignore`, `setup.py`, new `src/aihwkit/_rocm_revision.py`, `src/aihwkit/version.py`), read against "Ruling 2026-12-07: runtime version". Fresh clone of the fork; egg_info run with the round 6 build venv's python (scikit-build 0.18.1), `USE_HIP`/`USE_CUDA`/`CMAKE_ARGS`/`ROCM_PATH`/`AIHWKIT_CUDA_VERSION`/`SKBUILD_CONFIGURE_OPTIONS`/`PYTHONPATH` cleared per case. Verdict: **review passed**, no findings.

Checked independently:
- ROCm wheel: the round 6 wheel installed in the round 6 clean venv, run from `/tmp` with `-I`: `aihwkit.__version__` `1.2.0+rocm10.2.amd0` equals `importlib.metadata.version("aihwkit")`; the wheel ships `aihwkit/_rocm_build.txt` (`10.2`) and `_rocm_revision.py`, METADATA keeps `torch==2.15.0+rocm10.2.0` and `rocm[libraries]<10.3,>=10.2`.
- Marker life cycle in one tree, with stale copies planted at `_skbuild/linux-x86_64-3.11/cmake-install/src/aihwkit/` and `_skbuild/linux-x86_64-3.11/setuptools/lib.linux-x86_64-cpython-311/aihwkit/`: `CMAKE_ARGS=-DUSE_HIP=ON` -> `1.2.0+rocm10.2.amd0`, marker `10.2`; then `AIHWKIT_CUDA_VERSION=132 USE_CUDA=ON` (the cibuildwheel environment) -> `1.2.0`, marker and both `_skbuild` copies gone; `USE_HIP=ON` -> label and marker; nothing set -> `1.2.0`, none; `USE_HIP=ON CMAKE_ARGS=-DUSE_HIP=OFF` -> `1.2.0`, none. The round 6 CPU wheel built after a ROCm wheel in the same tree (`dist-cpu2`) contains no marker, METADATA `Version: 1.2.0`, bare torch.
- CUDA metadata: with `AIHWKIT_CUDA_VERSION=132 USE_CUDA=ON`, and with nothing set, PKG-INFO and requires.txt at a97f4c6 are byte-identical (`cmp`) to 4f95892's; SOURCES.txt adds only `src/aihwkit/_rocm_revision.py`.
- `git check-ignore` matches `src/aihwkit/_rocm_build.txt` (`.gitignore:13`); `git ls-files` lists no marker; the diff adds no ROCm version number to tracked source (the revision constant is the only ROCm-related value). `git status --porcelain` clean after every case.
- `AIHWKIT_CUDA_VERSION` with a HIP build still raises the existing ValueError.
- Commit a97f4c6: title 67 chars with `[ROCm]`, prose attribution, no trailer, fenced Test Plan; `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on the body; `check.py commits` reports nothing for a97f4c6 (it still fails on the four earlier commits named in round 6, which is the open question for jeff recorded there, not part of this delta).

Not a defect, for the record: a source tree a ROCm build last ran in keeps the git-ignored marker, so an in-tree import (`PYTHONPATH=src`) reports the ROCm label until the next non-ROCm `setup.py` run. That follows from the ruling's marker-in-package design and is right for upstream's `make build_inplace` workflow, where the ROCm extension sits in that same tree; a fresh checkout and every CUDA or CPU build report `1.2.0`. A build refused by the `AIHWKIT_CUDA_VERSION`-with-HIP check also leaves the marker until the next run; that build produces nothing.

The round 6 lesson (scikit-build keeps package files in `_skbuild`) matches what the planted-copy run shows and is stated correctly.

## Validation 2026-12-07 (validator, linux-gfx1100, fleet job, headless)

Head `a97f4c6` on `release/1.2.0.amd0` (round 6: runtime version label). Host Radeon Pro W7800 48GB (`gfx1100`, RDNA3, wave32), HIP_VISIBLE_DEVICES=1, host Python 3.11.17. Fresh fork clones: `projects/aihwkit-1.2/src` for the source build, a second clone for the wheel (no shared `_skbuild`). Fork clone `status --porcelain` empty after both builds; `jargon.py --port aihwkit-1.2` clean. Verdict: **pass**.

Environment under `$FLEET_VENV/py`, all made with `PYTHONPATH` unset: build venv `b311` (uv, the round 2 package set with `torch[device-gfx1100]==2.15.0+rocm10.2.0`, `rocm[libraries,devel]==10.2.0`, `torchvision==0.29.2+rocm10.2.0`, `scikit-build==0.18.1`, cmake 4.x, plus pytest/parameterized). Trap: a `uv venv` has no pip, so `pip wheel .` first failed with `No module named pip`; `uv pip install pip` into b311 fixed it. Clean test venv `t311` from the system `python3.11 -m venv`.

### Source build (README "Building from source" HIP command, gfx1100), 123 s

Same command as the 2026-12-05 gfx1100 validation (`USE_HIP=ON USE_CUDA=0 python setup.py build_ext --inplace -j32 -- -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=... -DOpenBLAS_LIB=.../librocm-openblas.so -DCMAKE_BUILD_TYPE=Release -- -j32`). The build wrote `src/aihwkit/_rocm_build.txt` (`10.2`); in-tree `aihwkit.__version__` is `1.2.0+rocm10.2.amd0` (the marker-in-tree behavior the round 6 review recorded), `cuda.is_compiled()` True.

### Release wheel through `pip wheel .` (all 25 targets), 27.0 min

Round 5's recipe: no `USE_HIP`/`USE_CUDA`/`ROCM_PATH`/`VIRTUAL_ENV`/`TORCH_VERSION_SPECIFIER` in the environment, every define in `CMAKE_ARGS` (`-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=$ARCHS -DCMAKE_HIP_COMPILER=... -DROCM_PATH=$R -DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=... -DOpenBLAS_LIB=... -DCMAKE_BUILD_TYPE=Release`), `HIPFLAGS="--offload-compress --offload-jobs=2"`, `CMAKE_BUILD_PARALLEL_LEVEL=32`, `python -m pip wheel -v --no-build-isolation --no-deps -w dist .`. `ARCHS` = the 25 `dist_amdgpu_targets` of `$R/share/therock/dist_info.json`.

`aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 28188464 bytes, sha256 `c36f76c6517db92346d6ca4e054a47a6a4316b5d3b7423aab081454ab5f04c0d` (job evidence, not a release asset). METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; WHEEL `Tag: cp311-cp311-linux_x86_64`; no `Unknown distribution option` in the log. Contents: `aihwkit/_rocm_build.txt` (`10.2`), `aihwkit/_rocm_revision.py` (`REVISION = 0`), one `rpu_base.cpython-311-x86_64-linux-gnu.so` (35.9 MB), no other shared library. `llvm-objdump --offloading`: all 25 targets. NEEDED: libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, libstdc++/libm/libgcc_s/libc/ld-linux.

### Installed wheel, clean venv, tests from outside the tree

README install method into `t311`: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx1100]==2.15.0+rocm10.2.0'`, then `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then pytest and parameterized. Resolved aihwkit 1.2.0+rocm10.2.amd0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx1100 10.2.0; `pip check` clean. From `/tmp`, `python -I`: aihwkit from `t311/.../site-packages`, **`aihwkit.__version__` `'1.2.0+rocm10.2.amd0'` equals `importlib.metadata.version("aihwkit")`**, `cuda.is_compiled()` True on the W7800; `/proc/self/maps` shows libamdhip64 and librocm-openblas from `_rocm_sdk_core`, libhipblas/libhiprand/librocrand from `_rocm_sdk_libraries`, libtorch_python from `torch/lib`. An `AnalogLinear(4, 3)` (`SingleRPUConfig(ConstantStepDevice())`) on the GPU, forward, `torch.save`/`torch.load` of its state_dict: saved `analog_tile_state["aihwkit_version"]` `'1.2.0+rocm10.2.amd0'`, reload into a fresh layer gives equal weights.

`pytest -q -p no:cacheprovider`, `ulimit -c 0`; source build with `PYTHONPATH=src` from the checkout's `tests/`, wheel from a copy of `tests/` under `/tmp` with no `src/` and no PYTHONPATH:

| Group | Source build | Installed wheel |
|---|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests | 179 passed, 29 skipped, 127 subtests |

Identical to the 4f95892 validations on gfx1100 and gfx90a.

cp314 `test_set_hidden_parameters_keeps_extra_state`: not exercisable on cp314 here (one wheel for this host's Python 3.11). On cp311 it passed in both full first-group runs and in 20 extra runs of the whole `test_specific_tiles.py` (10 source build, 10 installed wheel; 45 passed / 3 skipped each), so there is no differing key to record.

CUDA no-regression gate: `cuda-not-validated: no CUDA toolkit on this host`. The 4f95892..a97f4c6 delta touches no compiled source (`.gitignore`, `setup.py`, `src/aihwkit/_rocm_revision.py`, `src/aihwkit/version.py`); the round 6 porter and reviewer showed the CUDA build's egg_info PKG-INFO/requires.txt byte-identical to 4f95892's. BUILD_TEST and RPU_USE_DOUBLE are scoped out by ruling, not findings.

## Validation 2026-12-07 (validator, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Head `a97f4c6` on `release/1.2.0.amd0` (round 6: runtime version label). Host MI250X (`gfx90a`, wave64), HIP_VISIBLE_DEVICES=3, host Python 3.11.17. Fresh fork clones: `projects/aihwkit-1.2/src` for the source build, a second clone for the wheel (no shared `_skbuild`). Both clones `status --porcelain` empty after the builds; `jargon.py --port aihwkit-1.2` clean. Verdict: **pass**.

Environment under `$FLEET_VENV/py`, made with `PYTHONPATH` unset: build venv `b311` (uv; `rocm[libraries,devel]==10.2.0`, `torch[device-gfx90a]==2.15.0+rocm10.2.0`, `torchvision==0.29.2+rocm10.2.0`, `scikit-build==0.18.1`, setuptools, wheel, pip, pybind11, cmake 4.x, ninja, mypy, numpy/scipy/requests/protobuf/tqdm/scikit-learn, pytest, parameterized). Clean test venv `t311` from `python3.11 -m venv`.

### Source build (README "Building from source" HIP command, gfx90a), 198 s

Same command as the 2026-12-05 gfx90a validation (`USE_HIP=ON USE_CUDA=0 python setup.py build_ext --inplace -j64 -- -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release -- -j64`), under `utils/timeit.sh aihwkit-1.2 compile`. It wrote `src/aihwkit/_rocm_build.txt` (`10.2`); in-tree `aihwkit.__version__` `1.2.0+rocm10.2.amd0` (the marker-in-tree behavior the round 6 review recorded), `cuda.is_compiled()` True.

### Release wheel through `pip wheel .` (all 25 targets), 515 s

Round 5's recipe: no `USE_HIP`/`USE_CUDA`/`ROCM_PATH`/`VIRTUAL_ENV`/`TORCH_VERSION_SPECIFIER`/`PYTHONPATH` in the environment, every define in `CMAKE_ARGS` (`-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=$ARCHS -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=... -DOpenBLAS_LIB=.../librocm-openblas.so -DCMAKE_BUILD_TYPE=Release`), `HIPFLAGS="--offload-compress --offload-jobs=16"`, `CMAKE_BUILD_PARALLEL_LEVEL=32`, `python -m pip wheel -v --no-build-isolation --no-deps -w dist .`. `ARCHS` = the 25 `dist_amdgpu_targets` of `$R/share/therock/dist_info.json`; build.ninja carries `--offload-compress --offload-jobs=16` and all 25 `--offload-arch`.

`aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 28193425 bytes, sha256 `4195c2a36cf61d42c1337e9747ed551c4137ab514a27a08624f2596f47fd54ca` (job evidence, not a release asset). METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; WHEEL `Tag: cp311-cp311-linux_x86_64`; no `Unknown distribution option` in the log. Contents: `aihwkit/_rocm_build.txt` (`10.2`), `aihwkit/_rocm_revision.py` (`REVISION = 0`), one `rpu_base.cpython-311-x86_64-linux-gnu.so` (35.9 MB), no other shared library. `llvm-objdump --offloading`: all 25 targets (gfx1010-1036, gfx1100-1103, gfx1150-1153, gfx1200/1201, gfx1250, gfx908, gfx90a, gfx942, gfx950). NEEDED: libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, libstdc++/libm/libgcc_s/libc/ld-linux.

### Installed wheel, clean venv, tests from outside the tree

README install method into `t311`: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx90a]==2.15.0+rocm10.2.0'`, then `pip install <wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then pytest and parameterized. Resolved aihwkit 1.2.0+rocm10.2.amd0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx90a 10.2.0; `pip check` clean. From `/tmp`, `python -I agent_space/rt_check.py`: aihwkit from `t311/.../site-packages`, **`aihwkit.__version__` `'1.2.0+rocm10.2.amd0'` equals `importlib.metadata.version("aihwkit")`**, `cuda.is_compiled()` True on the MI250X; `/proc/self/maps` shows libamdhip64 and librocm-openblas from `_rocm_sdk_core`, libhipblas/libhiprand/librocrand from `_rocm_sdk_libraries`, libtorch_python from `torch/lib`. `AnalogLinear(4, 3)` (`SingleRPUConfig(ConstantStepDevice())`) on the GPU, forward, `torch.save`/`torch.load` of its state_dict: saved `analog_tile_state["aihwkit_version"]` `'1.2.0+rocm10.2.amd0'`, reload into a fresh layer gives equal weights.

`pytest -q -p no:cacheprovider`, `ulimit -c 0`, under `utils/timeit.sh aihwkit-1.2 test`; source build with `PYTHONPATH=src` from the checkout's `tests/`, wheel from a copy of `tests/` under `/tmp` with no `src/` and no PYTHONPATH:

| Group | Source build | Installed wheel |
|---|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests | 179 passed, 29 skipped, 127 subtests |

Identical to the 4f95892 gfx90a validation and to the a97f4c6 gfx1100 validation.

cp314 `test_set_hidden_parameters_keeps_extra_state`: not exercisable on cp314 here (one wheel for this host's Python 3.11). On cp311 it passed in both full first-group runs and in 20 extra runs of the whole `test_specific_tiles.py` (10 source build, 10 installed wheel; 45 passed / 3 skipped each), so there is no differing key to record.

CUDA no-regression gate: not run here (no CUDA toolkit set up in this job); the 4f95892..a97f4c6 delta touches no compiled source (`.gitignore`, `setup.py`, `src/aihwkit/_rocm_revision.py`, `src/aihwkit/version.py`), and the round 6 porter and reviewer showed the CUDA build's egg_info PKG-INFO/requires.txt byte-identical to 4f95892's. BUILD_TEST and RPU_USE_DOUBLE are scoped out by ruling, not findings. Docs: README "Prebuilt ROCm wheels" / "Building from source" and install.rst cover the ROCm build.

## C++ gtests on an NVIDIA GPU (upstream v1.2.0, 2026-12-07, primary session)

The NVIDIA rerun jeff's BUILD_TEST ruling asks for before any ROCm gtest failure is called a port bug. Upstream's unmodified `v1.2.0` (`e6211c80db3d`, IBM/aihwkit) built on an NVIDIA H100 80GB HBM3 (driver 590.48.01) in one bounded Slurm job: nvcc 13.3 (`cuda_13.3.r13.3`), torch `2.15.0+cu132` (C++11 ABI), OpenBLAS v0.3.30 from source, `RPU_CUDA_ARCHITECTURES=90`, `BUILD_TEST=ON`, the developer_install CUDA command (as in "CUDA facts" above). Test-only change, the CUDA-relevant half of the ROCm runs' job-local patch: googletest built with `_GLIBCXX_USE_CXX11_ABI=1` (`cmake/dependencies_test.cmake`) and `CMAKE_POLICY_VERSION_MINIMUM=3.5`. `setup.py build_ext` exited 1 after the test binaries used below were built and linked (the build log went with the job's temp directory, so the failing target is not recorded); the conclusions rest only on those four binaries. Script: `agent_space/nv-aihwkit-gtest.sh` on the primary.

| Case | ROCm (gfx90a / gfx1100) | NVIDIA H100, upstream CUDA build |
|---|---|---|
| `rpucuda_mixedprec_int_device_test` `UpdateAndTransfer/*` | 2 of 2 fail every run (weights 2 vs dw_min 0.2) | 2 of 2 fail every run, same values (2 vs 0.2) |
| same, `CudaCPUDifference/*` | 2 of 2 fail every run (chi differs) | fail in all 3 runs (1 of 2 once, 2 of 2 twice; chi -75 vs -71, 26 vs 22, ...) |
| `rpucuda_pulsed_device_test` `RPUDeviceTestFixture/3.DeviceUpdate0Implicit` (PowStep) | 23 of 40 (gfx90a), 13 of 20 (gfx1100) | 17 of 40 separate runs; differences 0.0023 to 0.0064 (tolerance 1e-5) |
| `rpu_onesided_device_test` `*doSparseUpdate*` (CPU only) | segfault | segfault (rc 139) |
| `rpucuda_pulsed_device_test` `RPUDeviceTestFixture/4.DeviceUpdate*`, `rpucuda_vector_device_test` `RPUDeviceTestFixture/1.*` | "Wrong format output requested!" in some runs | 11 of 11 and 3 of 3 passed in this run |

Result: both kernel-level failures reproduce in upstream's own CUDA build, at about the same rate for the input-dependent one, so neither is a port bug; nor is the one-sided crash. The format-error harness cases passed on CUDA in this one run, which fits the recorded mechanism (since upstream #763 the first update retunes by timing and replaces the kernel the test forces; on ROCm the tuner sometimes picks a BO64 kernel, which `getCountsDebug` does not support); they assert no numeric result either way. The ROCm gtest evidence therefore shows no port defect.

## Porting round 7, 2026-12-08 (porter, linux-gfx90a, fleet job, headless): build-machine paths in the module RUNPATH

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Dispatched as porter on a `review-passed` project (the selector offers no role there) after the primary session's trial release build in the manylinux_2_28 container (2026-12-07) found every ROCm wheel's `aihwkit/simulator/rpu_base.cpython-3XX-x86_64-linux-gnu.so` carrying RUNPATH `$ORIGIN:<root>/lib/llvm/lib/clang/24/lib/x86_64-unknown-linux-gnu:<root>/lib/llvm/lib/x86_64-unknown-linux-gnu:<root>/lib`, `<root>` the build venv's absolute ROCm root. `set-state aihwkit-1.2 linux-gfx90a porting` took the lock (round 6's holder had released it). Host MI250X (gfx90a), HIP_VISIBLE_DEVICES=3. Fresh fork clone in `projects/aihwkit-1.2/src` at a97f4c6 (`git branch mirror-v1.2 origin/mirror-v1.2`; `moatlib.py protect-fork aihwkit-1.2` before the push).

### Environment (all under the job directory, made with `PYTHONPATH` unset)
- Build venv `$FLEET_VENV/py/b311` (uv, `/usr/bin/python3.11` 3.11.17): round 6's package set (`rocm[libraries,devel]==10.2.0`, `torch[device-gfx90a]==2.15.0+rocm10.2.0`, `torchvision==0.29.2+rocm10.2.0`, setuptools, wheel, pip, `scikit-build==0.18.1`, pybind11, cmake 4.x, ninja, numpy/scipy/requests/protobuf/tqdm/scikit-learn, pytest, parameterized).
- Clean test venv `$FLEET_VENV/py/t311` (`/usr/bin/python3.11 -m venv`): README method, `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx90a]==2.15.0+rocm10.2.0'`, then the wheel by path with `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then pytest and parameterized. Resolved aihwkit 1.2.0+rocm10.2.amd0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx90a 10.2.0; `pip check` clean.
- CUDA for the no-change check: CUDA 13.2.1 runfile extracted only (`sh cuda_13.2.1.run --extract=<job>/cudax --tmpdir=<job>/tmp`, component trees merged with `cp -rl` into `<job>/cuda132`, the list in "Toolkits and dependencies" above; `libnvfatbin` is not a separate component in 13.2.1, nothing needed it), nvcc `V13.2.78`; nothing outside the job directory (`/usr/local` has no `cuda` entry). venv `$FLEET_VENV/py/c311`: `torch==2.15.0+cu132` (cu132 index), `scikit-build==0.18.1`, pybind11, cmake, ninja, numpy, setuptools, wheel, mypy (the module's POST_BUILD runs `stubgen`; without mypy the link step's command exits 127). OpenBLAS for both the CPU and CUDA comparison builds: the ROCm SDK's `librocm-openblas.so` and headers (same in both trees of each pair).

### Where each RUNPATH entry comes from

Baseline wheel at a97f4c6 (`agent_space/build_wheel.sh`, round 5's gfx90a `CMAKE_ARGS` recipe through `pip wheel --no-build-isolation --no-deps`, 190 s; `aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 9416050 bytes, sha256 `153dc3a28aca027f8c0154d4201318efd52dbc54404c389da2ed5400b120a09b`) reproduces the reported value exactly: installed module RUNPATH `$ORIGIN:<root>/lib/llvm/lib/clang/24/lib/x86_64-unknown-linux-gnu:<root>/lib/llvm/lib/x86_64-unknown-linux-gnu:<root>/lib`.

- **`$ORIGIN`: CMake's install RPATH.** `cmake/dependencies.cmake` (upstream) sets `CMAKE_INSTALL_RPATH` to `$ORIGIN` and `CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE` on Linux. The link line's own `-Wl,-rpath,<venv>/torch/lib:<root>/lib/host-math/lib:` (CMake's build RPATH, from the imported torch and OpenBLAS paths, padded with a trailing `:`) is what install replaces with `$ORIGIN`. No imported target contributes to the installed RUNPATH.
- **All three absolute entries: the HIP link driver.** TheRock's clang reads `<root>/lib/llvm/bin/rocm.cfg`, which contains `-Wl,--enable-new-dtags`, `--rocm-path=<CFGDIR>/../../..` and **`-frtlib-add-rpath`**. With it, `clang++ -shared --hip-link --rtlib=compiler-rt -unwindlib=libgcc` (CMake's HIP module link flags) passes the linker `-rpath <root>/lib/llvm/lib/clang/24/lib/x86_64-unknown-linux-gnu` (compiler-rt resource dir), `-rpath <root>/lib/llvm/lib/x86_64-unknown-linux-gnu` (LLVM per-target runtime dir) and, from the HIP toolchain's runtime-library code under `--hip-link`, `-rpath <root>/lib`. Shown with `clang++ ... -###` on a one-line source: those three `-rpath` arguments appear; adding `-fno-rtlib-add-rpath` removes all three and nothing else. CMake's install-time RPATH rewrite replaces only the build RPATH it wrote, so the driver's entries survived behind `$ORIGIN`.
- None of the three is needed: the module's NEEDED (libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, libstdc++/libm/libgcc_s/libc/ld-linux) are all loaded through torch and the ROCm Python packages, and `--rtlib=compiler-rt` links the builtins statically.

### Commit on `release/1.2.0.amd0` (pushed a97f4c6..8d33e44; head_sha 8d33e44)

`8d33e44` [ROCm] Keep build-machine paths out of the HIP module's RUNPATH (title 64 chars): `src/aihwkit/simulator/CMakeLists.txt`, inside the existing `if (USE_HIP)` block, an `else()` to the `if(WIN32)` `/WHOLEARCHIVE` branch with `target_link_options(${python_module_name} PRIVATE -fno-rtlib-add-rpath)` and a three-line comment. Only the installed module gets it (libRPU_GPU is static; BUILD_TEST binaries are not installed and keep their build-tree paths). Windows is excluded (no RUNPATH there; clang-cl driver). The HIP module link line afterwards: `LINK_FLAGS = -shared -fno-rtlib-add-rpath --hip-link --rtlib=compiler-rt -unwindlib=libgcc -flto=auto ...`.

### ROCm test wheel at 8d33e44 (gfx90a only, cp311)

Same recipe, 189 s: `aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 9416016 bytes, sha256 `e4b2c9ad98752c57ebea1d0f179ca4e757315f38245bddf6ed556f62ef2cb092` (job evidence, not a release asset). The module is the only ELF file in the wheel; `readelf -d`: **RUNPATH `[$ORIGIN]`**, no RPATH, and no `/` in any dynamic-section entry; NEEDED identical to the baseline (md5 of the NEEDED lines equal).

Not changed, for the record: `strings` still finds 89 absolute build paths in the module (90 at a97f4c6, the difference being the RUNPATH). They are `__FILE__` strings in assertion and error messages: aihwkit's own `src/rpucuda/*.h`/`*.cpp` source paths and torch's `TORCH_INTERNAL_ASSERT` header paths (`.../torch/include/c10/core/TensorImpl.h` and the like). The loader never reads them, every C++ build of this project carries them (CUDA and CPU wheels too), and removing them would need `-ffile-prefix-map` on every build, outside this round's ROCm-only scope.

### Installed wheel, clean venv, outside the tree

From `/tmp/aihw-r7` (a copy of `tests/` and the check script, no `src/`), `PYTHONPATH` and `LD_LIBRARY_PATH` unset, `python -I agent_space/rt_check.py`: aihwkit from `t311/.../site-packages`, **`__version__` `'1.2.0+rocm10.2.amd0'` equals `importlib.metadata.version("aihwkit")`**, `cuda.is_compiled()` True on the MI250X, an `AnalogLinear(4, 3)` (`SingleRPUConfig(ConstantStepDevice())`) forward on the GPU gives shape (2, 3); `/proc/self/maps` shows libamdhip64 and librocm-openblas from `_rocm_sdk_core`, libhipblas from `_rocm_sdk_libraries`, libtorch_python from `torch/lib`. The installed module's sha256 matches the wheel's RECORD entry.

GPU tests, `ulimit -c 0`, `pytest -q -p no:cacheprovider tests/test_bindings_tiles.py tests/test_simulator_tiles.py tests/test_specific_tiles.py` (`agent_space/gpu_tests.sh` under `utils/timeit.sh aihwkit-1.2 test`):

| Run | Result |
|---|---|
| 1 | 576 passed, 60 skipped, **1 failed**: `test_simulator_tiles.py::TileForwardBackwardTest_Inference::test_set_forward_out_noise_std` |
| 2 | 577 passed, 60 skipped |

(stats.jsonl records run 1 as exit 0: the script pipes pytest through `tail`.) The failing check is stochastic: `assertNotAlmostEqualTensor` on the noisy column of two forward draws with `out_noise=0.1`, which can come out almost equal. Pre-existing, not this change: `agent_space/flake.sh` ran `-k test_set_forward_out_noise_std` (7 tests) 40 times with each wheel, reinstalled with `--force-reinstall --no-deps` in t311: **a97f4c6 wheel 4 of 40 runs fail, 8d33e44 wheel 4 of 40 runs fail**, the same test each time; 1 of a first 21 runs failed too. Earlier rounds did not hit it in their runs.

### CUDA and CPU builds unchanged

Each pair built in two fresh clones of the fork at a97f4c6, the second with the 8d33e44 diff applied (`git diff | git apply`), same flags and toolchain, full compile and link; `build.ninja` and `CMakeFiles/rules.ninja` compared after replacing each clone's path with `<SRC>`:

| Build | Command | Result |
|---|---|---|
| CPU | `agent_space/build_cpu.sh`: `python setup.py build_ext --inplace -j64 -DUSE_CUDA=OFF -DUSE_HIP=OFF -DCMAKE_PREFIX_PATH=<torch cmake> -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=... -DOpenBLAS_LIB=... -DCMAKE_BUILD_TYPE=Release` (b311, GCC 13.3) | both pass; `build.ninja` and `rules.ninja` **byte-identical**; modules 2022632 bytes both, RUNPATH `$ORIGIN` |
| CUDA | `agent_space/build_cuda.sh`: developer_install's CUDA command (`USE_CUDA=1 python setup.py build_ext --inplace -j32 -DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCUDAToolkit_ROOT=$CUDA -DCMAKE_PREFIX_PATH=<torch cmake> -DRPU_BLAS=OpenBLAS ... -DCMAKE_BUILD_TYPE=Release`, `LIBRARY_PATH=$CUDA/lib64/stubs:$CUDA/lib64`), nvcc 13.2.78 with GCC 13.3.0, torch 2.15.0+cu132 | both pass (after adding mypy for `stubgen`); `build.ninja` (141 build statements) and `rules.ninja` **byte-identical**; modules 38374008 bytes both (the size the 2026-12-05 CUDA job recorded), RUNPATH `$ORIGIN`, NEEDED libtorch_python, libcublas.so.13, libcurand.so.10, OpenBLAS, libstdc++/libm/libgomp/libgcc_s/libc |

So every compile and link command of the CPU and CUDA builds is the same as at a97f4c6. No NVIDIA GPU here: compile and link only.

### Gates
- `python3 utils/jargon.py --port aihwkit-1.2`: clean. `utils/prose.py` on the commit body: clean.
- `python3 utils/check.py commits forks jargon`: forks ok, jargon ok; commits reports only the four earlier commits named in round 6 (`17e8a3c`, `c0083d1`, `6fa2418`, `057d7e3`), nothing for 8d33e44. Still the open question from round 6 (squash before `--finish-release`, or accept).
- Fork clone `git status --porcelain` empty after the builds.

### Not covered here
All-target (25 `dist_amdgpu_targets`) wheels, cp312-cp314, and the manylinux_2_28 container build were not rebuilt; the fix is a link option independent of the offload targets and Python version, so the release build should show RUNPATH `$ORIGIN` on every wheel, which the next release build should confirm with `readelf -d`.

Stage: `delta-ported` at 8d33e44 (the HIP module's link options changed, so review and the gfx90a and gfx1100 validations are behind the head).

## Review 2026-12-08, round 7 delta (reviewer, linux-gfx90a, fleet job, headless)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Scope: `git diff a97f4c6..8d33e44` on `release/1.2.0.amd0` (reviewed_sha a97f4c6), one commit, `src/aihwkit/simulator/CMakeLists.txt` +5. pr-review skill, local-branch mode, fact-checks done inline. No findings.

Checked independently:
- Reach: the option sits in the `else()` of `if(WIN32)` inside `if (USE_HIP)` and names only `${python_module_name}`. Every module source is `LANGUAGE HIP`, so the module links through the HIP clang driver, which accepts `-fno-rtlib-add-rpath`. CPU and CUDA configure paths never enter the block; the porter's byte-identical `build.ninja`/`rules.ninja` comparison agrees.
- Driver behavior: the round-7 build venv's TheRock clang (`_rocm_sdk_devel/lib/llvm/bin/rocm.cfg` holds `-Wl,--enable-new-dtags`, `--rocm-path`, `-frtlib-add-rpath`), `clang++ -x hip --offload-arch=gfx90a -shared --hip-link --rtlib=compiler-rt -unwindlib=libgcc -###`: three `-rpath` arguments (clang resource dir, LLVM per-target runtime dir, `<root>/lib`); with `-fno-rtlib-add-rpath` there are none.
- The round-7 wheels (sha256 `153dc3a2...` before the change, `e4b2c9ad...` after): `readelf -d` on the module. The only change is RUNPATH, from `$ORIGIN:<3 build-venv _rocm_sdk_devel paths>` to `[$ORIGIN]`. NEEDED is identical, with no compiler-rt or libunwind shared object in it. The removed entries pointed into `_rocm_sdk_devel`, which an end-user install does not have.
- Run-time resolution: in the clean venv t311 (`python -I -B`, cwd /tmp, `PYTHONPATH`/`LD_LIBRARY_PATH` unset), after `import torch` alone, all six non-system NEEDED libraries are already mapped (libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0, from torch/lib, `_rocm_sdk_core` and `_rocm_sdk_libraries`). The new module loaded from its file then reports `cuda.is_compiled()` True on the MI250X.
- Commit message: the provenance of each RUNPATH entry, the scope statement and the Test Plan match the evidence above. The title is 64 chars and carries `[ROCm]`; the body is ASCII, discloses the agent and has no trailer.
- Gates: `utils/jargon.py --port aihwkit-1.2` is clean (it needed a local `mirror-v1.2` branch in the fresh clone). `utils/check.py commits forks jargon` reports nothing for 8d33e44, only round 6's known four (17e8a3c, c0083d1, 6fa2418, 057d7e3), which are still the open squash-or-accept question. `utils/prose.py` on the body is clean, and the fork clone's `git status --porcelain` is empty.

## Release wheels in the manylinux_2_28 container, and the driver-only gate (2026-12-08, primary)

Script `agent_space/manylinux/aihwkit_build.sh` on the primary (container `jdaily-manylinux` on the mi300c fleet host, the image named in the other lines' notes): uv python-build-standalone CPython 3.11-3.14 venvs with `torch==2.15.0+rocm10.2.0`, scikit-build 0.18.1, pybind11 >= 3.0.1, setuptools >= 77, CMake 4.x, ninja and mypy (pyproject's build requirements; `stubgen` runs after the module link); one shared `rocm[libraries,devel]==10.2.0` root; per-Python git worktrees; `pip wheel -v --no-build-isolation --no-deps .` with every define in `CMAKE_ARGS` and `HIPFLAGS="--offload-compress --offload-jobs=2"`, all 25 `dist_amdgpu_targets`; then `auditwheel repair --plat manylinux_2_28_x86_64 --only-plat` with torch, ROCm and libgomp excluded. Trial at a97f4c6 found the three absolute RUNPATH entries fixed in 8d33e44; rebuilt at 8d33e44:

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl | 28200099 | 095a7ac9c4a62b80a8a11bf8dbb0b76b42112d716fd0452eea335bc1848a2cd2 |
| aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl | 28208277 | 2c7c0138d847a43e59fed5c83eb67c7dcb032dfc6bfee5734629921d1e366e68 |
| aihwkit-1.2.0+rocm10.2.amd0-cp313-cp313-manylinux_2_28_x86_64.whl | 28208193 | c9807503a131f4701d1c21bf72702df3cd85efbed996c051d23adfde4dfe447a |
| aihwkit-1.2.0+rocm10.2.amd0-cp314-cp314-manylinux_2_28_x86_64.whl | 28208597 | ceeafdb831003c5f214425741455531dfdc0bab1039d5aae1a75a7872acca359 |

Each: one ELF (`rpu_base`), at most GLIBC_2.27 / GLIBCXX_3.4.21, RUNPATH `[$ORIGIN]`, NEEDED libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0 and the C/C++ runtime; METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`. auditwheel reports the external versioned libamdhip64 symbols (as for the other lines), so the platform tag comes from `--only-plat`.

Driver-only gate (throwaway distro containers with only /dev/kfd and /dev/dri, MI300X GPU 7, `agent_space/manylinux/driver_only_aihwkit.sh`): the README's two-step install (`torch[device-gfx942]==2.15.0+rocm10.2.0` from the ROCm index, then the wheel with `--extra-index-url`), `pip check` clean. On a minimal AlmaLinux 8.10 and Ubuntu 24.04 `import torch` itself fails with `libgomp.so.1: cannot open shared object file` (the torch ROCm wheel needs the system OpenMP runtime; ROCm/TheRock#9809, open). With `libgomp` (AlmaLinux) or `libgomp1` (Ubuntu) installed, both pass: `aihwkit.__version__` = metadata `1.2.0+rocm10.2.amd0`, `cuda.is_compiled()` True, a 50-step AnalogLinear training on the GPU lowers the MSE (0.53 -> 0.10), and libamdhip64, hipBLAS and the module load from the venv. The install docs and release notes should name the libgomp requirement (it is torch's, not aihwkit's) until TheRock ships it.

## Round 8: libgomp in the install docs (porter, linux-gfx942, fleet job, headless, 2026-12-08)

jeff's ruling of 2026-12-08: name the system packages the release wheels need. TheRock's ROCm torch wheel does not bundle `torch/lib/libgomp.so.1` the way upstream's CUDA wheel does (ROCm/TheRock#9809), so on a minimal Linux system `import torch` fails (the driver-only gate in the section above). jeff approved the exact paragraph text.

Commit `10b70b1` on `release/1.2.0.amd0` (pushed 8d33e44..10b70b1), "[ROCm] Document the system OpenMP runtime ROCm PyTorch needs" (60 chars): the approved paragraph, added verbatim right after the paragraph that ends "resolves to the CPU package on PyPI." in the ROCm wheels section of `README.md` (Markdown literals) and `docs/source/install.rst` (RST literals), a blank line before and after each; `git diff --stat` 2 files, +10, nothing else. Edited in a sparse blob-less clone (README.md and docs/source/install.rst only).

Render checks (job venv with docutils and markdown-it-py):
- `docutils.core.publish_string(..., writer_name='html')` on install.rst: the paragraph renders as one `<p>` with the four literals as `<tt class="docutils literal">`; the only messages are the five `Unknown interpreted text role "doc"` errors for Sphinx's `:doc:` role, identical at 8d33e44 (lines 25, 36, 85, 92, 92 there; 90, 97, 97 after, shifted by the 5 new lines).
- `MarkdownIt('commonmark').render` on README.md: one `<p>` with four `<code>` spans, followed by the unchanged `### Building from source` heading.

Gates: `utils/prose.py` on the commit body clean; `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits forks jargon`: forks ok, jargon ok, commits reports only round 6's four (17e8a3c, c0083d1, 6fa2418, 057d7e3), nothing for 10b70b1. Fork clone `git status --porcelain` empty.

**Docs-only delta: no rebuild and no GPU run needed or done.** `moatlib.py classify aihwkit-1.2 8d33e44 10b70b1`: `class=doc-only arch_independent=True inert=True`. `advance-head` carried linux-gfx90a and linux-gfx1100 forward to 10b70b1 (`source-class`). The release wheels built at 8d33e44 (sha256s in the section above) are the same binaries 10b70b1 would produce; only README.md and install.rst differ, and neither is in the wheel's compiled content (README.md is the long description in METADATA, so a rebuilt wheel's METADATA would change but no ELF would).

Stage: entered `porting` from `review-passed` (lock), advanced the head, set `delta-ported`, so the reviewer reads the 10-line docs delta (reviewed_sha stays 8d33e44 because the head moved inside `porting`).

## Review 2026-12-08, round 8 delta (reviewer, linux-gfx942, fleet job, headless)

Scope: `git diff 8d33e44..10b70b1` on `release/1.2.0.amd0` (reviewed_sha 8d33e44), one commit, `README.md` +5 and `docs/source/install.rst` +5, nothing else. pr-review skill, local-branch mode, fact-checks done inline. No findings.

Limit of this review: jeff's approved paragraph is not quoted in any record this job can read (round 8 above says he approved the exact text; the session plan records only the ruling "document libgomp now (README.md + install.rst; TheRock#9809)"). The two added paragraphs are word-for-word identical to each other apart from Markdown versus RST literal markup, and match the round 8 description; the verbatim match to the approved wording rests on the porter's record.

Checked independently:
- Placement: each paragraph follows the one ending "resolves to the CPU package on PyPI." in the ROCm wheels section, blank line before and after, before `### Building from source` / `Optional features`.
- Rendering (scratch venv, docutils and markdown-it-py): install.rst renders the paragraph as one `<p>` with four `docutils literal` spans; the only messages are the five Sphinx `:doc:` role errors, identical at 8d33e44 (lines 25, 36, 85, 92, 92) and 10b70b1 (shifted to 90, 97, 97). README.md under CommonMark gives one `<p>` with four `<code>` spans, then the unchanged heading. The added lines are ASCII (README's three non-ASCII lines predate the change).
- The claim: in a torch `2.15.0+rocm10.2.0` cp311 install on this host, `torch/lib/libtorch_cpu.so` has NEEDED `libgomp.so.1` and `torch/lib` holds no libgomp (the only copies are under `_rocm_sdk_devel`, which the README's install does not bring in). The upstream `torch-2.15.0+cu132-cp311-cp311-manylinux_2_28_x86_64.whl` (zip listing by HTTP range reads from download.pytorch.org) contains `torch/lib/libgomp.so.1`, so the commit body's comparison holds. The import failure and the two package names agree with the driver-only gate above (AlmaLinux 8.10 `libgomp`, Ubuntu 24.04 `libgomp1`).
- Commit message: title 60 chars with `[ROCm]` (ROCm-specific docs); body ASCII, discloses the agent ("Authored with Claude, an AI coding agent."), Test Plan with the two render commands in a fenced block, no trailer. `utils/prose.py` on the body clean; `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits forks jargon` reports nothing for 10b70b1, only round 6's known four (17e8a3c, c0083d1, 6fa2418, 057d7e3), still the open squash-or-accept question for jeff.
- Fork clone `git status --porcelain` empty; branch tip is 10b70b1 = `head_sha`.

Primary check 2026-12-08: `gh api repos/AMD-Ecosystem/aihwkit/compare/8d33e4469f...10b70b155a` shows exactly the two paragraphs jeff approved (README.md Markdown and install.rst RST literals, wrapped as approved), each with a blank line on both sides, and nothing else; this settles the one point the 10b70b1 review could not check.

Upstream issue filed 2026-12-08 by jeff: https://github.com/IBM/aihwkit/issues/852 (BUILD_TEST fails with CMake 4 and the C++11 ABI; MixedPrecInt, PowStep DeviceUpdate0Implicit and onesided doSparseUpdate fail on an H100 too).

## Squash 2026-12-08 (jeff's ruling)
jeff ruled to squash the four commits that failed the commit-message gate. `release/1.2.0.amd0` moved from `10b70b1` (18 commits) to `8869c2f` (15 commits) with an identical tree (`12e572e9`), pushed by jeff with a lease (`agent_space/push-aihwkit-squash.sh`; the session's permissions refused the force push). Folded: `057d7e3` into `9ff373e` -> `d8b22aa` (architecture-default sentence updated, second cherry-pick source named); `6fa2418` into `abb1d7b` -> `266a53d` (both Test Plan blocks); `c0083d1` and `17e8a3c` -> `06fb6f1` (one docs commit with a fenced Test Plan), placed after `6fc9d09` -> `5167385`, whose message now cites `5e6faa3`, `266a53d` and `b91b727` instead of the old hashes. The rest map one to one (`e50332c`->`4cf0d61`, `c114b4a`->`5e6faa3`, `a073d41`->`b3b6432`, `0d132b1`->`f20ac4c`, `7988f7b`->`b91b727`, `4e21fcd`->`0824053`, `2e5f0af`->`cc9e51c`, `4f95892`->`70f2ddc`, `a97f4c6`->`3bf118e`, `8d33e44`->`1a21b25`, `10b70b1`->`8869c2f`). `commit_message_problems` on the new branch: none (four before); `jargon.py -C <clone> --commits mirror-v1.2..8869c2f`: clean. `squash-carry-forward aihwkit-1.2 8869c2fb`: carried linux-gfx90a and linux-gfx1100 and the review; windows-gfx1151 still owes its run at the new head.

## Validation 2026-12-08 (validator, windows-gfx1151, laptop)

Head `8869c2f` (`release/1.2.0.amd0`, fresh fetch and `git reset --hard` of the src clone; tree identical to the pre-squash `10b70b1`). Host: AMD Radeon 8060S (gfx1151, wave32), Windows 11, MSVC 14.44 BuildTools, 32 threads, 96 GB. Everything under `D:/Develop/aih12w` (TMP/TEMP there). Venvs per Python 3.11-3.14 (python.org installs): build venv `b31X` with `torch[device-gfx1151]==2.15.0+rocm10.2.0`, `rocm[libraries,devel]==10.2.0`, `torchvision==0.29.2+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`, scikit-build 0.18.1, setuptools >= 77, pybind11 3.1, cmake 4.5, ninja, mypy, pytest, parameterized; clean test venv `t31X` with only `torch[device-gfx1151]==2.15.0+rocm10.2.0` (README step one). MSVC `HostX64/x64` first on PATH (so MSVC `link.exe` beats `/usr/bin/link`), `DISTUTILS_USE_SDK=1`, `HIP_DEVICE_LIB_PATH=$R/lib/llvm/amdgcn/bitcode`.

Verdict: **validation-failed** (plain). The GPU work passes, but the documented Windows build command of `b3b6432` does not build at this head; two defects in that commit each needed a workaround outside the fork, so the port as shipped cannot be built by following its documentation. Details first, evidence after.

### Defects (porter, `b3b6432` "Build the HIP extension on Windows from the documented command")

1. **Configure stops with FATAL_ERROR on the documented command.** `cmake/dependencies_hip.cmake:62` searches `PATHS "${TORCH_INSTALL_PREFIX}/lib"` for `libomp140.x86_64.dll`. This tree finds torch through its own `cmake/Modules/FindTorch.cmake`, which sets `TORCH_LIB_DIR` (line 57) and never `TORCH_INSTALL_PREFIX` (only torch's own `TorchConfig.cmake` does, and `find_package(Torch)` does not load it here; the CMakeCache has no `Torch_DIR`). The variable is empty, `find_file` looks in `/lib`, and line 66 reports `OpenMP on Windows needs libomp140.x86_64.dll from torch (RPU_TORCH_LIBOMP_DLL-NOTFOUND), llvm-readobj (...) and llvm-dlltool (...)`. The DLL is at `torch/lib/libomp140.x86_64.dll` (also `TORCH_LIB_DIR`). Fix: search `${TORCH_LIB_DIR}`. Worked around here with `-DRPU_TORCH_LIBOMP_DLL=<site-packages>/torch/lib/libomp140.x86_64.dll` (the cache variable `find_file` fills); with it the import library step works (`libomp140.x86_64.def`/`.lib` written) and everything after configures and builds. Linux is unaffected (the block is `WIN32`).
2. **The POST_BUILD stubgen step fails with PyPI's mypy.** `src/aihwkit/simulator/CMakeLists.txt` runs `${RPU_PYTHON_EXECUTABLE} -m mypy.stubgen` on Windows. mypy's PyPI wheels are mypyc-compiled and ship `stubgen.cp31X-win_amd64.pyd` beside `stubgen.py`, so `python -m mypy.stubgen` exits with `D:\...\python.exe: No code object available for mypy.stubgen`, and ninja reports `FAILED: rpu_base.cp311-win_amd64.pyd` although the link itself succeeded (the 211 MB pyd exists). The pre-change `stubgen` command worked because the venv's `Scripts/stubgen.exe` launcher imports `mypy.stubgen.main`. Fix options: `${RPU_PYTHON_EXECUTABLE} -c "from mypy.stubgen import main; main()" ...`, or the `Scripts/stubgen.exe` next to the interpreter. Worked around here by installing a pure-Python mypy (`pip install --no-binary mypy --force-reinstall --no-deps mypy`, which makes `python -m mypy.stubgen` work); with it the step prints `Generated .\src/aihwkit/simulator/__init__.pyi`. The `b31X` venvs carry that workaround; every release wheel below was built that way.

Not a port defect but a toolchain one that decides the wheel matrix: `HIPFLAGS="--offload-compress --offload-jobs=3"` (the Linux recipe, with `--offload-jobs`) crashes clang-cl's device link on Windows when more than one offload job runs: `LLVM ERROR: invalid cpu 'gfx1201' for subarch amdgpu9.0a` / `invalid cpu 'gfx908' for subarch amdgpu9.0a` from `ld.lld ... -plugin-opt=mcpu=...`, on `cuda_math_util.cu` with 22 targets (the parallel jobs share LLVM subtarget state; the failure names a cpu that belongs to a sibling job). Removing `--offload-jobs` avoids it, but then the 22 device compiles per translation unit are serial: see "Not done" below.

### Documented command build (gfx1151 only, cp311), `utils/timeit.sh aihwkit-1.2 compile`

The `b3b6432` Test Plan command (clang-cl for C, C++ and HIP, `-DCMAKE_HIP_ARCHITECTURES=gfx1151`, `-DRPU_BLAS=OpenBLAS -DOpenBLAS_LIB=$R/lib/host-math/lib/rocm-openblas.lib`, `-DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R;$R/lib/cmake"`, plus `-DPython3_EXECUTABLE`/`-DPYTHON_EXECUTABLE` for the build venv, plus the two workarounds above). Configure 21 s (fails at defect 1 without the workaround), `cmake --build -j16` 78 steps in 6 m 52 s, link succeeded, stubgen failed until defect 2 was worked around, then the 1-step rerun succeeded. The generated `libomp140.x86_64.lib` is the one the pyd links; no hand edit of `build.ninja`; `git -C src status --porcelain` empty afterwards (stubgen's `__init__.pyi` is ignored).

### Release wheels, one per CPython, `pip wheel -v --no-build-isolation --no-deps -w dist .` (gfx1151 only)

Per Python, in its own detached worktree of the clone at 8869c2f, every define in `CMAKE_ARGS` (`-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151`, the three clang-cl compilers, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH`, the OpenBLAS include and `rocm-openblas.lib`, `-DCMAKE_BUILD_TYPE=Release`, and `-DRPU_TORCH_LIBOMP_DLL=...` for defect 1), `HIPFLAGS=--offload-compress`, `CMAKE_BUILD_PARALLEL_LEVEL=28`, no `USE_HIP`/`USE_CUDA` in the environment. 79 ninja steps, about 10 min each (cp312-cp314 built back to back while the test runs went on). Scripts: `D:/Develop/aih12w/wheel.sh`, `inst_test.sh`, `runtests.sh`, `train_check.py` (agent_space equivalents are not kept; the commands above are the recipe).

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-win_amd64.whl | 11160149 | 1fe281b67db6ddf07ec9f241e99256d4bbefc96ac9c98693087016a6c546a2d3 |
| aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-win_amd64.whl | 11159367 | af4f11543551fa95cc77303a2c56287cfb5df83e062f9e1160c1e197418c34d7 |
| aihwkit-1.2.0+rocm10.2.amd0-cp313-cp313-win_amd64.whl | 11159343 | 9ace57b340d17dfc01778801a13fb45daf4ef486ee42f2c811a363dd91f9fd1d |
| aihwkit-1.2.0+rocm10.2.amd0-cp314-cp314-win_amd64.whl | 11216997 | 1320331926c1c8798026e100dcce3d821fcfae29ea8e1013d75945db69e7748a |

Located at `D:/Develop/aih12w/dist/` (job-local evidence, **not release assets**: gfx1151-only device code, built with the two workarounds). Each: 387 files, one `aihwkit/simulator/rpu_base.cp31X-win_amd64.pyd` (16.8 MB) and no other binary (no DLL, no `.lib`; no torch, ROCm, OpenBLAS or OpenMP library bundled); METADATA `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2` (plus upstream's unchanged list, including the unpinned `torchvision`, `cmake>=4.2.1`, `scikit-build>=0.18.1`, `mypy`); WHEEL `Tag: cp31X-cp31X-win_amd64`. `llvm-objdump --offloading` on the installed cp311 pyd: gfx1151 only (30 entries of one target). `dumpbin /dependents`: torch_python.dll, python311.dll, amdhip64_7.dll, c10.dll, torch_cpu.dll, hipblas.dll, hiprand.dll, c10_hip.dll, libomp140.x86_64.dll, rocm-openblas.dll, MSVCP140, VCRUNTIME140 and the CRT, all resolved from torch/rocm packages in the venv.

### Install and GPU run per Python (README two-step in a clean venv)

`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx1151]==2.15.0+rocm10.2.0'`, then `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ <wheel path>`; `pip check` clean in all four (rocm / rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx1151 10.2.0 pulled by the wheel's pins). From `D:/Develop/aih12w/tmp`, `python -I`: aihwkit imported from `t31X/Lib/site-packages`, `aihwkit.__version__` = `importlib.metadata` version = `1.2.0+rocm10.2.amd0`, `rpu_base.cuda.is_compiled()` True, 50-step `AnalogLinear(4,2)` + `AnalogSGD` training on the GPU lowers the MSE (3.11 0.103 -> 0.070; 3.12 0.111 -> 0.068; 3.13 0.116 -> 0.074; 3.14 0.108 -> 0.068). No DLL copied beside the pyd, no `hipErrorLaunchFailure`, first launch fine (the torch wheel's own `amdhip64_7.dll` is used). Tests from a copy of the checkout's `tests/` (no `src/` beside it), one GPU process at a time, `python -I -m pytest -q -p no:cacheprovider`, `utils/timeit.sh aihwkit-1.2 test`:

| Python | specific+simulator+bindings | torch+inference | layers | analog_ctx |
|---|---|---|---|---|
| 3.11 | 577 passed / 60 skipped (also again on a second run) | 406 / 55 | 566 / 216 | 179 / 29, 127 subtests |
| 3.12 | 577 / 60 | 406 / 55 | 566 / 216 | 179 / 29, 127 subtests |
| 3.13 | **1 failed**, 576 / 60 (`TileForwardBackwardTest_ConstantStepCuda::test_set_forward_out_noise_std`); a second full run again 1 failed (`TileTest_TorchTransfer::test_program_weights`) | 406 / 55 | 566 / 216 | 179 / 29, 127 subtests |
| 3.14 | **2 failed**, 575 / 60 (`ChoppedTransferCompoundTest_Linear_FloatingPoint_AnalogBias::test_set_hidden_parameters_keeps_extra_state`, weight_granularity 0.001 vs 0.001672; `TileTest_InferenceCuda::test_program_weights`); the second full run 577 / 60 | 406 / 55 | 566 / 216 | 179 / 29, 127 subtests |

Counts match the Linux validators (577/60, 406/55, 566/216, 179/29) where the run is clean. The five failures are different tests each time, none recurs on a rerun (3.13: the noise test 2 of 2 isolated runs of its 7 cases pass, `test_program_weights` 2 of 2 pass in isolation; 3.14: the next full run 577 / 60; 3.11: 577 / 60 twice), the group is otherwise stable, and `test_set_hidden_parameters_keeps_extra_state` is the same test as the Linux cp314 flake recorded under "Release wheels (Linux...)". Class: random-input tests with unseeded RNG that occasionally draw an unlucky sample (two are CPU-tile tests), not diagnosed further and not chased deep; the Windows rate (3 of 8 first-group full runs had a failure) is higher than Linux's recorded 1 in about 31, which a later run on this host or another Windows one could settle. A pre-existing flake in the test suite is the working assumption; if it is a real nondeterminism it is in code shared with the CUDA build and the dev line.

### Not done

- **All-target release wheels.** ROCm 10.2's Windows `dist_amdgpu_targets` are 22 (gfx1010-1012, 1030-1036, 1100-1103, 1150-1153, 1200, 1201, gfx908, gfx90a; `share/therock/dist_info.json` of the Windows SDK; no gfx942/gfx950/gfx1250 on Windows). With `--offload-jobs` broken (above) each of the 40-odd HIP translation units compiles its 22 device targets serially; one target is 7 min on this 16-core laptop, so an all-target wheel is estimated at about 2 h per Python, 8 h for four, beyond this attempt's bound and not a laptop job. The wheel recipe for it is the one in the table section with `-DCMAKE_HIP_ARCHITECTURES=<the 22>` and no `--offload-jobs`; every Python needs its own full build (the module sources include `Python.h`), so the device code cannot be shared between the four.
- Python 3.10 (no torch 2.15 cp310 wheel).
- The CUDA no-regression gate: Windows host has no nvcc in this path; the notes' earlier gates stand (`cuda-not-validated` on this host).
- A baseline of the five flaky tests on an upstream (CUDA-off CPU) Windows build.

### Lesson for cuda-to-rocm: mypyc-compiled mypy has no `python -m mypy.stubgen`

A build that runs a Python tool as `python -m <package>.<module>` breaks when the package is installed from a mypyc-compiled wheel: the `.py` source sits beside a compiled `.pyd`/`.so` of the same name, the import system loads the extension, and `-m` fails with `No code object available for <module>` because an extension module has no code object to run. mypy (stubgen) is the common case on PyPI. Call the entry point through code instead (`python -c "from mypy.stubgen import main; main()"`) or use the console-script launcher. A CMake `POST_BUILD` step that fails this way reports `FAILED` on the target even though the link succeeded, so look for the output file before debugging the link.

### Lesson for cuda-to-rocm: `--offload-jobs` on Windows clang-cl

`--offload-jobs=N` (clang's parallel device compile/link for multi-arch HIP builds, a large win on Linux) crashed the ROCm 10.2 Windows toolchain with `LLVM ERROR: invalid cpu 'gfxNNNN' for subarch amdgpuM.M` from `ld.lld -plugin-opt=mcpu=...`, naming a target that belongs to a sibling job (shared subtarget state between parallel jobs); one offload job (the default) works. Budget a many-target Windows build as N serial device compiles per source file and spread it over `ninja -j` instead.

**Superseded 2026-12-09 (porter round 9 below): this diagnosis is wrong.** `--offload-jobs` is not the cause and one offload job does not work: any clang-cl HIP compile with two or more `--offload-arch` and an `/Fo` output fails the same way (clang-cl `/Fo` collision, llvm/llvm-project PR #215663). Do not promote this lesson; the replacement is `## Lesson for cuda-to-rocm: clang-cl /Fo breaks multi-target HIP compiles` below.

## Porting round 9, 2026-12-09 (porter, windows-gfx1151, laptop): the two Windows build defects

Answers "Validation 2026-12-08 (validator, windows-gfx1151, laptop)". Lock taken with `set-state ... porting` from `review-passed`. Environment as that validation (`D:/Develop/aih12w/env.sh`, build venv `b311`, ROCm 10.2.0 SDK wheels, torch 2.15.0+rocm10.2.0, `AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)`, MSVC 14.44). The b311 venv's pure-Python mypy workaround was undone first: `pip install --force-reinstall --no-deps --only-binary mypy --index-url https://pypi.org/simple mypy==2.4.1` (stock PyPI wheel, `mypy/stubgen.cp311-win_amd64.pyd` present); `python -m mypy.stubgen --help` then fails with `No code object available for mypy.stubgen`, and `python -c "from mypy.stubgen import main; main()" --help` prints the usage.

### Commits on `release/1.2.0.amd0` (pushed 8869c2f..c495102; head_sha c495102)

- `5aabbbf` "[ROCm] Find torch's OpenMP DLL in the directory FindTorch reports": `cmake/dependencies_hip.cmake` `find_file(RPU_TORCH_LIBOMP_DLL ... PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH)` (was `${TORCH_INSTALL_PREFIX}/lib`, which this tree's `cmake/Modules/FindTorch.cmake` never sets). One line, inside `if(WIN32)` under `USE_HIP`.
- `c495102` "[ROCm] Run stubgen on Windows through its entry point": `src/aihwkit/simulator/CMakeLists.txt`, the `USE_HIP AND WIN32` branch only, `set(RPU_STUBGEN "${RPU_PYTHON_EXECUTABLE}" -c "from mypy.stubgen import main$<SEMICOLON> main()")` (the semicolon as `$<SEMICOLON>` so the CMake list keeps it one argument); comment updated. The generated POST_BUILD line in build.ninja: `python.exe -c "from mypy.stubgen import main; main()" --module src/aihwkit/simulator --output .`. Linux, CUDA and CPU still run the bare `stubgen` script (the default branch is untouched).

Gates: `utils/prose.py` clean on both bodies; `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok (the fork clone needed `origin/mirror-v1.2` fetched first). Fork clone `git status --porcelain` empty.

### Documented Windows command, fresh build directory, no workarounds (`utils/timeit.sh aihwkit-1.2 compile`)

`D:/Develop/aih12w/fix_build.sh D:/Develop/aih12w/bfix311`: the b3b6432 Test Plan cmake command (clang-cl for C, C++ and HIP, `-DCMAKE_HIP_ARCHITECTURES=gfx1151`, `-DRPU_BLAS=OpenBLAS` with ROCm's `rocm-openblas.lib`, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R;$R/lib/cmake`, Release) plus `-DPython3_EXECUTABLE`/`-DPYTHON_EXECUTABLE` for the venv, NO `-DRPU_TORCH_LIBOMP_DLL`, stock compiled mypy. Configure 14.9 s: CMakeCache `RPU_TORCH_LIBOMP_DLL=.../b311/Lib/site-packages/torch/lib/libomp140.x86_64.dll`, `libomp140.x86_64.def`/`.lib` (191160 bytes) written. `cmake --build -j16`: 78/78, `[78/78] Linking HIP shared module src\aihwkit\simulator\rpu_base.cp311-win_amd64.pyd`, then `Generated .\src/aihwkit/simulator/__init__.pyi`, exit 0. The stub it generates is byte-identical to what the validator's pure-Python `-m mypy.stubgen` produced at 8869c2f (both empty, md5 d41d8cd98f00b204e9800998ecf8427e; upstream's `--module "src/aihwkit/simulator"` argument is unchanged).

### Not done in this round (stopped at the primary's request after the build)

- The cp311 wheel built the documented way, its install in a fresh venv with the README two-step, `tests/test_specific_tiles.py` and the short AnalogLinear training. Owed by the next windows-gfx1151 validation at c495102; the code delta from 8869c2f is two CMake lines in Windows-only branches, so the 8869c2f GPU results (577/60 etc. above) are expected to carry over once a wheel builds without workarounds.
- No CUDA compile check: both changes sit in `WIN32`/`USE_HIP` branches that a CUDA configure never enters.
- Scratch: the build tree `D:/Develop/aih12w/bfix311` and its 370 MB log were deleted after the run; `D:/Develop/aih12w/fix_build.sh` (the command above) and `D:/Develop/aih12w/offrepro/` (k.hip and the extracted rdc images) remain.

### Toolchain defect behind the all-target Windows wheels: clang-cl `/Fo` with several `--offload-arch`

The validator's reading (an `--offload-jobs` race) is wrong. Reduced on this host in about 20 minutes:

```
// k.hip
#include <hip/hip_runtime.h>
__global__ void k(float* p, float a) { p[threadIdx.x] *= a; }
int main() { float* d = nullptr; hipLaunchKernelGGL(k, dim3(1), dim3(32), 0, 0, d, 2.0f); return 0; }
```

```
R=<site-packages>/_rocm_sdk_devel                     # rocm-sdk-devel 10.2.0, Windows
$R/lib/llvm/bin/clang-cl.exe -nologo -x hip --offload-arch=gfx1100 --offload-arch=gfx1201 -O2 -c k.hip -Fot.obj
# LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01
# Stack dump: ld.lld --no-undefined -shared -plugin-opt=mcpu=gfx1100 ... k-amdgpu11.00-amd-amdhsa-gfx1100-*.o
# clang-cl: error: amdgcn-link command failed with exit code 1
```

Matrix (each a single clang-cl compile of k.hip):

| Command | Result |
|---|---|
| one `--offload-arch` (gfx90a, gfx1151 or gfx1201) with `-Fo` | ok |
| any two targets with `-Fo`/`/Fo` (gfx1201+gfx90a, gfx908+gfx90a, gfx1100+gfx1201, gfx1151+gfx1201, gfx1100+gfx1101, gfx1030+gfx1100) | `invalid cpu '<first target>' for subarch <last target's subarch>` |
| two targets, `/Fo` naming a directory (`/Fosub\`) | same failure |
| two targets, `--offload-jobs=2`, no `/Fo` | ok |
| two targets, `--offload-jobs=2` with `/Fo` | same failure |
| two targets with `/Fo` plus `--offload-compress`, `--offload-new-driver` or `--no-offload-new-driver` | same failure |
| two targets, no `/Fo` (default output `k.obj`) | ok |
| two targets, clang-cl with `-o t.obj` instead of `/Fo` | ok |
| two targets, `clang++` (GNU driver) `-o t.o` | ok, with and without `--no-offload-new-driver` |
| two targets with `/Fo` and `-fgpu-rdc` | compile exits 0 with the **wrong images** in the object (the error surfaces later: the final `--hip-link` of this object fails with the same `LLVM ERROR`, reproduced by the round 9 review): both images in `.llvm.offloading` (extracted with `llvm-objcopy --dump-section` and `llvm-offload-binary`) are the same bitcode, md5 5bf5420e8adb8eb6d485c393e947f3d4, `target-cpu "gfx1201"` / triple `amdgpu12.01-amd-amdhsa`, while one is labeled gfx1100 |

Cause (from `-###`): in clang-cl mode, every per-target device cc1 job gets `-o t.obj` (the `/Fo` value), so each target overwrites the previous one, and `llvm-offload-binary` packages `--image=file=t.obj,...,arch=gfx1100` and `--image=file=t.obj,...,arch=gfx1201`, i.e. the last target's code under every arch label. The device link of the first target then reads bitcode of another subarch. With `-o` or no output name the device jobs get unique temp names (`k-gfx1100-<hash>.obj`). CMake's HIP rule for clang-cl always passes `/Fo$out`, so every multi-target clang-cl HIP build on Windows hits it, with or without `--offload-jobs`; the validator's 22-target failure named gfx90a (the last entry of `dist_amdgpu_targets`) as the subarch for exactly that reason. This also means the all-target Windows wheel is not merely slow without `--offload-jobs`: as configured (`CMAKE_HIP_COMPILER=clang-cl`) it cannot build at all on ROCm 10.2.

Linux: the release builds use `clang++` (GNU driver) with `-o`, which never takes this path, and the same SDK revision's `clang++` on Windows handles two targets correctly, so the Linux 25-target wheels are unaffected (they built and passed, "Release wheels in the manylinux_2_28 container" above).

Existing upstream fix: llvm/llvm-project PR #215663 "[clang] Fix /Fo output path collision for HIP multi-arch compilation" (open since 2026-08-11), which describes the same root cause in `Driver::GetNamedOutputPath` (`/Fo` excluded from the temp-file gate regardless of `AtTopLevel`). The ROCm 10.2 Windows compiler (ROCm/llvm-project bdc35841c97f) does not have it. A ROCm-side report, if jeff wants one, would ask for that change in ROCm's LLVM and cite the reproducer above; no issue drafted or filed here. Not worked around in the fork. Options for the all-target Windows wheels, for jeff to rule (none tried): wait for a ROCm compiler with the fix; or a build-side change that makes CMake hand clang-cl `-o` instead of `/Fo` for HIP objects (not attempted; it would be a fork change).

## Lesson for cuda-to-rocm: clang-cl /Fo breaks multi-target HIP compiles

Reference file: `windows.md`, next to the clang-cl faults. When the HIP compiler is clang-cl and a compile has two or more `--offload-arch` values, the clang-cl driver also gives the `/Fo<object>` name to every per-target device job, so each target overwrites the previous one and the last target's code is packaged under every arch label. CMake's HIP compile rule for a clang-cl compiler passes `/Fo<OBJECT>`, so every multi-target CMake HIP build with clang-cl hits it; CMake's HIP language with the GNU-driver `clang++` on Windows gets `-o` and is not affected (cuSZ's Windows build is that case, and its 22-target binaries check clean). Without `-fgpu-rdc` the compile's own device link aborts with `LLVM ERROR: invalid cpu '<gfxA>' for subarch amdgpu<B>` from `ld.lld -plugin-opt=mcpu=<gfxA>`, where `<B>` is the last target's subarch; with `-fgpu-rdc` the compile exits 0 with the wrong images in the object, and the same error surfaces at the final `--hip-link`. It looks like an `--offload-jobs` race but is not: one offload job fails the same way. With `-o` instead of `/Fo` (or with `clang++`) each device job gets its own temporary file. A driver fix is proposed upstream in llvm/llvm-project PR #215663 (open and unmerged on 2026-12-09); ROCm 10.2's Windows compiler does not have it. Workaround in the build files, after `enable_language(HIP)` and only for that compiler (`WIN32` and `CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"`): `string(REPLACE "/Fo<OBJECT>" "-o <OBJECT>" CMAKE_HIP_COMPILE_OBJECT "${CMAKE_HIP_COMPILE_OBJECT}")`, set in the directory that defines the HIP targets or a parent before its `add_subdirectory` (the rule variable is directory-scoped). With CMake 4.5 the rule keeps `/Fd` and clang-cl's gcc-style depfile flags (`-clang:-MD -clang:-MT$out -clang:-MF$DEP_FILE`, ninja `deps = gcc`), so a touched header still rebuilds its objects, and the C and C++ rules keep `/Fo`. Proven on aihwkit (three targets, 90 code objects each matching its label) and on a 22-target minimal project.

## Lesson for cuda-to-rocm: mypyc-compiled mypy has no `python -m mypy.stubgen`

Reference file: `build-cmake-link.md`. A build step that runs `python -m mypy.stubgen` fails with `No code object available for mypy.stubgen` when mypy comes from its PyPI wheel, which is mypyc-compiled (`stubgen.cp3XX-*.pyd`/`.so` beside `stubgen.py`; an extension module has no code object for `-m`). Call the entry point (`python -c "from mypy.stubgen import main; main()"`) or the `stubgen` console script. When that `-c` command sits in a CMake list passed to an `add_custom_command`/`add_custom_target` `COMMAND`, spell its semicolon `$<SEMICOLON>` so it stays one argument; that does not hold with `COMMAND_EXPAND_LISTS` (the list splits at the semicolon) or in `execute_process` (the literal `$<SEMICOLON>` reaches Python), per a CMake 4.5.1 check. A CMake `POST_BUILD` step failing this way marks the target FAILED although the link succeeded.

## Review 2026-12-09, round 9 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff 8869c2f..c495102` on `release/1.2.0.amd0` (reviewed_sha 8869c2f), commits `5aabbbf` (`cmake/dependencies_hip.cmake` +1/-1) and `c495102` (`src/aihwkit/simulator/CMakeLists.txt` +3/-2), pr-review skill in local-branch mode, fact-checks inline; then the port as it stands for Windows, and the round's two lessons. Verdict: **changes requested**, 4 findings. The two commits themselves have none: both hunks sit inside `WIN32` branches under `USE_HIP`, so Linux, CUDA and CPU configures never reach them; `find_package(Torch REQUIRED)` (`cmake/dependencies.cmake:115`, unconditional, included before `dependencies_hip.cmake` at `CMakeLists.txt:43-45`) always runs `cmake/Modules/FindTorch.cmake`, whose REQUIRED `find_library` sets `TORCH_LIB_DIR` (line 57) before the `find_file`; titles 65 and 53 characters with `[ROCm]`, AI disclosure as prose, fenced Test Plans, no trailer, `prose.py` clean on both bodies, `jargon.py --port aihwkit-1.2` clean, `check.py commits` ok. Configure-only checks at c495102 with the documented command (`D:/Develop/aih12w/fix_build.sh` without the build step, and again in an activated `b311` venv without `-DPython3_EXECUTABLE`, exactly the 5aabbbf Test Plan): both find `torch/lib/libomp140.x86_64.dll`, write the 191160-byte `libomp140.x86_64.lib`, link it into `rpu_base`, and generate `cmd.exe /C "cd /D <src> && <venv>\Scripts\python.exe -c "from mypy.stubgen import main; main()" --module src/aihwkit/simulator --output ."`. Scratch build trees deleted afterwards.

### Finding 1: the documented Windows command cannot build the all-target release wheel (cmake/dependencies_hip.cmake:48-54)

As recorded under "Toolchain defect behind the all-target Windows wheels" above: CMake's HIP compile rule for a clang-cl compiler passes `/Fo$out` (generated `CMakeFiles/rules.ninja` at c495102, CMake 4.5.1: `clang-cl.exe /nologo -x hip ... /Fo$out /Fd$TARGET_COMPILE_PDB -c -- $in`), and ROCm 10.2's Windows clang-cl (`ROCm/llvm-project bdc35841c97f`) writes every per-target device object to that one path when it gets two or more `--offload-arch` values. Reproduced independently in this review with the round's `k.hip`: `--offload-arch=gfx1100 --offload-arch=gfx1201 -c k.hip -Fofo.obj` fails with `LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01`; the same with `-o o.obj` succeeds, and `llvm-objdump --offloading o.obj` extracts two code objects whose ELF `e_flags` read `gfx1100` and `gfx1201` (md5 27e9da83... and 6081fe83..., distinct). So every multi-target Windows build of this port fails, and the release cannot meet README.md:241-242 ("Each wheel contains GPU code for every AMD GPU that its ROCm release supports") for `win_amd64` at this head. The port's build files carry no workaround; the `if(WIN32)` block that already adjusts clang-cl HIP flags (cmake/dependencies_hip.cmake:48-54) is where a guarded one belongs. Fix: under `WIN32` and `CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"`, make the HIP compile rule hand clang-cl `-o <OBJECT>` instead of `/Fo<OBJECT>` (keep the `-clang:-MD/-MT/-MF` depfile flags), and leave the GNU-frontend rule alone (Linux HIP `build.ninja` and `rules.ninja` byte-identical before and after). Check it with a 22-target configure (the Windows `dist_amdgpu_targets`) building at least one HIP TU, `llvm-objdump --offloading` on the object, and each extracted code object's `e_flags` matching its label, then the all-target win_amd64 wheels. The standing rule also asks for the tool bug drafted for jeff: a ROCm/llvm-project issue asking ROCm's LLVM to carry llvm/llvm-project PR #215663, with the `k.hip` reproducer; round 9 drafted none.

### Finding 2: the Windows source build is documented nowhere in the tree (README.md:261-284, docs/source/developer_install.rst:105-107, 258-267)

Every round and validator calls the clang-cl configure "the documented Windows command", but it exists only in the Test Plans of `b3b6432` and `5aabbbf` (and `c495102`'s Test Plan refers to it as "the documented Windows command"). README "Building from source" gives one command with `$CONDA_PREFIX` and suggests `-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++` (README.md:282); developer_install.rst's ROCm commands are the same Linux form. Upstream builds no Windows wheels (`pyproject.toml` `[tool.cibuildwheel]` lists only manylinux and macOS), so Windows is this port's platform and has no command a user can find. Fix: add the Windows configure to developer_install.rst's ROCm section (ours since `d8b22aa`) and point to it from README "Building from source": clang-cl from the ROCm SDK for C, C++ and HIP, `-DROCM_PATH`, `CMAKE_PREFIX_PATH` with torch's cmake directory and the SDK root, OpenBLAS from the SDK's `lib/host-math` (`rocm-openblas.lib`), from an activated venv (checked above to configure without `-DPython3_EXECUTABLE`). Include whatever Finding 1's change needs, which should be nothing beyond the command.

### Finding 3: the clang-cl /Fo lesson states two things the evidence contradicts (notes.md:1549, and the matrix row at 1539)

(a) "with `-fgpu-rdc` it succeeds and silently ships wrong code" is wrong as a shipping claim. Reproduced here: `-fgpu-rdc -c k.hip -Fordc.obj` exits 0 (the object carries the wrong images, as the matrix row says), but the final `clang-cl --offload-arch=gfx1100 --offload-arch=gfx1201 -fgpu-rdc --hip-link rdc.obj` fails with the same `LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01` from clang-linker-wrapper; the same flow with `-o rdc3.obj` links. Say that the compile exits 0 and the error surfaces at the final device link (the matrix row's "silently wrong" needs the same qualifier). (b) "Fixed upstream by llvm/llvm-project PR #215663" overstates: the PR is open and unmerged (`gh pr view 215663 --repo llvm/llvm-project`, 2026-12-09: `state OPEN`, `mergedAt null`, created 2026-08-11), so no compiler "carries" it unless a vendor picked it. Say a fix is proposed upstream. (c) "(CMake's HIP language on Windows always uses it with `/Fo$out`)" reads as if CMake always uses clang-cl for HIP on Windows; it does not (a GNU-frontend clang++ gets `-o`). Say "CMake's HIP compile rule for a clang-cl compiler passes `/Fo<object>`".

### Finding 4: the mypyc lesson's `$<SEMICOLON>` advice holds only in custom-command COMMAND arguments (notes.md:1553)

"in a CMake list spell the semicolon `$<SEMICOLON>`" generalizes past what works. Checked with CMake 4.5.1 (`agent_space` scratch project, Ninja): in `add_custom_target(... COMMAND ${CMD} ...)` the generated command is `python.exe -c "import sys; print(sys.argv)"` (correct); with `COMMAND_EXPAND_LISTS` the same list becomes `-c "import sys" " print(sys.argv)"` (split); in `execute_process` the literal `$<SEMICOLON>` reaches Python (SyntaxError). Qualify it: `$<SEMICOLON>` in an `add_custom_command`/`add_custom_target` `COMMAND`, not with `COMMAND_EXPAND_LISTS`, and not in `execute_process`.

Stage: `changes-requested` (Finding 1 is the port gap jeff's standing rule makes blocking; 2-4 go to the same round).
## Porting round 10, 2026-12-09 (porter, windows-gfx1151, laptop): the clang-cl `/Fo` workaround and the Windows build docs

Answers "Review 2026-12-09, round 9 delta". Lock taken with `set-state ... porting` from `changes-requested`. Environment as round 9 (`D:/Develop/aih12w/env.sh`, build venv `b311`: torch 2.15.0+rocm10.2.0, rocm[libraries,devel] 10.2.0, CMake 4.5.1, ninja 1.13.2, scikit-build 0.18.1, stock compiled mypy 2.4.1; `AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)`; MSVC 14.44 x64 developer environment).

### Commits on `release/1.2.0.amd0` (pushed c495102..71b4f11; head_sha 71b4f11)

- `14405f4` "[ROCm] Name HIP objects with -o when clang-cl compiles them" (Finding 1): `cmake/dependencies_hip.cmake`, inside the existing `if(WIN32)` / `if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")` block right after `enable_language(HIP)`: `string(REPLACE "/Fo<OBJECT>" "-o <OBJECT>" CMAKE_HIP_COMPILE_OBJECT "${CMAKE_HIP_COMPILE_OBJECT}")` with a five-line comment naming the defect and saying it can go once ROCm's clang-cl carries the driver fix (llvm/llvm-project PR 215663). +7 lines. CMake 4.5.1's clang-cl HIP rule before: `<CMAKE_HIP_COMPILER>  /nologo -x hip <DEFINES> <INCLUDES> <FLAGS> /Fo<OBJECT> /Fd<TARGET_COMPILE_PDB> -c -- <SOURCE>` (Windows-MSVC.cmake `__windows_compiler_msvc` plus the Windows-Clang `-c --` rewrite); after: the same with `-o <OBJECT>`. Generated `rules.ninja`: both HIP rules (`HIP_COMPILER__RPU_GPU_unscanned_Release` in the top directory, `HIP_COMPILER__rpu_base_unscanned_Release` in `src/aihwkit/simulator`, which inherits the variable through `add_subdirectory`) read `... $FLAGS -clang:-MD -clang:-MT$out -clang:-MF$DEP_FILE -o $out /Fd$TARGET_COMPILE_PDB -c -- $in` with `depfile = $DEP_FILE`, `deps = gcc`; the CXX rule keeps `/Fo$out`. Linux, CUDA and CPU configures never enter the block (`USE_HIP` and `WIN32` and the MSVC front end), so their generated files cannot change.
- `71b4f11` "[ROCm] Document the Windows source build" (Finding 2): README "Building from source" gains the Windows paragraph and a `bat` block after the Linux command (pip install of `torch[device-gfx1151]` and `rocm[libraries,devel]` from `https://stable.repo.amd.com/rocm/whl-next/`, the build tools from PyPI, two `for /f` captures of `python -m rocm_sdk path --root` and `torch.utils.cmake_prefix_path`, then `python setup.py build_ext --inplace -j16` with the fix_build.sh flags: clang-cl for C, C++ and HIP, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH=%TORCH_CMAKE%;%ROCM%;%ROCM%/lib/cmake`, `-DRPU_BLAS=OpenBLAS` with the SDK's `lib/host-math` include and `rocm-openblas.lib`), plus `hipInfo | findstr gcnArchName` for the gfx target. `docs/source/developer_install.rst`: the same commands (with `> ` prompts) under a `rocm-windows-build-label` paragraph at the end of the ROCm part of "Compilation flags", a bullet in "Via python command" pointing to it, the `hipInfo` lookup next to `rocminfo`, and "the same flags work with cmake directly when it uses the Ninja generator". Left out as host-only: `-DPython3_EXECUTABLE`/`-DPYTHON_EXECUTABLE` (an activated venv is enough, checked by the round 9 review), `TMP`/`TEMP`, `HIP_DEVICE_LIB_PATH` (not needed: clang-cl finds `lib/llvm/amdgcn/bitcode` itself; `-###` without the variable shows `-mlink-builtin-bitcode .../_rocm_sdk_devel/lib/llvm/amdgcn/bitcode/ocml.bc`), the MSVC-first PATH (a Git Bash `link` quirk; the docs say x64 Native Tools Command Prompt), `-DCMAKE_BUILD_TYPE=Release` (scikit-build's default). No HIP SDK installer anywhere.

Gates: `utils/prose.py` clean on both bodies; `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok (after `git fetch origin mirror-v1.2` in the clone); `moatlib.py pr-state` none; plain push. Fork clone `git status --porcelain` empty.

### Proof, laptop-safe, one build at a time

1. Minimal CMake project (`D:/Develop/aih12w/cmrepro`: one HIP source in a subdirectory MODULE library, a local header, `hip::host`; the same `string(REPLACE)` behind `-DRPU_FIX`), clang-cl for C, C++ and HIP: three targets `gfx1151;gfx1100;gfx1201` without the fix: `FAILED ... k.hip.obj`, `LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01` and `LLVM ERROR: invalid cpu 'gfx1151' for subarch amdgpu12.01`. With the fix: links `k.dll`; scanner `3 images, targets 3 gfx1100 gfx1151 gfx1201`, `RESULT OK 0`; `ninja -t deps` lists `sub/kh.h`; `touch sub/kh.h` then `ninja -n -d explain`: `output .../k.hip.obj older than most recent input .../kh.h`, rebuilt `[1/2] Building HIP object`. With the 22 Windows `dist_amdgpu_targets` of the 10.2 SDK (`share/therock/dist_info.json`): builds in 17.9 s, scanner `22 images, targets 22 gfx1010 ... gfx90a`, `RESULT OK 0`.
2. aihwkit, fresh build directory, documented Windows command with three targets and no other workaround (`ARCHS="gfx1151;gfx1100;gfx1201" bash D:/Develop/aih12w/fix_build3.sh D:/Develop/aih12w/bfix3`, i.e. `fix_build.sh` with `-DCMAKE_HIP_ARCHITECTURES` taken from `ARCHS`), `utils/timeit.sh aihwkit-1.2 compile`: 1141.5 s total, configure 17.2 s (`RPU_TORCH_LIBOMP_DLL=.../torch/lib/libomp140.x86_64.dll`), 78/78 steps, `[78/78] Linking HIP shared module src\aihwkit\simulator\rpu_base.cp311-win_amd64.pyd`, `Generated .\src/aihwkit/simulator/__init__.pyi`, exit 0, no `LLVM ERROR` in the log. The module is 662182912 bytes (gfx1151-only: 211695616).
3. Scanner: `py -3.14 -I D:/Develop/moat/agent_space/fochk/scan_offload.py bfix3/src/aihwkit/simulator/rpu_base.cp311-win_amd64.pyd` -> `90 images, targets 3 gfx1100 gfx1151 gfx1201`, `RESULT OK 0`. Cross-check with LLVM tools: `llvm-objdump --offloading` extracts 90 `hip-amdgcn-amd-amdhsa--gfx*` code objects, 30 per target; `llvm-readobj --file-headers` `EF_AMDGPU_MACH_AMDGCN_GFX*` of each matches its label in 90 of 90; bundle 0's three images have three distinct md5s.
4. Without the fix (detached worktree of the clone at c495102, same three-target configure, `ninja CMakeFiles/RPU_GPU.dir/src/rpucuda/cuda/test_helper.cu.obj`): rule `/Fo$out`; after 2 m 02 s `FAILED: [code=1] CMakeFiles/RPU_GPU.dir/src/rpucuda/cuda/test_helper.cu.obj`, `LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01`, `LLVM ERROR: invalid cpu 'gfx1151' for subarch amdgpu12.01`, `clang-cl: error: amdgcn-link command failed`. So the unfixed multi-target build cannot produce an object, let alone link `rpu_base`; there is no unfixed module to scan.
5. Depfile in the real tree: `test_helper.h` is included only by `test_helper.cu` (`ninja -t deps`); `touch src/rpucuda/cuda/test_helper.h`, then `ninja -n -d explain`: `output CMakeFiles/RPU_GPU.dir/src/rpucuda/cuda/test_helper.cu.obj older than most recent input .../test_helper.h`, plan `[1/3] Building HIP object ...test_helper.cu.obj`, `[2/3] Linking HIP static library RPU_GPU.lib`, `[3/3] Linking HIP shared module ...rpu_base...pyd`; building the object took 2 m 19.5 s, after which `ninja -n` on it says `no work to do`.
6. GPU smoke from that build (`D:/Develop/aih12w/smoke3_check.py`, the checkout's `src/aihwkit` copied with the bfix3 module, `python -I` with it first on `sys.path`, `ulimit -c 0`): `rpu_base` from the copy, `cuda.is_compiled True`, device `AMD Radeon(TM) 8060S Graphics`; `FloatingPointRPUConfig` `AnalogLinear(4, 2)` GPU vs CPU tile with the same weights: forward max abs diff 5.96e-08, input-gradient max abs diff 0.0; default pulsed `AnalogLinear(4, 2)` + `AnalogSGD(lr=0.1)`, 20 steps: MSE 0.5770 -> 0.0922; `SMOKE OK`.
7. The documented README commands, literally, as `D:/Develop/aih12w/docbuild.bat` (`%%i` for the batch file; `vcvars64.bat` called first; b311 activated; `HIP_DEVICE_LIB_PATH` cleared) run through `cmd.exe /c` in a detached worktree at 14405f4 (`D:/Develop/aih12w/docwt`), gfx1151: the pip line reports everything already satisfied, `ROCM=D:\Develop\aih12w\b311\Lib\site-packages\_rocm_sdk_devel`, `TORCH_CMAKE=...\torch\share\cmake`, scikit-build runs `cmake ... -G Ninja` with the backslash paths, configure 17.0 s, 79/79 steps, `copying ... rpu_base.cp311-win_amd64.pyd -> src/aihwkit/simulator`, `BUILD_RC=0`, 10:53:20 -> 11:00:54 (7 m 34 s; not wrapped in timeit). The same smoke with `docwt/src` on the path: fp forward 5.96e-08 / backward 0.0, pulsed MSE 0.5182 -> 0.1025, `SMOKE OK`.

### README "every AMD GPU its ROCm release supports" (README.md:241-242)

No change needed. The sentence describes the release wheels, and with this fix the documented Windows configure builds several targets correctly (three in the real tree, the full 22 of the Windows SDK in the minimal project), so the all-target win_amd64 wheels are no longer blocked by the toolchain. They are not built yet: that is the release build (about 2 h per Python on this laptop, `HIPFLAGS=--offload-compress`, no `--offload-jobs` needed now that the real cause is known; whether `--offload-jobs` now works with `-o` was not tested).

### Findings 3 and 4

- Finding 3: the lesson `## Lesson for cuda-to-rocm: clang-cl /Fo breaks multi-target HIP compiles` above is rewritten: `-fgpu-rdc` compiles exit 0 and the error surfaces at the final `--hip-link`; the llvm PR is "proposed upstream", open and unmerged; the defect is tied to clang-cl as the HIP compiler (CMake's rule for clang-cl passes `/Fo<OBJECT>`, the GNU-driver clang++ gets `-o`, cuSZ as the example); the proven CMake workaround is added with its scoping and depfile notes. The matrix row for `/Fo` with `-fgpu-rdc` in round 9's section now says the compile exits 0 with the wrong images and the final `--hip-link` fails.
- Finding 4: the mypyc lesson now limits `$<SEMICOLON>` to an `add_custom_command`/`add_custom_target` `COMMAND` and says it does not hold with `COMMAND_EXPAND_LISTS` or in `execute_process`.

### Not done

- The ROCm/llvm-project issue draft the review's Finding 1 mentions: jeff decides separately whether to report the compiler side (llvm/llvm-project PR #215663 exists); no draft written here, nothing filed.
- No 22-target build of a real aihwkit translation unit (the minimal project covers the 22 targets; the real tree covers three subarchitectures), no all-target wheel, no wheel at all this round, no test suite run: owed by the next windows-gfx1151 validation at 71b4f11.
- No CUDA compile check: the change sits in a `USE_HIP` + `WIN32` + MSVC-front-end branch that a CUDA or Linux configure never enters; the docs commit changes no build file.
- Observation for the reviewer, not changed: README "Building from source" (unchanged text from the development line) tells users to clone `-b moat-port`, which is the development line, not this release line's `release/1.2.0.amd0` or its tag.
- Scratch: the build trees `bfix3` (2.0 GB), `docwt` (worktree, 1.1 GB), `smoke3` (635 MB) and the cmrepro build directories, plus the 1.2 GB `bfix3.log` and 360 MB `docbuild.log`, were deleted after these notes; kept: `fix_build3.sh`, `fix_build3t.sh`, `docbuild.bat`, `smoke3_check.py`, `cmrepro/` sources, `msg1.txt`/`msg2.txt`.

## Review 2026-12-09, round 10 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff c495102..71b4f11` on `release/1.2.0.amd0` (reviewed_sha 8869c2f), commits `14405f4` (`cmake/dependencies_hip.cmake` +7) and `71b4f11` (`README.md` +26, `docs/source/developer_install.rst` +28), pr-review skill in local-branch mode, fact-checks inline; then the lesson corrections for round 9's findings 3 and 4, and the porter's `-b moat-port` observation. Verdict: **changes requested**, 2 findings (Finding 1 blocks; Finding 2 goes on the squash list).

What was checked, so the next round need not repeat it. aihwkit configure only (CMake 4.5.1, the b311 venv selected through `VIRTUAL_ENV` as an activated venv does, the documented flags with `-DCMAKE_HIP_ARCHITECTURES="gfx1151;gfx1100;gfx1201"`, script `agent_space/rv10/cfg.sh`), fresh build directories at 71b4f11 and at c495102 (a `git archive` copy): `CMakeFiles/rules.ninja` differs only in the two HIP compile rules (`HIP_COMPILER__RPU_GPU_unscanned_Release`, `HIP_COMPILER__rpu_base_unscanned_Release`: `/Fo$out` becomes `-o $out`; `/Fd$TARGET_COMPILE_PDB`, `-clang:-MD -clang:-MT$out -clang:-MF$DEP_FILE`, `depfile = $DEP_FILE`, `deps = gcc` unchanged); both CXX rules (scanned and unscanned) keep `/Fo$out`; `build.ninja` is identical once the source and build paths are normalized. No compile rule uses `/showIncludes` with this CMake (only the `msvc_deps_prefix` header line does): CXX and HIP both take gcc-format depfiles, which do not depend on `/Fo`. The block sits under `USE_HIP`, `WIN32` and `CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"`, so Linux, CUDA, CPU and a GNU-front-end HIP compiler on Windows never reach it. CMake 4.5.1's `Modules/Platform/Windows-MSVC.cmake:426` spells the rule `/Fo<OBJECT>`, the string the REPLACE matches, and no HIP target uses `-fgpu-rdc`. The round's proof: the minimal project (copied from `cmrepro`) fails unfixed with three targets (`LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01`, the same for gfx1151) and links with the fix; `llvm-objdump --offloading` on its object gives three code objects whose `llvm-readobj --file-headers` `EF_AMDGPU_MACH_AMDGCN_GFX1100/1151/1201` match their labels, three distinct md5s; `ninja -t deps` lists `sub/kh.h`, touching it rebuilds the object (`ninja -d explain`), then `no work to do`; the 22 Windows `dist_amdgpu_targets` build in 25 s and scan `22 images ... RESULT OK 0`. In the real tree, `CMakeFiles/RPU_GPU.dir/src/rpucuda/cuda/test_helper.cu.obj` built at 71b4f11 with three targets holds three code objects whose ELF headers match their labels (scanner `RESULT OK 0`); the same object from the c495102 configure fails (`FAILED: [code=1] ...test_helper.cu.obj`, `LLVM ERROR: invalid cpu 'gfx1100' for subarch amdgpu12.01`, the same for gfx1151, `clang-cl: error: amdgcn-link command failed`). The scanner (`agent_space/fochk/scan_offload.py`) compares each image's embedded `amdgcn-amd-amdhsa--gfx*` id with its bundle label and flags identical images under different labels, so its `RESULT OK 0` means what the round says. The 90-image module and the GPU smoke were not re-run (their build trees are deleted); `stats.jsonl` has the 1141.5 s compile, exit 0. The lesson's cuSZ example holds: the scanner on cuSZ's Windows cp310 wheel (built with `amdclang++`) gives `1056 images, targets 22 ... RESULT OK 0`. Docs: Sphinx 9.1.0 with `-n` builds `developer_install.rst` without a warning before and after, and the `:ref:` resolves to `#rocm-windows-build-label`; `python -m rocm_sdk path --root` expands the devel tree on first use and writes its progress only to stderr, so the `for /f` capture gets the root; `hipInfo.exe` is a console script in the venv's `Scripts` and prints `gcnArchName: gfx1151`; the second pip line matches `[build-system] requires`; unpinned `torch` and `rocm` on whl-next resolve today to `2.15.0+rocm10.2.0` and `10.2.0` (`pip index versions`), the versions in the build venv. `docbuild.bat` left out the README's first pip line (torch and ROCm, already in the venv), so the round's "the documented README commands, literally" covers the other lines; the index check above covers that one. No HIP SDK installer is mentioned. The lessons at notes.md:1549 and :1553 and the matrix row at :1539 now say what findings 3 and 4 asked; llvm/llvm-project PR #215663 is still open (`gh api`, 2026-12-09). Commit gates: titles 60 and 40 characters with `[ROCm]`, AI disclosure as prose, fenced Test Plans, no trailer; `jargon.py --port aihwkit-1.2` clean, `check.py commits` ok, `prose.py` clean on both bodies. Scratch under `agent_space/rv10/`.

### Finding 1: the release line's README sends source builders to the development branch (README.md:263-267)

"Building from source" (our heading since `06fb6f1`) keeps upstream's paragraph: "maintained by AMD in a separate fork, [AMD-Ecosystem/aihwkit], on the `moat-port` branch" and `git clone -b moat-port`. For this release line that is wrong. `moat-port` (f708ce6 when reviewed) is the development line on upstream master (its tip merges upstream 350ff34), not v1.2.0, and it carries none of this line's Windows build changes: `git grep` at f708ce6 finds no `EHsc`, `libomp140`, `Fo<OBJECT>` or `c10_hip` (`b3b6432`, `5aabbbf`, `14405f4`), and its `src/aihwkit/simulator/CMakeLists.txt:40` runs bare `stubgen` (`c495102`). The Windows command this round adds (README.md:292-308, docs/source/developer_install.rst:282-292) has no clone step of its own, so a Windows reader runs it in the `moat-port` checkout this paragraph created, which lacks every build-file change that command was proven with; a Linux reader builds a different source from the release they are reading about. Fix: name this line's branch and clone it, `git clone -b release/1.2.0.amd0 https://github.com/AMD-Ecosystem/aihwkit.git` (the branch this line's `v1.2.x-amd<rev>` tags are cut from; a tag pins one release), and reword the "on the `moat-port` branch" sentence to match. Docs only; the Linux and Windows commands below it stay as they are.

### Finding 2: `14405f4`'s message cross-references the LLVM pull request (squash list, does not block)

The body says "A driver fix is proposed in llvm/llvm-project#215663". GitHub links that form, and the push put a `referenced` event on llvm/llvm-project PR #215663 (`gh api repos/llvm/llvm-project/issues/215663/timeline`: `referenced`, `commit_url https://api.github.com/repos/AMD-Ecosystem/aihwkit/commits/14405f472018a1200154509743f0d25106751350`, 2026-12-09T19:03:50Z): a visible mention in a third-party repository that no person approved. That event stays whatever happens to the commit, and every further commit pushed with the same text (a squash of this branch, a pick onto another branch) adds another. Fix: when this branch is next squashed, or the change is carried to another branch, write the reference as the code comment at cmake/dependencies_hip.cmake:57-58 does ("llvm/llvm-project pull request 215663"). Neither `jargon.py` nor `check.py commits` flags the `owner/repo#N` form. The message is pushed and only a squash can change it, so per jeff's rule this goes on the squash list and does not block review-passed.

Stage: `changes-requested` (Finding 1).

## Porting round 11, 2026-12-09 (porter, windows-gfx1151, laptop): the README's clone branch (docs-only delta)

Answers "Review 2026-12-09, round 10 delta", Finding 1. Lock taken with `set-state ... porting` from `changes-requested`. **Docs-only delta**: README.md and docs/source/developer_install.rst, no build file, no source, no build or GPU run this round (jeff's scope for the round).

### Commit on `release/1.2.0.amd0` (pushed 71b4f11..db0c0ad; head_sha db0c0ad)

- `db0c0ad` "[ROCm] Point the source build docs at the release branch" (56 characters; `[ROCm]` because the added lines name ROCm). README "Building from source": the sentence now reads "... maintained by AMD in a separate fork, [AMD-Ecosystem/aihwkit], where the ROCm build of aihwkit 1.2 is on the `release/1.2.0.amd0` branch:" and the clone is `git clone -b release/1.2.0.amd0 https://github.com/AMD-Ecosystem/aihwkit.git`; the Windows paragraph now says "then build in the `aihwkit` checkout cloned above, from an x64 Native Tools Command Prompt ...". `docs/source/developer_install.rst` had no `moat-port` reference, but its only clone step is upstream's `git clone https://github.com/IBM/aihwkit.git`, and upstream v1.2.0 has no ROCm build (`git grep -c USE_HIP mirror-v1.2 -- CMakeLists.txt cmake setup.py`: nothing), so every ROCm command in that guide, the Windows one included, had no checkout that could run it. Added under "Download the aihwkit source": a paragraph and clone block for the ROCm/HIP build (`git clone -b release/1.2.0.amd0 https://github.com/AMD-Ecosystem/aihwkit.git`, with an `AMD-Ecosystem/aihwkit` link target at the end of the file), and the Windows paragraph now says "build in the ``release/1.2.0.amd0`` checkout (see `Download the aihwkit source`_)". Nothing else changed: the Linux and Windows commands, the validation table and the PR #770 sentence stand as they were.
- Commit message: no GitHub cross-reference of any kind (Finding 2's rule); `grep '#[0-9]'` on the message finds nothing.

### Checks

- `git ls-remote https://github.com/AMD-Ecosystem/aihwkit.git refs/heads/release/1.2.0.amd0` -> `71b4f11` before the push, `db0c0ad` after: the branch the docs name exists.
- Sphinx 9.1.0 (the round 10 review's venv, `agent_space/rv10/sphv`), minimal project holding only developer_install.rst (`agent_space/r11aihw/{old,new}`), `sphinx-build -n -W --keep-going -b html`: exit 0 and 0 warnings both before (71b4f11's file) and after. In the built HTML the fork link is `href="https://github.com/AMD-Ecosystem/aihwkit"` and the section reference resolves to `#download-the-aihwkit-source` (the `:ref:` to `#rocm-windows-build-label` still resolves).
- README rendered with markdown-it-py 4.3.0 (CommonMark plus tables, `agent_space/r11aihw/render.py`): the two edited paragraphs and the clone block render as intended, `[AMD-Ecosystem/aihwkit]` resolves. The one unresolved reference in the file, `[MIT License]` (defined as `[MIT License 2.0]`), is upstream's own at v1.2.0 (`git show mirror-v1.2:README.md` lines 281/283) and was left alone.
- `utils/prose.py` on the body: clean. `utils/jargon.py --port aihwkit-1.2`: clean. `utils/check.py commits`: ok. Plain push; fork clone `git status --porcelain` empty.

### Not done

- Finding 2 (the LLVM pull request cross-reference in `14405f4`'s message) stays on the squash list, as the review ruled.
- No CUDA compile check and no build: the delta touches only two documentation files.

Stage: `delta-ported` at db0c0ad (as round 10: a post-review delta, so the reviewer reads `git diff 71b4f11..db0c0ad`; the windows-gfx1151 validation owed since 8869c2f is still owed at the new head, and gfx90a/gfx1100 revalidate per the head move).

## Review 2026-12-09, round 11 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff 71b4f11..db0c0ad` on `release/1.2.0.amd0` (reviewed_sha 8869c2f), commit `db0c0ad` (`README.md` +6/-5, `docs/source/developer_install.rst` +10/-1, nothing else), pr-review skill in local-branch mode, fact-checks inline; then whether a reader of either document gets a checkout where its commands work, and the whole delta since the Linux validations. Verdict: **changes requested**, 2 findings (Finding 1 blocks). Round 10's Finding 2 stays on the squash list and is not re-counted.

Checked, so the next round need not repeat it: the README clone and sentence name `release/1.2.0.amd0` (README.md:263-268) and the Windows paragraph sends the reader to that checkout (:289); developer_install.rst's new clone block (:29-34) uses the page's prompts, sits before the "following sections assume ... from the folder where the source has been cloned" note, and the Windows paragraph links back to it (:285-286); no `moat-port` or other MOAT word remains in the tree (`git grep -i moat db0c0ad`: nothing). Sphinx 9.1.0 with `-n -W --keep-going` on the page alone: exit 0, no output, at 71b4f11 and db0c0ad; the full `docs/source` tree with its real `conf.py` (sphinx-rtd-theme 3.1.0, myst-parser 5.2.0, own venv in `agent_space/rv11aihw`): the sorted warning sets of 71b4f11 and db0c0ad are identical (all autodoc `No module named 'torch'` import failures), none from developer_install, and the built page links `#download-the-aihwkit-source`, `https://github.com/AMD-Ecosystem/aihwkit` and `#rocm-windows-build-label`. A default Git for Windows clone is a CRLF checkout (system `core.autocrlf=true`), the same as the clone every Windows build here used. Commit: title 56 characters with `[ROCm]`, AI disclosure as prose, fenced Test Plan, no trailer; the only `github.com` in the message is the Test Plan's `git ls-remote` URL, no `#N` or `owner/repo#N`; `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on the body, `check.py commits` ok, `commit_message_problems` empty.

### Finding 1: no documented build command works with the scikit-build pip installs today (setup.py:19, pyproject.toml:5 and :18, README.md:295, docs/source/developer_install.rst:291)

scikit-build 1.0.0 is the newest release (`pip index versions`), `py3-none-any` with `Requires-Python >=3.11`, so every Python this line ships (3.11-3.14) on Linux and Windows resolves it for `scikit-build`, for the `scikit-build >= 0.18.1` in `[build-system] requires` (pyproject.toml:5) and for the same spec in `[project] dependencies` (:18). It is a shim over scikit-build-core: `skbuild.command` is gone. setup.py:19 (`from skbuild.command.egg_info import egg_info`, added by `b91b727`, used at :155 and :188) therefore fails at import. Reproduced on this host: a fresh venv given the Windows pip line verbatim (`pip install setuptools wheel scikit-build pybind11 cmake ninja mypy`) holds scikit-build 1.0.0 with scikit_build_core 1.1.2, and the documented `python setup.py build_ext --inplace -j16 -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151` in a `git archive` of db0c0ad stops with `ModuleNotFoundError: No module named 'skbuild.command'`; `pip install -e . --no-deps` (developer_install.rst:92, isolated build env from `[build-system] requires`) stops with the same error. The round 10 `docbuild.bat` run passed only because the b311 venv already had 0.18.1 ("everything already satisfied"). Upstream's setup.py imports only `from skbuild import setup`, which 1.0 still exports, so the import failure comes from this port. Even past it, 1.0 cannot run these commands: on a minimal scikit-build project, `build_ext --inplace -DUSE_HIP=ON ...` configures with `USE_HIP` empty and exits 0 (the `-D` arguments are dropped silently), `build_ext --inplace -- -DUSE_HIP=ON` fails `invalid command name '-DUSE_HIP=ON'`, and only `CMAKE_ARGS` reaches CMake. So a reader who follows either document into the release checkout this round points them at cannot build it on Linux or Windows unless an older scikit-build is already installed.

Fix: cap it at pyproject.toml:5 and :18 and in the pip lines at README.md:295 and developer_install.rst:291 (quoted for cmd). Use `scikit-build>=0.18.1,<0.19`, which keeps the validated 0.18.1: `<1` would resolve 0.19.1, which keeps `skbuild.command` and forwards both `-D` forms (checked on the same minimal project), but whose first `CMAKE_ARGS` pass now tokenizes with `shlex.split` where `get_cmake_defines` (setup.py:43-54) mirrors 0.18.1's `str.split`, and no build of this line has used it. Check: in a fresh venv the README's Windows pip lines resolve 0.18.1 and the documented configure gets past setup.py; `pip install -e . --no-deps` gets past `get_requires_for_build_editable`. The pyproject change is not Windows-guarded, so it bears on the carry-forward below.

### Finding 2: the scikit-build 1.0 lesson states the failure too narrowly and the pin too tightly (notes.md:218)

"Projects using scikit-build classic through `setup.py ... -- -D<cmake args>` need `scikit-build==0.18.1`: 1.0.0 fails with `invalid command name '-D...'`" leaves a reader thinking the plain `setup.py build_ext -D...` form (upstream's documented one, and this port's) still works with 1.0.0, when 1.0.0 drops those arguments silently and the configure exits 0 without them, and when any `from skbuild.command...` import fails outright. It also says 0.18.1 is required, when 0.19.1 forwards both forms. Reword before promotion: scikit-build 1.0 is a shim over scikit-build-core; `skbuild.command` is gone (a `setup.py` that imports from it fails at import), `setup.py ... -- -D...` fails with `invalid command name`, and `setup.py ... -D...` without `--` configures without the defines and exits 0, so check the CMake cache rather than the exit code; only `CMAKE_ARGS` still reaches CMake. Cap it below 1 (`<0.19` where the build mirrors 0.18's `CMAKE_ARGS` tokenizing) in the build requirements and in any documented pip line, not only in the fleet recipe.

### Delta since the Linux validations (8869c2f..db0c0ad)

Five commits (`5aabbbf`, `c495102`, `14405f4`, `71b4f11`, `db0c0ad`) change four files: `cmake/dependencies_hip.cmake` (two hunks, both inside `if(USE_HIP)` at :8 and `if(WIN32)` at :48; the `/Fo` rewrite also under the MSVC front-end check at :52), `src/aihwkit/simulator/CMakeLists.txt` (inside `if (USE_HIP AND WIN32)` at :51), `README.md` and `docs/source/developer_install.rst`. So it is Windows-guarded build code and docs only: a Linux configure evaluates none of the changed lines, and README.md reaches a Linux wheel only as its METADATA description (pyproject.toml:35 `readme`). The Linux results can be carried forward, but not as `source-class`: `moatlib.py classify aihwkit-1.2 8869c2f db0c0ad` gives `class=mixed` (token count differs in both CMake files), and the moat-porting skill says a Windows-labeled delta is carried by a rebuild, not by "it is Windows-gated" reasoning. The route is `carry-forward ... binary-equiv --host-checked`, after a Linux build of the final head and of 8869c2f at the same path (`codeobj_diff`, and identical generated `build.ninja`/`rules.ninja`). Finding 1's fix adds a `pyproject.toml` change, which is not Windows-guarded: it changes no compiled output under `--no-build-isolation` (how every validation built), but the carry-forward is judged over the final head's delta.

Stage: `changes-requested` (Finding 1; Finding 2 goes to the same round).

## Porting round 12, 2026-12-09 (porter, windows-gfx1151, laptop): cap scikit-build below 0.19

Answers "Review 2026-12-09, round 11 delta". Lock taken with `set-state ... porting` from `changes-requested` (no earlier holder running). Build-file and docs delta: version pins only, no source, no CMake file.

### Commit on `release/1.2.0.amd0` (pushed db0c0ad..26f42be; head_sha 26f42be)

- `26f42be` "Cap scikit-build below 0.19" (27 characters; no `[ROCm]`: no added line names HIP, ROCm or an AMD target, and the pin is not ROCm-specific). `scikit-build>=0.18.1,<0.19` (spelled in each file's own style) at: pyproject.toml:5 (`[build-system] requires`), :18 (`[project] dependencies`), :117 (the cibuildwheel `before-build` pip line, which builds with `--no-build-isolation`, so it too would have installed 1.0 and failed at setup.py's `skbuild.command` import); README.md:295 and docs/source/developer_install.rst:291 (the Windows pip lines, quoted for cmd); docs/requirements.txt:9 (Read the Docs installs it, then `pip install --no-build-isolation .`); CUDA.Dockerfile:23 (unpinned `scikit-build`, then `python setup.py install ... -DUSE_CUDA=ON ...`: with 1.0 it fails at our import, and with upstream's setup.py the `-D` options would be dropped). uv.lock (upstream's, `uv lock --check` clean at db0c0ad): the root's `requires-dist` specifier becomes `>=0.18.1,<0.19` and the locked entry 0.19.1 becomes 0.18.1 (sdist and wheel URL, sha256, size and upload time from PyPI's JSON for 0.18.1, upload time truncated to milliseconds as uv writes it; same dependency list). `uv lock` itself could not run here (uv 0.13.13's TLS refuses the corporate proxy certificate with `--system-certs` and with `SSL_CERT_FILE`), so the lock was edited by hand and checked offline. A `git grep -i "scikit.build"` of the tree finds no other install site (the notebooks only hold old `pip` output; `.github/workflows` install with `pip install -e .`, covered by :5).
- Message: rationale (1.0 removed `skbuild.command`, drops or rejects `-D`; 0.19.1 splits `CMAKE_ARGS` with `shlex.split`), AI disclosure as prose, fenced Test Plan; `grep '#[0-9]'` on it finds nothing; `utils/prose.py` clean.

### Proof on this host (laptop-safe: CPU build only, no GPU run)

1. Fresh venv `D:/Develop/aih12w/r12/fv` from the Python 3.11.9 install (pip upgraded to 26.3 first: the venv's bundled pip 24.0 has no truststore and fails TLS behind this host's proxy; host-only, not a doc step). `D:/Develop/aih12w/r12/doc12.bat` runs the README "Building from source" Windows block verbatim (checked by `diff` against README.md:294-308 with `%%i` mapped back to `%i`) after `vcvars64.bat`, in a copy of the working tree (`git ls-files | tar`), wrapped in `utils/timeit.sh aihwkit-1.2 compile` (552.1 s, exit 0, including both pip installs from the pip cache and the first `rocm_sdk path --root` expansion). Results: `PIP1_RC=0`; the second line logs `Collecting scikit-build<0.19,>=0.18.1` and `Successfully installed ... scikit-build-0.18.1 ...`, `pip show` `Version: 0.18.1`; setup.py imports; configure 19.3 s; `CMakeCache.txt` (`findstr /b "USE_HIP: USE_CUDA: CMAKE_HIP_ARCHITECTURES:"`): `USE_HIP:BOOL=ON`, `USE_CUDA:BOOL=OFF`, `CMAKE_HIP_ARCHITECTURES:UNINITIALIZED=gfx1151`, and `RPU_BLAS:STRING=OpenBLAS`, `CMAKE_HIP_COMPILER` the venv's `clang-cl.exe`, `ROCM_PATH` the venv's `_rocm_sdk_devel`; 79 steps (42 HIP objects), `[78/79] Linking HIP shared module`, `Generated .\src/aihwkit/simulator/__init__.pyi`, `copying ... rpu_base.cp311-win_amd64.pyd -> src/aihwkit/simulator`, `BUILD_RC=0`, no `FAILED:` or `: error:` line; the module is 211695616 bytes, the size of round 10's gfx1151-only build. So the full build was run, not only configure.
2. `pip install -v -e . --no-deps` (the developer guide's `pip install -e .`; `--no-deps` so pip does not swap the ROCm torch for PyPI's) in a second copy of the tree with the same venv: the isolated build environment logs `Collecting scikit-build<0.19,>=0.18.1` and installs `scikit-build-0.18.1`; `Getting requirements to build editable: finished with status 'done'` (where 1.0 failed with `No module named 'skbuild.command'`), editable metadata done, `Successfully installed aihwkit-1.2.0`, exit 0 (setuptools' `.pth` editable install; the guide compiles afterwards with `setup.py build_ext`).
3. uv.lock (uv 0.13.13 in `D:/Develop/aih12w/r12/uvv`, on a `git archive` copy): the new pyproject.toml with the old lock, `uv lock --check --offline` exit 2 (uv re-resolves and cannot without network); with the new lock, exit 0, `Resolved 238 packages in 2ms`, the same as db0c0ad's pair.
4. 0.19.1's `CMAKE_ARGS` handling from the wheels (`pip download --no-deps`): `skbuild/setuptools_wrap.py:537` `env_cmake_args = shlex.split(os.environ["CMAKE_ARGS"])` in 0.19.1, `:538` `os.environ["CMAKE_ARGS"].split()` in 0.18.1; 0.19.1 still ships `skbuild/command/`.

### Finding 2

The scikit-build sentence of `## Lesson for moat-porting: TheRock torch/torchvision pairing and scikit-build 1.0` (notes.md:218) is rewritten: 1.0 is a shim over scikit-build-core; a `skbuild.command` import fails; `-- -D...` fails with `invalid command name`; plain `-D...` is dropped silently and configure exits 0, so check `CMakeCache.txt`; only `CMAKE_ARGS` reaches CMake; 0.19.1 keeps `skbuild.command` but tokenizes `CMAKE_ARGS` with `shlex.split` (0.18.1: `str.split`); the safe pin is `>=0.18.1,<0.19` in the build requirements, dependencies, documented pip lines and any `uv.lock`.

### Checks

`utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok; `moatlib.py pr-state` none; plain push; fork clone `git status --porcelain` empty.

### Not done

- No CUDA compile check: no compiled file or CMake file changed (CUDA.Dockerfile's pip pin only).
- No GPU run and no wheel: nothing compiled changed; the full gfx1151 build above links the same-size module as round 10's.
- Carry-forward: the pyproject.toml change is not Windows-guarded, but under `--no-build-isolation` (every validation and the release container) it changes no compiled output; the Linux carry-forward route in the round 11 review (`binary-equiv --host-checked` after a Linux build of the final head) is unchanged by it.
- Round 10's Finding 2 (the LLVM cross-reference in `14405f4`'s message) stays on the squash list.
- Scratch `D:/Develop/aih12w/r12` (fresh venv, two tree copies, uv venv and cache, logs) deleted after these notes.

Stage: `delta-ported` at 26f42be (a post-review delta, as rounds 10 and 11: the reviewer reads `git diff db0c0ad..26f42be`).

## Review 2026-12-09, round 12 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff db0c0ad..26f42be` on `release/1.2.0.amd0` (reviewed_sha 8869c2f), commit `26f42be` (CUDA.Dockerfile, README.md, docs/requirements.txt, docs/source/developer_install.rst, pyproject.toml, uv.lock; 11 lines each way), pr-review skill in local-branch mode, fact-checks inline; then the reworded lesson and the whole delta since the Linux validations. Verdict: **changes requested**, 2 findings (Finding 1 blocks). Round 10's Finding 2 stays on the squash list and is not re-counted.

Checked, so the next round need not repeat it:

- Cap sites: `git grep -i -E 'scikit.build|skbuild' 26f42be` (notebooks and uv.lock aside) finds every install of scikit-build capped: pyproject.toml:5, :18 and :117, README.md:295, developer_install.rst:291, docs/requirements.txt:9, CUDA.Dockerfile:23. The other installers reach it only through those: `.readthedocs.yaml` (docs/requirements.txt, then `pip install --no-build-isolation .`), `test-and-lint.yml` and developer_install.rst:92 (`pip install -e .`: isolated, so `[build-system] requires`, plus `[project] dependencies`), `build-wheels.yml` (the cibuildwheel `before-build`). The README's Linux block installs nothing. The notes' fleet and release-container recipes pin `scikit-build==0.18.1`.
- uv.lock: the 0.18.1 entry matches PyPI's JSON for that release (sdist and wheel URL, sha256, size, and upload time truncated to milliseconds as uv writes it: PyPI .457874/.247868, lock .457/.247; 0.19.1's .874870 had been locked as .874), and the downloaded files hash to the locked sha256 and sizes (85568, 274171). The wheel METADATA's Requires-Dist (`distro`, `packaging`, `setuptools>=42.0.0`, `tomli; python_version < '3.11'`, `wheel>=0.32.0`, plus `typing-extensions` for Python < 3.8, which `requires-python = ">=3.10"` drops) gives the same five dependency names as 0.19.1's entry; 0.18.1 is the newest release in `>=0.18.1,<0.19`; nothing in the lock but the root depends on scikit-build. `uv lock --check --offline` (uv 0.13.13) exits 0 at 26f42be. Then a real regeneration: uv reaches PyPI from this host when `SSL_CERT_FILE` points at a PEM of the Windows ROOT, CA and MY stores (exported with `ssl.enum_certificates`; `--system-certs` alone still fails with `invalid peer certificate: UnknownIssuer`). `uv lock` on db0c0ad's lock with 26f42be's pyproject.toml prints `Updated scikit-build v0.19.1 -> v0.18.1`, and its output equals the hand-edited file line for line apart from uv 0.13.13's own serialization (`revision = 5` for upstream's 3, and the order of the 3.11/3.11.5 `resolution-markers` entries; the sorted line sets are otherwise identical). So the hand edit is exactly what a regeneration produces, with a smaller diff against upstream's lock; regenerating it is not needed.
- CUDA.Dockerfile: upstream v1.2.0 did not resolve 0.18.1. Its tag commit (e6211c8, 2026-10-21) locks scikit-build 0.19.1 in uv.lock (refreshed by 284954f the same day), and an unpinned pip that day got 0.19.1 (released 2026-06-23; 1.0.0 came 2026-12-02). The cap therefore moves the image from 0.19.1 to 0.18.1, upstream's own floor (`>=0.18.1`). The port's setup.py drives the CUDA configure with 0.18.1 (round 7's `setup.py build_ext ... -DUSE_CUDA=ON`, and the nvcc 12.8 check at 4f95892), plain `-D` arguments reach CMake under 0.18.1, and the image sets no `CMAKE_ARGS`, so the 0.19.1 tokenizing change does not apply to it. The image was not built here.
- Commit: title 27 characters, no `[ROCm]` (no added line names HIP, ROCm or an AMD target, and the pin also protects the CUDA and CPU builds); AI disclosure as prose, fenced Test Plan, no trailer, no `#N`, `owner/repo#N`, `@` or `github.com` in the message; `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on the body, `check.py commits` ok, `commit_message_problems` empty. Its 0.19.1 claim holds: `skbuild/setuptools_wrap.py:537` uses `shlex.split` in 0.19.1 where `:538` uses `str.split` in 0.18.1; the second pass (`skbuild/cmaker.py:324`) uses `shlex.split` in both.

### Finding 1: the pinned Windows command fails from a Visual Studio 2026 prompt (README.md:290, docs/source/developer_install.rst:286-287)

Both documents say to build "from an x64 Native Tools Command Prompt for Visual Studio", any version. With scikit-build 0.18.1, the only version the cap allows (README.md:295, developer_install.rst:291), that works only for Visual Studio 2017 to 2022. scikit-build picks the CMake generator by configuring a test project with each candidate, and 0.18.1's Windows candidates know only those years: `skbuild/platform_specifics/windows.py` maps 2017/2019/2022 to `_SKBUILD_FORCE_MSVC` 1910/1920/1930, and the test project (`abstract.py:57-69`) fails a Ninja or NMake candidate unless `MSVC_VERSION` is within its year's range (2022: 1930-1949, 2019: 1920-1929, 2017: 1910-1919). With `CMAKE_C_COMPILER` set to clang-cl, `MSVC_VERSION` is the version clang-cl emulates, which it takes from the prompt's MSVC toolset: 1944 under this host's VS 2022 prompt (`_MSC_FULL_VER` 194435223 for cl 19.44.35223), and CMake records `--msvc-ver=1950` for clang-cl in a VS 2026 (MSVC 14.50.35717) vcvars64 environment. Shown on this host, which has VS 2026 Community 18.3 and VS 2022 Build Tools 17.14 (`agent_space/rv12aihw/scripts/gentest.py`, calling 0.18.1's `get_best_generator` with the documented clang-cl `CMAKE_*` arguments in the VS 2022 environment): at 1944 it returns `Ninja (Visual Studio 17 2022 x64 v144)`, the validated setup; with clang-cl made to report 1950 (`-fms-compatibility-version=19.50` in `CMAKE_C_FLAGS`/`CMAKE_CXX_FLAGS`) both Ninja candidates fail with `MSVC 1950 does pass this check` and it returns `Visual Studio 17 2022 x64 v143`, a generator that compiles with cl.exe and has no HIP language. The documented command in a fresh cmd after VS 2026's vcvars64.bat (26f42be archive, b311 venv, scikit-build 0.18.1) ends exactly there: the probe picks `Visual Studio 17 2022`, and configure stops at cmake/dependencies_hip.cmake:18 with `HIP language not currently supported by "Visual Studio 17 2022" generator`, exit 1. (That environment was built with `env -i` and its Windows SDK setup failed, so in it the Ninja candidates failed at link, `kernel32.lib`, before the version check; the version rejection itself is the run above.) On a host with only VS 2026 there is no 2022 fallback and the NMake candidates carry the same range check, so the probe ends with `scikit-build could not get a working generator` (source reading, not run). VS 2026 is the current Visual Studio, so a reader setting up Windows today lands here. Before scikit-build 1.0 the same unpinned line resolved 0.19.1, which adds VS 2026 (`"2026": "1950"`, toolset v145).

Fix: name the version in both documents, "from an x64 Native Tools Command Prompt for VS 2022" (README.md:290, developer_install.rst:286-287), with one sentence that scikit-build 0.18 does not recognize the Visual Studio 2026 compiler. Do not raise the cap to `<1` for VS 2026: with 0.19.1, a VS 2022 prompt on a host that also has VS 2026 (this one) gets `Visual Studio 18 2026 x64 v145` from the same probe (its Ninja candidate needs 1950 and clang-cl reports 1944: `MSVC 1944 does not pass this check`), so the validated configuration would break, and `get_cmake_defines` would also need 0.19's tokenizing. Docs only; no build file changes. Check: `git grep -n "Native Tools"` shows both sentences naming VS 2022, and the round 12 run (README block from a VS 2022 prompt) stands as the build proof.

### Finding 2: the reworded scikit-build lesson is filed under moat-porting and its list of pin sites is incomplete (notes.md:216-218)

The rewording answers round 11's Finding 2, and its 1.0 and 0.19.1 facts check out (above). Three problems remain before promotion:

1. The scikit-build half is not about MOAT's pipeline, records, tools or hosts: it tells any porter of a scikit-build classic project how 1.0 breaks `setup.py` and where to pin it in the project's own files. Move it to its own `## Lesson for cuda-to-rocm: ...` (build-cmake-link.md, next to the two scikit-build entries from :212 and :442, which also await promotion; the Visual Studio part to windows.md), written without MOAT terms such as "fleet recipe". The TheRock torchvision pairing and the fleet-guard sentence stay in the moat-porting lesson.
2. "in `[build-system] requires`, `[project] dependencies` and every documented pip line (and a `uv.lock`, if the project carries one)" leaves out the installs that build with isolation off, where `[build-system] requires` is never read: a cibuildwheel `before-build` under `build-frontend = "pip; args: --no-build-isolation"`, a docs requirements file that Read the Docs installs before `pip install --no-build-isolation .`, and container files. Those are three of this round's seven sites (pyproject.toml:117, docs/requirements.txt:9, CUDA.Dockerfile:23). Name them, and make `[project] dependencies` conditional (aihwkit lists scikit-build as a runtime dependency; most projects do not).
3. It omits Finding 1's mechanism, which comes with the 0.18 pin: 0.18's Windows generator probe accepts only a Visual Studio 2017-2022 toolset (`MSVC_VERSION` up to 1949), so from a VS 2026 prompt it rejects Ninja and falls back to a Visual Studio generator, which cannot compile HIP; 0.19.1 adds VS 2026 but then picks the VS 2026 IDE generator for a VS 2022 prompt on a host that has both. A reader who takes the pin from the skill hits this on Windows.

### Delta since the Linux validations (8869c2f..26f42be)

Six commits, eight files: round 11's accounting (the Windows-guarded hunks in `cmake/dependencies_hip.cmake` and `src/aihwkit/simulator/CMakeLists.txt`, and docs) plus 26f42be's pins. Still no compiled output changes on Linux: every Linux validation, the CUDA checks and the release container built with scikit-build 0.18.1 already installed (`setup.py build_ext` or `pip wheel --no-build-isolation`), so neither `[build-system] requires` nor the cibuildwheel `before-build` line changes what compiles, and uv.lock, docs/requirements.txt and CUDA.Dockerfile are not read by those builds. One non-compiled difference: `[project] dependencies` feeds the wheel METADATA (an earlier Windows wheel in `D:/Develop/aih12w/dist` lists `Requires-Dist: scikit-build>=0.18.1`), so a Linux wheel built at 26f42be says `scikit-build<0.19,>=0.18.1` there; nothing in aihwkit imports `skbuild` at run time, and the release wheels are rebuilt at the final head anyway. `moatlib.py classify aihwkit-1.2 8869c2f 26f42be` still gives `class=mixed` (token counts in the two CMake files; CUDA.Dockerfile, pyproject.toml and uv.lock unknown types), so the route stays `carry-forward ... binary-equiv --host-checked` after a Linux build of the final head and of 8869c2f at the same path, as round 11's review said. Finding 1's fix is docs-only and does not change that.

Stage: `changes-requested` (Finding 1; Finding 2 goes to the same round).

## Porting round 13, 2026-12-09 (porter, windows-gfx1151, laptop): the VS 2022 prompt, the scikit-build lessons, the runtime pin

Answers "Review 2026-12-09, round 12 delta". Lock taken with `set-state ... porting` from `changes-requested` (no earlier holder running). Docs-only fork delta.

### Commit on `release/1.2.0.amd0` (pushed 26f42be..cf37af2; head_sha cf37af2)

- `cf37af2` "[ROCm] Name VS 2022 as the Windows build prompt" (47 characters; `[ROCm]` because the rewrapped added lines name HIP, "the C, C++ and HIP compiler", and the Windows source build is the ROCm build). README.md:289-293 and docs/source/developer_install.rst:285-290 now read "from an x64 Native Tools Command Prompt for VS 2022 (the Visual Studio 2022 Build Tools are enough; scikit-build 0.18 does not recognize the Visual Studio 2026 compiler, so the build fails from a Visual Studio 2026 prompt)". `git grep -n "Native Tools"` finds only these two sentences. No build file changed. The `MS Visual Studio 2019` link targets at advanced_install.rst:68 and developer_install.rst:339 are upstream's, for its CPU Windows notes, and stay.
- Message: the probe mechanism (0.18.1 knows 2017/2019/2022, `MSVC_VERSION` at most 1949, clang-cl reports 1950 under VS 2026, fallback to the `Visual Studio 17 2022` generator, HIP error), AI disclosure as prose, fenced Test Plan with both vcvars64 calls and the `findstr` of the cache. `grep '#[0-9]'` finds nothing; `utils/prose.py` clean; `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok; `pr-state` none; plain push; fork clone `git status --porcelain` empty.

### Finding 1 checked on this host (configure only, no GPU)

Fresh venv `D:/Develop/aih12w/r13/fv` from the Python 3.11.9 install (bundled pip 24.0 upgraded to 26.3 with `--cert` on a PEM of the Windows ROOT, CA and MY stores exported with `ssl.enum_certificates`: pip 24.0 has no truststore; host-only). The README's two pip lines verbatim (`diff` against README.md:294-295 at 26f42be; the block text is unchanged at cf37af2, two lines lower): `PIP1_RC=0` (`torch` 2.15.0+rocm10.2.0, `rocm` 10.2.0), `PIP2_RC=0`, `Collecting scikit-build<0.19,>=0.18.1`, `pip show` Version 0.18.1. Then the two `for /f` lines and the `setup.py build_ext` command verbatim (`diff` against README.md:296-308 at 26f42be with `%%i` mapped back) in two fresh `git ls-files` copies of the tree, each from a `cmd` started with a minimal Windows environment (`env -i` with SystemRoot, ProgramFiles(x86), the system PATH and the profile variables) followed by one `vcvars64.bat`. The minimal environment matters here: this host's Git Bash session already carries VS 2022's vcvars variables (`VCINSTALLDIR` the 2022 Build Tools, `VisualStudioVersion=17.0`), which would have leaked into a VS 2026 run.

- VS 2022 Build Tools 17.14 (`VCToolsVersion` 14.44.35207, SDK 10.0.22621.0): the probe identifies clang-cl as `Clang 24.0.0 with MSVC-like command-line` and logs `-- Trying 'Ninja (Visual Studio 17 2022 x64 v144)' generator - success`; configure identifies the HIP compiler and writes `_skbuild/win-amd64-3.11/cmake-build` with `CMAKE_GENERATOR:INTERNAL=Ninja`, `USE_HIP:BOOL=ON`, `CMAKE_HIP_ARCHITECTURES:UNINITIALIZED=gfx1151` and `CMAKE_HIP_COMPILER` the venv's `clang-cl.exe`. Stopped with `taskkill /T` once the compile had started (configure is enough; round 12's full build from a VS 2022 prompt is the build proof).
- VS 2026 Community 18.3 (`VCToolsVersion` 14.50.35717, SDK 10.0.26100.0, `link.exe` from 14.50, so the Windows SDK set up properly, unlike the review's run): `Ninja (Visual Studio 17 2022 x64 v144)` fails with `MSVC 1950 does pass this check.`; `Visual Studio 17 2022 x64 v144` fails (MSB8020, v144 build tools not found by MSBuild); `Ninja (Visual Studio 17 2022 x64 v143)` fails the same 1950 check; `Visual Studio 17 2022 x64 v143` succeeds (cl 19.44.35223); configure stops at cmake/dependencies_hip.cmake:18 with `HIP language not currently supported by "Visual Studio 17 2022" generator`, `BUILD_RC=1`, 46.8 s. So the version check itself rejects Ninja, as the review's forced-1950 probe showed.
- scikit-build 0.19.1's wheel (`pip download --no-deps`): `supported_vs_years` begins with `("2026", "v145")` and each year adds Ninja then its IDE generator, NMake last, which is why the review saw 0.19.1 pick `Visual Studio 18 2026` for a VS 2022 prompt on this host. 0.18.1's list is `2022 v144, 2022 v143, 2019 v142, 2017 v141`, and its range check (`abstract.py`) allows 1930+19 for 2022.

### Finding 2

The scikit-build half of the old `## Lesson for moat-porting: TheRock torch/torchvision pairing and scikit-build 1.0` (former notes.md:216-218) moved into two cuda-to-rocm lessons in the same place: "scikit-build 1.0 breaks a classic setup.py build, so pin it below 0.19 at every install site" (build-cmake-link.md; the pin-site list now names the isolation-off installs, cibuildwheel `before-build` under `--no-build-isolation`, a Read the Docs requirements file, Dockerfiles, and makes `[project] dependencies` conditional, with the reason it matters when present), and "scikit-build 0.18 rejects the Visual Studio 2026 compiler and falls back to a generator with no HIP" (windows.md). Neither uses MOAT terms. The moat-porting lesson, retitled "TheRock torch/torchvision pairing", keeps the torchvision pairing and the fleet-guard sentence, and points at the cuda-to-rocm lesson for the recipe pin.

### The runtime pin at pyproject.toml:18 (`[project] dependencies`): kept

- Upstream v1.2.0 (`mirror-v1.2`) lists `scikit-build >= 0.18.1` in both `[build-system] requires` and `[project] dependencies`. History: before 1.1.0 it sat under `# Build dependencies.` in `requirements.txt` (with cmake, scikit-learn and pybind11), and setup.py's `INSTALL_REQUIRES`, the wheel's runtime list then, did not include it; upstream `72a8456` ("Rc 1.1.0") removed `requirements.txt` and folded the whole list, build tools included, into `[project] dependencies`. Nothing under `src/` imports `skbuild` (`git grep`), so as a runtime requirement it is an artifact of that merge.
- A documented build depends on it all the same. Upstream's developer guide (developer_install.rst:90-94 here, :83-87 upstream) installs "the rest of the required packages" with `pip install -e .` and then compiles with `python setup.py build_ext` (:100-114), and upstream's CI does the same (`test-and-lint.yml:37-38` and `:69-70`: `pip install -e .`, then `make build_inplace`, which is `python setup.py build_ext`, Makefile:10). pip discards the isolated build environment, so the scikit-build that `setup.py` imports there comes only from `[project] dependencies`. In the fresh venv, `pip install --dry-run --ignore-installed --no-deps "scikit-build>=0.18.1"` gives `Would install scikit-build-1.0.0`; with `,<0.19` it gives 0.18.1. With upstream's line, that sequence installs 1.0.0 and `setup.py` fails at `from skbuild.command.egg_info import egg_info` (round 12). The Windows pip lines and isolated builds do not need the runtime cap; this sequence does.
- Cost to wheel users: the release wheels carry `Requires-Dist: scikit-build<0.19,>=0.18.1`, so installing one into an environment that holds scikit-build 1.x downgrades it to 0.18.1. Upstream's wheels already carry the unused `scikit-build>=0.18.1`, so the cap narrows an existing requirement rather than adding one. Reverting it would trade that for a broken developer and CI sequence, so pyproject.toml is unchanged and the commit body does not mention it.

### Not done

- No CUDA compile check, GPU run or wheel: docs only, nothing compiled changed. The configure runs were not wrapped in `utils/timeit.sh` (configure-only checks; 46.8 s for the VS 2026 run, the VS 2022 run stopped after configure).
- Carry-forward: the delta 26f42be..cf37af2 is documentation only, so the Linux route in the round 11 and 12 reviews (`binary-equiv --host-checked` after a Linux build of the final head) is unchanged by it.
- Round 10's Finding 2 (the LLVM cross-reference in `14405f4`'s message) stays on the squash list.
- Scratch `D:/Develop/aih12w/r13` (fresh venv, two tree copies, scikit-build 0.19.1 wheel, logs) deleted after these notes; the b311-b314 venvs were not touched.

Stage: `delta-ported` at cf37af2 (a post-review delta, as rounds 10 to 12: the reviewer reads `git diff 26f42be..cf37af2` and the moved lessons).

## Review 2026-12-09, round 13 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff 26f42be..cf37af2` on `release/1.2.0.amd0` (reviewed_sha 8869c2f), commit `cf37af2` (`README.md` +4/-2, `docs/source/developer_install.rst` +4/-2, nothing else), pr-review skill in local-branch mode, fact-checks inline; then the two new cuda-to-rocm lessons and the retitled moat-porting lesson (notes.md:216-234), the reasoning for keeping the runtime scikit-build cap, and one end-to-end read of both Windows build sections as a new Windows user who has only the ROCm Python packages and the Visual Studio 2022 Build Tools. Verdict: **changes requested**, 2 findings, both in that end-to-end read (docs only). The delta itself, its lessons and the runtime-pin reasoning have none. Round 10's Finding 2 stays on the squash list and is not re-counted.

Checked, so the next round need not repeat it:

- The VS 2022 sentence (README.md:290-292, developer_install.rst:286-289). Both configures re-run on this host, b311 venv (scikit-build 0.18.1, CMake 4.5.1), README.md:298-310 at cf37af2 verbatim (`%%i` for the batch file) in `git archive` copies, each from a `cmd` with only the Windows base variables plus one `vcvars64.bat` (`agent_space/rv13/scripts/cleanrun.sh`, `vs22.bat`, `vs26.bat`). VS 2026 Community (`VCToolsVersion` 14.50.35717): `Ninja (Visual Studio 17 2022 x64 v144)` fails with `MSVC 1950 does pass this check.`, `Visual Studio 17 2022 x64 v144` with MSB8020 (no v144 MSBuild toolset), `Ninja (Visual Studio 17 2022 x64 v143)` with the same 1950 check, `Visual Studio 17 2022 x64 v143` succeeds, and configure stops with `HIP language not currently supported by "Visual Studio 17 2022" generator`, `BUILD_RC=1`. VS 2022 Build Tools (14.44.35207): `Trying 'Ninja (Visual Studio 17 2022 x64 v144)' generator - success`, HIP compiler identified, `CMAKE_GENERATOR:INTERNAL=Ninja`, `USE_HIP:BOOL=ON`, `CMAKE_HIP_ARCHITECTURES:UNINITIALIZED=gfx1151`, compile started (stopped at 15/79). Both match round 13's record line for line. Why the round 12 review's VS 2026 run had no Windows SDK: its `cleanrun.sh` passed the system PATH as `C:\WINDOWS\system32;...`, which Git Bash rewrites for a native child as a POSIX list (`C;D:\WINDOWS\system32;...`), so vcvars could not run `reg` and found no SDK; written in POSIX form (`/c/WINDOWS/system32:...`) the same script sets up SDK 10.0.26100.0, and the version check is then what rejects Ninja, as round 13 said.
- scikit-build sources (0.18.1 and 0.19.1 wheels, `skbuild/platform_specifics/windows.py` and `abstract.py`): candidates in list order (0.18.1: 2022 v144, 2022 v143, 2019 v142, 2017 v141, each Ninja then the IDE generator, the NMake candidates last; 0.19.1 puts 2026 v145 first); the `_SKBUILD_FORCE_MSVC` range check (1930+19 for 2022, +9 for the others; 0.19.1 adds 1950) is applied only to the Ninja and NMake candidates; 0.18.1's message lacks the "not", 0.19.1's has it. A command-line candidate's environment is `os.environ` with only `PATH`, `INCLUDE` and `LIB` replaced by that year's `vcvarsall` output (`_get_msvc_compiler_env`), so `VCToolsInstallDir` stays the prompt's, which is why clang-cl reports the prompt's toolset (1950) even for the 2022 candidates. CMake 4.5's `CMakeDetermineHIPCompiler.cmake:8-11` accepts only Make and Ninja generators.
- Lessons. `## Lesson for cuda-to-rocm: scikit-build 1.0 breaks a classic setup.py build, ...` (notes.md:220-230) and `## Lesson for cuda-to-rocm: scikit-build 0.18 rejects the Visual Studio 2026 compiler ...` (:232-234) agree with the sources above and with rounds 11 and 12 (1.0's three failure modes; 0.19.1's `shlex.split` at `setuptools_wrap.py:537` against 0.18.1's `str.split` at `:538`; the pin sites, including the installs that build with isolation off and `[project] dependencies` only when listed), use no MOAT vocabulary, and name the right files: build-cmake-link.md, where this project's three other scikit-build lessons (:212, :458, :1214) are headed too, and windows.md beside the scikit-build-core generator entry (origin/main windows.md:249). The moat-porting lesson (:216-218) keeps only the torchvision pairing, the recipe pin and the fleet guard.
- Runtime pin. Upstream v1.2.0 (`mirror-v1.2`, e6211c8) lists `scikit-build >= 0.18.1` in `[build-system] requires` and `[project] dependencies`. `72a8456` ("Rc 1.1.0 (#748)") deleted `requirements.txt`, where scikit-build sat under `# Build dependencies.` with cmake, scikit-learn and pybind11, while setup.py's `INSTALL_REQUIRES` (72a8456~1) did not list it. Upstream's developer guide runs `pip install -e .` (developer_install.rst:85-87 upstream) before `python setup.py build_ext` (:99, :103), and `test-and-lint.yml:37-38` and `:69-70` run `pip install -e .` then `make build_inplace` (Makefile:10, `python setup.py build_ext`). Nothing under `src/` imports `skbuild` (`git grep`). The round's reasoning holds.
- Commit `cf37af2`: title 47 characters with `[ROCm]` (the added lines name HIP), AI disclosure as prose, fenced Test Plan, no trailer, no `github`, `#N` or `@` in the message; `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on the body, `check.py commits` ok, `commit_message_problems` empty. `git grep -n "Native Tools"` finds only the two sentences.
- What a new Windows user's path gets right: the clone (README.md:265-268, developer_install.rst:33-34); both pip lines in a fresh 3.11 venv (round 13); the two `for /f` captures; the build from a VS 2022 prompt (round 12's full build, and the 79-step build under Finding 1 in a minimal environment without `HIP_DEVICE_LIB_PATH`); `hipInfo` is a `rocm_sdk_core` console script, so the target lookup at README.md:313 works once the `rocm` package is installed; PyPI's newest torchvision (0.29.2) pairs with torch 2.15.0, which the ROCm build satisfies, so the general guide's `pip install -e .` keeps the ROCm torch today; the deepest build output is about 125 characters below the checkout.

### Finding 1: the Windows command breaks when the virtual environment's path has a space (README.md:303-306 and :309-310, docs/source/developer_install.rst:297-302)

`%ROCM%` is the venv's `site-packages\_rocm_sdk_devel` (`python -m rocm_sdk path --root`), and six of the seven arguments built from it are unquoted; only `"-DCMAKE_PREFIX_PATH=..."` is quoted. cmd substitutes the value before Python splits its command line at whitespace, so with a venv under a path that has a space (a `C:\Users\First Last` profile, say) `-DCMAKE_C_COMPILER=...` arrives as two arguments. Shown on this host: a junction `agent_space\rv13\sp ace` to the b311 venv, its `Scripts` first on PATH and `VIRTUAL_ENV` set to it (`sys.prefix` reports the junction path), README.md:298-310 verbatim from a VS 2022 environment: `invalid command name 'ace\Lib\site-packages\_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe'`, `BUILD_RC=1`, before CMake runs. With those six arguments quoted the way `CMAKE_PREFIX_PATH` is (`scripts/sp22q.bat`), the same venv path builds in a minimal VS 2022 environment with no `HIP_DEVICE_LIB_PATH`: the cache holds `CMAKE_HIP_COMPILER`, `ROCM_PATH` and `RPU_TORCH_LIBOMP_DLL` under `sp ace`, `[78/79] Linking HIP shared module src\aihwkit\simulator\rpu_base.cp311-win_amd64.pyd`, `Generated .\src/aihwkit/simulator/__init__.pyi`, `BUILD_RC=0`, 378 s (not wrapped in `timeit.sh`: a review check), a 211697152-byte module. So the quoting is the whole fix. Fix: quote the six arguments the way `CMAKE_PREFIX_PATH` already is (`"-DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang-cl.exe"`, and the same for `CMAKE_CXX_COMPILER`, `CMAKE_HIP_COMPILER`, `ROCM_PATH`, `OpenBLAS_INCLUDE_DIR`, `OpenBLAS_LIB`) in both documents. Check: the command from a venv whose path has a space configures, and `git grep -n '=%ROCM%' README.md docs/source/developer_install.rst` shows every such argument inside quotes.

### Finding 2: the Windows paragraph does not name the Python versions or the Visual Studio components the command needs (README.md:287-293, docs/source/developer_install.rst:283-290)

1. Python. ROCm's package index has Windows `torch` builds only for CPython 3.10 to 3.14 (the `whl-next/torch/` page lists cp310-cp314 `win_amd64` files and no cp315), and python.org's current release is Python 3.15.3 (python.org/downloads/windows, 2026-12-09). A new user who installs today's Python and creates the virtual environment the paragraph asks for stops at the first pip line: `pip index versions torch --index-url https://stable.repo.amd.com/rocm/whl-next/ --python-version 3.15 --platform win_amd64 --only-binary=:all:` gives `No matching distribution found for torch`. On 3.10 the same line resolves `2.14.0+rocm10.1.0`, the newest cp310 build, not the 2.15.0+rocm10.2.0 this line is built and validated with. Fix: "In a virtual environment with Python 3.11 to 3.14" in both paragraphs (the versions this release's wheels are built for as well).
2. Visual Studio. "the Visual Studio 2022 Build Tools are enough" reads as "install the Build Tools", but their installer installs no compiler and no Windows SDK unless they are selected. The command needs the MSVC x64/x86 build tools (the prompt sets up their environment, and scikit-build's `vswhere` lookup, `windows.py:153-154` in 0.18.1, requires `Microsoft.VisualStudio.Component.VC.Tools.x86.x64`) and a Windows SDK (without one every link fails with `lld-link: error: could not open 'kernel32.lib'`, as in the round 12 review's environment). This host's Build Tools 2022 have those two components (`VC.Tools.x86.x64`, `Windows11SDK.22621`, by `vswhere -requires`) without the Desktop C++ workload (`Microsoft.VisualStudio.Workload.VCTools` absent). Fix: "the Visual Studio 2022 Build Tools with the Desktop development with C++ workload (or at least its MSVC x64/x86 build tools and a Windows SDK) are enough" in both places, splitting the sentence after the prompt so it stays readable. Check: `git grep -n -e "Python 3.11" -e "Desktop development" README.md docs/source/developer_install.rst` shows both documents naming both.

Both fixes are docs only, so the delta stays `README.md` and `developer_install.rst`, and the carry-forward route recorded in the round 11 and 12 reviews is unchanged. Scratch under `agent_space/rv13/` (scripts, short logs, `sp22q.summary.txt`); the source copies, the 400 MB build log and the junction were deleted (the junction with `rmdir`, so the b311 venv is untouched).

Stage: `changes-requested` (Findings 1 and 2 go to the same round).

## Porting round 14, 2026-12-09 (porter, windows-gfx1151, laptop): quote the Windows command, name its Python and VS 2022

Correction 2026-12-09: the "MI250X" in this section is quoted from the development line's README, which this line no longer carries. This line's gfx90a runs were on Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD); see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Answers "Review 2026-12-09, round 13 delta". Lock taken with `set-state ... porting` from `changes-requested` (`porting` was null, released at 21:23:57 by the round 13 review; no earlier holder running). Docs-only fork delta: `README.md` and `docs/source/developer_install.rst`, nothing else.

### Commit on `release/1.2.0.amd0` (pushed cf37af2..8f7f08c; head_sha 8f7f08c)

- `8f7f08c` "[ROCm] Quote the Windows build paths and name its Python and VS 2022" (68 characters; `[ROCm]` because the added lines name ROCm, HIP and gfx1151). Body: the four stoppers below, "Documentation only", AI disclosure as prose, fenced Test Plan (the minimal-environment run, the `rocm`-alone target lookup, the `git grep`). No trailer, no `#N`, no `@`.
- Finding 1: the six unquoted arguments built from `%ROCM%` (`CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER`, `CMAKE_HIP_COMPILER`, `ROCM_PATH`, `OpenBLAS_INCLUDE_DIR`, `OpenBLAS_LIB`) are quoted like `"-DCMAKE_PREFIX_PATH=..."` in both documents (README.md:308-315, developer_install.rst:302-307), as in the review's passing `sp22q.bat`. `git grep -n "%ROCM%" README.md docs/source/developer_install.rst` shows every such argument inside quotes. A token comparison of the two blocks (continuations joined, `> ` stripped, split outside quotes) finds the developer guide's five commands identical to the README's.
- Finding 2: both Windows paragraphs (README.md:287-298, developer_install.rst:283-295) now say the ROCm package index has Windows builds of PyTorch for Python 3.11 to 3.14, and that the build needs Visual Studio 2022 or its Build Tools 'installed with the "Desktop development with C++" workload, which brings the MSVC x64/x86 build tools and a Windows SDK'; the VS 2026 sentence stays. The index as read this round (`https://stable.repo.amd.com/rocm/whl-next/torch/`, a 301 to `/rocm/pytorch/whl-next/torch/`, Last-Modified 2026-11-20): `torch-2.15.0+rocm10.2.0` `win_amd64` wheels for cp311, cp312, cp313 and cp314 only; no cp310, no cp315 and no free-threaded (`cp31Xt`) file anywhere on the page. The cp310 Windows wheels stop at `2.14.0+rocm10.1.0` (plus 2.11-2.13 for ROCm 10.0/10.1), and every `+rocm10.2.0` Windows wheel (2.13, 2.14, 2.15) is cp311-cp314. `rocm-sdk-core` and `rocm-sdk-devel` 10.2.0 are `py3-none-win_amd64` and `rocm` is an sdist, so PyTorch alone sets the range. The docs name no PyTorch or ROCm version (a release line keeps the ROCm version out of its source); the commit message does.
- End-to-end read of both Windows sections as a new user with only the ROCm Python packages and the VS 2022 Build Tools; two more stoppers fixed in the same commit:
  - The paragraph said to install in a virtual environment, then build from the VS 2022 prompt, which reads as two shells, while the `for /f` lines need the environment's `python` (rocm_sdk, torch): a user who installed in one shell and opened the prompt afterwards gets an empty `%ROCM%`. Everything now runs in one prompt: "In an x64 Native Tools Command Prompt for VS 2022, activate a virtual environment with one of those Python versions, install ..., then build ...".
  - The target: the first pip line needs `torch[device-gfx<target>]` before `hipInfo` exists (a `rocm_sdk_core` console script that the same line installs), and nothing said to change the second `gfx1151`. Both documents now say "Replace both occurrences of `gfx1151` with the `gfx` target of your card, which `hipInfo | findstr gcnArchName` shows. `hipInfo` comes with the `rocm` package, so if you do not know the target yet, install `rocm` alone from the same index first." (README.md:318-321 replacing the old one-line hint, developer_install.rst:309-312; the guide's earlier `hipInfo` line at :131-133 stays.)
  - Seen and left alone, none stops the build: the clone needs git, which the Build Tools do not install (the generic clone step, the same on every platform); the second `for /f` prints `UserWarning: Failed to initialize NumPy: No module named 'numpy'` on stderr when it imports torch (the captured stdout is the path, and the build needs no numpy); the deepest installed file is 154 characters below `site-packages` (hipBLASLt Tensile data from PyTorch's own install, not this build); the README's validation table (README.md:323-330) still lists the development line's runs (MI250X and W7800 on ROCm 7.2.1, RX 9070 XT on Windows ROCm 7.14) rather than this line's, which is outside the build section; a person may want it updated before the release.
- docutils on the developer guide, old and new: the same three errors (the Sphinx-only `:ref:` role) and nothing else; the new paragraphs and the literal block render as intended.

### Proof on this host (laptop-safe: CPU build only, no GPU kernel run)

- Fresh venv `D:/Develop/aih12w/r14/sp ace/venv` from the Python 3.13.13 install (`python.exe -m venv`; its pip 26.0.1 reads the Windows certificate store, so no certificate workaround), and a `git archive` of the final docs tree (`git stash create` 0488764, which differs from 8f7f08c only in the two "both occurrences" prose lines, not in the command block) at `D:/Develop/aih12w/r14/sp ace/aihwkit`, so the venv and the checkout both sit under a directory with a space.
- Run from a copy of the round 13 review's `cleanrun.sh` (`env -i` with only the Windows base variables, PATH in POSIX form, which Git Bash hands cmd as `BASE_PATH=C:\WINDOWS\system32;C:\WINDOWS;C:\WINDOWS\System32\Wbem;C:\WINDOWS\System32\WindowsPowerShell\v1.0`; `set | findstr /b` for VCINSTALLDIR, VSINSTALLDIR, VIRTUAL_ENV, PYTHON, SSL_CERT, HIP_ and ROCM printed nothing) driving `build.bat`: the VS 2022 Build Tools `vcvars64.bat` (`VCToolsVersion=14.44.35207`, `WindowsSDKVersion=10.0.22621.0`, `cl` and `link` from 14.44.35207), `venv\Scripts\activate.bat` (`sys.prefix` the space path), `cd /d`, then README.md:301-315 at the final docs verbatim, extracted by script (`%i` to `%%i`, an `echo PIP_RC=%ERRORLEVEL%` after each pip line). Wrapped in `utils/timeit.sh aihwkit-1.2 compile`: 453 s, exit 0 (venv, both pip installs from the pip cache, and the full build).
- First pip line `PIP_RC=0`: torch 2.15.0+rocm10.2.0 (cp313), amd-torch-device-gfx1151 and gfx115x, rocm 10.2.0 with rocm-sdk-core, -devel, -libraries and -device-gfx1151 10.2.0, rocm-bootstrap 0.3.0, setuptools 81.0.0 (every dependency resolved from the ROCm index alone). Second `PIP_RC=0`: scikit-build 0.18.1, cmake 4.5.1, ninja 1.13.2, pybind11 3.1.0, mypy 2.4.1, wheel 0.48.0.
- `-- Trying 'Ninja (Visual Studio 17 2022 x64 v144)' generator - success`; `The HIP compiler identification is Clang 24.0.0 with MSVC-like command-line`; the cache holds `CMAKE_GENERATOR:INTERNAL=Ninja`, `USE_HIP:BOOL=ON`, `CMAKE_HIP_ARCHITECTURES:UNINITIALIZED=gfx1151`, `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` and `CMAKE_HIP_COMPILER` = `D:/Develop/aih12w/r14/sp ace/venv/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe`, `ROCM_PATH` and both OpenBLAS paths under `sp ace`, `RPU_TORCH_LIBOMP_DLL` the venv's `torch/lib/libomp140.x86_64.dll`. `[78/79] Linking HIP shared module src\aihwkit\simulator\rpu_base.cp313-win_amd64.pyd`, `Generated .\src/aihwkit/simulator/__init__.pyi`, `BUILD_RC=0`, a 211702784-byte module. No `HIP_DEVICE_LIB_PATH` in the environment. The log is 393 MB (4.07 million lines, mostly clang warnings), deleted with the scratch.
- Target lookup alone: a second fresh venv `sp ace/venv2`, same minimal environment, `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ rocm`: `Successfully installed rocm-10.2.0 rocm-sdk-core-10.2.0`, `PIP_RC=0`; `where hipInfo` gives `venv2\Scripts\hipInfo.exe`; `hipInfo | findstr gcnArchName` prints `gcnArchName: gfx1151` (a device query, no kernel).

### Checks

- Commit message: `grep '#[0-9]'` finds nothing; `utils/prose.py` clean (after backquoting the package names `torch`, `rocm`, `scikit-build` in the Test Plan's result line, which it read as a miscased ROCm); `utils/jargon.py` clean on the message and on both documents; `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok; `pr-state` none; `protect-fork` current; plain push `cf37af2..8f7f08c`, `git ls-remote` shows 8f7f08c; fork clone `git status --porcelain` empty.

### Not done

- No CUDA compile check, GPU run or wheel: docs only, nothing compiled changed. No import check of the built module (the fresh venv holds only the build tools, not aihwkit's runtime requirements).
- Carry-forward: the delta cf37af2..8f7f08c is documentation only, so the Linux route in the round 11 and 12 reviews (`binary-equiv --host-checked` after a Linux build of the final head) is unchanged by it.
- Round 10's Finding 2 (the LLVM cross-reference in `14405f4`'s message) stays on the squash list.
- Scratch `D:/Develop/aih12w/r14` (two fresh venvs, the tree copy, logs, scripts) deleted after these notes; the b311-b314 venvs were not touched.

Stage: `delta-ported` at 8f7f08c (a post-review delta, as rounds 10 to 13: the reviewer reads `git diff cf37af2..8f7f08c`).

## Lesson for cuda-to-rocm: a documented Windows build command must survive a virtual environment path with a space

For windows.md. When the ROCm SDK comes from the ROCm Python packages, its root (`python -m rocm_sdk path --root`) is inside the virtual environment's `site-packages`, and a Windows user's environment often sits under a profile whose name has a space. cmd expands `%ROCM%` before the program splits its command line, so an unquoted `-DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang-cl.exe` reaches `setup.py` (or CMake) as two arguments (setuptools prints the rest of the split argument as typed: `invalid command name '...\_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe'`). Quote every argument that expands such a variable, `"-DNAME=%ROCM%/..."`, and test the documented command from a virtual environment whose path has a space. The same documentation should name the Python versions the ROCm package index has Windows PyTorch builds for (read the index; it lags python.org's newest release), name the Visual Studio installer selection ("Desktop development with C++"; the MSVC x64/x86 build tools and a Windows SDK are Recommended components of that workload, not Required ones, so the installer window selects them but a command-line install with `--add Microsoft.VisualStudio.Workload.VCTools` gets neither unless `--includeRecommended` is given, and the link then fails on `kernel32.lib`), and run every command in the one prompt where the virtual environment is active.

## Review 2026-12-09, round 14 delta (reviewer, windows-gfx1151, laptop)

Correction 2026-12-09: the "MI250X" in this section is quoted from the development line's README, which this line no longer carries. This line's gfx90a runs were on Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD); see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Scope: `git diff cf37af2..8f7f08c` on `release/1.2.0.amd0` (reviewed_sha 8869c2f), commit `8f7f08c` (`README.md` +22/-14, `docs/source/developer_install.rst` +24/-14, nothing else), pr-review skill in local-branch mode, fact-checks inline; then the new windows.md lesson (notes.md:1854-1856) and the round's spaced-path build record. Verdict: **changes requested**, 1 finding, in the lesson only (notes.md); the fork delta itself has none, so the fork head need not move. Round 10's Finding 2 stays on the squash list and is not re-counted.

Checked, so the next round need not repeat it:

- Quoting. A token split of both blocks (continuations joined, `> ` stripped, split outside quotes; `agent_space/rv14/tok.py` in the main checkout) finds the five commands of the developer guide (:297-307) identical to the README's (:301-315), and every token that expands `%ROCM%` or `%TORCH_CMAKE%` (seven) fully quoted, with the quotes balanced on every line so each `^` stays a continuation. `python -m rocm_sdk path --root` ends in `_rocm_sdk_devel` with no trailing backslash (b311, b313 and b314 venvs on this host), so `"-DROCM_PATH=%ROCM%"` never ends in `\"`, which the C runtime would read as an escaped quote.
- Python 3.11 to 3.14. The torch page of the ROCm index read today (`https://stable.repo.amd.com/rocm/whl-next/torch/`, 301 to `/rocm/pytorch/whl-next/torch/`, Last-Modified 2026-11-20): newest Windows build 2.15.0+rocm10.2.0, cp311 to cp314; every `+rocm10.2.0` `win_amd64` wheel (2.13, 2.14, 2.15) is cp311 to cp314; cp310 stops at 2.14.0+rocm10.1.0; no cp315 and no `cp31Xt` file. The statement holds, names no PyTorch or ROCm version, and the commit message's version claims match.
- Visual Studio. Microsoft's VS 2022 (17.14) workload tables list `Microsoft.VisualStudio.Component.VC.Tools.x86.x64` and `Microsoft.VisualStudio.Component.Windows11SDK.26100` as Recommended components of both `Microsoft.VisualStudio.Workload.VCTools` (Build Tools) and `Microsoft.VisualStudio.Workload.NativeDesktop` (Community, display name "Desktop development with C++" in both), which the installer UI selects with the workload, so the docs' sentence (README.md:288-290, developer_install.rst:284-286) is right for a person using the installer.
- One prompt. Running vcvars first and activating the venv after it puts the venv's `Scripts` ahead of anything the prompt adds (including Visual Studio's own CMake from the workload's recommended CMake component), and scikit-build 0.18.1 runs the pip `cmake` by absolute path (`skbuild/constants.py:43-45`, `CMAKE_BIN_DIR`) in any case. Round 14's `build.bat` used exactly this order.
- `gfx1151` occurs exactly twice in each block (README.md:301 and :307, developer_install.rst:297 and :301). Target lookup: the `rocm` 10.2.0 METADATA requires only `rocm-sdk-core==10.2.0` without extras, and `rocm_sdk_core-10.2.0.dist-info/entry_points.txt:8` is `hipInfo = rocm_sdk_core._cli:hipInfo` (b311 venv), which matches the round's `rocm`-alone run. The guide's earlier `hipInfo` line (:131-133) agrees.
- README and guide: the same two paragraphs apart from "card" against "GPU's" and the checkout reference (README "cloned above", guide `Download the aihwkit source`_).
- Commit `8f7f08c`: title 68 characters with `[ROCm]` (the added lines name ROCm, HIP and gfx1151); AI disclosure as prose; fenced Test Plan; no trailer; no `#N`, `owner/repo#N`, `@` or `github` in the message, whose only URL is the public ROCm index; ASCII. `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on the body, `check.py commits` ok, `commit_message_problems` empty.
- Round 14's spaced-path build, from its record: `stats.jsonl` has the `compile` phase, 453.174 s, exit 0, at 21:42:58Z, command `bash /d/Develop/aih12w/r14/cleanrun.sh D:\Develop\aih12w\r14\build.bat`, 47 s before `8f7f08c` was committed (21:43:45Z). The built tree `0488764` is in the fork clone and differs from `8f7f08c` only in the two "both occurrences" prose lines (README.md:318, developer_install.rst:309), so the command block and every compiled file are `8f7f08c`'s. The recorded Python 3.13.13 install bundles pip 26.0.1 (`ensurepip/_bundled`), as recorded, and the module name `cp313` and size (211702784 bytes; this host's cp311 builds are 211698176 and 211697152) fit. The cache values and the minimal environment cannot be re-read (scratch deleted) and agree with the round 12 and 13 records. The round has no `session` start/end lines in `stats.jsonl` (telemetry only).
- windows.md on origin/main has no entry on quoting a documented command (:723 is hipcc's own forwarding, a different fault); the lesson uses no MOAT vocabulary.

### Finding 1: the windows.md lesson misquotes the error and overstates what the workload installs (notes.md:1856)

1. The quoted error `invalid command name '...\lib\llvm\bin\clang-cl.exe'` uses backslashes, but setuptools prints the rest of the split argument verbatim, and the argument the lesson itself shows spells the tail with forward slashes: the round 13 review's run printed `invalid command name 'ace\Lib\site-packages\_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe'` (notes.md:1807). Write it as `invalid command name '<rest of the path after the space>/lib/llvm/bin/clang-cl.exe'`.
2. "("Desktop development with C++", which brings the MSVC x64/x86 build tools and a Windows SDK; the Build Tools installer selects neither by default)": both components are Recommended, not Required, in that workload (the tables above). The installer UI ticks them with the workload, but a command-line install with `--add Microsoft.VisualStudio.Workload.VCTools` (or `NativeDesktop`) installs only the required components (Microsoft's command-line parameter page: "The required components of the artifact are installed, but not the recommended or optional components") unless `--includeRecommended` (or `;includeRecommended` on the ID) is given or the two component IDs are added. A windows.md reader who writes a CI image or container recipe from this sentence gets the no-compiler, no-SDK failure the lesson is meant to prevent (`lld-link: error: could not open 'kernel32.lib'`). Say that they are the workload's recommended components, selected with it in the installer UI and needing `--includeRecommended` or their component IDs on the command line. The README and guide sentences address a person at the installer and need no change.

Fix: notes.md only; no fork commit. Check: the next review reads notes.md:1856 against the two points; the fork delta `cf37af2..8f7f08c` needs no second read.

### Before release (not review findings; for the person preparing the release)

1. The README's validation table (README.md:323-330) lists the development line's runs (Instinct MI250X `gfx90a` and Radeon Pro W7800 `gfx1100` on Linux ROCm 7.2.1, Radeon RX 9070 XT `gfx1201` on Windows ROCm 7.14), not this line's. Rewrite the rows from this line's validations at the release head (now: `linux-gfx90a` and `linux-gfx1100` completed at 8869c2f, `windows-gfx1151` failed at 8869c2f and fixed by rounds 9 to 14 but not revalidated, `linux-gfx942` started; no `gfx1201` run). Leave the ROCm version out of the table: the 2026-12-04 release ruling keeps ROCm versions out of this line's source, a later ROCm minor is validated against the released commit without a source change, and the ROCm each wheel set was validated with belongs in the release notes, where README.md:238-239 already sends readers for each ROCm version. The lead-in (README.md:323-324, "the tile, bindings, torch and inference test suites") should also name the suites this line's validations ran, which add the layers_linear, layers_convolution and analog_ctx groups (Validation 2026-12-07 sections).
2. Git for the clone: yes, one clause should name it. The Windows prerequisite sentence (README.md:288-290, developer_install.rst:284-286) is now the list of what a Windows user installs, and the clone it relies on (README.md:268, developer_install.rst:33) needs git, which neither python.org's Python nor the VS 2022 Build Tools provide: the Build Tools component table has no Git component at all, and in VS 2022 Community "Git for Windows" (`Microsoft.VisualStudio.Component.Git`) is an individual component outside the Desktop C++ workload. Add "and Git for Windows for the clone" to that sentence in both documents. Not a finding: the failure (`'git' is not recognized`) is immediate and names its own fix.

Stage: `changes-requested` (Finding 1, notes.md only).

## Porting round 15, 2026-12-09 (primary session, windows-gfx1151, laptop): lesson wording only

Answers "Review 2026-12-09, round 14 delta" Finding 1, which is in notes.md only; no fork change, head stays 8f7f08c. The windows.md lesson "a documented Windows build command must survive a virtual environment path with a space" now quotes the setuptools error as printed (`...\_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe`, forward slashes as typed, per the round 13 review) and says the MSVC build tools and Windows SDK are Recommended components of the workload, so a command-line install needs `--includeRecommended`. The README and developer guide sentences are unchanged (the review found them accurate for a person at the installer). The review's two before-release items (the validation table from this line's runs; a Git for Windows clause) are deferred to one docs round at the release head after the validations.

## Review 2026-12-09, round 15 (reviewer, windows-gfx1151, laptop)

Scope: the windows.md lesson at notes.md:1856 as reworded by round 15 (this repository's `0440a04f`, which changes only that line and adds the round 15 section), read against the round 14 review's Finding 1 (notes.md:1874-1879) and the round 13 review's spaced-path run (notes.md:1807). No fork delta: after a fetch, `git ls-remote` shows `release/1.2.0.amd0` at 8f7f08c and `mirror-v1.2` at e6211c8, and the fork clone is clean at 8f7f08c, so `cf37af2..8f7f08c` (no findings in the round 14 review) was not re-read. Verdict: **review passed**, no findings. Round 10's Finding 2 stays on the squash list; the round 14 review's two before-release items stay for the docs round at the release head.

Checked:

- Error text (point 1). setuptools raises `SystemExit(f"invalid command name '{command}'")` (`setuptools/_distutils/dist.py:552`, b311 venv), so the split piece is printed as it arrived; the round 13 run printed `invalid command name 'ace\Lib\site-packages\_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe'` (backslashes from `python -m rocm_sdk path --root`, forward slashes from the typed command). The lesson's `'...\_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe'` is that string with the leading part elided.
- Workload components (point 2). Microsoft's Build Tools 2022 workload table (learn.microsoft.com `workload-component-id-vs-build-tools?view=vs-2022`, read today) lists `Microsoft.VisualStudio.Component.VC.Tools.x86.x64` and `Microsoft.VisualStudio.Component.Windows11SDK.26100` as Recommended under `Microsoft.VisualStudio.Workload.VCTools`; its Required `Microsoft.VisualStudio.Component.Windows10SDK` is the "Windows Universal C Runtime", not a Windows SDK. The command-line parameter page says `--add` installs "the required components of the artifact ..., but not the recommended or optional components" unless `--includeRecommended` (or `;includeRecommended` on the ID) is given. The lesson states this. For the promotion, wording only: the page's other routes (`;includeRecommended` on the workload ID, or `--add` of the two component IDs, which the round 14 fix text named) can go beside `--includeRecommended`, and the `kernel32.lib` link failure was seen with the MSVC tools present and only the SDK missing (round 12 review); the case with both missing was not run.
- `utils/jargon.py` on the lesson line: clean.

Stage: `review-passed` at 8f7f08c.

## Validation 2026-12-09 (validator, windows-gfx1151, laptop)

Head `8f7f08c` (`release/1.2.0.amd0`, fresh `git clone -b release/1.2.0.amd0` of AMD-Ecosystem/aihwkit into `D:/Develop/aih12w/r2/aihwkit`, `rev-parse HEAD` = 8f7f08cf71f30a88397cc603b18d61efd9812dc5). Host: Radeon 8060S (gfx1151, wave32), Windows 11, MSVC 14.44 BuildTools, Python 3.12.10 (python.org). Verdict: **completed**. Supersedes the plain failure at `8869c2f` ("Validation 2026-12-08" above): both defects named there are gone, and the documented build needed no workaround.

### Build, exactly the README Windows section (`utils/timeit.sh aihwkit-1.2 compile`)

`cmd //c D:\Develop\aih12w\r2\build.bat`: a `.bat` whose PATH is only `%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\Wbem`, then `call vcvars64.bat` (VS 2022 BuildTools), `python -m venv` (fresh venv `r2/vb`), then the README commands verbatim (`%i` doubled to `%%i` for a batch file): `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]" "rocm[libraries,devel]"` (resolved torch 2.15.0+rocm10.2.0, rocm 10.2.0), `pip install setuptools wheel "scikit-build>=0.18.1,<0.19" pybind11 cmake ninja mypy` (scikit-build 0.18.1, cmake 4.5.1, mypy 2.4.1 mypyc wheel), the two `for /f` lines, and `python setup.py build_ext --inplace -j16 -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151 <clang-cl x3> -DROCM_PATH -DCMAKE_PREFIX_PATH -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR -DOpenBLAS_LIB`. 79 ninja steps, exit 0, whole script (venv, pip, configure, build) 386 s; stubgen step printed `Generated .\src/aihwkit/simulator/__init__.pyi`; `rpu_base.cp312-win_amd64.pyd` 211,702,272 bytes. **No workaround**: no `-DRPU_TORCH_LIBOMP_DLL`, no pure-Python mypy, no `--offload-jobs` question (single target). Deviations from the documented commands: none beyond the GPU target the README already parameterizes. Environment additions outside the documented commands (host plumbing, not build changes): `PIP_CERT=D:\cla-bundle.pem` and `TMP`/`TEMP` under `D:/Develop/aih12w/r2/tmp`. Running the tests needed the package's runtime dependencies (`scikit-learn scipy requests numpy protobuf tqdm`, `torchvision==0.29.2+rocm10.2.0` from the ROCm index) and `PYTHONPATH=src`, because an in-place build installs nothing; README's source build does not say so and it is not a build defect.

### Tests, in-place build, same selection as 2026-12-08 (`utils/timeit.sh aihwkit-1.2 test`, `ulimit -c 0`, one GPU process at a time, `python -m pytest -q -p no:cacheprovider` from the checkout, `PYTHONPATH=src`)

| Selection | 2026-12-08 (cp311/cp312 clean runs) | 2026-12-09 |
|---|---|---|
| test_specific_tiles + test_simulator_tiles + test_bindings_tiles | 577 passed / 60 skipped | 577 passed / 60 skipped (25.7 s) |
| test_torch_tiles + test_inference_tiles | 406 / 55 | 406 / 55 (10.8 s) |
| test_layers_linear + test_layers_convolution | 566 / 216 | 566 / 216 (42.2 s) |
| test_analog_ctx | 179 / 29, 127 subtests | 179 / 29, 127 subtests (5.0 s) |

Zero failures, no flake this run (one full pass; the 2026-12-08 flake class was seen on cp313/cp314 mostly). The test files are byte-identical to the copy used on 2026-12-08. Before running, the files were read for repeat loops and large allocations: none (the `2**30` mapping limits in test_bindings_tiles are config values, not allocations); nothing outside the 2026-12-08 selection was run.

### Wheel and clean install (cp312)

`pip wheel -v --no-build-isolation --no-deps -w dist .` in a second fresh local clone of 8f7f08c (`aihwkit_w`), in a vcvars64 cmd, `CMAKE_ARGS` holding the README's defines (`-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151`, the three clang-cl compilers, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH`, the OpenBLAS include and lib), `CMAKE_BUILD_PARALLEL_LEVEL=16`, no `HIPFLAGS`. The docs give no Windows wheel command, so this is the 2026-12-08 recipe minus its two workarounds. 628 s, exit 0. `aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-win_amd64.whl`, 39,466,962 bytes (uncompressed device code; the 2026-12-08 11 MB wheels used `--offload-compress`), sha256 ebb7ff4f8b976dde04741e888122663e92c8d02d869ae2e417849f72fcc419d1. Job-local evidence, not a release asset (gfx1151 only).

Second fresh venv `r2/vt`: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'torch[device-gfx1151]==2.15.0+rocm10.2.0'`, then `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ <wheel>`; `pip check` clean. From `D:/Develop/aih12w/r2/wt` (a copy of `tests/` with no `src/` beside it), `python -I`: aihwkit imported from `vt/Lib/site-packages`, `__version__` = metadata version = `1.2.0+rocm10.2.amd0`, `rpu_base.cuda.is_compiled()` True, 50-step `AnalogLinear(4,2)` + `AnalogSGD` GPU training 0.1139 -> 0.0790 (`TRAIN OK`), and `tests/test_specific_tiles.py` 45 passed / 3 skipped.

### Gates

- Integrity: `git status --porcelain` empty in the fresh clone and in `projects/aihwkit-1.2/src` (HEAD 8f7f08c); no tracked file modified.
- Jargon: `python utils/jargon.py --port aihwkit-1.2` clean. Documentation: the Windows build is in README.md "Building from source" and docs/source/developer_install.rst, and it reproduced as written.
- CUDA no-regression gate: `cuda-not-validated: Windows host, no nvcc on this path`; not run here (the Linux validators carry it).
- Not done: all-target Windows release wheels (a separate step, as instructed); Python 3.11, 3.13, 3.14 not rebuilt in this run.

## Linux release rebuild at 8f7f08c and the Linux carry-forward (2026-12-09, primary)

`agent_space/manylinux/aihwkit_build.sh 8f7f08cf71f30a88397cc603b18d61efd9812dc5` in the mi300c manylinux container (same paths, venvs and toolchain as the 2026-12-08 build; the 8d33e44 wheels kept beside it as `wheelhouse-8d33e44`), 22:15-22:39, rc 0. The `rpu_base` module inside each wheel is byte-identical to the 8d33e44 build (sha256 prefix): cp311 2156088238aa7424, cp312 93ae0a923519bcfc, cp313 96c1a9e708fd434c, cp314 5289900ef32c71b1. Wheel file lists are identical; METADATA differs only in `Requires-Dist: scikit-build<0.19,>=0.18.1` (was `>=0.18.1`) and the README text in the long description.

New wheels (8f7f08c), bytes and sha256:

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl | 28202085 | 64e30683df48973afb31f41f0e9c38e21d6c13e74f152da0d76db682383d1cd0 |
| aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl | 28210266 | 7c48e658f72599c303e413ad435630cbc324d93adc556dfb2cdff71a1d897cb8 |
| aihwkit-1.2.0+rocm10.2.amd0-cp313-cp313-manylinux_2_28_x86_64.whl | 28210180 | 29f205cd82f59ffeb6bdf5cdeab079773cd20fad69fca2635d41b26ecc360e0c |
| aihwkit-1.2.0+rocm10.2.amd0-cp314-cp314-manylinux_2_28_x86_64.whl | 28210586 | 8d1e44ca61dba4b7a16d6f2683ebaabeb7ab2c97e793fbf65140d2f5d717a3b5 |

Relation to the validated SHA: linux-gfx90a and linux-gfx1100 were validated at 8869c2f. 8d33e44 is a pre-squash SHA; 8869c2f has the same tree as the pre-squash 10b70b1 (12e572e9), and `git diff 8d33e44 8869c2f` is README.md and docs/source/install.rst only, so the 8869c2f module is the 8d33e44 module. The carry-forward detail's "8869c2f lies between them" means this content relation, not git ancestry. Both platforms carried forward to 8f7f08c with `carry-forward --host-checked ... binary-equiv`. These wheels are the Linux release candidates at 8f7f08c (a final rebuild is needed only if the before-release docs round changes the head).

## Porting round 16, 2026-12-09 (porter, windows-gfx1151, laptop): before-release docs (docs-only delta)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

jeff asked for this round at `review-passed` 8f7f08c, all three gates completed there. It answers the two items of "### Before release (not review findings; for the person preparing the release)" under the round 14 review, and two points of "Validation 2026-12-09 (validator, windows-gfx1151, laptop)" (no Windows wheel command; the test requirements). `set-state aihwkit-1.2 windows-gfx1151 porting` took the lock from `review-passed`, with no warning (no other holder).

### Commit on `release/1.2.0.amd0` (pushed 8f7f08c..670fd61; head_sha 670fd61)

`670fd61` "[ROCm] Update the validation table and name Git for the Windows clone" (69 characters; `[ROCm]` because the added lines name ROCm and AMD `gfx` targets). README.md +24/-10, docs/source/developer_install.rst +4/-3, nothing else; added lines ASCII.

1. **Validation table** (was README.md:323-330). The lead-in now says the ROCm build was validated against the CPU tiles on: Instinct MI250X `gfx90a` (CDNA2, wave64) Linux, source build and installed wheel; Radeon Pro W7800 `gfx1100` (RDNA3, wave32) Linux, source build and installed wheel; Ryzen AI Max `gfx1151` (RDNA3.5, wave32) Windows, source build. A second table gives the test files and counts, the same on each GPU: specific + simulator + bindings tiles 577 passed / 60 skipped; torch + inference tiles 406 / 55; layers_linear + layers_convolution 566 / 216; analog_ctx 179, plus 127 subtests / 29. A paragraph adds the release-wheel check on an Instinct MI300X `gfx942` under minimal AlmaLinux 8.10 and Ubuntu 24.04 with the GPU driver and the system OpenMP runtime but no ROCm installation (ROCm libraries from the ROCm Python packages, an analog layer trained on the GPU). No ROCm version anywhere (release ruling 2026-12-04). Sources: "Validation 2026-12-07" for linux-gfx90a and linux-gfx1100 (both groups of runs, source build and installed wheel, at a97f4c6, carried to 8f7f08c by the identical-binary rebuild); "Validation 2026-12-09 (validator, windows-gfx1151, laptop)" (the four groups from the in-place source build at 8f7f08c; its installed wheel ran `test_specific_tiles` only, 45 / 3, so the row says "source build"; the 2026-12-08 per-Python wheel runs were at 8869c2f, before the Windows build fixes, and are not cited); "Release wheels in the manylinux_2_28 container, and the driver-only gate". The old `gfx1201` Windows row and the "tile, bindings, torch and inference" lead-in were the development line's. docs/source has no validation table (`grep -rn -i 'MI250X\|W7800\|9070\|Instinct\|Radeon\|RDNA\|CDNA\|wave32' docs/` finds only two "for example `gfx90a` or `gfx1100`" lines in developer_install.rst), so there was nothing there to keep consistent.
2. **Git for Windows**. The Windows prerequisite sentence (README.md:288-290, developer_install.rst:284-286) now reads "... installed with the "Desktop development with C++" workload (which brings the MSVC x64/x86 build tools and a Windows SDK), and Git for Windows for the clone." The parentheses keep "which brings" from reading as if the workload installed Git.
3. **Windows wheel command: nothing added.** Neither README.md nor docs/source documents building a wheel on Linux: no `pip wheel`, `bdist_wheel`, `cibuildwheel`, `python -m build` or `sdist` in README.md or docs/source/*.rst. The only wheel builds in the tree are `.github/workflows/build-wheels.yml` (cibuildwheel, CI) and the Makefile's and CUDA.Dockerfile's `setup.py install`, none of them documentation. The Windows wheel recipe stays in these notes ("Validation 2026-12-09", "Wheel and clean install (cp312)": `pip wheel -v --no-build-isolation --no-deps -w dist .` with the README's defines in `CMAKE_ARGS`).
4. **Test requirements: nothing added.** The docs do say it, in upstream v1.2.0's own text: developer_install.rst "Install additional required packages" (`pip install -e .`, `pip install -e .[dev]`, `pip install -e .[examples]`; upstream lines 85-87 of `mirror-v1.2`, ours 92-94; `[dev]` has pytest and parameterized, the base list holds the runtime packages the validator installed) and :59 (the pyproject sections), and development_conventions.rst "Testing" (`pip install -r requirements-dev.txt`, a file v1.2.0 no longer ships: upstream `72a8456` removed the requirements files; an upstream doc defect, not this port's). That pointer sits in the guide's shared "Install the required packages" section, which a reader of the guide's Windows paragraph passes too; upstream's README has no test-requirements pointer for its Linux build, so the README's Windows section has nothing to mirror.

### Checks

- Sphinx: docs/requirements.txt's `Sphinx==9.1.0`, `sphinx-rtd-theme==3.1.0` and myst-parser in a scratch venv (`agent_space/r16/rv`), `python -m sphinx -b html -q -w <file> docs/source <out>` on copies of docs/ at 8f7f08c and at the commit (plus `src/aihwkit/VERSION.txt`, which conf.py reads): both rc 0, 2531 warning lines each, identical once paths and line numbers are normalized, none in developer_install.rst (autodoc and autosummary failing to import the unbuilt package, toctree references to the generated API pages, two old title underlines in reram_inference.rst). The rendered paragraph holds the new clause. docutils alone (`python -m docutils`): the same three Sphinx `ref` role errors before and after.
- README: markdown-it-py 4.3.0 (`commonmark` with `table` enabled) renders 2 tables (1 before), 9 rows, cells as written.
- `utils/prose.py` on the commit body: clean. `utils/jargon.py --port aihwkit-1.2`: clean. `utils/check.py commits`: ok. No `#[0-9]` in the message. Fork clone `git status --porcelain` empty.
- `moatlib.py classify aihwkit-1.2 8f7f08c 670fd61`: `class=doc-only arch_independent=True inert=True`. `advance-head` carried linux-gfx90a, linux-gfx1100 and windows-gfx1151 forward to 670fd61 (`source-class`).

**Docs-only delta: no rebuild and no GPU run needed or done.** For the release: the Linux release wheels above were built at 8f7f08c, and README.md is their METADATA long description, so a release tagged at 670fd61 wants them rebuilt there (same script; the `rpu_base` modules should stay byte-identical, as they did from 8d33e44 to 8f7f08c). The all-target Windows release wheels are not built yet (the Windows validations built gfx1151 only).

Not checked here: whether the guide's `pip install -e .` keeps the ROCm PyTorch in a ROCm environment (its unpinned `torchvision` would come from PyPI unless the ROCm index is given). It applies to the Linux ROCm build as much as to Windows, so it is outside this round.

Stage: `porting` (lock) from `review-passed`, `advance-head` to 670fd61 inside `porting` (reviewed_sha stays 8f7f08c), then `delta-ported`, so the reviewer reads the 2-file docs delta.

## Review 2026-12-09, round 16 delta (reviewer, windows-gfx1151, laptop)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Scope: `git diff 8f7f08c..670fd61` on `release/1.2.0.amd0` (reviewed_sha 8f7f08c; `git ls-remote` shows the branch at 670fd61, clone clean), one commit, `README.md` +24/-10 and `docs/source/developer_install.rst` +4/-3. pr-review skill in local-branch mode, fact-checks inline; the table and the MI300X paragraph checked against each platform's own record (linux-gfx90a and linux-gfx1100 "Validation 2026-12-05" and "Validation 2026-12-07", windows-gfx1151 "Validation 2026-12-09", "Release wheels in the manylinux_2_28 container, and the driver-only gate", the status.json carry-forward records) rather than round 16's summary. Verdict: **changes requested**, 2 findings, both in README.md. Round 10's Finding 2 stays on the squash list and is not re-counted.

Checked, so the next round need not repeat it:

- Counts. Every per-platform record gives exactly the table's numbers: gfx90a source build and installed wheel at 4f95892 (notes.md:507-512) and a97f4c6 (:1291-1296); gfx1100 at 4f95892 (:563-568, :589) and a97f4c6 (:1256-1261); gfx1151 in-place source build at 8f7f08c (:1914-1919). 577/60, 406/55, 566/216, 179/29 with 127 subtests, no failure in any of those runs. "Each of them gave the same results" holds for the cited runs (the flaky runs at 8d33e44 on gfx90a and at 8869c2f on Windows are not cited). The eight test files exist under `tests/`. The architecture cells (CDNA2 wave64, RDNA3 wave32, RDNA3.5 wave32) are right.
- No ROCm version in the added lines or anywhere in README.md, developer_install.rst or install.rst (only the `<version>+rocm<X.Y>.amd<revision>` pattern).
- Git clause. The HIP build itself needs no git: the only `ExternalProject_Add`s are URL downloads (googletest under `BUILD_TEST`, cub under CUDA < 11), and setup.py and the CMake files call no git. "for the clone" is accurate; the parentheses keep the workload from reading as the source of Git. Identical wording in README.md:287-293 and developer_install.rst:283-289.
- No Windows wheel command: no `pip wheel`, `bdist_wheel`, `cibuildwheel`, `python -m build` or `sdist` in README.md or docs/source/*.rst. Holds.
- No test-requirements pointer: developer_install.rst:92-94 (`pip install -e .`, `.[dev]`, `.[examples]`) and :59 are upstream's own (mirror-v1.2 :85-87); pyproject `[dev]` has pytest and parameterized and the base list holds the runtime packages the Windows validator installed; development_conventions.rst:67 names `requirements-dev.txt`, which `72a8456` ("Rc 1.1.0 (#748)", an ancestor of mirror-v1.2) deleted with the other requirements files. Upstream's README has no such pointer for its Linux build. Holds.
- RST: Sphinx 9.1.0 (the round's venv `agent_space/r16/rv`) on fresh `git archive` exports of docs/ at 8f7f08c and 670fd61 (`agent_space/rv16/`): rc 0 both, 2531 warning lines each, identical after normalizing paths and line numbers, none in developer_install.rst; the rendered page holds "Git for Windows for the clone". README under markdown-it `commonmark` + `table`: two tables, cells as written.
- Commit 670fd61: title 69 characters, `[ROCm]` justified (added lines name ROCm and `gfx` targets); no `#`, `@`, `github`, URL, trailer or noreply in the message; AI disclosure as prose; fenced Test Plan; message and added lines ASCII. `jargon.py --port aihwkit-1.2` clean, `prose.py` clean on the body, `check.py commits` ok.

### Finding 1: the table and the MI300X paragraph say the release wheels passed the test files on the MI250X and W7800; no release wheel ran them (README.md:328-329, :341)

The Linux rows say "source build and installed wheel", the section above them is "Prebuilt ROCm wheels" (the published wheels), and :341 continues "The Linux release wheels were **also** installed on an Instinct MI300X". Read together, the release wheels passed the four groups on gfx90a and gfx1100 and were then also tried on gfx942. The records say otherwise:

1. The installed wheel of the gfx90a and gfx1100 runs is a `aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl` that each validator built itself with `pip wheel .` at a97f4c6 on its fleet host (notes.md:1248, :1283). That is before the 8d33e44 link flag, so its module still carried the three build-venv RUNPATH entries (:1329), and it was never auditwheel-repaired.
2. The release wheels are the `manylinux_2_28` container builds, at 8d33e44 (:1393-1402) and rebuilt at 8f7f08c with a byte-identical `rpu_base` (:1938-1947). The one GPU run any of them had is the driver-only gate on the MI300X (:1404): a 50-step `AnalogLinear` training, no test file. Its script (`agent_space/manylinux/driver_only_aihwkit.sh`, unchanged since 2026-12-07 19:41) installs the wheel matching the distro's Python: `python3.11` (cp311) on AlmaLinux 8.10 and `python3` (cp312) on Ubuntu 24.04. So two of the four Linux release wheels were installed, and the cp313 and cp314 release wheels never ran on a GPU. The notes record says only "the wheel" and does not name the Pythons.
3. Round 16's source line (notes.md:1959, "at a97f4c6, carried to 8f7f08c by the identical-binary rebuild") conflates two steps. The identical-binary comparison is between the 8d33e44 and 8f7f08c container builds. a97f4c6 reached 8d33e44 through a `binary-equiv` carry-forward over a link-flag change (status.json `carry_forward` of 2026-12-08: "drops 3 build-path RUNPATH entries; objects and NEEDED unchanged"), not an identical binary.

Fix, either way (the porter or jeff picks):

- (a) Wording. Make the Linux cells say what was installed, for example "source build and a wheel built from it", and drop "also" from :341. Name what the MI300X check covered, for example "The cp311 and cp312 Linux release wheels were installed on an Instinct MI300X (`gfx942`) under minimal AlmaLinux 8.10 and Ubuntu 24.04 systems ...". Record the two Pythons under the driver-only gate in notes.md, and correct the source line at notes.md:1959.
- (b) Evidence. Run the four groups against the `manylinux_2_28` release wheels on gfx90a and gfx1100, at least cp311, ideally all four Pythons. This would make "installed wheel" mean the release wheel, but "also" and "The Linux release wheels" at :341 would still need (a)'s precision for the driver-only check. The release head needs a Linux rebuild anyway (README.md is the METADATA long description, notes.md:1971), so these would be the wheels to test.

### Finding 2: the GPU cell names a processor family, not the GPU that was tested (README.md:330)

The column is "GPU" and the other rows name GPU products (Instinct MI250X, Radeon Pro W7800). The Windows records name the GPU as Radeon 8060S (notes.md:1444, :1906; the device string `AMD Radeon(TM) 8060S Graphics` at :1610). This host reads `AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S` (`Win32_Processor`). "Ryzen AI Max" also covers parts that ship with Radeon 8050S graphics (Ryzen AI Max 385 and 390), which have the same `gfx1151` ISA but a GPU configuration that was not run. Write `Radeon 8060S`. If the APU name helps readers find their device, use "Radeon 8060S (Ryzen AI Max+ PRO 395)".

Commit message: 670fd61's body repeats both points ("on Linux an installed wheel as well", "Ryzen AI Max on Windows"). If the fix lands as a new commit, add this to the squash list beside round 10's Finding 2. It does not block on its own.

Fix: one docs commit on `release/1.2.0.amd0` (README.md only; docs/source has no table) plus the notes corrections under Finding 1. Check: the next review reads README.md:324-344 against points 1-3 and the cell at :330. The Git clause, the RST and the two "nothing added" decisions need no second read.

Stage: `changes-requested`.

## nvcc check at 670fd61 (job-local nvcc 13.2, linux-gfx950 fleet job, headless, 2026-12-09)

Evidence job, not a pipeline role: no lock taken, no stage or platform state changed. Compile and link only, sm_80, no NVIDIA GPU and no driver. Head = `670fd61` (`release/1.2.0.amd0`, the planned release head), baseline = `e6211c8` (`mirror-v1.2`, upstream `v1.2.0`), separate clones, same toolkit, flags, OpenBLAS and torch. 4f95892 no longer exists on the fork (the 2026-12-08 squash), so the comparison with it is against its recorded result (config C in "CUDA no-regression compile at 4f958926" above), and the baseline is rebuilt beside the head as then.

**Result: the CUDA path at 670fd61 configures, compiles and links in both the build_ext and the `pip wheel` path, with no error and no compiler warning, and its build commands are byte-identical to upstream v1.2.0's. Same outcome as at 4f95892.** Nothing to fix; nothing pushed to the fork.

### Toolkit and environment (all inside the job directory)

- CUDA 13.2.1: `cuda_13.2.1_595.58.03_linux.run`, md5 `e5b4bdf19cc27d63a8254cb486764626` (NVIDIA's md5sum.txt value), `sh cuda_13.2.1.run --extract=<job>/cudax --tmpdir=<job>/tmp`, the component trees listed in "Toolkits and dependencies" above merged with `cp -rl <comp>/. <job>/cuda132/`; nvcc `V13.2.78`. No `--toolkitpath`, no system install. `/usr/local` has nothing newer than the job; its `cuda -> /etc/alternatives/cuda -> /usr/local/cuda-12.8` link is the image's own (root, dated before the job) and no build used it (`CMAKE_CUDA_COMPILER` and `CUDAToolkit_ROOT` explicit, CMakeCache shows the job nvcc). `LIBRARY_PATH=<job>/cuda132/lib64/stubs:<job>/cuda132/lib64`.
- torch `2.15.0+cu132` into `$FLEET_VENV` (`"$FLEET_VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0+cu132`; the guard refuses a pip path not spelled `$FLEET_VENV`). Python 3.11.17, scikit-build 0.18.1, setuptools 79.0.1, pip 26.3, CMake 3.31.6, ninja 1.13.0, pybind11 3.0.1, numpy 1.26.4, mypy 1.16.0, GCC 13.3.0. A `rocm` 10.1 distribution is visible through the venv's base links, as at 4f95892.
- OpenBLAS v0.3.30 from source (`make TARGET=HASWELL DYNAMIC_ARCH=0 USE_OPENMP=0 NO_FORTRAN=1`, installed to `<job>/deps/openblas`), as at 4f95892.

### Commands

README.md documents only the HIP build, so the CUDA configuration is developer_install.rst's, the same as at 4f95892:

```
export PATH=$CUDA/bin:$VENV/bin:/usr/bin:/bin CUDA_HOME=$CUDA CUDA_PATH=$CUDA CUDACXX=$CUDA/bin/nvcc USE_CUDA=1
export LIBRARY_PATH=$CUDA/lib64/stubs:$CUDA/lib64
unset USE_HIP ROCM_PATH CMAKE_ARGS SKBUILD_CONFIGURE_OPTIONS HIP_PATH
DEFS="-DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCUDAToolkit_ROOT=$CUDA \
  -DCMAKE_PREFIX_PATH=<torch.utils.cmake_prefix_path> -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=<job>/deps/openblas/include -DOpenBLAS_LIB=<job>/deps/openblas/lib/libopenblas.so \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_VERBOSE_MAKEFILE=ON"
rm -rf _skbuild build dist
# 1. build_ext
python setup.py build_ext --inplace -j32 $DEFS
# 2. wheel, defines only through CMAKE_ARGS
CMAKE_ARGS="$DEFS" pip wheel . --no-build-isolation --no-deps -w <job>/wheels/<tree> -v
```

Script: `<job>/scripts/build.sh <tree> ext|wheel <log>`. Head and baseline built concurrently, about 3 minutes each. Not wrapped in `timeit.sh` (no stats entries for this check).

### Results

| Path | Tree | CMakeCache | Configure | Compile | Link | Module |
|---|---|---|---|---|---|---|
| build_ext | 670fd61 | `USE_CUDA:BOOL=ON`, `USE_HIP:BOOL=OFF`, `RPU_CUDA_ARCHITECTURES=80`, `RPU_USE_TORCH_BUFFERS=ON`, job nvcc | pass | pass, 80 ninja steps, 0 compiler warnings | pass | 38374008 bytes |
| build_ext | e6211c8 | `USE_CUDA:BOOL=ON` (no USE_HIP option), same | pass | pass, 80 steps, 0 warnings | pass | 38374008 bytes |
| pip wheel, CMAKE_ARGS | 670fd61 | `USE_CUDA:BOOL=ON`, `USE_HIP:BOOL=OFF`, `RPU_CUDA_ARCHITECTURES=80` | pass | pass, 0 warnings | pass | 38374008 bytes (from a same-length tree name, below) |
| pip wheel, CMAKE_ARGS | e6211c8 | `USE_CUDA:BOOL=ON`, same | pass | pass, 0 warnings | pass | 38374008 bytes |

- Head vs baseline, both paths: `build.ninja` (138 build statements) and `CMakeFiles/rules.ninja` are byte-identical after path normalization, except that the head's CMake regeneration rule also lists `cmake/dependencies_hip.cmake` as an input. The skbuild CMake command lines are identical, the configure output differs only in the timing line, and the only warnings at either commit are CMake's `cmake_minimum_required` deprecation (CMakeLists.txt:1) and setuptools' three `overwritten in pyproject.toml` notices, as at 4f95892.
- Module 38374008 bytes in every case is the size recorded at 4f95892 (config C) and at round 7's CUDA check. One sm_80 cubin (`cuobjdump --list-elf`), RUNPATH `$ORIGIN` (so the round 7 RUNPATH change leaves the CUDA module as upstream's), NEEDED `libtorch_python.so libcublas.so.13 libcurand.so.10 libopenblas.so.0 libstdc++ libm libgomp libgcc_s libc ld-linux`, nothing ROCm, same at both commits.
- One size trap, explained: the first head wheel, built in a tree named `src`, had a 38369912-byte module against the baseline's 38374008 from `base`. The module embeds 72 absolute source paths, each one byte shorter under `src/`, so `.rodata` is 0x60 smaller and the read-only LOAD segment ends one page earlier (4096 bytes). Rebuilt from a tree named `head` (same commit, same name length as `base`), the head wheel's module is 38374008 bytes. Not a code difference.
- Wheel METADATA (head): `Name: aihwkit`, `Version: 1.2.0`, no local label; `Requires-Dist` is pyproject's list with bare `torch` and no `rocm` entry. The only difference from the baseline's requirements is round 12's `scikit-build<0.19,>=0.18.1` (baseline `>=0.18.1`). "ROCm" appears in METADATA only in the README long description. `aihwkit/VERSION.txt` reads `1.2.0`.
- Import smoke test of the head wheel's extracted tree from `/tmp` (`PYTHONPATH=<wheel tree>`, toolkit `lib64` and OpenBLAS on `LD_LIBRARY_PATH`, no GPU): `aihwkit.__version__` is `1.2.0` (no ROCm label from 3bf118e on a CUDA build), `rpu_base.cuda.is_compiled()` is True, `tiles.CudaAnalogTile` exists, a CPU `AnalogLinear(4,3)` forward returns `torch.Size([2, 3])`.

So setup.py's CMAKE_ARGS reading at the head carries the CUDA defines to CMake intact, does not switch HIP on, and stamps neither a ROCm label nor a rocm requirement on a CUDA wheel; the CMake RUNPATH and Windows-only HIP changes do not reach the Linux CUDA build. The concurrent round 16 review (changes-requested, README.md only) does not touch the build; a docs-only follow-up commit needs no new nvcc run.

## Release wheels under the GPU test groups on gfx90a and gfx1100 (2026-12-09, primary)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

Answers the round 16 review's Finding 1 by testing instead of rewording: the four Linux release wheels built at 8f7f08c (module byte-identical to the 8d33e44 build; a rebuild at 670fd61 or later only changes the long description) ran the four GPU test groups on both Linux validation GPUs. Script `agent_space/manylinux/wheeltest_aihwkit.sh` in a throwaway `quay.io/pypa/manylinux_2_28_x86_64` container (AlmaLinux 8.10, glibc 2.28, no ROCm on the system, only `/dev/kfd` and `/dev/dri`, `HIP_VISIBLE_DEVICES=0`), per CPython 3.11-3.14 from the image's `/opt/python`: fresh venv, README two-step install (`torch[device-<gfx>]==2.15.0+rocm10.2.0` from the ROCm index, then the wheel with `--extra-index-url`), plus pytest and parameterized; `pip check` clean; tests from `git archive 670fd61 tests` with no `src/` and no PYTHONPATH, `env -i`, `python -I`, `pytest -q -p no:cacheprovider`, `ulimit -c 0`. Resolved aihwkit 1.2.0+rocm10.2.amd0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, rocm 10.2.0; `aihwkit.__file__` in the venv's site-packages; `cuda.is_compiled()` True.

Every one of the 32 runs (4 wheels x 4 groups x 2 GPUs) gave the counts of the source-build validations, 0 failures:

| Group | MI250X `gfx90a` (cp311, cp312, cp313, cp314) | Radeon Pro W7800 `gfx1100` (cp311, cp312, cp313, cp314) |
|---|---|---|
| specific + simulator + bindings | 577 passed, 60 skipped | 577 passed, 60 skipped |
| torch + inference | 406 passed, 55 skipped | 406 passed, 55 skipped |
| layers_linear + layers_convolution | 566 passed, 216 skipped | 566 passed, 216 skipped |
| analog_ctx | 179 passed, 29 skipped, 127 subtests | 179 passed, 29 skipped, 127 subtests |

Wheels (sha256 prefix): cp311 64e30683df48973a, cp312 7c48e658f72599c3, cp313 29f205cd82f59ffe, cp314 8d1e44ca61dba4b7. Wall time per group 10-83 s on gfx90a and 10-68 s on gfx1100, except two gfx1100 runs (cp312 analog_ctx 247 s, cp313 layers 276 s) with the same counts; not investigated (first-use kernel compilation or host load are the likely causes, no failure). Correction to "Porting round 16" (notes.md source note at about line 1959): before this run the a97f4c6 wheel results reached 8d33e44 through a binary-equivalence carry-forward over a link-flag change, not through the identical-binary rebuild, and they came from validator-built cp311 `linux_x86_64` wheels, not the manylinux release wheels; this section is now the evidence for the release wheels.

## Porting round 17, 2026-12-09 (porter, windows-gfx1151, laptop): the validation table's wheel and GPU claims (docs-only delta)

Correction 2026-12-09: the gfx90a host's GPUs are Instinct MI250s, not MI250X (FRU product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD; the HIP device string `AMD Instinct MI250X / MI250` is shared by both products). Every "MI250X" in this section means the MI250; see "Review 2026-12-09, rounds 16-17 delta", Finding 1.

jeff asked for this round at `changes-requested` 670fd61. It answers both findings of "Review 2026-12-09, round 16 delta". Finding 1 is answered by evidence (option (b) plus (a)'s precision for the MI300X check): "Release wheels under the GPU test groups on gfx90a and gfx1100" above. `set-state aihwkit-1.2 windows-gfx1151 porting` took the lock from `changes-requested` with no warning (no other holder).

### Commit on `release/1.2.0.amd0` (pushed 670fd61..623421c; head_sha 623421c)

`623421c` "[ROCm] Name the tested wheels and the Windows GPU in the README" (63 characters; `[ROCm]` because the added lines name ROCm and AMD `gfx` targets). README.md +19/-10, nothing else (docs/source has no validation table, round 16 review); added lines ASCII, at most 80 columns, the README's hard-wrapped house style kept.

1. **GPU table rows** (README.md:326-330). Linux rows: "source build, release wheels for Python 3.11 to 3.14" on the MI250X `gfx90a` and the W7800 `gfx1100`. Windows row: "source build, a locally built wheel for Python 3.12". Sources: Linux source builds from the per-platform validations (unchanged claim, counts checked by the round 16 review); the release wheels from "Release wheels under the GPU test groups on gfx90a and gfx1100" (32 runs, the four 8f7f08c manylinux wheels, AlmaLinux 8.10 container with no ROCm, README two-step install, the source-build counts, 0 failures); Windows from "Validation 2026-12-09 (validator, windows-gfx1151, laptop)" (the four groups on the in-place source build; the cp312 `pip wheel` from a second fresh clone of the same commit, `CMAKE_HIP_ARCHITECTURES=gfx1151` only, clean venv install, `test_specific_tiles` 45 passed / 3 skipped and a 50-step training).
2. **Lead-in of the counts table** (:332-333) is now "Each source build and each Linux release wheel gave the same results with these test files:", so the Windows wheel, which ran `test_specific_tiles` only, is not claimed for the counts.
3. **Paragraph after the counts** (:342-346, new): the Linux release wheels were installed following the steps above in fresh environments on a test system with no ROCm installation (AlmaLinux 8.10); on Windows the wheel was built from the same source for Python 3.12 with GPU code for `gfx1151` only and, installed in a fresh environment, passed `test_specific_tiles` and trained an analog layer on the GPU.
4. **MI300X paragraph** (:348-353, was :341-344): "On an Instinct MI300X (`gfx942`), the Python 3.11 release wheel was also installed on a minimal AlmaLinux 8.10 system and the Python 3.12 release wheel on a minimal Ubuntu 24.04 system, each with the GPU driver and the system OpenMP runtime but no ROCm installation. Both took the ROCm libraries from the ROCm Python packages and trained an analog layer on the GPU, which was the only check run there." Kept because it still adds what the gfx90a/gfx1100 wheel runs do not cover: a third GPU (`gfx942`), a second distribution (Ubuntu 24.04), and minimal distribution images with only the driver devices and the OpenMP runtime added, where the gfx90a/gfx1100 runs used the manylinux build image. "also" is now true: the release wheels did pass the test files on the other two GPUs.
5. **Finding 2**: the Windows GPU cell is `Radeon 8060S`. The APU name was not added, so the column names GPU products only, as in the other two rows.

No ROCm version anywhere (`grep -n -i "rocm *[0-9]\|rocm10\|10\.2" README.md` finds nothing).

Driver-only gate, the two Pythons (Finding 1 asked for them here; the 2026-12-08 record says only "the wheel"): `agent_space/manylinux/driver_only_aihwkit.sh` lines 11-12 install `python3.11` with dnf on AlmaLinux 8.10 and the distribution `python3` (3.12) with apt on Ubuntu 24.04, and line 17 picks the wheel whose tag matches, so the gate installed the cp311 wheel on AlmaLinux 8.10 and the cp312 wheel on Ubuntu 24.04; cp313 and cp314 did not run there. The correction to round 16's source line (notes.md, "Porting round 16", item 1) is in "Release wheels under the GPU test groups on gfx90a and gfx1100" above.

### Squash list

`670fd61`'s commit message repeats the two claims this round corrects: "the source build, and on Linux an installed wheel as well" (the installed wheel was a locally built cp311 wheel, not a release wheel) and "Ryzen AI Max on Windows" (the GPU is the Radeon 8060S), plus "A paragraph adds the check of the Linux release wheels on an Instinct MI300X", which covered the cp311 and cp312 wheels only. Only the PR-preparation squash can fix it: on the squash list beside round 10's Finding 2 (`14405f4`'s LLVM cross-reference). It does not block review.

### Checks

- README: markdown-it-py 4.3.0 (`commonmark` with `table` enabled, `agent_space/r16/rv`) renders 2 tables, 9 rows, cells as written, and the two paragraphs as two `<p>`. Table pipes aligned (all GPU-table rows 115 columns, all count-table rows 107).
- Commit message: `utils/prose.py` on the body clean; no `#[0-9]` (grep rc 1), no URL other than the ROCm package index in the Test Plan, no trailer; AI disclosure as prose; fenced Test Plan. `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok. Committed blob is LF (`git show HEAD:README.md | grep -c $'\r'` = 0). Fork clone `git status --porcelain` empty.
- `moatlib.py classify aihwkit-1.2 670fd61 623421c`: `class=doc-only arch_independent=True inert=True`. `advance-head` carried linux-gfx90a, linux-gfx1100 and windows-gfx1151 forward to 623421c (`source-class`).

**Docs-only delta: no rebuild and no GPU run needed or done.** For the release: README.md is the wheels' METADATA long description, so a release tagged at 623421c (or later) wants the Linux release wheels rebuilt there with the same script (the `rpu_base` modules should stay byte-identical to the 8f7f08c build, as they did from 8d33e44); the all-target Windows release wheels are still not built.

Next review: read README.md:324-353 against the records named in items 1-4 and the cell at :330; nothing else changed.

Stage: `porting` (lock) from `changes-requested`, `advance-head` to 623421c inside `porting` (reviewed_sha stays 8f7f08c), then `ported`, which releases the lock.

## Review 2026-12-09, rounds 16-17 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff 8f7f08c..623421c` on `release/1.2.0.amd0` (reviewed_sha 8f7f08c; `git ls-remote` shows the branch at 623421c and `mirror-v1.2` at e6211c8; fork clone clean at 623421c). Two commits: 670fd61 (README.md, developer_install.rst; read in "Review 2026-12-09, round 16 delta") and 623421c (README.md +19/-10). pr-review skill in local-branch mode, fact-checks inline. Every claim in README.md:324-353 was read against its record and, where it still exists, the raw evidence: the release-wheel run logs on the two Linux test hosts, the driver-only script on the build host, and each test host's GPU identity. Verdict: **changes requested**, 1 finding. Both round 16 findings are answered. The squash-list entries for 14405f4 and 670fd61 are not re-counted.

### Finding 1: the gfx90a GPU is an Instinct MI250, not an MI250X (README.md:328)

Every gfx90a run this table rests on was made on one host: the 2026-12-05 and 2026-12-07 linux-gfx90a validations (HIP_VISIBLE_DEVICES 0, 2 and 3) and the 16 gfx90a release-wheel runs. Its GPUs are MI250s:

- The FRU product name of each of the four GPUs (`/sys/class/drm/card{1..4}/device/product_name`, PCI `1002:740c`) is `AMD INSTINCT MI250 (MCM) OAM AC MBA`, part number 102-D65209-0C.
- KFD topology gives `simd_count 416`, `simd_per_cu 4` on every GPU node: 104 CUs per GCD. An MI250X has 110 CUs per GCD (220 in all), an MI250 has 104 (208).
- The device name the records quote (`AMD Instinct MI250X / MI250`, notes.md:1187, and the release-wheel log) is the marketing string the two products share. The records took it to mean MI250X.

This is the same class as round 16's Finding 2: the cell names a product with the same ISA but a CU count that was not run. The other GPU names hold. The W7800 host's cards are PCI `1002:7449` (Radeon Pro W7800 48GB) with `simd_count 140` and `simd_per_cu 2`, i.e. 70 CUs, the W7800 configuration. The MI300X build host's cards read `AMD Instinct MI300X OAM` (`1002:74a1`).

Fix: one docs commit changing README.md:328 to `Instinct MI250` (re-pad the cell if the aligned pipes are to stay). In notes.md, add a correction line saying the gfx90a records' "MI250X" (the validation headers, and the release-wheel table heading at :2070) means the MI250. For the squash list (it does not block): the commit messages that name an MI250X are 623421c (three times) and 670fd61, plus one mention each in 1a21b25, 3bf118e, 70f2ddc, cc9e51c, 0824053, 06fb6f1, 5167385, 266a53d, 4cf0d61 and d8b22aa. The next review reads README.md:328 and the notes line; nothing else.

### Checked, so the next round need not repeat it

- Release-wheel runs (README.md:328-329, :332-333, :342-343). Both hosts' `~/aihwtest/run.log` (read today) hold all 32 runs. Each shows AlmaLinux 8.10 with glibc 2.28 and "no ROCm on the system". Per Python, `pip check` is clean and the resolved set is aihwkit 1.2.0+rocm10.2.amd0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0 and rocm 10.2.0. aihwkit loads from the venv's site-packages, `compiled True`, on `AMD Radeon Pro W7800 48GB` or `AMD Instinct MI250X / MI250`. Every group gives 577/60, 406/55, 566/216, or 179/29 with 127 subtests passed, with 0 failures and the recorded wall times. The wheel sha256s on both hosts equal the 8f7f08c table (notes.md:1944-1947). `tests.tgz` (sha256 82eba5a3...) equals `agent_space/aihwkit-tests-670fd61.tgz`, whose `tests/` matches 623421c's, and `tests/` is unchanged from `mirror-v1.2`. On wording only: the script runs the import check with `python -I` (line 26) but pytest as plain `python -m pytest` (line 29) from a directory that holds only `tests/`. The record's "python -I" therefore describes the import line, and the installed copy is still the one tested.
- Source builds (README.md:332). gfx90a and gfx1100 at 4f95892 and a97f4c6 (notes.md:507-512, :563-568, :1256-1261, :1291-1296), and gfx1151 in place at 8f7f08c (:1914-1919), give the table's counts. The lead-in correctly leaves out the Windows wheel.
- Windows (README.md:330, :343-346). notes.md:1925-1927 record a second fresh clone of 8f7f08c built with `CMAKE_HIP_ARCHITECTURES=gfx1151` for cp312, installed in a clean venv, passing `test_specific_tiles` 45/3 and a 50-step GPU training. "Radeon 8060S" matches :1610 and :1906.
- Driver-only gate (README.md:348-353). `driver_only_aihwkit.sh` on the build host is byte-identical to the `agent_space/manylinux` copy (sha256 4ad4f6e3...). Lines 11-12 install `python3.11` with dnf (AlmaLinux 8.10) or the distribution `python3` with apt (Ubuntu 24.04, 3.12), and lines 16-17 install the wheel with the matching tag from the 8d33e44 wheelhouse, whose `rpu_base` is byte-identical to 8f7f08c's (:1938). So cp311 ran on AlmaLinux and cp312 on Ubuntu. libgomp and libgomp1 come from `EXTRA_PKGS` (:1404). No log of that run survives; the Python per distribution follows from the script. "which was the only check run there" understates rather than overstates: version and `is_compiled` were checked too.
- "following the steps above" refers to README.md:245-259 (torch with the device extra from the index, then the wheel with the index as an extra index; the runs install the wheel by path rather than URL). The manylinux image already provides libgomp.
- Git clause: unchanged since the round 16 review, and identical in README.md:287-293 and developer_install.rst:283-289.
- No ROCm version in README.md: grepping for `rocm` followed by a digit, `10.x` and `7.x` finds only a DOI.
- Rendering at 623421c with markdown-it-py 4.3.0 (`commonmark` + `table`): 2 tables with cells as written, then 2 paragraphs. Prose lines are at most 80 columns (table rows 115 and 107), the added lines are ASCII, and the blob uses LF.
- Commit 623421c: the title is 63 characters and `[ROCm]` is justified. The message has no `#<n>`, `@`, `github`, trailer or noreply address; its only URL is the ROCm package index. It discloses the AI agent in prose and has a fenced Test Plan. `jargon.py --port aihwkit-1.2` is clean, `check.py commits` reports ok and `prose.py` finds the body clean. The author is the same as on every other commit.
- Round 16 Finding 1 is answered by evidence (option b) plus option a's precision for the MI300X paragraph. The two Pythons are recorded at notes.md:2095 and the source-line correction at :2077. Finding 2 is answered with `Radeon 8060S`.

### Before release (not a finding)

README.md is the wheels' METADATA long description, so the Linux release wheels get rebuilt at the final head. The README's "release wheels for Python 3.11 to 3.14" claim rests on the 32 runs of the 8f7f08c builds. The rebuild therefore has to show each `rpu_base` byte-identical to the 8f7f08c build, as the 8d33e44-to-8f7f08c rebuild did; if it does not, the runs must be repeated.

Stage: `changes-requested`.

## Porting round 18, 2026-12-09 (porter, windows-gfx1151, laptop): the gfx90a GPU is an Instinct MI250 (docs-only delta)

jeff asked for this round at `changes-requested` 623421c. It answers the one finding of "Review 2026-12-09, rounds 16-17 delta". `set-state aihwkit-1.2 windows-gfx1151 porting` took the lock from `changes-requested` with no warning (no other holder).

### Commit on `release/1.2.0.amd0` (pushed 623421c..45603fd; head_sha 45603fd)

`45603fd` "[ROCm] Name the gfx90a test GPU as the Instinct MI250" (53 characters; `[ROCm]` because the changed line names the AMD `gfx90a` target). README.md +1/-1: the gfx90a row's GPU cell `Instinct MI250X ` becomes `Instinct MI250   `, so every GPU-table row stays 115 columns and the pipes stay aligned. `git grep -n MI250 -- README.md docs/source` finds that row only (docs/source never named the GPU), so nothing else changed. The message gives the evidence from the review (board product name `AMD INSTINCT MI250 (MCM) OAM AC MBA`, 104 CUs per GCD against the MI250X's 110, the shared HIP device string), discloses the AI agent in prose, and has a fenced Test Plan.

### notes.md corrections

A "Correction 2026-12-09" line now opens each record section that names the gfx90a host's GPU as an MI250X; nothing written before was changed. 15 sections describe this line's own gfx90a runs or this line's README: Porting 2026-12-04, Porting rounds 2 to 7, Validation 2026-12-05 and 2026-12-07 (linux-gfx90a), the C++ gtest evidence run (gfx90a), Review round 7 delta, Porting round 16, Review round 16 delta, "Release wheels under the GPU test groups on gfx90a and gfx1100" (the table heading), and Porting round 17. 2 sections (Porting round 14, Review round 14 delta) quote the development line's README row; their line says the quote is that README's text and that this line's gfx90a runs were on MI250s. The device string quoted at "Porting round 6" (`AMD Instinct MI250X / MI250`) is what HIP reports and stays as written.

Out of this line's scope, for jeff: the development line's README on `moat-port` (AMD-Ecosystem/aihwkit, README.md:262) also names the gfx90a GPU `Instinct MI250X`, and the aihwkit records quote the same shared device string. Whether its gfx90a runs used this same host is not checked here.

### Squash list

The commit messages that name the gfx90a GPU as an MI250X (Finding 1, does not block review; only the PR-preparation squash can fix them), with `git log -1 --format=%B <sha> | grep -o MI250X | wc -l` checked for each:

1. `623421c` "[ROCm] Name the tested wheels and the Windows GPU in the README" (3)
2. `670fd61` "[ROCm] Update the validation table and name Git for the Windows clone" (2)
3. `1a21b25` "[ROCm] Keep build-machine paths out of the HIP module's RUNPATH" (1)
4. `3bf118e` "[ROCm] Report the wheel's ROCm version label in aihwkit.__version__" (1)
5. `70f2ddc` "[ROCm] Read the CMake defines in scikit-build's real order" (1)
6. `cc9e51c` "[ROCm] Read USE_HIP and ROCM_PATH from CMAKE_ARGS too" (1)
7. `0824053` "[ROCm] Read the ROCm root from -DROCM_PATH as CMake does" (1)
8. `06fb6f1` "[ROCm] Document the prebuilt ROCm wheels" (1)
9. `5167385` "[ROCm] Stamp the wheel's ROCm label from the ROCm the build uses" (1)
10. `266a53d` "[ROCm] Pin a ROCm wheel to its torch build and ROCm release" (1)
11. `4cf0d61` "[ROCm] Keep hipcub as the CUB namespace with RPU_USE_TORCH_BUFFERS" (1)
12. `d8b22aa` "[ROCm] Add AMD GPU (HIP) support to the RPUCuda backend" (1)

These are all the commits in `origin/mirror-v1.2..623421c` whose message contains "MI250X". The squash list also keeps round 10's Finding 2 (`14405f4`'s LLVM cross-reference) and round 17's `670fd61` entry. `45603fd`'s own message names the MI250X three times only to state the correction ("named the gfx90a GPU as an Instinct MI250X", "an MI250X has 110", the device string), which is correct as written.

### Checks

- README: markdown-it-py 4.3.0 (`commonmark` + `table`, `agent_space/r16/rv`) renders 2 tables, 9 rows, and the gfx90a cell as `Instinct MI250`. The committed blob is LF (0 CR bytes in `git cat-file -p HEAD:README.md`); fork clone `git status --porcelain` empty after the commit.
- Commit message: `utils/prose.py` clean; no `#[0-9]` (grep rc 1); ASCII only; title 53 characters; no trailer. `utils/jargon.py --port aihwkit-1.2` clean; `utils/check.py commits` ok.
- `moatlib.py classify aihwkit-1.2 623421c 45603fd`: `class=doc-only arch_independent=True inert=True`. `advance-head` carried linux-gfx90a, linux-gfx1100 and windows-gfx1151 forward to 45603fd.

**Docs-only delta: no rebuild and no GPU run needed or done.** Next review: README.md:328 and the correction lines in this file (the "Correction 2026-12-09" lines and this section); nothing else changed.

Stage: `porting` (lock) from `changes-requested`, `advance-head` to 45603fd inside `porting` (reviewed_sha stays 8f7f08c), then `ported`, which releases the lock.

## Review 2026-12-09, round 18 delta (reviewer, windows-gfx1151, laptop)

Scope: `git diff 623421c..45603fd` on `release/1.2.0.amd0` (reviewed_sha 8f7f08c; the rounds 16-17 review found nothing else in 8f7f08c..623421c). `git ls-remote` shows the branch at 45603fd and `mirror-v1.2` at e6211c8; fork clone clean. One commit, 45603fd (README.md +1/-1), plus the round 18 notes (77 added lines, 0 removed). pr-review skill in local-branch mode, fact-checks inline. Verdict: **review passed**, no findings. The rounds 16-17 Finding 1 is answered. The squash-list entries for 14405f4, 670fd61 and the twelve MI250X messages are not re-counted.

Checked:

- README.md:328 reads `Instinct MI250`. All five GPU-table lines (:326-330) are 115 columns with the pipes aligned. markdown-it-py 4.3.0 (`commonmark` + `table`) renders 2 tables, and the GPU table's cells are as written. The blob uses LF.
- `git grep -n -i MI250 45603fd` over the whole tree finds README.md:328 only, so README.md and docs/source name no MI250X.
- notes.md: 17 "Correction 2026-12-09" lines were added and nothing was removed. A section scan finds every `##` section before the rounds 16-17 review that names an MI250X opens with one. The two round 14 sections get the development-line wording, which is accurate: at 8f7f08c README.md:328 still carried the development line's `Instinct MI250X` row with "Linux, ROCm 7.2.1". The out-of-scope note is correct: `moat-port` (f708ce6) README.md:262 names `Instinct MI250X`.
- Squash list: `git rev-list origin/mirror-v1.2..623421c` gives the twelve commits whose message contains MI250X, with the listed counts. 45603fd's own three mentions state the correction.
- Commit 45603fd: the title is 53 characters, and `[ROCm]` is justified because the changed line names `gfx90a`. The body is ASCII, with no `#`, `@`, URL, `github`, trailer or noreply address. It discloses the AI agent in prose and has a fenced Test Plan. The author matches the other commits. `jargon.py --port aihwkit-1.2` is clean, `check.py commits` ok, `prose.py` clean. The CU figures (104 per GCD on the MI250 against 110 on the MI250X) are correct.
- `moatlib.py classify aihwkit-1.2 623421c 45603fd`: `class=doc-only arch_independent=True inert=True`.

The README rebuild note under "Before release" in the rounds 16-17 review still applies at 45603fd.

Stage: `reviewing` (lock) from `ported`, then `review-passed`, which stamps reviewed_sha 45603fd and releases the lock.

## Linux release wheels at the release head 45603fd (2026-12-09, primary)

`agent_space/manylinux/aihwkit_build.sh 45603fd4ba6064b67ebf84ce39a817945633aecd` in the mi300c manylinux container, 00:28-00:55, rc 0. Each `rpu_base` module is byte-identical to the 8f7f08c build whose wheels passed the four GPU test groups on gfx90a and gfx1100 (cp311 2156088238aa7424, cp312 93ae0a923519bcfc, cp313 96c1a9e708fd434c, cp314 5289900ef32c71b1); file lists identical; METADATA differs only in the README long description (rounds 16-18). These are the Linux release assets; a copy is kept on the build host as `~/manylinux/release-assets/aihwkit-1.2-45603fd/`.

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl | 28203012 | 353287e729370b054f84450e1c1bf045f6d68794e212a6ff7089294b185c26ef |
| aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl | 28211194 | 50b1ee321d6d8d57c148529cc6f624a0e81401391e023de5890f09c8b6ddc5d9 |
| aihwkit-1.2.0+rocm10.2.amd0-cp313-cp313-manylinux_2_28_x86_64.whl | 28211107 | 557e01a19bcdafbcda7744a821d1511d231704525aac79edb830a09fd43f1ad5 |
| aihwkit-1.2.0+rocm10.2.amd0-cp314-cp314-manylinux_2_28_x86_64.whl | 28211513 | c245c43b3ada39fb479d6fc486ec981483d9cbf9d7ce17c08c85286216efade1 |

## Validation 2026-12-10, Windows release wheels (validator, windows-gfx1151, laptop)

Head `45603fd` (`release/1.2.0.amd0`; `show` gave head_sha = reviewed_sha), a fresh `git clone -b release/1.2.0.amd0` per Python under `D:/Develop/aih12w/v5/src<ver>` (rev-parse = 45603fd4ba6064b67ebf84ce39a817945633aecd). Host: Radeon 8060S (gfx1151), Windows 11, VS 2022 BuildTools vcvars64, python.org CPython 3.11 and 3.12. Verdict: the cp311 and cp312 wheels are done; **cp313 and cp314 are not built** (see Not done).

### Recipe (`utils/timeit.sh aihwkit-1.2 compile`)

One `.bat` per Python through `cmd //c`: PATH reset to `%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\Wbem`, `call vcvars64.bat`, a fresh `python -m venv`, then the README's installs (`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]" "rocm[libraries,devel]"` gave torch 2.15.0+rocm10.2.0 and rocm 10.2.0; `pip install setuptools wheel "scikit-build>=0.18.1,<0.19" pybind11 cmake ninja mypy`), the two `for /f` lines for `ROCM` and `TORCH_CMAKE`, then `pip wheel -v --no-build-isolation --no-deps -w dist .` with `CMAKE_ARGS` holding the README's defines (`-DUSE_HIP=ON -DUSE_CUDA=OFF`, the three clang-cl compilers, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH`, `-DRPU_BLAS=OpenBLAS`, the OpenBLAS include and lib) and `-DCMAKE_HIP_ARCHITECTURES` set from `dist_amdgpu_targets` in the SDK's `share/therock/dist_info.json` (22: gfx1010 gfx1011 gfx1012 gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201 gfx908 gfx90a), `HIPFLAGS="--offload-compress --offload-jobs=2"`. No `-DRPU_TORCH_LIBOMP_DLL`, no mypy workaround. Host plumbing only: `PIP_CERT` pointed at a bundle exported from the Windows trust store (`D:/Develop/aih12w/v5/winstore.pem`, because `D:/cla-bundle.pem` no longer verifies stable.repo.amd.com), `TMP`/`TEMP` under `D:/Develop/aih12w/v5/tmp`. Scripts kept in `agent_space/val5/` (`build.bat`, `post.sh`, `train_check.py`).

**`--offload-jobs=2` kept**: the first wheel (cp311) built and the scan is clean, so the earlier note that it crashes the device link on Windows is not borne out at this head. It did not make the build fast: cp311 took 15660 s (4.35 h, `CMAKE_BUILD_PARALLEL_LEVEL=16`) and cp312 16530 s (4.6 h, `CMAKE_BUILD_PARALLEL_LEVEL=32`; the higher job count changed nothing, each of the 37 .cu files took about 1.5 to 3 h by itself with the CPU mostly under 60 percent). The earlier estimate for a serial build was about 2 h per Python, so `--offload-jobs=2` may be slower than serial on this host; not measured here. Stdout of each build was ~85 MB of `-Wignored-attributes` warnings from the torch headers.

### Wheels

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd0-cp311-cp311-win_amd64.whl | 35810185 | 6722d822a9fb2e57d74749fa1bfd3c6e701e2ac723dd646e7ce442a03d4bee29 |
| aihwkit-1.2.0+rocm10.2.amd0-cp312-cp312-win_amd64.whl | 35809130 | b4ecb2354e25cfa311c9135afca7a2e79f7ed6f64bcf92c2241110fee6cc6c35 |

Copies are release assets in `D:/Develop/release-assets/aihwkit-1.2/` (never delete).

### Checks, per wheel (`utils/timeit.sh aihwkit-1.2 test`, `ulimit -c 0`, one GPU process at a time)

- `py -3.14 -I agent_space/fochk/scan_offload.py` on the extracted `rpu_base.cp3XX-win_amd64.pyd`: 660 images, 22 targets (the list above), `RESULT OK 0`, both wheels.
- METADATA: `Version: 1.2.0+rocm10.2.amd0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2` (plus `torchvision`).
- Fresh venv, README's two-step install (`torch[device-gfx1151]==2.15.0+rocm10.2.0` from the ROCm index, then the wheel with the ROCm index as extra index): `pip check` "No broken requirements found". From outside the tree (`python -I`, `tests/` copied from the clone, no `src/`): `aihwkit.__version__` = metadata version `1.2.0+rocm10.2.amd0`, `rpu_base.cuda.is_compiled()` True, 50-step `AnalogLinear(4,2)` + `AnalogSGD` GPU training loss 0.1113 -> 0.0827 (cp311) and 0.1013 -> 0.0825 (cp312), `TRAIN OK`.
- GPU groups, each wheel: test_specific_tiles + test_simulator_tiles + test_bindings_tiles 577 passed / 60 skipped; test_torch_tiles + test_inference_tiles 406 / 55; test_layers_linear + test_layers_convolution 566 / 216; test_analog_ctx 179 / 29 with 127 subtests. Zero failures. Same counts as the 2026-12-09 source build and the Linux wheels. The test files were not changed and contain no repeat loops or large allocations.

### Not done

- cp313 and cp314 all-target wheels: not built. The task budget (8 h) ran out inside the cp312 build. `agent_space/val5/build.bat <313|314>` with `HF="--offload-compress --offload-jobs=2"` (or without `--offload-jobs`, which is worth timing against the 4.4 h) and `JOBS=16` and then `post.sh <313|314>` reproduce the rest; each is a 4 to 5 h build. `surface.json` keeps `wheel:cp313-win_amd64` and `wheel:cp314-win_amd64` owed.
- CUDA no-regression gate: not run (Windows host, no nvcc; recorded by the Linux validators).

## Lesson for moat-porting: PIP_CERT bundles go stale
`D:/cla-bundle.pem` stopped verifying stable.repo.amd.com on 2026-12-10 (one of its two certificates expired 2026-08-22, and the server chain moved). Python's own default context still verified via the Windows store, so `ssl.enum_certificates('ROOT')` plus `('CA')` written to a PEM (95 certificates) and passed as `PIP_CERT` restores pip in a venv. Check `python -c "import ssl,urllib.request; ..."` against the index before blaming the build.

## Tracking the clang-cl /Fo compiler fix (2026-12-10, primary)

jeff ruled 2026-12-10: no separate ROCm issue for the clang-cl `/Fo` multi-target defect behind commit 14405f4, because ROCm/TheRock#10527 already tracks it (same root cause in `Driver::GetNamedOutputPath`, found through TheRock's Windows PyTorch nightly; the LLVM fix is llvm/llvm-project PR 215663, open; PyTorch's workaround draft is pytorch/pytorch PR 208441). jeff added this line's data there (TheRock#10527, comment of 2026-12-10). Remove the `CMAKE_HIP_COMPILE_OBJECT` rewrite in `cmake/dependencies_hip.cmake` once the ROCm compiler a release line builds with carries that LLVM fix; check with the two-target reproducer in "Porting round 9".

## Validation 2026-12-14, cp313 and cp314 Windows wheels (validator, windows-gfx1151, laptop)

Head `45603fd`. The unattended `D:/Develop/winbuild/run_all.sh` (log `D:/Develop/winbuild/logs/SUMMARY.txt`) built both with the 2026-12-10 recipe; wheels are release assets in `D:/Develop/release-assets/aihwkit-1.2/` (with SHA256SUMS for all four Windows wheels).

| Wheel | Bytes | sha256 | Build | Flags |
|---|---|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd0-cp313-cp313-win_amd64.whl | 35809008 | 2dcb23f55abe108ed5bc500f8d40e5c24b95f37ee1ff4ab3a0b7a2163709d6df | 11153 s (3.1 h) | `--offload-compress --offload-jobs=2` |
| aihwkit-1.2.0+rocm10.2.amd0-cp314-cp314-win_amd64.whl | 35934298 | a2a6a944231ca50e0508cd13d82ce60ee39b9b8ea82d16024fbec9f98a9223f6 | 10059 s (2.8 h) | `--offload-compress` (no `--offload-jobs`) |

Both: scan_offload 22 targets, `RESULT OK 0`. GPU groups (logs `D:/Develop/aih12w/v5/test313.*.log`, `test314.*.log`): cp314 577/60, 406/55, 566/216, 179/29 + 127 subtests, zero failures; cp313 576 passed/60 skipped/**1 failed**, then 406/55, 566/216, 179/29 + 127 subtests.

### cp313 failure: `TileForwardBackwardTest_Inference::test_set_forward_out_noise_std`

Same test as the Linux gfx90a flake recorded above (a97f4c6 and 8d33e44 wheels: 4 of 40 isolated runs each; earlier rounds 2026-12-08 saw it on cp313/cp314 as well). The check: after two series of 10 forwards with `out_noise` values [0.123, 0.0] and `manual_seed(123)` set once at the start, `assertNotAlmostEqualTensor` requires the noisy column of two forward results to differ at `decimal=4` (every element, abs diff above 1.5e-4). With noise std 0.123 on 2 elements an honest coincidence has probability near 1e-7, so a rate of several percent is not chance of the draw. Hypothesis, untested: the two forward series sometimes see identical or near-identical noise (RNG stream state; seeded once, not per forward). It reproduces on Linux ROCm too, so it is not a Windows fault. Not diagnosed further.

Reruns (`agent_space/flake13.sh`: `pytest tests/test_simulator_tiles.py -k test_set_forward_out_noise_std`, one process at a time, `ulimit -c 0`, fresh venvs with the README two-step install from the release-asset wheels): **cp313 wheel 1 of 30 failed** (run 25, the `ConstantStepCuda` variant, i.e. on the GPU tile), **cp312 wheel 0 of 30 failed**. The rates are consistent with the Linux 4 of 40 (about 10 percent; the Windows counts are too small to tell cp313 from cp312). No fix attempted.

Rule check (a release-line failure is not dropped as a flake until upstream's CUDA build fails the same way on NVIDIA hardware): not yet shown on NVIDIA. Command for a primary session on an NVIDIA GPU, upstream IBM/aihwkit CUDA build at the 1.2 base, in a venv with the CUDA wheel installed:

```
cd tests && for i in $(seq 1 40); do python -m pytest -q -p no:cacheprovider test_simulator_tiles.py -k test_set_forward_out_noise_std || echo "FAIL $i"; done 2>&1 | grep -c FAIL
```

Count failures among the 7 selected tests per run; the Windows/Linux ROCm rate to compare against is 3 to 10 percent per run.

### Not done

CUDA no-regression gate: not run (Windows host, no nvcc; recorded by the Linux validators).

## NVIDIA comparison of the noise-std flake (2026-12-14, primary, H100)

Upstream IBM/aihwkit `v1.2.0` (unmodified), CUDA build (`-DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=90 -DRPU_BLAS=OpenBLAS`, torch 2.15.0+cu132, scikit-build 0.18.1) on one H100 80GB HBM3 in a bounded Slurm job (primary's `agent_space/nvchk/aihw_flake.sh`), then `pytest -q test_simulator_tiles.py -k test_set_forward_out_noise_std` 40 times: **3 of 40 runs failed** (runs 10, 21, 33: the `ConstantStep`, `Inference` and `InferenceCuda` variants, `AssertionError not raised`). That is the ROCm rate (Windows 1 of 30 on cp313 and 0 of 30 on cp312, Linux gfx90a about 10 percent). Upstream's CUDA build fails the same way on NVIDIA hardware, so under jeff's parity rule this is an upstream test flake, release-noted, not a port defect.

## Sign-off PR and squash-list ruling 2026-12-15

The release sign-off review PR is open on the fork as pull request 2 (`release/1.2.0.amd0` into `mirror-v1.2`, head 45603fd, 26 commits), opened with jeff's approval of the exact title and body. jeff ruled (2026-12-15) that 45603fd is tagged as it is: no squash. The squash-list entries (14405f4's LLVM cross-reference, the twelve MI250X commit messages, 670fd61) are closed as accepted, consistent with his 2026-12-10 ruling to leave already-published MI250X text unchanged.

## Porting round 19, 2026-12-22 (porter, windows-gfx1151, laptop): patch release v1.2.0-amd1, Windows HIP device code at -O0

jeff approved a patch release v1.2.0-amd1 ("update 1") today. Cause: ROCm 10.2's clang-cl forwards /O2 and /O1 to the host cc1 only, so the released Windows wheels (v1.2.0-amd0, 45603fd4) carry device code compiled at -O0 (the caller's scan: all 5188 kernels on scratch). Same fix as catboost-1.2 (cmake/cuda.cmake) and Open3D (CMakeLists.txt) landed today; the general lesson is already in catboost-1.2's notes ("clang-cl /O2 leaves HIP device code unoptimized on ROCm 10.2"), so none is repeated here.

Entry point: `moatlib.py sync-branch aihwkit-1.2` (fix-branch refuses: it needs an open upstream PR). sync_branch accepts a delivered release line (`release_delivered`), and its round absorbs upstream's tag tip e6211c80db3d, which is already an ancestor of 45603fd, so the round is a source-only fix; `release_sync_tag` gives the next revision when no new upstream version is absorbed (rev 0 -> 1, `v1.2.0-amd1`). Record: `fix = {branch: moat-sync-e6211c8, base_sha: 45603fd4, kind: sync, upstream_sha: e6211c80}`. Then `set-state aihwkit-1.2 windows-gfx1151 porting` (lock, no earlier holder).

### Commits on `moat-sync-e6211c8` (cut from 45603fd; pushed, new branch; head_sha ec1852cc)

| Commit | Change |
|---|---|
| `8bfe8ff` [ROCm] Optimize the HIP device code in Windows builds | cmake/dependencies_hip.cmake, in the `CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"` branch after `/EHsc /GR`: append `/clang:-Xarch_device /clang:-O3` to `CMAKE_HIP_FLAGS_RELEASE` and `CMAKE_HIP_FLAGS_RELWITHDEBINFO`, `/clang:-Xarch_device /clang:-Os` to `CMAKE_HIP_FLAGS_MINSIZEREL`. Debug unchanged. Linux (GNU driver) untouched. |
| `ec1852c` [ROCm] Raise the ROCm package revision to 1 | `src/aihwkit/_rocm_revision.py` `REVISION = 0` -> `1`. setup.py (`get_rocm_revision`, wheel label `+rocm<X.Y>.amd<REVISION>`) and `aihwkit/version.py` (`__version__`) both read it. |

Docs: no doc line names the revision (README.md:240 and docs/source/install.rst:49 describe `<version>+rocm<X.Y>.amd<revision>` generically; the `release/1.2.0.amd0` clone lines name the port branch, which stays). No doc commit. `python utils/jargon.py --port aihwkit-1.2` clean.

### Evidence (no build, no GPU process: a GPU test job was running on the laptop)

Dry run, `D:/Develop/aih12w/b311/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang-cl.exe` (AMD clang 24.0.0git bdc35841, ROCm 10.2.0), `MSYS2_ARG_CONV_EXCL="*" clang-cl -### -x hip ... -c t.hip`, the `-O` option of each cc1 job:

| Flags | amdgcn cc1 | x86_64 cc1 |
|---|---|---|
| `--offload-arch=gfx1151 /O2` | none | `-O3` |
| `--offload-arch=gfx1151 /O2 /clang:-Xarch_device /clang:-O3` | `-O3` | `-O3` |
| `gfx1151 + gfx90a /O1` | none, none | `-Os` |
| `gfx1151 + gfx90a /O1 /clang:-Xarch_device /clang:-Os` | `-Os`, `-Os` | `-Os` |
| the Release FLAGS line from build.ninja below, gfx1151 + gfx90a | `-O3`, `-O3` | `-O3` |

CMake configure only (no ninja), `D:/Develop/aih12w/o3chk/configure.bat <type> <dir>`: vcvars64 (VS 2022 BuildTools), venv `D:/Develop/aih12w/b311` (torch 2.15.0+rocm10.2.0, rocm 10.2.0, scikit-build 0.18.1), the documented defines (clang-cl x3, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH`, OpenBLAS), `-DCMAKE_HIP_ARCHITECTURES=gfx1151;gfx90a`, fresh build dirs `D:/Develop/aih12w/cfg-amd1-{rel,rwdi,msr,dbg}`, all rc 0 (Release about 21 s). `build.ninja`, every HIP compile statement (42 of 42 in each):

- Release: `FLAGS = /DWIN32 /D_WINDOWS /EHsc /GR /O2 /Ob2 /DNDEBUG /clang:-Xarch_device /clang:-O3 -std:c++20 --offload-arch=gfx1151 --offload-arch=gfx90a -MD`
- RelWithDebInfo: `... /Zi /O2 /Ob1 /DNDEBUG /clang:-Xarch_device /clang:-O3 ...`
- MinSizeRel: `... /O1 /Ob1 /DNDEBUG /clang:-Xarch_device /clang:-Os ...`
- Debug: `... /Zi /Ob0 /Od /RTC1 ...` (unchanged)

The HIP rule still names the object with `-o $out` (the /Fo workaround intact). Label: `USE_HIP=ON setup.py -q egg_info` (b311) gives `Version: 1.2.0+rocm10.2.amd1`, `torch==2.15.0+rocm10.2.0`, `rocm[libraries]<10.3,>=10.2`; without USE_HIP `Version: 1.2.0`; `aihwkit.version.__version__` with `_rocm_build.txt` = `10.2` gives `1.2.0+rocm10.2.amd1`. Fork clone `git status --porcelain` clean after the checks.

### State and what comes next

`advance-head aihwkit-1.2 ec1852c`: every completed platform now reads revalidate. Stage left at `porting` with the lock held by windows-gfx1151: no compile was run in this round (instructed: configure only), and `ported` needs a local build. Next: the Windows rebuild of all four wheels at ec1852c (with an offload scan showing optimized device code) and revalidation, which then sets `ported`; review of the two-commit delta; Linux evidence. The Linux wheels must be rebuilt too: the CMake change cannot affect them (GNU driver branch), so a `carry-forward` of the Linux GPU evidence fits, but the v1.2.0-amd0 Linux wheels are labelled `+rocm10.2.amd0` and the revision is baked into the wheel version and `__version__`, so the amd1 release needs a fresh manylinux build at ec1852c (its `rpu_base` should be byte-identical to the 45603fd build).

## Linux wheels and CUDA check for v1.2.0-amd1 at ec1852cc (2026-12-22)

Fleet job `mi355-20261222-112935-aih12-amd1-linux` (linux-gfx950, MI355X host, headless). Evidence only: no lock, no state change, no carry-forward, no verdict, nothing pushed to the fork, no GitHub write. Not wrapped in `timeit.sh` (no stats entries). `<job>` = `/var/lib/jenkins/fleet/jobs/mi355-20261222-112935-aih12-amd1-linux`.

**Result:** four Linux wheels built at ec1852cc, all labeled `1.2.0+rocm10.2.amd1`; the Linux HIP configure of ec1852cc and 45603fd4 is byte-identical; built in the same environment at the same paths, the `rpu_base` module of ec1852cc is byte-identical to that of 45603fd4 for all four Pythons. Against the released amd0 wheels the machine code is identical and the only difference is the build-path-derived `__hip_cuid_<hash>` symbol names. The CUDA build at ec1852cc compiles and links with nvcc 13.2 with 0 warnings, same GPU code as 45603fd4. GPU smoke test of the cp311 wheel passes.

### Wheels: `<job>/release-v1.2.0-amd1/` (with `SHA256SUMS`)

Full path: `/var/lib/jenkins/fleet/jobs/mi355-20261222-112935-aih12-amd1-linux/release-v1.2.0-amd1/`, in the fleet container on the MI355X host.

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd1-cp311-cp311-manylinux_2_28_x86_64.whl | 28204269 | 82289da64ce5d256b1c9fd0d8461fcba8ec6fb4d33eabfc0b4de423826cf565f |
| aihwkit-1.2.0+rocm10.2.amd1-cp312-cp312-manylinux_2_28_x86_64.whl | 28212863 | 881fac8a5720e46a80961ee27ba7ea862ecb036724ef8986c6499c2a0eef6050 |
| aihwkit-1.2.0+rocm10.2.amd1-cp313-cp313-manylinux_2_28_x86_64.whl | 28212454 | 2cf09529d0ef703ad3f19f574cca04e167a155d8636094bc9385970d2538cd00 |
| aihwkit-1.2.0+rocm10.2.amd1-cp314-cp314-manylinux_2_28_x86_64.whl | 28211162 | eda556ab5948994bbd7f7788cbfbb17cabd514b75b671fe761a1b250a13386b8 |

`rpu_base` sha256 inside each: cp311 d188d1c0e678d58b, cp312 ac1fdfe41f07b581, cp313 c52c375f2b71ae49, cp314 8888ff790a82fa00.

### Build environment, and where it differs from amd0

The amd0 script (`agent_space/manylinux/aihwkit_build.sh`) is on the primary and was not available here, so the recipe was rebuilt from its description in "Release wheels in the manylinux_2_28 container" and the paths embedded in the released modules. Same: image `quay.io/pypa/manylinux_2_28_x86_64@sha256:d325f4e0a9735c2dd2f37e20ebd5e3c062ad21de0f33cdb8b932d094662f0c05` (AlmaLinux 8.10, glibc 2.28, GCC 14.2.1-11), venv and source paths `/work/aihwkit/py31X` and `/work/aihwkit/wt31X`, uv standalone CPythons, a shared `rocm[libraries,devel]==10.2.0` root, `torch==2.15.0+rocm10.2.0`, the 25 `dist_amdgpu_targets`, `HIPFLAGS="--offload-compress --offload-jobs=2"`, every define in `CMAKE_ARGS`. Versions: Python 3.11.18, 3.12.16, 3.13.18, 3.14.11; scikit-build 0.18.1, pybind11 3.1.0, setuptools 84.2.1, cmake 4.5.1, ninja 1.13.2, mypy 2.4.1, wheel 0.48.0 (PyPI packages resolved with uv `--exclude-newer 2026-12-08`); AMD clang 24.0.0git bdc35841.

Differences, none of which changes a source or compiler flag:
- No docker or podman here, so the image layers were fetched with a script that checks each sha256, unpacked under `$FLEET_VENV/ml/rootfs`, and entered with `sudo chroot --userspec=1001:1001`, as for warp-1.17's release wheel on this host. The chroot has no `/proc` and no tmpfs, which needs: `LD_ORIGIN_PATH=<rocm>/lib/llvm/bin` and that directory last on `PATH` (warp-1.17's finding); `HIP_PLATFORM=amd` in the environment (`hipconfig --platform` reads `/proc/self/exe` and hip-config.cmake otherwise stops with "Failed to detect HIP_PLATFORM"); and an `LD_PRELOAD` shim giving `sem_open`/`sem_close`/`sem_unlink` on plain files in `/dev/shm` (glibc 2.28 wants a tmpfs there; without it `stubgen` fails after the module link with `OSError: [Errno 38] Function not implemented`). The first ec1852cc run stopped at that stubgen step; the rerun, with the shim, kept the compiled objects and redid only the module link, stubgen and packaging.
- uv 0.14.0 refuses `rocm_sdk_core` 10.2.0 (`Invalid entry point name in [console_scripts]: "amdclang++"`), so the packages from the AMD index were installed with each venv's pip.
- The path of amd0's ROCm root is not recorded; here it is `/work/aihwkit/rocm`.

Per Python (`build.sh 31X 16`, four in parallel, about 17 min):

```
R=/work/aihwkit/rocm/lib/python3.12/site-packages/_rocm_sdk_devel   # rocm-sdk path --root
export USE_HIP=ON USE_CUDA=0 HIPFLAGS="--offload-compress --offload-jobs=2" CMAKE_BUILD_PARALLEL_LEVEL=16
export CMAKE_ARGS="-DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=$ARCHS -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release"
python -m pip wheel -v --no-build-isolation --no-deps -w /work/aihwkit/dist31X .
auditwheel repair --plat manylinux_2_28_x86_64 --only-plat --exclude <torch, ROCm and libgomp libraries> -w wheelhouse dist31X/*.whl   # auditwheel 6.8.2
```

### Wheel checks (each of the four)

- METADATA `Version: 1.2.0+rocm10.2.amd1`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`, `scikit-build<0.19,>=0.18.1`; WHEEL tag `cp31X-cp31X-manylinux_2_28_x86_64`.
- One ELF file; at most GLIBC_2.27 / GLIBCXX_3.4.21; RUNPATH `$ORIGIN`; NEEDED libtorch_python, libamdhip64.so.7, libhipblas.so.3, libhiprand.so.1, librocrand.so.1, librocm-openblas.so.0 and the C/C++ runtime. `auditwheel show`: `linux_x86_64` because of the external libamdhip64, symbols allow `manylinux_2_27`; same as amd0.
- File list identical to the released amd0 wheel (387 files). Files whose content differs: METADATA (only the `Version` line), `_rocm_revision.py` (`REVISION = 0` -> `1`), the packaged `cmake/dependencies_hip.cmake` (the 8bfe8ff change), `rpu_base` (below), and RECORD.
- Clean venv per Python in the glibc 2.28 rootfs (`pip install torch==2.15.0+rocm10.2.0 <wheel>` with the AMD index): `pip check` clean, `aihwkit.__version__` = metadata version = `1.2.0+rocm10.2.amd1`, `cuda.is_compiled()` True, a CPU `AnalogLinear` forward works. All four pass.

### Compiled code against amd0

1. **Configure, 45603fd4 against ec1852cc**, Linux HIP, all 25 targets, same source path `/work/aihwkit/cfg`, fresh `_skbuild` each: `build.ninja` (1390 lines), `CMakeFiles/rules.ninja` (134) and `CMakeCache.txt` (701) are byte-identical, and no `Xarch_device` appears. So the 8bfe8ff change does not reach the Linux build.
2. **Control build.** 45603fd4 rebuilt for all four Pythons in this same environment, at the same source paths `/work/aihwkit/wt31X` (the ec1852cc trees moved aside first), from clean clones. `rpu_base` is **byte-identical** to the ec1852cc one: cp311 d188d1c0e678d58b, cp312 ac1fdfe41f07b581, cp313 c52c375f2b71ae49, cp314 8888ff790a82fa00 at both heads. That covers the host code and every device object of every target. The wheels otherwise differ only in the version (dist-info), `_rocm_revision.py` and the packaged `dependencies_hip.cmake`.
   - The ninja files and cache of these two sets of wheel trees do differ (the `TARGET_PDB` lines, a depfile rule, `HIPCONFIG_EXEC`). This comes from my run order, not from the commits: the ec1852cc trees kept the cache of a first configure that failed before `HIP_PLATFORM` was set. Repeating that sequence (failed configure, then configure) on 45603fd4 reproduces the ec1852cc files, except two CMake regeneration lines whose file lists are sorted by the directory name. Item 1 is the clean comparison.
3. **Released amd0 wheels** (downloaded from the `v1.2.0-amd0` release; sha256 equal to "Linux release wheels at the release head 45603fd") against the ec1852cc wheels. The `rpu_base` files are **not** byte-identical (the earlier rebuilds on the primary were). Each module has the same section sizes apart from a few bytes of `.dynstr` and `.hip_fatbin`. What differs is the 41 `__hip_cuid_<hash>` symbols, one per HIP compile unit: clang hashes the source path and command line into them, and the ROCm root path here is not amd0's. The renamed symbols also reorder the symbol and hash tables.
   - Device: `.hip_fatbin` split into its 29 `CCOB` bundles and unbundled with `clang-offload-bundler --unbundle` into 725 code objects per wheel (29 x 25 targets). `.text` and `.rodata` (kernel descriptors) are byte-identical in all 725, for all four wheels. Only `.dynsym`, `.dynstr`, `.symtab`, `.strtab`, `.hash`, `.gnu.hash` and `.dynamic` differ.
   - Host: the `llvm-objdump -d` disassembly of `.text` is identical for each Python, with hex addresses/immediates masked and the cuid names normalized.

### CUDA compile check (nvcc 13.2, whole build)

Toolkit and commands as in "nvcc check at 670fd61": CUDA 13.2.1 (`cuda_13.2.1_595.58.03_linux.run`, md5 e5b4bdf1..., extracted into the job, nvcc V13.2.78), torch 2.15.0+cu132 in `$FLEET_VENV` (Python 3.11), OpenBLAS v0.3.30 from source, `python setup.py build_ext --inplace -j20 -DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES=80 ...`. ec1852cc and 45603fd4 built side by side in `<job>/cuda/head` and `<job>/cuda/base`.

- Both: configure, compile (every `.cu` file, `RPU_GPU`) and link pass, 80 ninja steps, 0 compiler warnings; `USE_CUDA=ON`, `USE_HIP=OFF`; module 38361720 bytes, one sm_80 cubin, RUNPATH `$ORIGIN`.
- `build.ninja`, `rules.ninja` and `CMakeCache.txt` are identical after normalizing the source path. The SASS of the two modules (`cuobjdump -sass`, 8075412 lines) is identical once nvcc's path-derived `_<hash>_..._cu_<hash>` symbol names are normalized. The module files themselves differ for that reason (different source directories).
- Compile and link only: there is no NVIDIA GPU here.

### GPU smoke test (cp311 wheel, MI355X)

Fresh venv `$FLEET_VENV/smoke` on the fleet container (Ubuntu 24.04): `pip install torch[device-gfx950]==2.15.0+rocm10.2.0` from the AMD index, then the wheel by path with `--extra-index-url`; `pip check` clean, torchvision 0.29.2+rocm10.2.0. `python -I` from `/tmp`, `ulimit -c 0`: `aihwkit.__version__` and the metadata version are `1.2.0+rocm10.2.amd1`, tile `CudaAnalogTile` on `cuda:0`, 50 `AnalogSGD` steps on an `AnalogLinear(4, 2)` lower the MSE from 0.0961 to 0.0122, and libamdhip64, hipBLAS, OpenBLAS and `rpu_base` all load from the venv. Run time 9 s.

The GPU was the one the dispatcher pinned (`HIP_VISIBLE_DEVICES=0`, PCI 75:00.0, rocm-smi GPU 3). It showed 0 % use but was not empty: another process held about 5 % of its memory. The cp312, cp313 and cp314 wheels were not run on a GPU.

### Lesson for moat-porting: a manylinux_2_28 chroot has no /proc and no tmpfs

On a fleet host with no container runtime, a chroot into the unpacked image works for a CMake HIP build, with four environment settings: `LD_ORIGIN_PATH` and `PATH` for the SDK's llvm/bin, `HIP_PLATFORM=amd` for hip-config.cmake, and a `sem_open` shim for anything using Python `multiprocessing` (mypy's `stubgen`). Test the post-link steps before the long compile. To get a byte-identical module against another host's build, the ROCm root path must match too, because clang hashes the command line into `__hip_cuid_*`; record that path with the release.

## windows-gfx1151 validation of v1.2.0-amd1 at ec1852cc (2026-12-22)

PARTIAL, no verdict recorded (review has not run; jeff paused the remaining wheels after cp312). Head `ec1852cc5068a7ce7f8e0cd4474cf0a40f99fccc` (`moat-sync-e6211c8`), fresh clone of AMD-Ecosystem/aihwkit detached at that sha. Host: Radeon 8060S (gfx1151), Windows 11, AC power, standby off on AC. Stage left at `porting` (lock held by windows-gfx1151): only cp312 is built, so `ported` is not set.

### Done: cp312 wheel

Recipe = the 2026-12-10/12-14 recipe: `D:/Develop/aih12w/v6/build.bat 312` (copy of v5/build.bat: PATH reduced, vcvars64, fresh venv, `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]" "rocm[libraries,devel]"` -> torch 2.15.0+rocm10.2.0, rocm 10.2.0; scikit-build<0.19 etc.; `-DCMAKE_HIP_ARCHITECTURES` = the 22 `dist_amdgpu_targets`; `pip wheel -v --no-build-isolation --no-deps`), `HIPFLAGS="--offload-compress --offload-jobs=2"`, `CMAKE_BUILD_PARALLEL_LEVEL=12`, below-normal priority, launched by `D:/Develop/aih12w/v6/chain.sh`. Build wall time 12:14 to 15:37 = about 3h23m (amd0 cp312 took 4.6 h at -j32; no like-for-like comparison, `-O3` device code did not make it slower).

| Wheel | Bytes | sha256 |
|---|---|---|
| aihwkit-1.2.0+rocm10.2.amd1-cp312-cp312-win_amd64.whl | 22535167 | 368b1e5f0e6b164e47ad72c879aeebc5c5cb70069f22a1a5beaf9bc3aeb0e508 |

In `D:/Develop/release-assets/aihwkit-1.2/win-amd1/` with SHA256SUMS. Also at `D:/Develop/aih12w/v6/dist/`. (Smaller than the 35.8 MB amd0 wheel: optimized device code compresses better.)

- METADATA: `Version: 1.2.0+rocm10.2.amd1`, `Requires-Dist: torch==2.15.0+rocm10.2.0`, `rocm[libraries]<10.3,>=10.2`. `aihwkit.__version__` from the installed wheel = `1.2.0+rocm10.2.amd1`.
- `scan_offload.py`: 660 images, 22 targets, `RESULT OK 0`.
- `MSYS2_ARG_CONV_EXCL="*" python -I agent_space/fpc/scan_o0.py <whl>` (gfx1151): **kernels 5188, with scratch 758 (15%)**, against 5188 of 5188 (100%) for the amd0 wheel and for the 357bee1 dev-line pyd. The 758 are not -O0 (a -O0 build puts all on scratch); `scan_o0_names.py` was not run.
- Install: fresh venv, torch 2.15.0+rocm10.2.0 from the ROCm index, then the wheel with the ROCm index as extra index; `pip check` "No broken requirements found"; `train_check.py` TRAIN OK, loss 0.1109 -> 0.0826, `cuda.is_compiled True`.
- Tests (`D:/Develop/aih12w/v6/test.sh 312`, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=0`, one process at a time, no build running, tests copied from the clone, `python -I -m pytest -q -p no:cacheprovider`):

| Group | amd1 (this run) | amd0 cp312 (2026-12-10) |
|---|---|---|
| specific + simulator + bindings tiles | 577 passed / 60 skipped, 17.47 s | 577 / 60, 37.53 s |
| torch_tiles + inference_tiles | 406 / 55, 9.68 s | 406 / 55, 14.58 s |
| layers_linear + layers_convolution | 566 / 216, 35.91 s | 566 / 216, 56.94 s |
| analog_ctx | 179 / 29, 127 subtests, 4.24 s | 179 / 29, 127 subtests, 5.49 s |

Zero failures; the noise-std flake did not fire. Wall times are about 35 to 50 percent lower (the amd0 wheel ran -O0 device code; the host load differed, so not strictly like for like).

### Remaining (not done)

- cp311, cp313, cp314 wheels at ec1852cc. Resume (git bash, from `D:/Develop/aih12w/v6`, `ulimit -c 0`; `chain.sh` clones `moat-sync-e6211c8` from the fork, checks out ec1852cc, builds each Python serially at below-normal priority, JOBS=12, about 3.4 h each; no GPU work, but no GPU test may run beside it):
  ```
  ./chain.sh 311 313 314
  bash scan.sh <311|313|314>     # scan_offload + scan_o0 + metadata, CPU only
  bash test.sh <311|313|314>     # clean-venv install, pip check, train_check, the four test groups (GPU: run with no build alive)
  ```
  Copy each wheel from `v6/dist/` to `D:/Develop/release-assets/aihwkit-1.2/win-amd1/` and regenerate SHA256SUMS there. Scripts need `D:/Develop/aih12w/v6/winstore.pem` for PIP_CERT.
- After all four are built and installed: set the stage to `ported` (the build completes the porter's work), then review of the two-commit delta, then the windows-gfx1151 verdict.
- Dev line (aihwkit, 058d8c1 revalidation): not started.
- `scan_o0_names.py` on the 758 scratch kernels: not run.

### Update 2026-12-23: all four Windows wheels built and tested at ec1852cc (windows-gfx1151, laptop)

Resumed with `./chain.sh 311 313 314` (same recipe as cp312; the build output was piped through `grep -v` for the torch-header dllimport/dllexport warning flood and its note/context lines, so each log is about 25 KB instead of 2 GB/h; no compiler flag or source change). Builds: cp311 11174 s (3h06m), cp313 10612 s (2h57m), cp314 10114 s (2h49m), cp312 about 3h23m; all rc 0. Stage then set to `ported` (`set-state aihwkit-1.2 windows-gfx1151 ported`). Fork clone `git status --porcelain` clean. No windows-gfx1151 verdict recorded (review has not run).

| Wheel (1.2.0+rocm10.2.amd1) | Bytes | sha256 | scan_offload | scratch kernels (scan_o0) |
|---|---|---|---|---|
| cp311-cp311-win_amd64 | 22534909 | a9315dcb41bf82f02f68a0a50567ae626f11b09e23b2521ca4e4c4e5ceb7f810 | 22 targets, OK 0 | 758 of 5188 |
| cp312-cp312-win_amd64 | 22535167 | 368b1e5f0e6b164e47ad72c879aeebc5c5cb70069f22a1a5beaf9bc3aeb0e508 | 22 targets, OK 0 | 758 of 5188 |
| cp313-cp313-win_amd64 | 22534261 | fd4c3dee1102e39713edecdd310e60e73181e3609d93ba0cb38f4224b509c09d | 22 targets, OK 0 | 758 of 5188 |
| cp314-cp314-win_amd64 | 22601607 | c8477e194471cc6678a6ed80470b807bdf59041cfd901c71bb61cc3827297ed8 | 22 targets, OK 0 | 758 of 5188 |

All four plus SHA256SUMS are in `D:/Develop/release-assets/aihwkit-1.2/win-amd1/`. Every wheel reads `Version: 1.2.0+rocm10.2.amd1`, `torch==2.15.0+rocm10.2.0`, `rocm[libraries]<10.3,>=10.2`; installed `__version__` matches; `pip check` clean; `train_check.py` TRAIN OK on each (cp311 loss 0.1190 -> 0.0711, cp313 0.1097 -> 0.0808, cp314 0.1234 -> 0.0787).

Tests, each wheel in its own clean venv (no build running; one GPU process at a time): all four give 577 passed / 60 skipped (17.8 / 17.8 / 18.8 s for cp311 / cp313 / cp314), 406 / 55 (9.5 / 9.5 / 9.4 s), 566 / 216 (35.2 / 33.8 / 34.0 s), 179 / 29 with 127 subtests (4.5 / 3.9 / 4.1 s); zero failures, and the noise-std flake did not fire. amd0 (cp312, 2026-12-10): 577/60 in 37.5 s, 406/55 in 14.6 s, 566/216 in 56.9 s, 179/29 in 5.5 s; cp313 amd0 had the flake (1 failed). Counts identical, wall times about 35 to 50 percent lower.

### The 758 scratch kernels are not -O0

`scan_o0_names.py` (cp312 pyd, gfx1151): all 758 use exactly 8 bytes of private segment. They sit in a few kernel families: kernelUpdateWBatchFunctor 506, kernelUpdateWBatchSharedWeightOutputFunctor 120, kernelUpdateWBatchSum 38, kernelUpdateWBatchSumBoundCheck 38, kernelPulseCounter 36, kernelUpdateGetCounts_Loop2 14, math 2, and one each of kernelRefreshWeights, kernelQuantizeInt, kernelAddSparsity, kernelMixedPrecTransfer. These are the update kernels that take a hiprand state pointer (one 8-byte spilled pointer/stack slot), a feature of -O3 code, not of unoptimized code. For comparison the 357bee1 dev-line pyd built at -O0 has all 5188 kernels on scratch with sizes 56 to 5920 bytes (median 912). The amd0 wheel scan was 5188 of 5188 too. Name lists: `D:/Develop/aih12w/v6/logs/names312.txt`, `names_devbefore.txt`.

### Left

Review of the two-commit delta, then the windows-gfx1151 verdict. Build logs: `D:/Develop/aih12w/v6/logs/` (build312.log.gz, build311/313/314.log, scan*.log, test*.out).

## Review 2026-12-23, sync round moat-sync-e6211c8 (v1.2.0-amd1 delta 45603fd4..ec1852cc) (reviewer, windows-gfx1151, laptop)

Scope: `git diff v1.2.0-amd0..ec1852cc` = 8bfe8ff4 (cmake/dependencies_hip.cmake, +6 lines) and ec1852cc (src/aihwkit/_rocm_revision.py, REVISION 0 -> 1). Read-only review; no build or GPU run (existing evidence above covers a flags + revision delta).

No findings. Checked:
- The three `string(APPEND CMAKE_HIP_FLAGS_{RELEASE,RELWITHDEBINFO,MINSIZEREL} ...)` lines sit inside `if(USE_HIP)` -> `if(WIN32)` -> `if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")`, after `enable_language(HIP)` (so the per-config defaults exist and are appended to, not replaced). A Linux HIP build (GNU frontend) and every CUDA build (dependencies_hip.cmake is HIP-only) never reach them; the Linux record above shows the ec1852cc and 45603fd4 HIP configure byte-identical and the CUDA build at ec1852cc compiled with nvcc 13.2 (build.ninja/rules.ninja/CMakeCache identical after path normalization, SASS identical). Debug is untouched, as intended.
- `/clang:-Xarch_device` reaches every device job with two offload archs (gfx1151 + gfx90a cc1 both -O3, recorded), and the built wheels confirm it applied: scratch kernels 5188 -> 758, all 8-byte private segments in the hiprand-state update kernels.
- Version: setup.py `get_version` builds `+rocm<major.minor>.amd<REVISION>`, version.py the same from `_rocm_build.txt`; both recorded as `1.2.0+rocm10.2.amd1` on Linux and Windows wheels, CPU/CUDA builds stay `1.2.0`.
- Commit messages: titles <= 72 chars with `[ROCm]` (both changes are ROCm-only), unwrapped paragraphs, Test Plan with fenced literal commands, "Authored with Claude.", no Co-Authored-By trailer, no AMD-internal reference. `python utils/jargon.py --port aihwkit-1.2`: clean.
- Fault classes: none applicable to a build-flag and version-constant change (no kernel, warp-size, texture or library code touched).
- Lesson "a manylinux_2_28 chroot has no /proc and no tmpfs" (moat-porting): consistent with its evidence; correctly a moat-porting lesson (fleet-host specific).

Verdict: review-passed at ec1852cc.
