# aihwkit-1.2 plan

## Project

- Name: `aihwkit-1.2`, release line of IBM aihwkit 1.2 (the `aihwkit` project stays the development line tracking upstream master).
- Upstream: https://github.com/IBM/aihwkit, tag `v1.2.0` = `e6211c80db3d` (2026-10-21). Upstream releases only as tags on master; there is no release branch.
- Fork: https://github.com/AMD-Ecosystem/aihwkit. Pristine copy `mirror-v1.2` (review base, written only by `mirror-branch`) and port branch `release/1.2.0.amd0` both sit at `e6211c80db3d` today (`git ls-remote`, 2026-12-04).
- Delivery: `fork-release`, tag format `v{version}+rocm10.2.{rev}`, so the first release is tag `v1.2.0+rocm10.2.0` and wheels `aihwkit-1.2.0+rocm10.2.0-*.whl`. No upstream PR. Sign-off is an in-fork review PR `release/1.2.0.amd0` -> `mirror-v1.2`, never merged.
- Rulings this plan follows (jeff, 2026-12-03, ROCm wheel hosting program): aihwkit is a release line starting at tag `v1.2.0`; the port is the development line's own commits replayed onto the tag, not upstream's later commits; wheel matrix "latest stable torch (2.15), Python 3.10-3.13, Linux x86_64, one binary covering all GPU archs (as for warp), plus Windows for every project without a Windows waiver" (aihwkit has no Windows waiver). Wheels ship as GitHub release assets with pinned install commands; the Pages index is deferred.
- Precedent for the wheel mechanics: `warp-1.14` (target list from the ROCm SDK's `dist_info.json`, `--offload-compress`, wheels validated as the uploaded artifact, a respin bumps the last version number, never replaces a file).

Everything below was measured on 2026-12-04 in `projects/aihwkit-1.2/src` (fork clone, detached at `v1.2.0`) and a scratch worktree; commands are next to the numbers.

## Existing AMD support

Authoritative and ours: the `aihwkit` development line (`AMD-Ecosystem/aihwkit` `moat-port`, tip `f708ce69`, tag `rocm-20261110`). IBM closed the upstream PR unmerged and points AMD users at that branch from its README; tag `v1.2.0` already carries that README section ("Running on AMD GPUs (ROCm/HIP)", README.md:220). The dev line is validated on linux-gfx90a, linux-gfx1100 and windows-gfx1151 (plus older gfx1201/gfx1101 Windows runs) and passed review at `f708ce69`. Decision: replay it; no new porting strategy, no rediscovery.

## Build classification

`cmake` (already recorded). scikit-build classic (`setup.py:12` `from skbuild import setup`) drives a standalone CMake project; Torch is used for headers and linkage only, not `torch.utils.cpp_extension`. Same evidence as the dev line plan (`git show origin/main:projects/aihwkit/plan.md`), unchanged at `v1.2.0`.

## Port strategy

Strategy A, exactly as the dev line: one compat header (`src/rpucuda/cuda/cuda_to_hip.h`), `option(USE_HIP)` plus `cmake/dependencies_hip.cmake`, hipBLAS/hipRAND/hipCUB, width-32 logical-warp ballot/shuffle for the `bit_line_maker.cu` packed pulse format. The release line adds only what a shipped binary needs (version label, wheel requirements, a Windows build that works from the documented command, runtime library discovery from an installed wheel).

## The replay: which dev line commits apply to v1.2.0

`git log --oneline v1.2.0..origin/moat-port` on the fork, classified (`git merge-base --is-ancestor`, `git show --stat`):

| Dev line commit | Kind | On v1.2.0 |
|---|---|---|
| `42e0465` [ROCm] Add AMD GPU (HIP) support to the RPUCuda backend (jeff, 11 files +367/-31) | port | **replay**; 2 conflicts (below), 9 files merge clean |
| `4bc09a0` Merge remote-tracking branch 'origin/master' into pr-770 (IBM maintainer) | upstream merge | **skip**: its upstream side `4302aaf` is an ancestor of `v1.2.0`; own content is setup.cfg/visualization.py/uv.lock, all upstream |
| `70577b5` [ROCm] Auto-detect the HIP architecture instead of pinning gfx90a (CMakeLists.txt +2/-3) | port | **replay**; context-only conflict (its hunk sits inside the block the 42e0465 resolution rewrites) |
| `eb4d017` [ROCm] Merge upstream master at 60ffe9e | sync merge | **skip as a merge**; `60ffe9e` is in `v1.2.0`. Its conflict resolution (rpu_cub.h) is reused for the 42e0465 conflict |
| `ea1185e` [ROCm] Merge upstream master at 14d4783 | sync merge | **skip as a merge**; `14d4783` is after the tag (7 upstream commits: Python >= 3.12 floor, uv.lock, CI, svhn test patch, macOS openblas). Its CMakeLists.txt resolution (#792 C++ standard detection, which IS in the tag) is reused for the 42e0465 conflict |
| `f708ce6` [ROCm] Merge upstream master at 350ff34 | sync merge | **skip**; `350ff34` (#836 docs rewrite) is after the tag. Its doc rows target #836's new tables, which `v1.2.0` does not have |

Upstream commits after the tag that the dev line carries and the release line must NOT carry: `6edf9ca 49cc391 c911599 7f22aa7 408a2ba d64bb04 14d4783 350ff34` (`git log v1.2.0..350ff34`, 8 commits). Notably `49cc391` raised `requires-python` to `>=3.12`; `v1.2.0` keeps `>=3.10`.

### Conflicts of 42e0465 with v1.2.0 (scratch `git cherry-pick 42e0465` on `v1.2.0`)

1. `CMakeLists.txt`: upstream #792 (in the tag) added its own `RPU_CXX_STANDARD` with an empty default detected from torch's `ATen.h`, moved `CUDA_TARGET_PROPERTIES` below the dependency includes (adding `CUDA_STANDARD`), raised `RPU_CUDA_ARCHITECTURES` to `75;80;89;120`, and re-added `WIN32 /O2`. Resolution = the dev line's `ea1185e` resolution: take upstream's empty-default standard and detection, drop the port's fixed `"17"` default, keep `75;80;89;120`, put `HIP_TARGET_PROPERTIES` next to the relocated `CUDA_TARGET_PROPERTIES`, keep the port's `if(MSVC)` split for `/O2`.
2. `src/rpucuda/cuda/rpu_cub.h`: upstream's CCCL 3.0 iterator shim (in the tag) sits where the port's `USE_HIP` guard wraps `#include <cub/cub.cuh>`. Resolution = the dev line's `eb4d017` resolution: the shim goes inside the CUDA `#else` branch, both conditionals closed.

`src/rpucuda/rpu_linearstep_device.h` (the port's C++20 ctor fix) merges to a no-op: upstream carries the same fix at `v1.2.0` (line 72).

### Verified end state

Scratch replay (`agent_space/replay`, not pushed): `42e0465` with both conflict files taken from the dev line's resolved tip, then `70577b5` (which then reduces to nothing, its change already present). Result, 10 files +354/-23, and

```
diff <(git diff v1.2.0 HEAD -- . ':!docs') <(git diff 350ff34 f708ce6 -- . ':!docs')   # empty: IDENTICAL
```

so outside `docs/` the replayed tree equals the dev line's reviewed, validated delta exactly. `docs/source/developer_install.rst` takes `42e0465`'s own hunk (22 lines; merges clean onto the tag's pre-#836 layout, including the `USE_HIP` row in the old flags table), not `f708ce6`'s, which `git apply --check` rejects at all five hunks.

### Commit shape on `release/1.2.0.amd0`

Keep the dev line's authorship and messages, adjusted for the tag:

1. `[ROCm] Add AMD GPU (HIP) support to the RPUCuda backend`: `git cherry-pick -x 42e0465`, conflicts resolved as above with the 70577b5 hunk left out (the gfx90a pin present as in 42e0465), author jeff as in the original.
2. `[ROCm] Auto-detect the HIP architecture instead of pinning gfx90a`: `git cherry-pick -x 70577b5`, resolve the context conflict.
Check after 2: the `diff` above is empty. Either a squash of 1+2 or the two commits is acceptable; two commits keep the dev line's history readable side by side. The commit bodies say the conflicts were resolved as on the development line, without MOAT vocabulary.

Then the release-only commits (none exists on the dev line):

3. `[ROCm] Add a +rocm local version label to the wheel` (`setup.py`): `get_version()` appends `+rocm<AIHWKIT_ROCM_VERSION>` (`10.2.0` -> `1.2.0+rocm10.2.0`), parallel to the existing `+cu<AIHWKIT_CUDA_VERSION>`; setting both is an error. `src/aihwkit/VERSION.txt` and `aihwkit.__version__` stay `1.2.0`, as upstream's `+cu132` wheels do. The last number is this fork's build counter for 1.2.0 on ROCm 10.2, not a ROCm patch version (same convention as warp-1.14; the release notes say so).
4. `[ROCm] Pin the ROCm wheel to the torch build it links` (`setup.py`): a ROCm wheel gets `Requires-Dist: torch==2.15.0+rocm10.2.0` (recommended: the extension is ABI-tied to that torch build and must share its HIP runtime; the looser `torch>=2.15,<2.16` would let pip pair it with download.pytorch.org's `+rocm10.0` or `+rocm7.14` builds, a second HIP runtime in one process). Trap: `pyproject.toml` declares a static `[project] dependencies`, so `setup.py`'s `INSTALL_REQUIRES`/`TORCH_VERSION_SPECIFIER` likely never reaches METADATA. Use the warp-1.14 lesson (`parse_config_files` override setting both `install_requires` and `metadata.install_requires`, only for a ROCm build so the CUDA/CPU wheel METADATA is byte-identical) and check METADATA, not setup.py.
5. `[ROCm] Build the HIP extension on Windows from the documented command` (CMake, guarded `WIN32 AND USE_HIP`): the dev line's Windows builds needed hand edits to `build.ninja` every time (notes: windows-gfx1201 2026-06-07, windows-gfx1151 2026-11-04): link `c10_hip`/`torch_hip`; an import library for torch's `libomp140.x86_64.dll` (or link the OpenMP the toolchain provides); `/WHOLEARCHIVE:RPU_GPU`; the POST_BUILD `stubgen` by full path (or `${Python_EXECUTABLE} -m mypy.stubgen`); `-EHsc -GR` for the HIP-language binding TUs under clang-cl (without it every pybind11 exception aborts Python); `-fuse-ld=lld-link` only on the final link. A wheel cannot be built from hand-edited `build.ninja`, and the standing rule is that the documented build just works on every supported platform. This commit benefits the dev line too (proposed for its next sync round; Open questions).
6. `[ROCm] Find the ROCm runtime libraries from an installed wheel` (only if the wheel install test shows it is needed): the installed `rpu_base` must resolve hipBLAS, hipRAND, rocRAND, rocBLAS, the HIP runtime and OpenBLAS from the `rocm-sdk-*` / torch wheels, never from a system ROCm and never vendored. Linux: verify with `ldd` and `/proc/self/maps` after `import aihwkit.simulator.rpu_base`; if `import torch` does not already load them, add install RPATH entries relative to `$ORIGIN` (`../../_rocm_sdk_libraries/lib`, `../../_rocm_sdk_core/lib/host-math/lib`) or call `rocm_sdk.preload_libraries(...)` before the import. Windows: the dev line copied DLLs next to the pyd (11 in June, 4 in November); the wheel instead uses `os.add_dll_directory` on the `rocm_sdk` bin directory or `rocm_sdk.preload_libraries`, in `src/aihwkit/simulator/__init__.py` under `os.name == "nt"`. Windows-guarded, no effect on CUDA/CPU.
7. Docs (`README.md` AMD section and `docs/source/install.rst` or `advanced_install.rst`): the prebuilt ROCm wheels, with the pinned install command (warp-1.14 found plain `aihwkit` would resolve to PyPI's CPU 1.2.0; the pin or `--no-index` is required). The URL must match the GitHub Release asset names.

## CUDA surface inventory

Unchanged from the dev line plan and fully covered by commits 1-2 (`surface.json` floor: 56 CUDA files, 15 components). cuBLAS -> hipBLAS, cuRAND host + device -> hipRAND (the three state spellings aliased to one type), CUB -> hipCUB, `__ballot_sync`/`__shfl*_sync` as width-32 logical-warp ops (the packed 32-bit pulse words stay wave-width independent), `cudaHostAlloc` -> HIP. No textures, CUTLASS, managed memory, or tensor-core code. The extension ops (`src/aihwkit/extension/extension_src/ops/*.cu`, `BUILD_EXTENSION`, OFF) and the FP16 options (OFF, experimental) stay CUDA-only exactly as on the dev line; upstream's wheel build enables neither.

## Wheel matrix (the ruling, checked against what exists)

| Axis | Ruling | Plan | Evidence |
|---|---|---|---|
| torch | latest stable, 2.15 | `torch==2.15.0+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` (TheRock), matching the tag's ROCm 10.2 | index listing 2026-12-04: `torch-2.15.0+rocm10.2.0` cp311-cp314, linux_x86_64 and win_amd64; `torchvision-0.29.0+rocm10.2.0` same cells |
| Python | 3.10-3.13 | **cp311, cp312, cp313** | torch 2.15 publishes no cp310 wheel anywhere: TheRock's last cp310 is torch 2.14.0+rocm10.1.0; download.pytorch.org's 2.15 ROCm wheels are cp311+. `v1.2.0` itself allows `>=3.10`, so nothing in aihwkit blocks 3.10; the torch pin does. Needs jeff (Open question 1) |
| OS | Linux x86_64 + Windows | Linux x86_64 and win_amd64, 3 wheels each, 6 total | no Windows waiver; dev line validated windows-gfx1151 |
| GPU archs | one binary, all archs | every target ROCm 10.2 ships on that OS, read from `<rocm>/share/therock/dist_info.json` `dist_amdgpu_targets` (warp-1.14: 25 on Linux, 22 on Windows), `--offload-compress` (warp ruling 2026-11-19) | passed as `-DCMAKE_HIP_ARCHITECTURES=<list>` and `-DCMAKE_HIP_FLAGS=--offload-compress` on the wheel build command; the dev line's auto-detect default stays for source builds |
| BLAS | | OpenBLAS from the ROCm SDK (`_rocm_sdk_core/lib/host-math/lib/librocm-openblas.so.0`, `rocm-openblas.lib` on Windows), so the runtime dependency comes with the rocm-sdk wheels torch already pulls | the dev line Linux recipe used apt `libopenblas-dev`, which an unrepaired wheel would leave as a missing `libopenblas.so.0` on user machines |
| Linux platform tag | | honest tag from `auditwheel show` (expect `linux_x86_64`; the fleet hosts are Ubuntu 24.04, glibc 2.39, no docker, so upstream's cibuildwheel manylinux_2_28 container route is unavailable). TheRock's torch wheel is itself `linux_x86_64`, so this narrows nothing | Open question 2 |

Wheel names: `aihwkit-1.2.0+rocm10.2.0-cp31X-cp31X-linux_x86_64.whl`, `aihwkit-1.2.0+rocm10.2.0-cp31X-cp31X-win_amd64.whl`.

The device code is the same for every Python; only `rpu_base` differs. Building `RPU_GPU` once per OS and relinking per Python is an optimization the porter may take if the 25-target compile proves slow (measure first; warp's `--offload-jobs` cut per-TU time 8x).

## Risk list

1. Torch/HIP runtime pairing: an `rpu_base` built against one torch+ROCm and imported beside another is undefined. Mitigated by the exact torch pin (commit 4); validate by installing with only the wheel plus the TheRock index.
2. Runtime library discovery from site-packages (commit 6), the main new failure mode compared with the dev line's in-tree `PYTHONPATH=src` runs. Validation runs must use a clean venv and a cwd outside the source tree.
3. Windows build hand edits (commit 5): moving five build.ninja edits into CMake is real new code; it must not change the Linux HIP, CUDA or CPU configure (check `build.ninja` of each before/after).
4. 25-target fat binary: compile time and wheel size unmeasured for aihwkit (37 device TUs). `bit_line_maker.cu` must produce wave64 and wave32 code objects from the one source (`llvm-objdump --offloading`, as the dev line checked for gfx90a;gfx1100).
5. Python 3.11 runtime: the dev line's Linux GPU runs used Python 3.11 (pre-floor) and the Windows run 3.12; cp313 has never run. Each wheel is install-tested.
6. METADATA trap of commit 4 (static pyproject dependencies), and CUDA/CPU wheel METADATA must not change.
7. Known stochastic CPU-tile flakes (`TileTest_Inference::test_program_weights`, `test_set_forward_out_noise_std`): pass in isolation on the dev line; do not mistake them for wheel regressions. `test_input_range_grad` (dev line deferral `aihwkit-input-range-grad-drift`) is explained by upstream #827, which IS in `v1.2.0` (`dba3bc3` is an ancestor), so it should pass with torch 2.15.

## Build commands

ROCm and torch from the TheRock index into a job venv per Python (never the image's environment):

```
PY=python3.12   # repeat for 3.11, 3.13
$PY -m venv "$JOB/venv-$PY" && . "$JOB/venv-$PY/bin/activate"
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel]==10.2.0" "torch==2.15.0+rocm10.2.0" "torchvision==0.29.0+rocm10.2.0"
pip install "setuptools>=77" wheel "scikit-build>=0.18.1" "pybind11>=3.0.1" "cmake>=4.2.1" ninja mypy numpy scipy "requests>=2.32,<3" protobuf tqdm scikit-learn
R=$(rocm-sdk path --root)
TORCH_CMAKE=$(python -c "import torch;print(torch.utils.cmake_prefix_path)")
ARCHS=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['dist_amdgpu_targets'])" "$R/share/therock/dist_info.json")
```

Source build (bring-up, quick device iteration; same as the dev line):

```
cmake -S . -B build_hip -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so \
  -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip -j"$MAX_JOBS"
```

Wheel (release configuration; exact skbuild argument spelling is the porter's to confirm, either `python setup.py bdist_wheel -- <cmake args>` or `pip wheel --no-build-isolation .` with `SKBUILD_CONFIGURE_OPTIONS`):

```
USE_HIP=ON USE_CUDA=OFF AIHWKIT_ROCM_VERSION=10.2.0 python setup.py bdist_wheel -- \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES="$ARCHS" -DCMAKE_HIP_FLAGS=--offload-compress \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so -DCMAKE_BUILD_TYPE=Release
```

`RPU_USE_TORCH_BUFFERS`: upstream's default is ON and its wheels build with it; the dev line validated only OFF. Decide by building the wheel with the default and running the GPU tests; if HIP fails there, OFF is the documented dev line configuration and the release notes say so (Open question 4).

Windows: the same from a Developer shell with TheRock 10.2 Windows wheels, clang-cl for C, C++ and HIP (`-DCMAKE_{C,CXX,HIP}_COMPILER=$R/lib/llvm/bin/clang-cl.exe`), `rocm-openblas.lib`, and after commit 5 no `build.ninja` edits.

Wheel checks: `unzip -l` (one `rpu_base` per wheel; no `libamdhip64`, `hipblas`, `libtorch*`, `c10*` or OpenBLAS files vendored); METADATA `Version: 1.2.0+rocm10.2.0`, `Requires-Dist: torch==2.15.0+rocm10.2.0`; `llvm-objdump --offloading` on the extension lists every target and the bundles are compressed (`CCOB`); `auditwheel show` result recorded.

CUDA no-regression: `nvcc` compile of the release head (CUDA 12.8 or 13.x, `-DUSE_CUDA=ON`) on a Linux host with the toolkit, plus `AIHWKIT_CUDA_VERSION` still producing `+cuXYZ` and unchanged METADATA. Required before the line is brought to jeff.

## Test plan

Each gate platform validates the wheel files that will be uploaded (sha256 recorded), installed into a clean venv with only the TheRock extra index, from a cwd that does not put `src/` on the path (`python -c "import aihwkit,sys;print(aihwkit.__file__)"` must point into site-packages):

```
pip install ./aihwkit-1.2.0+rocm10.2.0-cp312-cp312-linux_x86_64.whl --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
pip install pytest parameterized
python -c "from aihwkit.simulator.rpu_base import cuda; print(cuda.is_compiled())"   # True
cd <checkout at the release head> && ulimit -c 0 && python -m pytest -q -p no:cacheprovider \
  tests/test_specific_tiles.py tests/test_simulator_tiles.py tests/test_bindings_tiles.py \
  tests/test_torch_tiles.py tests/test_inference_tiles.py \
  tests/test_layers_linear.py tests/test_layers_convolution.py tests/test_analog_ctx.py
```

The package uses a `src/` layout, so the checkout root on the path does not shadow the installed wheel unless `PYTHONPATH=src` is set; do not set it. Dev line reference counts at `ea1185e` (gfx90a, torch 2.16): specific+simulator+bindings 577 passed / 60 skipped; torch+inference 406 / 55; layers 566 / 216; analog_ctx 179 / 29. Counts at `v1.2.0` differ by upstream's post-tag test changes only (the svhn patch); the pass criterion is 0 failures beyond the known stochastic CPU flakes re-run in isolation.

Coverage: wave64 Linux (this host, gfx942, or gfx90a/gfx950) and wave32 Linux (gfx1100/gfx1201) each run the full set above on at least the cp312 wheel and an import + `test_specific_tiles.py` smoke on cp311 and cp313; Windows gfx1151 the same with the win_amd64 wheels, last, after both Linux gates pass at the same head (standing rule). Non-GPU regression: the CPU parametrizations in the same files, plus `tests/test_presets.py tests/test_rpu_configurations.py tests/test_utils.py tests/test_export.py tests/test_optimizers.py`. Network-dependent tests (cloud runner, dataset downloads) are environment, not regressions.

## Phase order

1. Replay (commits 1-2), the `diff` check, a gfx942 source build and the GPU set with `PYTHONPATH=src`: proves the replay before any packaging work.
2. Commits 3, 4, 6 (Linux): build the three Linux wheels, wheel checks, install test on gfx942.
3. nvcc compile gate; wave32 Linux wheel validation.
4. Commit 5 and Windows wheels on gfx1151 (last).
5. Commit 7 (docs) once asset names are final; release notes (targets run on hardware vs compile-only, the torch pin, the version-counter meaning, Python coverage).

## Open questions (for jeff; nothing here is decided)

1. Python 3.10: torch 2.15 has no cp310 wheel (TheRock or pytorch.org). Plan builds cp311-cp313. Options: (a) cp311-cp313 as planned; (b) also cp314, which torch 2.15+rocm10.2.0 and upstream's own 1.2.0 wheels (cp312-cp314) cover; (c) a cp310 wheel against torch 2.14.0+rocm10.1.0, which breaks the single-torch, single-ROCm shape of the line. Recommendation: (a) or (b).
2. Linux platform tag: `linux_x86_64` from an Ubuntu 24.04 host (matching TheRock's torch) versus a manylinux_2_28 build, which needs a container-capable host. Recommendation: `linux_x86_64`, reported honestly.
3. Torch requirement: exact `torch==2.15.0+rocm10.2.0` (recommended) versus `torch>=2.15,<2.16` plus `rocm>=10.2,<10.3`.
4. `RPU_USE_TORCH_BUFFERS`: upstream default ON was never validated on HIP; if it fails, ship OFF and say so, or treat it as a porting item before release.
5. Commit 5 (Windows CMake) and commit 6 (runtime discovery) are not on the dev line. Propose them for the dev line's next sync round as well, so the two lines do not drift on Windows.

The plan replays only the dev line's port (2 commits) plus release packaging. No scope is cut relative to the dev line; the extension ops and FP16 stay CUDA-only on both lines, as upstream's wheels build neither.
