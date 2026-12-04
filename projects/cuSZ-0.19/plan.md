# cuSZ-0.19 plan

## Project

- Name: `cuSZ-0.19`, the release line of cuSZ 0.19.
- Upstream: https://github.com/szcompressor/cuSZ. Releases are tags only. `upstream_tag` is `v0.19.1` (annotated tag object `2e26d826`, commit `54d70da7` "[fix] Inclusion of gpu_event.hh no longer needs CUPTI.", 2026-10-05). The tag commit is one commit past upstream `master` `b63d8c68` and is not on master. Master has not moved since (`upstream/master` = `b63d8c68` on 2026-12-04).
- Fork: https://github.com/AMD-Ecosystem/cuSZ. The pristine branch `mirror-v0.19` (written only by `mirror-branch`) and the port branch `release/0.19.1.amd0` are both at `54d70da7` today.
- Delivery: `fork-release`, tag format `v{version}+rocm10.2.{rev}`. The first release is `v0.19.1+rocm10.2.0` and the wheel version is `0.19.1+rocm10.2.0`. Sign-off is an in-fork review PR `release/0.19.1.amd0` -> `mirror-v0.19`, never merged.
- Licence: BSD-3-Clause (intake, evidence `LICENSE` at `v0.19.1`).
- Rulings (jeff, 2026-12-03, hosting survey): cuSZ becomes a release line starting at tag `v0.19.1`. A tag-only upstream is not a blocker: the release branch starts at the tagged commit and our patches go on top. Build matrix: py3-none-any where the package allows it; otherwise Python 3.10-3.13, Linux x86_64, one binary covering every GPU arch (as for warp), plus Windows for every project without a Windows waiver. The warp-1.14 rulings on the wheel apply by analogy: every target ROCm 10.2 supports on the OS, device bundles compressed with `--offload-compress`, and a runtime dependency on the `rocm` pip packages rather than bundled ROCm libraries.
- Sources: everything below was run in `projects/cuSZ-0.19/src` (fork clone with an `upstream` remote) and in a scratch worktree `agent_space/trial` on linux-gfx942 (MI300X), 2026-12-04, ROCm 10.1.0 pip SDK (amdclang 24.0.0). Nothing was pushed to the fork.

## The development line this replays

The dev-line project `cuSZ` (record on `port/cuSZ`) has upstream PR szcompressor/cuSZ#91 open:

- `moat-port` = `11140547` "[ROCm] Add a HIP backend (PSZ_BACKEND=HIP) targeting ROCm", the published commit. It is a single squashed commit on `e1c0135f` (pre-0.19 master).
- Fix round `moat-fix-91` (base `11140547`, head `9d56ad38`, `reviewed_sha` = head). It absorbs upstream master `b63d8c68` (the 0.19 refactor) and makes HIP build and pass on it. Validated at `b61a885e` on linux-gfx90a and linux-gfx1201: 68 pass / 11 skip / 0 fail of 79. An nvcc 12.8 compile at `9d56ad38` is clean. windows-gfx1151 failed at `b61a885e` (build gaps); the three fixes in `9d56ad38` reached 68/11/0 in the porter's run but have no recorded validation. The round has not been approved, and `moat-port` has not moved.

`moat-port` alone cannot be the replay. Its one commit predates 0.19, conflicts in 9 files on the tag, and even resolved it would not build: 0.19 calls the LC codecs unconditionally, and the HIP side of that is in the fix round. The dev line's port delta over upstream is `11140547` plus the fix round. Both sit on upstream commits that `v0.19.1` already contains (`git merge-base v0.19.1 origin/moat-fix-91` = `b63d8c68`, and `e1c0135f` is an ancestor of the tag). So the replay brings in no upstream commit beyond the tag, as the release-line notes require. Q1 asks jeff to confirm that the unapproved fix round is part of the replay.

## Which dev-line commits apply, and which conflict

Trial on `v0.19.1` (scratch worktree, never pushed):

| Dev-line commit | Title | Onto `v0.19.1` |
|---|---|---|
| `11140547` | [ROCm] Add a HIP backend (PSZ_BACKEND=HIP) targeting ROCm | **Conflicts** when cherry-picked directly: CMakeLists.txt, README.md, codec/hf/CMakeLists.txt, psz/src/compressor.inl, test/cmake/cuda-test.cmake, utils/include/compare.hh, utils/src/viewer.cc, utils/src/extrema.cu.inl (modify/delete), portable/include/mem/gpu_event.hh. The first eight are exactly the conflicts `850f79bb` already resolved against `b63d8c68`. Do not resolve them again; take the commit in its merged form (next row). |
| `850f79bb` | [ROCm] Merge master (0.19) into the HIP backend | Taken as `git cherry-pick -m 2 850f79bb`, which applies `git diff b63d8c68 850f79bb`: the whole HIP backend as resolved on 0.19 (39 files, +982/-72). **One conflict**: `portable/include/mem/gpu_event.hh`, against the tag's only post-master commit `54d70da7` (resolution below). |
| `6c9293a0` | Add template keyword to dependent ptr_of calls | clean |
| `6d1d4e21` | Match the spline-y24 forward declarations to their definitions | clean |
| `6695d762` | [ROCm] Default the HIP warp-shuffle width to 32 lanes | clean |
| `16623130` | [ROCm] Build the LC codecs and master's new GPU code on HIP | clean |
| `b61a885e` | [ROCm] Parse HIP's bf16 header before the shuffle macros | clean |
| `4d0d4b27` | Match the LC kernel declarations to their definitions | clean |
| `92ecf386` | Set PSZ_DBG with _putenv_s on Windows | clean |
| `9d56ad38` | [ROCm] Keep HIP's warp-sync builtins on Windows | clean |

After the ten-step replay, `git diff origin/moat-fix-91 HEAD` touches exactly three files: `example/src/bin_phf.cc` (+1 include, from `54d70da7`), `portable/include/mem/gpu_event.hh` (CUPTI zone removed by `54d70da7`), and `portable/include/mem/gpu_timer.hh` (new in `54d70da7`, plus the HIP stub). So the replayed tree is the reviewed dev-line head plus the tag's one commit, with nothing else changed.

### The one conflict: CUPTI timer moved to `gpu_timer.hh`

`54d70da7` moves `timer_cupti` and `gpu_timer` out of `gpu_event.hh` into a new `gpu_timer.hh`, which includes `<cupti_activity.h>` unconditionally. `gpu_timer.hh` is included only by `example/src/bin_phf.cc`, which the HIP build compiles as `bin_hf` (example/cmake/hip-example.cmake). On the dev line, the port put the HIP stub of `timer_cupti` and a `#if !defined(_PORTABLE_USE_HIP)` guard around the CUPTI include in `gpu_event.hh`. The resolution moves those to where the code now lives:

- `gpu_event.hh`: take the tag's file and keep only the port's `_gpu_event_elem = std::remove_pointer<cudaEvent_t>::type` change (with `#include <type_traits>`), which replaces `CUevent_st` (HIP's event type is `ihipEvent_t`).
- `gpu_timer.hh`: guard `#include <cupti_activity.h>` with `#if !defined(_PORTABLE_USE_HIP)`, and wrap upstream's `timer_cupti` in `#if defined(_PORTABLE_USE_HIP)` <the dev line's inert stub, unchanged> `#else` <upstream's struct> `#endif  // _PORTABLE_USE_HIP`. `gpu_timer` itself stays as upstream wrote it.

The CUDA path is unchanged by construction (every edit sits under `_PORTABLE_USE_HIP`, and `_gpu_event_elem` is `CUevent_st` under CUDA). Put this resolution in the replayed `850f79bb` commit, not a later one, so every commit on the branch builds `bin_hf` on HIP.

### Trial result (gfx942, ROCm 10.1, replayed tree)

```bash
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=amdclang -DCMAKE_CXX_COMPILER=amdclang++ -DCMAKE_HIP_COMPILER=amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH=$(rocm-sdk path --root) \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON
cmake --build build-hip -j32                      # 158/158, rc=0, 0 errors
CUSZ_TEST_DATA=<data> cmake build-hip && cmake --build build-hip
ctest --test-dir build-hip -j1 --timeout 600      # HIP_VISIBLE_DEVICES=0, ulimit -c 0
```

The result is **68 pass / 11 skip / 0 fail of 79**, the same counts as the dev line on gfx90a and gfx1201. The 11 skips are the `rtm_0480` cases (dataset not public). The CESM, Hurricane and NYX datasets came from the Hugging Face mirror in the dev-line notes, and the 11 LC-codec CESM cases pass. CLI round trip on a 1M-point sine I generated (`sin(0.001*i)`, not the dev line's file, so its CR is not comparable): `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`, within the 1e-3 bound. This is planner evidence on ROCm 10.1, not a validation.

### Why cherry-picks and not a merge

Merging `origin/moat-fix-91` into the release branch also works: one conflict (`gpu_event.hh`, same resolution), and it keeps the dev-line SHAs. It is rejected as the default because it puts the dev line's pre-0.19 base and the master merge commit into the release history and the review PR. A replay gives a linear series on the tag that reviews like a normal patch set. Use `git cherry-pick -x` so each commit names its dev-line source. Later dev-line rounds (the fix review's outcome, a Windows build-file fix) are cherry-picked the same way. Q2.

## Release-line commits (new, not on the dev line)

These go on top of the replay. Each one is release-line packaging, guarded so that upstream's CUDA build and its editable install behave exactly as before.

1. **Version.** `py_ext/pyproject.toml` `version = "0.19.0"` -> `"0.19.1+rocm10.2.0"`. Upstream did not bump it for the 0.19.1 tag (CMake `project(CUSZ ... VERSION 0.19.0)` also still says 0.19.0). See Q5.
2. **A wheel that installs anywhere.** Upstream documents only an editable install (`README.md:59`, `CUDAARCHS=<sm>` editable install of `py_ext`, `--no-build-isolation`) and ships no wheel. A probe `pip wheel ./py_ext --no-build-isolation -C cmake.define.PSZ_BACKEND=HIP ...` on the replayed tree builds `psz-0.19.0-cp311-cp311-linux_x86_64.whl` (3.0 MB, gfx942 only). It is not shippable:
   - `_psz_comp.cpython-*.so` has `RUNPATH` set to the absolute build tree (`py_ext/CMakeLists.txt` `INSTALL_RPATH "${CMAKE_BINARY_DIR};..."`) and to the build host's ROCm SDK `lib`.
   - It needs 10 shared libraries of its own (`libcusz.so`, `libpsz_cu_core.so`, `libphf_cu.so`, `liblc_gen.so`, ...). The wheel places them at the site-packages root (`lib/`), together with `bin/cusz`, `include/` and `lib/cmake/`, because the whole project `install()` runs into the wheel.
   - METADATA declares only `numpy`, while `psz/__init__.py` imports `cupy` unconditionally.

   Required properties of the release wheel, whatever the porter's implementation: `psz/` is self-contained (either the cuSZ libraries go in `psz/` with `$ORIGIN` RUNPATH, or `BUILD_SHARED_LIBS=OFF` with PIC so `_psz_comp` links them statically, which is the simpler choice to try first). Nothing is installed outside `psz/` and the dist-info. No absolute RUNPATH. `libamdhip64.so.7` is resolved from the `rocm` pip packages (`rocm_sdk.initialize_process`/`preload_libraries` in `psz/__init__.py` before `_psz_comp` and `cupy` load, or a relative RUNPATH into `_rocm_sdk_core/lib`). `Requires-Dist: rocm[libraries]>=10.2,<10.3` and the CuPy requirement from Q4. Device code for every ROCm 10.2 Linux target (25: gfx908, gfx90a, gfx942, gfx950, gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250) with `--offload-compress`. A manylinux platform tag that `auditwheel show` confirms, with ROCm libraries excluded from repair. Guard everything by `SKBUILD` and the HIP backend: the CUDA editable install keeps its current behavior.
3. **Windows build with the documented command** (only if Q3 keeps a Windows artifact or the Windows gate needs it). Every recorded Windows build of the dev line edits `build.ninja` (`sed 's/ -fuse-ld=lld-link//g'`, a CMake 4.3 Windows-Clang quirk) and passes `-DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON`, and neither is in the build files. The dev-line review of 2026-12-04 left this with jeff (its item 1). A pip/scikit-build-core build has nowhere to run a `sed`, so a Windows wheel needs the fix in CMake, guarded to `WIN32`. If jeff stages it on `moat-fix-91`, it is cherry-picked here; otherwise it is a release-line commit. Q7.

## Existing AMD support

Upstream has no AMD support. The dev line is our own HIP port (Strategy A), reviewed and validated. Decision: replay it and add only release packaging. The `py` branch upstream and the SYCL backend (`dpsz`) are not AMD ports.

## Build classification

`cmake`, already recorded (`ext_type`). The top-level `CMakeLists.txt` picks the backend from `PSZ_BACKEND` (`project(CUSZ LANGUAGES CUDA CXX C VERSION 0.19.0)` at `:14` for CUDA). The port adds `PSZ_BACKEND=HIP` with `cmake/hip.cmake` and the `cmake/hip-compat/` shim headers. `py_ext/` is a scikit-build-core + nanobind build of the same tree (`cmake.source-dir = ".."`, `PSZ_BUILD_PYBINDING=ON`).

## Port strategy

Strategy A (CMake HIP language plus compatibility headers), inherited unchanged: `c_cu2hip` macro translation, a 32-lane logical warp (half-ballot, shuffles default to width 32), and LC built with WS=32 on `__HIP_PLATFORM_AMD__`. Nothing new in device code: `54d70da7` touches only host-side timer headers.

## CUDA surface inventory

`surface.json` (generated at `54d70da7`): 94 CUDA files; markers: 45 kernels, 279 device-code sites, 48 launches, 36 warp intrinsics, 2 driver-API uses; libraries: Thrust (23, mapped to rocThrust, `find_package(rocthrust)`), cuRAND (9, test-data utilities, mapped to hipRAND through the `curand.h` shim), CUPTI (4, profiling only, stubbed on HIP). The mapping of each class (ballot, shuffle widths, histsp intra-warp scan, double `atomicAdd`, cooperative groups, fp8/bf16 headers) is in the dev-line plan and notes (`git show origin/port/cuSZ:projects/cuSZ/plan.md`, `notes.md`). 0.19.1 adds no device code over `b63d8c68`, which the dev line's wave64 audit already covered.

Accounting: 94 components. 31 are scoped out with reasons: the 29 SYCL-only (`dpsz`) components, plus `histsp_cu`/`test_histsp_cu`, a tuning harness whose CUDA build upstream is itself broken and which the dev line excludes on HIP. Three entries are added by hand: `python:psz`, `artifact:wheel-linux-x86_64`, `artifact:wheel-windows-amd64`. The porter and validators mark the rest `covered` with evidence. If Q3 drops the Windows wheel, its entry becomes `scoped_out` with jeff's ruling as the reason.

## Risk list

- **The gpu_timer.hh resolution** is the only new port code. It compiles (`bin_hf` built and `bin_hf --help` runs on gfx942), and its CUDA side must be shown unchanged by the nvcc compile at the final head.
- **All-target build.** The dev line never built more than one target at a time. The wheel adds 25, including gfx908, RDNA1 (gfx1010-1012), RDNA2 (gfx1030-1036) and gfx1250, none of which cuSZ has been built for. Compile errors are possible on any of them (LC's `-march=native -mno-fma` host flags; per-target builtins), and so are build time and size (`libphf_cu.so` is 8.8 MB for gfx942 alone). Measure the full-list build with and without `--offload-compress`, as warp-1.14 did.
- **CuPy on ROCm.** `cupy-rocm-7-0` 14.2.0 (PyPI) is the only current ROCm CuPy: Linux x86_64 only, cp310-cp314, `numpy>=2.0,<2.6`. It was built for ROCm 7.0, and every library it links (`libamdhip64.so.7`, `libhipblas.so.3`, `librocblas.so.5`, `libhipsparse.so.4`, `librocsolver.so.0`, `librocfft.so.0`, `libhipfft.so.0`, `libhiprand.so.1`, `librccl.so.1`, `libroctracer64.so.4`, `libroctx64.so.4`) exists with that soname in TheRock 10.1's `_rocm_sdk_core`/`_rocm_sdk_libraries`. Trial: with those directories on `LD_LIBRARY_PATH`, CuPy 14.2.0 (extracted, not installed) runs on gfx942, and upstream's `py_ext/test/test_compressor.py` against the probe-built `psz` prints 18 `[OK ]` lines and `ALL PASS` (f32/f64, Lorenzo and spline, HF and HFR-PBKC, abs/rel, 2- and 3-stage, header read-back, misuse rejection). This is the first runtime evidence of the HIP Python binding: the dev line built it but could not run it. Still to show: ROCm 10.2, and loading without `LD_LIBRARY_PATH` (the preload route in commit 2).
- **No CuPy for ROCm on Windows.** `psz` cannot import on Windows, so a Windows wheel would install and then fail at `import psz`. Q3.
- **ROCm 10.2.** The tag format names ROCm 10.2, and every result here is ROCm 10.1. Builds for validation and the wheels use TheRock 10.2 (`rocm[libraries,devel]==10.2.0` plus `rocm-sdk-device-<gfx>` from `https://stable.repo.amd.com/rocm/whl-next/`, into `$FLEET_VENV` only). This host's job guard refuses any change to the shared Python environment, so 10.2 was not tried here.
- **Dev-line drift.** The `moat-fix-91` fix review may still change (jeff's two open items: the Windows documented-command gap and the Test Plan wording). Anything that lands there after this replay is cherry-picked onto the release branch, and the head moves through the normal review and validation path.
- **Dataset gap.** `rtm_0480` stays absent (not public), so 11 of 79 tests skip on every platform. That is the same gap as the dev line, and it is not a port defect.
- `CUSZ_TEST_DATA` is read from the environment at configure time (`test/cmake/cuda-test-cusz.cmake`, default `/data`). `-DCUSZ_TEST_DATA=` does nothing.

## File-by-file change list

On `release/0.19.1.amd0`, in order:

1. `git cherry-pick -x -m 2 850f79bb`, resolve `portable/include/mem/gpu_event.hh` and edit `portable/include/mem/gpu_timer.hh` as above, then `git add` and continue. Reuse `11140547`'s title "[ROCm] Add a HIP backend (PSZ_BACKEND=HIP) targeting ROCm" rather than the merge's title, which would be false on a linear branch. The body says it carries the dev-line backend as merged with 0.19 and names the `gpu_timer.hh` adaptation (no MOAT vocabulary).
2. `git cherry-pick -x 6c9293a0 6d1d4e21 6695d762 16623130 b61a885e 4d0d4b27 92ecf386 9d56ad38` (all clean in the trial).
3. Check: `git diff origin/moat-fix-91 HEAD --stat` lists only the three files above.
4. `[ROCm] Version the AMD GPU wheel as 0.19.1+rocm10.2.0`: `py_ext/pyproject.toml`.
5. `[ROCm] Package psz as a relocatable wheel`: `py_ext/CMakeLists.txt`, `py_ext/pyproject.toml` (`[tool.scikit-build]` install components or `wheel.exclude`, the cmake defines for the HIP wheel build), `py_ext/psz/__init__.py` (ROCm library preload before `_psz_comp`/`cupy`), and the target list and `--offload-compress` for wheel builds (`cmake/hip.cmake` or the pyproject defines). All guarded to HIP plus `SKBUILD`.
6. Windows build-file fix if Q3/Q7 require it (`CMakeLists.txt`/`cmake/hip.cmake`, `if(WIN32)`).
7. Docs: a short README "ROCm wheel" paragraph with the pinned install command for the release asset (`psz==0.19.1+rocm10.2.0` or the direct asset URL; see the warp shadowing trap in the hosting notes). The download URL must match the GitHub Release when it is created.

Every commit body: rationale, "Authored with Claude.", and a Test Plan with literal commands. `utils/jargon.py --port cuSZ-0.19` before each push.

## Build commands

Source build, every platform (TheRock 10.2 in `$FLEET_VENV`; Linux):

```bash
R=$($FLEET_VENV/bin/rocm-sdk path --root)
git -C src submodule update --init third_party/lc          # LC headers (1cac09c9), required
export CUSZ_TEST_DATA=<dir with CESM/CLDHGH.f4, HURR/Uf48.f4, NYX/velocity_x.f32>
cmake -S src -B src/build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON
cmake --build src/build-hip -j$MAX_JOBS
```

Windows: the dev line's gfx1151 recipe (`notes.md`, "Port fix 2026-12-03"), until commit 6 makes the plain command work.

Wheel (Linux; one per CPython 3.10-3.13, each from its own interpreter with `scikit-build-core` and `nanobind` in that venv):

```bash
$PY -m pip wheel ./src/py_ext --no-deps -w dist \
  -C cmake.define.PSZ_BACKEND=HIP -C cmake.define.CMAKE_PREFIX_PATH=$R \
  -C cmake.define.CMAKE_HIP_COMPILER=$R/bin/amdclang++ -C cmake.define.CMAKE_CXX_COMPILER=$R/bin/amdclang++ -C cmake.define.CMAKE_C_COMPILER=$R/bin/amdclang
auditwheel show dist/psz-0.19.1+rocm10.2.0-cp3XX-*.whl
```

The defines may move into `pyproject.toml` under commit 5. The README command and the build must agree.

CUDA no-regression (mi355 host, nvcc 12.8): the dev line's command (`notes.md`, "CUDA compile check 2026-12-04") at the release head, including `-DPSZ_BUILD_PYBINDING=ON` once commit 5 touches `py_ext/CMakeLists.txt`.

## Test plan

Per gate (wave64: gfx90a/gfx942/gfx950; wave32: gfx1100/gfx1201; windows: gfx1151), at the release head:

- `ctest --test-dir src/build-hip --output-on-failure -j1 --timeout 600`, expected 68 pass / 11 skip (`rtm_0480`) / 0 fail of 79. The non-GPU tests (portable_*, zigzag, lrz_seq, test_hf_cpu_serial_codebook, test_module) must pass too.
- CLI round trip: `cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000`, then `cusz -x -i sine.f32.cusza --compare sine.f32`, with max_error <= 1e-3 and the same report on every platform.
- `llvm-objdump --offloading` on `libpsz_cu_core.so` shows the expected code objects.

Wheel artifacts (the files that will be uploaded, not a source build of the same commit), on at least one wave64 and one wave32 Linux platform:

- In a fresh venv with only the wheel, its declared dependencies and the Q4 CuPy: `cd /tmp && python <src>/py_ext/test/test_compressor.py`, expect `ALL PASS`. Run with no `LD_LIBRARY_PATH` set, and with no source or build tree on the path.
- `python -c "import psz, importlib.metadata as m; print(m.version('psz'))"` -> `0.19.1+rocm10.2.0`.
- `unzip -l`: only `psz/` and the dist-info. RUNPATH has no absolute paths (`readelf -d`).
- Wheel size and full-list build time recorded, compressed and uncompressed.

CUDA: nvcc compile at the release head, objects compared to `v0.19.1` as the dev line did (the replay's shared-code edits are the dev line's, already shown neutral; the new `gpu_timer.hh` and packaging edits are HIP- or `SKBUILD`-guarded).

## Open questions (for jeff)

- **Q1. Replay set.** The dev line's `moat-port` is one pre-0.19 commit (`11140547`). On its own it does not build on 0.19. The plan replays it as merged with 0.19 (`850f79bb`) plus the eight fix-round commits through `9d56ad38`, which are review-passed but not yet approved or merged into `moat-port`. Recommendation: replay the fix round now and carry any later change to it by cherry-pick.
- **Q2. Replay form.** Linear `cherry-pick -x` series (recommended) versus a merge of `moat-fix-91` that keeps the dev-line SHAs. Both have the same single conflict.
- **Q3. Windows wheel.** The matrix ruling asks for Windows wheels for projects without a Windows waiver. `psz` imports CuPy unconditionally, and no ROCm CuPy exists for Windows (`cupy-rocm-7-0`: Linux x86_64 only). Options: (a) Linux wheels only; the Windows gate is still met by the source build and ctest of the library and CLI; the reason is recorded as jeff's ruling. (b) Build a Windows wheel that installs but cannot `import psz`. (c) Change `psz` to work without CuPy (scope beyond packaging). Recommendation: (a). This is a scope cut, so it needs jeff's answer before the porter builds wheels.
- **Q4. CuPy dependency.** Should the wheel declare `Requires-Dist: cupy-rocm-7-0`? It is the only ROCm CuPy and it worked here against TheRock 10.1 libraries. Upstream declares no CuPy (CUDA users choose their own `cupy-cuda*`). Recommendation: declare it on the ROCm wheel, so a plain install of the wheel gives a working `import psz`.
- **Q5. Version strings.** Bump only the wheel metadata (`pyproject.toml` -> `0.19.1+rocm10.2.0`), or also CMake's `project(... VERSION 0.19.0)` (shown by `cusz --version` and `cusz_version.h`), which upstream left at 0.19.0 at the 0.19.1 tag? Recommendation: wheel metadata only, leaving upstream's own CMake value alone.
- **Q6. Wheel contents.** Upstream's editable install puts the `cusz` CLI, C++ headers, CMake package files and shared libraries at the site-packages root. Recommendation: the release wheel ships only the `psz` package (with the libraries it needs inside it). The CLI and the C++ SDK stay a source build.
- **Q7. Windows documented build.** The dev line's 2026-12-04 review item 1 (the `lld-link` `build.ninja` edit and `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` are not in the build files) applies here unchanged. Does the fix land on `moat-fix-91` first (and get cherry-picked), or as a release-line commit?
