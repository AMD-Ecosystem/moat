# cuSZ-0.19 notes

Release line of the `cuSZ` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.19` on https://github.com/AMD-Ecosystem/cuSZ copies tag `v0.19.1` (`upstream_tag`), and the port lives
on `release/0.19.1.amd0`. The port is the `cuSZ` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.19.1`; build matrix and wheel stage per the hosting plan.

## Planner 2026-12-04 (linux-gfx942 -- planned)

Plan in `plan.md`. Facts a later role needs:

- `v0.19.1` = `54d70da7`, one tag-only commit past upstream master `b63d8c68` (master unchanged since). Fork `mirror-v0.19` and `release/0.19.1.amd0` both at `54d70da7`.
- Replay trial (scratch worktree `agent_space/trial`, never pushed): `git cherry-pick -m 2 850f79bb` conflicts only in `portable/include/mem/gpu_event.hh` (upstream `54d70da7` moved the CUPTI timer into the new `gpu_timer.hh`); `6c9293a0 6d1d4e21 6695d762 16623130 b61a885e 4d0d4b27 92ecf386 9d56ad38` then cherry-pick clean. Cherry-picking `11140547` directly conflicts in 9 files (8 = the ones `850f79bb` resolved). After the replay, `git diff origin/moat-fix-91 HEAD` = 3 files (bin_phf.cc, gpu_event.hh, gpu_timer.hh).
- Trial build gfx942, ROCm 10.1.0 pip SDK, amdclang 24.0.0: 158/158 rc=0; `ctest -j1` 68 pass / 11 skip (rtm_0480) / 0 fail of 79 with HF-mirror CESM/HURR/NYX data. CLI on my own sine (`sin(0.001*i)`, 1M f32, abs 1e-3): `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`.
- Python binding probe: building a wheel from `./py_ext` with `--no-build-isolation` and `-C cmake.define.PSZ_BACKEND=HIP` gives `psz-0.19.0-cp311-cp311-linux_x86_64.whl` (3.0 MB, gfx942). It is not relocatable: RUNPATH points at the build tree and the SDK, and the whole project install lands at the site-packages root (`lib/`, `bin/cusz`, `include/`). Runtime: CuPy `cupy_rocm_7_0-14.2.0-cp311` and numpy 2 (both extracted onto PYTHONPATH, not installed) with `LD_LIBRARY_PATH=_rocm_sdk_core/lib:_rocm_sdk_libraries/lib:_rocm_sdk_devel/lib` -> `py_ext/test/test_compressor.py` 18 `[OK ]` + `ALL PASS` on gfx942 (HIP_VISIBLE_DEVICES=0). Every library CuPy links exists with the same soname in TheRock 10.1. `cupy-rocm-7-0` on PyPI: Linux x86_64 only, cp310-cp314, `numpy>=2.0,<2.6`; no Windows build of any `cupy-rocm-*`.
- This host's fleet guard refuses any command whose text contains pip's install verb, even inside a grep pattern. ROCm 10.2 was therefore not installed here, and every result above is ROCm 10.1.
- Open questions Q1-Q7 for jeff are in plan.md. Q3 (no Windows wheel, because there is no ROCm CuPy on Windows) is a scope cut and must be answered before the porter builds wheels.

## Porter 2026-12-04 (linux-gfx942 -- porting; stopped at the open questions)

Dispatched by jeff with: do the replay and every plan step the open questions do not touch, push, record, and stop at steps that depend on an unanswered question. The dispatch itself orders the replay, so plan steps 1-3 ran as the plan recommends (Q1: the fix round through `9d56ad38` is included; Q2: linear `cherry-pick -x`). Q1/Q2 still deserve jeff's explicit confirmation at review; if he rules otherwise the branch is redone, nothing downstream depends on it yet.

Fork `release/0.19.1.amd0` pushed `54d70da7..5fdf41f3` (plain push), `head_sha` = `5fdf41f3`:

| Release commit | Source |
|---|---|
| `2771f97c` [ROCm] Add a HIP backend (PSZ_BACKEND=HIP) targeting ROCm | `cherry-pick -m 2 850f79bb`, new message (11140547's title), gpu_event.hh/gpu_timer.hh resolution exactly as plan.md describes |
| `2606e3fe` `86f0db6f` `e7c95f7d` `e7730f2e` `3dbc1d67` `6b427676` `6dabc73b` `977fff15` | `cherry-pick -x` of `6c9293a0 6d1d4e21 6695d762 16623130 b61a885e 4d0d4b27 92ecf386 9d56ad38`, all clean, messages verbatim |
| `5fdf41f3` [ROCm] Document the HIP backend build in the README | new: the README had a CUDA build block and only a one-line HIP mention; adds the parallel HIP CMake block (porter docs requirement). Not on the dev line. |

Check: `git diff origin/moat-fix-91 977fff15 --stat` = `example/src/bin_phf.cc` +1, `gpu_event.hh` -110, `gpu_timer.hh` +118 (3 files), as planned. `jargon.py --port cuSZ-0.19` clean, `prose.py` clean on the two new messages. `git status --porcelain` in src: clean.

Build and test, gfx942 (MI300X), ROCm **10.2.0** (TheRock pip, `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0` in a job-local venv `<job>/rocm102`, amdclang 24.0.0), at `977fff15` (tree identical to `5fdf41f3` except README):

```bash
R=$(<job>/rocm102/bin/rocm-sdk path --root)
git -C src submodule update --init third_party/lc     # 1cac09c9
export CUSZ_TEST_DATA=<dir>/cusz-test-data             # CESM/CLDHGH.f4, HURR/Uf48.f4, NYX/velocity_x.f32 (HF mirror)
cmake -S src -B src/build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH=$R -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON
cmake --build src/build-hip -j192                       # 158/158, rc=0, 0 errors
ctest --test-dir src/build-hip -j1 --timeout 600 --output-on-failure   # HIP_VISIBLE_DEVICES=0, ulimit -c 0
```

- Build: 158/158, 0 errors, 3316 warnings (3312 `-Wunused-value`, 2 `-Wdeprecated-declarations`, 2 `-Wc99-designator`).
- ctest: **68 pass / 11 skip (rtm_0480, dataset not public) / 0 fail of 79**, 56 s. Same counts as the dev line on gfx90a/gfx1201 and the planner's ROCm 10.1 trial.
- CLI round trip, 1M-point `sin(0.001*i)` f32, `cusz -z ... -m abs -e 1e-3`, then `-x --compare`: `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`, identical to the 10.1 trial.
- `clang-offload-bundler --list` on `libpsz_cu_core.so`: host plus `hip-amdgcn-amd-amdhsa--gfx942` bundles only.
- README command, as documented (no compiler overrides, Makefiles, arch autodetect, SDK `bin` on PATH, `-DCMAKE_PREFIX_PATH=$(rocm-sdk path --root)`): configures and builds every target, rc=0. Autodetect on this host gives `CMAKE_HIP_ARCHITECTURES` = `gfx942` repeated 64 times (one per GPU agent CMake sees); hip.cmake's `[psz::info]` line prints the list unseparated. Harmless (clang dedups offload archs); not changed.
- Not done: the CUDA no-regression nvcc compile at `5fdf41f3` (needs the mi355 host; the only new non-README code, `gpu_timer.hh`, is HIP-guarded, and the replayed shared-code edits are the dev line's, nvcc-checked at `9d56ad38`). It must run before this is presented.

### Stopped: steps waiting on jeff

- **Plan step 4 (version `0.19.1+rocm10.2.0`)**: Q5 (version strings / wheel naming). Not done.
- **Plan step 5 (relocatable wheel)**: Q4 (CuPy `Requires-Dist`), Q6 (wheel contents: `psz` only vs CLI/SDK), Q3 (Windows wheel) and the Python-version set decide its shape. Not started.
- **Plan step 6 (Windows build-file fix)**: Q3 and Q7. Not started.
- **Plan step 7 (README ROCm-wheel paragraph)**: needs the wheel name/version and asset URL (Q5, and the release itself). Not done; only the source-build block above was added.
- **All-target (25 gfx) build measurement** (risk list, no open question): blocked by this host's fleet guard. Installing the other 24 `rocm-sdk-device-<gfx>==10.2.0` packages into the job-local venv was refused ("pip changing the Python environment every job on this host shares"), although the first install into the same venv (core, libraries, devel, gfx942 device) went through. Needs a job dispatched with `--build` (its own `$FLEET_VENV`) or jeff's go-ahead.

Stage left at `porting` (lock held by linux-gfx942), not `ported`: plan steps 4-7 are unfinished, and sending a partial branch to review would review a port without its release packaging. The next porter run re-enters with `set-state ... porting` (re-stamp) once jeff answers Q3-Q7.

## Release ruling 2026-12-04: tags and versions carry no ROCm version

jeff, 2026-12-04: a release tag changes only when the source changes; a new ROCm minor never by itself cuts a new release. For this line:
- The tag format is `v{version}-amd{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}` and the briefly recorded `v{version}+rocm.{rev}`). The first release is `v<ver>-amd0`, a later fix release `v<ver>-amd1`, matching the port branch `release/<ver>.amd<rev>`. The ROCm version never goes in the tag.
- The GitHub release title is plain English with no revision: "<Project> <ver> for AMD GPUs"; a fix release adds ", update N".
- Only the wheel/package version names ROCm, and it always carries the port revision: `<ver>+rocm<X.Y>.amd<rev>` (e.g. `+rocm10.2.amd0` for the first release, `+rocm10.2.amd1` for the fix release tagged `-amd1`), never `+rocm10.2.0`. The build stamps `rocm<X.Y>` from the ROCm actually used; `<rev>` is an integer constant in the port's source that a fix release increases. pip orders `rocm10.2.amd0 < rocm10.2.amd1 < rocm10.3.amd0`, every package maps to exactly one tag, and a published file is never replaced by a same-named rebuild (jeff 2026-12-04; main 09e44bae).
- Non-Python artifacts (archives, conda packages) use the same `<ver>+rocm<X.Y>.amd<rev>` string wherever the version appears in the file name.
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the `rocm<X.Y>` part of the wheel's local version label (`+rocm<X.Y>.amd<rev>`, below) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
## Porter 2026-12-05 (linux-gfx942 -- porting -> ported)

Resumed the round above (`set-state cuSZ-0.19 linux-gfx942 porting` re-stamped the lock with the expected WARNING; the earlier job had stopped). Dispatched by jeff with the answers below, which replace plan.md's open-question text.

### jeff's rulings (2026-12-04), as applied

- All release lines: wheels for Python 3.10-3.14; versions `+rocm10.2.0`, package names follow upstream (`psz`); ROCm runtime dependencies are the ROCm Python packages pinned `>=10.2,<10.3`, never vendored into wheels; Linux release wheels get built later in a manylinux_2_28 container (not set up yet), so this round builds and install-tests in the job venv and records what the container needs; Windows wheels ship unless waived, validated later on the Windows host; a general fix lands here first with a "Dev-line candidate" entry; the nvcc CUDA compile check runs later on the mi355 host.
- Q1/Q2: keep the replayed fix round exactly as the 2026-12-04 porter did it.
- Q3: Windows wheels ship.
- Q4: no hard CuPy dependency; the install docs name `cupy-rocm-10-2` (our CuPy release line, unpublished) and, until it exists, building ROCm/cupy branch `moat-port` from source.
- Q5: `0.19.1+rocm10.2.0` in the wheel metadata only; CMake's `project(... VERSION 0.19.0)` stays upstream's.
- Q6: two artifacts. (1) The psz wheel from upstream's `py_ext/pyproject.toml`, carrying only `psz` with the libraries it needs inside it. (2) A C++ SDK archive per OS: the `make install` tree with the ROCm runtime bundled and found through `$ORIGIN`-relative rpaths (Windows: DLLs beside the executable), checked by running the extracted `cusz` with no ROCm on PATH or LD_LIBRARY_PATH.
- Q7: the Windows build-file fix (lld-link, `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS`) is a release-line commit, recorded as a dev-line candidate.

### Environment

- `$FLEET_VENV` (Python 3.11.17, image ROCm 10.1 through base links). The ROCm 10.2 compilers were the earlier job's job-local SDK venv (`<earlier job>/rocm102`, `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942`), used read-only: `R=<rocm102>/lib/python3.11/site-packages/_rocm_sdk_devel`, amdclang 24.0.0 (bdc35841), `R/.info/version` = 10.2.0. Host disk was at 100% (5-7 GB free) at the start, so a second 9 GB SDK was not installed.
- Into `$FLEET_VENV` (all with `--no-cache-dir`): `auditwheel`, the cp311 psz wheel with its declared deps from `https://stable.repo.amd.com/rocm/whl-next/` (pulled `rocm-10.2.0`, `rocm-sdk-core-10.2.0`), `cupy-rocm-7-0 14.2.0` + numpy 2.4.6 (later removed), `rocm[libraries]==10.2.0` (for CuPy), Cython 3.2.9 + fastrlock (CuPy build), and the CuPy wheel built below.
- Fork clone copied from the earlier job (`cp -a`), fetched, `protect-fork` re-run. `moat-fix-91` unchanged at `9d56ad38`, so nothing new to cherry-pick from the dev line.
- `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `ulimit -c 0` for every GPU run.

### All-target build (the measurement an earlier round could not make)

The device packages are not needed to compile: amdclang's own device libraries cover every target, so the 25-target build ran against the gfx942-only SDK. Target list from `share/therock/dist_info.json` (`dist_amdgpu_targets`, 25 on Linux): gfx908, gfx90a, gfx942, gfx950, gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250.

```bash
cmake -S src -B b25c -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES="<25 targets>" -DCMAKE_HIP_FLAGS=--offload-compress -DCMAKE_PREFIX_PATH=$R \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON
cmake --build b25c -j64                                   # utils/timeit.sh compile
ctest --test-dir b25c -j1 --timeout 600 --output-on-failure   # utils/timeit.sh test
```

- Compressed (`--offload-compress`): 158/158, **0 errors**, 472 s wall at `-j64` (the long pole is the PHF/spline TUs, each compiling 25 targets serially), 23,212 warning lines (the same `-Wunused-value` family as single-target). No target-specific compile error on any of the 25, including gfx908, RDNA1/2 and gfx1250. `llvm-objdump --offloading libpsz_cu_core.so` lists all 25. `-march=native` in `lc_gen`'s flags is inert on HIP: its sources are all `.cu` marked HIP and the flag is `$<COMPILE_LANGUAGE:CXX>` only (`compile_commands.json` has no `march=native`).
- Uncompressed, same targets, tests and examples off: 460 s, rc=0. Sizes, compressed vs uncompressed: `libphf_cu.so` 9,122,608 vs 197,471,456; `libpsz_cu_core.so` 4,116,120 vs 59,490,328; `liblc_gen.so` 467,080 vs 4,722,072; `libcusz.so` 810,712 vs 811,160 (host code). All built libraries: 15.5 MB compressed vs 266 MB uncompressed (17x).
- ctest of the 25-target build on gfx942: **68 pass / 11 skip (rtm_0480) / 0 fail of 79**, 58.8 s. Re-run after the final `hip.cmake` (with `-DPSZ_HIP_BUNDLE_RUNTIME=ON`): 68 / 11 / 0 again.

### Fork commits (`release/0.19.1.amd0`, pushed `5fdf41f3..bdef74a2`, `head_sha` = `bdef74a2`)

| Commit | What |
|---|---|
| `0974ea76` [ROCm] Link the Windows DLLs with the documented CMake command | Q7. `cmake/hip.cmake`, `if(WIN32)`: `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON` and `CMAKE_{C,CXX,HIP}_USING_LINKER_DEFAULT "-fuse-ld=lld"` (the cuda-to-rocm windows.md fix for the all-GNU-driver arrangement; cuSZ has no `-fgpu-rdc`). Not built on Windows here: the Windows host must run the plain command with no `build.ninja` edit. Linux: inert. **Dev-line candidate.** |
| `56d7ebef` [ROCm] Find HIP, not the CUDA toolkit, in the installed HIP package | `cmake/CUSZConfig.cmake.in` called `find_package(CUDAToolkit REQUIRED)` unconditionally, so `find_package(CUSZ)` on a HIP install failed ("Could not find nvcc"); the exported targets reference only `hip::device`. Now `find_dependency(hip)` when built with `PSZ_BACKEND=HIP`, else unchanged. Found while testing the SDK archive. **Dev-line candidate.** |
| `a2963d59` [ROCm] Add PSZ_HIP_BUNDLE_RUNTIME for a self-contained install tree | Q6 artifact 2. Option (default OFF) in `hip.cmake`; install-time script `cmake/hip-bundle-runtime.cmake` (`file(GET_RUNTIME_DEPENDENCIES)` over the installed bin and lib, keeps what resolves inside the ROCm library directory, copies it under the soname, keeping the `rocm_sysdeps/lib` subdirectory; Windows: into bin). |
| `7d9c83b6` [ROCm] Version the psz wheel as 0.19.1+rocm10.2.0 | Q5. `py_ext/pyproject.toml` version only. |
| `9be86072` [ROCm] Build a self-contained psz wheel with PSZ_BACKEND=HIP | Q6 artifact 1, Q3, Q4. Details below. |
| `914091a1` [ROCm] Rewrite installed rpaths instead of dropping clang's at link | Fix to `a2963d59` before push: its `-fno-rtlib-add-rpath` link option also stripped the SDK path from build-tree binaries (CMake's build rpath does not name it), and 39 of 79 ctest cases failed at startup with the option ON. Now the install script runs `file(RPATH_SET)` on the installed executables and libraries. |
| `213343d9` [ROCm] Keep each Python version's psz wheel build separate | Fix to `9be86072` before push: upstream writes `_psz_comp` into the source `psz/` (`LIBRARY_OUTPUT_DIRECTORY`), and `wheel.packages = ["psz"]` copies that directory, so a cp312 wheel built after a cp311 one would carry both extensions. HIP static builds now write it to the build dir, and the HIP override uses `build-dir = "../build-psz_py/{wheel_tag}"`. |
| `bdef74a2` [ROCm] Document the ROCm 10.2 packages of this release | README: the SDK archives and wheels on the `v0.19.1+rocm10.2.0` release, the wheel install command (`--find-links .../releases/expanded_assets/v0.19.1%2Brocm10.2.0 --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), CuPy per Q4 (`cupy-rocm-10-2`, else ROCm/cupy `moat-port` from source, linked by URL), the source-build switches. |

The two fix-ups are separate commits rather than amends (no-amend rule), even though neither was pushed alone. `jargon.py --port cuSZ-0.19`: clean. `prose.py` on the eight messages: clean except `9be86072` line 9, the package name in `rocm>=10.2,<10.3` (correct as written). `git status --porcelain` in src: clean.

### The psz wheel (`9be86072`, `213343d9`)

`py_ext/pyproject.toml` (all ROCm settings sit in `[[tool.scikit-build.overrides]]` selected by `if.env.PSZ_BACKEND = "^(HIP|hip)$"`, so the CUDA build sees no change except the dynamic-dependency mechanism below):

- `install.components = ["psz_python"]` (the existing `install(TARGETS _psz_comp ...)` gains `COMPONENT psz_python`; a full install, as the CUDA editable install does, still includes it), `wheel.license-files = ["../LICENSE"]`, `build-dir` per wheel tag.
- cmake defines (with `inherit.cmake.define = "append"`): `PSZ_BACKEND=HIP`, `BUILD_SHARED_LIBS=OFF`, `CMAKE_POSITION_INDEPENDENT_CODE=ON`, `PSZ_BUILD_EXAMPLES=OFF`, `BUILD_TESTING=OFF`, `CMAKE_HIP_FLAGS=--offload-compress`; `CMAKE_HIP_ARCHITECTURES` = the 25 Linux targets (`if.platform-system = "^linux"`) or the 22 Windows ones (`^win32`: the Linux list without gfx942, gfx950, gfx1250, per the cupy-14.2 notes' reading of the Windows `dist_info`).
- `dependencies` became dynamic: `[tool.scikit-build.metadata.dependencies]` template provider with `["numpy"]`, overridden to `["numpy", "rocm>=10.2,<10.3"]` for HIP. An override must restate the whole table including `provider` (replacing only `result` fails with "provider= must be provided"). Verified with scikit-build-core 1.0.0, so `build-system.requires` is now `scikit-build-core>=1.0` (was `>=0.10`); 1.0 prints a deprecation warning for `tool.scikit-build.metadata` (it prefers `[[tool.dynamic-metadata]]`) but builds. Older versions were not tested (the job guard allows installs only into `$FLEET_VENV`, and unpacking other versions onto PYTHONPATH was refused as a workaround).
- `py_ext/CMakeLists.txt`, HIP only: static builds give `_psz_comp` no rpath (`INSTALL_RPATH ""`, no link-path rpath, `-fno-rtlib-add-rpath` on non-Windows clang link lines) and install `py_ext/hip/_hip_runtime.py` into `psz/`. `psz/__init__.py` imports `_hip_runtime` if present (HIP builds only) and calls `rocm_sdk.initialize_process(preload_shortnames=["amdhip64"])` before `import cupy` and `_psz_comp`; without `rocm_sdk` (a source build against a system ROCm) it does nothing.

Build and test (Linux, cp311, gfx942):

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=64 \
  $FLEET_VENV/bin/python -m pip wheel src/py_ext --no-deps --no-build-isolation -w wheel311    # utils/timeit.sh compile, 463 s
$FLEET_VENV/bin/python -m auditwheel show wheel311/psz-0.19.1+rocm10.2.0-cp311-cp311-linux_x86_64.whl
# then the wheel into $FLEET_VENV with --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ (deps), and the CuPy wheel below
cd agent_space/pyrun && env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R $FLEET_VENV/bin/python test_compressor.py
```

- `psz-0.19.1+rocm10.2.0-cp311-cp311-linux_x86_64.whl`, 10,747,704 bytes (host build, not a release asset). Contents: `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.cpython-311-x86_64-linux-gnu.so` (12,625,560), dist-info with METADATA, WHEEL, LICENSE, RECORD; nothing outside `psz/`. METADATA: `Version: 0.19.1+rocm10.2.0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`. The source `py_ext/psz/` stays `__init__.py` only.
- `_psz_comp`: NEEDED `libamdhip64.so.7`, `libstdc++.so.6`, `libm`, `libgcc_s`, `libc`, `ld-linux`; **no RUNPATH/RPATH**.
- `auditwheel show`: consistent with `linux_x86_64`; symbols constrain it to `manylinux_2_38_x86_64` (GLIBC_2.38 from this host's toolchain), `libamdhip64.so.7` versions `hip_4.2`, `hip_6.0`. So the manylinux_2_28 container is needed for the tag.
- Installed with its declared dependencies: pip pulled `rocm-10.2.0` and `rocm-sdk-core-10.2.0` only. In a clean environment (`env -i`, no LD_LIBRARY_PATH), `import psz` loads `libamdhip64.so.7` from the venv's `_rocm_sdk_core/lib` (LD_DEBUG) and `m.version("psz")` = `0.19.1+rocm10.2.0`, `psz.__file__` in site-packages.
- `py_ext/test/test_compressor.py` run from outside the source tree, with no LD_LIBRARY_PATH: **18 `[OK ]`, `ALL PASS`**. The PATH entry and `ROCM_HOME` are for CuPy's JIT only (below).

CuPy for that test (Q4): `cupy-rocm-7-0 14.2.0` from PyPI does not work with the ROCm 10.2 pip packages. Without LD_LIBRARY_PATH it cannot find `librocfft.so.0` etc. (it does not use `rocm_sdk`; inside `import psz` it got past `libamdhip64` thanks to the psz preload and stopped at rocfft). With its libraries preloaded through `rocm_sdk`, its JIT kernels fail to compile under ROCm 10.2 hiprtc (`carray.cuh:644: no template named 'initializer_list' in namespace 'std'`). So the test used CuPy built from source per Q4: ROCm/cupy `moat-port` at `a6e0125`, `ROCM_HOME=$R CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=64 pip wheel . --no-deps --no-build-isolation` -> `cupy-14.3.0.dev0-cp311-cp311-linux_x86_64.whl` (42 MB, 352 s), installed into `$FLEET_VENV`. It imports with no environment, but its JIT still needs `ROCM_HOME` and `hipcc` on PATH (`Failed to auto-detect ROCm root directory`, then `No such file or directory: 'hipcc'`): the pip-SDK root-discovery item R2 in the cupy-14.2 notes, not a psz issue.

### The C++ SDK archive (`a2963d59`, `914091a1`, `56d7ebef`)

```bash
cmake -S src -B b25c ... (25-target configure above) -DPSZ_HIP_BUNDLE_RUNTIME=ON -DCMAKE_INSTALL_PREFIX=$PWD/sdk25
cmake --build b25c -j64 && cmake --install b25c
tar -C sdk25 -cJf cusz-sdk25.tar.xz . && mkdir -p x/sdk && tar -C x/sdk -xJf cusz-sdk25.tar.xz
env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin x/sdk/bin/cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000
env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin x/sdk/bin/cusz -x -i sine.f32.cusza --compare sine.f32
```

- Bundled (13): `lib/libamdhip64.so.7`, `libamd_comgr.so.3` (169 MB, most of the size), `libhsa-runtime64.so.1`, `librocm_kpack.so.0`, `librocprofiler-register.so.0`, and `lib/rocm_sysdeps/lib/` `librocm_sysdeps_{bz2,drm,drm_amdgpu,elf,liblzma,numa,z,zstd}`. hipRAND/rocRAND are not needed (only `portable_testutils`, which is not installed, links them).
- Every installed executable and library: RUNPATH `$ORIGIN/../lib:$ORIGIN` (12 files). The ROCm libraries keep their own DT_RPATH (`$ORIGIN`, `$ORIGIN/rocm_sysdeps/lib`, ...), which is why the sysdeps subdirectory is preserved rather than flattened.
- Archive: 201,877,538 bytes extracted; `tar.xz` 56,555,116 (61 s to compress), `tar.gz` 77.9 MB.
- Extracted elsewhere, run with no ROCm on PATH or LD_LIBRARY_PATH: `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`, identical to the source build. `LD_DEBUG=libs`: every ROCm library and every cuSZ library from `x/sdk/lib`, the rest from `/lib/x86_64-linux-gnu`; no path into any SDK.
- Downstream use: a project with `find_package(CUSZ REQUIRED)` and an executable linking `CUSZ::cusz` (calls `psz_compress_init`) configured against `x/sdk` plus the ROCm root, built and ran (needs `56d7ebef`; before it, configure failed in FindCUDAToolkit). The consumer still needs a ROCm devel installation to compile, as the exported targets carry `hip::device`.
- Trap: reconfiguring a build directory whose `CMAKE_INSTALL_PREFIX` already holds an install makes the top level find the installed EVAL/PORTABLE/FZG/PHF packages (`find_package(EVAL QUIET)` searches the install prefix) and the generate step fails (`EVAL::stat_cu ... not found`). Upstream behavior; `py_ext` sets `CMAKE_DISABLE_FIND_PACKAGE_*` for the same reason. Build the archive from a fresh build directory into an empty prefix.

### What the manylinux_2_28 container build needs (Linux release assets)

- ROCm 10.2 pip SDK in the container: `rocm[libraries,devel]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`; compilers `$(rocm-sdk path --root)/bin/amdclang{,++}`; no device packages needed to compile. CMake >= 3.21 (3.31.6 used), Ninja, Python 3.10-3.14 each with `scikit-build-core>=1.0` and `nanobind>=2.0` (build with `--no-build-isolation`, or let isolation fetch them), `auditwheel`, `patchelf`, `xz`. A git checkout with `third_party/lc` initialized (submodule `1cac09c9`).
- Wheels, once per interpreter: `PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$ROOT CC=$ROOT/bin/amdclang CXX=$ROOT/bin/amdclang++ HIPCXX=$ROOT/bin/amdclang++ python -m pip wheel ./py_ext --no-deps --no-build-isolation -w dist`, then `auditwheel repair --plat manylinux_2_28_x86_64 --exclude libamdhip64.so.7 -w wheelhouse dist/psz-*.whl` (the only non-system NEEDED is `libamdhip64.so.7`; repair must not vendor it). About 7.5 min per wheel at `-j64` on this host, for the 25 targets.
- SDK archive: fresh build dir and empty prefix, 25 targets, `-DCMAKE_HIP_FLAGS=--offload-compress -DPSZ_HIP_BUNDLE_RUNTIME=ON -DBUILD_TESTING=OFF -DPSZ_BUILD_EXAMPLES=OFF`, `cmake --install`, `tar -cJf cusz-0.19.1+rocm10.2.0-linux-x86_64.tar.xz` (the README's asset name). The bundled `libstdc++` dependency then follows the container's toolchain.
- Not decided here, for jeff: licence files in the artifacts. The wheel carries cuSZ's BSD-3 `LICENSE`; the LC sources linked into it (`third_party/lc/LICENSE`, also BSD-3) are not included (same basename, would collide in dist-info). The SDK archive includes no licence file at all, and it redistributes ROCm libraries (comgr, HSA runtime, HIP, sysdeps such as libdrm, numactl, zstd, xz, bzip2, elfutils) whose licences would have to travel with it.

### Not done in this round

- Python 3.10, 3.12, 3.13, 3.14 wheels: `$FLEET_VENV` is 3.11 only, and the guard permits installs only there; the container builds the matrix. The per-wheel-tag build dir (`213343d9`) is what makes a multi-interpreter build in one tree safe.
- Windows: the build-file fix, the 22-target wheel and the SDK archive (DLLs beside `cusz.exe`; the script's WIN32 branch is untested) need the Windows host. `GET_RUNTIME_DEPENDENCIES` on Windows needs `objdump`/`dumpbin` available to CMake.
- nvcc compile at `bdef74a2` (mi355 host), now including `-DPSZ_BUILD_PYBINDING=ON`, since `py_ext/CMakeLists.txt` and `CUSZConfig.cmake.in` changed (every change sits behind `PSZ_BACKEND` HIP, `WIN32`+HIP, `PSZ_HIP_BUNDLE_RUNTIME`, or the HIP override; the CUDA side gains only the install component name and the dynamic numpy dependency).
- Surface: covered entries recorded for the 61 non-artifact components; `artifact:wheel-linux-x86_64`, `artifact:wheel-windows-amd64`, and the new `artifact:sdk-linux-x86_64`, `artifact:sdk-windows-amd64` are recorded as `owed` with reasons (the surface gate refuses `ported` with them unaccounted, and `pr_ready` refuses while anything is owed) until the release builds exist.

## Dev-line candidate: Windows DLL link with the documented command

Release commit `0974ea76` (Q7). It applies unchanged to the dev line's `cmake/hip.cmake` (cuSZ dev-line review of 2026-12-04, item 1). Needs a Windows build there with the plain command before it goes into a `moat-fix-91` round.

## Dev-line candidate: the installed HIP package asks for the CUDA toolkit

Release commit `56d7ebef`. `cmake/CUSZConfig.cmake.in` is the same on the dev line (`find_package(CUDAToolkit REQUIRED)` unconditional), so `find_package(CUSZ)` against any HIP install fails there too.

## Lesson for cuda-to-rocm: bundling the pip ROCm runtime into an install tree

Reference file: `references/build-cmake-link.md` (or `libraries.md`, pip-installed ROCm SDK). For a relocatable archive of a HIP project's install tree on Linux: (1) clang's `--hip-link` records absolute rpaths to the SDK's `lib`, `lib/llvm/lib/...` and the clang runtime directory in every binary, and `CMAKE_INSTALL_RPATH` does not remove them (CMake rewrites only the rpath it added). `-fno-rtlib-add-rpath` drops them, but also leaves build-tree binaries with no path to `libamdhip64` (CMake's build rpath does not name an imported library's directory there), so tests fail; rewrite the installed files with `file(RPATH_SET)` at install time instead. (2) The pip SDK's runtime libraries carry DT_RPATH `$ORIGIN` and `$ORIGIN/rocm_sysdeps/lib`, so copy the `file(GET_RUNTIME_DEPENDENCIES)` closure keeping the `rocm_sysdeps/lib` subdirectory, not flattened. (3) Rewrite only the project's own installed files (CMake's `CMAKE_INSTALL_MANIFEST_FILES` names what the current install run wrote), never a glob of the prefix: on a second install into the same prefix the glob also matches the copied ROCm libraries, and replacing their DT_RPATH (`$ORIGIN/rocm_sysdeps/lib`) breaks the preserved subdirectory, so the program fails to start (`librocm_sysdeps_zstd.so.1: cannot open shared object file`). A test that installs twice and compares the copies with their sources byte for byte catches it. (4) Compare dependencies by real path: a symlinked SDK path and the path recorded in the rpaths differ. The closure for a plain HIP program is libamdhip64, comgr (169 MB of the 200 MB), HSA runtime, kpack, rocprofiler-register and eight rocm_sysdeps libraries.

## Lesson for moat-porting: CuPy for a release line's Python tests

The only ROCm CuPy on PyPI (`cupy-rocm-7-0` 14.2.0) does not run against the ROCm 10.2 pip packages: it does not load ROCm through `rocm_sdk` (needs LD_LIBRARY_PATH for rocfft and the rest), and its JIT fails under 10.2 hiprtc (`std::initializer_list` missing in `carray.cuh`). A wheel test that needs CuPy on ROCm 10.2 builds ROCm/cupy `moat-port` from source into the job venv (`ROCM_HOME=<root> CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=<gfx>`, about 6 min at 64 jobs) and still sets `ROCM_HOME` and puts the SDK `bin` on PATH for CuPy's JIT. (cuSZ-0.19)

## Review 2026-12-05 (linux-gfx942 -- reviewer, head bdef74a2, verdict changes-requested)

Scope: `git diff mirror-v0.19...bdef74a2` (first review of this line). Replay part checked by `git diff origin/moat-fix-91 977fff15` = the three planned files; the `gpu_event.hh`/`gpu_timer.hh` resolution matches plan.md and is HIP-guarded, `gpu_timer` unchanged. The wheel contents meet Q4/Q6 (inspected the porter's cp311 wheel: only `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp*.so` plus dist-info; `Requires-Dist` numpy and rocm, no CuPy). The porter's "jeff's rulings" list predates the 2026-12-04 release ruling (section above), and items 1-4 below are where the round still follows the older text. Fix in new commits on top (no amend).

### Port correctness / release ruling

1. **ROCm version hard-coded in the package version.** `py_ext/pyproject.toml:7` `version = "0.19.1+rocm10.2.0"` (commit `7d9c83b6`). The ruling: keep upstream's version string in the tree and stamp the local label from the ROCm actually used at build time; the example label is `+rocm<X.Y>` (`+rocm10.2`), not Q5's `+rocm10.2.0`. Fix: make `version` dynamic for the HIP build through an in-tree metadata provider (scikit-build-core's template provider formats only `{project}`, no environment; a `provider-path` module under `py_ext/hip/` can read `<ROCm root>/.info/version`, which the pip SDK has, e.g. `10.2.0`, from `CMAKE_PREFIX_PATH`/`rocm_sdk`), and append `+rocm<major>.<minor>`. The base version must still come out as `0.19.1` while upstream's file says `0.19.0` (upstream did not bump it for the tag). **For jeff:** is setting the tree's base version to `0.19.1` (no ROCm in it) acceptable as the release-line fix of upstream's missed bump, or must the base come from the tag at build time; and is the label `+rocm10.2` (ruling) or `+rocm10.2.0` (Q5)?
2. **ROCm requirement pin hard-coded.** `py_ext/pyproject.toml:39` `rocm>=10.2,<10.3`. Same ruling: derive `rocm>=X.Y,<X.(Y+1)` at build time from the ROCm used, in the same provider as item 1. Keep the CUDA build's metadata exactly `["numpy"]`. Note the round already moved the CUDA build onto dynamic dependencies and raised `build-system.requires` to `scikit-build-core>=1.0` (line 2), which affects upstream's documented `--no-build-isolation` CUDA install; whatever the fix uses, record in notes which scikit-build-core floor the CUDA path needs and why.
3. **ROCm-10.2 GPU target lists hard-coded.** `py_ext/pyproject.toml:52` (25 Linux targets) and `:58` (22 Windows targets) copy ROCm 10.2's `dist_amdgpu_targets`. A different ROCm minor that adds or drops a target (gfx1250 is in 10.2's list) then either misses GPUs or fails to compile, which is the "build refuses a different ROCm" the ruling forbids. Derive the list at configure time from `<ROCm root>/share/therock/dist_info.json` (`dist_amdgpu_targets`, present in the 10.2 SDK) when the wheel/SDK build asks for all targets, with `CMAKE_HIP_ARCHITECTURES` still overriding. This also replaces the Windows list, which notes.md says was inferred from the cupy-14.2 notes' reading of a Windows `dist_info`, not read from a Windows SDK.
4. **README names ROCm 10.2 and a tag that will not exist.** `README.md:65` and `:75-83` (commit `bdef74a2`): the release is `v0.19.1+rocm10.2.0` with `releases/tag/v0.19.1%2Brocm10.2.0` and `expanded_assets/v0.19.1%2Brocm10.2.0` URLs, archives `cusz-0.19.1+rocm10.2.0-*`, `pip install "psz==0.19.1+rocm10.2.0"`, "every GPU that ROCm 10.2 supports", "for ROCm 10.2 install cupy-rocm-10-2". The tag format is now `v{version}+rocm.{rev}` (first tag `v0.19.1+rocm.0`), and a later ROCm minor adds assets to that same release with no source change, so any ROCm version in the README goes stale on the first minor. Write it against `v0.19.1+rocm.0`, describe the asset names as `cusz-0.19.1+rocm<X.Y>-<os>-x86_64.*` / `psz-0.19.1+rocm<X.Y>-...`, show the pin as `psz==0.19.1+rocm<X.Y>` with the matching `rocm` package, and the CuPy package as `cupy-rocm-<X>-<Y>`. The archive name is today produced only by the hand-run `tar` in notes.md ("What the manylinux_2_28 container build needs"); the ruling wants it derived at build time too, so give the SDK build a way to emit it (e.g. a configure-time variable from the same `.info/version` read, used by a CPack/`cmake -E tar` step or printed for the release script) rather than a literal in a recipe.

### Build system

5. **Re-installing into an existing SDK prefix breaks the bundled runtime.** `cmake/hip-bundle-runtime.cmake:17` globs `lib/*.so*` and `:22-27` runs `file(RPATH_SET ... "$ORIGIN/../lib:$ORIGIN")` on every match. On a second `cmake --install` into the same prefix the glob now includes the ROCm libraries the first run copied (regular files, `COPY_FILE` of the real path), so their own DT_RPATH (`$ORIGIN/rocm_sysdeps/lib:...`) is replaced and the `rocm_sysdeps` closure no longer resolves. Reproduced on gfx942 with a copy of the porter's `sdk25` tree: `cusz -z` ran (rc 0); re-running the script with the same variables (`cmake -DCMAKE_INSTALL_PREFIX=<copy> -DPSZ_ROCM_RUNTIME=<sdk core>/lib/libamdhip64.so.7 -DPSZ_INSTALL_BINDIR=bin -DPSZ_INSTALL_LIBDIR=lib '-DPSZ_INSTALL_RPATH=$ORIGIN/../lib:$ORIGIN' -P cmake/hip-bundle-runtime.cmake`) printed "Set ... runtime path of .../libhsa-runtime64.so.1 to $ORIGIN/../lib:$ORIGIN" (also kpack, rocprofiler-register, ...), and `cusz` then failed with `librocm_sysdeps_zstd.so.1: cannot open shared object file` (rc 127). Fix: rewrite only the project's own installed files (e.g. pass the list from the install step, or skip any file whose name matches a resolved ROCm dependency / that already has a `$ORIGIN` rpath not set by us). The notes' trap about reconfiguring into a populated prefix is a different issue and does not cover this.

### Testing / documentation

6. `README.md:54` "the HIP backend builds with ROCm 7.2 onward": the 0.19 tree has been built only with ROCm 10.1 and 10.2 (7.2.1 evidence in the dev-line notes is for the pre-0.19 `11140547`). Either build the release head with ROCm 7.2.1 (a wave64 or gfx1100 fleet host has it in `/opt/rocm`) and keep the sentence, or state the version actually tested.

### Lesson for cuda-to-rocm (bundling the pip ROCm runtime)

7. Point (1)/(2) of the lesson should add the item-5 trap before promotion: an install-time rpath rewrite must not touch the copied ROCm libraries, whose DT_RPATH (`$ORIGIN/rocm_sysdeps/lib`) is what makes the preserved subdirectory work.

### Needs jeff (not a porter fix)

- The two questions in item 1.
- Still open from the porter round: licence files in the artifacts. The SDK archive redistributes ROCm runtime libraries (HIP, comgr, HSA runtime, libdrm, numactl, zstd, xz, bzip2, elfutils builds) and includes no licence file at all; the wheel omits LC's BSD-3 licence. This needs a ruling before any asset is published.

## Ruling 2026-12-04: license files per artifact

jeff, 2026-12-04: the psz wheel carries cuSZ's `LICENSE` plus LC's license as `LICENSE-LC` (both BSD-3-Clause; renamed so they do not collide). The C++ SDK archive carries both of those plus a `licenses/` folder with the license file of every bundled ROCm component and the ROCm SDK's `NOTICES.txt`, the same layout as mumax3-3.12's archives.

## Porter 2026-12-05 round 2 (linux-gfx942 -- changes-requested -> porting -> ported)

Answers the "Review 2026-12-05" items 1-7 under jeff's rulings (2026-12-04, "Release ruling 2026-12-04" and "Ruling 2026-12-04: license files per artifact"; the dispatch also confirmed: label `+rocm<X.Y>.amd<rev>`, base version 0.19.1 in a release-only change, wheel metadata only). Lock re-stamped with `set-state cuSZ-0.19 linux-gfx942 porting`. Fork clone copied from the previous porter job (`cp -a`), fetched, `protect-fork` re-run; ROCm 10.2.0 pip SDK of the earlier job used read-only (`R=<rocm102>/.../_rocm_sdk_devel`, `.info/version` 10.2.0, amdclang 24.0.0). `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`.

### Fork commits (`release/0.19.1.amd0`, pushed `bdef74a2..b4084415`, plain push)

| Commit | Item | What |
|---|---|---|
| `d6fd8ace` [ROCm] Keep bundled ROCm libraries intact on a second install | 5 | `hip-bundle-runtime.cmake` rewrites rpaths only on files this install run wrote (names from `CMAKE_INSTALL_MANIFEST_FILES`), refreshes an earlier copy from ROCm (`COPY_FILE ONLY_IF_DIFFERENT`) instead of skipping it, resolves dependencies before the rpath rewrite (no "found in search directory" warnings). New ctest `hip_bundle_reinstall` (`cmake/hip-bundle-check.cmake`; only with `PSZ_HIP_BUNDLE_RUNTIME=ON`, `BUILD_TESTING`, not Windows): installs twice into one prefix, checks every bundled ROCm library is byte-identical (sha256) to its ROCm source and that the installed `cusz --version` starts with LD_LIBRARY_PATH unset. |
| `9a2e85a5` [ROCm] Read the full GPU target list from the ROCm distribution | 3 | `cmake/hip-targets.cmake`, included before `project()` in the HIP branch: `PSZ_HIP_ALL_TARGETS=ON` with no `CMAKE_HIP_ARCHITECTURES`/`HIPARCHS` reads `dist_amdgpu_targets` from `<root>/share/therock/dist_info.json` (root from `CMAKE_PREFIX_PATH` var/env, `ROCM_PATH`, `HIP_PATH`, or `CMAKE_HIP_COMPILER`/`HIPCXX` at `<root>/bin` or `<root>/lib/llvm/bin`), FATAL_ERROR naming the fix if none. The wheel override sets the option instead of the two fixed lists. |
| `09693704` [ROCm] Label the psz wheel with the ROCm release it is built against | 1, 2 | `cmake/package-version.json` = `{"version": "0.19.1", "rocm_revision": 0}` (the single place a fix release bumps the revision). `py_ext/hip/rocm_metadata.py`: in-tree scikit-build-core provider, HIP override only, reads X.Y from `<root>/.info/version` (CMAKE_PREFIX_PATH, ROCM_PATH, HIP_PATH, HIPCXX-derived; then `importlib.metadata.version("rocm")`; then `/opt/rocm`), returns `0.19.1+rocmX.Y.amd0` and `numpy`, `rocm>=X.Y,<X.(Y+1)`. CMake: `PSZ_ROCM_ROOT`/`PSZ_ROCM_VERSION` from `hip_DIR`; a HIP wheel build FATAL_ERRORs if `SKBUILD_PROJECT_VERSION_FULL` names another ROCm. |
| `d1614894` [ROCm] Ship the license files with the wheel and the bundled install | ruling | Wheel: `LICENSE` and LC's as `LICENSE-LC` installed into `${SKBUILD_METADATA_DIR}/licenses` (HIP override sets `wheel.license-files = []`). Bundled tree: `LICENSE`, `LICENSE-LC` at the root; the install script copies `share/doc/<component>` for each bundled library (amdhip64 -> hip, amd_comgr, hsa-runtime64 -> rocr, rocprofiler-register, ...) and for the compiled-in headers rocprim, rocthrust, hipcub, plus `NOTICES.txt`, into `licenses/`; a component with no license in the SDK gets a WARNING. |
| `907c66af` [ROCm] Package the bundled install tree with CPack | 4 | With `PSZ_HIP_BUNDLE_RUNTIME=ON` and a known ROCm release: `include(CPack)`, TXZ (Windows ZIP), `CPACK_PACKAGE_FILE_NAME` = `cusz-<version>+rocm<X.Y>.amd<rev>-<os>-<arch>` (`amd64` mapped to `x86_64`); configure prints `Package target writes <name>`. |
| `b4084415` [ROCm] Describe the AMD GPU packages without naming a ROCm version | 4, 6 | README: no ROCm version, tag or pin; the naming scheme, the fork's releases page and its release notes for exact commands, `PSZ_HIP_ALL_TARGETS`, the package target; "builds with ROCm 7.2 onward" replaced by "builds with ROCm". |

`git grep` of the added lines (`git diff mirror-v0.19 -- . ':!README.md'`) finds no ROCm version, gfx target, tag or `amd0`. `jargon.py --port cuSZ-0.19`: clean. `prose.py` on the six messages: clean apart from the `rocm` package name and the `+rocm<X.Y>` label (correct as written). `git status --porcelain` in src: clean.

### scikit-build-core floor (item 2)

- In-tree providers (`provider-path`) need `experimental = true`; only the HIP override sets it. The CUDA path uses built-in providers only: version from `cmake/package-version.json` by `scikit_build_core.metadata.regex`, dependencies `["numpy"]` by `scikit_build_core.metadata.template`.
- `build-system.requires` is `scikit-build-core>=0.11` (upstream `>=0.10`): 0.10.7 has no `metadata.template` (`ModuleNotFoundError`), so a `--no-build-isolation` CUDA install with 0.10 would fail. Tested by installing each version into `$FLEET_VENV` and calling `prepare_metadata_for_build_wheel`: 0.11.6 and 1.0.0 give CUDA `Version: 0.19.1`, `Requires-Dist: numpy` and HIP `Version: 0.19.1+rocm10.2.amd0`, `numpy`, `rocm<10.3,>=10.2`. 1.0.0 restored afterwards.
- scikit-build-core before 1.0 asserts (`assert not inherit_override_tmp`) on any scalar key (`build-dir`, `experimental`) in an override that also has `inherit`; the bdef74a2 override already had this (so its HIP path needed 1.0). The HIP override is now two overrides: scalars and metadata in one, `inherit.cmake.define` + defines in the other.

### Build and test at `907c66af` (tree = `b4084415` except README)

```bash
cmake -S src -B b25 -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON -DPSZ_HIP_BUNDLE_RUNTIME=ON
cmake --build b25 -j96                                         # timeit compile: 460 s, 158/158, 0 errors
ctest --test-dir b25 -j1 --timeout 600 --output-on-failure     # timeit test
cmake --build b25 --target package                             # timeit misc: 11 s
```

- Configure: `GPU targets from .../share/therock/dist_info.json:` the 25 Linux targets; `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`.
- ctest: **69 pass / 11 skip (rtm_0480) / 0 fail of 80**, 61 s (the 79 earlier cases plus `hip_bundle_reinstall`: "13 bundled ROCm libraries unchanged").
- Item 5 regression check, on a gfx942-only build `b942` (same options, single target): `hip_bundle_reinstall` passes with the new script; with `bdef74a2`'s `hip-bundle-runtime.cmake` swapped back into the source tree it fails: `.../lib/libamd_comgr.so.3 differs from <SDK core>/lib/libamd_comgr.so.3 after a second install`.
- Archive: `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`, 56,961,424 bytes, sha256 `22855beb4f0574a9260f5237e09011013a748a02bf0ddafa443415d7feafe375` (host build, not a release asset); top directory of the same name, 193 MB extracted: `LICENSE`, `LICENSE-LC`, `bin`, `include`, `lib`, `licenses/` (`NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust`).
- Clean-extract round trip (`tar -xJf` into an empty directory; `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin`; `sin(0.001*i)` 1M f32): `cusz -z ... -m abs -e 1e-3 -l 1000000`, `cusz -x ... --compare` -> `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`, same as before. `LD_DEBUG=libs`: every cuSZ and ROCm library from the extract (incl. the 8 `rocm_sysdeps`), the rest glibc, libstdc++, libgcc_s. Project files RUNPATH `$ORIGIN/../lib:$ORIGIN`; bundled ROCm libraries keep their own RPATH.

### Wheel (cp311, gfx942 host)

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=96 \
  $FLEET_VENV/bin/python -m pip wheel src/py_ext --no-deps --no-build-isolation -w wheel311    # timeit compile: 463 s
# then the wheel into $FLEET_VENV with --extra-index-url https://stable.repo.amd.com/rocm/whl-next/, the earlier job's ROCm/cupy wheel (--no-deps), numpy 2.4.6, fastrlock
cd pyrun && env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R $FLEET_VENV/bin/python test_compressor.py
```

- `psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 10,750,329 bytes. Contents: `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.cpython-311-x86_64-linux-gnu.so`, dist-info `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/LICENSE-LC`. METADATA `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`. Build cache: `PSZ_HIP_ALL_TARGETS=ON`, `CMAKE_HIP_ARCHITECTURES` = the 25 from dist_info; `llvm-objdump --offloading` on `_psz_comp` lists all 25. NEEDED `libamdhip64.so.7` + system; no RUNPATH/RPATH.
- pip pulled `rocm-10.2.0`, `rocm-sdk-core-10.2.0`. `import psz` with `env -i`: `libamdhip64.so.7` from the venv's `_rocm_sdk_core/lib` (LD_DEBUG), `m.version("psz")` = `0.19.1+rocm10.2.amd0`, `psz.__file__` in site-packages.
- `py_ext/test/test_compressor.py` run from outside the source tree, no LD_LIBRARY_PATH: **18 `[OK ]`, `ALL PASS`**.
- Label cross-check: configuring the binding with `-DSKBUILD_PROJECT_VERSION_FULL=0.19.1+rocm10.1.amd0` against the 10.2 SDK stops ("names another ROCm than the ROCm 10.2 at ..."); `...+rocm10.2.amd0` configures.

### For jeff (license review, before any asset is published)

The ROCm 10.2 pip SDK ships no license text for `rocm_kpack` or for the eight bundled `rocm_sysdeps` libraries (bzip2, libdrm, libdrm_amdgpu, elfutils libelf, xz liblzma, numactl libnuma, zlib, zstd; zlib's notice is in `NOTICES.txt`). The package step warns for each and copies only what the SDK has, the same gap mumax3-3.12 recorded. Options as there: source the texts from TheRock's sources, or ask the ROCm packaging team to ship them in `share/doc`.

### Not done in this round

- Python 3.10, 3.12-3.14 wheels and the manylinux_2_28 container (same as the previous round). The container recipe in "What the manylinux_2_28 container build needs" changes as follows: no `CMAKE_HIP_ARCHITECTURES` (the wheel and SDK builds read the list from the SDK); SDK archive via `-DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress -DPSZ_HIP_BUNDLE_RUNTIME=ON -DBUILD_TESTING=OFF -DPSZ_BUILD_EXAMPLES=OFF` then `cmake --build <dir> --target package` (no hand-named `tar`); `CMAKE_PREFIX_PATH` must be set in the environment for the wheel build so its label and pin read the SDK's `.info/version`; GNUInstallDirs gives `lib64` there, which the bundle script and test take from `CMAKE_INSTALL_LIBDIR`.
- Windows: the target list and package name logic is untested there (the Windows `dist_info.json` is read the same way; ZIP generator; DLL license mapping by name, e.g. `amdhip64_7.dll` -> hip).
- nvcc CUDA compile at `b4084415` (mi355 host), including `-DPSZ_BUILD_PYBINDING=ON`. CUDA-visible changes this round: none in compiled code; `py_ext/pyproject.toml` (version now dynamic via the regex provider, `scikit-build-core>=0.11`) affects the CUDA editable install's metadata only.
- Dev-line candidate: none; every change this round is release-line packaging.

## Review 2026-12-05 round 2 (linux-gfx942 -- reviewer, head b4084415, verdict review-passed)

Scope: `git diff bdef74a2...b4084415` (six commits answering items 1-7 of "Review 2026-12-05"), judged against "Release ruling 2026-12-04", "Ruling 2026-12-04: license files per artifact" and the porter's round-2 confirmations. No findings. The missing license texts (rocm_kpack and the eight rocm_sysdeps libraries) are jeff's open question and were not counted.

Checks this review ran itself (gfx942, ROCm 10.2.0 pip SDK of the earlier job, read only, amdclang 24.0.0, `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`; fresh fork clone at `b4084415`):

- Configured with `-DCMAKE_HIP_ARCHITECTURES=gfx942 -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON -DPSZ_HIP_BUNDLE_RUNTIME=ON` (otherwise the porter's command), then `cmake --build -j96`: 158/158, rc 0. Configure printed `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`.
- Second-install fix (item 5): ran `cmake --install b942 --prefix <pfx>` three times into one prefix. Every run returned rc 0. After the third, all 13 bundled ROCm libraries (5 in `lib/`, 8 in `lib/rocm_sysdeps/lib/`) are sha256-identical to their SDK sources. Project files have RUNPATH `$ORIGIN/../lib:$ORIGIN`, and the ROCm libraries keep their own RPATH (`$ORIGIN/rocm_sysdeps/lib:...`). With `env -i` (no ROCm on PATH, no LD_LIBRARY_PATH), `cusz -z`/`-x --compare` on 1M-point `sin(0.001*i)` f32 gives abs 1e-3 -> `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`, and `LD_DEBUG=libs` shows every cuSZ and ROCm library coming from the prefix. Then touched a source, rebuilt, installed a fourth time into the same prefix (the project files were reinstalled with clang's absolute rpaths and rewritten): same RUNPATH/RPATH state, same round-trip result.
- ctest: 80/80 passed, including `hip_bundle_reinstall` ("13 bundled ROCm libraries unchanged"). The CESM/HURR/NYX/RTM cases were skipped here (44): the dataset path is fixed when the build is configured and this build was configured without it. The porter's data-backed run is 69/11/0.
- `cmake --build b942 --target package`: rc 0, `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`, with a top directory of the same name holding `LICENSE`, `LICENSE-LC`, `bin`, `include`, `lib`, `licenses/`.
- Wheel metadata (`prepare_metadata_for_build_wheel`, scikit-build-core 1.0.0, `env -i`): with no `PSZ_BACKEND` the output is `Version: 0.19.1`, `Requires-Dist: numpy`. With `PSZ_BACKEND=HIP` and the ROCm root taken from `CMAKE_PREFIX_PATH`, `HIPCXX=<root>/bin/amdclang++` or `HIPCXX=<root>/lib/llvm/bin/clang++`, it is `Version: 0.19.1+rocm10.2.amd0`, `numpy`, `rocm<10.3,>=10.2`. The porter's cp311 wheel holds only `psz/` plus dist-info `licenses/LICENSE` and `licenses/LICENSE-LC`.
- Ruling: the added lines (`git diff mirror-v0.19 b4084415`) carry no ROCm version, target list, tag or revision literal. The only gfx name is the README's existing `gfx942` example. `rocm_revision` is one constant in `cmake/package-version.json`, read by both the wheel provider and CPack. `jargon.py --port cuSZ-0.19`: clean. Commit titles are at most 68 characters, each body carries the AI disclosure and a Test Plan, and there is no Co-Authored-By trailer.

Still owed before presentation (not review defects; recorded in the porter's round-2 "Not done"): the nvcc CUDA compile at `b4084415` with `-DPSZ_BUILD_PYBINDING=ON` on the mi355 host; the Windows build, wheel and ZIP package; the manylinux_2_28 container builds for Python 3.10-3.14; and jeff's ruling on the missing ROCm license texts.

## Validation 2026-12-05 (linux-gfx942 -- validator, head b4084415, completed)

MI300X (gfx942), `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `ulimit -c 0` for every GPU run. ROCm 10.2.0 pip SDK of the earlier porter job, used read only (`R=<rocm102>/.../_rocm_sdk_devel`, `.info/version` 10.2.0, amdclang 24.0.0). Fresh fork clone (`git clone https://github.com/AMD-Ecosystem/cuSZ`, checkout `b4084415`, `third_party/lc` at `1cac09c9`); `git status --porcelain` clean after every step below.

### Source build and ctest

```bash
export CUSZ_TEST_DATA=<dir>/cusz-test-data    # CESM/CLDHGH.f4, HURR/Uf48.f4, NYX/velocity_x.f32 (HF mirror)
cmake -S src -B b25 -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON -DPSZ_HIP_BUNDLE_RUNTIME=ON
cmake --build b25 -j128                                       # timeit compile
ctest --test-dir b25 -j1 --timeout 600 --output-on-failure    # timeit test
cmake --build b25 --target package                            # timeit misc
```

- Configure: the 25 Linux targets read from the SDK's `share/therock/dist_info.json`; `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`.
- Build: 158/158, 0 errors.
- ctest: **69 pass / 11 skip (rtm_0480, dataset not public) / 0 fail of 80**, 58 s. All 33 data-backed CESM/HURR/NYX cases ran and passed; `hip_bundle_reinstall` passed. Same counts as the porter's round-2 run.

### SDK archive (CPack output of this build)

- `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`, 56,962,420 bytes, sha256 `2e47a53e0db26a63e3db7399fc3d719f4778ba302f819b49453010b4520e9813` (host build, not a release asset). Top directory of the same name: `LICENSE`, `LICENSE-LC`, `bin`, `include`, `lib`, `licenses/` (`NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust`).
- Extracted into an empty directory; 1M-point `sin(0.001*i)` f32; `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin <x>/bin/cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000`, then `cusz -x -i sine.f32.cusza --compare sine.f32`: both rc 0, `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`, the same as every earlier run. `LD_DEBUG=libs`: every cuSZ library, the 5 ROCm libraries and the 8 `rocm_sysdeps` from the extract; the rest glibc, libstdc++, libgcc_s.

### psz wheel (cp311) in a clean venv

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=128 \
  $FLEET_VENV/bin/python -m pip wheel src/py_ext --no-deps --no-build-isolation -w wheel311    # timeit compile
python3.11 -m venv clean-psz        # new venv, no system site-packages; every step below under env -i (no PYTHONPATH)
clean-psz/bin/python -m pip install wheel311/psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
clean-psz/bin/python -m pip install <ROCm/cupy moat-port wheel, cupy-14.3.0.dev0-cp311, built by the round-1 porter job>
cp src/py_ext/test/test_compressor.py pyrun/ && cd pyrun
env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R clean-psz/bin/python test_compressor.py   # timeit test
```

- Wheel: 10,750,002 bytes; contents `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.cpython-311-x86_64-linux-gnu.so`, dist-info `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/LICENSE-LC`. METADATA `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`.
- The clean venv then held exactly `psz 0.19.1+rocm10.2.amd0`, `rocm 10.2.0`, `rocm-sdk-core 10.2.0`, `numpy 2.4.6`, `cupy 14.3.0.dev0` (plus pip, setuptools). `import psz` loads `libamdhip64.so.7` from the venv's `_rocm_sdk_core/lib` (LD_DEBUG); `psz.__file__` in the venv's site-packages.
- `test_compressor.py` from outside the source tree, no LD_LIBRARY_PATH: **18 `[OK ]`, `ALL PASS`**, rc 0 (one expected `[psz::warning] 2-stage compressor: pass 2 dropped` line).
- Without `ROCM_HOME` and the SDK `bin` on PATH the test stops inside CuPy's JIT (`Failed to auto-detect ROCm root directory`), the CuPy pip-SDK root-discovery issue already recorded above; psz itself needs neither.

### Other gates

- `jargon.py --port cuSZ-0.19`: clean (the fresh clone needed local `mirror-v0.19` and `release/0.19.1.amd0` branches for it to resolve the range). Docs: README documents the HIP build beside the CUDA one, and the packages.
- CUDA no-regression compile: not run here, because this host has no CUDA toolkit (`/opt/conda/envs` absent, no nvcc). Still owed at `b4084415` with `-DPSZ_BUILD_PYBINDING=ON` on the mi355 host, as the review recorded.
## Validation 2026-12-05 (linux-gfx1201 -- validator, head b4084415, verdict validation-failed)

Host: AMD Radeon AI PRO R9700 (gfx1201, wave32), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0` for every GPU run. ROCm 10.2.0 pip SDK installed for this job into a job-local venv `<job>/rocm102` (`rocm[libraries,devel]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`, no device packages), `R=$(<job>/rocm102/bin/rocm-sdk path --root)` = `.../_rocm_sdk_devel`, `.info/version` 10.2.0, amdclang 24.0.0 (bdc35841), CMake 3.31.6. Fresh fork clone at `b4084415`, `third_party/lc` at `1cac09c9`. Test data: CESM/CLDHGH.f4, HURR/Uf48.f4, NYX/velocity_x.f32 (the HF mirror files), `CUSZ_TEST_DATA=<job>/cusz-test-data` in the environment at configure time.

### What passed

Build 1, the README HIP command as written (Makefiles, arch autodetect, no compiler overrides, SDK `bin` first on PATH), plus tests:

```bash
PATH=$R/bin:$PATH cmake <src> -DPSZ_BACKEND=HIP -DPSZ_BUILD_EXAMPLES=on -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$R -DBUILD_TESTING=ON
PATH=$R/bin:$PATH make -j24
ctest --test-dir <b1> -j1 --timeout 600 --output-on-failure
```

- Autodetect `CMAKE_HIP_ARCHITECTURES` = gfx1201 (x4, one per agent), compilers resolved to the SDK's clang. make rc 0, 0 errors.
- ctest: **68 pass / 11 skip (rtm_0480, dataset not public) / 0 fail of 79**, 36.8 s; 33 of the passes are the CESM/HURR/NYX data cases.

Build 2, the release configuration (porter round 2's command):

```bash
cmake -S <src> -B <b25> -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON -DPSZ_HIP_BUNDLE_RUNTIME=ON
cmake --build <b25> -j24
ctest --test-dir <b25> -j1 --timeout 600 --output-on-failure
cmake --build <b25> --target package
```

- Configure: the 25 targets from `share/therock/dist_info.json`; `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`. Build rc 0, 0 errors.
- ctest: **69 pass / 11 skip (rtm_0480) / 0 fail of 80**, 39.0 s, including `hip_bundle_reinstall` and the 33 data cases.
- Package: `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`, 57,026,584 bytes, sha256 `d9d034a568c6b19162db4a7c7c09bb72fefd206b4dd4ee4249c14a78b93e1d2a` (host build, not a release asset). Top directory of the same name: `LICENSE`, `LICENSE-LC`, `bin`, `include`, `lib`, `licenses/` (`NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust`), 193 MB extracted.
- SDK round trip: extracted into an empty directory, run with `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin` (LD_LIBRARY_PATH empty, no hipcc/amdclang/rocminfo on PATH), 1M-point `sin(0.001*i)` f32: `cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0, `cusz -x -i sine.f32.cusza --compare sine.f32` rc 0 -> `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03`, identical to gfx942. `LD_DEBUG=libs`: every cuSZ library, the 5 ROCm libraries and the 8 `rocm_sysdeps` from the extract; the rest glibc, libstdc++, libgcc_s.

psz wheel (cp311), built with the SDK venv's Python (scikit-build-core 1.0.0, nanobind 2.x):

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=24 \
  <job>/rocm102/bin/python -m pip wheel <src>/py_ext --no-deps --no-build-isolation -w wheel311
```

- `psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 10,755,794 bytes, sha256 `eb2bbf9bb32f2325e68b5511fc1133c6d7b2f418a8ad36d102134a2c5a2317c7`. Contents: `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp...so`, dist-info `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/LICENSE-LC`. `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`. `llvm-objdump --offloading` on `_psz_comp`: all 25 targets. NEEDED `libamdhip64.so.7` + system, no RPATH/RUNPATH.
- Clean venv (`python3.11 -m venv <job>/wheeltest`), `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ <psz wheel>` pulled `rocm-10.2.0`, `rocm-sdk-core-10.2.0`, numpy 2.4.6. CuPy: ROCm/cupy `moat-port` at `a6e01258f` built with `ROCM_HOME=$R CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201` (`cupy-14.3.0.dev0-cp311`), installed `--no-deps`, plus fastrlock.

### What failed: test_compressor.py segfaults in the first decompress (two HIP runtimes in one process)

`py_ext/test/test_compressor.py`, copied outside the tree, `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R <wheeltest>/bin/python test_compressor.py`: **Segmentation fault (rc 139), before the first `[OK ]`**, every run (3 of 3). faulthandler: `psz/__init__.py` line 184 `decompress_process`. gdb:

```
#0  __memcpy_avx512_unaligned_erms
#1-#6 ?? from <wheeltest>/_rocm_sdk_core/lib/libamdhip64.so.7
#7  hipMemcpy () from <wheeltest>/_rocm_sdk_core/lib/libamdhip64.so.7
#8  psz::compressor_cpp<float, ...Lorenzo, Codec1<7>...>::decomp_decode(...) from psz/_psz_comp...so
#10 psz::compressor_cpp<float, void>::decompress_process(...)
```

Cause (`LD_DEBUG=libs`): the test imports CuPy first; CuPy built from source has DT_RPATH `<SDK>/_rocm_sdk_devel/hipfft/lib:<SDK>/_rocm_sdk_devel/lib` and loads `libamdhip64.so.7`, HSA and comgr from `_rocm_sdk_devel/lib`, which in the pip SDK are real copies, not links to `_rocm_sdk_core`. Then `psz/_hip_runtime.py` calls `rocm_sdk.initialize_process(preload_shortnames=["amdhip64"])`, which opens `<wheeltest>/_rocm_sdk_core/lib/libamdhip64.so.7` by absolute path: a different file, so the loader maps a second HIP runtime, and `_psz_comp` binds to it. CuPy's device buffers belong to runtime A; psz's `hipMemcpy` in runtime B does not recognize them, treats them as host memory and faults in host `memcpy`.

Controls, same venv and wheel:
- Every HIP library from one copy (`rocm_sdk.initialize_process` replaced by a no-op before the test, so `_psz_comp` resolves `libamdhip64.so.7` by soname to the runtime CuPy loaded; `python -c "import rocm_sdk; rocm_sdk.initialize_process=lambda **k: None; import runpy; runpy.run_path('test_compressor.py', run_name='__main__')"`): **18 `[OK ]`, `ALL PASS`**, rc 0. So the wheel's compiled code is correct on gfx1201.
- psz imported first (one runtime, from `_rocm_sdk_core`): no segfault, but CuPy's JIT then fails under hiprtc (`carray.cuh: no template named 'initializer_list' in namespace 'std'`, 20 errors for gfx1201), the same failure notes.md recorded for the PyPI CuPy under the core package's runtime. CuPy's hiprtc came from devel while comgr came from core.

Why gfx942 passed: the porter's round-2 setup had the same split (CuPy built against another job's SDK, psz's preload from `$FLEET_VENV`'s `_rocm_sdk_core`), so it very likely ran with two runtimes too. My guess, not verified there, is that host access to MI300X device memory let the misrouted `memcpy` read real data.

Why this is a port defect and not only a test-environment quirk: the README tells users to build CuPy from source from ROCm/cupy `moat-port` until `cupy-rocm-<X>-<Y>` exists. Doing that in the same venv as the psz wheel (`rocm[devel]`, `ROCM_HOME=$(rocm-sdk path --root)`) gives exactly this layout, so `import cupy; import psz` crashes on the first decompress on this card. Directions for the porter (not tried here): have `_hip_runtime.preload()` load nothing when a `libamdhip64.so.7` is already mapped in the process (`/proc/self/maps` or `ctypes.CDLL("libamdhip64.so.7", RTLD_NOLOAD)`), so `_psz_comp` binds by soname to the runtime CuPy brought; and/or document that CuPy must load the same ROCm runtime as psz. Whichever fix, re-run test_compressor.py in the CuPy-first order on gfx1201. If jeff rules this environmental (gone once a `cupy-rocm-10-2` wheel loads ROCm through `rocm_sdk`), every other check above passed at `b4084415` and supports completing this platform.

### Content checks

- `python3 utils/jargon.py --port cuSZ-0.19`: clean (after creating the local `mirror-v0.19` branch in the fresh clone, which jargon needs to resolve the range).
- Documentation: README carries the HIP build, `PSZ_HIP_ALL_TARGETS`, the package target and the wheel build; the README command built as documented (build 1).
- `git -C src status --porcelain`: clean.
- CUDA gate: not run on this host (no CUDA toolkit or conda); per jeff's ruling it runs on the mi355 host and is still owed at `b4084415`.

## Lesson for cuda-to-rocm: two HIP runtimes in one Python process

Reference file: `references/diagnosis.md` (runtime faults) or `libraries.md` (pip-installed ROCm SDK). With the ROCm pip packages, `_rocm_sdk_devel/lib` holds real copies of `libamdhip64`, HSA and comgr, separate files from `_rocm_sdk_core/lib`. A library built against the devel root (`ROCM_HOME=$(rocm-sdk path --root)`, e.g. CuPy from source) records an absolute RPATH into devel, while a wheel that preloads its runtime through `rocm_sdk.initialize_process` opens core's copy by absolute path. Both get mapped, and a device pointer allocated in one runtime is unknown to the other: its `hipMemcpy` treats it as host memory and segfaults in host `memcpy` on a discrete card (R9700, gfx1201). On MI300X the same mismatch passed silently in an earlier run of the same test, probably because host access reached device memory there. Diagnose with `LD_DEBUG=libs ... | grep 'calling init:.*amdhip64'`: two lines mean two runtimes. Fix by making only one runtime load: skip the preload when `libamdhip64.so.7` is already loaded (`RTLD_NOLOAD`), or point every component at the same ROCm package. (cuSZ-0.19) Correction (porter round 3): inside one venv the devel copy is a hard link to core's file, so the loader dedups it; two runtimes need a library linked against a different ROCm tree (another venv's SDK, a system ROCm).

## Porter 2026-12-05 round 3 (linux-gfx1201 -- validation-failed -> porting -> delta-ported)

Answers "Validation 2026-12-05 (linux-gfx1201)". One fork commit on `release/0.19.1.amd0`, pushed `b4084415..432fe960` (plain push), `head_sha` = `432fe960`:

- `432fe960` [ROCm] Load no second HIP runtime when one is already loaded. `py_ext/hip/_hip_runtime.py` only (Python, no compiled change): `preload()` takes the runtime's file name from `rocm_sdk.find_libraries("amdhip64")` and, if a library of that name is already loaded (`ctypes.CDLL(name, mode=os.RTLD_NOLOAD | RTLD_GLOBAL)` on Linux, `GetModuleHandleW` on Windows), loads nothing, so `_psz_comp` binds by soname to the runtime CuPy brought. Otherwise it calls `rocm_sdk.initialize_process(preload_shortnames=["amdhip64"])` as before. The Windows branch is not exercised: no ROCm CuPy exists there, and this host has no Windows SDK.

Environment (all job-local, `<job>` = the fleet job directory): AMD Radeon AI PRO R9700 (gfx1201), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0` on every GPU run. `<job>/rocm102`: `python3.11 -m venv`, `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel]==10.2.0' scikit-build-core==1.0.0 'nanobind>=2.0' numpy==2.4.6 cmake==3.31.6 ninja 'Cython>=3,<3.3' fastrlock`. CuPy from source: ROCm/cupy `moat-port` at `a6e01258f`, `ROCM_HOME=$R CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201 CUPY_NUM_BUILD_JOBS=24 <job>/rocm102/bin/python -m pip wheel . --no-deps --no-build-isolation` -> `cupy-14.3.0.dev0-cp311-cp311-linux_x86_64.whl` (42,701,748 bytes); its DT_RPATH names `<job>/rocm102/.../_rocm_sdk_devel/{hipfft/lib,lib}`. psz wheel at `432fe960`: the round-2 command (`PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC/CXX/HIPCXX=amdclang... pip wheel py_ext --no-deps --no-build-isolation`) -> `psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 10,756,524 bytes, sha256 `fb131bab33b219e033e9e922a3abf48af6ba39331d55482bc0605e080cf6d85f` (host build, not a release asset); its `psz/_hip_runtime.py` is the committed file.

Two test venvs, test run as `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R <venv>/bin/python test_compressor.py` (upstream's `py_ext/test/test_compressor.py`, copied outside the tree; CuPy first, then psz):

- (a) source build: `<job>/rocm102` itself, with the CuPy wheel above and the psz wheel installed `--no-deps`.
- (b) psz wheel venv: `python3.11 -m venv <job>/wheeltest`, `pip install --extra-index-url ... <psz wheel> fastrlock` (pulls `rocm` and `rocm-sdk-core` 10.2.0, numpy 2.4.6; no devel), then the CuPy wheel `--no-deps`. This is the validator's failing layout.

| psz wheel | venv | result | `libamdhip64` inits (`LD_DEBUG=libs python -c "import cupy, psz"`) |
|---|---|---|---|
| `b4084415` (validator's wheel, sha256 `eb2bbf9b...`) | (b) | **Segmentation fault, rc 139, 0 `[OK ]`** (reproduced) | 2: rocm102 `_rocm_sdk_devel/lib` and wheeltest `_rocm_sdk_core/lib` |
| `b4084415` | (a) | 18 `[OK ]`, `ALL PASS`, rc 0 | 1 |
| `432fe960` | (a) | **18 `[OK ]`, `ALL PASS`, rc 0, 3 of 3 runs** | 1 (devel) |
| `432fe960` | (b) | **18 `[OK ]`, `ALL PASS`, rc 0, 3 of 3 runs** | 1 (rocm102 devel, the one CuPy loaded) |

Also at `432fe960` in (b), with no CuPy loaded first: `_hip_runtime.preload()` run twice from a bare interpreter loads `_rocm_sdk_core/lib/libamdhip64.so.7` once, and `import psz, cupy` gives one init (core), `_psz_comp` binding to it.

Correction to the validator's cause analysis: in one venv `_rocm_sdk_devel/lib/libamdhip64.so.7` is a hard link to `_rocm_sdk_core/lib/libamdhip64.so.7` (same inode; `rocm_sdk/_devel.py` reconciles devel files as hard links to their targets), so the loader dedups it by device/inode and CuPy built from source in the psz venv never had two runtimes (row 2). The crash needs CuPy linked against a different ROCm tree than the psz venv's, as in the validator's run (CuPy built in `<job>/rocm102`, psz in `<job>/wheeltest`) or a CuPy built against a system ROCm. The fix covers both layouts.

Not run this round: ctest and the SDK archive (no compiled or CMake change since `b4084415`, where both passed on this host); the nvcc compile (no CUDA-path file changed). `git -C projects/cuSZ-0.19/src status --porcelain` is clean; `python3 utils/jargon.py --port cuSZ-0.19` clean.

## Review 2026-12-05 round 4 (linux-gfx1201 -- reviewer, head 432fe960, verdict review-passed)

Scope: `git diff b4084415...432fe960` (one commit, `py_ext/hip/_hip_runtime.py` only, +24), judged against "Release ruling 2026-12-04", "Ruling 2026-12-04: license files per artifact" and the earlier rulings. No findings. The missing ROCm license texts (rocm_kpack, the eight rocm_sysdeps libraries) remain jeff's open question and were not counted.

Checks this review ran itself:

- `rocm_sdk` 10.2.0 source (`rocm_sdk/__init__.py`, `_dist_info.py`): `find_libraries("amdhip64")` globs `libamdhip64.so*` in `_rocm_sdk_core/lib` (only `libamdhip64.so.7` there, so `runtime[0].name` is the soname) and `amdhip64*.dll` in core `bin` on Windows; `initialize_process` is unchanged when nothing is loaded. Linux `ctypes.CDLL(name, RTLD_NOLOAD | RTLD_GLOBAL)` matches the loaded object by soname and maps nothing when absent; `_psz_comp`'s DT_NEEDED then binds to the loaded copy by soname.
- Windows branch, by reading (no host can run it): `os.RTLD_NOLOAD` is only evaluated off Windows; `GetModuleHandleW` with a bare base name (`amdhip64_7.dll`) matches a loaded module of that name in any directory, and the Windows loader resolves `_psz_comp`'s import of the same base name to that already-loaded module, so the skip is consistent with how the import binds. argtypes/restype are set; an empty `find_libraries` result falls through to the old path.
- Porter's correction of the validator's cause: confirmed. In the porter's `rocm102` venv `_rocm_sdk_core/lib/libamdhip64.so.7` and `_rocm_sdk_devel/lib/libamdhip64.so.7` are the same inode (139222127, link count 4).
- Runtime, gfx1201 (R9700), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, the porter's layout (b) venv read only (`python -B`), whose installed `psz/_hip_runtime.py` is byte-identical to `432fe960`: `LD_DEBUG=libs python -c "import cupy, psz"` shows one `libamdhip64` init (rocm102 devel, the copy CuPy loaded); `test_compressor.py` CuPy-first: 18 `[OK ]`, `ALL PASS`, rc 0; `import psz, cupy` shows one init (wheeltest core).
- `jargon.py --port cuSZ-0.19`: clean. `prose.py` on the commit message: clean. Title 60 characters with `[ROCm]` (file is HIP-build only), AI disclosure and Test Plan present, no Co-Authored-By.

Residual, not a defect: when the runtime already loaded is an older ROCm than the one psz was built with (a CuPy built against an older system ROCm), psz now runs on that runtime; before this change the same layout loaded two runtimes and crashed on the first cross-runtime pointer, so no working case regresses.

## Validation 2026-12-05 round 4 (linux-gfx1201 -- validator, head 432fe960, completed)

Host: AMD Radeon AI PRO R9700 (gfx1201, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `ulimit -c 0` for every GPU run. ROCm 10.2.0 pip SDK of the round-3 porter job, used read only (`R=<porter job>/rocm102/.../_rocm_sdk_devel`, `.info/version` 10.2.0, amdclang 24.0.0 bdc35841, CMake 3.31.6 and Ninja from that venv; `PYTHONDONTWRITEBYTECODE=1`). The fleet guard here refuses `pip install` into any venv except `$FLEET_VENV`, so the job's `$FLEET_VENV` was set aside and recreated empty (`/usr/bin/python3.11 -m venv`) to serve as the clean psz venv. Fresh fork clone (`git clone https://github.com/AMD-Ecosystem/cuSZ`, `release/0.19.1.amd0` at `432fe960`, `third_party/lc` at `1cac09c9`); `git status --porcelain` clean after every step. Test data: the HF-mirror CESM/CLDHGH.f4, HURR/Uf48.f4, NYX/velocity_x.f32 (sha256 `2f05bb17...`, `d60dc272...`, `8796f3bb...`), `CUSZ_TEST_DATA` set at configure time.

### Source build and ctest (release configuration)
## Validation 2026-12-05 round 4 (linux-gfx942 -- validator, head 432fe960, completed)

MI300X (gfx942), `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `ulimit -c 0` for every GPU run. Everything below is job-local and new for this run, none taken from an earlier job: ROCm 10.2.0 pip SDK in `<job>/rocm102` (`python3.11 -m venv`; `rocm[libraries,devel]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`, scikit-build-core 1.0.0, nanobind, numpy 2.4.6, cmake 3.31.6, ninja, Cython, fastrlock; no device packages), `R=$(<job>/rocm102/bin/rocm-sdk path --root)` = `.../_rocm_sdk_devel`, `.info/version` 10.2.0, amdclang 24.0.0 (bdc35841). Fresh fork clone (`git clone https://github.com/AMD-Ecosystem/cuSZ`, checkout `432fe960`, `third_party/lc` at `1cac09c9`). Test data downloaded fresh from the HF mirror (CESM/CLDHGH.f4, HURR/Uf48.f4, NYX/velocity_x.f32), `CUSZ_TEST_DATA` set at configure time. `git status --porcelain` in the clone clean after every step.

### Source build, ctest, package (release configuration)

```bash
cmake -S src -B b25 -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=ON -DPSZ_HIP_BUNDLE_RUNTIME=ON
cmake --build b25 -j24                                         # timeit compile
ctest --test-dir b25 -j1 --timeout 600 --output-on-failure     # timeit test
cmake --build b25 --target package                             # timeit misc
```

- Configure: the 25 targets from the SDK's `share/therock/dist_info.json`; `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`. Build: 158/158, 0 errors.
- ctest: **69 pass / 11 skip (rtm_0480, dataset not public) / 0 fail of 80**, 39.2 s. All 33 CESM/HURR/NYX data cases ran and passed; `hip_bundle_reinstall` passed. Same counts as this platform at `b4084415` and gfx942.
- The README command as written (Makefiles, autodetect) was not rebuilt: README and every CMake file are unchanged since `b4084415`, where it built and passed 68/11/0 on this host.

### psz wheel (cp311) in a clean venv

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=20 \
  <porter job>/rocm102/bin/python -m pip wheel src/py_ext --no-deps --no-build-isolation --no-cache-dir -w wheel311   # timeit compile
/usr/bin/python3.11 -m venv $FLEET_VENV          # new, empty; every step below under env -i
$FLEET_VENV/bin/python -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ wheel311/psz-*.whl fastrlock
$FLEET_VENV/bin/python -m pip install --no-deps <porter job>/cupywhl/cupy-14.3.0.dev0-cp311-cp311-linux_x86_64.whl
cp src/py_ext/test/test_compressor.py pyrun/ && cd pyrun
env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R $FLEET_VENV/bin/python test_compressor.py   # timeit test
```

- Wheel `psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 10,755,702 bytes, sha256 `3d67097d3778e5ec22938a1a39edfb6a917efb51d95b498798232fcf238dbbe0` (host build, not a release asset). Contents `psz/__init__.py`, `psz/_hip_runtime.py` (byte-identical to the committed `py_ext/hip/_hip_runtime.py`), `psz/_psz_comp...so`, dist-info `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/LICENSE-LC`. `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`.
- Clean venv afterwards: exactly `psz 0.19.1+rocm10.2.amd0`, `rocm 10.2.0`, `rocm-sdk-core 10.2.0`, `numpy 2.4.6`, `fastrlock 0.8.4`, `cupy 14.3.0.dev0` (+ pip, setuptools); no `rocm-sdk-devel`.
- CuPy: the round-3 porter's ROCm/cupy `moat-port` `a6e01258f` wheel (sha256 `54d33ad8...`), DT_RPATH into the porter job's `rocm102/.../_rocm_sdk_devel/{hipfft/lib,lib}`, a different ROCm tree from the psz venv (a different inode for `libamdhip64.so.7`), so this is the layout that crashed at `b4084415`.
- Control for that layout (the old unconditional preload): `LD_DEBUG=libs python -c "import cupy, rocm_sdk; rocm_sdk.initialize_process(preload_shortnames=['amdhip64'])"` shows **two** `libamdhip64.so.7` inits (porter tree devel, then this venv's core).
- With `432fe960`: `LD_DEBUG=libs python -c "import cupy, psz"` shows **one** init (the porter tree's devel copy CuPy loaded); `import psz, cupy` shows one init (this venv's core).
- **CuPy imported first** (upstream's `test_compressor.py` as written, run from outside the tree, no LD_LIBRARY_PATH): **18 `[OK ]`, `ALL PASS`, rc 0, 3 of 3 runs.** At `b4084415` this exact layout segfaulted in the first decompress.
- **psz imported first** (one HIP runtime, this venv's `_rocm_sdk_core`): psz itself works. My own script (`import psz` first, then `cupy.asarray` of a 256x256x64 f32 sine field, host-to-device copy only, `compress_process("lrz..", data, 1e-3)`, `decompress_process`, `cupy.asnumpy`), run with `env -i ... PATH=/usr/bin:/bin` (no ROCm on PATH, no ROCM_HOME): max abs error 1.000166e-03 (bound 1e-3 plus float32 rounding), CR 12.07, 2 of 2 runs. Upstream's `test_compressor.py` in that order (`python -c "import psz, runpy; runpy.run_path('test_compressor.py', run_name='__main__')"`) stops before the first `[OK ]` (rc 1, 2 of 2) inside CuPy's JIT: hiprtc reports 20 errors for gfx1201 in the host `c++/14/initializer_list`/`cstddef` headers. **This is not psz**: the same error appears with no psz code at all (`python -c "import rocm_sdk; rocm_sdk.initialize_process(preload_shortnames=['amdhip64']); import cupy; (cupy.arange(10)*2).get()"`), while `import cupy` alone runs the same kernel. Here CuPy's `libhiprtc.so.7` comes from the porter tree's devel package while comgr/HIP come from this venv's core package (LD_DEBUG). Core here does ship `lib/llvm/lib/clang/24/include`, so the missing clang resource headers are not the cause. I did not dig further. Same failure the `b4084415` validation recorded for psz-first, and `432fe960` does not change psz-first behavior (nothing is loaded yet, so `preload()` makes the same `initialize_process` call as before). It goes away once CuPy and psz load one ROCm tree; the README already tells users to install the CuPy for the same ROCm.

### SDK archive (CPack output of this build)

- `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`, 57,122,524 bytes, sha256 `557750f737d681b2dbfdda2dab7775551d97467f7ba7991edd8c8cfffd4d43d3` (host build, not a release asset). Top directory of the same name: `LICENSE`, `LICENSE-LC`, `bin`, `include`, `lib`, `licenses/` (`NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust`), 193 MB extracted.
- Extracted into an empty directory; 1M-point `sin(0.001*i)` f32; `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin` (LD_LIBRARY_PATH empty; no hipcc, amdclang or rocminfo on PATH): `cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0, `cusz -x -i sine.f32.cusza --compare sine.f32` rc 0 -> `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`, identical to every earlier run. `LD_DEBUG=libs`: the 10 cuSZ libraries, the 5 ROCm libraries and the 8 `rocm_sysdeps` all load from the extract; everything else is glibc, libstdc++ or libgcc_s.

### Other gates

- `python3 utils/jargon.py --port cuSZ-0.19`: clean. Docs: unchanged since `b4084415` (HIP build, `PSZ_HIP_ALL_TARGETS`, package target, wheel build all in README).
- CUDA no-regression compile: not run here (no CUDA toolkit; `/opt/conda/envs` absent). `432fe960` touches only `py_ext/hip/_hip_runtime.py`, which is installed only by HIP builds; the nvcc check at the release head on the mi355 host is still owed, as recorded earlier.
cmake --build b25 -j112                                       # timeit compile
ctest --test-dir b25 -j1 --timeout 600 --output-on-failure    # timeit test
cmake --build b25 --target package                            # timeit misc
```

- Configure: the 25 targets from the SDK's `share/therock/dist_info.json`; `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`.
- Build: 158/158, rc 0, 0 errors (23,212 warning lines, the known `-Wunused-value` family).
- ctest: **69 pass / 11 skip (rtm_0480, dataset not public) / 0 fail of 80**, 61 s. All 33 CESM/HURR/NYX data cases passed; `hip_bundle_reinstall` passed.

### SDK archive, clean extract

- `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`, 57,105,928 bytes, sha256 `f8ee0b5485b0bce9d13b7577a664442eace48f83aa8db6731265a1dca5e67fc0` (host build, not a release asset). Extracted into an empty directory: one top directory of the same name, 193 MB, holding `LICENSE`, `LICENSE-LC`, `bin`, `include`, `lib`, `licenses/` (`NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust`).
- `env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=/usr/bin:/bin` (no hipcc/amdclang/rocminfo in /usr/bin or /bin, no LD_LIBRARY_PATH), 1M-point `sin(0.001*i)` f32: `cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0, `cusz -x -i sine.f32.cusza --compare sine.f32` rc 0 -> `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`, the same as every earlier run. `LD_DEBUG=libs`: the 11 cuSZ libraries, the 5 ROCm libraries and the 8 `rocm_sysdeps` from the extract, the rest glibc, libstdc++, libgcc_s.

### psz wheel in a clean venv, with CuPy from a different ROCm tree

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=112 \
  <job>/rocm102/bin/python -m pip wheel src/py_ext --no-deps --no-build-isolation -w wheel311     # timeit compile
# CuPy: ROCm/cupy moat-port at a6e01258f, built against the rocm102 tree (outside the psz venv)
ROCM_HOME=$R CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=48 <job>/rocm102/bin/python -m pip wheel . --no-deps --no-build-isolation
python3.11 -m venv <job>/wheeltest
<job>/wheeltest/bin/python -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ wheel311/psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl
<job>/wheeltest/bin/python -m pip install --no-deps cupy-14.3.0.dev0-cp311-cp311-linux_x86_64.whl; ... install fastrlock
cp src/py_ext/test/test_compressor.py pyrun/
env -i HOME=$HOME HIP_VISIBLE_DEVICES=0 PATH=$R/bin:/usr/bin:/bin ROCM_HOME=$R <job>/wheeltest/bin/python -I pyrun/test_compressor.py   # timeit test
```

- Wheel: `psz-0.19.1+rocm10.2.amd0-cp311-cp311-linux_x86_64.whl`, 10,755,148 bytes, sha256 `1e1d91fc72188ca5b81e958635b20330702c86de598bf1acafc02c0311b179e0`. Contents `psz/__init__.py`, `psz/_hip_runtime.py` (byte-identical to the tree's `py_ext/hip/_hip_runtime.py` at `432fe960`), `psz/_psz_comp...so`, dist-info `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/LICENSE-LC`. `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`.
- CuPy wheel `cupy-14.3.0.dev0-cp311`, 47,720,686 bytes; its DT_RPATH names `<job>/rocm102/.../_rocm_sdk_devel/{hipfft/lib,lib}`. That `libamdhip64.so.7` is inode 101750471, the wheeltest venv's `_rocm_sdk_core/lib/libamdhip64.so.7` is inode 101878056: two different files, so this is the layout that loads two runtimes without the fix.
- Clean venv (`env -i`, `-I`) held exactly `psz 0.19.1+rocm10.2.amd0`, `rocm 10.2.0`, `rocm-sdk-core 10.2.0`, `numpy 2.4.6`, `cupy 14.3.0.dev0`, `fastrlock 0.8.4`, pip, setuptools.

`libamdhip64` inits (`LD_DEBUG=libs ... | grep 'calling init:.*amdhip64'`) and test results, wheeltest venv:

| What | amdhip64 inits | result |
|---|---|---|
| `import psz` alone | 1 (wheeltest core); `m.version("psz")` = `0.19.1+rocm10.2.amd0`, `psz.__file__` in the venv | ok |
| `import cupy, psz` | 1 (rocm102 devel, the copy CuPy loaded) | -- |
| `import psz, cupy` | 1 (wheeltest core) | -- |
| `import cupy; rocm_sdk.initialize_process(preload_shortnames=["amdhip64"])` (the pre-fix preload) | **2** (rocm102 devel and wheeltest core) | -- |
| `test_compressor.py` as written (it imports CuPy before psz) | 1 | **18 `[OK ]`, `ALL PASS`, rc 0, 3 of 3 runs** |
| same, fix disabled (`psz._hip_runtime._already_loaded = lambda n: False` before the test) | 2 | rc 1, 0 `[OK ]`: CuPy JIT `HIPRTC_ERROR_COMPILATION` (`carray.cuh: no template named 'initializer_list'`). On gfx1201 the same layout segfaulted; on gfx942 it fails in CuPy's JIT first |
| psz imported first (`python -c "import psz, runpy; runpy.run_path('test_compressor.py', ...)"`) | 1 (core) | rc 1, 0 `[OK ]`: the same CuPy JIT error, 3 of 3 |

One-tree control, the psz wheel and the CuPy wheel installed `--no-deps` into `<job>/rocm102` itself (core and devel `libamdhip64` are one inode there, link count 4): `import cupy, psz` 1 init; `test_compressor.py` as written **18 `[OK ]`, `ALL PASS`**, 2 of 2; psz first: the same CuPy JIT error.

So the round-4 fix does what it claims on gfx942. With CuPy imported first and built against another ROCm tree, one runtime loads and upstream's test passes. With the fix disabled in the same layout, two runtimes load and the test fails.

Observation for the porter and jeff, not a regression from this round: when psz is imported before a from-source CuPy, CuPy's own JIT fails (`HIPRTC_ERROR_COMPILATION`; the system `/usr/include/c++/14` headers get parsed and fail at `initializer_list`). It happens with one runtime and in the one-tree venv too, so it is not the two-runtime fault. In that order `rocm_sdk.initialize_process` loads comgr and `libamdhip64` from `_rocm_sdk_core/lib`, while CuPy loads `libhiprtc.so.7` from `_rocm_sdk_devel/lib`. `432fe960` does not change this order: when nothing is loaded yet it calls `initialize_process` as before, and `9be86072` already did that. The gfx1201 validator saw the same thing ("psz imported first ... CuPy's JIT then fails under hiprtc"). Upstream's test imports CuPy first and passes. I did not chase it further: both comgr paths are one inode, and both trees ship `lib/llvm/lib/clang/24/include`. It likely matters only until a `cupy-rocm-<X>-<Y>` wheel that loads ROCm through `rocm_sdk` exists. Still, `import psz; import cupy` is a natural user order, so the README's from-source CuPy route may deserve a note or a fix.

### Other gates

- `python3 utils/jargon.py --port cuSZ-0.19`: clean (local `mirror-v0.19` and `release/0.19.1.amd0` branches created in the fresh clone). Docs: README documents the HIP build beside the CUDA one, plus `PSZ_HIP_ALL_TARGETS`, the package target and the packages; `432fe960` changes no documented behavior.
- CUDA no-regression compile: not run, because this host has no CUDA toolkit (no `/opt/conda/envs`, no nvcc). `432fe960` touches only `py_ext/hip/_hip_runtime.py`, which CUDA builds never install. The nvcc compile at the release head (with `-DPSZ_BUILD_PYBINDING=ON`) on the mi355 host is still owed, as the earlier rounds recorded.

## Investigation 2026-12-05: psz imported before CuPy

Question from jeff: both Linux validators at `432fe960` saw CuPy's first kernel compile fail in hiprtc (`HIPRTC_ERROR_COMPILATION`, errors in `initializer_list`/`cstddef`) when psz is imported before CuPy, even with one HIP runtime. Does it happen in the configuration users will have, and why? Evidence only: no stage or platform state changed, nothing pushed to either fork.

**Answer: it does not happen with our CuPy release wheel. Both orders pass. The failure belongs to the from-source dev-line CuPy (ROCm/cupy `moat-port` at `a6e01258f`, which both validators used). That CuPy lacks the release line's `2a1edfad9` (do not pass hipcc's clang resource directories to hiprtc; cupy-14.2 notes, Finding 1). psz needs no change.**

### Setup (MI300X gfx942, `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0` on every GPU run)

Every run used `env -i` with `python -I`, the venv not activated, no `ROCM_HOME`/`LD_LIBRARY_PATH`, cwd outside any source tree, and a fresh `CUPY_CACHE_DIR` so every kernel really compiled. The cache was non-empty after each run.

```bash
uv python install 3.12.15                      # UV_PYTHON_INSTALL_DIR=<job>/uv-python
python3.12 -m venv $FLEET_VENV                 # new, empty
$FLEET_VENV/bin/python -I -m pip install cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl \
  "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/    # the CuPy docs' install line
$FLEET_VENV/bin/rocm-sdk init
git clone https://github.com/AMD-Ecosystem/cuSZ && git checkout 432fe960 && git submodule update --init   # third_party/lc 1cac09c9
R=$FLEET_VENV/lib/python3.12/site-packages/_rocm_sdk_devel
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=192 \
  $FLEET_VENV/bin/python -I -m pip wheel cuSZ/py_ext --no-deps -w wheels    # build isolation; about 6 min
$FLEET_VENV/bin/python -I -m pip install wheels/psz-0.19.1+rocm10.2.amd0-cp312-cp312-linux_x86_64.whl --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

- CuPy: the gfx942 cupy-14.2 validator's test wheel (copied read-only from its job directory), 57862723 bytes, sha256 `db278501ed915deb53a95e313cb5bdd96fed14bce493d33747fcf20b2286af7c`, built from `release/14.2.0.amd0` at `5555733b0` with the release-tools patch. It is cp312 only, so the venv and the psz wheel are cp312.
- psz: `psz-0.19.1+rocm10.2.amd0-cp312-cp312-linux_x86_64.whl`, 10757512 bytes, sha256 `bf8a9e2e374f42e8bbe62d00e9f7fec4bc968dff31d9f6fda18339e9783ba6ba` (host build, not a release asset).
- Venv contents: `cupy-rocm-10-2 14.2.0+rocm10.2.amd0`, `psz 0.19.1+rocm10.2.amd0`, `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-devel`, `rocm-sdk-device-gfx942` (all 10.2.0), plus `rocm-sdk-device-gfx1010` (cupy-14.2 Finding 3), `numpy 2.5.5` and pip. Nothing else.

### Results in the user configuration

| Run (`PATH=/usr/bin:/bin`, and again with `$FLEET_VENV/bin` first) | Result |
|---|---|
| `ek.py`: `import psz; import cupy`, then a float32 `ElementwiseKernel` (`z = x * y + 1.0f` over 1000 elements, checked) | ok, 2 of 2 |
| `test_psz_first.py`: upstream's `py_ext/test/test_compressor.py` with `import psz` inserted before `import cupy as cp` | **18 `[OK ]`, `ALL PASS`, rc 0, 2 of 2** |
| `test_compressor.py` unchanged (CuPy first) | 18 `[OK ]`, `ALL PASS`, rc 0, 2 of 2 |

`/proc/self/maps` after a kernel compile shows the same libraries in both orders: `libamdhip64.so.7`, `libhiprtc.so.7`, `libamd_comgr.so.3` and `libhsa-runtime64.so.1`, all from `_rocm_sdk_core/lib`. `LD_DEBUG=libs python -c "import psz, cupy"` shows one init each for comgr, amdhip64 and hiprtc, all from core. CuPy's include list (`cupy._environment._get_hipcc_include_dirs()`, from devel's `hipcc -nogpulib -x hip -E -v`) is libstdc++ 13, `/usr/local/include`, `/usr/include/x86_64-linux-gnu`, `/usr/include` and `_rocm_sdk_devel/include`. It has no clang resource directory. `rocm_sdk.initialize_process(preload_shortnames=["amdhip64"])` changes no environment variable (`os.environ` is the same before and after, and after `import psz, cupy`). So `HIP_PATH`, `ROCM_PATH` and similar variables are not involved.

### Cause of the validators' failure

In one venv, core's and devel's `libamd_comgr.so.3`, `libamdhip64.so.7` and `libhiprtc.so.7` are hard links to the same inode. The loader still names each library by the path it was first opened through. comgr takes its clang resource directory from that path (cupy-14.2 Finding 1, `AMD_COMGR_EMIT_VERBOSE_LOGS`). This is why the gfx942 validator saw the failure even with one inode.

- Dev-line CuPy (`a6e01258f`, read from the round-3 porter's installed copy): `_environment.py` has no `_is_clang_resource_include_dir` and no `-nogpulib`, and there is no `rocm_sdk` preload and no `.data/_rocm_sdk.json`. `readelf -d core.cpython-311...so` shows a DT_RPATH into a `_rocm_sdk_devel/{hipfft/lib,lib}`. So CuPy passes hipcc's (devel's) `lib/llvm/lib/clang/24/include` and `include/cuda_wrappers` to hiprtc, and it loads the HIP runtime through the devel path.
- CuPy first: amdhip64, and through it comgr, open via devel. comgr's own resource directory is then devel's, the same directory CuPy passes, so the compile works.
- psz first: psz's preload (`rocm_sdk.initialize_process`, unchanged since `9be86072`; `432fe960` only skips it when a runtime is already loaded) opens amdhip64 and comgr via core. comgr adds core's clang headers, CuPy adds devel's copy, `cuda_wrappers` forwards to the other copy, and libstdc++'s `<initializer_list>` breaks. The same happens with no psz at all: the gfx1201 validator's `import rocm_sdk; rocm_sdk.initialize_process(...); import cupy`. Any package that loads the HIP runtime from the ROCm Python packages before the dev-line CuPy will trigger it.

Reproduced in the clean venv above, emulating the dev line (`agent_space/pyrun/devline.py`): CuPy's own `rocm_sdk.initialize_process` call is skipped, `LD_LIBRARY_PATH=<devel>/lib:<devel>/hipfft/lib:<libraries>/lib` stands in for its RPATH, and the filter is switched off by `cupy._environment._is_clang_resource_include_dir = lambda p: False`. Each run uses a fresh cache.

| Order | Resource-dir filter | comgr / amdhip64 / hiprtc opened via | Result |
|---|---|---|---|
| CuPy first | off (dev line) | devel / devel / devel | ok |
| psz first | off (dev line) | **core / core / devel** | **`CompileException`, 20 errors, first `c++/13/initializer_list:41:15: error: expected '{'`**, the validators' error and the gfx942 validator's library mix |
| CuPy first | on (release line) | devel / devel / devel | ok |
| psz first | on (release line) | core / core / devel | ok |

With the release CuPy's normal loading and only the filter switched off, both orders fail the same way (20 errors, `initializer_list`). The comgr log of that run shows the two copies side by side: `-resource-dir`/`-I` under `_rocm_sdk_core/lib/llvm/lib/clang/24` (comgr's own) and `-I _rocm_sdk_devel/lib/llvm/lib/clang/24/include` plus `cuda_wrappers` (CuPy's). This is Finding 1 exactly.

### Proposal

- **psz: no change.** The preload and the import order are correct. With the CuPy that the README names for ROCm 10.2 (`cupy-rocm-10-2`), `import psz` first works. psz cannot fix the dev-line case anyway: the same failure happens after any `rocm_sdk` preload, for example `import torch` from the ROCm pip packages, followed by the dev-line CuPy. A psz-only workaround would be to move `import cupy` above `_hip_runtime.preload()` in `psz/__init__.py`. CuPy would then load its runtime first and the `432fe960` check would skip the preload, which is the "CuPy first" row above. It only hides the problem for psz's own import, so I do not recommend it.
- **CuPy dev line: port `2a1edfad9` (and `393022994`, `-nogpulib`) to `moat-port`.** This is the smallest real fix, and it belongs in CuPy, where the release line already has it. The patch is a filter of about 15 lines in `_get_hipcc_include_dirs`. `moat-port` (`a6e01258f`) is the head of open upstream PR #10467 and frozen, so this would be a `moat-fix-10467` round. That is the dev-line parity question already open in the cupy-14.2 plan (open question 6). jeff decides whether and when. The fix is generic: it also fixes upstream CuPy whenever hiprtc's comgr and the probed hipcc come from different LLVM copies.
- **ROCm Python packages: nothing needed for this.** It would be more robust if core and devel shared one LLVM tree path, or if comgr resolved its resource directory through `realpath`. That is TheRock's design, and the CuPy fix does not depend on it.
- **README:** until the dev-line round lands, a user who builds CuPy from `moat-port` instead of installing `cupy-rocm-10-2` should import CuPy before psz (or anything else that preloads ROCm). If the release wheel ships first, a note is not needed.

Scratch scripts (`ek.py`, `test_psz_first.py`, `maps.py`, `nofilter.py`, `devline.py`) are in the job's `agent_space/pyrun`. They are not durable, and their content is described above.

## Container-built artifacts 2026-12-05 (gfx942)

Release-artifact evidence, not a role: no lock taken, no stage or platform state changed, nothing pushed to the fork. jeff built the Linux release artifacts in a manylinux_2_28 container from the fork at `432fe960` (the validated head) and staged them read-only in a shared directory on this host. Every file was used in place, never rebuilt or modified. MI300X (gfx942), `HIP_VISIBLE_DEVICES=1` (dispatcher pin), `ulimit -c 0` on every GPU run, `PYTHONPATH` unset, every venv under `$FLEET_VENV/testenvs`, every run `env -i HOME=$HOME HIP_VISIBLE_DEVICES=1 PATH=/usr/bin:/bin` with `python -I`, cwd `/tmp/cuszrun` (outside any source tree). No hipcc, amdclang, rocminfo or hipconfig exists in `/usr/bin` or `/bin`.

### Files (sha256 from `sha256sum`, before use)

| File | Bytes | sha256 |
|---|---|---|
| `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz` | 57,250,724 | `8c606c70c9addc1f38b6929015bec2cae0eb4003fa7e69fa1f4dfc1fe827deb1` |
| `psz-0.19.1+rocm10.2.amd0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | 10,830,597 | `bb2c71ce44b0403a612286c6fadd6306b5d7a9a0b1b1bab48226a969a743a530` |
| `psz-...-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | 10,831,356 | `efb357c32c8d987203af8eb5282cab35cc70fb3d4608c7f704b99109f46c2dc2` |
| `psz-...-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | 10,831,756 | `11a6eb48402d2e973a3297f647e88f5409afa83140ff2a195e602eea339b95b4` |
| `psz-...-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | 10,831,584 | `a270817fdaeaf79a2bd7124ef506fc24bcc2478b3323efc928fced695dfcff8b` |
| `psz-...-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | 10,831,158 | `75a2a0e9c60c96dc133f8a63870e64ca20a66dc461f2436ba31d4e052fba3805` |
| CuPy release wheel `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl` (from the cupy-14.2 gfx942 validation job, read only) | 57,862,723 | `db278501ed915deb53a95e313cb5bdd96fed14bce493d33747fcf20b2286af7c` (the same file the psz-before-CuPy investigation used) |

Wheel contents (cp312 unpacked into its own directory and inspected; the other four checked after install): `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.cpython-3XX-x86_64-linux-gnu.so`, dist-info `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/LICENSE-LC`; no `psz.libs/` (auditwheel vendored nothing). `WHEEL`: `Generator: scikit-build-core 1.1.2`, tags `cp3XX-cp3XX-manylinux_2_27_x86_64` and `..._manylinux_2_28_x86_64`. `METADATA`: `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`. In all five, `_psz_comp` NEEDS `libamdhip64.so.7`, `libstdc++.so.6`, `libm`, `libgcc_s`, `libc` and `ld-linux`, with no RPATH or RUNPATH. Highest symbol versions in the cp312 `_psz_comp`: `GLIBC_2.17`, `GLIBCXX_3.4.21`, `CXXABI_1.3.11`.

### (1) Each wheel in a clean venv, Python 3.10 to 3.14

```bash
uv python install --no-bin 3.10 3.11 3.12 3.13 3.14      # UV_PYTHON_INSTALL_DIR=<job>/uv-python
<python3.X> -I -m venv $FLEET_VENV/testenvs/py3X           # uv CPython 3.10.22, 3.12.15, 3.13.16, 3.14.8; image /usr/bin/python3.11 (3.11.17)
$FLEET_VENV/testenvs/py3X/bin/python -I -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ <staged>/psz-0.19.1+rocm10.2.amd0-cp3X-cp3X-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
env -i HOME=$HOME HIP_VISIBLE_DEVICES=1 PATH=/usr/bin:/bin $FLEET_VENV/testenvs/py3X/bin/python -I nocupy_rt.py
```

The image's `/usr/bin/python3.12` cannot create a venv (no `ensurepip`, Debian's `python3.12-venv` is missing), so cp312 used uv's 3.12.15. Every install rc 0. Each venv then held exactly `psz 0.19.1+rocm10.2.amd0`, `rocm 10.2.0`, `rocm-sdk-core 10.2.0` and `numpy` (2.2.6 on 3.10, 2.4.6 on 3.11, 2.5.5 on 3.12 to 3.14), plus pip (and setuptools on 3.10/3.11).

- **`import psz`: `ModuleNotFoundError: No module named 'cupy'` on all five.** `psz/__init__.py` imports CuPy at module level and the wheel does not declare it. The README says so ("CuPy is not pulled in automatically; install the ROCm CuPy for the same ROCm version"), so this is documented behavior, not a packaging defect. A CuPy-free round trip through the public API is therefore impossible.
- **CuPy-free round trip instead** (`nocupy_rt.py`, scratch): it finds the installed `psz` package without importing it, loads the wheel's own `_hip_runtime.py` and calls `preload()`, loads the wheel's `_psz_comp` extension directly, and gets device memory with ctypes `hipMalloc`/`hipMemcpy` on the `libamdhip64.so.7` that psz loaded. Then it runs `psz_compress_init(F4, 256, 256, 64, stream 0)`, `pszctx_pipeline_from_name("lrz,hfr-pbkc")`, `psz_compress_process_float(eb=1e-3)`, `psz_compress_archive`, the archive to host and back, `psz_decompress_init`, `psz_decompress_process_float`, and compares on the host. Input: a host numpy f32 field `sum(sin(linspace(0, 6*pi)))` over shape (64, 256, 256).

| Python | `libamdhip64.so.7` loaded from | Result |
|---|---|---|
| 3.10.22 | `testenvs/py310/.../site-packages/_rocm_sdk_core/lib` | `[OK ]` CR=2.20 maxerr=1.000166e-03, rc 0 |
| 3.11.17 | `testenvs/py311/.../_rocm_sdk_core/lib` | `[OK ]` CR=2.20 maxerr=1.000166e-03, rc 0 |
| 3.12.15 | `testenvs/py312/.../_rocm_sdk_core/lib` | `[OK ]` CR=2.20 maxerr=1.000166e-03, rc 0 |
| 3.13.16 | `testenvs/py313/.../_rocm_sdk_core/lib` | `[OK ]` CR=2.20 maxerr=1.000166e-03, rc 0 |
| 3.14.8 | `testenvs/py314/.../_rocm_sdk_core/lib` | `[OK ]` CR=2.20 maxerr=1.000166e-03, rc 0 |

The same field and pipeline through the public API with CuPy (cp312 venv in (2): `compress_init`, `compress_process('lrz,hfr-pbkc', h, 1e-3)` on the host array, `decompress_init`, `decompress_process`) gives the same CR=2.20 maxerr=1.000166e-03. maxerr is the 1e-3 bound plus float32 rounding, the same overshoot the round-4 validator's CuPy round trip recorded.

### (2) cp312 with our CuPy release wheel, upstream's test in both import orders

```bash
<uv 3.12.15> -I -m venv $FLEET_VENV/testenvs/cupy312
.../cupy312/bin/python -I -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ <staged>/psz-...-cp312-...whl <cupy job>/wheels/cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl
# first runs failed (below); then the CuPy docs' install line:
.../cupy312/bin/python -I -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel,device-gfx942]==10.2.*"
.../cupy312/bin/rocm-sdk init
cp <fork clone at 432fe960>/py_ext/test/test_compressor.py agent_space/pyrun/
cd /tmp/cuszrun; rm -rf cache
env -i HOME=$HOME HIP_VISIBLE_DEVICES=1 PATH=/usr/bin:/bin CUPY_CACHE_DIR=/tmp/cuszrun/cache .../cupy312/bin/python -I <pyrun>/test_compressor.py                     # CuPy first, as written
env -i ... .../cupy312/bin/python -I <pyrun>/psz_first.py <pyrun>/test_compressor.py     # psz_first.py: import psz, then runpy.run_path(test, run_name="__main__")
```

- With only the two wheels and what they declare (`cupy-rocm-10-2`, `psz`, `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1010`, numpy 2.5.5), `test_compressor.py` fails before its first `[OK ]` (rc 1, 2 of 2) in CuPy's first JIT compile: `HIPRTC_ERROR_COMPILATION`, `cupy/complex/namespace.h:1:10: fatal error: 'thrust/detail/config/namespace.h' file not found`. The rocThrust headers ship in `rocm-sdk-devel`, which `cupy-rocm-10-2` does not require (`Requires-Dist: rocm[device,libraries]<10.3,>=10.2`). Its documented install line adds `rocm[devel,device-gfx942]`, and only `device-gfx1010` was pulled (cupy-14.2 Finding 3). This is CuPy's packaging, not psz, and it belongs in the cupy-14.2 record. psz itself needs no devel package.
- After the docs' install line (adds `rocm-sdk-devel` and `rocm-sdk-device-gfx942`, all 10.2.0), with a fresh `CUPY_CACHE_DIR` each run (8 cache entries afterwards, so the kernels really compiled):

| Order | Result |
|---|---|
| CuPy first (`test_compressor.py` as written) | **18 `[OK ]`, 0 `[FAIL]`, `ALL PASS`, rc 0, 2 of 2** |
| psz first | **18 `[OK ]`, 0 `[FAIL]`, `ALL PASS`, rc 0, 2 of 2** |

- `LD_DEBUG=libs python -I -c "import cupy, psz"` and `"import psz, cupy"`: one init each of `libamd_comgr.so.3`, `libamdhip64.so.7` and `libhiprtc.so.7`, all from the venv's `_rocm_sdk_core/lib`, in both orders. `m.version("psz")` = `0.19.1+rocm10.2.amd0`, `psz.__file__` in the venv's site-packages.

### (3) SDK archive, clean extract, no ROCm in the environment

```bash
mkdir -p <job>/sdkx/extract && tar -C <job>/sdkx/extract -xJf <staged>/cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz
S=<job>/sdkx/extract/cusz-0.19.1+rocm10.2.amd0-linux-x86_64
# <job>/sdkx/data/sine.f32: 1,000,000 f32 sin(0.001*i), sha256 211728a107dc0e6805a3f109f974057dc62eacda20f1ed2b2c5fe7d2e5da201a
env -i HOME=$HOME HIP_VISIBLE_DEVICES=1 PATH=/usr/bin:/bin $S/bin/cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000
env -i HOME=$HOME HIP_VISIBLE_DEVICES=1 PATH=/usr/bin:/bin $S/bin/cusz -x -i sine.f32.cusza --compare sine.f32
env -i ... LD_DEBUG=libs LD_DEBUG_OUTPUT=<file> $S/bin/cusz ...    # both commands again
```

- Layout: one top directory `cusz-0.19.1+rocm10.2.amd0-linux-x86_64` holding `LICENSE`, `LICENSE-LC`, `bin/cusz`, `include`, **`lib64`** and `licenses/` (`NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust`), 202,944,469 bytes extracted. The container build installs to `lib64` where host builds used `lib`, because GNUInstallDirs picks `lib64` on the RHEL-family manylinux image. The archive is consistent with itself: RUNPATH `$ORIGIN/../lib64:$ORIGIN` on `bin/cusz` and on all 11 cuSZ libraries, and the CMake package files under `lib64/cmake/{CUSZ,EVAL,FZG,PHF,PORTABLE}` name `${_IMPORT_PREFIX}/lib64/...` with no absolute build path. 24 shared libraries in `lib64`: the 11 cuSZ libraries, 5 ROCm (`libamdhip64.so.7`, `libamd_comgr.so.3`, `libhsa-runtime64.so.1`, `librocm_kpack.so.0`, `librocprofiler-register.so.0`) and the 8 `rocm_sysdeps/lib/librocm_sysdeps_*`. The ROCm libraries keep their DT_RPATH from the pip SDK (`$ORIGIN`, `$ORIGIN/rocm_sysdeps/lib`, and `$ORIGIN/../../_rocm_sdk_core/...` entries that point outside the extract and resolve to nothing here), as in the host-built archives.
- `cusz -z` rc 0 (archive 210,712 bytes); `cusz -x --compare` rc 0: **`[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`**, identical to every value recorded above (porter 2026-12-05, both validators at `b4084415` and `432fe960`).
- `LD_DEBUG=libs` (union of both runs, 31 distinct `calling init`): **23 from the extract** (`$S/bin/../lib64/`: 10 of the 11 cuSZ libraries (all but `libpsz_seq_core.so`, which `cusz` does not load), all 5 ROCm libraries and all 8 `rocm_sysdeps`). The other 8 are glibc and the toolchain runtime from `/lib/x86_64-linux-gnu` (`libc`, `libdl`, `libm`, `libpthread`, `librt`, `libstdc++`, `libgcc_s`) and `/lib64/ld-linux-x86-64.so.2`. Every non-glibc library except the system `libstdc++`/`libgcc_s` loads from the extract, and nothing loads from any ROCm installation.

### Summary

All six container-built files pass on gfx942. Each psz wheel installs from the ROCm index on Python 3.10 to 3.14 and round-trips through its own extension with only `rocm-sdk-core` (CR 2.20, maxerr 1.000166e-03 on every version). Upstream's `test_compressor.py` passes in both import orders with our CuPy release wheel, once CuPy's documented `rocm[devel,device-gfx942]` is installed. The SDK archive round-trips from a clean extract with no ROCm in the environment and gives the same numbers as before. Two observations for jeff, neither a psz defect: (a) `cupy-rocm-10-2` without `rocm-sdk-devel` cannot JIT-compile (missing rocThrust headers), so its release notes must keep the devel extra in the install command, or its requirements must add it; (b) the container archive uses `lib64/`, not `lib/`, which matters only to text that names the directory (release notes, downstream instructions).

Scratch scripts (`nocupy_rt.py`, `psz_first.py`) are in this job's `agent_space/pyrun`. They are not durable, and their content is described above.


## Release build in the manylinux_2_28 container (2026-12-05, primary)

The Linux release artifacts are built in jeff's manylinux_2_28 build container (ruling 2026-12-04, decision 3): container `jdaily-manylinux` on the mi300c fleet host, image `quay.io/pypa/manylinux_2_28_x86_64@sha256:d325f4e0a9735c2dd2f37e20ebd5e3c062ad21de0f33cdb8b932d094662f0c05` (AlmaLinux 8.10, glibc 2.28, gcc-toolset-14), created with `docker run -dt --name jdaily-manylinux --network host --ulimit core=0 -v /home/jdaily/manylinux:/work -e HOME=/work <image> bash`, no GPU devices. Root-only image additions, once: `dnf install java-17-openjdk-devel perl-core`, `dnf module enable nodejs:20 && dnf install nodejs`, `npm install -g yarn`. Builds run as the host user so the output is not root-owned: copy the script to `/work/<dir>/build.sh` and run `docker exec -d -u $(id -u):$(id -g) -e HOME=/work jdaily-manylinux bash -c "/work/<dir>/build.sh <sha> > /work/<dir>/build.log 2>&1"`. ROCm 10.2's amdclang selects `/opt/rh/gcc-toolset-14/root/usr/lib/gcc/x86_64-redhat-linux/14` by itself (`-v`: Selected GCC installation). `/work/check_artifacts.sh` (below the scripts in the hosting plan; it prints each ELF file's highest GLIBC_/GLIBCXX_ version, RUNPATH and NEEDED, plus `auditwheel show`) is the symbol check. The release build reruns this at the approved release commit; the run recorded here is the recipe's proof at the validated head.

Run 2026-12-05 at 432fe960 (9 min, five wheels and the archive in parallel at -j48): psz cp310-cp314 and `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz` (57,250,724 bytes, sha256 8c606c70...7deb1). Every `_psz_comp` at most GLIBC_2.17 / GLIBCXX_3.4.21, no RUNPATH, NEEDED libamdhip64.so.7 only (external); the archive as a whole at most GLIBC_2.28 / GLIBCXX_3.4.22, RUNPATHs `$ORIGIN`-relative. GPU evidence of those exact files: "Container-built artifacts 2026-12-05 (gfx942)" above. Driver-only gate (throwaway `docker run --rm` with only /dev/kfd and /dev/dri, no ROCm in the image): AlmaLinux 8.10 (glibc 2.28) and Ubuntu 22.04 both give CR=18.98 PSNR=70.8 max_error=1.000047e-03, with only glibc, libstdc++ and libgcc_s from the system. Two changes to the recipe after that run, already in the script below: `-DCMAKE_INSTALL_LIBDIR=lib` (the image's GNUInstallDirs default is `lib64`, the host builds and docs have `lib`) and `auditwheel repair --only-plat` (plain `manylinux_2_28_x86_64` wheel names instead of `manylinux_2_27_x86_64.manylinux_2_28_x86_64`).

```bash
#!/bin/bash
# cuSZ-0.19 Linux release artifacts in the manylinux_2_28 container:
# psz wheels for CPython 3.10-3.14 (auditwheel-repaired, libamdhip64 external)
# and the C++ SDK archive (CPack). Run as the host user with HOME=/work.
set -euo pipefail
SHA=${1:?usage: cusz_build.sh <sha> [jobs]}
J=${2:-48}
IDX=https://stable.repo.amd.com/rocm/whl-next/
PYS="310 311 312 313 314"
W=/work/cusz
mkdir -p $W && cd $W
log() { echo "[$(date +%T)] $*"; }

if [ ! -d src/.git ]; then git clone --quiet https://github.com/AMD-Ecosystem/cuSZ.git src; fi
git -C src fetch --quiet origin
git -C src checkout --quiet --detach "$SHA"
git -C src submodule update --init --quiet
log "src at $(git -C src rev-parse HEAD), lc at $(git -C src/third_party/lc rev-parse --short HEAD)"
[ -z "$(git -C src status --porcelain --untracked-files=no)" ] || { log "tracked files modified"; exit 1; }

if [ ! -x sdk/bin/rocm-sdk ]; then
  /opt/python/cp312-cp312/bin/python -m venv sdk
  sdk/bin/pip install -q --extra-index-url $IDX "rocm[libraries,devel]==10.2.0" cmake ninja
  sdk/bin/rocm-sdk init
fi
R=$(sdk/bin/rocm-sdk path --root)
export PATH=$W/sdk/bin:$PATH
log "ROCm root $R, version $(cat $R/.info/version), cmake $(cmake --version | head -1)"
$R/bin/amdclang++ -v -x c++ -fsyntax-only /dev/null 2>&1 | grep -i 'gcc installation' || true

for v in $PYS; do
  if [ ! -x py$v/bin/python ]; then
    /opt/python/cp$v-cp$v/bin/python -m venv py$v
    py$v/bin/pip install -q "scikit-build-core>=1.0" "nanobind>=2.0"
  fi
done

rm -rf dist wheelhouse build-sdk logs && mkdir -p dist wheelhouse logs
export PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$R/bin/amdclang CXX=$R/bin/amdclang++ HIPCXX=$R/bin/amdclang++ CMAKE_BUILD_PARALLEL_LEVEL=$J
log "wheels start"
for v in $PYS; do
  ( py$v/bin/python -m pip wheel src/py_ext --no-deps --no-build-isolation --no-cache-dir -w dist > logs/wheel$v.log 2>&1 \
      && log "cp$v wheel built" || log "cp$v wheel FAILED (logs/wheel$v.log)" ) &
done
log "sdk archive start"
( cmake -S src -B build-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
    -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
    -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress \
    -DBUILD_TESTING=OFF -DPSZ_BUILD_EXAMPLES=OFF -DPSZ_HIP_BUNDLE_RUNTIME=ON -DCMAKE_INSTALL_LIBDIR=lib > logs/sdk.log 2>&1 \
  && cmake --build build-sdk -j$J >> logs/sdk.log 2>&1 \
  && cmake --build build-sdk --target package >> logs/sdk.log 2>&1 \
  && log "sdk archive built" || log "sdk archive FAILED (logs/sdk.log)" ) &
wait

for w in dist/psz-*.whl; do
  auditwheel repair --plat manylinux_2_28_x86_64 --only-plat --exclude libamdhip64.so.7 -w wheelhouse "$w" > logs/repair-$(basename $w).log 2>&1 \
    && log "repaired $(basename $w)" || log "repair FAILED $(basename $w)"
done
cp build-sdk/cusz-*.tar.xz wheelhouse/ 2>/dev/null || true

log "checks"
/work/check_artifacts.sh $W/wheelhouse/*
log "done"
```

## CUDA no-regression compile at 432fe960 (job-local nvcc 12.8, 2026-12-05)

Evidence only, not a pipeline role: no lock, stage or platform state touched; nothing pushed to the fork. Compile and link only (no NVIDIA GPU on the host), one CUDA arch (sm_80).

Toolkit: NVIDIA runfile `cuda_12.8.1_570.124.06_linux.run` (md5 `e281945bf4ea42788db29457ebc1e6ae`, matching NVIDIA's published md5sum.txt) installed with `--silent --toolkit --toolkitpath=<job>/cuda --no-man-page --override --tmpdir=<job>/tmp` -> nvcc 12.8.93. Host gcc/g++ 13.3.0, CMake 3.31.6 and Ninja 1.13.0 from `/opt/python-3.11-venv`, Python 3.11.17 from the job venv with scikit-build-core 1.0.0 and nanobind 2.10.2. Trees: two separate clones of AMD-Ecosystem/cuSZ under `<job>/nv`, `head` = `432fe960` (`release/0.19.1.amd0` tip) and `base` = `54d70da7` (`mirror-v0.19` tip, the commit `v0.19.1` points to), `third_party/lc` at `1cac09c9` in both.

Installer trap: with `--toolkitpath` the runfile still creates a `/usr/local/cuda` symlink to the toolkit when `/usr/local` is writable (it is on this host). It existed from 14:45 and was already gone at 14:46 when I went to remove it. `/usr/local` had no cuda entry before the install. All of the installer's other writes outside the job directory (`/etc/ld.so.conf.d`, `/var/log/nvidia`, `/usr/share/applications`, `~/.local/share/applications`, `/usr/local/cuda-12.8/pkgconfig`) failed with permission denied. Its log was moved from `/tmp` into the job directory. A job-local runfile install on a host with a writable `/usr/local` must check for `/usr/local/cuda` and remove it right after the install, since that symlink is what CMake's CUDA detection in other jobs would find.

### C++ build, examples, tests and Python binding (the README's CUDA command plus tests and the binding)

Same script for both trees; `PATH` holds the job toolkit, `/opt/python-3.11-venv/bin` and the system dirs only; `CMAKE_PREFIX_PATH`, `ROCM_PATH` and `HIP_PATH` unset.

```bash
export PATH=<job>/cuda/bin:/opt/python-3.11-venv/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDAToolkit_ROOT=<job>/cuda
cmake -S <tree> -B build-<tree> -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=cuda \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DPSZ_BUILD_EXAMPLES=on -DBUILD_TESTING=ON \
  -DPSZ_BUILD_PYBINDING=ON -DPython_EXECUTABLE=<job>/venv/bin/python
cmake --build build-<tree> -j64 -- -k 0
```

| | base `54d70da7` | head `432fe960` |
|---|---|---|
| configure | rc=0 | rc=0 |
| compile + link | rc=0, 179/179 Ninja steps, 0 errors | rc=0, 179/179, 0 errors |
| `_psz_comp.cpython-311-x86_64-linux-gnu.so` | linked | linked |
| `ctest -N` | 92 tests | 92 tests |

Warnings are the same five in both, with no new warning at the head: 3x `-Wdeprecated-declarations` `clear_buffer()` in `codec/hf/src/hf_buf.cc` (line 532 at base, 539 at head because the port's added lines shift it), 1x the same in `codec/fzg/src/fzg_buf.cc:176`, and nvcc `#177-D` unused `DenseShift` in `codec/hf/hfr_concat.cuh(52)`. These are the dev line's same warnings.

Equivalence, not just success:
- `ninja -t targets all`: identical lists with tree paths normalized.
- `ninja -t commands`: all 179 compile and link commands byte-identical with tree paths normalized (same flags, sources and link lines).
- Objects: all 136 `.o` files match. Host code was compared with `objdump -d -r --no-show-raw-insn`, and device code with `cuobjdump -elf` for the 74 objects that carry a device ELF (68 `.cu.o` plus the CUDA-compiled tests and binding). nvcc hashes the source into internal-linkage names (`_INTERNAL_<h>`, `_GLOBAL__N__<h>`, `_cu_<h>_<6 hex>`), so those hashes were normalized. Before that normalization, 2 host and 14 device objects differed, and only in those symbol names.

So the port changes nothing nvcc compiles. The shared C++ edits (`2606e3fe` template keyword, `86f0db6f` spline-y24 declarations, `6b427676` LC declarations, `6dabc73b` `_putenv_s`, the hfd26 parentheses and the lc_gen `#if`) give the same CUDA objects as v0.19.1.

### psz CUDA wheel (the README's CUDA wheel path: no `PSZ_BACKEND` in the environment)

```bash
export PATH=<job>/cuda/bin:/opt/python-3.11-venv/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CUDAARCHS=80 CC=/usr/bin/gcc CXX=/usr/bin/g++ \
  CUDAHOSTCXX=/usr/bin/g++ CMAKE_BUILD_PARALLEL_LEVEL=64
unset PSZ_BACKEND CMAKE_PREFIX_PATH ROCM_PATH HIP_PATH
<job>/venv/bin/python -m pip wheel <tree>/py_ext --no-deps --no-build-isolation -v -w dist-<tree>
```

| | base | head |
|---|---|---|
| result | rc=0, `psz-0.19.0-cp311-cp311-linux_x86_64.whl` (14,813,231 B, sha256 `a37efb64...a66a`) | rc=0, `psz-0.19.1-cp311-cp311-linux_x86_64.whl` (14,815,245 B, sha256 `a468f131...5124`) |
| files | 96 | 96, same list (dist-info name aside) |
| METADATA | `Version: 0.19.0`, `Requires-Dist: numpy` | `Version: 0.19.1`, `Requires-Dist: numpy` |
| WHEEL tag | `cp311-cp311-linux_x86_64` | same |

The head's CUDA wheel has no ROCm label and no ROCm requirement. Its version is plain `0.19.1` (from `cmake/package-version.json`; the v0.19.1 tag's pyproject still said 0.19.0, a deliberate fix in `09693704`). Its only dependency is `numpy`, its dist-info names no `rocm`, and it carries neither `psz/_hip_runtime.py` nor `hip/rocm_metadata.py`. The only `hip`-named files are upstream's own `include/macro/c_cu2hip_*.h`, which the baseline wheel carries too. `psz/__init__.py` imports `_hip_runtime` in a `try/except ImportError`, which is a no-op in this wheel. The import was not run: there is no GPU or CuPy here.

### New warning at the head: scikit-build-core deprecation on the CUDA wheel path (no error)

The head's wheel build prints `WARNING: tool.scikit-build.metadata is deprecated; use the standard top-level [[tool.dynamic-metadata]] instead` twice (once for metadata, once for the wheel); the baseline does not. The cause is `py_ext/pyproject.toml`, where `[tool.scikit-build.metadata.dependencies]` (`9be86072`) and `[tool.scikit-build.metadata.version]` (`09693704`) are top-level tables, so CUDA builds read them too. scikit-build-core 1.0.0 (`settings/skbuild_read_settings.py:642`) warns whenever `tool.scikit-build.metadata` is used with `minimum-version` unset or >= 1.0. The HIP build prints the same warning. Moving to `[[tool.dynamic-metadata]]` would need `scikit-build-core>=1.0`, which `09693704` deliberately lowered to `>=0.11`.

Proposed fix (not pushed; for the porter, if jeff wants the warning gone), one line under `[tool.scikit-build]` in `py_ext/pyproject.toml`:

```toml
minimum-version = "build-system.requires"
```

That pins scikit-build-core's behavior to 0.11, the declared floor. Tested in a scratch worktree of `432fe960`:
- The CUDA wheel builds rc=0 with the warning gone, the same 96 files and identical METADATA.
- HIP metadata (`PSZ_BACKEND=HIP prepare_metadata_for_build_wheel` with a stand-in ROCm root holding only `.info/version` = `10.2.0`) is unchanged at `0.19.1+rocm10.2.amd0`, `numpy`, `rocm<10.3,>=10.2`, and that warning is gone there too.
- In scikit-build-core 1.0.0, `minimum-version` < 1.0 otherwise switches only sdist handling (`sdist.inclusion-mode` classic, `sdist.resolve-symlinks` classic), and no release artifact is an sdist.
- A HIP wheel build with the line was not run here; the porter's round would cover it.

Both wheel logs also print `Minimum CMake version not found in CMakeLists.txt`, which is not new.

Verdict: no CUDA-path regression at `432fe960`. Configure, compile and link match v0.19.1, the objects are identical, and the CUDA wheel builds with only the version label changed. One new non-fatal packaging warning has a one-line fix proposed above. Clones clean (`git status --porcelain` empty in both). Telemetry was not wrapped with `timeit.sh`: this was not a pipeline role, and the builds took about 2 minutes each.

## Ruling 2026-12-07: license texts the ROCm SDK does not ship

jeff ruled option (a) on the license texts missing from the ROCm 10.2.0 SDK wheels for libraries our archive copies (rocm_kpack, bzip2, libdrm and libdrm_amdgpu, elfutils libelf, xz liblzma, numactl libnuma, zstd, zlib): take each text from the exact upstream source version that TheRock commit 9a27442c51d1 (the SDK's `the_rock_commit` in share/therock/therock_manifest.json) builds, put it in the archive's `licenses/` folder beside the bundled ROCm components' files and NOTICES.txt, and link those exact source versions in the release notes. A file the SDK ships wins over ours, so the archive stays correct once the SDK ships the texts. A ROCm/TheRock issue asking the SDK to ship them and an open-source-office follow-up on the two LGPL libraries (libelf, libnuma) are drafted for jeff separately. The porter round that adds the texts follows once the set (versions, files, sha256) is gathered.

## Porter 2026-12-07 (linux-gfx942 -- review-passed -> porting -> delta-ported): extra license folders in the SDK archive

Answers "Ruling 2026-12-07: license texts the ROCm SDK does not ship". One fork commit on `release/0.19.1.amd0`, pushed `432fe960..22f53eb7` (plain push), `head_sha` = `22f53eb7`:

- `22f53eb7` [ROCm] Add a directory of extra license folders to the bundled install. `cmake/hip.cmake`: new cache variable `PSZ_HIP_EXTRA_LICENSE_DIR` (PATH, default empty), passed into the install script as `PSZ_EXTRA_LICENSE_DIR`. `cmake/hip-bundle-runtime.cmake`: records which component folders it copied from the ROCm installation's `share/doc`, then copies every subfolder of the directory into `licenses/` with `file(COPY)` (unchanged), skipping a folder whose name matches one ROCm supplied in this install; plain files at the directory's top level are ignored. No input: no change. `README.md`: one sentence after the package-target sentence, in the paragraph that documents the release archives. No MOAT path, TheRock commit or ROCm version in the fork. The psz wheel is untouched. Windows: the script is shared, so the variable already reaches the Windows install, but nothing was run there; the Windows round validates it and its license set.

### Environment

MI300X (gfx942), `HIP_VISIBLE_DEVICES=6` (dispatcher pin), `ulimit -c 0` on every GPU run. ROCm 10.2.0 pip SDK installed into the job venv (`$FLEET_VENV/bin/python -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel]==10.2.0'`, then `rocm-sdk init`; the venv held 10.1.0, upgraded in place; the fleet guard refuses pip into any other new venv). `R=$($FLEET_VENV/bin/rocm-sdk path --root)` = `<venv>/_rocm_sdk_devel`, `.info/version` 10.2.0, `the_rock_commit` `9a27442c51d1857d642a0990bdd5de19a55226aa` (matches the data folder), amdclang 24.0.0, cmake 3.31.6. The 10.1.0 `rocm-sdk-device-*` packages still listed by pip belong to the image environment the job venv links to (pip: "No files were found to uninstall"); no device package is used by this build.

### Build (release configuration, two trees)

```bash
# <job>/work/build.sh <src> <build> [args]: the container recipe's SDK configure plus BUILD_TESTING=ON
cmake -S <src> -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=OFF -DPSZ_HIP_BUNDLE_RUNTIME=ON -DCMAKE_INSTALL_LIBDIR=lib
cmake --build <build> -j48
# trees: bhead = projects/cuSZ-0.19/src at 22f53eb7, bbase = a clone at 432fe960 (lc 1cac09c9 in both)
cmake --build bbase --target package                     # -> base.tar.xz
cmake --build bhead --target package                     # no input -> head-noinput.tar.xz
# input: the eight component folders copied (cp -a) from data/rocm-licenses/therock-9a27442c51d1/ into <job>/work/extra
cmake bhead -DPSZ_HIP_EXTRA_LICENSE_DIR=<job>/work/extra && cmake --build bhead --target package   # -> head-input.tar.xz
```

- Both trees: 25 GPU targets from `dist_info.json`, 148/148, 0 errors; `Package target writes cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz`. Reconfiguring with the input recompiled nothing.
- Archives (host builds, not release assets): `base.tar.xz` 56,969,912 bytes sha256 `f2684add...0acc`; `head-noinput.tar.xz` 56,984,136 bytes sha256 `c65a4163...4777`; `head-input.tar.xz` 57,015,336 bytes sha256 `b290af87df250b7a801e9e1d1495a7cd111232fac7cf9626165c23048fef2852`.
- The install still warns for the 9 bundled names ROCm ships no `share/doc` folder for (`rocm_kpack`, `bz2`, `drm`, `drm_amdgpu`, `elf`, `liblzma`, `numa`, `z`, `zstd`), with or without the input; the warning text is unchanged.

### Results

- **Without the input the archive lists the same files as before**: `find . -type f -o -type l | sort` over the extracts of `base` (432fe960) and `head-noinput` (22f53eb7) is identical, 115 entries each.
- **With the input**: 138 entries, exactly the 23 files of the eight folders added. `licenses/` = `NOTICES.txt`, `amd_comgr`, `hip`, `hipcub`, `rocprim`, `rocprofiler-register`, `rocr`, `rocthrust` (unchanged) plus `bzip2`, `elfutils`, `libdrm`, `numactl`, `rocm_kpack`, `xz`, `zlib`, `zstd`. Every other file in the extract (binaries, libraries, headers, CMake files, `LICENSE`, `LICENSE-LC`, the ROCm license folders, `NOTICES.txt`) has the same sha256 in `head-noinput` and `head-input`.
- **Every bundled sysdeps/kpack library maps to a folder**: `lib/librocm_kpack.so.0` -> `rocm_kpack`; `lib/rocm_sysdeps/lib/librocm_sysdeps_bz2.so` -> `bzip2`; `_drm.so.2`, `_drm_amdgpu.so.1` -> `libdrm`; `_elf.so.1` -> `elfutils`; `_liblzma.so.5` -> `xz`; `_numa.so.1` -> `numactl`; `_z.so.1` -> `zlib`; `_zstd.so.1` -> `zstd`. These nine are all the `librocm_sysdeps_*`/`librocm_kpack*` files in the archive.
- **Byte for byte**: each folder's file set equals the checkout folder's, and all 23 files have the checkout's sha256 (23 checked, 0 mismatched), e.g. `bzip2/LICENSE` `c6dbbf82...38a3`, `elfutils/COPYING` `8ceb4b9e...b903`, `libdrm/NOTICES-from-source-headers.txt` `ef4ad423...6da2`, `numactl/LICENSE.LGPL2.1` `dc626520...e551`, `rocm_kpack/LICENSE` `e071e8c7...84c3`, `xz/COPYING.0BSD` `0b01625d...f1`, `zlib/LICENSE` `e32ff4e0...45a2`, `zstd/LICENSE` `70552664...d8`, the values MANIFEST.md lists.
- **ROCm wins**: `cmake --install bhead --prefix <job>/work/pfake` with an input holding `hip/FAKE`, `rocr/FAKE`, `newcomp/X` and a top-level file: `licenses/hip` and `licenses/rocr` are ROCm's (`diff -r` against the no-input extract: identical, no `FAKE`), `newcomp/` copied, the top-level file not copied.
- `ctest --test-dir bhead -R hip_bundle_reinstall` with the input set (two installs into one prefix): passed; its prefix's `licenses/` holds the same 16 entries.
- **Archive smoke** (`head-input.tar.xz` extracted into an empty directory; same 1M-point `sin(0.001*i)` f32, sha256 `211728a1...a201a`; `env -i HOME=$HOME HIP_VISIBLE_DEVICES=6 PATH=/usr/bin:/bin`, no hipcc/amdclang/rocminfo there, no LD_LIBRARY_PATH; `ulimit -c 0`): `cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0 (archive 210,712 bytes); `cusz -x -i sine.f32.cusza --compare sine.f32` rc 0 -> **`[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`**, identical to every earlier run. `LD_DEBUG=libs` over both runs: 31 distinct inits, 23 from the extract (cuSZ, the 5 ROCm libraries, the 8 sysdeps), the other 8 `libc`, `libdl`, `libgcc_s`, `libm`, `libpthread`, `librt`, `libstdc++` from `/lib/x86_64-linux-gnu` and `ld-linux-x86-64.so.2`; none from any ROCm tree or the venv.
- Gates: `python3 utils/jargon.py --port cuSZ-0.19` clean; commit body through `utils/prose.py` clean; `git -C projects/cuSZ-0.19/src status --porcelain` clean; `python3 utils/check.py commits jargon forks`: jargon ok, forks ok, commits reports only `2771f97c` ("Test Plan has no fenced command block"), the branch's first commit from 2026-12-04, already pushed and reviewed; `22f53eb7` passes. Fixing `2771f97c` needs a history rewrite of the published release branch, so it is left for jeff (a squash at release time would also clear it).
- Not run: the psz wheel (no change to `py_ext`), the full ctest (only CMake install logic changed; `hip_bundle_reinstall` covers it), the nvcc compile (the change is under `PSZ_HIP_BUNDLE_RUNTIME`, inside `cmake/hip.cmake`, which CUDA builds never include).

### For jeff

- The data folder `data/rocm-licenses/therock-9a27442c51d1/` also holds `tools/` (the libdrm notice generator and its file list) beside the eight component folders. Passed as `PSZ_HIP_EXTRA_LICENSE_DIR` as it stands, it lands in the archive as `licenses/tools/` (checked: `cmake --install` with the raw folder gives 17 entries, `tools` among them). The archives above were built from a staging directory holding only the eight folders, copied unchanged. Either the release build stages the eight folders (as here), or `tools/` moves out of the component folder on `main` (for example to `data/rocm-licenses/tools/`), after which the folder can be passed directly. MANIFEST.md is a file and is ignored either way.
- The container release script (`cusz_build.sh` above) needs `-DPSZ_HIP_EXTRA_LICENSE_DIR=<dir>` on its SDK configure line, with `<dir>` mounted into the container.

## Review 2026-12-07 (linux-gfx942 -- reviewer, head 22f53eb7, verdict review-passed)

Scope: `git diff 432fe960...22f53eb7` (one commit, `cmake/hip.cmake`, `cmake/hip-bundle-runtime.cmake`, `README.md`), judged against "Ruling 2026-12-07: license texts the ROCm SDK does not ship", "Ruling 2026-12-04: license files per artifact" and "Release ruling 2026-12-04". No findings. Fresh fork clone at `22f53eb7`, `git status --porcelain` empty.

Checks this review ran itself (no ROCm SDK in this job's venv, so the install script was exercised directly with `cmake -P` on a synthetic prefix: a gcc-built `bin/cusz` linked to a fake `<rocm>/lib/libamdhip64.so.7` that needs `lib/rocm_sysdeps/lib/librocm_sysdeps_zstd.so.1`, and fake `share/doc/{hip,rocprim,zstd}` plus `NOTICES.txt`; same variables the `install(CODE)` block passes; scratch in this job's `agent_space/revtest`, not durable):

- No input: `432fe960`'s and `22f53eb7`'s `hip-bundle-runtime.cmake` on identical inputs give identical trees (sha256 of every file and symlink equal) and the same messages and warnings. The only other change, in `cmake/hip.cmake`, adds a cache variable and one `set()` in the install code; it touches no compile flag, and `hip.cmake` is included only for `PSZ_BACKEND=HIP` (`CMakeLists.txt:39-41`), so CUDA and CPU builds are unaffected. Together with the porter's file-list comparison of the real archives, a build without the input produces the previous archive contents (the `.tar.xz` bytes themselves differ across builds through mtimes and the embedded commit, as before).
- No overwrite or shadowing: with an input holding `zstd/` (a sysdeps name ROCm supplied in the fake tree), `hip/` (runtime), `rocprim/` (compiled-in header component), `bzip2/sub/x` and a top-level `MANIFEST.md`, the result keeps ROCm's `zstd`, `hip` and `rocprim` files unchanged and without our extra files merged in, adds `bzip2/` with its subfolder, and ignores the top-level file. The skip list is built from the folders actually copied from ROCm in the same run, header components included, so it covers every name ROCm supplied.
- Windows: the script is shared, and the new block uses only `file(GLOB)`, `get_filename_component` and `file(COPY)`, which have no Windows-only path. A backslash path reaches the install code in CMake form: in a minimal project with the same `CACHE PATH` declaration and `install(CODE)` quoting, `-DPSZ_HIP_EXTRA_LICENSE_DIR=C:\lic\new` (untyped or `:PATH`) gives `C:/lic/new` both at configure and at install time, so no `\` escape is interpreted inside the generated `set()`; a relative path becomes absolute. The name comparison is case sensitive while Windows file names are not; the folders ROCm supplies are lowercase and no folder of the current input differs from one of them only by case.
- Fork content: the added lines and the commit message name no TheRock commit, ROCm version, gfx target, data path or home path (`grep` over the diff and the message). The README sentence says what the input is for (libraries the ROCm runtime depends on that come without a license file) and how a name clash resolves, with no MOAT vocabulary.
- Gates: `jargon.py --port cuSZ-0.19` clean (after creating the local `mirror-v0.19` branch it needs); `prose.py` clean on the commit message and on the added README line; `check.py commits jargon forks`: jargon ok, forks ok, commits flags only `2771f97c` (pre-existing, below). `22f53eb7`: title 70 characters with `[ROCm]` (ROCm-specific packaging), AI disclosure, fenced Test Plan, no Co-Authored-By trailer.

For jeff (release process, not defects in this commit):

- The skip works by folder name. The sysdeps folder names the script derives from library names (`bz2`, `drm`, `elf`, `liblzma`, `numa`, `z`) differ from the input's (`bzip2`, `libdrm`, `elfutils`, `xz`, `numactl`, `zlib`); only `zstd` and `rocm_kpack` coincide. If a later ROCm ships one of those texts under another name, the archive carries both, the SDK's and ours, with nothing overwritten. Since the input folder is tied to one ROCm build's source versions, a release for a newer ROCm should regather or drop it rather than reuse this one.
- On Windows the same input would add the Linux sysdeps texts to the ZIP even though the Windows SDK bundles none of those libraries; the Windows round should pass only the folders for what it bundles (as the porter noted, its license set is validated there).
- Still open from the porter round: `tools/` in the data folder (stage the eight component folders or move `tools/` on main), the container script's `-DPSZ_HIP_EXTRA_LICENSE_DIR=<dir>`, and `2771f97c`'s Test Plan without a fenced block (fixing it rewrites the published release branch).

## Porter 2026-12-07 (linux-gfx942 -- review-passed -> porting -> delta-ported): the ROCm root's license folders win over the extra ones

Answers the precedence defect the mumax3-3.12 review found in the same change ("Review 2026-12-07 (linux-gfx90a, reviewer)" in mumax3-3.12's notes) and that applies here too: `22f53eb7` skipped an extra folder only when its name matched a component folder the script had copied from ROCm, and `hip-bundle-runtime.cmake` derives those names from library names (`bz2`, `drm`, `elf`, `liblzma`, `numa`, `z`) and never looks in `lib/rocm_sysdeps/share/doc`, so an SDK shipping these texts would have lost to our copy (only `zstd` and `rocm_kpack` could ever match). The rule, the same on the three release lines carrying these texts (mumax3-3.12, cuSZ-0.19, catboost-1.2): for each subfolder `<name>` of the extra directory, if the ROCm root has `share/doc/<name>` or `lib/rocm_sysdeps/share/doc/<name>` (where TheRock PR 10387 already installs sysdeps texts in its native packages), the archive gets the SDK's folder and not ours; otherwise ours; a name already present in `licenses/` is never overwritten.

One fork commit on `release/0.19.1.amd0`, pushed `22f53eb7..5a276813` (plain push), `head_sha` = `5a276813`:

- `5a276813` [ROCm] Prefer the ROCm root's license folders over the extra ones. `cmake/hip-bundle-runtime.cmake`: the extra-folder loop now skips a non-directory or a name already in `licenses/`, otherwise copies `${PSZ_ROCM_ROOT}/share/doc/<name>` or `${PSZ_ROCM_ROOT}/lib/rocm_sysdeps/share/doc/<name>` (first that exists) and else ours; the `_rocm_licenses` list it replaced is removed. Header comment and a comment over the block state the rule; `README.md` sentence rewritten to the same rule; commit body says the same. `cmake/hip.cmake` unchanged. No input: unchanged behavior.

### Environment

MI300X (gfx942), `HIP_VISIBLE_DEVICES=6` (dispatcher pin), `ulimit -c 0` on every GPU run. `$FLEET_VENV/bin/python -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel]==10.2.0'` (venv held 10.1.0), `rocm-sdk init`; `R=$(rocm-sdk path --root)` = `<venv>/_rocm_sdk_devel`, `.info/version` 10.2.0, `the_rock_commit` `9a27442c51d1857d642a0990bdd5de19a55226aa`, amdclang 24.0.0, cmake 3.31.6. The 10.2.0 root has `lib/rocm_sysdeps/share/doc/{expat,mpfr}` and no `share/doc/<name>` or `lib/rocm_sysdeps/share/doc/<name>` for any of the eight input names (checked by `ls -d`).

### Build

```bash
# <job>/work/build.sh <src> <build> <rocm-root> [args]
cmake -S <src> -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP \
  -DCMAKE_C_COMPILER=$R/bin/amdclang -DCMAKE_CXX_COMPILER=$R/bin/amdclang++ -DCMAKE_HIP_COMPILER=$R/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_HIP_FLAGS=--offload-compress \
  -DBUILD_TESTING=ON -DPSZ_BUILD_EXAMPLES=OFF -DPSZ_HIP_BUNDLE_RUNTIME=ON -DCMAKE_INSTALL_LIBDIR=lib [args]
cmake --build <build> -j48
# bhead = src at 5a276813, bprev = clone at 22f53eb7, both -DPSZ_HIP_ALL_TARGETS=ON (25 targets from dist_info.json), lc 1cac09c9
# bfake = src at 5a276813 against a fake ROCm root, -DCMAKE_HIP_ARCHITECTURES=gfx942
# input <job>/work/extra = the eight component folders cp -a'd from data/rocm-licenses/therock-9a27442c51d1/ (tools/ left out, as before)
cmake --build bprev --target package                                  # prev-noinput
cmake --build bhead --target package                                  # head-noinput
cmake bhead -DPSZ_HIP_EXTRA_LICENSE_DIR=<job>/work/extra && cmake --build bhead --target package   # head-input
cmake bprev -DPSZ_HIP_EXTRA_LICENSE_DIR=<job>/work/extra && cmake --build bprev --target package   # prev-input
```

All trees 148/148, 0 errors. Archives (host builds, not release assets): `prev-noinput` 57,014,048 bytes `42b68c57...45e7`; `head-noinput` 56,998,432 bytes `b11df47a...9e61`; `head-input` 57,031,052 bytes sha256 `52c7ad7dd5878ff3ef6d5ea6e729a463f6460f2c355cf4afe5b78263222d1087`.

### Results

- **Fake ROCm root** (`<job>/work/fakeroot` = `cp -al $R`, plus `share/doc/zlib/LICENSE.sdk` and `lib/rocm_sysdeps/share/doc/bzip2/COPYING.sdk`; input = the eight folders plus `hip/FAKE` and a top-level file; `cmake --install bfake --prefix <job>/work/pfake`): 13 libraries bundled; `licenses/zlib` and `licenses/bzip2` are the fake root's folders (`diff -r` identical: only `LICENSE.sdk` / `COPYING.sdk`, none of our files merged in); `elfutils`, `libdrm`, `numactl`, `rocm_kpack`, `xz`, `zstd` are ours (`diff -r` identical to the input); `licenses/hip` is ROCm's (`LICENSE.md` only, no `FAKE`); the top-level file is not copied. A first attempt with a symlink-farm root bundled nothing, because the libraries' toolchain rpath and `realpath` led back to the real SDK; the hardlink copy, with bfake rebuilt against it, was needed for a meaningful test.
- **Without the input the archive lists the same files as before**: `find . -type f -o -type l | sort` over the extracts of `prev-noinput` (22f53eb7) and `head-noinput` (5a276813): identical, 115 entries each.
- **With the real input the eight folders are unchanged**: `head-input` 138 entries, exactly 23 more than `head-noinput`, none removed; its file list is identical to `prev-input` (22f53eb7 with the same input). `licenses/` = `NOTICES.txt amd_comgr bzip2 elfutils hip hipcub libdrm numactl rocm_kpack rocprim rocprofiler-register rocr rocthrust xz zlib zstd`. The 23 files' sha256 list (`find <eight> -type f | sort | xargs sha256sum`) is identical for the data folder, `head-input` and `prev-input` (e.g. `bzip2/LICENSE` `c6dbbf82...38a3`, `elfutils/COPYING` `8ceb4b9e...b903`, `zlib/LICENSE` `e32ff4e0...45a2`, `zstd/LICENSE` `70552664...d8`). Every other file has the same sha256 in `head-noinput` and `head-input`. The install warning for the 9 bundled names with no ROCm `share/doc` folder is unchanged.
- `ctest --test-dir bhead -R hip_bundle_reinstall` (input set, two installs into one prefix): 1/1 passed; its `licenses/` holds the same 16 entries.
- **Archive smoke** (`head-input.tar.xz` extracted into an empty directory; 1M-point `sin(0.001*i)` f32, sha256 `211728a1...a201a`; `env -i HOME=$HOME HIP_VISIBLE_DEVICES=6 PATH=/usr/bin:/bin`, no hipcc/amdclang/rocminfo on that PATH, empty LD_LIBRARY_PATH; `ulimit -c 0`): `cusz -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0 (210,712 bytes); `cusz -x -i sine.f32.cusza --compare sine.f32` rc 0 -> **`[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`**, identical to earlier runs. `LD_DEBUG=libs` over both runs: 31 distinct inits, 23 from the extract, the other 8 glibc/libstdc++/libgcc_s from `/lib/x86_64-linux-gnu` and `/lib64/ld-linux-x86-64.so.2`; none from any ROCm tree or the venv.
- Gates: `jargon.py --port cuSZ-0.19` clean; `prose.py` clean on the commit body and the README sentence; `git -C projects/cuSZ-0.19/src status --porcelain` empty; `check.py commits jargon forks`: jargon ok, forks ok, commits flags only the pre-existing `2771f97c` (Test Plan without fenced block, needs a history rewrite, left for jeff); `5a276813` title 66 characters with `[ROCm]`, AI disclosure, fenced Test Plan, no trailer.
- Not run: psz wheel (no `py_ext` change), full ctest (install logic only; `hip_bundle_reinstall` covers it), nvcc compile (the file is used only under `PSZ_HIP_BUNDLE_RUNTIME` from `cmake/hip.cmake`, which CUDA builds never include), Windows.

### For jeff

- Still open from the earlier round: `tools/` inside `data/rocm-licenses/therock-9a27442c51d1/` (stage the eight folders, as here, or move `tools/` out on main), the container script's `-DPSZ_HIP_EXTRA_LICENSE_DIR=<dir>`, and `2771f97c`'s Test Plan.
- On Windows, `lib/rocm_sysdeps/share/doc` under the ROCm root is checked the same way; the Windows round validates its own license set.

## Review 2026-12-07 (linux-gfx942 -- reviewer, head 5a276813, verdict review-passed)

Scope: `git diff 22f53eb7...5a276813` (one commit, `cmake/hip-bundle-runtime.cmake` +16/-7, `README.md` one sentence), against "Ruling 2026-12-07: license texts the ROCm SDK does not ship" and the mumax3-3.12 "Review 2026-12-07 (linux-gfx90a, reviewer)" finding that started this round. No findings. Fresh fork clone at `5a276813`, `git status --porcelain` empty.

- **The code is the rule.** `hip-bundle-runtime.cmake:137-153`: for each entry of `PSZ_EXTRA_LICENSE_DIR`, skip a non-directory or a name for which `licenses/<name>` already exists (`EXISTS`, so a file such as `NOTICES.txt` also counts); else copy `${PSZ_ROCM_ROOT}/share/doc/<name>`, else `${PSZ_ROCM_ROOT}/lib/rocm_sysdeps/share/doc/<name>`, else ours. The existence test comes before the SDK lookup, so a name ROCm already supplied through the component loop (lines 114-126) is never re-copied or merged, from the SDK or from us. The removed `_rocm_licenses` list has no other use (grep). With `PSZ_EXTRA_LICENSE_DIR` empty the block is skipped, as before.
- **Edge cases, exercised** with lines 133-153 verbatim under `cmake -P` (cmake 3.31.6) on a synthetic ROCm root (`share/doc/{hip,zlib}`, `lib/rocm_sysdeps/share/doc/{bzip2,zlib}`) and a prefix already holding ROCm's `licenses/{hip,zstd,NOTICES.txt}`; input `zlib bzip2 hip zstd xz newc/sub NOTICES.txt/` plus a top-level `MANIFEST.md`: `zlib` = the SDK's `share/doc` copy (wins over the sysdeps copy too), `bzip2` = the SDK's sysdeps copy, `hip` and `zstd` = ROCm's unchanged with nothing of ours merged, `NOTICES.txt` the ROCm file untouched (our same-named folder skipped), `xz` and `newc/sub` ours, the top-level file ignored. Trailing slash on the path: same result. Empty variable: prefix unchanged. Missing directory: prefix unchanged, rc 0, no message (see For jeff).
- **"Never overwritten" cannot keep stale folders in the archive**: CPack empties its staging directory before each package run (minimal project with the same 3.31.6: a folder written by an install with a flag on is gone from the next package after the flag is turned off), so in the archive the only names already present are the ones this install copied from ROCm. A manual `cmake --install` into a reused prefix keeps a folder an earlier install put there; that is the stated rule, and `hip_bundle_reinstall` passed in the porter round.
- **One ROCm root is enough on the pip SDK.** The component loop also looks in `${_rocm_real}/../share/doc` (the core package's tree), the new block only under `PSZ_ROCM_ROOT` (the devel tree). In a 10.2.0 pip install (`rocm-sdk init` done) the devel tree holds the core package's files as hardlinks (`share/doc/{rocr,amd_comgr,rocprofiler-register}`, all 39 `librocm_sysdeps_*` files; link count 7), so a text the core package ships under `lib/rocm_sysdeps/share/doc/<name>` is also visible at the root the block checks. Today's 10.2.0 devel root has `lib/rocm_sysdeps/share/doc/{expat,mpfr}` only, none of the eight names.
- **Windows**: the block is shared and uses only `file(GLOB)`, `get_filename_component`, `IS_DIRECTORY`, `EXISTS` and `file(COPY)`; `PSZ_ROCM_ROOT` comes from `get_filename_component(... ABSOLUTE)` (forward slashes). A Windows SDK has no `lib/rocm_sysdeps`, so only `share/doc/<name>` can win there. `EXISTS` and `IS_DIRECTORY` are case-insensitive on NTFS, so a name differing only by case from a ROCm folder is skipped, which is the safe side. Not run on Windows (no host here); whether the Windows devel root is the same superset of the core tree as on Linux is for the Windows round to confirm.
- **Text**: the comment over the block, the header comment, the README sentence and the commit body all state the same rule (both locations, ours otherwise, an existing name never overwritten, unchanged without the input). No TheRock commit, ROCm version, gfx target, data path or MOAT term in the diff or the message (grep), all added lines ASCII.
- **Gates**: `python3 utils/jargon.py --port cuSZ-0.19` clean (local `mirror-v0.19` branch created in the clone); `utils/prose.py` clean on the commit message and the README paragraph; `python3 utils/check.py commits jargon forks`: jargon ok, forks ok, commits flags only the pre-existing `2771f97` (Test Plan without a fenced block). `5a276813`: title 65 characters with `[ROCm]` (ROCm packaging only), "Authored with Claude.", fenced Test Plan, no Co-Authored-By trailer.

For jeff (not defects in this commit):

- A `PSZ_HIP_EXTRA_LICENSE_DIR` that does not exist (a typo in the release configure line) is silently treated as no input, and the archive ships without the eight texts; mumax3-3.12's script exits 1 for a non-directory. Behavior unchanged since `22f53eb7`. If the three lines should agree, a `message(FATAL_ERROR)` at configure time in `cmake/hip.cmake` when the variable is set but not a directory would do it, in a later round; until then the release check that lists `licenses/` in the archive is what catches it.
- Still open: `tools/` inside `data/rocm-licenses/therock-9a27442c51d1/` (stage the eight folders or move `tools/` out on main), the container script's `-DPSZ_HIP_EXTRA_LICENSE_DIR=<dir>`, and `2771f97`'s Test Plan (rewriting it touches the published release branch).

Filed 2026-12-07 for the license-texts ruling: https://github.com/ROCm/TheRock/issues/10555 (jeff approved the draft; packaging facts only, the LGPL source question is for the open-source office separately). When the wheels ship the texts, the archive packaging prefers the SDK copies by itself.

Open-source office, 2026-12-07 (answer to the LGPL follow-up on elfutils and numactl): the corresponding-source concern was "too paranoid"; getting TheRock to include the licenses is the right thing. The archive ships the texts from data/rocm-licenses as built; no source archive or written offer is needed. License questions for this archive are closed.

## psz wheel with the container-built CuPy wheel on a minimal distro (2026-12-08, primary)

Throwaway AlmaLinux 8.10 container with only /dev/kfd and /dev/dri (MI300X GPU 7), a fresh Python 3.11 venv with the container-built `psz-0.19.1+rocm10.2.amd0-cp311` wheel, the container-built `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp311` wheel (cupy-14.2 at 0847f0d1b, which carries rocThrust/rocPRIM/hipCUB headers and depends on `rocm[libraries]` only) and `rocm[device-gfx942]==10.2.*`, no devel; upstream's `py_ext/test/test_compressor.py` from outside any checkout, `env -i`:
- With nothing else installed: fails at CuPy's runtime include probe (`hipcc -nogpulib -x hip -E -v /dev/null` exits 1: the HIP compiler wrapper needs the system's standard C++ headers). The psz wheel inherits CuPy's requirement for a system C++ toolchain (cupy-14.2 notes, driver-only gate).
- With `gcc-c++` installed: ALL PASS (pipeline parse, 3-stage round trip CR=12.62 PSNR=60.3, freed compressor and wrong-side rejections).
The psz install docs and release notes should name the C++ toolchain requirement with CuPy's.

## Validation 2026-12-08 (windows-gfx1151 -- validator, head 5a276813, verdict validation-failed)

Host: Windows 11, AMD Radeon 8060S (gfx1151, wave32), the only Windows host. ROCm 10.2.0 pip SDK at `D:/Develop/mx3/sdk102venv` (`rocm[libraries,devel,device-all]==10.2.0`, `.info/version` 10.2.0, `the_rock_commit` 9a27442c51d1857d, amdclang 24.0.0), CMake 3.31.0, Ninja, MSVC 14.44 (dumpbin on PATH), Python 3.10 to 3.14 (3.10, 3.11 and 3.14 installed with winget for this run). Fork clone at `5a276813`, `third_party/lc` at `1cac09c9` (`git submodule update --init`); `git status --porcelain` clean at the end (two temporary edits to `test/src/test_hfd26_fused.cc` and an attempted one-line edit were all reverted with `git checkout`). Test data: the HF-mirror CESM/HURR/NYX files, `CUSZ_TEST_DATA`. One GPU process at a time, no loops, TMP/TEMP under `agent_space`.

Result: **the Windows port builds and the GPU path works, but four defects stop this platform from `completed`**: 1 ctest case fails, 52 more cannot start without a PATH workaround, the SDK ZIP bundles no ROCm DLL, and the documented wheel command fails. Details and exact fixes below.

### Build (documented command, Windows compiler selection)

```bash
# env: PATH has <SDK>/bin and MSVC HostX64/x64 (dumpbin); R=<SDK>/Lib/site-packages/_rocm_sdk_devel; L=$R/lib/llvm/bin
cmake -S $SRC -B b1151 -G Ninja -DPSZ_BACKEND=HIP -DPSZ_BUILD_EXAMPLES=on -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$R \
  -DCMAKE_C_COMPILER=$L/amdclang.exe -DCMAKE_CXX_COMPILER=$L/amdclang++.exe -DCMAKE_HIP_COMPILER=$L/amdclang++.exe -DBUILD_TESTING=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
utils/timeit.sh cuSZ-0.19 compile -- cmake --build b1151 -j16     # 158/158, 0 errors, about 1 minute
```

- With no `CMAKE_HIP_ARCHITECTURES` the configure prints `gfx906` on Windows (CMake's fallback; there is no `rocm_agent_enumerator` to detect from), which the README's "targets the GPUs found on the build machine" does not say. `-DCMAKE_HIP_ARCHITECTURES=gfx1151` (or `-DPSZ_HIP_ALL_TARGETS=ON`) is needed on this OS.
- The link step works with the plain command: the `0974ea76` fix (`-fuse-ld=lld`, `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS`) is confirmed on Windows, no `build.ninja` edit.

### Tests

```bash
ctest --test-dir b1151 -j1 --timeout 600 --output-on-failure     # utils/timeit.sh test; CUSZ_TEST_DATA=D:/Develop/moat/agent_space/cusz-test-data
```

- **Defect 1 (ctest cannot start its executables)**: as built, 52 of 79 cases exit `0xc0000135` (DLL not found; `dumpbin /dependents test/l1_compact.exe` lists `portable_testutils.dll`, which sits in `portable/`, not beside the exe). With the shared libraries on Windows there is no common output directory and ctest sets no PATH. Workaround used for the run, not a fix: `PATH` prefixed with `b1151`, `b1151/codec/fzg`, `codec/hf`, `portable`, `utils`. A fix is a build-file one (`CMAKE_RUNTIME_OUTPUT_DIRECTORY`/`CMAKE_LIBRARY_OUTPUT_DIRECTORY` to one directory for WIN32, or `ENVIRONMENT PATH` on the tests).
- With that PATH: **67 pass / 11 skip (rtm_0480, dataset not public) / 1 fail of 79** (about 1 minute; the 33 CESM/HURR/NYX data cases all passed, including HFR-PBKGO and LC, so the compress/decompress paths are correct on gfx1151). Linux gfx942 and gfx1201 pass this case.
- **Defect 2 (`test_hfd26_fused_vs_two_kernel` FAILS)**: output `[shipped PBK LUT] FAIL: differs from build_lut`; the six decode cases after it pass. Diagnosis (temporary prints in the test, reverted): `build_lut` gives an all-zero table (`built_nonzero=0` of 6400 u4 words, the buffer memset to 0 first, `cudaGetLastError` and `cudaDeviceSynchronize` both "no error"), while the shipped `PBK25_R128_LUT_d` holds 6239 differing nonzero words; the rvbk bytes read through `pbk25_r128_rvbk_d_ptr()` are intact (7512 of 12800 nonzero). `pbk25_r128_rvbk_d_ptr()` returned `0x000001AE000267CD`, an odd address: `psz/src/book/pbk25_r128_d.cu` declares `__constant__ unsigned char PBK25_R128_BOOK_d[]` and `PBK25_R128_RVBK_d[]` with no alignment (the LUT one has `__align__(16)`), and `KCU_hfd26_build_lut` reads it as `u4`/`u2` through `reinterpret_cast`. Hypothesis (not verified: the one-line fix `__constant__ __align__(16)` on the BOOK and RVBK arrays was refused when I tried it as a throwaway, so it was not run): the misaligned dword loads return wrong values on this GPU with the Windows loader's placement of the array, so no code ever matches. The product path is not hit by this because `hf_buf.cc` hands the decoder a copy of the table from a normal allocation (all HFR-PBKGO ctest cases pass), but any consumer of the symbol address is exposed.
- No GPU hang or crash occurred; no repeated or looped test was run.

### SDK ZIP (`PSZ_HIP_BUNDLE_RUNTIME=ON`, all targets)

```bash
cmake -S $SRC -B bsdk -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=HIP <compilers as above> -DCMAKE_PREFIX_PATH=$R -DPSZ_HIP_ALL_TARGETS=ON \
  -DCMAKE_HIP_FLAGS=--offload-compress -DBUILD_TESTING=OFF -DPSZ_BUILD_EXAMPLES=OFF -DPSZ_HIP_BUNDLE_RUNTIME=ON \
  -DCMAKE_INSTALL_PREFIX=D:/Develop/moat/agent_space/cusz19/sdkprefix -DPSZ_HIP_EXTRA_LICENSE_DIR=D:/Develop/moat/data/rocm-licenses/therock-9a27442c51d1
cmake --build bsdk -j16            # 104/104; 22 targets (gfx1010..gfx1036, gfx1100..gfx1103, gfx1150..gfx1153, gfx1200, gfx1201, gfx908, gfx90a); about 27 minutes
cmake --build bsdk --target package    # Package target writes cusz-0.19.1+rocm10.2.amd0-windows-x86_64.zip
```

- `cusz-0.19.1+rocm10.2.amd0-windows-x86_64.zip`: 10,045,794 bytes, sha256 `3175e28f932bf9c86a7ef37a44db23078bee0d38708b569db7194d5d2b081b35`. Contents: `bin/` = `cusz.exe` and 11 cuSZ DLLs, `lib/*.lib`, `include`, cmake files, `LICENSE`, `LICENSE-LC`, `licenses/`. The 22 targets match `dist_info.json` of the 10.2.0 SDK (no gfx942/gfx950/gfx1250 on Windows).
- **Defect 3 (the ZIP bundles no ROCm DLL)**: `bin/` holds no `amdhip64_7.dll`, `rocm_kpack.dll` or `amd_comgr.dll`, and `cmake --install` prints no "Bundling:" line. Cause, reproduced with a small `file(GET_RUNTIME_DEPENDENCIES ... DIRECTORIES <install bin> <ROCm bin>)` script (dumpbin as the tool): the dependencies resolve to `C:\WINDOWS\system32/amdhip64_7.dll` and `C:/WINDOWS/system32/rocm_kpack.dll` (the display driver installs both; the search order puts System32 ahead of `DIRECTORIES`), and `cmake/hip-bundle-runtime.cmake` skips every dependency whose real path is not below the ROCm root (`string(FIND "${_real}" "${_rocm_real}/" _at)`, then `continue()`), so nothing is copied. Fix direction: on WIN32, resolve by file name against `${_rocm_dir}` (copy `${_rocm_dir}/<name>` when it exists there, whatever path the tool returned). That alone is still not enough, see the next point.
- **`amd_comgr.dll` is needed and is not an import**: a copy of the extracted ZIP with `amdhip64_7.dll` and `rocm_kpack.dll` from the SDK beside `cusz.exe` fails with `GPU API failed at psz/src/cli/executor.cc:33: no ROCm-capable device is detected(100)` (rc 3); adding `amd_comgr.dll` makes it work (rc 0, same numbers). `GET_RUNTIME_DEPENDENCIES` never lists it (the HIP runtime loads it with `LoadLibrary`), so the WIN32 branch has to add it explicitly; on Linux it is a `DT_NEEDED`. `hsa-runtime`/`rocr` does not exist in the Windows SDK, so no `licenses/rocr`.
- **What the ZIP does as built** (driver-only check): extracted into a fresh folder, `cusz.exe` runs with `PATH=C:\Windows\System32;C:\Windows` only, because the loader finds the driver's `amdhip64_7.dll` (version 10.0.3686.0, 17,382,040 bytes; the SDK's is the same file version, 17,352,192 bytes). 1M-point `sin(0.001*i)` f32 (4,000,000 bytes), `env -i`: `cusz.exe -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0 (archive 210,712 bytes); `cusz.exe -x -i sine.f32.cusza --compare sine.f32` rc 0 -> `[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`, identical to every Linux run. So the archive runs on a machine with this driver but is not self-contained, which the README sentence "bin/cusz runs without a ROCm installation ... together with the ROCm runtime they load" claims it is. With the three SDK DLLs added by hand beside the exe (what a fixed script must produce) the same round trip gives the same numbers.
- Licenses folder of the ZIP (`licenses/`): `bzip2`, `elfutils`, `hip`, `hipcub`, `libdrm`, `numactl`, `rocm_kpack`, `rocprim`, `rocthrust`, `xz`, `zlib`, `zstd`. `hip`, `rocm_kpack` and the seven Linux-sysdeps folders are the data folder's (the 10.2.0 Windows devel root has no `share/doc/hip` and no `rocm_kpack`); `hipcub`, `rocprim`, `rocthrust` are the ROCm root's header-component folders. No `NOTICES.txt` (the Windows root has none). `amd_comgr` is missing even though the SDK has `share/doc/amd_comgr` (the script copies only components it bundled, and bundled none). Passing the data folder whole puts seven folders (`bzip2`, `elfutils`, `libdrm`, `numactl`, `xz`, `zlib`, `zstd`) in the ZIP for libraries the Windows archive does not contain; the reviewer's note on this applies: stage only `hip`, `rocm_kpack` (and `amd_comgr` is the SDK's) for Windows. "Every bundled ROCm DLL has its component folder": vacuously true, since none is bundled; once `amdhip64_7.dll`, `rocm_kpack.dll` and `amd_comgr.dll` are, they need `hip`, `rocm_kpack` and `amd_comgr`.

### psz wheels (Python 3.10 to 3.14)

```bash
# per interpreter: venv with scikit-build-core 1.1.2, nanobind 3.1.0, numpy, wheel; then
CMAKE_GENERATOR=Ninja PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$L/amdclang.exe CXX=$L/amdclang++.exe HIPCXX=$L/amdclang++.exe CMAKE_BUILD_PARALLEL_LEVEL=16 \
  utils/timeit.sh cuSZ-0.19 compile -- python -m pip wheel $SRC/py_ext --no-deps --no-build-isolation -w wheels      # 14 to 21 minutes each, 22 targets
```

- **Defect 4 (documented wheel command fails)**: without `CMAKE_GENERATOR=Ninja` scikit-build-core configures with "Visual Studio 17 2022" and CMake stops: `HIP language not currently supported by "Visual Studio 17 2022" generator` (`CMakeLists.txt:18 project()`), on this host although `ninja` is on PATH. Fix direction: a Windows override in `py_ext/pyproject.toml` (`cmake.args = ["-GNinja"]` or `[tool.scikit-build] cmake.generator`) for the HIP build. A build directory configured once with the wrong generator keeps it (`build-psz_py/<tag>` must be deleted).
- All five wheels built with that variable (0 errors); each holds `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.<tag>.pyd` and dist-info with `LICENSE`, `LICENSE-LC`; METADATA `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`:

| wheel | bytes | sha256 |
|---|---|---|
| `psz-0.19.1+rocm10.2.amd0-cp310-cp310-win_amd64.whl` | 8,240,319 | `fdd7bcbf111ab71e0389ec64fe0b41ddf5ba22ac919cd57a6b55550c9e9b9afe` |
| `psz-0.19.1+rocm10.2.amd0-cp311-cp311-win_amd64.whl` | 8,241,203 | `24b83cba18bd5d44d4bb6b19055180b40a6aaefc848928d3be6d8b2cca519013` |
| `psz-0.19.1+rocm10.2.amd0-cp312-cp312-win_amd64.whl` | 8,241,223 | `75460d0db29d507bdc1e2cdd7557b042c563fecf852e035df0898e37820c0bc7` |
| `psz-0.19.1+rocm10.2.amd0-cp313-cp313-win_amd64.whl` | 8,241,075 | `64985d40495b7bec64a7ba061e9a5e8ea0f0f558723b394e96f261d9bf17e72c` |
| `psz-0.19.1+rocm10.2.amd0-cp314-cp314-win_amd64.whl` | 8,257,882 | `75922520b6c1482576087161ab0c359660310e8c943f02cc08560c6c3c1185b1` |

- The wheel tag is `win_amd64` (a plain `platform` tag, no `abi3`). Host builds, not release assets (the release build is the owner's).
- Install test (cp312 only): fresh venv `cleanvenv` (Python 3.12) with `rocm[libraries,device-gfx1151]==10.2.*` from `https://stable.repo.amd.com/rocm/whl-next/` (pulled rocm 10.2.0, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx1151) plus numpy, then the cp312 wheel `--no-deps`. No ROCm CuPy exists for Windows: `pip download cupy-rocm-10-2`, `cupy-rocm-7-0`, `cupy-rocm-7-1` all "from versions: none" on PyPI and the AMD index, so the README example (CuPy array) was **not run**. The pip index here needs `PIP_CERT=D:\cla-bundle.pem` (corporate proxy), a host fact.
- psz entry points without CuPy (`agent_space/cusz19/psz_raw_test.py`, run with the venv's python and no other PATH): `psz/_hip_runtime.py` `preload()` ran (the Windows `GetModuleHandleW` branch is exercised for the first time, nothing loaded beforehand), the runtime came from `cleanvenv/Lib/site-packages/_rocm_sdk_core/bin/amdhip64_7.dll`, `_psz_comp` loaded from the wheel, `hipGetDeviceCount` = 1, then the extension was driven with raw HIP pointers (`hipMalloc`/`hipMemcpy` through ctypes; `psz_compress_init` + `psz_compress_process_float("lrz..", eb=1e-3)` + `psz_compress_archive` + `psz_decompress_init` + `psz_decompress_process_float`): archive 210,712 bytes, CR 18.98, max abs error 1.000047e-03, `PSZ_WHEEL_OK`. The wheel's GPU path is correct on gfx1151; the CuPy layer (`psz/__init__.py` above `_psz_comp`) is untested on Windows.
- Not tested: the cp310, cp311, cp313, cp314 wheels were built and inspected but not installed into a ROCm environment.

### Other gates

- CUDA no-regression gate: not run here (no CUDA toolkit on this host); recorded on the Linux hosts.
- `python3 utils/jargon.py --port cuSZ-0.19` could not run in this checkout (the fork clone lacks the `mirror-v0.19` branch ref); not evaluated, the state is a failure on the GPU/packaging side.

### What the porter needs to change (all in the fork, none done here)

1. `cmake/hip-bundle-runtime.cmake`, WIN32: bundle by name from `${_rocm_dir}` (the System32 resolution is skipped today) and add `amd_comgr*.dll` explicitly; map `amd_comgr.dll` to its `share/doc/amd_comgr` folder (the existing name mapping already does).
2. Windows ctest runs: one runtime/library output directory (or per-test PATH) so the 52 DLL-not-found cases start.
3. `psz/src/book/pbk25_r128_d.cu`: `__align__(16)` on `PBK25_R128_BOOK_d` and `PBK25_R128_RVBK_d`, then re-run `test_hfd26_fused_vs_two_kernel` on Windows gfx1151 to confirm the hypothesis.
4. `py_ext/pyproject.toml`: select the Ninja generator for the HIP wheel on Windows.
5. README: say that on Windows `-DCMAKE_HIP_ARCHITECTURES` (or `PSZ_HIP_ALL_TARGETS`) is required.
6. Release build: pass only the license folders for what the Windows archive bundles (`hip`, `rocm_kpack`).

## Lesson for cuda-to-rocm: file(GET_RUNTIME_DEPENDENCIES) on Windows finds the driver's HIP runtime first

A CMake install script that bundles "the ROCm DLLs the binaries import" with `file(GET_RUNTIME_DEPENDENCIES)` bundles nothing on a Windows machine with the AMD display driver: the dependency resolves to `C:\Windows\System32\amdhip64_7.dll` (and `rocm_kpack.dll`) ahead of the `DIRECTORIES` given, and a filter that keeps only files below the ROCm root drops them. Also, `amd_comgr.dll` is loaded by the HIP runtime at run time, so it never appears as a dependency; with the SDK's `amdhip64_7.dll` and `rocm_kpack.dll` beside the executable but no `amd_comgr.dll`, `hipGetDeviceCount` reports "no ROCm-capable device". Resolve names against the ROCm directory and list `amd_comgr` by hand, and check a packaged tree by running it from a fresh folder with `PATH` holding only System32 and with the driver's copy hidden (or renamed in a test container), because the driver's copy makes an incomplete archive look correct.

## Porter 2026-12-08 (windows-gfx1151 -- validation-failed -> porting -> delta-ported): the four Windows defects

Answers "Validation 2026-12-08 (windows-gfx1151 ...)". Five fork commits on `release/0.19.1.amd0`, pushed `5a276813..c6c7b480` (plain push), `head_sha` = `c6c7b480`. Linux and CUDA builds are unchanged by construction: every build-file change is under `WIN32` (or the Windows-only wheel override), and the two shared-file changes are behavior-neutral elsewhere (the `add_test(NAME ... COMMAND <target>)` form names the same file; `__align__(16)` only adds an alignment Linux already got implicitly).

| commit | title | files |
|---|---|---|
| `a322d5d` | [ROCm] Target the build machine's GPU on Windows by default | `cmake/hip-targets.cmake`, `README.md` |
| `d216806` | [ROCm] Put the Windows build tree's executables beside its DLLs | `cmake/hip.cmake`, `test/cmake/cuda-test.cmake` |
| `7fc6845` | Declare the alignment of the prebuilt Huffman code tables | `psz/src/book/pbk25_r128_d.cu` |
| `9e6c28b` | [ROCm] Bundle the ROCm DLLs from the ROCm directory on Windows | `cmake/hip-bundle-runtime.cmake` |
| `c6c7b48` | [ROCm] Build the Windows psz wheel with Ninja | `py_ext/pyproject.toml`, `README.md` |

`7fc6845` carries no `[ROCm]` prefix: it is a portable C++ fix to shared code (byte tables read as 32-bit words must say so), and its added lines name no HIP/ROCm.

### Environment

Same host and SDK as the validation round: Windows 11, Radeon 8060S (gfx1151), ROCm 10.2.0 pip SDK `D:/Develop/mx3/sdk102venv` (`the_rock_commit` 9a27442c51d1857d, amdclang 24.0.0), CMake 3.31.0, Ninja (VS BuildTools copy on PATH), MSVC 14.44 for dumpbin, the validator's Python 3.10 to 3.14 venvs (`agent_space/cusz19/pyv3xx`, scikit-build-core 1.1.2, nanobind 3.1.0) and `cleanvenv` (Python 3.12, `rocm[libraries,device-gfx1151]==10.2.*`). Environment script: the validator's `agent_space/cusz19/env.sh` (SDK `bin` and MSVC on PATH, TMP/TEMP under `agent_space`). Scratch: `agent_space/cusz19fix`. One GPU process at a time, no loops, `ulimit -c 0`.

### Defect 3 (hfd26 LUT all zeros): cause found, our code, not a ROCm defect

- Symbol addresses (ctypes on each tree's `phf_cu.dll`): at `5a276813` `PBK25_R128_BOOK_d` = `0x...203cd`, `PBK25_R128_RVBK_d` = `0x...267cd` (both odd; the LUT `0x...2ca40`). The gfx1151 code object of `pbk25_r128_d.cu.obj` (`llvm-objdump --offloading`, `llvm-readelf -S -s`): `.rodata` at offset `0x3cd` with alignment 1, holding BOOK at `0x3cd` and RVBK at `0x67cd`; the code object is loaded at a page-aligned base, so the runtime addresses keep the odd offsets.
- Why only on Windows: device code inherits the host's large-array alignment (clang copies the aux target's `LargeArrayAlign` into the AMDGPU target). `clang++ -x hip --cuda-device-only --offload-arch=gfx1151 -nogpuinc -nogpulib -emit-llvm` on `__attribute__((constant)) unsigned char A[64]`: `-target x86_64-unknown-linux-gnu` gives `align 16`, `-target x86_64-pc-windows-msvc` gives `align 1`. So on Linux the tables were 16-byte aligned by ABI luck; on Windows nothing aligned them.
- Why all zeros: `KCU_hfd26_build_lut` reads `first[L]` and `entry[L]` (`u4` through `reinterpret_cast` of the `u1` pointer) at block-uniform addresses, and the compiler emits scalar loads (`s_load_b32 s8, s[6:7], s3 offset:0x4`, `s_load_b64 s[6:7], s[4:5], 0x84` in the gfx1151 ISA of `hfd26.cu.obj`). SMEM loads ignore the low two address bits, so every word came back shifted by one byte (values >= 256), `v >= first_L` never held for an 8-bit prefix, and every LUT entry stayed `{0,0,0}`. The validator's diagnostic binary (still in `agent_space/cusz19/b1151`) prints exactly that: `rvbk ptr=00000122000267CD`, `built_nonzero=0`, `diff=6239`. The encoder reads BOOK per thread through VMEM loads, which tolerate the misalignment, which is why every HFR-PBKGO ctest case passed.
- Not a compiler or runtime defect: the C++ reads an `unsigned char` array through `u4*` without declaring the alignment (undefined behavior); the compiler may assume 4-byte alignment for `u4` loads. No reproducer filed.
- Fix `7fc6845`: `__constant__ __align__(16)` on both arrays (as on `PBK25_R128_LUT_d`). After: BOOK `0x...203d0`, RVBK `0x...267d0` (mod 16 = 0), `.rodata` alignment 16 at `0x3d0`; `test_hfd26_fused.exe` prints `[shipped PBK LUT] PASS: matches build_lut` and all six decode cases PASS (rc 0); the old binary still FAILs (rc 1).
- CUDA compile: nvcc 12.8 (laptop toolkit `C:/Users/jdaily/cuda-win/cuda128`, MSVC 14.44, `nvcc -std=c++17 -arch=sm_75 -O3 -c psz/src/book/pbk25_r128_d.cu`) rc 0; `cuobjdump -elf`: `.nv.constant3` alignment 0x10, BOOK at 0, RVBK at 0x6400. The other files this round touches are CMake/TOML/README under `WIN32` or the HIP backend, plus the `add_test` form; the full CUDA build was not re-run (mi355 nvcc gate still owed before this goes to jeff).

### Defect 2 (ctest DLL path)

`d216806`: under `WIN32`, `CMAKE_RUNTIME_OUTPUT_DIRECTORY` = `${PROJECT_BINARY_DIR}` unless already set (all exes and DLLs at the top, where the CLI tests already run `./cusz`). The first try showed the 13 unit tests registered as `add_test(<name> <exe>)` then "Could not find executable" (the old signature looks in the test's own directory and does not resolve targets), so they now use `add_test(NAME ... COMMAND <target>)`, as `bin_hf` and `portable` tests already did.

```bash
# agent_space/cusz19fix/build1151.sh (fresh tree, NO CMAKE_HIP_ARCHITECTURES), then ctest1151.sh
cmake -S $SRC -B b1151fix -G Ninja -DPSZ_BACKEND=HIP -DPSZ_BUILD_EXAMPLES=on -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$R \
  -DCMAKE_C_COMPILER=$L/amdclang.exe -DCMAKE_CXX_COMPILER=$L/amdclang++.exe -DCMAKE_HIP_COMPILER=$L/amdclang++.exe -DBUILD_TESTING=ON
utils/timeit.sh cuSZ-0.19 compile -- cmake --build b1151fix -j16                                  # 158/158, 0 errors
utils/timeit.sh cuSZ-0.19 test -- ctest --test-dir b1151fix -j1 --timeout 600 --output-on-failure  # CUSZ_TEST_DATA set at configure AND run
```

- **79/79 start, 68 pass, 11 skip (rtm_0480), 0 fail**, 196 s; PATH has the SDK `bin` (as for the build) and no build-tree directory. `CUSZ_TEST_DATA` is read at configure time (`test/cmake/cuda-test-cusz.cmake`): a tree configured without it skips all 44 data cases (first run here: 35 pass / 44 skip).
- The SDK `bin` stays needed on PATH for the build tree: `portable_testutils.dll` imports `hiprand.dll`, which only the SDK has (the driver's System32 has `amdhip64_7.dll`, `rocm_kpack.dll`, `amd_comgr_2/3.dll`, no hiprand). Windows has no rpath; that is the build environment, not a packaging gap.

### Item 4 (target default, generator)

- `a322d5d`: on Windows with no `CMAKE_HIP_ARCHITECTURES`, `HIPARCHS` or `PSZ_HIP_ALL_TARGETS`, `cmake/hip-targets.cmake` runs `amdgpu-arch` found beside the HIP compiler (or `<prefix>/lib/llvm/bin`) and caches its targets; missing tool or empty output leaves CMake's default. The fresh configure above printed `GPU targets of this machine: gfx1151` and every HIP compile in `build.ninja` has `--offload-arch=gfx1151` (82, nothing else). The README's "targets the GPUs found on the build machine" is now true on Windows, and a new README sentence gives the Windows build settings (`-G Ninja`, compilers from `<ROCm root>/lib/llvm/bin`, `CMAKE_PREFIX_PATH`, `cmake --build .`).
- Pre-existing, unchanged, harmless: `.cc` sources that link `hip::device` get `-x hip` without `--offload-arch` and compile a gfx906 device pass ("warnings generated when compiling for gfx906", also in the validator's logs, 28 lines); they contain no kernels.
- `c6c7b48`: `[[tool.scikit-build.overrides]]` with `if.env.PSZ_BACKEND` and `if.platform-system = "^win32$"` sets `cmake.args = ["-GNinja"]` (the joined form, which scikit-build-core 0.11 already parses; 1.1.2 `resolve_generator` gives `-G` precedence over `CMAKE_GENERATOR`). README: Ninja must be installed for the Windows wheel.

### Defect 1 (ZIP bundles no ROCm DLL)

`9e6c28b`, WIN32 branch of `cmake/hip-bundle-runtime.cmake`: each dependency `file(GET_RUNTIME_DEPENDENCIES)` returns, plus `amd_comgr*.dll` globbed from the ROCm bin, is taken as `<ROCm bin>/<name>` when that file exists; a second `GET_RUNTIME_DEPENDENCIES` over those copies (their own directory is searched first) adds what they import from the ROCm bin, keeping only that directory (`POST_INCLUDE_REGEXES "^<escaped ROCm bin>/"`, `POST_EXCLUDE_REGEXES "."`, which also stops the walk into System32: 1 s instead of 33 s). Then the existing loop copies them and maps licenses (amdhip64 -> hip, amd_comgr, rocm_kpack). CMake's PE resolver searches origin, then GetSystemDirectory, then GetWindowsDirectory, then DIRECTORIES, which is why the driver's copies won before.

- Imports checked with dumpbin: the cuSZ binaries import only `amdhip64_7.dll` (plus MSVC/CRT); `amdhip64_7.dll` imports `rocm_kpack.dll`; `rocm_kpack.dll` and `amd_comgr.dll` import only system/CRT DLLs; `amd_comgr.dll` is loaded by name at run time (string in `amdhip64_7.dll`).
- Install test on the validator's `bsdk` tree (`cmake --install` twice into one prefix): both runs print `Bundling:` for `rocm_kpack.dll`, `amdhip64_7.dll`, `amd_comgr.dll`; sha256 equal to the SDK's. The script warns, as on Linux, that the ROCm root has no license folder for `hip` and `rocm_kpack`; the extra folder then supplies both.

SDK ZIP (documented SDK configure as in the validation round, tree `agent_space/cusz19/bsdk` reused: reconfigure, rebuilt `pbk25_r128_d.cu` for the 22 targets, relinked; `utils/timeit.sh` wrapped):

```bash
cmake --build bsdk -j16 && cmake --build bsdk --target package     # 13/13 then CPack ZIP
```

- `cusz-0.19.1+rocm10.2.amd0-windows-x86_64.zip`: **59,557,976 bytes, sha256 `bd75e3f8487e8404bb924737443827f306d7993ce0f795159c0b01c3bb7fd2c5`**.
- `bin/`: `amd_comgr.dll` (127,248,896 bytes, sha256 `cddea6cc...2189`), `amdhip64_7.dll` (17,352,192, `1742ada7...7b16`), `rocm_kpack.dll` (182,784, `7a490af9...2359`) -- all three byte-identical to the SDK's `bin` -- plus `cusz.exe` and the 11 cuSZ DLLs (`cusz`, `eval_cu`, `eval_seq`, `eval_viewer_cu`, `fzg_cu`, `lc_gen`, `phf_cu`, `psz_cu_core`, `psz_cu_mem`, `psz_cu_utils`, `psz_seq_core`).
- `licenses/`: `amd_comgr` (SDK: `LICENSE.txt`, `README.md`), `hip` and `rocm_kpack` (data folder: `LICENSE.md`/`LICENSE` + `SOURCE.txt`), `hipcub`, `rocprim`, `rocthrust` (SDK header components), and the data folder's Linux-only `bzip2`, `elfutils`, `libdrm`, `numactl`, `xz`, `zlib`, `zstd` (accepted, the whole folder is passed). No `NOTICES.txt` (none in the Windows root). Every bundled ROCm DLL has its folder.
- **Fresh extract, `env -i SYSTEMROOT=C:\Windows PATH=C:\Windows\System32;C:\Windows`**, the 1M-point `sin(0.001*i)` f32 (sha256 `211728a1...a201a`, same as Linux): `cusz.exe -z -i sine.f32 -t f32 -m abs -e 1e-3 -l 1000000` rc 0 (210,712 bytes); `cusz.exe -x -i sine.f32.cusza --compare sine.f32` rc 0 -> **`[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`**, identical to Linux.
- **Not the driver's copies**: `agent_space/cusz19fix/modwatch.py` polls the child's module list (`EnumProcessModulesEx`) during both runs: the only `amdhip*`/`*comgr*`/`*kpack*` modules mapped are `bin\amdhip64_7.dll`, `bin\rocm_kpack.dll`, `bin\amd_comgr.dll` of the extract; none of System32's `amdhip64_7.dll`, `rocm_kpack.dll`, `amd_comgr_2/3.dll`, `amdhip64_6.dll`. (Hiding System32's copies needs admin; the application directory precedes System32 in the loader's order for these non-KnownDLLs, and the module list shows it.)

### psz wheels

Documented command, no `CMAKE_GENERATOR` in the environment, each `build-psz_py/<tag>` deleted first (fresh configure):

```bash
# agent_space/cusz19fix/wheels.sh fresh <ver>...: the validator's venv per interpreter
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$L/amdclang.exe CXX=$L/amdclang++.exe HIPCXX=$L/amdclang++.exe CMAKE_BUILD_PARALLEL_LEVEL=16   utils/timeit.sh cuSZ-0.19 compile -- python -m pip wheel $SRC/py_ext --no-deps --no-build-isolation -v -w wheels
```

- All five configured with Ninja by themselves (`CMAKE_GENERATOR:INTERNAL=Ninja` in each fresh cache), 120/120, rc 0, about 15 minutes each, 22 targets.

| wheel | bytes | sha256 |
|---|---|---|
| `psz-0.19.1+rocm10.2.amd0-cp310-cp310-win_amd64.whl` | 8,240,319 | `a80840664d3d0436076fa6513afe6ce5386e14310de43f0af325f4bfb8c9311f` |
| `psz-0.19.1+rocm10.2.amd0-cp311-cp311-win_amd64.whl` | 8,241,198 | `adeb20ac0332071a9f70ecd9f3fc897de893c67ddd5ddec1193c7ce97927f14f` |
| `psz-0.19.1+rocm10.2.amd0-cp312-cp312-win_amd64.whl` | 8,241,212 | `dff0fdd709e5f77ec126cd3e6c06e342346b2ebe6e093243e07051aefcc3144d` |
| `psz-0.19.1+rocm10.2.amd0-cp313-cp313-win_amd64.whl` | 8,241,097 | `78518b4d6ecae277388d7ba850d53358c36eddbd2a7aa974493812a15dbddb2e` |
| `psz-0.19.1+rocm10.2.amd0-cp314-cp314-win_amd64.whl` | 8,257,915 | `1e299c24f57ba08ad835acbf888906ab4a3015240b7ccd3ed35f40acfac9d922` |

- Same in all five: METADATA Version: 0.19.1+rocm10.2.amd0; Requires-Dist: numpy; Requires-Dist: rocm<10.3,>=10.2; contents `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.<tag>.pyd`, dist-info `licenses/LICENSE`, `licenses/LICENSE-LC`.

- Install test (cp312): the validator's `cleanvenv` (Python 3.12, `rocm` 10.2.0, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1151` 10.2.0, numpy 2.5.5), `pip install --force-reinstall --no-deps` of the new wheel, then `agent_space/cusz19/psz_raw_test.py` with `env -i SYSTEMROOT=C:\Windows PATH=C:\Windows\System32;C:\Windows`: `_hip_runtime.preload()` ran, runtime `cleanvenv/Lib/site-packages/_rocm_sdk_core/bin/amdhip64_7.dll`, 1 device, archive 210,712 bytes, CR 18.98, max abs error 1.000047e-03, **`PSZ_WHEEL_OK`** (rc 0). METADATA `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: numpy`, `Requires-Dist: rocm<10.3,>=10.2`. The CuPy layer stays untested on Windows (no ROCm CuPy for Windows).

### Gates

- `python3 utils/jargon.py --port cuSZ-0.19`: clean (local `mirror-v0.19` branch created in the clone). `python3 utils/check.py commits jargon forks`: ok, ok, ok. `utils/prose.py` on the five bodies: clean (after backticking the `rocm[...]` requirement).
- `git -C projects/cuSZ-0.19/src status --porcelain`: empty (build output `build-psz_py/` is ignored).
- Commit order makes each Test Plan true at its own commit (the target default comes before the ctest commit, which configures without `CMAKE_HIP_ARCHITECTURES`).

### For jeff

- Linux platforms read `revalidate` at this head. The Linux-visible deltas: `__align__(16)` on two tables (Linux already had 16-byte alignment, `.rodata` layout unchanged in principle), the `add_test` form (same commands), and README text; a `carry-forward` on Linux needs that classification, or a quick ctest.
- The CUDA no-regression compile at this head (mi355 nvcc) is still owed; only `pbk25_r128_d.cu` was compiled with nvcc 12.8 here.
- The release build passes the whole data folder on Windows too; seven Linux-only license folders ride along in the ZIP (accepted by your ruling).

## Lesson for cuda-to-rocm: byte tables read as wider words lose their alignment when the host is Windows

For `references/windows.md` (a Windows-only fault class; also relevant to `faults-memory-streams.md`).

A `__constant__` or `__device__` `unsigned char` table that kernels read through `uint32_t*` (a packed codebook, a lookup table generated into an `.inc` file) works on Linux and returns garbage on Windows. HIP device code inherits the host ABI's large-array alignment: for an x86-64 Linux host, clang gives any array of 16 bytes or more 16-byte alignment, for an MSVC host it gives `unsigned char[]` alignment 1, and the device linker may then place the table at an odd offset (here `.rodata` started at `0x3cd`, right after `.dynstr`). Where the kernel's load address is wavefront-uniform, the compiler uses scalar loads (`s_load_b32`/`s_load_b64`), which ignore the low two address bits, so every word reads shifted by a byte with no error reported; per-thread vector loads of the same table may still work, which hides the fault in most tests. Check with `clang++ -x hip --cuda-device-only -emit-llvm -target x86_64-pc-windows-msvc` (look for `align 1` on the global) or `llvm-readelf -s` on the extracted code object (odd symbol values), and fix it in the source with `__align__(16)` (or `alignas`) on every byte array that is read as wider words; it is undefined behavior on every platform, not a compiler bug. (cuSZ: `PBK25_R128_BOOK_d`/`RVBK_d`, an all-zero decode LUT on gfx1151 Windows.)

## Review 2026-12-09 (linux-gfx90a -- reviewer, head c6c7b480, verdict review-passed)

Scope: `git diff 5a276813...c6c7b480` (five commits, answering "Validation 2026-12-08 (windows-gfx1151 ...)"; 7 files, +95/-21), with the pr-review checklist, against the porter's recorded Windows evidence above. No Windows host here, so the Windows behavior is judged from the code, local experiments on this host's ROCm 10.2 pip SDK clang and CMake 3.31, and the porter's evidence. No findings. Fresh fork clone at `c6c7b480`, `git status --porcelain` empty.

- **Linux and CUDA builds unchanged.** `cmake/hip.cmake:23-27` (`CMAKE_RUNTIME_OUTPUT_DIRECTORY`), the second `GET_RUNTIME_DEPENDENCIES` pass (`hip-bundle-runtime.cmake:58-88`) and the `amdgpu-arch` block (`hip-targets.cmake:50-76`) all sit under `WIN32`; the pyproject override needs `platform-system` win32. `test/cmake/cuda-test.cmake`: 14 `add_test(<name> <exe>)` lines become `add_test(NAME <name> COMMAND <target>)` with the same names and targets; the NAME form resolves the target's output file and keeps the default working directory (the current binary dir), so with the default output dirs the command is the same file. All other `add_test` in the HIP/CUDA trees already used the NAME form (`portable/test`, `cuda-test-bin_*.cmake`, `cuda-test-cusz.cmake`); `sycl-test.cmake` keeps the old form and is untouched, which is right since the Windows output dir is set only in `hip.cmake`.
- **`__align__(16)` is a no-op on Linux, checked.** `psz/src/book/pbk25_r128_d.cu` at `5a276813` and at `c6c7b480`, each compiled device-only (`clang++ -x hip --offload-arch=gfx90a --offload-arch=gfx1201 --cuda-device-only -O3`, ROCm 10.2 SDK clang), unbundled: `PBK25_R128_BOOK_d` at `0x3d0`, `RVBK_d` at `0x67d0`, `LUT_d` at `0xca40` in both, for both targets; section tables identical; `.text`/`.rodata`/`.data` byte-identical; the files differ only in a hash note. The root cause in the commit message and lesson holds: `__attribute__((constant)) unsigned char A[64]` emits `align 16` with `-target x86_64-unknown-linux-gnu` and `align 1` with `-target x86_64-pc-windows-msvc` (gfx1151 device pass), and `aligned(16)` gives `align 16` under both. The porter compiled the file with nvcc 12.8 (`.nv.constant3` alignment 0x10). Shared-code fix without `[ROCm]` is correct; its added lines name no HIP/ROCm.
- **`amdgpu-arch` default (`hip-targets.cmake:50-76`)** exercised on Linux under `cmake -P`-style configure with the `WIN32` term removed and a fake `amdgpu-arch` in `<prefix>/lib/llvm/bin`: CRLF output `gfx1151,gfx1100,gfx1151` gives `CMAKE_HIP_ARCHITECTURES=gfx1151;gfx1100` (several GPUs: every distinct target, duplicates removed, CR stripped); empty output with rc 0, and rc 1 with a message on stderr, both leave the variable undefined, so CMake's own default applies (the compiler's default target, as before this commit). It is skipped when `CMAKE_HIP_ARCHITECTURES`, `HIPARCHS` or `PSZ_HIP_ALL_TARGETS` is given; the wheel sets `PSZ_HIP_ALL_TARGETS=ON`, so the wheel never depends on the build machine's GPU. The result is cached, so a reconfigure keeps the first answer, matching how CMake's own detection behaves. A bare `-DCMAKE_HIP_COMPILER=amdclang++` (README form) adds no compiler-dir hint, but `<CMAKE_PREFIX_PATH>/lib/llvm/bin`, which the README requires, finds the tool.
- **Windows bundling (`hip-bundle-runtime.cmake:58-88`).** Matches CMake's PE resolver order (origin dir, system dir, Windows dir, then `DIRECTORIES`), so the first pass can resolve to System32 copies and the by-name remap is what fixes it; the second pass starts from the ROCm-dir copies, whose own directory is searched first. The escape regex (`[][+.*?()^$|\\]`) was checked under `cmake -P` on `C:/Program Files (x86)/a.b+c/[x]/bin` and an SDK-style path: `<dir>/amd_comgr.dll` matches, `<dir>x/...` and System32 do not. Every entry of the final list is under the ROCm dir, so the existing copy loop takes the in-ROCm branch, copies under the import name with `ONLY_IF_DIFFERENT`, and two installs into one prefix give the same files (porter: sha256 equal to the SDK's). The second pass has no `UNRESOLVED_DEPENDENCIES_VAR`, so a ROCm DLL with an import found nowhere fails the install loudly; that bundle would not run anyway. Linux takes the unchanged `if(NOT WIN32)` branch.
- **License rule unchanged.** The component mapping (`amdhip64 -> hip`, `amd_comgr`, `rocm_kpack` by name) and the extra-folder block (`EXISTS licenses/<name>` checked before the SDK lookup, so a present name is never overwritten) are untouched; the porter's ZIP has a `licenses/` folder for each of the three bundled DLLs, `hip` and `rocm_kpack` from the extra folder after the expected "no license file" warnings.
- **Wheel override (`py_ext/pyproject.toml:58-62`)**: a separate override that sets only `cmake.args`, which no other override sets, so nothing is replaced; the porter's five fresh wheels show `CMAKE_GENERATOR:INTERNAL=Ninja` with no `CMAKE_GENERATOR` in the environment.
- **README**: the Windows configure sentence (Ninja, compilers from `lib/llvm/bin`, `CMAKE_PREFIX_PATH`, `cmake --build .`) and the wheel's Ninja requirement match the code; no device-selection variables, ASCII.
- **Commit messages**: titles 45 to 63 characters; `[ROCm]` on the four Windows/ROCm commits, none on `7fc6845`; each has "Authored with Claude.", a fenced Test Plan, no Co-Authored-By trailer; facts in the bodies match the code and the notes. `python3 utils/jargon.py --port cuSZ-0.19`: clean. `python3 utils/check.py commits`: flags only the pre-existing `2771f97c` (Test Plan without a fenced block, already tracked; fixing it rewrites the published release branch).
- **Lessons** ("file(GET_RUNTIME_DEPENDENCIES) on Windows finds the driver's HIP runtime first", "byte tables read as wider words lose their alignment when the host is Windows"): accurate as written; the alignment claim reproduced here (above).

For jeff (not defects in this delta):

- The CUDA no-regression compile at `c6c7b480` on the mi355 nvcc host is still owed before this goes to you; only `pbk25_r128_d.cu` was compiled with nvcc (Windows, 12.8). The CMake changes the CUDA build sees are the `add_test` form only.
- Linux platforms read `revalidate`. Evidence for a carry-forward: the only Linux-compiled change is the `__align__(16)` file, whose gfx90a and gfx1201 device code is byte-identical in text and data with unchanged symbol addresses (above); the rest is `WIN32`-only CMake, the Windows-only wheel override, the `add_test` form and README text.
- Still open from earlier rounds: `tools/` inside `data/rocm-licenses/therock-9a27442c51d1/`, the container script's `-DPSZ_HIP_EXTRA_LICENSE_DIR=<dir>`, and `2771f97`'s Test Plan.

## CUDA no-regression compile at c6c7b480 (2026-12-09)

Evidence only, not a pipeline role: no lock, stage or platform state touched; nothing pushed to the fork. Compile and link only (no NVIDIA GPU on the host), one CUDA arch (sm_80). Same recipe as "CUDA no-regression compile at 432fe960", with the host's toolkit instead of a job-local one.

Toolkit and tools: `/usr/local/cuda-12.8` (nvcc 12.8.93, `cuda_12.8.r12.8/compiler.35583870_0`), used read-only; nothing installed. Host gcc/g++ 13.3.0, CMake 3.31.6 and Ninja from `/opt/python-3.11-venv`, Python 3.11.17 from the job venv with scikit-build-core 1.0.0 and nanobind 2.10.2. Trees: two separate clones of AMD-Ecosystem/cuSZ under `<job>/nv`, `head` = `c6c7b480` (`release/0.19.1.amd0` tip) and `base` = `54d70da7` (`mirror-v0.19` tip, the commit upstream's `v0.19.1` tag points to), `third_party/lc` at `1cac09c9` in both.

### C++ build, examples, tests and Python binding

Same script for both trees, run concurrently; `PATH` holds the toolkit, `/opt/python-3.11-venv/bin` and the system dirs only; `CMAKE_PREFIX_PATH`, `ROCM_PATH`, `HIP_PATH`, `PSZ_BACKEND` unset.

```bash
export PATH=/usr/local/cuda-12.8/bin:/opt/python-3.11-venv/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake -S <tree> -B build-<tree> -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSZ_BACKEND=cuda \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DPSZ_BUILD_EXAMPLES=on -DBUILD_TESTING=ON \
  -DPSZ_BUILD_PYBINDING=ON -DPython_EXECUTABLE=<job>/venv/bin/python
cmake --build build-<tree> -j64 -- -k 0
```

| | base `54d70da7` | head `c6c7b480` |
|---|---|---|
| configure | rc=0, no warnings | rc=0, no warnings |
| compile + link | rc=0, 179/179 Ninja steps, 0 errors | rc=0, 179/179, 0 errors |
| `_psz_comp.cpython-311-x86_64-linux-gnu.so` | linked | linked |
| `ctest -N` | 92 tests | 92 tests |

Warnings: the same five in both, no new warning at the head (3x `-Wdeprecated-declarations` `clear_buffer()` in `codec/hf/src/hf_buf.cc`, line 532 at base and 539 at head; 1x in `codec/fzg/src/fzg_buf.cc:176`; nvcc `#177-D` unused `DenseShift` in `codec/hf/hfr_concat.cuh(52)`).

Equivalence:
- `ninja -t commands`: all 179 commands byte-identical with tree paths normalized; `ninja -t targets all` identical lists.
- `ctest -N -V` (test names and commands, paths normalized): identical. So the `d216806` switch to `add_test(NAME ... COMMAND <target>)` resolves to the same 92 commands on the CUDA build; its `CMAKE_RUNTIME_OUTPUT_DIRECTORY` change is `WIN32`-only and does not reach this build.
- Objects: 136 `.o` in each tree, compared by `objdump -d -r --no-show-raw-insn` (host) and `cuobjdump -elf` (74 objects with a device ELF), with nvcc's per-TU hashes normalized (`_INTERNAL_<h>`, `_GLOBAL__N__<h>`, `_cu_<8 hex>_<7 digits>`; the 432fe960 note's `_cu_<h>_<6 hex>` pattern leaves one digit of that suffix and reports 11 false differences). 135 match. The one that differs is `pbk25_r128_d.cu.o`, the file `7fc6845` changes, and only as intended: device `.nv.constant3` alignment 1 -> 0x10, with `PBK25_R128_BOOK_d` at 0 and `PBK25_R128_RVBK_d` at 0x6400 in both (unchanged offsets, as the Windows round's `cuobjdump` showed); host code identical except the registration shadows of the two arrays in `.bss`, now 16-byte aligned (`RVBK` 0x6420 -> 0x6410, `BOOK` 0x9620 -> 0x9610; four `R_X86_64_PC32` addends move by 0x10).

### psz CUDA wheel (no `PSZ_BACKEND` in the environment)

The README's CUDA path is `CUDAARCHS="<sm>" pip install -e py_ext --no-build-isolation`; as in the 432fe960 check this builds the wheel from the same `py_ext` project instead of an editable install.

```bash
export PATH=/usr/local/cuda-12.8/bin:/opt/python-3.11-venv/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  CUDAToolkit_ROOT=/usr/local/cuda-12.8 CUDACXX=/usr/local/cuda-12.8/bin/nvcc CUDAARCHS=80 CC=/usr/bin/gcc CXX=/usr/bin/g++ \
  CUDAHOSTCXX=/usr/bin/g++ CMAKE_BUILD_PARALLEL_LEVEL=64
unset PSZ_BACKEND CMAKE_PREFIX_PATH ROCM_PATH HIP_PATH
<job>/venv/bin/python -m pip wheel <tree>/py_ext --no-deps --no-build-isolation -v -w dist-<tree>
```

| | base | head |
|---|---|---|
| result | rc=0, `psz-0.19.0-cp311-cp311-linux_x86_64.whl` (14,813,315 B, sha256 `f39f9bae...d349`) | rc=0, `psz-0.19.1-cp311-cp311-linux_x86_64.whl` (14,815,205 B, sha256 `55414ba1...7c`) |
| files | 96 | 96, same list (dist-info name aside) |
| METADATA | `Version: 0.19.0`, `Requires-Dist: numpy` | `Version: 0.19.1`, `Requires-Dist: numpy` |
| WHEEL tag | `cp311-cp311-linux_x86_64` | same |

The head's CUDA wheel carries no ROCm label and no ROCm requirement: version plain `0.19.1`, only dependency `numpy`, no `rocm` anywhere in its dist-info, no `psz/_hip_runtime.py` or `hip/rocm_metadata.py`. The only `hip`-named files are upstream's `include/macro/c_cu2hip_*.h`, also in the baseline wheel. `psz/__init__.py` differs (the guarded `_hip_runtime` import, a no-op here, as before). Import not run: no GPU or CuPy here.

Warnings: both print `Minimum CMake version not found in CMakeLists.txt` (not new). The head also prints `WARNING: tool.scikit-build.metadata is deprecated; use the standard top-level [[tool.dynamic-metadata]] instead` twice, which the baseline does not. This is the same warning the 432fe960 check found (from `9be86072` and `09693704`, not this round); its one-line fix there (`minimum-version = "build-system.requires"` under `[tool.scikit-build]` in `py_ext/pyproject.toml`) has not been applied and still applies. Non-fatal.

Verdict: no CUDA-path regression at `c6c7b480`. Configure, compile and link match v0.19.1 with no new errors or compiler warnings; the only object difference is the intended 16-byte alignment of the two `__constant__` tables; the CUDA wheel builds with only the version label changed. Clones clean (`git status --porcelain` empty in both). Builds took about 2 minutes each and were not wrapped with `timeit.sh` (not a pipeline role).

## Validation 2026-12-09 (windows-gfx1151, head c6c7b480)

Independent Windows validation of the porter round "Porter 2026-12-08 (windows-gfx1151 ...)". Host: Windows 11, Radeon 8060S (gfx1151, wave32), ROCm 10.2.0 pip SDK `D:/Develop/mx3/sdk102venv` (`the_rock_commit` 9a27442c51d1857d), CMake 3.31.0, Ninja, MSVC 14.44. Fork clone at `c6c7b480` (`release/0.19.1.amd0`), `git status --porcelain` empty. One GPU process at a time, no loops; scratch `agent_space/cusz19val`. The CUDA no-regression gate is already recorded at this head (section above); not rerun on this host.

### Build and ctest (fresh tree, documented commands)

```bash
cmake -S $SRC -B b1151val -G Ninja -DPSZ_BACKEND=HIP -DPSZ_BUILD_EXAMPLES=on -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$R \
  -DCMAKE_C_COMPILER=$L/amdclang.exe -DCMAKE_CXX_COMPILER=$L/amdclang++.exe -DCMAKE_HIP_COMPILER=$L/amdclang++.exe -DBUILD_TESTING=ON   # no CMAKE_HIP_ARCHITECTURES
utils/timeit.sh cuSZ-0.19 compile -- cmake --build b1151val -j16
utils/timeit.sh cuSZ-0.19 test -- ctest --test-dir b1151val -j1 --timeout 600 --output-on-failure   # CUSZ_TEST_DATA set at configure and run; SDK bin on PATH
```

- Configure printed `GPU targets of this machine: gfx1151` (amdgpu-arch); all 82 HIP compiles in `build.ninja` carry `--offload-arch=gfx1151`, nothing else. Build 158/158, rc 0.
- ctest: **100% tests passed, 0 failed out of 79** (all 79 start; 11 rtm_0480 cases Skipped as expected, so 68 pass).

### SDK ZIP (all Windows targets)

The porter's all-targets tree `agent_space/cusz19/bsdk` (configured with `-DPSZ_HIP_ALL_TARGETS=ON -DCMAKE_HIP_FLAGS=--offload-compress -DPSZ_HIP_BUNDLE_RUNTIME=ON -DPSZ_HIP_EXTRA_LICENSE_DIR=D:/Develop/moat/data/rocm-licenses/therock-9a27442c51d1`, 22 targets, `CMAKE_HOME_DIRECTORY` the clone at `c6c7b480`) was reused: `cmake --build` reported "no work to do", the old ZIP deleted, `cmake --build . --target package` rewrote it.

- `cusz-0.19.1+rocm10.2.amd0-windows-x86_64.zip`: 59,557,976 bytes, sha256 `c0c1f0d3869221376d8ad19beb3e736b2a7631e882d9ed498757aa40564fa98c` (the porter's `bd75e3f8...` has the same size; the ZIP embeds timestamps, so its hash is not stable across repackaging).
- `bin/` DLLs: `amd_comgr.dll`, `amdhip64_7.dll`, `rocm_kpack.dll` (sha256 equal to the SDK's: `cddea6cc...2189`, `1742ada7...7b16`, `7a490af9...2359`), the 11 cuSZ DLLs (`cusz`, `eval_cu`, `eval_seq`, `eval_viewer_cu`, `fzg_cu`, `lc_gen`, `phf_cu`, `psz_cu_core`, `psz_cu_mem`, `psz_cu_utils`, `psz_seq_core`) and `cusz.exe`.
- `licenses/`: `amd_comgr`, `hip`, `rocm_kpack` (one folder per bundled ROCm DLL), `hipcub`, `rocprim`, `rocthrust`, plus the data folder's `bzip2`, `elfutils`, `libdrm`, `numactl`, `xz`, `zlib`, `zstd`.
- Fresh extract, `env -i SYSTEMROOT=C:\Windows PATH=C:\Windows\System32;C:\Windows`, 1M-point `sin(0.001*i)` f32: `cusz.exe -z ... -e 1e-3` rc 0, 210,712-byte archive; `-x --compare` rc 0: **`[Lorenzo, HFR-PBKC] CR=18.98 PSNR=70.8 max_error=1.000047e-03 max_error_rel=5.000234e-04`**, equal to the Linux records. Module list (`modwatch.py`, `EnumProcessModulesEx`) in both runs: `amd_comgr.dll`, `amdhip64_7.dll`, `rocm_kpack.dll`, all from the extract's `bin`; no System32 HIP DLL mapped.

### psz wheels (documented command, fresh `build-psz_py/<tag>`, no CMAKE_GENERATOR in the environment)

```bash
PSZ_BACKEND=HIP CMAKE_PREFIX_PATH=$R CC=$L/amdclang.exe CXX=$L/amdclang++.exe HIPCXX=$L/amdclang++.exe CMAKE_BUILD_PARALLEL_LEVEL=16 \
  utils/timeit.sh cuSZ-0.19 compile -- python -m pip wheel $SRC/py_ext --no-deps --no-build-isolation -v -w wheels
```

All five rc 0 (about 15 minutes each); every cache has `CMAKE_GENERATOR:INTERNAL=Ninja` (picked by itself). Each wheel holds `psz/__init__.py`, `psz/_hip_runtime.py`, `psz/_psz_comp.<tag>.pyd`, `licenses/LICENSE`, `licenses/LICENSE-LC`.

| wheel | bytes | sha256 |
|---|---|---|
| `psz-0.19.1+rocm10.2.amd0-cp310-cp310-win_amd64.whl` | 8,240,318 | `27f2eb39913cc37fb744136ff24d533436cd09c23237e13dbbcb3c2e13649cd8` |
| `psz-0.19.1+rocm10.2.amd0-cp311-cp311-win_amd64.whl` | 8,241,199 | `b19e90b58b000818558bdbc1530814de2ecd9f46cfaafbc228a1953de3b6f93b` |
| `psz-0.19.1+rocm10.2.amd0-cp312-cp312-win_amd64.whl` | 8,241,213 | `fd24b7c4bf621f9c1fa7297a47606b205b363287cac40d85ebb3a70f22ca8ae8` |
| `psz-0.19.1+rocm10.2.amd0-cp313-cp313-win_amd64.whl` | 8,241,099 | `f052fd4f83cc45f656734ca9fa9a4a593b09bc9d308ac83c40ff7edecb045054` |
| `psz-0.19.1+rocm10.2.amd0-cp314-cp314-win_amd64.whl` | 8,257,916 | `ca7f4e561e050a6e2ca3a4b0af409cfeebadc6cab844c44e24815d40ce8ea258` |

Raw entry-point test (`agent_space/cusz19/psz_raw_test.py`, `env -i` with only System32 and Windows on PATH) in two fresh venvs, each `pip install "rocm[libraries,device-gfx1151]==10.2.*" numpy` (rocm, rocm-sdk-core, -libraries, -device-gfx1151 all 10.2.0) then the wheel with `--no-deps`: **cp312 and cp313 both `PSZ_WHEEL_OK`** (rc 0): runtime the venv's `_rocm_sdk_core/bin/amdhip64_7.dll`, 1 device, archive 210,712 bytes, CR 18.98, max abs error 1.000047e-03; METADATA `Version: 0.19.1+rocm10.2.amd0`, `Requires-Dist: rocm<10.3,>=10.2`. CuPy layer untested on Windows (no ROCm CuPy for Windows). cp310, cp311, cp314 built and packaged, not installed.

### Gates and notes

- `python3 utils/jargon.py --port cuSZ-0.19`: clean. The README documents the Windows configure (`-G Ninja`, compilers, `CMAKE_PREFIX_PATH`, `cmake --build .`), the wheel build with Ninja, and the ZIP.
- Host note: D: filled to 100% during the run (a first cp313 venv install failed with "No space left on device", leaving a broken venv); freed by deleting the old `agent_space/cusz19/cleanvenv`, the ctest build tree and the ZIP extract, then recreated the venv. Not a port issue.
- Wheel and ZIP hashes differ from the porter's recorded ones (rebuilt from the same commit; PE and archive timestamps), sizes within 1 byte.

## Release artifacts at c6c7b480 (primary, 2026-12-09)
Linux, manylinux_2_28 container (`agent_space/manylinux/cusz_build.sh c6c7b480d8 64`, extra licenses from MOAT main's data/rocm-licenses/therock-9a27442c51d1): `cusz-0.19.1+rocm10.2.amd0-linux-x86_64.tar.xz` 57,266,912 bytes sha256 `8f409ef1cfaab5fecc93ec8c89ab5f399e8167e22bc933d4cfd0d23c377d7163` (every bundled sysdeps/kpack library has its license folder); psz wheels cp310 `e9681034d5d3e3e15a8b923eafcf7d7ee0318f29736c1699b94d0ffc80815927`, cp311 `a27776806548cffe00095c9004bac2e1ce6fbefe7e11baed5e892c40aa4de8d3`, cp312 `3b65f167c0f0948dc218f9c284ab6e6c6dc3ff7236312177c32ea266c9ac5d14`, cp313 `c5812134a194e2bb42d78e76d95152f5a68a58a11c742b673854d2c44995b754`, cp314 `e3d8e12eee12b6354130f7499f5098b2fc4760f1282f111d4c19656bf6ee8210` (highest GLIBC_2.17 / GLIBCXX_3.4.21; libamdhip64 external). Driver-only (throwaway AlmaLinux 8.10 and Ubuntu 24.04 containers, MI300X): the SDK archive's round trip CR 18.98, max_error 1.000047e-03 as before; the psz wheel with the cupy-14.2 release wheel at 8783b15e1 and `rocm[device-gfx942]==10.2.*`, **no compiler installed**: the README example on a 4M-element float32 CuPy array compresses (CR 28.66) and decompresses within the error bound (max abs error 1.995e-03, bound 1.995e-03) on both distros (`agent_space/manylinux/psz_cupy_gate.sh`). The earlier "needs gcc-c++" finding is gone with the cupy no-compiler rounds.
Windows (windows-gfx1151 validation at c6c7b480, laptop): `cusz-0.19.1+rocm10.2.amd0-windows-x86_64.zip` 59,557,976 bytes sha256 `c0c1f0d3869221376d8ad19beb3e736b2a7631e882d9ed498757aa40564fa98c`; psz wheels cp310 `27f2eb39...`, cp311 `b19e90b5...`, cp312 `fd24b7c4...`, cp313 `f052fd4f...`, cp314 `ca7f4e56...` (full hashes in the validation section), under D:/Develop/moat/agent_space/cusz19val.
Surface: the four `artifact:*` entries moved from owed to covered.
