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
- The tag format is `v{version}+rocm.{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}`).
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the wheel's local version label (`+rocm<X.Y>`, e.g. `+rocm10.2`) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
