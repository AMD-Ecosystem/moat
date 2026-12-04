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
