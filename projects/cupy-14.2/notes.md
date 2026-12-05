# cupy-14.2 notes

Release line of the `cupy` project, ruled by jeff 2026-12-04 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v14.2` on https://github.com/ROCm/cupy copies tag `v14.2.0` (`upstream_tag`), and the port lives
on `release/14.2.0.amd0`. The port is the `cupy` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v14.2.0`; build matrix and wheel stage per the hosting plan.

## Planner 2026-12-04 (linux-gfx942, planner)

plan.md and surface.json written against tag `v14.2.0` (`dc1552a32`). The fork clone is at `projects/cupy-14.2/src` (ROCm/cupy, with `v14.2.0`, upstream `main` and upstream `v14` fetched). Findings the porter needs that plan.md states in full:

- Trial replay of the dev line onto the tag: `git cherry-pick -x` of the 18 commits in `18b54de..a6e01258f` in a scratch worktree at `v14.2.0`, nothing pushed. 17 commits apply and 1 is dropped. Two conflicts, both trivial: `_features.py` (context only; insert just the win32 `if` block) and `cupy/__init__.py` (keep `_setup_win32_hip_dll_directory()` then the tag's `_setup_win32_dll_directory()`). `4ccded519` is skipped because the tag has no `as_mdspan` friend. The per-file patch-id check matches for all other 17 files. All replayed `.py` files parse under the Python 3.10 grammar.
- v14.2-specific blocker for Windows (release commit R1): at the tag, `cupy/__init__.py` calls `_setup_win32_dll_directory()`, which imports `cuda.pathfinder` through `get_cuda_path()`. A HIP build does not depend on cuda-pathfinder (setup.py adds it only for CUDA), so `import cupy` on a Windows HIP build fails. Upstream `main` removed that function, which is why the dev line never met this.
- Pip-SDK root discovery (R2): at the tag (and on `main`), every hiprtc compile runs `hipcc -x hip -E -v` and passes `-I<rocm>/include`. On Linux the root heuristic `realpath(which hipcc)` lands on the venv's console-script launcher, or on nothing when the venv is not activated. `rocm-sdk path --root` refuses without `rocm[devel]`, while `_rocm_sdk_core` alone carries `bin/hipcc`, `lib/llvm` and `include/hip` (checked on the image's 10.1 base env). hipCUB, rocPRIM and rocThrust headers exist only in devel (`_rocm_sdk_devel/include`).
- ROCm 10.2 Windows wheels (read remotely from `stable.repo.amd.com/rocm/whl-next`, central directory only): core has `hiprtc0717.dll` (so the dev line's name formula holds), `amdhip64_7.dll`, `amd_comgr.dll`, `hipcc.exe` and `hipconfig.exe`, and no roctracer, roctx or rccl. The libraries wheel puts `hipblas.dll`, `rocblas.dll`, `hipfft.dll`, `rocfft.dll`, `hiprand.dll`, `hipsparse.dll`, `rocsparse.dll` and `rocsolver.dll` in `_rocm_sdk_libraries/bin`, so a non-devel install needs two DLL directories (R3). Targets: Linux `dist_amdgpu_targets` has 25 entries and Windows has 22 (no gfx942, gfx950 or gfx1250).
- `rocm` 10.2.0 is an sdist: its extras are `libraries`, `devel`, `device` (resolved to the installing host's GPU and dropped when resolution fails) and `device-<gfx>`.
- cupy-release-tools `v14.2.0`: the ROCm Linux config (`rocm-7.0`) builds in `rocm/dev-almalinux-8:7.0-complete` with 9 targets, empty preloads and `CUPY_INSTALL_NO_RPATH=1`, and renames the wheel to `manylinux2014`. The Windows flow is CUDA-only. Build pins: cython 3.2.4; numpy 2.0.2 (<= 3.12), 2.1.3 (3.13), 2.3.5 (3.14).
- cupy/cupy#10467: OPEN, mergeStateStatus BLOCKED, head `a6e01258f`, last activity 2026-11-20 (jeffdaily). ROCm/cupy has no releases. v14.2.0 is the newest v14 tag.

Six open questions for jeff are in plan.md (hosting on ROCm/cupy, where the release-tools patch lives, whether the wheel requires devel, target fallout, 3.14t, dev-line parity).

## Release ruling 2026-12-04: tags and versions carry no ROCm version

jeff, 2026-12-04: a release tag changes only when the source changes; a new ROCm minor never by itself cuts a new release. For this line:
- The tag format is `v{version}+rocm.{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}`).
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the wheel's local version label (`+rocm<X.Y>`, e.g. `+rocm10.2`) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
