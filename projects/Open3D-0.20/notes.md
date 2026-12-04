# Open3D-0.20 notes

Release line of the `Open3D` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.20` on https://github.com/AMD-Ecosystem/Open3D copies tag `v0.20.0` (`upstream_tag`), and the port lives
on `release/0.20.0.amd0`. The port is the `Open3D` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.20.0`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx950 fleet job)

Plan in `plan.md`; `surface.json` generated (148 CUDA files, 104 components) and extended to 128 (replay, packaging, 8 wheels, tests, platforms); Q1-Q3 scope items listed as `owed` until jeff rules. No fork push; nothing built.

- Replay source: development-line commits `73a20962 24de0d41 7563556a 50bb2505 c8713e74 11c1d702 dfcc6922` (moat-port plus fix round moat-fix-7509), then one new commit with `cf5a8b2d`'s adaptation of v0.20.0's new CUDA code.
- Trial cherry-pick onto v0.20.0 (local worktree, discarded): commit 1 conflicts in 10 files (30 hunks), commit 2 in 2 files; commits 3-7 apply cleanly once 1-2 are resolved from the target tree.
- Target tree T = v0.20.0 + `git diff 2ce4f7e0 dfcc6922` applies with no conflict; T + upstream #7616 = tree `eb6b4b33b919d46caacfac118484f4a830921c09` = `dfcc6922^{tree}`. After commits 1-7, `git diff <tip> T` is 7 files, +44/-6 (commit 8).
- Jargon on the replayed series: 2 hits, both "fault-class" in commit 1's body (reword on replay); the T diff is clean.
- Wheel facts at v0.20.0: version from `OPEN3D_VERSION_FULL` (`cpp/pybind/CMakeLists.txt:233`); release builds force `BUILD_COMMON_CUDA_ARCHS=ON` (`CMakeLists.txt:245`) which the HIP branch ignores (auto-detect fails on a GPU-less host); `python/setup.py` appends `-cuda` on Windows when `BUILD_CUDA_MODULE` is ON; no tag-triggered workflow in `.github/workflows`.
