# catboost-1.2 notes

Release line of the `catboost` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v1.2` on https://github.com/AMD-Ecosystem/catboost-moat copies tag `v1.2.10` (`upstream_tag`), and the port lives
on `release/1.2.10.amd0`. The port is the `catboost` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v1.2.10`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx1201)

- Fork refs at planning time (`git ls-remote`): `mirror-v1.2` = `release/1.2.10.amd0` = `b1bd2a6d7721` = `v1.2.10^{}`; dev line `moat-port` = `7c047b9b91`, base `a691fb75` (274 upstream commits past the tag; the tag is its ancestor).
- Dev-line port commits (`git log --oneline a691fb75..origin/moat-port`): `4f42ad5415` (backend, 84 files) and `7c047b9b91` (arch auto-detect). Both are replayed; none dropped.
- Trial replay in a scratch worktree at `b1bd2a6d` (`git cherry-pick 4f42ad5415 7c047b9b91`, nothing pushed): conflicts only in `catboost/cuda/cuda_util/kernel/reduce.cu` (hunk 1 guards a `<cuda/std/version>` block that upstream added after the tag: drop the hunk, keep the four `<<<` chevron hunks) and `catboost/docs/en/installation/build-native-artifacts.md` (insert only the "HIP/ROCm support" section). `7c047b9b91` applies cleanly. Per-file `git patch-id --stable` against the dev line: 82 of 84 identical, the two resolved files differ. Gotcha: `git checkout --ours reduce.cu` silently drops the auto-merged chevron hunks.
- Upstream changes to port files between tag and dev base: `CMakeLists.txt` (in-source guard), `cmake/cuda.cmake` (CUDA `--threads`), `dcg.cu` and `score_calcers.cuh` (`pow` casts for CUDA 13, 5f87627a43), `reduce.cu` (libcu++ include). The `pow` sites compile in their pre-cast form on HIP for the first time on this line (plan, release commit 5).
- `contrib/libs/cxxsupp/libcxxcuda11` and `libcxxmsvc` (the libraries the -cuda platform lists select) are identical between tag and dev base; the libcxx update in between (ca7e82d221) does not reach the GPU build.
- Python wheel path: upstream's release (`ci/build_all.py`) builds `_hnsw _catboost` with CMake in one tree, re-configured per Python (`-UCYTHON_* -DCython_ROOT=...`), then `setup.py bdist_wheel --plat-name ... --with-hnsw --prebuilt-widget --prebuilt-extensions-build-root-dir=<tree>`; upstream plat-name is `manylinux2014_x86_64` / `win_amd64`, Python 3.8-3.14. `CATBOOST_PACKAGE_VERSION` overrides only the wheel version, so the plan edits `version.py`.
- The dev line never built the Python extension on Windows (bindings pruned there) and never built against ROCm 10.2 or any of gfx908/gfx10xx/gfx1150-1153/gfx1200/gfx942/gfx950/gfx1250; both are in plan.md's risk list.
- TheRock `dist_info.json` `dist_amdgpu_targets` is already a `;`-separated list usable as `CMAKE_HIP_ARCHITECTURES` (checked on the 10.1 SDK on this host: 25 Linux targets).
