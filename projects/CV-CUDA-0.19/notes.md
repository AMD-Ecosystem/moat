# CV-CUDA-0.19 notes

Release line of the `CV-CUDA` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.19` on https://github.com/AMD-Ecosystem/CV-CUDA copies tag `v0.19.0` (`upstream_tag`), and the port lives
on `release/0.19.0.amd0`. The port is the `CV-CUDA` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.19.0`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx942)

Plan in `plan.md`. Evidence for the replay table, run in `projects/CV-CUDA-0.19/src` (fork clone; `upstream` = CVCUDA/CV-CUDA, tags fetched) and a local scratch worktree of it (nothing pushed):

```bash
git rev-parse v0.19.0^{commit} origin/mirror-v0.19 origin/release/0.19.0.amd0   # all 3c06df7f
git rev-list --count v0.19.0..upstream/main                                      # 0
git diff --quiet 30096dfc^2 v0.19.0                                              # equal: the v0.19.0 merge's upstream parent is the tag
git log --reverse --no-merges origin/moat-port --not upstream/main               # 29 commits (11 before 30096dfc, 18 after)
# per-commit cherry-pick onto v0.19.0, --skip on conflict: 1 of 11 pre-merge clean (a81c5717), 12 of 18 post-merge clean
# replay: v0.19.0 + (git checkout 30096dfc -- .; commit) + cherry-pick of the 18 post-merge commits: all clean
git diff origin/moat-port                                                        # 0 lines: tree identical to 310dd19d
```

Python bindings were never in the development line's scope (`-DBUILD_PYTHON=0`); this line adds them for the wheel (plan, "New work in this line"). Open questions Q1-Q4 in the plan go to jeff; Q1 (OSD/BndBox/BoxBlur scope) must be answered before review.
