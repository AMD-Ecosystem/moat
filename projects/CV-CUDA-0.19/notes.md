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

## Porting 2026-12-04 (porter, linux-gfx942)

Host: MI300 (gfx942, 64-lane), `HIP_VISIBLE_DEVICES=1` (dispatcher pin), GPU runs under `ulimit -c 0`. ROCm: TheRock pip SDK 10.2.0 in the job venv (`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.*"`, then every installed `rocm-sdk-device-*` upgraded to `==10.2.0`, `rocm-sdk init`); `ROCM_PATH=$(rocm-sdk path --root)`, `PATH`/`LD_LIBRARY_PATH` from it. `rocm-sdk targets` on 10.2.0: gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a, gfx942, gfx950, gfx1250 (25 targets).

Clone: the fork's global git-lfs install left an LFS `pre-push` hook, so `protect-fork` refused to install over it ("NON-moat pre-push hook"). Removed `.git/hooks/pre-push` (nothing in this port is an LFS object), re-ran `protect-fork`: installed. A local `mirror-v0.19` branch is needed for `jargon.py --port` (it resolves `mirror-v0.19..release/0.19.0.amd0` locally).

### Replay (plan steps 1-3): done, pushed `3c06df7f..17c66531`

```bash
git checkout -b release/0.19.0.amd0 origin/release/0.19.0.amd0      # = v0.19.0 = 3c06df7f
git checkout 30096dfc -- . && git commit -F <msg>                    # 59 files, +1226/-111 -> carry commit
for c in 5f91964a 7cef6957 7133a17b 2c08d77c 8da17190 c610c9ca ff752787 f2ea4e0a 7f87d4ba \
         8f6c1884 db84d5c5 b3af16f6 b6e99983 42dca3a1 4237e85b e7a9d2c5 0df47dbb 310dd19d; do
  git cherry-pick -x $c; done                                        # all 18 clean
git diff --stat origin/moat-port                                     # empty: tree identical to 310dd19d
python3 utils/jargon.py --port CV-CUDA-0.19                          # clean (fresh carry message drops b623dffa's old hit)
git push origin release/0.19.0.amd0                                  # plain push
python3 utils/moatlib.py advance-head CV-CUDA-0.19 17c66531c4841f30c2102401f2df7640fd4310f8
```

The carry commit's title is `[ROCm] Add AMD GPU (HIP/ROCm) build for CV-CUDA operators`; its body lists the ten pre-merge subjects it carries (358edc33 is obsolete: it touches only the deleted legacy `resize_var_shape.cu`), says the commit alone does not build for ROCm, and has the AI disclosure and a Test Plan. 19 commits on top of `v0.19.0`.

Build check of the replayed head before pushing (googletest v1.14.0 built into `<job>/deps/prefix` as on the development line; build tree outside the clone):

```bash
cmake -S projects/CV-CUDA-0.19/src -B <job>/build-hip -G Ninja -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++ -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DBUILD_PYTHON=OFF -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=OFF -DBUILD_TESTS_WHEELS=OFF \
  -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS=
utils/timeit.sh CV-CUDA-0.19 compile -- cmake --build <job>/build-hip -j96   # rc=0, 377/377 (ROCm 10.2.0, gfx942)
build-hip/bin/cvcuda_test_unit             # 63 passed / 1 skipped (StreamIdTest.HandleReuse) / 0 failed
build-hip/bin/nvcv_test_cudatools_system   # 1181/1188: 6x InterpolationVarShapeWrapTest.correct_shift (/0,/6,/7,/11,/12,/17; fixture race) + TypeTraitsMakeTypeVectorTest/3 -- the documented families
```

This is a porter smoke, not validation; `cvcuda_test_system` is left to the validator.
