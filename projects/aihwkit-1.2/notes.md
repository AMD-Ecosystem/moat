# aihwkit-1.2 notes

Release line of the `aihwkit` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v1.2` on https://github.com/AMD-Ecosystem/aihwkit copies tag `v1.2.0` (`upstream_tag`), and the port lives
on `release/1.2.0.amd0`. The port is the `aihwkit` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v1.2.0`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx942)

Plan in `plan.md`; surface floor in `surface.json` (56 CUDA files, 15 generated components, 13 added: the two replayed commits, Linux and Windows HIP build paths, version label, torch requirement, runtime library discovery, six wheels).

Fork state (`git ls-remote`): `mirror-v1.2` = `release/1.2.0.amd0` = `v1.2.0` = `e6211c80db3d`; dev line `moat-port` = `f708ce69` (tag `rocm-20261110`).

Replay finding: of the dev line's six commits past `v1.2.0`, two are port commits (`42e0465`, `70577b5`); `4bc09a0` is IBM's merge of upstream into the PR branch (upstream side in the tag) and the three sync merges carry upstream content past the tag. `git cherry-pick 42e0465` onto `v1.2.0` conflicts in `CMakeLists.txt` (upstream #792 C++ standard detection, `RPU_CUDA_ARCHITECTURES` 120, `WIN32 /O2`) and `src/rpucuda/cuda/rpu_cub.h` (CCCL 3.0 shim); both were already resolved on the dev line (`ea1185e`, `eb4d017`). Taking those resolutions, the replayed tree outside `docs/` is identical to `git diff 350ff34 f708ce6` (checked with `diff` of the two diffs, empty). Docs take `42e0465`'s own hunk, which merges clean; `f708ce6`'s doc rows target #836's tables, absent at the tag.

Matrix finding: torch 2.15 has no cp310 wheel on TheRock's index (`https://stable.repo.amd.com/rocm/whl-next/torch/`, last cp310 is 2.14.0+rocm10.1.0) or on download.pytorch.org (2.15 ROCm wheels cp311+). `torch-2.15.0+rocm10.2.0` and `torchvision-0.29.0+rocm10.2.0` exist for cp311-cp314 on linux_x86_64 and win_amd64. The plan builds cp311-cp313 and asks jeff about 3.10 and 3.14 (plan Open question 1).

The ROCm SDK wheel carries OpenBLAS on Linux too (`_rocm_sdk_core/lib/host-math/lib/librocm-openblas.so.0`), so the wheel links that instead of apt's `libopenblas-dev`.

### Questions for jeff (from plan.md, headless run: none decided)

1. Python coverage given no torch 2.15 cp310 wheel: cp311-cp313 (planned), add cp314, or a cp310 wheel on torch 2.14.
2. Linux wheel tag `linux_x86_64` (no container-capable fleet host for manylinux_2_28).
3. Exact `torch==2.15.0+rocm10.2.0` requirement vs a range plus `rocm>=10.2,<10.3`.
4. `RPU_USE_TORCH_BUFFERS` ON (upstream default, never run on HIP) vs OFF (dev line's validated configuration).
5. The Windows CMake and runtime-discovery commits are new; offer them to the dev line's next sync round.
