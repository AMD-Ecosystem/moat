# warp-1.18 notes

## Intake (2026-12-17)

Release line of NVIDIA/warp for upstream's `release-1.18` (1.18.0, tag `v1.18.0` at the branch tip `f2eaed82`, CHANGELOG 2026-10-05), depending on `warp-1.17` (released `v1.17.0-amd0` at `01543347`). jeff ruled on 2026-12-10 that the lines go in order (1.17, 1.18, 1.19, 1.20) and on 2026-12-17 asked to start 1.18.

The release-line rulings of warp-1.16 and warp-1.17 apply unchanged: tag `v{version}-amd{rev}` (first tag `v1.18.0-amd0`), release title "Warp 1.18.0 for AMD GPUs", wheel version `1.18.0+rocm<X.Y>.amd<rev>` stamped at build time, no ROCm version in the source.

Recorded (`--by jeffdaily`): `set-delivery fork-release --tag-format v{version}-amd{rev}`, `set-fork-branch release/1.18.0.amd0`, `set-fork-url https://github.com/AMD-Ecosystem/warp`, `set-license-spdx Apache-2.0` (evidence LICENSE.md at `f2eaed82`). `mirror-branch` created `release-1.18` and `release/1.18.0.amd0` in the fork, both at upstream's `f2eaed82`.

For the planner:
- Carry the 1.17 port onto 1.18 the way 1.17 carried 1.16 (merge `release/1.17.0.amd0` at `01543347`, tag `v1.17.0-amd0`; the rulings of the earlier lines still bind).
- Keep warp-1.17's validator notes and known intermittents; the plan's validation section should name them.
- Close the surface accounting (every `owed` item moved to `covered` with evidence) as each phase lands, before the review PR.
- The gfx1250 fleet host is down for maintenance since 2026-12-17.
