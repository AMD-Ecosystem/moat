# warp-1.17 notes

## Intake (2026-12-10)

Release line of NVIDIA/warp for upstream's `release-1.17` (1.17.0, tag `v1.17.0` at the branch tip `f4c57f26`, PyPI 2026-08-31), depending on `warp-1.16` (released `v1.16.1-amd0`). jeff Daily ruled on 2026-12-10, asked whether to jump to 1.20 or go in order: "Next in order: 1.17"; 1.18, 1.19 and 1.20 follow as their own lines. Upstream since 1.16: 1.17 changes 25 native files (+1312/-651), 1.18 51, 1.19 45, 1.20 52.

The release-line rulings of warp-1.16 apply unchanged: tag `v{version}-amd{rev}` (first tag `v1.17.0-amd0`), release title "Warp 1.17.0 for AMD GPUs", wheel version `1.17.0+rocm<X.Y>.amd<rev>` stamped at build time, no ROCm version in the source, `wp.config.version` and the banner report the full label (warp-1.16 Q1-Q3 and the tag-naming ruling of 2026-12-04).

Recorded (`--by jeffdaily`): `set-delivery fork-release --tag-format v{version}-amd{rev}`, `set-fork-branch release/1.17.0.amd0`, `set-fork-url https://github.com/AMD-Ecosystem/warp`, `set-license-spdx Apache-2.0` (evidence LICENSE.md at `f4c57f26`). `mirror-branch` created `release-1.17` and `release/1.17.0.amd0` in the fork, both at upstream's `f4c57f26`.

For the planner:
- Carry the 1.16 port onto 1.17 the way 1.16 carried 1.15 (merge `release/1.16.1.amd0` at `27b3dd28`, tag `v1.16.1-amd0`; take-up and base rulings of the earlier lines still binding).
- Keep warp-1.16's validator notes ("For validators") and its known intermittents; the plan's validation section should name them.
- Close the surface accounting (every `owed` item moved to `covered` with evidence) before the review PR, which warp-1.16 had to do at the end.
