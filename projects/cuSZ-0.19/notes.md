# cuSZ-0.19 notes

Release line of the `cuSZ` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.19` on https://github.com/AMD-Ecosystem/cuSZ copies tag `v0.19.1` (`upstream_tag`), and the port lives
on `release/0.19.1.amd0`. The port is the `cuSZ` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.19.1`; build matrix and wheel stage per the hosting plan.
