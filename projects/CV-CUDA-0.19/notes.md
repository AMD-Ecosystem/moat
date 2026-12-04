# CV-CUDA-0.19 notes

Release line of the `CV-CUDA` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.19` on https://github.com/AMD-Ecosystem/CV-CUDA copies tag `v0.19.0` (`upstream_tag`), and the port lives
on `release/0.19.0.amd0`. The port is the `CV-CUDA` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.19.0`; build matrix and wheel stage per the hosting plan.
