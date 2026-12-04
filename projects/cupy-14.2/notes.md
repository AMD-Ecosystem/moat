# cupy-14.2 notes

Release line of the `cupy` project, ruled by jeff 2026-12-04 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v14.2` on https://github.com/ROCm/cupy copies tag `v14.2.0` (`upstream_tag`), and the port lives
on `release/14.2.0.amd0`. The port is the `cupy` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v14.2.0`; build matrix and wheel stage per the hosting plan.
