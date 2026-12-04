# Open3D-0.20 notes

Release line of the `Open3D` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.20` on https://github.com/AMD-Ecosystem/Open3D copies tag `v0.20.0` (`upstream_tag`), and the port lives
on `release/0.20.0.amd0`. The port is the `Open3D` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.20.0`; build matrix and wheel stage per the hosting plan.
