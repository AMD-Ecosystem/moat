# aihwkit-1.2 notes

Release line of the `aihwkit` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v1.2` on https://github.com/AMD-Ecosystem/aihwkit copies tag `v1.2.0` (`upstream_tag`), and the port lives
on `release/1.2.0.amd0`. The port is the `aihwkit` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v1.2.0`; build matrix and wheel stage per the hosting plan.
