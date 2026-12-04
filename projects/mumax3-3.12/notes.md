# mumax3-3.12 notes

Release line of the `mumax3` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v3.12` on https://github.com/AMD-Ecosystem/mumax3 copies tag `v3.12` (`upstream_tag`), and the port lives
on `release/3.12.amd0`. The port is the `mumax3` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v3.12`; build matrix and wheel stage per the hosting plan.
