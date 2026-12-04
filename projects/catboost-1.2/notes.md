# catboost-1.2 notes

Release line of the `catboost` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v1.2` on https://github.com/AMD-Ecosystem/catboost-moat copies tag `v1.2.10` (`upstream_tag`), and the port lives
on `release/1.2.10.amd0`. The port is the `catboost` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v1.2.10`; build matrix and wheel stage per the hosting plan.
