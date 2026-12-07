# cumm-0.8 notes

Release line of the `cumm` project, ruled by jeff 2026-12-07. Upstream cuts releases only as tags, so the pristine mirror `mirror-v0.8` on https://github.com/AMD-Ecosystem/cumm copies tag `v0.8.2` (4c77b38, 2025-05-28; `upstream_tag`). The port lives on `release/0.8.2.amd0`, and approval tags it `v0.8.2-amd<rev>` (the 2026-12-04 hosting rules). Upstream `main` (d971d02, 2026-03-21) is one commit past the tag: "fix some nvrtc bug in cuda 13.0", 5 files, one of them the GPL header `include/tensorview/core/nvrtc_std.h`. The `cumm` development line (moat-port, planned and porting on d971d02) carries the port, and this line replays its commits onto v0.8.2 once that work has commits to replay, like CV-CUDA-0.19.

Rulings that carry over from `cumm`:
- Scope (2026-11-23, Option B): complete only with MFMA (CDNA) and WMMA (RDNA) fp16/bf16 kernel families beside SIMT.
- Licence (2026-11-23): the four GPL-3.0-or-later WITH GCC-exception-3.1 headers (`include/tensorview/core/nvrtc_std.h`, `core/nvrtc/core.h`, `limits.h`, `type_traits.h`; all four present at v0.8.2) are never modified, and the hipRTC path goes into new files. The tier-3 licence clearance must be recorded for this project by Jeff (pending).
- Wheel names (2026-12-07): `cumm-rocm102`, stamped at build time.
- Stay separate from ZJLi2013's FlyDSL rewrite, and do not use the names `cumm-rocm` / `spconv-rocm`. ccimport is consumed unmodified from PyPI.
