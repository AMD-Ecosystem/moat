# warp-1.16 notes

## Intake (2026-12-04)

Release line of NVIDIA/warp for upstream's `release-1.16`, depending on `warp-1.15`. Jeff Daily ruled on 2026-12-04, after the warp-1.15 release: "I don't want new releases of Warp just when new ROCm versions come out." A release tag changes only when the source changes. When a new ROCm minor comes out, each live line is validated at its released commit on that ROCm; a pass adds that ROCm's wheels to the existing release once jeff approves the files (names and sha256), and a needed source fix is a real patch release (`v1.16.0+rocm.1`). warp-1.14 and warp-1.15 (tags `+rocm10.2.0`) are left alone for now; this line establishes the procedure.

Recorded (`--by jeffdaily`, from that ruling): `set-fork-url https://github.com/AMD-Ecosystem/warp`, `set-fork-branch release/1.16.0.amd0`, `set-delivery fork-release --tag-format v{version}+rocm.{rev}` (first tag `v1.16.0+rocm.0`, no ROCm version in it), `set-license-spdx Apache-2.0` (evidence LICENSE.md on `release-1.16`). `mirror-branch` created `release-1.16` and `release/1.16.0.amd0` in the fork, both at upstream's `d331b0a61e74`.

For the planner:
- Carry the 1.15 port onto 1.16 the way 1.15 carried 1.14 (merge `release/1.15.0.amd0`, with the take-up and base rulings of the development-line project still binding).
- No ROCm version in the source: `VERSION.md` and `warp/config.py` carry upstream's `1.16.0`; `setup.py` stamps the wheel's local label `+rocm<X.Y>` and the `rocm>=X.Y,<X.Y+1` pin from the build's `.rocm` marker instead of refusing a mismatch with `VERSION.md` (1.15's `get_rocm_requirement`). Decide how `wp.config.version` and the banner report the build's ROCm so they agree with the wheel metadata.
- The Windows `warp.dll` imports `hiprtc0717.dll` by name (ROCm 10.2's HIP 7.17), so each ROCm minor needs its own Windows build; Linux imports only `libamdhip64.so.7` and `libhiprtc.so.7`.
- The review PR body lists every release file in backticks with its sha256 on one line, which `upstream.py --release-assets` requires.

