# colabfold-cuda notes

## Intake screen (2026-12-16, windows-gfx1151 host, no GPU work)

Upstream: https://github.com/sokrypton/colabfold-cuda, screened at
`1ca029dba6dbe4502531eeda8c0c8f866e385113` (2026-12-16 22:03 UTC), submodule `cpp` ->
https://github.com/sokrypton/colabfold-cpp at `15a2135e1acd986be6d86d1578038982a372b234`.
Standalone C++/CUDA rewrites of AF2 (`af2`), the AF3 lineage (`af3`: AF3, Protenix, Chai-1, Helico, ...),
ESMFold2 (`ef2`), BioEmu2 (`bioemu2`), RFD4-Proteina (`rfd4p`), MSA Pairformer (`msap`), MarinFold
(`mfold`), protein LMs (`plm`), an OpenMM-class MD engine and OpenMM plugin (`omm`), and training (`grad`).
Sibling repo colabfold-metal (Apple) shares the `cpp` featurisers.

### Licence

- GitHub reports NOASSERTION for both repos (`utils/licenses.py check`). Read the files.
- `LICENSE` (top level) and `cpp/LICENSE`: "THE BEER-WARE LICENSE" (Revision 42), Sergey Ovchinnikov.
  SPDX `Beerware`, tier 1 in `config/licenses.toml`. Recorded with `set-license-spdx` (license-ok=True).
- Third-party parts named in the LICENSE, each tier 1:
  - `omm/relax/lbfgs/`: liblbfgs, MIT (notice in each file).
  - `cpp/featurise/jsmath.h`: fdlibm 5.3 via V8, Sun notice reproduced (SPDX `SunPro`).
  - `fixtures/af3-jobs/`: AF3 example jobs, Apache-2.0 (own LICENSE file). Test fixtures only.
- Only three licence files in the tree (`LICENSE`, `cpp/LICENSE`, `fixtures/af3-jobs/LICENSE`); no other
  vendored directories. One submodule (`cpp`), recursed.
- `licenses.py scan-nvidia` on the recursive clone: one hit, `dev/omm.md`. False positive: it is prose in
  the developer notes saying NVIDIA cuPotential's `libcupo.so` is under the NVIDIA Software License
  Agreement. omm is an independent implementation benchmarked against cuPotential; no cuPotential code is
  in the tree (`grep -ri cupotential` hits only docs, benchmark scripts and one comment in
  `omm/src/sorted.cuh` naming its algorithm). No file carries NVIDIA licence text. No decision needed,
  but a person may want to confirm.
- Model weights are downloaded at run time, not in the tree: AF3 weights are DeepMind non-commercial terms,
  AF2 CC BY 4.0, others per their release. That is a USE question, not a contribution one. Contributing a
  HIP port upstream is unaffected. If AMD later ships or hosts binaries that fetch AF3 weights, or runs AF3
  for commercial purposes, that is a separate legal question.

### Duplicate effort

- Upstream README/docs/CLAUDE.md grep for amd|rocm|hip|gfx: nothing.
- Upstream PRs (all states, 40 so far) and branches: no AMD/ROCm/HIP work. Branches are NVIDIA
  optimization branches (h100, gh200, rtxpro6000, hopper-sync, ...). colabfold-cpp PRs and branches: none.
- Upstream issues search amd/rocm/hip: none. 27 forks, none named amd/rocm/hip.
- AMD-Ecosystem and ROCm orgs: no colabfold repo. GitHub repo search "colabfold hip" / "colabfold rocm":
  nothing. The `amd` and `AMD-AGI` orgs could not be searched (SAML SSO blocks the token used); a person
  with that access should check them.
- Internal AMD work: jeff ruled 2026-12-16 that this is a fresh port; MOAT does not wait on or build
  from any internal effort. Validation bar is upstream's own `gate.py` gates plus `--exact`.
- Disposition: no mature AMD port exists; not `already-supported`.

### colabfold-cpp (submodule)

- Mostly host C++ (featurisers, ~62k lines), but three headers carry device code that the ports compile:
  - `cpp/af3/src/rigid.cuh`: a `__global__` kernel with `__shfl_xor_sync(~0u, ...)` reductions starting
    at offset 16, a 32-lane warp assumption (wrong on wave64 gfx9). Included by `af3/src/af3.cu`,
    `confidence.cuh`, `sampler.cuh`, and the `bioemu2`, `ef2`, `rfd4p` samplers, plus grad tests.
  - `cpp/rfd4p/src/generate.cuh`: three plain `__global__` kernels (`rfd4p/src/rfd4p.cu`, `partial.cuh`).
  - `cpp/af3/src/scores.cuh`: host code despite the suffix.
- So a HIP port of cf-af3, cf-bioemu2, cf-ef2 or cf-rfd4p will almost certainly need edits inside
  colabfold-cpp (at least the warp reductions in `rigid.cuh`). cf-af2 alone does not appear to include
  any of the three.
- Recommendation (jeff's decision): fork colabfold-cpp into AMD-Ecosystem too, alongside colabfold-cuda,
  and carry its edits as part of THIS project rather than a separate MOAT project: the device code is
  three headers, compiled only through colabfold-cuda's build, and it has no build or test of its own to
  validate. The colabfold-cuda fork's `cpp` submodule pointer then follows the colabfold-cpp fork's port
  branch, and upstream gets two coordinated PRs (cpp first). `depends_on` is the wrong tool: it would
  require colabfold-cpp to be "completed" on its own first. If MOAT tooling cannot carry a second fork
  inside one project, the fallback is a separate `colabfold-cpp` project (fork + PR) that this one
  depends on. colabfold-cpp is equally active (249 commits), so it shares the sync-cadence risk below.

### Viability (cheap flags only; the planner does the real analysis)

- Genuine CUDA, hand-written: ~170k lines across `.cu/.cuh/.cpp/.h` (grad 36k, af3 28k, omm 13k, ef2 8.7k,
  af2 7.6k, bioemu2 6.2k, rfd4p 4.8k). Build is `build.sh` driving nvcc directly (no CMake), arch from
  `nvidia-smi`, g++ for the featurisers, cuBLAS/cuBLASLt from pip's nvidia-cublas, CUPTI header for
  `af3/src/profile.cuh`. A ROCm build needs a hipcc/amdclang path in `build.sh` and AMD arch detection.
- Inline PTX and tensor-core instructions (asm / mma / wmma / wgmma / tcgen05 / ldmatrix / cp.async):
  af3 ~130 asm + 165 mma hits, ef2 61 + 83, grad 69 + 81; af2 only 2 + 7. TMA (`cuTensorMap`) in af3 and
  ef2 (sm_90a/sm_100a kernels). These need MFMA/WMMA or generic replacements; the arch-specific
  Hopper/Blackwell paths can stay CUDA-only if a generic path exists. af2 is the lightest.
- Warp-size assumptions everywhere (`__shfl*` ~560 hits, `& 31`/`>> 5`/`== 32` ~460 hits, some
  `__ballot`). wave64 (gfx90a/gfx942/gfx950) is the larger risk; wave32 (gfx11/gfx12) is closer to CUDA.
- FP8 by default on cc >= 8.9 (`__nv_fp8_e4m3`, `CUDA_R_8F_E4M3` via cuBLASLt) in af2, af3, ef2, rfd4p,
  plm. On AMD: gfx942 is FNUZ e4m3 (different format), gfx950 and gfx12 OCP e4m3, gfx11/gfx1151 have no
  FP8 matrix instructions. The `--no-fp8` / `--exact` fp32 paths give a clean correctness baseline.
- cuBLASLt epilogues used: DEFAULT, BIAS, RELU, RELU_BIAS -- all exist in hipBLASLt.
- bf16/f16 tensor-core storage throughout; CUDA graphs in af2/af3/ef2/plm/omm/grad (HIP graphs exist).
- `omm/openmm` is an OpenMM CUDA-platform plugin; on AMD it would target OpenMM's HIP platform
  (openmm is dispositioned already-supported). Optional, not a hard dependency.
- Regression gates per port (`gate.py` + `gate-baseline.json` for af2, af3, bioemu2, ef2, rfd4p; `gate.py`
  for mfold, plm) plus `--exact` fp32 at ~1e-6 vs reference: a good validation bar exists.
- No hard MOAT dependencies (`depends_on` empty).
- Upstream is NOT archived, and is extremely active: 1,594 commits since creation on 2026-11-10, 214 in
  the last week, pushed daily, 177 stars, outside contributors merged. Sync-cadence risk is high: a port
  will fall behind within days, and every sync round will touch kernels. An early conversation with the
  maintainer about carrying HIP in-tree matters more than usual. Upstream PR versus an AMD-org release
  is a delivery ruling for a person.

### Scope (ruled by jeff, 2026-12-16)

First round: cf-af2 and cf-af3 inference. Order inside the round: the `--exact` and `--no-fp8` paths
correct on every gate platform first, then the FP8 fast paths (per-arch format: FNUZ on gfx942, OCP on
gfx950/gfx12, none on gfx11/gfx1151). Hopper/Blackwell-only kernels (wgmma, tcgen05, TMA) may stay
CUDA-only where a generic path exists.

Deferred to later rounds on the same branch, each registered in `deferred.json` and ruled `defer` by
jeff: ef2, bioemu2, rfd4p, msap, mfold, plm, omm, grad (training). jeff asked that momentum carry on
past round one: when round one is validated, start the next deferred model rather than parking the
project. Suggested order: ef2, bioemu2, rfd4p, msap, mfold, plm, omm, grad.

### colabfold-cpp ruling (jeff, 2026-12-16)

colabfold-cpp changes live inside this project, not a separate MOAT project and not `depends_on`.
The AMD-Ecosystem/colabfold-cpp fork carries a `moat-port` branch; colabfold-cuda's `moat-port` points its
`cpp` submodule (URL and commit) at that branch. Both are reviewed and validated together as one port.
Record the colabfold-cpp commit in these notes at every review and validation, since `head_sha` tracks
only colabfold-cuda. Upstream delivery, when ruled: two coordinated PRs, colabfold-cpp first, and the
colabfold-cuda PR's submodule pointer must then reference the upstream colabfold-cpp commit.

### Recommendation

Fork (both colabfold-cuda and colabfold-cpp). Tier-1 licence, real CUDA, no AMD port, strong gates. Risks: size, inline PTX/TMA in af3/ef2/grad, FP8 format
differences, and the sync cadence.

## Planning (2026-12-16, windows-gfx1151 host, no GPU work)

- Base pinned: colabfold-cuda `1ca029dba6dbe4502531eeda8c0c8f866e385113`, cpp `15a2135e1acd986be6d86d1578038982a372b234`
  (both forks' `main` equal these at planning time).
- `ext_type` = `shell-nvcc` (build.sh drives nvcc; no CMake). Plan and rationale in plan.md; surface accounting in
  surface.json (35 components, 11 scoped out with reasons).
- Main findings: cf-af2 includes most of af3's kernels via `af3/src/flash.cuh`; upstream's Volta (sm_70) shuffle
  emulation of mma.sync/ldmatrix is the HIP correctness-first path; `ccOf()` returns gfx numbers on HIP (gfx1201 ->
  12.0 and gfx90a -> 9.0 would select NVIDIA sm_12x / sm_90a paths); FNUZ e4m3 max 240 vs the code's 448 scales.
- Open questions for jeff are listed at the end of plan.md (AF3 weight terms, Windows gate waiver, per-card
  baselines, round-one exit criterion, scoped_out vs owed for the deferred models).

### Model weights ruling (jeff, 2026-12-17)

For weight licensing AMD counts as a commercial entity. Never download, fetch, cache or load the
AlphaFold 3 weights in any form: no `--accept-model-terms=alphafold3`, no `cf-af3` without an explicit
non-af3 `--model=`, no `fetch-weights` for alphafold3, and every af3-model gate case is skipped. Use only
weights whose licence allows commercial use, verified from the model's own licence file or model card
(URL recorded here): AF2 (CC BY 4.0), Boltz-2 (MIT) and any other AF3-lineage model verified the same
way. A model whose licence is non-commercial, research-only, unclear or unverified is treated like AF3.
cf-af3 itself is still ported (it runs the AF3-lineage models); the af3 checkpoint is not validated at AMD.

### AMD per-card gate baselines (jeff, 2026-12-17)

Approved under one rule: a gate case that misses the A100 baseline while its `--exact` (fp32) run
agrees with the oracle may get an AMD per-card baseline via upstream's `gate.py --write`, after
`gate_baseline.gpu()` learns AMD card names (MI300/gfx942, MI355/gfx950, MI250/gfx90a, gfx1100,
gfx1201). List every such baseline here with its `--exact` evidence. A case that misses and also
disagrees under `--exact` is a bug, never a new baseline.

### Round order (jeff, 2026-12-17)

Correctness first, speed immediately after. Round one = plan P0-P3 (correct `--exact`, `--no-fp8`, then
FP8, on the emulated path). Round two = P4 (matrix-core MFMA/WMMA kernels and `--profile`, deferral
`colabfold-cuda-p4-speed`), started as soon as round one validates, with no pause. Round three = ef2,
then the remaining deferred models. Anything shared from round one is described as the correctness
release, with the speed pass following.
