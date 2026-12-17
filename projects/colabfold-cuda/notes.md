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
## Porter round 1, P0-P2 (2026-12-17, linux-gfx942, MI300X, TheRock ROCm 10.1.0 wheels, hipcc HIP 7.16 / AMD clang 24)

Resumed the stopped job mi300b-20261216-220721 (uncommitted diff plus `hip/` and `af3/src/arch.cuh`, nothing committed): its
diff was applied on a fresh clone, checked, and continued. FP8 (P3) and the matrix-core/profile pass (P4) are not started.

### Branches and commits

- colabfold-cpp `moat-port` @ `2ef67e2abb2e27ee122bc53b704d0b9ba36e50f0` (one commit on `15a2135`): `rigid.cuh`'s
  `#ifdef __CUDACC__` also takes `__HIPCC__`. No mask change was needed (see warps below), unlike the plan's mask macro.
  Commit text scanned by hand for in-house words: clean. `dev/check_cpp.sh` was never run.
- colabfold-cuda `moat-port` @ `7685bcd895b3ba0cb3fecdabb6f716b5ec06c607` = head_sha, on base `1ca029d`:
  1. `4fcf0e1` `.gitmodules` only: cpp URL -> AMD-Ecosystem/colabfold-cpp (no `branch =` line: it would name the branch).
  2. `6f863aa` cpp gitlink -> `2ef67e2`.
  3. `ade30af` upstream bug fix, no prefix: `triangleOutK` A-fragment loop overran `xa[KS][4]` at C = 64 (below).
  4. `7685bcd` `[ROCm]` the port: `build.sh` HIP branch, `hip/shim/*`, `hip/cuda_to_hip.h`, `af3/src/arch.cuh`
     (`LF_CUDA_ARCH` = 700 on HIP in both passes), tc5/glu90 whole-file HIP fences with false-returning stubs,
     profile.cuh HIP stub (`--profile` refused), relax `rsqrt` asm -> `__builtin_amdgcn_rsqf`, fp8kern float-constraint
     helpers fenced, `fusedTransitionSplitK`'s `bar.sync id, 64` -> `__syncthreads()` on HIP (block-uniform loop),
     README ROCm bullet in Install.
- Recorded: `colabfold-cpp moat-port @ 2ef67e2 (gitlink of colabfold-cuda 7685bcd)`; `git -C cpp rev-parse HEAD` =
  `git ls-tree HEAD cpp` = 2ef67e2, and `git ls-remote .../colabfold-cpp moat-port` = 2ef67e2 before the gitlink push.
- `python3 utils/jargon.py --port colabfold-cuda`: clean.

### Design as built (differences from plan.md)

- Warps: no mask macro. `cuda_to_hip.h` declares `__shfl_sync`/`__shfl_xor_sync`/`__shfl_up_sync`/`__shfl_down_sync`
  templates taking an `unsigned int` mask with default width 32, which overload resolution prefers over HIP's
  64-bit-mask templates for every `~0u`/`0xffffffff` call; `__ballot_sync` returns the caller's 32-lane half
  (`__ballot(p) >> (__lane_id() & ~31u)`), `__any_sync`/`__all_sync` use it. So the 260 mask literals and colabfold-cpp's
  `rigid.cuh` masks compile unchanged. Width-32 shuffles are correct on wave64 and wave32.
- `ccOf()` returns 70 on HIP; `ccMajor()` derives from it, so the three `ccMajor()` sites (af2.cu:1044, fast.cuh:497,
  af3.cu:286) see 7. `fp8Tensor()` false, `bf16Kernels()` false, `hopperKernels()` false (ccOf != 90), `tc5a::ready()` /
  `ptc::*Run` / `glu90::use` false.
- cuBLAS TF32: `CUBLAS_TF32_TENSOR_OP_MATH` -> `HIPBLAS_DEFAULT_MATH` and `CUBLAS_COMPUTE_32F_FAST_TF32` -> `HIPBLAS_COMPUTE_32F`
  (hipBLAS on rocBLAS returns status 7, not supported, for `hipblasSetMathMode(HIPBLAS_TF32_TENSOR_OP_MATH)`: first fast fold
  died with `cuBLAS 7 at src/af2.cu:1062`). xf32 on gfx942 is a P4 performance question. `CUBLAS_PEDANTIC_MATH` -> default.
- Compile fixes beyond the earlier job: template-safe `cudaFuncSetAttribute`/`cudaFuncGetAttributes`/
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor`/`cudaLaunchCooperativeKernel` (function templates, not macros, since
  template-instance arguments carry commas), 3-argument `cudaGraphInstantiate` -> `hipGraphInstantiateWithFlags`,
  `__half2_raw` as two `unsigned short`, `__nv_fp8x2_e4m3` -> `float2`, `__hmax2(__half2)`, `__ldg(bf16)`, `__nanosleep`,
  `__trap`. Unused TMA/cluster mappings pruned; every remaining `#define` is used by the closure.
- With the new offload driver, PTX left in an emitted device function surfaces only at the device link
  (`ld.lld: error: ld-temp.o <inline asm>:1:2: invalid instruction  bar.sync s30, 64;`), not at `-fsyntax-only`.

### Bug found: triangleOutK at 64 channels (upstream, shared code)

`af3/src/fused256.cuh` `triangleOutK`: `for (ks0 = 0; ks0 < KS; ks0 += 8) for (d = 0; d < 8; ++d) ks = ks0 + d` writes
`xa[4..7]` of `xa[KS][4]` and reads channels 64-127 when KS = 4 (C = 64: AF2's template pair stack, `triangleOutRun<64,4,float>`
from evoformer.cuh's C == 64 fused triangle). On HIP every AF2 fast-path fold with a template stack went NaN (5caj-template
pLDDT 69.90, all 2106 atoms NaN) or lost the template (1brs-multimer-template pLDDT 37 vs 94.66). Located by bisection
(disabling template fast branches: no change; transition sets: no change; grid triangle attention at 64: no change; the C == 64
fused triangle: fixed), then an in-process comparison: `triIn256K<64>` output matched the unfused path (max diff 0.0078 of 12.4,
f16 rounding), the hipBLAS product was finite (max 17877), and `triangleOutRun` wrote 3,644,456 NaN into the pair. Fix: inner
bound `d < 8 && ks0 + d < KS`; identical code at C >= 128 (KS a multiple of 8).

## Lesson for cuda-to-rocm: an out-of-bounds index into an unrolled register array can be silent on nvcc and fatal on clang

Belongs in `diagnosis.md` (compiles, runs, wrong numbers). A fully unrolled loop that indexes a local array past its end
(`float xa[KS][4]` written for `ks` up to 7 when `KS` is 4) is undefined behavior. nvcc kept the stray values in dead
registers and the CUDA results were right on every card; clang (HIP) let them reach the output, so one specialization of a
shared kernel produced NaN on AMD while every other size passed. When exactly one template instance of a kernel misbehaves on
HIP, check its unrolled loop bounds against its array extents for that instance before suspecting the wavefront or the
library. Found in colabfold-cuda `triangleOutK` at 64 channels.

### Build commands (this host)

```
# ROCm: TheRock rocm[libraries,devel] 10.1.0 (hipcc on PATH, no nvcc)
bash build.sh af2 af3                              # gfx942 from offload-arch: 130 s
bash build.sh af2 af3 --archs="gfx942 gfx1100"     # fat binary, both link: 197 s
```
gfx1100 compile and link were also checked unit by unit with `-O3 --offload-arch=gfx1100` (af2.cu, af2 fp8pair.cu,
relax_lib.cu, af3.cu, af3 fp8pair.cu; link with standalone.o, `-lhipblas -lhipblaslt -ldl`): exit 0. No gfx1100 GPU here,
so no wave32 run.

CUDA no-regression compile: no nvcc on this host and the mi355 host is not reachable from a fleet job. Used NVIDIA's CUDA 13.5
toolchain wheels (`nvidia-cuda-nvcc==13.*`, runtime, cublas, cupti, cccl) installed with `--target` into the job directory,
`LIBRARY_PATH` pointing at unversioned symlinks for cublas/cublasLt/cudart, in a separate worktree of the pushed head:
`bash build.sh af2 af3 --archs="75 80 89 90 100"` -> `built af2 / af3 for sm_75,sm_80,sm_89,sm_90,sm_100`, exit 0, 101 s.
**Still owed:** sm_70 (CUDA 13 dropped Volta), i.e. the plan's `--archs="70 75 80 89 90 100"` with CUDA 12.8 on the mi355
host. The Volta path is the one the HIP build shares, so this compile matters.

### Weights and licences (ruling 2026-12-17)

No AlphaFold 3 weights were on this host at the start (`~/.cache/localfold` did not exist; a filesystem search for
alphafold3/af3 weight files found none), so nothing was deleted. No `--accept-model-terms`, no `fetch-weights alphafold3`,
no cf-af3 run without an explicit non-af3 `--model`. Fetched: `model_1_ptm`, `model_2_ptm`, `model_3_ptm`,
`model_1_multimer_v3`, `model_5_multimer_v3`, `boltz2`, `intellifold2`, `opendde` (all from huggingface.co/sokrypton/af3-any-model,
whose card lists per-model licences: https://huggingface.co/sokrypton/af3-any-model).

| model | verdict | evidence |
|---|---|---|
| AF2 (all five above) | use: CC BY 4.0 | https://github.com/google-deepmind/alphafold README "Model Parameters License": CC BY 4.0 |
| boltz2 | use: MIT | https://github.com/jwohlwend/boltz README: "All the code and weights are provided under MIT license ... academic and commercial uses" |
| intellifold2 | use: Apache-2.0 | https://huggingface.co/intelligenAI/intellifold card: licence apache-2.0, "code and model parameters ... free for both academic research and commercial use" (no separate v2 statement) |
| opendde (v1) | use: Apache-2.0 | https://huggingface.co/aurekaresearch/OpenDDE card: Apache-2.0 for code and v1 weights |
| af3 | skip: ruling | DeepMind AF3 terms |
| protenix2 | skip: proprietary | https://github.com/bytedance/Protenix README: "The model weights of Protenix-v2 are proprietary ... not released under any open-source license" |
| opendde_v2 | skip: conditional, for jeff | OpenDDE-v2 Community License (same card): commercial R&D allowed, but a hosted service needs a written agreement with Aureka and attribution/onward-transfer duties apply. Not plainly commercial-clear |
| rosettafold3 | skip: unverified | af3-any-model card says BSD-3-Clause; the RF3 own licence file (RosettaCommons/foundry `LICENSE.md`) could not be read, and RosettaCommons download pages say commercial users need a paid licence |
| helico | skip: unverified | https://github.com/Open-Athena/helico: code Apache-2.0, no licence stated for the weights |
| openbind0, mol1 | skip: unverified | not on the af3-any-model card; no licence found |

### Gate results at 7685bcd's tree (gfx942, default path = `--no-fp8` here, since fp8Tensor() is false)

First fold, 6MRR, cf-af2: `--exact` RMSD 1.883 / pLDDT 85.35 / pTM 0.6084, `--no-fp8` and default 1.884 / 85.34 / 0.6084
(A100 baseline 1.884 / 85.44 / 0.6084). cf-af3 boltz2 6MRR: all three paths 0.581 / 96.48 / 0.8113 (baseline 0.578 / 96.49 / 0.8093).

`python3 af2/gate.py --only=folds,refusals,served,multi --tmp=<job>/af2-gate`: 29 of 33 lines ok, exit 1 on 4 MOVED:
- ok: 6mrr, 5caj-template 0.208/97.46/0.9274 (0.209/97.46/0.9273), 1brs-multimer-template 0.284/94.91 (0.323/94.66),
  6mrr-x12-monomer, 5caj-msa, 5caj-msa-defaults, 5caj-template-model2, 5caj-two-slots, both refusals, served (all 17 folds
  rms 0.0000 against their cold folds), multi (3 checks).
- MOVED: 5caj-seq 21.826/31.97/0.2131 (22.636/32.14/0.2133); 1brs-multimer 17.285/38.41 (17.68/38.35); 5caj-seq-model3
  22.999/31.31 (22.701/31.88); 1brs-multimer-template-model5 0.244/95.75/0.9106 (0.388/95.52/0.9095).
- Each MOVED case agrees with this card's own fp32 `--exact` fold: 5caj-seq 21.882/31.95, 5caj-seq-model3 23.136/31.18,
  1brs-multimer 17.175/38.36, model5 0.245/95.75/0.9106. Three are low-confidence (pLDDT 31-38) chaotic folds; model5 lands
  closer to the crystal than the A100. Reading: arithmetic (f32 here where the A100 baseline ran TF32), not a fault. This is
  plan open question 3 (per-card baselines, `gate.py --write` for AMD cards) and needs jeff.
- First run (before the triangleOutK fix): 12 failed, every template case NaN or template lost.

`python3 af3/gate.py --only=boltz2,intellifold2,opendde,defaults --tmp=<job>/af3-gate`: exit 0. boltz2-6mrr 0.581/96.48/0.8113,
intellifold2-6mrr 1.612/85.19/0.7007 (1.581/85.41/0.7018), opendde-6mrr 0.820/89.57/0.8736 (0.823/89.58/0.8727),
boltz2-5caj-template 0.267/97.76/0.9757 (identical to baseline), `--defaults rows` ok.
- AF3 served arm through a model-filtered driver (the gate's own `served_arm` fetches every model's weights, af3 included,
  and `served_seeds` runs cf-af3 with no `--model`, i.e. af3): boltz2 3 folds, intellifold2 2, opendde 2, all rms 0.0000.
- Skipped AF3 gate cases (licence): af3-6mrr, af3-6mrr-gol-sep3, af3-dna-duplex, af3-dna-5cm, af3-kitchen-sink, af3-glycan,
  af3-5caj-msa, af3-5caj-template, af3-1brs-template (ruling); protenix2-6mrr (proprietary); opendde_v2-6mrr (conditional
  licence); rosettafold3-6mrr, helico-6mrr, helico-5caj-contacts, openbind0-6mrr, mol1-6mrr (unverified); `served seeds`
  (defaults to af3). So the ligand, nucleic-acid, glycan and modified-residue paths have no AMD evidence yet: those cases
  are all af3-model. 4 of 20 fold cases ran.

`python3 dev/test_trunk.py af2 --model=model_1_ptm` and `af3 --model=boltz2`: PASS for `--exact`, `--no-fp8` and default.

Not run, owed:
- af2 oracle arm: needs `af2/data-*/oracle` from `af2/oracle.py`, which imports the reference `alphafold3.af2` from a checkout
  of sokrypton/alphafold3 (af3-any-model code; the AF3 source licence is Apache-2.0, checked) under JAX, plus DeepMind's AF2
  `params_model_*.npz` (CC BY 4.0). Not built this round (JAX environment and the reference's C++ build); the input side is
  `cpp/featurise/af2-featurise`, the C++ form of `export_input.mjs`.
- `--exact` against an NVIDIA `--exact` fold of the same inputs (needs an NVIDIA host).
- omm relax (`--relax`, `test_gpu`, `test_relax`): compiled into cf-af2 (relax_lib.cu), not exercised.
- `--gpus=2` (IPC path): not run; this job is pinned to one GPU.
- Performance: the fast path is the Volta emulation (af2 6MRR default 567 ms vs `--exact` 148 ms; 5caj-msa 10.2 s). P4.

### Questions for jeff (from this round)

1. Per-card baselines (plan Q3): may AMD gate baselines be recorded, given the four MOVED cases agree with this card's fp32
   `--exact` folds?
2. opendde_v2 and rosettafold3: use them for validation or keep skipping (licence notes above)?
3. AF3-model-only gate paths (ligands, DNA, glycans, modified residues, templates on af3) have no AMD coverage under the
   weights ruling; is boltz2 (MIT) acceptable as the stand-in for those inputs (it would need new, non-upstream cases)?

### First delivery (jeff, 2026-12-17)

Option A: the eight deferred models (ef2, bioemu2, rfd4p, msap, mfold, plm, omm, grad) stay `scoped_out`
in surface.json; the P4 speed pass (deferral `colabfold-cuda-p4-speed`) is OWED, so `pr_ready` waits for
it. The first delivery is cf-af2 + cf-af3, correct and fast. surface.json is updated to match after the
round-one porter job releases the lock.

### OpenDDE-v2 and RoseTTAFold3 weights (jeff, 2026-12-17)

Keep skipping both, erring toward caution: OpenDDE-v2's community licence carries service and
onward-transfer conditions, and RoseTTAFold3's commercial terms are unverified. Revisit only if AMD legal
clears them. cf-af3 is validated through boltz2, intellifold2 and opendde (v1).

### Boltz-2 stand-in for af3-only gate inputs (jeff, 2026-12-17)

The nine af3-model gate cases' inputs (6mrr, 6mrr-gol-sep3, dna-duplex, dna-5cm, kitchen-sink, glycan,
5caj-msa, 5caj-template, 1brs-template) are run with `--model=boltz2` on each AMD gate platform and on an
NVIDIA baseline; AMD is held to the NVIDIA result under the same pass and
per-card-baseline rules as the gate. These are validation commands recorded here, not new cases in
upstream's `gate.py`.

Baseline GPUs (jeff, 2026-12-17): no H100 was free, so the NVIDIA side runs on the Slurm cluster's V100
(sm_70, the same Volta path the HIP build uses) for `--exact` and `--no-fp8`, and on the RTX PRO 4000
Blackwell (sm_120) for FP8. Not yet run.
