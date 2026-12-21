# physicsnemo notes

## Intake screen (2026-11-12)

Origin: Jeff Daily's 2026-11-12 ruling on a third-party "AMD AI software gap" list -- validation project (probably runs on ROCm through PyTorch and Warp, never tested on Instinct, Radeon or Windows).

- Upstream: https://github.com/NVIDIA/physicsnemo, default branch `main`, active (pushed 2026-11-12), not archived. NVIDIA org: no upstream PR expectation beyond a docs/packaging change; licence must be clean file by file.
- Licence: Apache-2.0 (LICENSE.txt), tier 1. `utils/licenses.py scan-nvidia` on a depth-1 clone flagged 6 files (`physicsnemo/datapipes/benchmarks/kernels/*.py`, `examples/minimal/neighbor_list/warp_neighbor_list.py`); read by hand, all six are SPDX Apache-2.0 files whose ImportError message says Warp "is under the NVIDIA Source Code License (NVSCL)" -- a stale remark about Warp's old licence, not a licence on the file. Clean. No submodules.
- CUDA surface: no `.cu`/`.cuh` files. Pure Python on torch>=2.13 plus `warp-lang>=1.17.0` as a core install dependency (Warp kernels in datapipes, mesh, neighbour lists).
- Duplicate effort: no ROCm/AMD/HIP issues, PRs or branches upstream; no AMD-Ecosystem or ROCm fork; no community ROCm repo found.

## Dependencies

- `warp-lang` (NVIDIA/warp) is a hard install dependency, so validation cannot run until Warp has a working ROCm build. MOAT project `warp` (dev line; release lines warp-1.14..1.19) exists; recorded with `set-deps physicsnemo warp`. physicsnemo requires warp>=1.17, so the matching release lines are warp-1.17+ or the dev line.
- Optional CUDA-only extras: `transformer-engine-cu12/cu13` (ROCm substitute: ROCm/TransformerEngine), `natten-cu12/cu13` (no ROCm wheel; NATTEN has a CPU/flex-attention fallback -- gap to check), RAPIDS (cuML/cuDF via pypi.nvidia.com, no ROCm build: gap, out of scope), torch-scatter/torch-cluster (build from source on ROCm). `nvtx` is a hard dependency but is a no-op Python package without NVIDIA tools.

## Validation scope

- Delivery route: fork-only validation fixes on AMD-Ecosystem/physicsnemo, plus at most one upstream docs/packaging PR (ROCm install path in README/pyproject indices) if the suite passes. Most real fixes are expected to land in the Warp port, not here.
- GPU gate: upstream pytest suite `test/` (markers `cuda`, `multigpu_static`, `multigpu_dynamic`; `--multigpu-*` flags for the distributed shards), run with ROCm torch and the MOAT Warp build; supplement with `examples/minimal` Warp examples. Record skips for natten / transformer-engine / RAPIDS tests separately from failures.
- ROCm risks: Warp ROCm maturity (gate), pyproject pins CUDA torch indices (cu129/cu130) so `uv sync` will not pick ROCm torch without an override, natten and RAPIDS gaps.
- Windows: no upstream Windows story (README documents Linux CUDA 12/13 backends only; CUDA 12 backend explicitly Linux-only). Suggest a windows waiver; only Jeff approves one.
- Existing AMD work to back: none found upstream or in the community.

## Decision 2026-11-23 (Jeff Daily): adopt, fork requested now

Asked to adopt or decline, jeff answered "Option A": adopt physicsnemo and add it to the admin fork request now. Work does not start until Warp 1.17 or later runs on ROCm (the `warp` dependency holds it). It is NVIDIA-owned: the fork is the deliverable, with at most one small documentation pull request upstream, which jeff approves like any upstream write. The fork itself is an admin's act and is still outstanding.

## Planning (2026-12-02, linux-gfx942 MI300X host, planner; no GPU used, nothing built)

### Decisions jeff must make before a porter starts

**Q1 (blocking): which ROCm Warp is physicsnemo's dependency?** physicsnemo requires `warp-lang>=1.17.0` (`pyproject.toml`; `uv.lock` pins 1.17.0). Recorded `depends_on` is `warp`, the development line. Its real state today (`moatlib.py show warp`): stage `unclaimed`, no fork_url, and its intake record still says `decline / ported-elsewhere` (the 2026-11-10 take-up ruling did not change the state). `deps` reports physicsnemo `WAITING on warp`. The validated Warp lines are `warp-1.14` and `warp-1.15`, both `review-passed` and validated on gfx942, gfx950, gfx90a, gfx1100 and gfx1201 (1.14 also on Windows gfx1151). Neither satisfies `>=1.17`. Upstream Warp is at v1.20.0. AMD-Ecosystem/warp also has `amd-integration-halo` (1.17.0.dev4) and `amd-integeration-dev` (1.18.0.dev2).
- A. Keep `depends_on: [warp]`. physicsnemo waits until someone starts the dev line, which no record schedules today.
- B. (recommended) Walk the release lines forward to 1.17 (scaffold `warp-1.16`, then `warp-1.17`, per the 2026-11-10 walk-forward ruling) and re-point `depends_on` to `warp-1.17`. Then physicsnemo validates against the `1.17.0+rocm10.2.N` wheel, which is the version upstream's lock file names. If upstream physicsnemo raises its floor before then, the line follows the floor.
- C. Run an early, non-gating smoke run now against the `warp-1.15` wheel, with the pin overridden in the validation venv only (nothing committed). It is cheap, and it may find physicsnemo-side ROCm issues early. But anything that uses a 1.16/1.17 Warp API fails, and it is not evidence at the declared requirement. This can be combined with B.
- D. Use an AMD dev branch (`amd-integration-halo` / `amd-integeration-dev`) as the environment. This conflicts with the 2026-11-11 base ruling (AMD branches are reference material only), and those are dev versions, not releases. Not recommended.

**Q2 (blocking, scope): what does the gate cover?** physicsnemo imports several optional NVIDIA-only backends. Under the standing rule, a cut needs your answer.
- A. (recommended) Gate on the core package plus upstream's whole `test/` suite (including `experimental/` and its Triton kernels), the multi-GPU shards, `make doctest`, and the dataset-free `examples/minimal` scripts. Install and test the optional backends that have a ROCm build: ROCm/TransformerEngine, ROCm/apex, PyG with torch_scatter/cluster/sparse (pyg-rocm-build or sdist), ROCm CuPy (MOAT `cupy`), and DGL if a ROCm build for torch 2.13 exists. Record as gaps, with their tests left to upstream's own `requires_module` skips: NATTEN (MOAT `cant-port`), RAPIDS cuML/pylibraft/rmm (ROCm-DS's domain), DALI (rocAL is not a drop-in), nvFuser (the code falls back to PyTorch), TensorRT, and earth2grid (a CUDA extension). Scope out the full training recipes under `examples/<domain>` (external datasets, multi-hour runs) and the `benchmarks/` asv suite.
- B. Same as A, plus a small follow-on MOAT port of NVlabs/earth2grid (2 `.cu` files, HEALPix padding) so that the 33 earth2grid-marked tests (DLWP-HEALPix, healda) run. That needs an intake, your adoption and a fork. It could be a non-blocking follow-on rather than a dependency.
- C. Narrower: core plus `test/`, with every optional backend skipped. This is the cheapest, but it leaves the TransformerEngine, apex and PyG paths unvalidated on ROCm.
- D. Wider: A plus short runs of selected example recipes with public data.

**Q3 (not blocking the porter): the upstream deliverable.** Your 2026-11-23 ruling allows at most one small docs PR.
- a. (recommended) A README ROCm install subsection: ROCm torch index, ROCm Warp wheel, then physicsnemo.
- b. Also a `rocm` extra in `pyproject.toml`. This is awkward, because `[tool.uv.sources]` would have to point at a Warp wheel index that NVIDIA does not host.
- c. Nothing upstream; the README section stays on the fork.

### What the planner found
- Upstream `main` `07b1e7e065d8` (2026-12-02). The fork `main` is at `67ad3797`, an older mirror, with no `moat-port` yet. The porter fast-forwards the mirror first.
- Build type `python` (hatchling, no compiled code; `set-ext-type physicsnemo python`). `surface.py generate` floor is empty; 66 components were added by hand in `surface.json` (13 Warp kernel areas, 4 Triton kernel areas, CUDA graphs, distributed, 11 optional backends, 15 test directories plus multigpu static/dynamic and doctest, 15 example areas, benchmarks, ROCm install docs). covered/scoped_out/owed are left empty until Q1/Q2 are ruled.
- CUDA surface: Warp in 97 package files (`wp.from_torch` x355; `wp.Mesh`, `wp.HashGrid`, tile reductions in `experimental/nn/symmetry/fused_norm_kernels.py`; no textures, volumes, fem, sparse or capture API). There are about 75 `@triton.jit` kernels, all in `experimental/` (isla, healda, deformer), plus torch CUDA graphs, `torch.compile` and NCCL.
- Fixes already known for the porter: `test/experimental/models/isla/test_isla_tree_read.py:2969` (`int(torch.version.cuda.split(".")[0])` raises on ROCm), and `experimental/models/isla/_geo_kernel.py:661` `_blackwell()` (`get_device_capability()[0] >= 10` is true on gfx11/gfx12, so RDNA takes the Blackwell launch tuning; tuning only, check on wave32).
- Optional dependency states (`moatlib.py show`, dispositions): TransformerEngine `ported-elsewhere` (ROCm/TransformerEngine); NATTEN `cant-port`; cuML/raft/rmm `ported-elsewhere` (ROCm-DS); DALI `skip` (rocAL); pytorch_scatter and pytorch_cluster `already-supported`; MOAT `cupy` `review-passed` (ROCm/cupy, validated gfx1201, gfx90a, windows-gfx1151); earth2grid unclaimed (2 `.cu`); `earth2studio` held out of scope (2026-11-12), and it does not depend on this project.
- Plan, risks (Warp >= 1.17, ROCm SDK coherence between the torch and warp wheels, Warp wave32 tiles, Triton tolerances and exactness asserts, CUDA graphs, RCCL and symmetric memory in `halo_scatter.py`, data-dependent skips), validator commands and the CUDA no-regression approach are in `plan.md`.
- The project stays held by its dependency in the selector until Q1 is ruled and the chosen Warp line validates.

## Ruling 2026-12-17 (jeffdaily): question 1, physicsnemo depends on warp-1.17

Option B: `depends_on` is now `warp-1.17` (the release line released 2026-12-17, validated on linux-gfx942, gfx1100, gfx1201 and windows-gfx1151 at 01543347), so physicsnemo validates against the ROCm Warp 1.17.0 wheel its lock file names. If upstream raises its warp floor before the port lands, the dependency follows the matching line. Question 2 (scope of the gate) is still open and blocks the porter; question 3 does not.

## Ruling 2026-12-21 (jeffdaily): question 2, the gate's scope

Option A, revised:
- Gate on the core package, upstream's whole `test/` suite (including `experimental/` and its Triton kernels), the multi-GPU shards, `make doctest` and the dataset-free `examples/minimal` scripts.
- Install and test the optional backends with ROCm builds: ROCm/TransformerEngine, ROCm/apex, PyG with torch_scatter/cluster/sparse, MOAT `cupy`, DGL if a ROCm build exists, and AMD's ROCm-DS ports in AMD-Ecosystem, which keep the RAPIDS Python names: `rmm` from hipMM and `pylibraft` from hipRAFT (also `cuvs` from hipVS if physicsnemo reaches it). ROCm-DS 26.10 targets ROCm 10.0; check whether its wheels or a source build work on ROCm 10.2, and if not record exactly why.
- Gaps, with upstream's own skips: cuML (no AMD port found, and physicsnemo's code does not import it), NATTEN, nvFuser, TensorRT (MIGraphX is the AMD analogue, not pursued).
- DALI: a gap this round. AMD's equivalent is rocAL (ROCm/rocAL, a DALI-like Python API, not a drop-in). physicsnemo calls `nvidia.dali` in its climate/ERA5 and mesh datapipes (`external_source`, `normalize`, `resize`, `cast`); the porter sizes a rocAL path for them as a question for Jeff.
- Scoped out: the full training recipes under `examples/<domain>` and the `benchmarks/` asv suite.
- earth2grid (option B): an intake for NVlabs/earth2grid starts in parallel; it does not block physicsnemo, and its 33 marked tests stay skipped until it lands.
