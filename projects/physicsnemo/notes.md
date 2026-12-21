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

## Porter round 1 (2026-12-21, linux-gfx942, MI300X, fleet job mi300b-20261221-111729)

Requested by jeff Daily: the porter round defined by the 2026-12-17 (Q1) and 2026-12-21 (Q2) rulings. One MI300X (dispatcher pin `HIP_VISIBLE_DEVICES=5`, kept), so the two-GPU shards were not run (below). Lock taken with `set-state physicsnemo linux-gfx942 porting`. Every GPU run under `ulimit -c 0` and a `timeout`; job venv `$FLEET_VENV` (Python 3.11.17) with `$FLEET_VENV/bin` first on PATH.

**Stopped in `porting`, lock released.** The port is pushed and its own failures are fixed; three ISLA numerical cases, the TE GEMM failures and the two-GPU shards are open (list at the end of this section).

### Base and fork

- `moatlib.py mirror-branch physicsnemo`: fork `main` fast-forwarded `67ad3797` -> `c34108443f3b` (upstream `main`, "Move the GLOBE legacy import path tests to test/experimental/models (#2475)"), and `moat-port` created as an exact copy at **base `c34108443f3b`**. `protect-fork physicsnemo` installed the fork pre-push hook. Clone at `projects/physicsnemo/src` (remote `upstream` = NVIDIA/physicsnemo).
- Upstream changes since planning: `physicsnemo-ops` (NVIDIA/physicsnemo-ops, Apache-2.0, pinned by git sha `dd1b00c8`) is now a hard dependency; it is pure Python (torch and Triton implementations of knn/sdf/FPS/radius search) with an optional compiled `physicsnemo-ops-backend` wheel, not installed. physicsnemo's knn now goes through it, so physicsnemo no longer imports pylibraft. `isla/test_isla_tree_read.py`'s `torch.version.cuda` arithmetic (plan item 1) is gone upstream; `isla/_triton.py`, `_fused_basis.py` (`_PTX`, Gluon) and `_fused_read.py` already gate on `torch.version.hip`.
- Upstream requires DCO sign-off (CONTRIBUTING.md "sign-off"), so every commit is `git commit -s`.

### Commits on `moat-port` (`c3410844..0ff52646`, pushed)

| sha | title | what |
|---|---|---|
| `bd439bf0` | [ROCm] ISLA: count a warp vote with a 64-bit ballot on HIP | `_geometry._warp_count` native snippet: Warp compiles AMD kernels with `__CUDA_ARCH__` defined, so HIP took `__ballot_sync(0xffffffffu, ...)` and hipRTC refused the 32-bit mask ("HIP kernel build failed with error code 6", 276 baseline failures). HIP branch `__popcll(__ballot(...))`, wave32/wave64 correct (callers only test `> 0`). |
| `dc288ce8` | [ROCm] HealDA: use libdevice sin and cos on ROCm | ROCm Triton's libdevice has no `fast_sinf`/`fast_cosf` (6 failures). |
| `7eb90767` | [ROCm] Find rmm, pylibraft and CuPy under their AMD wheel names | `version_check` alternate distribution names `amd-hipmm`, `amd-pylibraft`, `amd-cupy`; without it `RMM_AVAILABLE` is False and `unified_gpu_memory` silently does nothing. |
| `e144f8c8` | Import rmm's CuPy allocator from rmm.allocators.cupy | upstream bug (shared): `rmm_cupy_allocator` was imported from `rmm.allocators.torch`. |
| `ed0e4616` | Skip the mesh datapipe test when DALI is not installed | shared test fix (2 failures without DALI). |
| `144e3590` | Skip the Gluon occupancy test when its module does not import | shared test fix: Triton 3.9 has no `gluon...blackwell.get_tmem_reg_layout`, AttributeError escaped `importorskip` (4). |
| `10e89dca` | [ROCm] Reuse one Warp guard stream per device on ROCm | `FunctionSpec.warp_stream_scope` created and destroyed a blocking guard stream per scope; `hipStreamDestroy` blocks the host until the stream's pending work finishes (measured 0.38 s behind a 380 ms kernel, raw HIP via ctypes), so every Warp scope exit was a host sync and ISLA's side stream never overlapped (7 serial failures in second_stream/query_shared/hidden_syncs). HIP keeps one guard per device. |
| `f1fd226c` | [ROCm] ISLA tests: skip the PTX table-load fallback test on ROCm | the PTX path is CUDA-only by upstream design (`_PTX`). |
| `fab5dbd1` | [ROCm] ISLA tests: compare NaN places, not NaN sign bits, on ROCm | Triton kernel NaNs carry the sign bit (`0xfff8...` vs torch `0x7ff8...`), all finite values bitwise equal (319/86016 and 3/1512 values). |
| `adc4da10` | [ROCm] Sobolev tests: allow 2e-6 for the float32 Warp adjoint on ROCm | float32 Warp CG adjoint residual floors at 1.07e-6 to 1.10e-6 (tolerance 1e-6) even at 4096 iterations; forward reaches 7.4e-7; float64 and the torch implementation converge. |
| `65819526` | [ROCm] README: document installing on AMD GPUs | "AMD GPUs (ROCm)" subsection under Installation Options (Q3 candidate). |
| `cad6f313` | [ROCm] Key the reused Warp guard stream by the device's name | fixes my `10e89dca` for `test_function_spec`'s string-device stand-in (4 failures in the final run), and the test now checks reuse on ROCm. |
| `81c45577` | Skip the apex GroupNorm diffusion tests when apex lacks GroupNorm | shared test fix: ROCm/apex has no `apex.contrib.group_norm`; 48 cases failed instead of skipping. |
| `6f047501` | [ROCm] Hide HIP devices too in the no-CUDA registration test | with `HIP_VISIBLE_DEVICES` set, HIP ignores `CUDA_VISIBLE_DEVICES=""` (verified: `torch.cuda.device_count()` 1 vs 0). |
| `0ff52646` | [ROCm] Hide HIP devices too in the CPU Muon distributed workers | same cause; FSDP2 checkpoint cases picked NCCL for CPU tensors (4). |

Every commit: ruff check/format clean with `--force-exclude` (the project's excludes), `jargon.py --port physicsnemo` clean before each push, plain pushes. CUDA path: every package change is `torch.version.hip`-gated or a HIP-only preprocessor branch, except the two shared fixes `7eb90767` (lookup table; no effect when the usual distributions are installed) and `e144f8c8` (an upstream bug fix); not compiled or run on NVIDIA (no compiled code in physicsnemo).

**Squash list (PR-prep only, no amend after push):** (1) every commit body is hard-wrapped at about 72 columns in `bd439bf0`..`adc4da10` and `65819526`; bodies should be one line per paragraph. (2) `10e89dca` says "8 failures before"; the serial count was 7 (10 under xdist).

### Environment (what worked)

- ROCm 10.2 SDK and torch, from TheRock's index into the job venv (`--ignore-installed`, shadows the image's linked 10.1): `rocm[libraries,devel,device-gfx942]==10.2.0`, `torch==2.13.0+rocm10.2.0` (upstream's `uv.lock` pin), `torchvision==0.28.0+rocm10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, with `--index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple`. **The torch wheel needs its device extra** (`amd-torch-device-gfx942==2.13.0+rocm10.2.0`, i.e. `torch[device-gfx942]`): without it every kernel fails with `hipErrorInvalidKernelFile`. The job venv also needed the amdsmi `.pth` (moat-porting "Fleet hosts"): `device_count()` read 0 until `$(rocm-sdk path --root)/share/amd_smi` was put first.
- Warp: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (the released value), installed with `--no-deps`. Banner "Warp 1.17.0+rocm10.2.amd0 initialized: ROCm 10.2, HIP runtime 7.17", "AMD Instinct MI300X".
- physicsnemo: editable install of the fork with `.[mesh-extras,model-extras,datapipes-extras,uq-extras,sym] --group dev` and a constraints file pinning the ROCm torch/torchvision/triton/warp/rocm versions (pip kept them). Then tensorboard 2.22 and protobuf >= 6.33.6 (the venv's old tensorboard used `np.string_`, removed in NumPy 2). numpy 2.4.6.
- **Optional backends:**

| backend | how | result |
|---|---|---|
| hipMM (`rmm`) | AMD PyPI `amd-hipmm 5.0.0` + `amd-libhipmm` + `amd-rocmds-logger` from `https://pypi.amd.com/rocm-10.0.0/simple/` (no 10.1/10.2 index: 403) | **works on ROCm 10.2**: imports, `DeviceBuffer`, `rmm.reinitialize(pool_allocator=True)`; `unified_gpu_memory` gives torch the pluggable rmm allocator and CuPy `rmm.allocators.cupy` (after `7eb90767` and `e144f8c8`). The wheels declare no ROCm dependency and link `libamdhip64.so.7` by soname, which the 10.2 pip SDK provides (loaded through torch). |
| hipRAFT (`pylibraft`) | `amd-pylibraft 2.0.0` + `amd-libraft 2.0.0` + `hip-python-interop`/`rocm-bindings-hip 10.0.0.0.1.2` from the same index | **works on ROCm 10.2 with one environment fix**: its extensions carry `RPATH /opt/rocm/lib/llvm/lib:/opt/rocm/core-10.0/lib/llvm/lib` and need `libomp.so`, which a pip-SDK host does not have there; with `LD_LIBRARY_PATH=$SP/_rocm_sdk_core/lib/llvm/lib` it imports and `pylibraft.random.rmat` runs on the GPU. Device code targets only gfx90a/gfx942/gfx950 (no gfx1100: the wave32 host cannot run it). 2.0 ships only `common, config, random, sparse` (no `neighbors`, `distance`). physicsnemo no longer imports pylibraft (its knn moved to physicsnemo-ops), so nothing in the suite exercises it. Not tried: hipVS/`cuvs` (physicsnemo does not reach it). |
| CuPy (MOAT `cupy-14.2`) | source build of `ROCm/cupy` `release/14.2.0.amd0` at `8783b15e1` (`--recurse-submodules`), `CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=19`, `--no-build-isolation`, cython 3.2.9, fastrlock | **works**: `cupy 14.2.0`, `is_hip` True, gfx942, sums, FFT, random, torch interop. No released cupy-14.2 wheel exists yet. |
| PyG | `torch_geometric` (PyPI); `torch_cluster 1.6.3` from the PyPI sdist (builds as is, 20 min); `torch_scatter` from rusty1s/pytorch_scatter git `f514c10` (master already carries the 64-bit `warp_mask_t` for HIP; the 2.1.2 sdist does not and fails on the 32-bit `__shfl_*_sync` mask); `torch_sparse` from rusty1s/pytorch_sparse `ef897d8` **with a local patch** (its three `at::Half` shuffle wrappers in `csrc/cuda/utils.cuh` widened to the same `warp_mask_t`; not upstreamed) | all build with `FORCE_CUDA=1 PYTORCH_ROCM_ARCH=gfx942 --no-build-isolation`; scatter/spmm/knn_graph correct on the GPU. |
| apex | `ROCm/apex` `3f0b5b1` (1.17.0a0), `APEX_BUILD_APEX_C=1 APEX_BUILD_AMP_C=1 APEX_BUILD_FUSED_ADAM=1 APEX_BUILD_FUSED_LAYER_NORM=1` | builds; FusedLayerNorm (max diff 4.8e-7) and FusedAdam work. **No `apex.contrib.group_norm` in ROCm/apex**: physicsnemo's `use_apex_gn=True` paths are a gap (their tests now skip, `81c45577`). |
| TransformerEngine | `ROCm/TransformerEngine` tag `v2.19_rocm` (`5035366fa`), submodules depth 1, `NVTE_FRAMEWORK=pytorch NVTE_ROCM_ARCH=gfx942 NVTE_USE_ROCM=1 NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0`, `HIP_DEVICE_LIB_PATH`/`CMAKE_PREFIX_PATH` from the SDK root | builds in about 22 min (`transformer_engine 2.19.0+5035366fa`); `te.Linear`/`te.LayerNormLinear` forward and backward work in fp32/bf16/fp16. AMD publishes TE wheels only up to ROCm 7.2.4 (repo.radeon.com/rocm/manylinux). Fused attention backends were left out to save build time; set `NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0` at run time too. |
| DGL | not installed | no ROCm build for torch 2.13 found; tests skip (`requires_module`). |
| DALI, NATTEN, nvFuser, TensorRT, cuML, earth2grid | not installed | gaps per the ruling; tests skip. |

Host caveats: the TheRock torch 2.13 wheel uses OpenBLAS (`BLAS_INFO=open`); on this 384-CPU host batched float64 `torch.linalg.solve_ex` corrupts the heap or segfaults unless `OPENBLAS_NUM_THREADS` <= 8 (deferral `therock-torch-213-openblas-cpu-defects`). Every run below sets `OPENBLAS_NUM_THREADS=8`. Port 12345 on this host is held by a root-owned listener outside this container. The fleet sets `PYTHONPATH=<job>/pylib` (MOAT tooling's own packages); a fresh venv validated with `python -I` needs `PYTHONPATH` unset at install time or pip skips `typing_extensions`.

### Test results (gfx942, head `0ff52646` except where noted)

Final full run (`python -m pytest test/ --ignore-glob='*docs*' --ignore-glob='*examples*' -n 8 --dist loadfile --timeout=1800`, from the checkout, under `utils/timeit.sh physicsnemo test`, at `adc4da10`): **27665 passed, 107 failed, 3942 skipped, 47 xfailed** of 31762 collected, 48:49. Baseline before any fix (`c3410844`, no optional backends): 26036 passed, 342 failed, 3856 skipped, and about 1480 tests not run (xdist INTERNALERROR after three worker crashes, the OpenBLAS segfault among them).

| test dir | pass | fail | skip |
|---|---|---|---|
| active_learning | 102 | 0 | 0 |
| core | 171 | 4 (fixed by `cad6f313`) | 5 |
| datapipes | 1024 | 0 | 124 |
| diffusion | 7283 | 0 | 270 |
| distributed | 177 | 4 (port 12345, env) | 66 |
| domain_parallel | 50 | 1 (fixed by `6f047501`) | 2424 |
| experimental | 5594 | 28 | 548 |
| mesh | 8203 | 0 | 52 |
| metrics | 299 | 1 (port 12345, env) | 5 |
| models | 1572 | 63 | 132 |
| nn | 1939 | 0 | 220 |
| optim | 149 | 4 (fixed by `0ff52646`) | 32 |
| sym | 15 | 0 | 0 |
| utils | 1087 | 2 | 107 |

Every failure of the final run, classified (serial reruns with `--timeout=300` after `0ff52646` unless noted):
- **Fixed in the port** after the run: 48 apex GroupNorm (`81c45577`), 4 function_spec (`cad6f313`), 1 registration (`6f047501`), 4 Muon (`0ff52646`): rerun 4 passed + 46 passed / 32 skipped + 42 skipped.
- **xdist contention or working directory only** (pass serially): dhariwal/song_unet/swinrnn/hybrid_meshgraphnet/super_res_net checkpoint and pix2pix deploy (shared `checkpoint.mdlus`/`model.onnx` in one cwd), nonblocking_logger timing, second_stream `after_ready`, song_unet_pos_embd: 9 passed serially.
- **Environment, TheRock torch CPU BLAS** (26): ISLA CPU goldens (13 incl. their CUDA-vs-CPU-golden cases) and Wigner float64 orthogonality (10, ~3e-6 error, CPU and CUDA); the same 136 CPU tests all pass under the PyPI `torch 2.13.0+cpu` (MKL) in a separate venv (`$FLEET_VENV/cpuref`). Elementwise CPU float64 math in the ROCm wheel is sub-ulp, so the op is not narrowed. Deferral `therock-torch-213-openblas-cpu-defects`.
- **Environment, port 12345 in use** (5): test_manager x4, metrics means_var; fail with EADDRINUSE, serial too.
- **Dependency, torch hipBLASLt GEMM under graph capture** (5): afno/modafno/fno/fully_connected `*_optims[cuda]` and `test_capture_training` hang in autograd backward inside `torch.cuda.graph`. Reproduced with a one-layer `nn.Linear` backward under capture (forward capture is fine; every `capture_error_mode` hangs); `TORCH_BLAS_PREFER_HIPBLASLT=0` (rocBLAS) makes it pass, and the 5 tests pass with it. Not physicsnemo. **Needs a deferral and a newer-ROCm rerun** (not registered this round; next step).
- **Dependency, TransformerEngine** (4): flare/geotransolver/transolver `*_te_activation_checkpointing` and GraphCast `te_optims[pyg]` fail serially in TE's wgrad GEMM: "Unable to find any suitable algorithms" (hipBLASLt). Plain TE Linear/LayerNormLinear backward works; the failing shapes/dtypes were not isolated. Open.
- **Open, ISLA numerics on GPU** (3), not classified:
  - `test_tree_read_cuda_matches_cpu_float64[0.0, 0.5]`: GPU vs CPU differ by 1.82e-9 (atol 1e-9) in `v` (9.6e-10 in `p`); both CPU builds agree to 1.6e-15, so the difference is on the GPU path. Warp float64 sqrt/sin/cos/exp/log/atan2/pow/acos/tanh/erf on HIP are within 2.3e-16 relative (checked against mpmath), so not Warp math. Next: bisect the torch GPU ops of the reference read (cdist/matmul through hipBLASLt in float64).
  - `test_isla_smooth_direction::test_the_fast_kernels_match_the_reference_kernels[fp32]`: `frame_assign` 2.83e-6 vs bound 2.58e-6 against a CPU float64 model; could be the CPU-BLAS issue or a float32 kernel difference; not split.
  - `test_isla_tree_intrinsic::test_intrinsic_walk_is_the_box_walk_certified[3-dtype1-cuda-reference]`: every certification assertion passes; the negative control (the unmargined float32 test must wrongly accept some node) finds none on the GPU reference walk. Likely float32 matmuls without TF32-like rounding on MI300X; the control would need a ROCm-specific case. Not changed.
- Skips (final run): 2537 need `--multigpu-*`; 387 slow ISLA (`ISLA_RUN_SLOW_TESTS`); 325 `requires_module` (missing optional backends: natten, earth2grid, dgl, nvidia.dali, nvfuser, makani, ...); 41 missing CI data (`TEST_DATA_DIR`/NFS); 35 onnxruntime; 26 "no libdevice of torch's CUDA release" (ISLA interpolated normals' Triton kernels need CUDA's libdevice for torch-matching atan2, so on ROCm they always take the reference path: a gap, not a failure); the rest are upstream's own CPU/config skips.

`make doctest` equivalent (`pytest --doctest-modules physicsnemo/ --ignore-glob='*internal*' --ignore-glob='*experimental*' --ignore-glob='*deploy/onnx*'`, at `c3410844`): **423 passed, 41 skipped, 0 failed**.

`examples/minimal` (at `adc4da10`, one GPU; sharded examples under `torchrun --standalone --nproc-per-node=1`): **24 of 27 pass**: neighbor_list, make_bunny, both data generators, tutorial_4 (with the README's 50k-100k point data; with 5k-10k points its subsample fails to stack), tutorial_5, domain_parallel_reading, uq streaming_predictions/force_statistics/feature_scoring/geometry_scoring/weighted_mean, every ShardTensor example 1-4 and 6 baseline and sharded, and 5's `test_training_script.py`. Not passing: guardrails/geometry_validation.py (needs the DrivAerML dataset), uq distributed_moments and distributed_calibration ("Use two GPUs ... or four GPUs"). The datapipes README still names tutorials 1-3, which no longer exist upstream.

README validation: the three commands of the new section, verbatim, in a fresh venv (`$FLEET_VENV/docvenv`, `PYTHONPATH` unset): pip kept `torch 2.13.0+rocm10.2.0`, `torchvision 0.28.0+rocm10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `warp-lang 1.17.0+rocm10.2.amd0` through `pip install nvidia-physicsnemo` (2.3.0 from PyPI) and then `pip install .` (2.4.0a0); an FNO forward/backward and `physicsnemo.nn.functional.radius_search` ran on the MI300X.

Not run here: the two-GPU shards (`--multigpu-static`, `torchrun --nproc_per_node=2 ... --multigpu-dynamic`, the two uq distributed examples, `halo_scatter`'s symmetric-memory path): this job had one GPU. They need a job with two exclusive GPUs.

### DALI and rocAL (question for jeff)

Sizing (read-only research of ROCm/rocAL `develop` `367afa7a`, MIT, last tag `rocm-7.2.4` = rocAL 2.5.0; nothing built):
- physicsnemo's DALI users: `datapipes/climate/climate.py` (ClimateDatapipe), `datapipes/climate/era5_hdf5.py` (ERA5HDF5Datapipe), `datapipes/climate/utils/zenith_angle.py`, `datapipes/cae/mesh_datapipe.py` (MeshDatapipe), and 4 examples (`weather/dlwp/era5_hdf5.py`, `weather/mixture_of_experts/mowe_dataloader.py`, `weather/temporal_interpolation/datapipe/climate_interp.py`, `weather/unified_recipe/seq_zarr_datapipe.py`). Every pipeline is `dali.Pipeline(..., py_num_workers=N, py_start_method="spawn")` + one `fn.external_source(callable(SampleInfo), num_outputs=K, parallel=True, batch=False)` returning float32 numpy fields from h5py/netCDF4/zarr/vtk readers, DataNode slicing, per-node `.gpu()`, `fn.normalize(mean=, stddev=)` with per-channel arrays, `fn.cast`, `types.Constant`; era5_hdf5/mowe add `fn.resize(interp_type=INTERP_*)` on FCHW float32 with many channels and mowe `fn.stack`; zenith_angle uses `dali.math.sin/cos/atan2/sqrt/floor` and `+ - * /` on CPU DataNodes; output through `DALIGenericIterator([pipe], keys)` -> `[{key: tensor}]`. Users: ERA5HDF5Datapipe in dlwp, fcn_afno, graphcast, pangu_weather, mixture_of_experts; ClimateDatapipe in diagnostic, temporal_interpolation; MeshDatapipe in cfd/datacenter.
- rocAL has: `Pipeline`/`pipeline_def` with the same core arguments, `fn.normalize(axes, mean, stddev)` (broadcast of a (C,1,1) mean over FCHW unverified), all interpolation enums, `fn.slice(anchor, shape)`, `fn.resize` (an image resize).
- rocAL lacks: `py_num_workers`/`py_start_method`; per-node CPU/GPU placement (device is pipeline-wide); `SampleInfo`/`BatchInfo`; a general external source (its `fn.external_source` is an image feeder with one uint8 output plus int labels, buffers coerced to `py::array_t<unsigned char>` at rocal_pybind.cpp 117-124, plugin/pytorch.py 63-110 hard-codes 3 channels NCHW); `types.Constant`, `cast`, `stack`, tensor slicing/newaxis, subtraction/division and sin/cos/atan2/sqrt/floor (tensors support only `tensor + tensor` and `tensor * float`, rocal_pybind.cpp 593-614); HDF5/NetCDF/zarr readers; a keyed PyTorch iterator (`ROCALGenericIterator` returns `(outputs, labels)`); pip wheels (2.6.0 changelog "Removed building wheels for python"; ROCm 7.13+ must build from source with MIVisionX, RPP, protobuf, TurboJPEG, pybind11 >= 3.1, RapidJSON; nothing about TheRock pip SDKs or ROCm 10.x).
- Alternatives: the external sources are already plain numpy/h5py/netCDF4/zarr/vtk readers; only `_create_pipeline` and `__iter__` are DALI. A PyTorch `Dataset`/`DataLoader` backend in the same classes is about 300-450 lines in physicsnemo/ (plus 150-250 for the examples); torch has no Lanczos3/triangular/Gaussian resize. `physicsnemo/utils/zenith_angle.py` already has a tested torch/numpy zenith. Upstream's newer pure-PyTorch datapipes framework (`physicsnemo/datapipes/{dataset,dataloader}.py`, readers, transforms) has no ERA5 or mesh equivalent yet.

**Question for jeff: how should the port treat the DALI datapipes?**
- A. rocAL path: add a general tensor external source, math ops, per-node placement and a keyed iterator to ROCm/rocAL (C++/pybind, weeks to months, another repository), then port 3 package files and 4 examples (about 400 lines). High risk; every validation host needs a from-source rocAL build.
- B. A PyTorch fallback backend in the existing classes when `nvidia.dali` is absent: about 300-450 lines (plus 150-250 for examples). Medium risk; 3 interpolation modes lost; upstream may not want a second backend in datapipes it is replacing.
- C. (recommended) Keep DALI a recorded gap this round (the mesh datapipe test now skips, `ed0e4616`; test_climate already skips without the CI data), and record B as a deferred follow-up aimed at upstream's new datapipes framework.

### Other questions for jeff

- **Q3 (upstream docs PR):** the README section of `65819526` is the candidate for the single upstream PR. It installs the ROCm builds first and then `pip install nvidia-physicsnemo`; validated as above. It names the AMD-Ecosystem/warp release wheel, so upstream would be pointing users at our fork's Warp release. Recommendation: offer exactly that subsection once the gates pass, no `pyproject.toml` extra (Q3 option a).
- **apex GroupNorm:** ROCm/apex has no `apex.contrib.group_norm`, so `use_apex_gn=True` (diffusion UNets) is unavailable on ROCm. Recommendation: record as a gap (the models fall back to torch GroupNorm when `use_apex_gn=False`, the default).

### For the gfx1100 (wave32) validator

The windows gate is waived; wave32 is the second required gate. On the gfx1100 host, at `head_sha`:
1. Environment as above with `gfx1100` in place of `gfx942`: `rocm[libraries,devel,device-gfx1100]==10.2.0`, `torch[device-gfx1100]==2.13.0+rocm10.2.0` (the device extra is required) and `torchvision==0.28.0+rocm10.2.0` from TheRock's index; the Warp 1.17.0 release wheel (sha256 `3f1041ff...3486`); the fork checkout with `.[mesh-extras,model-extras,datapipes-extras,uq-extras,sym] --group dev` and a constraints file holding the ROCm torch/torchvision/triton/warp/rocm pins; tensorboard >= 2.22 and protobuf >= 6.33.6. The amdsmi `.pth` if `device_count()` reads 0.
2. Backends with `gfx1100` builds: PyG (same three sources and the torch_sparse patch, `PYTORCH_ROCM_ARCH=gfx1100`), CuPy (`HCC_AMDGPU_TARGET=gfx1100`), ROCm/apex (same four ops), ROCm/TransformerEngine `v2.19_rocm` (`NVTE_ROCM_ARCH=gfx1100`), hipMM (`amd-hipmm` from AMD PyPI; check it loads on gfx1100). Do not expect hipRAFT: its device code has no gfx1100.
3. Run, from the checkout, with `OPENBLAS_NUM_THREADS=8`: the full `test/` suite (xdist `-n` is fine, then rerun failures serially from the checkout, since checkpoint tests share cwd files), `make doctest`'s pytest line, and the `examples/minimal` list above. Use `TORCH_BLAS_PREFER_HIPBLASLT=0` for the `*_optims[cuda]`/`test_capture_training` tests if they hang, and record whether they hang on gfx1100 too.
4. Check specifically on wave32: the `_warp_count` vote (`bd439bf0`; ISLA geometry, packed winding numbers and ball candidates: `test_isla_geometry_*`, `test_isla_interior_geometry`, `test_isla_goldens` CUDA cases); `experimental/nn/symmetry` (Warp tile reductions, plan risk 3); `isla/_geo_kernel.py` `_blackwell()`: on gfx1100 `get_device_capability()[0]` is 11, so RDNA takes the Blackwell launch tuning; time `test_isla_*` against the generic tuning and report whether it fits and how fast (plan risk 4; no change made on gfx942, where it reads 9).
5. Report pass/fail/skip per directory, and classify against this section's list (CPU BLAS, port 12345, hipBLASLt capture, TE GEMM, the three open ISLA cases).

### Where this round stopped (next porter round)

1. Bisect the 1.8e-9 GPU difference in `test_tree_read_cuda_matches_cpu_float64` (torch GPU float64 ops of the reference read).
2. Split `smooth_direction[fp32]` between the CPU float64 reference and the float32 kernels (rerun its exact model on the PyPI CPU torch).
3. Decide the tree_intrinsic negative control with evidence on gfx1100/gfx950.
4. Isolate the TE wgrad "Unable to find any suitable algorithms" shapes, and register deferrals for it and for the hipBLASLt graph-capture hang after rerunning both on a newer ROCm (10.3 nightly) and the torch 2.15 TheRock wheel.
5. Two-GPU shards on a two-GPU job.

## Lesson for cuda-to-rocm: hipStreamDestroy waits for the stream's pending work

For faults-memory-streams.md. `cudaStreamDestroy` returns at once when the stream still has work and releases it later; `hipStreamDestroy` (ROCm 10.2, HIP 7.17, gfx942) blocks the host until that work completes, even when the only work is a `hipStreamWaitEvent` on another stream's event. Code that creates a short-lived stream per call to order cleanup after compute (here a guard stream made to wait on a borrowed torch stream, then dropped) silently becomes a host synchronization on every call: overlap disappears and tests that assert asynchrony fail, with no error. Fix: keep the helper stream alive (one per device) and reuse it. Measured 0.38 s blocking behind a 380 ms kernel. (physicsnemo)

## Lesson for cuda-to-rocm: Warp native snippets see `__CUDA_ARCH__` on AMD

For faults-wavefront.md (or platform-limits.md, runtime-compiled kernels). Warp's HIP backend compiles `wp.func_native` snippets with `__CUDA_ARCH__` defined, so a `#if defined(__CUDA_ARCH__)` branch with `__ballot_sync(0xffffffffu, x)` or `__shfl_*_sync(0xffffffff, ...)` is taken on AMD and hipRTC rejects it ("static assertion failed ... The mask must be a 64-bit integer"); the module fails to build at first launch. Put an `#if defined(__HIP_DEVICE_COMPILE__)` branch first, with `__popcll(__ballot(x))` (64-bit result on both wavefront widths) or full-wavefront shuffles, and keep the CUDA branch. (physicsnemo)

## Lesson for cuda-to-rocm: ROCm Triton's libdevice lacks the fast_* functions

For platform-limits.md (Triton). `triton.language.extra.libdevice` on ROCm maps to the HIP libdevice, which has `sin`/`cos` but no `fast_sinf`/`fast_cosf`; binding them fails with AttributeError when the kernel module loads. Use `sin`/`cos` under `torch.version.hip`. (physicsnemo)

## Lesson for cuda-to-rocm: HIP_VISIBLE_DEVICES overrides an empty CUDA_VISIBLE_DEVICES

For diagnosis.md or validation.md. Tests that hide GPUs with `CUDA_VISIBLE_DEVICES=""` (to force a CPU/gloo path in a subprocess) still see the GPU on ROCm when `HIP_VISIBLE_DEVICES` is set in the environment, as it is on shared hosts that pin a GPU per job: `torch.cuda.device_count()` stays 1. Clear `HIP_VISIBLE_DEVICES` too. (physicsnemo)

## Lesson for moat-porting: timeit.sh runs the command from the MOAT checkout

`utils/timeit.sh` does `cd "$(dirname "$0")/.."` (line 14), so a wrapped `pytest test/` or `pip install .` runs from the MOAT root and finds nothing ("file or directory not found", "Neither setup.py nor pyproject.toml found"). Pass absolute paths, or wrap `bash -c "cd <checkout> && exec ..."`; tests that write files in the cwd (checkpoints) or spawn `python -c` importing `test.*` need the checkout as cwd. Also, the fleet job environment sets `PYTHONPATH=<job>/pylib`; pip then treats packages found there (typing_extensions) as installed in a new venv, which `python -I` later cannot see. (physicsnemo)
