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

Not run here: the two-GPU shards (`torchrun --nproc-per-node 2 ... --multigpu-static`, `pytest ... --multigpu-dynamic`, the two uq distributed examples, `halo_scatter`'s symmetric-memory path): this job had one GPU. They need a job with two exclusive GPUs.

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

## Porter round 2 (2026-12-21, linux-gfx942, two MI300X, fleet job mi300b-20261221-143854)

Requested by jeff Daily: the two-GPU shards, the round 1 open items (three ISLA numerics cases, four TransformerEngine failures), physicsnemo's earth2grid-marked tests with upstream earth2grid, and a full rerun at the new head. Dispatcher pin `HIP_VISIBLE_DEVICES=5,6` (two MI300X), kept. Lock re-stamped with `set-state physicsnemo linux-gfx942 porting` (round 1's job had exited). Every GPU run under `ulimit -c 0` and a `timeout`, with `$FLEET_VENV/bin` first on PATH and `PYTHONPATH` unset.

**Stopped at `ported` with head `d61a9f8a` (one new commit), lock released.** Every failure at the new head is classified, and none is the port's own: CPU BLAS of the TheRock torch 2.13 wheel (23), port 12345 held on this host (5), PyTorch's ROCm float64 softmax (2, pytorch#208337), hipBLASLt `BGRADB` under TransformerEngine (4), hipBLASLt under graph capture in torch 2.13 (5 files, which hang; they pass with rocBLAS), upstream's sharded-knn regression (4, static shard), and the intermittent `smooth_direction[fp32]` bound (open, needs an NVIDIA comparison). The certified-walk control is fixed (`d61a9f8a`). Apart from those, the two-GPU shards, `make doctest` and 26 of 27 `examples/minimal` scripts pass.

### Environment

- Round 1's environment was copied with `cp -al` (job venv, its `cpuref`/`docvenv`, and round 1's `agent_space` as `agent_space/r1`). Every text file in the venv that named round 1's job directory (245: console-script shebangs, `pyvenv.cfg`, `activate*`, the editable-install `.pth`, the amdsmi and base-links `.pth`, `direct_url.json`) was rewritten into a new file and moved over the link, never edited in place; afterwards no file in the venv names round 1's job, and no `.so` does (`grep -rl` over `*.so*`). The fork checkout is a fresh `git clone` (objects hard-linked, working tree new) with `origin` reset to `AMD-Ecosystem/physicsnemo`, `upstream` to `NVIDIA/physicsnemo`, and `protect-fork` run. Versions unchanged from round 1: `torch 2.13.0+rocm10.2.0`, `torchvision 0.28.0+rocm10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `warp-lang 1.17.0+rocm10.2.amd0`, ROCm 10.2.0 SDK, TransformerEngine `2.19.0+5035366fa`, ROCm/apex, CuPy 14.2, PyG, hipMM, hipRAFT.
- Scratch venvs for newer-ROCm checks (job directory `xvenv/`, nothing from them in the gate): `t215` = `rocm[libraries,devel,device-gfx942]==10.2.0` + `torch[device-gfx942]==2.15.0+rocm10.2.0` (stable index); `tnight` = `rocm[...]==10.4.0a20261221` + `torch[device-gfx942]==2.17.0a0+rocm10.4.0a20261221` from `https://nightly.repo.amd.com/rocm/whl-next/` (HIP 7.19.26504). The stable index's newest ROCm is 10.2.0 (no 10.3 release); the nightly index is at 10.4.

### earth2grid (optional module dependency, recorded already supported on Linux)

physicsnemo needs earth2grid only for `HEALPixPaddingv2` (the HEALPix models' accelerated padding, guarded by `check_version_spec("earth2grid", ..., hard_fail=False)`); it is an optional module dependency, not in `depends_on`. earth2grid's own GPU checks on gfx942 and gfx1100 are in `projects/earth2grid/notes.md` on `port/earth2grid` (upstream works unchanged on Linux; one upstream backward race for `padding > nside/2`, which physicsnemo's paddings never reach).

Install for physicsnemo validators (Linux, after the ROCm torch and before the tests), upstream `main` 8fdff5a, which is still upstream's tip:

    PYTORCH_ROCM_ARCH=<gfx> pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz

That is the README command (`.../archive/main.tar.gz`) pinned to the commit. On gfx942: rc 0, `earth2grid-2025.11.1+torch213`; hipify converted both `.cu` files and the SDK `hipcc` built them with `--offload-arch=gfx942`; torch and torchvision were left alone. Two environment points for validators:
- torchvision must be TheRock's build for the installed torch, never PyPI's (PyPI's CUDA build fails collection with `operator torchvision::nms does not exist`). Jeff named `torchvision==0.29.2+rocm10.2.0`; that wheel requires `torch>=2.14.0` (its metadata), so it pairs with the torch 2.15 that earth2grid's own checks used, not with physicsnemo's torch 2.13 (upstream's `uv.lock` pin). With torch 2.13 the matching build is `torchvision==0.28.0+rocm10.2.0` (installed since round 1; earth2grid's install did not touch it). A validator on torch 2.15 uses `torchvision==0.29.2+rocm10.2.0` with `amd-torchvision-device-<gfx>`.
- On RDNA hosts (gfx110x) install the family package `amd-torch-device-gfx110x` beside the chip package (`torch[device-gfx1100]`): AOTriton's SDPA kernels are only in the family package, and without it HealDA's attention fails with `hipErrorInvalidImage` (earth2grid's gfx1100 check).

Result on gfx942 at `0ff52646` (test code unchanged since), `test/nn/module/test_healpix.py test/experimental/models/healda/ test/core/test_registry.py`: **176 passed, 3 skipped, 0 failed** (3:15). The 3 skips are the `cpu` parametrizations of `HEALPixPaddingv2` ("requires a CUDA device"), by design. The 33 `@requires_module("earth2grid")` functions (30 in `test_healpix.py`, 3 in `test_healda.py`) and `test_video_healda.py`'s `importorskip` now run instead of skipping; the full run below has the per-file counts.

### 1. Two-GPU shards (both MI300X)

Upstream's plugin (`physicsnemo.testing.pytest_plugin`, its skill `references/testing.md`): `multigpu_static` tests run inside torchrun with a fixed world, `multigpu_dynamic` tests spawn their own processes. plan.md's two commands have the launchers the other way round; the correct ones are:

    python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfEs --timeout=900
    torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -rfEs --timeout=900

- dynamic: **36 passed, 0 failed** (31805 deselected by the plugin as skips), 12:11.
- static: **1073 passed, 235 xfailed, 4 failed** (30529 skips: 2176 non-static tests, 324 `cpu` parametrizations, 93 slow ISLA, 21 onnxruntime, 8 needing 4 ranks or 4 GPUs, the rest upstream's own config skips), 3:24.
- The 4 failures, `test/domain_parallel/ops/test_knn.py::test_knn_1dmesh[cuda:0-*]`: `NotImplementedError: Operator physicsnemo_ops.knn.default does not have a sharding strategy registered`. **Upstream regression, not ROCm**: upstream 5dff145d (#2460, "Replace cuML kNN with physicsnemo-ops kNN") sends `physicsnemo.nn.functional.knn` through the `physicsnemo_ops.knn` custom op, but `physicsnemo/domain_parallel/shard_utils/knn.py:284` still registers its ShardTensor handler only for `physicsnemo.knn_cuml.default` (and its ring path still calls the cuML `knn_impl`). The error is raised by DTensor sharding propagation before any kernel runs, so it is device-independent; upstream `main` has no commits past our base (`c34108443f3b`) today. Not fixed on the fork (the right fix is upstream's design: register the new op and give the ring path a non-cuML local knn). Deferral `physicsnemo-sharded-knn-unregistered-op`.
- `halo_scatter`'s symmetric-memory transport (plan risk 9) works on ROCm: `torchrun --nproc-per-node 2 -m pytest test/domain_parallel/test_halo_scatter_compile.py --multigpu-static` 6 passed, including `test_halo_scatter_symm_mem_equivalence_1d[cuda:0-aot_eager|inductor]`, which skip when the symmetric-workspace rendezvous fails (RCCL reports its backend as `nccl`, so the auto-selection gate passes).

### 2. Round 1's open items

**ISLA `test_tree_read_cuda_matches_cpu_float64[0.0|0.5]` (1.82e-9 vs atol 1e-9): a PyTorch ROCm defect; the CUDA path does not need a tolerance.** Bisection with a `TorchDispatchMode` that reruns every GPU op of the float64 reference read on CPU with the same inputs (`agent_space/r2/opcheck.py`): every op is within 3e-15 relative except `aten._softmax` (5.3e-8 relative on a (1, 8, 1504) float64 input; the larger numbers for `eigh`, `layer_norm`, `sum` and in-place ops are eigenvector sign choices, cancellation near zero, and the probe's own in-place rerun). Standalone (`agent_space/r2/softmax_min.py`): float64 `torch.softmax` on the GPU is exact up to 1024 elements along the dim and 1.95e-6 relative at 1025 and 2.5e-6 at 4096; with logits spread over 30 standard deviations small weights come out 0 (relative error 1.0). Cause (`aten/src/ATen/native/cuda/SoftMax.cu`): on ROCm only, `softmax_cuda_out` instantiates `host_softmax` with `use_fast_softmax = true`, and rows over 8192 bytes go to `cunn_SoftMaxForwardGmem`/`Fast`, whose `SumExpfFloat` and `SoftMaxForwardWithMulEpilogue` call `__expf`, a float function, for double too; CUDA uses `std::exp`. `log_softmax` is accurate. Already reported upstream by others: https://github.com/pytorch/pytorch/issues/208337 (open, triaged, `module: rocm`), fix PR https://github.com/pytorch/pytorch/pull/209080 (open). Still present in torch 2.15.0+rocm10.2.0 and 2.17.0a0+rocm10.4.0a20261221. With float64 GPU softmax computed as `exp(log_softmax)` (pytest plugin `agent_space/r2/f64softmax_patch.py`, diagnostic only), the test passes (2 passed; without it 2 failed). No physicsnemo change; deferral `pytorch-rocm-float64-softmax-expf` (status filed, pytorch#208337).

**ISLA `test_intrinsic_walk_is_the_box_walk_certified[3-dtype1-cuda-reference]`: ROCm's reduced-precision float32 products truncate; fixed in the test (`d61a9f8a`).** Every certification assertion passed; only the negative control failed (it must find a node the unmargined float32 test reads and the exact test refuses). The torch-walk variant runs under the `tf32_matmul` fixture (`set_float32_matmul_precision("high")`), which ROCm torch honors on MI300X (a 512x512 product's error goes from 9.5e-5 to 8.1e-2). That reduced-precision product truncates its inputs to TF32: against emulations in float64, truncating TF32 inputs matches the GPU result to 1.4e-6 on the test's K=3 einsum (4.7e-5 on the 512 product) while rounding them differs by 4.3e-2 (9.5e-2). Truncation biases the unmargined distances low: with the einsum at "high" the control accepts 647 of 12000 edge points and none wrongly; at "highest" (or "high" for the walk and "highest" for the control) it accepts 4881 and 29 wrongly, as the CPU variant does (4897, 27) (`agent_space/r2/ti_probe.py`). The walk's own float32 margin covers the truncation (the certification at 2e-6 and 1e-7 from the thresholds passes). `d61a9f8a` takes IEEE float32 products for the control on ROCm only; the walk still runs with reduced precision allowed, CUDA is unchanged. `ISLA_RUN_SLOW_TESTS=1 pytest ...::test_intrinsic_walk_is_the_box_walk_certified`: 16 passed (1 failed before), including the slow `cpu-reference` variant. On gfx950 and RDNA, which have no XF32 path, "high" is expected to stay IEEE and the gate makes no difference.

**ISLA `test_isla_smooth_direction::test_the_fast_kernels_match_the_reference_kernels[fp32]`: not a defect found; a statistical bound that the fused geometry kernel exceeds on MI300X in 4 of 6 runs. Open, needs an NVIDIA comparison.** The bound is `d_fast <= 2 * d_ref + 1e-6` per parameter group against the CPU float64 model; only `frame_assign`'s gradient fails. Measurements (`agent_space/r2/sd_probe.py`, `sd_attr.py`, `sd_tune.py`), six fresh processes: the CPU float64 reference is bitwise reproducible; `d_fast` is a deterministic 2.825e-6; `d_ref` varies run to run between 7.5e-7 and 1.15e-6 (the reference kernels' sums are nondeterministic), so the bound is 2.5e-6 to 3.3e-6 and the test failed 4 of 6 times. Attribution by switching one kernel at a time: the fused geometry kernel (`_geo_kernel = "fused"`, Triton) alone accounts for it (fused geo only: 2.8e-6; eager geo with the other two fast: 7.1e-7); the fast geometry search and the fused read contribute nothing. The fused kernel is sensitive to its launch tuning at this level (forcing the compute-capability-10 tuning gives 3.6e-6), as its own comment says ("pointwise outputs agree to about 1e-5 relative" across tunings), and its backward program count cannot matter here (50 tiles, 7x7 programs on any GPU). The ROCm-specific math in that kernel, checked with edited copies of the package outside the checkout (`agent_space/r2/pc_{base,explog,divsqrt}`, run by path precedence): evaluating its float32 `div_rn`/`sqrt_rn` in float64 changes nothing (2.825e-6; they are correctly rounded), and evaluating its two libdevice calls (`log` of the distance, `exp` of the softmax logits; OCML on ROCm) in float64 gives 2.10e-6. So ROCm's float32 `exp`/`log` account for about a quarter of the excess over the eager path's 7.1e-7, and the rest is the kernel's own float32 summation; neither is a wrong result. Whether CUDA's `d_fast` sits comfortably under the bound is not known; an H100 run of `sd_attr.py` would settle whether this is a tolerance the CUDA path also lives near or a ROCm accuracy gap. No change made.

**TransformerEngine "Unable to find any suitable algorithms" (4 tests): a hipBLASLt limitation, reproduced in hipBLASLt directly; tests not changed.** Failing calls (logged with `agent_space/r2/te_gemm_log.py`): all are TE's weight-gradient GEMM with a fused bias gradient (`grad=True` with a bias, so TE's ROCm GEMM (`transformer_engine/common/gemm/rocm_gemm.cu:1733`) asks hipBLASLt for `HIPBLASLT_EPILOGUE_BGRADB`), with one small dimension: fp32 (256,64)x(256,1) (a 1-wide output head), fp32 (2,4,3)x(8,64), fp16 (42,2)x(42,6). Sweep of `te.Linear(in, out, bias)` forward and backward over in, out in {1,2,3,4,(6),8,16,64}, batch 256, fp32/fp16/bf16 (`agent_space/r2/te_tiny_repro.py`): 83 of 336 fail, all with `bias=True`, fp32 when in or out is 1 to 3, fp16 when in <= 4 or out <= 6 (and in 8/16/64 with out <= 6), never bf16, never without a bias. Direct C++ reproducer against hipBLASLt (`agent_space/r2/hblt/bgradb.cpp`, `hipcc --offload-arch=gfx942 ... -lhipblaslt`): `hipblasLtMatmulAlgoGetHeuristic` for an NT GEMM, k=256, m and n in 1..64, returns 0 algorithms with `BGRADB` for 94 of 192 shapes (39 f32, 55 f16, 0 bf16), while the default epilogue returns 8 for every shape. Same 94 with the ROCm 10.4.0a20261221 nightly's `libhipblaslt.so.1` (checked with `ldd`). TE's CUDA path asks cuBLASLt for the same epilogue (`CUBLASLT_EPILOGUE_BGRADB`, `cublaslt_gemm.cu:692`); not run on NVIDIA here. No existing report (ROCm/rocm-libraries#4246 is only the list of epilogues TE needs). Deferral `hipblaslt-bgradb-no-algorithm-small-dims`; the report draft is below for jeff. Possible TE-side mitigation, not done (TE is not this port): fall back to the default epilogue plus a separate bias reduction when the heuristic returns nothing.

**hipBLASLt GEMM backward under graph capture (5 tests in round 1): fixed in torch 2.15.** Round 1's one-layer reproducer (`agent_space/r1/mlp_capture.py bwd`) hangs on torch 2.13.0+rocm10.2.0 (passes with `TORCH_BLAS_PREFER_HIPBLASLT=0`) and passes on torch 2.15.0+rocm10.2.0, the same ROCm, and on 2.17.0a0+rocm10.4.0a20261221: a torch-side fix. Deferral `therock-torch-213-graph-capture-backward-hang` (no report needed; closes when validators move past torch 2.13).

Two round 1 deferrals rerun on the newer stacks: `hip-stream-destroy-blocks-on-pending-work` reproduces on ROCm 10.4.0a20261221 (HIP 7.19.26504; `agent_space/r2/stream_destroy.py`: the destroy returns only when the busy stream does) and is already reported by jeff as https://github.com/ROCm/rocm-systems/issues/18130 (status set to filed). `therock-torch-213-openblas-cpu-defects`: round 1's `solve_repro.py 64 64 48` did not crash at 48 threads on 2.13, 2.15 or the nightly this time (2.13 and 2.15 print OpenBLAS's "set OPENBLAS_NUM_THREADS to 80 or lower" warning, the nightly does not); not narrowed further.

### 4. Full rerun at `d61a9f8a`

`python -m pytest test/ --ignore-glob='*docs*' --ignore-glob='*examples*' -n 8 --dist loadfile -p no:cacheprovider -rfEs --timeout=1800` from the checkout, under `utils/timeit.sh physicsnemo test`, `OPENBLAS_NUM_THREADS=8`, both GPUs visible: **27767 passed, 43 failed, 3901 skipped, 47 xfailed** of 31828 collected. The run stalled at 99% for 40 minutes: five xdist workers were hung in the graph-capture files (below), where the signal-based pytest timeout cannot interrupt a HIP wait. SIGINT to the controller wrote the junit XML and summary for everything that had run (1:06:40); the 72 tests that never ran are exactly those five files.

| test dir | pass | fail | skip |
|---|---|---|---|
| active_learning | 102 | 0 | 0 |
| core | 175 | 0 | 5 |
| datapipes | 1024 | 0 | 124 |
| diffusion | 7283 | 0 | 270 |
| distributed | 177 | 4 | 66 |
| domain_parallel | 51 | 0 | 2424 |
| experimental | 5606 | 30 | 537 |
| mesh | 8205 | 0 | 50 |
| metrics | 299 | 1 | 5 |
| models | 1574 | 8 | 181 |
| nn | 2015 | 0 | 144 |
| optim | 153 | 0 | 32 |
| sym | 15 | 0 | 0 |
| utils | 1088 | 0 | 107 |
| (other) | 5 | 0 | 3 |

Not run in the xdist pass (72): `test/models/fno/test_fno.py` (28), `test/utils/test_capture.py` (23), `test/models/afno/test_afno.py` (7), `test/models/afno/test_modafno.py` (7), `test/models/mlp/test_fully_connected.py` (7). Serially with `TORCH_BLAS_PREFER_HIPBLASLT=0`: **91 passed, 14 skipped, 0 failed**. Without it, under `--timeout-method=thread`, the first capture test times out in autograd backward after hipBLASLt logs `Hip error: 'operation not permitted when stream is capturing'(900) at .../hipblaslt/library/src/amd_detail/hipblaslt.cpp:414`: the torch 2.13 hang of deferral `therock-torch-213-graph-capture-backward-hang`, fixed in torch 2.15.

All 43 failures, rerun serially (`--timeout=600 --timeout-method=thread`, `NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0`): 34 failed, 9 passed.
- Pass serially (xdist contention or the shared working directory): `test_isla_query_shared` (1), `test_isla_second_stream` (3), the `checkpoint[cpu]` tests of song_unet, unet_wrappers, healpix_unet and meshgraphkan (4, which write the same file in the cwd), and `test_isla_smooth_direction[fp32]` (intermittent, above).
- Environment, TheRock torch 2.13 CPU BLAS (23): `test_isla_goldens` (13) and `test_wigner` float64 orthogonality (10, CPU and CUDA); same set as round 1, deferral `therock-torch-213-openblas-cpu-defects`.
- Environment, port 12345 (5): `test_manager` x4 and `test_metrics_general::test_means_var`, `EADDRINUSE` (a listener outside this container accepts on 127.0.0.1:12345).
- Dependency, PyTorch float64 softmax (2): `test_tree_read_cuda_matches_cpu_float64[0.0|0.5]`.
- Dependency, hipBLASLt `BGRADB` (4): flare, geotransolver and transolver `te_activation_checkpointing`, GraphCast `te_optims[pyg]`.

earth2grid-marked files in this run: `test_healpix.py` 76 passed (40 on the GPU), 3 skipped (by design); `test_healda.py` 10 passed (5 on the GPU); `test_video_healda.py` 3 passed (1 on the GPU). Skips (3901): 2405 need `--multigpu-*` (run above), 387 slow ISLA, 274 `requires_module`/`importorskip` for absent optional backends (natten, dgl, nvidia.dali, nvfuser, makani, ...), 52 apex GroupNorm (not in ROCm/apex), 41 missing CI data, 33 onnxruntime, 28 Gluon (Blackwell-only), 26 "no libdevice of torch's CUDA release" (ISLA's torch-matching atan2 tables take the reference path on ROCm), the CPU parametrizations of CUDA-only backends, and upstream's own configuration skips.

`make doctest` (the Makefile target, under coverage): **432 passed, 32 skipped, 0 failed** (round 1's equivalent: 423 and 41).

`examples/minimal` (sharded and distributed examples with `torchrun --standalone --nproc-per-node=2`; datapipe data per the README, 50k to 100k points): **26 of 27 pass**, now including uq `distributed_moments` and `distributed_calibration` and every ShardTensor example on two ranks. Not passing: `guardrails/geometry_validation.py` (`FileNotFoundError: DrivAerML training directory not found`, a dataset). `mesh/assets/make_bunny.py` rewrites the tracked `bunny.pt`; it was restored with `git checkout` afterwards (integrity gate).

### Commits this round (`0ff52646..d61a9f8a`, pushed)

| sha | title | what |
|---|---|---|
| `d61a9f8a` | [ROCm] ISLA tests: take IEEE float32 products in the walk's control | above; test-only, ROCm-gated |

Commit bodies are one line per paragraph, signed off (`git commit -s`), "Authored with Claude.", Test Plan with the literal command. `ruff check` and `ruff format --check` with `--force-exclude` clean. Process slip: the first `jargon.py --port physicsnemo` call failed to resolve `main..moat-port` (the fresh clone had no local `main`) and my command line pushed anyway (`;` instead of `&&`); after `git branch main origin/main` the check ran and was clean for the pushed branch, so nothing jargon-bearing went out.

### Questions for jeff (recorded; the work continued)

1. **hipBLASLt BGRADB report.** Recommendation: file the draft below on ROCm/rocm-libraries (it reproduces on the 10.4 nightly and no report exists). Draft:

====
Title: [hipBLASLt] BGRADB epilogue: no algorithm for small m or n (f32, f16)

Labels: bug, project: hipblaslt

My agent came up with this analysis, but I've read and approved it.

`hipblasLtMatmulAlgoGetHeuristic` returns no algorithm for an NT GEMM with `HIPBLASLT_EPILOGUE_BGRADB` when m or n is small, in f32 and f16. The default epilogue returns algorithms for the same shapes, and bf16 with BGRADB works. ROCm TransformerEngine uses BGRADB for the weight gradient of a `Linear` layer with a bias, so `te.Linear` backward fails with "Unable to find any suitable algorithms" whenever the layer has 1 to 3 input or output features in fp32 (up to about 6 in fp16), for example a regression head with one output. TransformerEngine's CUDA path requests the same epilogue from cuBLASLt (`CUBLASLT_EPILOGUE_BGRADB`).

Reproducer (k = 256, m and n in {1, 2, 3, 4, 6, 8, 16, 64}, A m x k with lda = m, B n x k with ldb = n, transb = T, compute 32F, scale type 32F, 32 MiB workspace, bias pointer and bias data type set):

```cpp
// hipBLASLt: how many algorithms the heuristic returns for an NT GEMM
// D(m x n) = A(m x k) * B(k x n)^T-layout with epilogue BGRADB (bias gradient of B,
// reduced over k) versus the default epilogue, for small m or n. This is the weight
// gradient GEMM of a linear layer with a bias (m = in_features, n = out_features, k = batch).
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { auto s_ = (x); if (s_ != HIPBLAS_STATUS_SUCCESS) { printf("%s failed: %d\n", #x, (int)s_); exit(1); } } while (0)

static int heur(hipblasLtHandle_t h, hipDataType t, int64_t m, int64_t n, int64_t k, hipblasLtEpilogue_t epi, void* bias, void* ws, size_t wsz) {
  hipblasLtMatmulDesc_t op; hipblasLtMatrixLayout_t Ad, Bd, Dd;
  hipblasOperation_t ta = HIPBLAS_OP_N, tb = HIPBLAS_OP_T;
  CK(hipblasLtMatrixLayoutCreate(&Ad, t, m, k, m));
  CK(hipblasLtMatrixLayoutCreate(&Bd, t, n, k, n));
  CK(hipblasLtMatrixLayoutCreate(&Dd, t, m, n, m));
  CK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (epi != HIPBLASLT_EPILOGUE_DEFAULT) {
    CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &t, sizeof(t)));
    CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
  hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
  CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
  hipblasLtMatmulHeuristicResult_t res[8]; int got = 0;
  hipblasStatus_t s = hipblasLtMatmulAlgoGetHeuristic(h, op, Ad, Bd, Dd, Dd, pref, 8, res, &got);
  if (s != HIPBLAS_STATUS_SUCCESS) got = -(int)s;
  hipblasLtMatmulPreferenceDestroy(pref); hipblasLtMatmulDescDestroy(op);
  hipblasLtMatrixLayoutDestroy(Ad); hipblasLtMatrixLayoutDestroy(Bd); hipblasLtMatrixLayoutDestroy(Dd);
  return got;
}

int main() {
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("device %s, hipBLASLt %d\n", p.gcnArchName, HIPBLASLT_VERSION_MAJOR * 10000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH);
  hipblasLtHandle_t h; CK(hipblasLtCreate(&h));
  size_t wsz = 32 << 20; void *ws, *bias; hipMalloc(&ws, wsz); hipMalloc(&bias, 1 << 20);
  struct { hipDataType t; const char* name; } types[] = {{HIP_R_32F, "f32"}, {HIP_R_16F, "f16"}, {HIP_R_16BF, "bf16"}};
  int64_t dims[] = {1, 2, 3, 4, 6, 8, 16, 64};
  int k = 256, fails = 0, total = 0;
  for (auto& ty : types)
    for (int64_t m : dims)
      for (int64_t n : dims) {
        int d = heur(h, ty.t, m, n, k, HIPBLASLT_EPILOGUE_DEFAULT, bias, ws, wsz);
        int g = heur(h, ty.t, m, n, k, HIPBLASLT_EPILOGUE_BGRADB, bias, ws, wsz);
        total++;
        if (g <= 0) { fails++; printf("%-4s m=%-3ld n=%-3ld k=%d  default: %d algos  bgradb: %d algos\n", ty.name, m, n, k, d, g); }
      }
  printf("bgradb with no algorithm: %d of %d shapes\n", fails, total);
  return 0;
}
```

```
hipcc --offload-arch=gfx942 -I$ROCM/include bgradb.cpp -o bgradb -L$ROCM/lib -lhipblaslt && ./bgradb
```

On MI300X (gfx942), ROCm 10.2.0 and ROCm 10.4.0a20261221: BGRADB has no algorithm for 94 of the 192 shapes (39 f32, 55 f16, 0 bf16), e.g. f32 m=64 n=1 k=256; the default epilogue returns 8 algorithms for every shape.
====

2. **NVIDIA comparison for `smooth_direction[fp32]`.** Recommendation: one bounded H100 run of `agent_space/r2/sd_attr.py` (and `ti_probe.py`, to confirm CUDA's TF32 rounds where MI300X truncates) the next time the fleet has an NVIDIA slot; until then the test is recorded as an open numerics case, not changed.

3. **Upstream knn sharding regression** (`physicsnemo-sharded-knn-unregistered-op`): whether to tell upstream. It is upstream's own bug, visible on NVIDIA. Recommendation: no action from us unless you want an issue drafted; the upstream PR question for physicsnemo stays yours.

4. **torchvision pin:** recorded above; no decision needed unless you want the validators moved to torch 2.15 (which would also retire the graph-capture hang). Recommendation: stay on torch 2.13, upstream's lock pin, for this gate.

The DALI question and the upstream docs-PR question from round 1 remain jeff's and were not acted on.


### Reproducers (round 2; `agent_space` is not kept, so the short ones are here)

`softmax_min.py`:

```python
import torch
print('torch', torch.__version__, 'hip', torch.version.hip, torch.cuda.get_device_properties(0).gcnArchName)
torch.manual_seed(0)
for n in (1024, 1025, 4096):
    x = torch.randn(4, n, dtype=torch.float64) * 4
    r = torch.softmax(x, -1)
    g = torch.softmax(x.cuda(), -1).cpu()
    print(f'n={n:5d} float64 softmax GPU vs CPU max rel {((g - r).abs() / r).max().item():.2e}')
```

`te_tiny_repro.py`:

```python
# TransformerEngine on ROCm: te.Linear backward with a bias fails with "Unable to find
# any suitable algorithms" for some small feature counts. Sweep in/out features, dtype, bias.
import torch, transformer_engine.pytorch as te, transformer_engine, sys
print('torch', torch.__version__, 'hip', torch.version.hip, 'te', transformer_engine.__version__, torch.cuda.get_device_properties(0).gcnArchName)
fails = []
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for bias in (True, False):
        for fin in (1, 2, 3, 4, 8, 16, 64):
            for fout in (1, 2, 3, 4, 6, 8, 16, 64):
                lin = te.Linear(fin, fout, bias=bias, params_dtype=dtype, device='cuda')
                x = torch.randn(256, fin, device='cuda', dtype=dtype, requires_grad=True)
                try:
                    lin(x).sum().backward(); torch.cuda.synchronize()
                except RuntimeError as e:
                    fails.append((str(dtype).split('.')[1], bias, fin, fout, str(e)[:50]))
for f in fails: print('FAIL', f)
print('failures', len(fails), 'of', 3 * 2 * 7 * 8)
```

`stream_destroy.py`:

```python
# Does hipStreamDestroy block the host while the stream has pending work (a wait on an
# event of a busy stream)? cudaStreamDestroy returns at once.
import ctypes, time, torch, glob, os
torch.cuda.init()
lib = ctypes.CDLL('libamdhip64.so.7')
print('torch', torch.__version__, 'hip', torch.version.hip)
busy = torch.cuda.Stream()
ev = torch.cuda.Event()
with torch.cuda.stream(busy):
    torch.cuda._sleep(int(5e8))        # a long kernel on the busy stream
    ev.record(busy)
t0 = time.perf_counter(); torch.cuda._sleep(0); 
s = ctypes.c_void_p()
assert lib.hipStreamCreateWithFlags(ctypes.byref(s), 0) == 0
assert lib.hipStreamWaitEvent(s, ctypes.c_void_p(ev.cuda_event), 0) == 0
t1 = time.perf_counter()
assert lib.hipStreamDestroy(s) == 0
t2 = time.perf_counter()
busy.synchronize(); t3 = time.perf_counter()
print(f'hipStreamDestroy took {t2 - t1:.3f} s; busy stream finished {t3 - t1:.3f} s after the wait was queued')
```

`f64softmax_patch.py`:

```python
# pytest plugin: compute float64 GPU softmax as exp(log_softmax), whose ROCm kernel
# keeps double precision (pytorch/pytorch#208337), to test whether that defect alone
# explains a failure. Diagnostic only.
import torch
import torch.nn.functional as F

_sm = torch.softmax
_fsm = F.softmax
_tsm = torch.Tensor.softmax

def _fix(orig):
    def f(x, dim=None, *a, **k):
        if isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.float64 and not a and not k.get('dtype'):
            return torch.log_softmax(x, dim).exp()
        return orig(x, dim, *a, **k)
    return f

torch.softmax = _fix(_sm)
F.softmax = _fix(_fsm)
torch.Tensor.softmax = _fix(_tsm)
```

`bgradb.cpp` is in the report draft above (build: `hipcc --offload-arch=gfx942 -I$ROOT/include bgradb.cpp -o bgradb -L$ROOT/lib -lhipblaslt`, `ROOT=$(rocm-sdk path --root)`; `LD_LIBRARY_PATH=<other SDK>/lib` runs it against another ROCm). The ISLA probes (`opcheck.py`, `sd_*.py`, `ti_probe.py`) are methods described in the text: a `TorchDispatchMode` rerunning each GPU op on CPU; the smooth_direction test body with the three `_geo_kernel`/`_geometry_kernel`/`_tree_read_kernel` attributes switched one at a time; the certified-walk test body with `set_float32_matmul_precision` set separately for the walk and for `_unmargined`.

### For the gfx1100 (wave32) validator (supersedes round 1's list)

The windows gate is waived; wave32 is the remaining required gate. On the gfx1100 host, at `head_sha`:
1. Environment as round 1's list, with `gfx1100` for `gfx942`: TheRock `rocm[libraries,devel,device-gfx1100]==10.2.0`, `torch[device-gfx1100]==2.13.0+rocm10.2.0` **plus the family package `amd-torch-device-gfx110x==2.13.0+rocm10.2.0`** (AOTriton's SDPA kernels; without it HealDA and DiT attention fail with `hipErrorInvalidImage`), `torchvision==0.28.0+rocm10.2.0` (the TheRock build for torch 2.13; `0.29.2+rocm10.2.0` needs torch >= 2.14), the Warp `v1.17.0-amd0` release wheel (`--no-deps`), the fork checkout with `.[mesh-extras,model-extras,datapipes-extras,uq-extras,sym] --group dev` under a constraints file of the ROCm pins, tensorboard >= 2.22, protobuf >= 6.33.6, the amdsmi `.pth` if `device_count()` reads 0.
2. earth2grid (optional): `PYTORCH_ROCM_ARCH=gfx1100 pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz`, then check `import healpixpad_cuda` from a neutral directory. Backends as round 1: PyG (with the torch_sparse patch), CuPy, ROCm/apex, ROCm/TransformerEngine `v2.19_rocm` (`NVTE_ROCM_ARCH=gfx1100`; `NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0` at build and run time), hipMM; no hipRAFT (no gfx1100 code).
3. Run from the checkout with `OPENBLAS_NUM_THREADS=8`: the full `test/` suite with `-n 8 --dist loadfile`, **ignoring the five capture files** (`--ignore` `test/models/fno/test_fno.py test/utils/test_capture.py test/models/afno/test_afno.py test/models/afno/test_modafno.py test/models/mlp/test_fully_connected.py`) and running those five serially, once with `TORCH_BLAS_PREFER_HIPBLASLT=0` and once without under `--timeout=120 --timeout-method=thread` (record whether gfx1100 hangs as gfx942 does); then rerun every failure serially from the checkout. Also `make doctest`, and the `examples/minimal` list (one GPU: the sharded examples with `--nproc-per-node=1`; the two uq distributed examples need two GPUs). Restore `examples/minimal/mesh/assets/bunny.pt` afterwards.
4. If the host has two GPUs, the shards: `python -m pytest test/ --multigpu-dynamic -rfEs` and `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -rfEs` (plan.md has the launchers swapped). Expect the 4 `test_knn_1dmesh` failures (upstream).
5. Wave32 checks: the `_warp_count` vote (`bd439bf0`; `test_isla_geometry_*`, `test_isla_interior_geometry`, `test_isla_goldens` CUDA cases); `experimental/nn/symmetry` (Warp tile reductions); `_geo_kernel._blackwell()` (reads 11 on gfx1100, so RDNA takes the compute-capability-10 launch tuning; time `test_isla_*`, and note whether `smooth_direction[fp32]` passes under that tuning, which gave 3.6e-6 on gfx942); `test_intrinsic_walk_is_the_box_walk_certified` (on RDNA "high" is expected to be IEEE float32; record a 512x512 float32 matmul's error at "highest" and "high"); the softmax check (`softmax_min.py` below); TE `te_tiny_repro.py` and `bgradb.cpp` built with `--offload-arch=gfx1100`.
6. Classify against this round's list: CPU BLAS (23), port 12345 (host-specific), float64 softmax (2), TE `BGRADB` (4), capture hang (5 files), xdist/cwd contention (pass serially), `smooth_direction[fp32]` (intermittent), `test_knn_1dmesh` (upstream, static shard).

## Lesson for cuda-to-rocm: hipStreamDestroy waits for the stream's pending work

For faults-memory-streams.md. `cudaStreamDestroy` returns at once when the stream still has work and releases it later; `hipStreamDestroy` (ROCm 10.2, HIP 7.17, gfx942) blocks the host until that work completes, even when the only work is a `hipStreamWaitEvent` on another stream's event. Code that creates a short-lived stream per call to order cleanup after compute (here a guard stream made to wait on a borrowed torch stream, then dropped) silently becomes a host synchronization on every call: overlap disappears and tests that assert asynchrony fail, with no error. Fix: keep the helper stream alive (one per device) and reuse it. Measured 0.38 s blocking behind a 380 ms kernel. (physicsnemo)

## Lesson for cuda-to-rocm: Warp native snippets see `__CUDA_ARCH__` on AMD

For faults-wavefront.md (or platform-limits.md, runtime-compiled kernels). Warp's HIP backend compiles `wp.func_native` snippets with `__CUDA_ARCH__` defined, so a `#if defined(__CUDA_ARCH__)` branch with `__ballot_sync(0xffffffffu, x)` or `__shfl_*_sync(0xffffffff, ...)` is taken on AMD and hipRTC rejects it ("static assertion failed ... The mask must be a 64-bit integer"); the module fails to build at first launch. Put an `#if defined(__HIP_DEVICE_COMPILE__)` branch first, with `__popcll(__ballot(x))` (64-bit result on both wavefront widths) or full-wavefront shuffles, and keep the CUDA branch. (physicsnemo)

## Lesson for cuda-to-rocm: ROCm Triton's libdevice lacks the fast_* functions

For platform-limits.md (Triton). `triton.language.extra.libdevice` on ROCm dispatches to the HIP libdevice, which has `sin`/`cos` (and `fast_expf`, `fast_dividef`, `fast_tanhf`) but no `fast_sinf`/`fast_cosf`. The generic module still has those names, so binding them at import succeeds; the kernel's first launch then fails at compile with `AttributeError: module 'triton.language.extra.hip.libdevice' has no attribute 'fast_sinf'`. Use `sin`/`cos` under `torch.version.hip`. (physicsnemo; wording corrected by the 2026-12-22 review)

## Lesson for cuda-to-rocm: HIP_VISIBLE_DEVICES overrides an empty CUDA_VISIBLE_DEVICES

For diagnosis.md or validation.md. Tests that hide GPUs with `CUDA_VISIBLE_DEVICES=""` (to force a CPU/gloo path in a subprocess) still see the GPU on ROCm when `HIP_VISIBLE_DEVICES` is set in the environment, as it is on shared hosts that pin a GPU per job: `torch.cuda.device_count()` stays 1. Clear `HIP_VISIBLE_DEVICES` too. (physicsnemo)

## Lesson for moat-porting: timeit.sh runs the command from the MOAT checkout

`utils/timeit.sh` does `cd "$(dirname "$0")/.."` (line 14), so a wrapped `pytest test/` or `pip install .` runs from the MOAT root and finds nothing ("file or directory not found", "Neither setup.py nor pyproject.toml found"). Pass absolute paths, or wrap `bash -c "cd <checkout> && exec ..."`; tests that write files in the cwd (checkpoints) or spawn `python -c` importing `test.*` need the checkout as cwd. Also, the fleet job environment sets `PYTHONPATH=<job>/pylib`; pip then treats packages found there (typing_extensions) as installed in a new venv, which `python -I` later cannot see. (physicsnemo)

## Lesson for cuda-to-rocm: reduced-precision float32 matmul on MI300 truncates its inputs

For faults-numerics.md (or validation.md, tolerances). With `torch.set_float32_matmul_precision("high")` (or `allow_tf32`), ROCm PyTorch on MI300X (gfx942) runs float32 products with inputs truncated to TF32's 10 mantissa bits, not rounded: a float64 emulation with truncated inputs matches the GPU result to float32 accumulation noise, a rounding one is off by about 3x the error (median relative 7.3e-4 against 2.4e-4 on random data). Truncation is biased toward smaller magnitudes, so a test that relies on reduced-precision error being symmetric (a negative control expecting some wrong answers, a distance compared to a threshold) can behave differently from CUDA's TF32. Measure with a 512x512 product at "highest" and "high" before assuming TF32 behavior; keep such checks at "highest" on ROCm. (physicsnemo)

## Lesson for cuda-to-rocm: PyTorch's ROCm float64 softmax is float32-accurate past 1024 elements

For faults-numerics.md (library gaps). On ROCm only, `torch.softmax` on float64 rows longer than 1024 elements goes through a fast path that calls `__expf`, so the result is accurate to about 2e-6 relative and tiny weights flush to 0 (pytorch/pytorch#208337, fix PR #209080; present in torch 2.13 to 2.17 nightlies). `log_softmax` is accurate. A float64 GPU-vs-CPU agreement test of an attention or kernel-weight path that fails at 1e-9 should be bisected with a dispatch mode that reruns each GPU op on CPU before any tolerance is touched; `exp(log_softmax(x))` is an accurate stand-in to confirm it. (physicsnemo)

## Lesson for cuda-to-rocm: hipBLASLt BGRADB has no algorithm for small m or n

For library-substitutions.md (hipBLASLt). `hipblasLtMatmulAlgoGetHeuristic` with `HIPBLASLT_EPILOGUE_BGRADB` returns no algorithm when m or n is small (f32: 1 to 3; f16: up to about 6; bf16 fine), through ROCm 10.4 nightlies, while the default epilogue works. ROCm TransformerEngine uses BGRADB for a `Linear` layer's weight gradient with a bias, so a tiny layer (a one-output head) fails in backward with "Unable to find any suitable algorithms". Check with a direct heuristic query before blaming the caller; a fallback to the default epilogue plus a separate bias reduction avoids it. (physicsnemo)

## Lesson for moat-porting: pytest-timeout cannot interrupt a HIP hang under xdist

A test that hangs inside a HIP call (here hipBLASLt under graph capture) is not stopped by pytest-timeout's default signal method, so an `-n 8` run sits at 99% with idle workers and no per-test timeout ever fires. Run suspected files serially with `--timeout-method=thread`, which dumps the stacks and fails the test; SIGINT to the xdist controller still writes the junit XML and the summary of what ran, and the collected-minus-junit difference names the tests that never ran. (physicsnemo)

## Review 2026-12-22 (linux-gfx942, reviewer, fleet job mi300b-20261221-165110)

Requested by Jeff Daily: review `c34108443f3b..d61a9f8a` (16 commits) with the pr-review skill, running code; a child agent fact-checked every finding (all confirmed). Environment: round 2's job venv copied with `cp -al`, the 328 text files naming the round 2 job rewritten into new files and moved over the links (none edited in place; afterwards no text file or `.so` in the venv names another job), a fresh `git clone` of the fork at `d61a9f8a`, `protect-fork` run, a base worktree at `c34108443f3b`. Two MI300X pinned (`HIP_VISIBLE_DEVICES=5,6`), `ulimit -c 0`, `timeout` around every GPU run, Warp/Triton/Inductor caches in the job directory.

### Port Review: physicsnemo (moat-port vs main c34108443f3b)

The port fixes physicsnemo's HIP-only failures (ISLA warp vote, HealDA libdevice, ROCm wheel names, a per-device Warp guard stream) and gates tests on ROCm; **Request Changes** for one test-collection regression in shared test code (two commits).

#### Testing / Backward Compatibility (upstream)

1. **`81c45577` aborts the pytest session wherever apex is not installed (CPU, CUDA or ROCm).** `test/models/diffusion/test_song_unet_agn_amp.py:26` (and the same decorators throughout `test_song_unet_pos_embd_agn_amp.py` and `test_song_unet_pos_lt_embd_agn_amp.py`): `@requires_module("apex.contrib.group_norm")` runs at import, and physicsnemo-testing's `_check_requirement` calls `importlib.util.find_spec`, which imports the parent package and raises `ModuleNotFoundError: No module named 'apex'` instead of returning None. Measured with PyPI `torch 2.13.0+cpu` and no apex: `pytest test/models/diffusion/ --collect-only` at head gives 3 collection errors and `Interrupted: 3 errors during collection` (base: 196 collected, no error); `pytest test/ --collect-only` aborts the same way (head 23971 collected + 3 errors; base 23991, none), so upstream's `make pytest` would run nothing on any host without apex. The conftest change alone does not suffice: these tests hard-code `use_apex_gn=True` and never pass it to `apex_device`. Fix: keep the conftest change, restore `@requires_module("apex")` in the three files, and add a module-level `pytestmark = pytest.mark.skipif(not _is_apex_available, reason="apex GroupNorm (apex.contrib.group_norm) is not installed")` importing `_is_apex_available` from `physicsnemo.nn.module.group_norm` (the check the model itself uses); `pytest.importorskip("apex.contrib.group_norm")` at module top also works (it skips: "No module named 'apex'"). Rerun the three files with ROCm apex (expect 42 skipped, as now) and collect them on the CPU torch venv without apex.
2. **`ed0e4616` has the same defect for DALI, reachable on ROCm.** `test/datapipes/test_mesh_datapipe.py:30`: `@requires_module(["vtk", "warp", "nvidia.dali"])` raises at collection when vtk and warp are installed and no `nvidia` package exists. A ROCm install per the fork README (fresh venv below) has no `nvidia` package; this job's venv has one only through a stray `nvidia-cuda-cupti` wheel that nothing requires, which is why the round's runs did not see it. Reproduced by hiding `nvidia` with a meta-path finder in the ROCm venv: head `ERROR collecting ... No module named 'nvidia'`, base 2 collected. Linux CUDA torch wheels pull in `nvidia-*` wheels, so CUDA CI is not expected to hit it (not tested on NVIDIA). Fix: keep `@requires_module(["vtk", "warp"])` and add `pytest.importorskip("nvidia.dali")` in the test or at module level.

#### Commit Hygiene (squash list, does not block)

- Bodies hard-wrapped (`prose.py`): `bd439bf0`, `dc288ce8`, `7eb90767`, `e144f8c8`, `ed0e4616`, `144e3590`, `10e89dca`, `f1fd226c`, `fab5dbd1`, `adc4da10`, `65819526` (already on the porter's list). The other five are clean.
- `10e89dca` says "8 failures before"; the serial count was 7 (porter's list).
- The fix commits for findings 1 and 2 should be folded into `81c45577` and `ed0e4616` at the squash, so their messages ("the apex GroupNorm cases skip", "2 skipped") stay true.

#### Records corrected in place (records-only)

- `plan.md` test plan had the multi-GPU launchers swapped (static runs inside `torchrun`, dynamic tests spawn their own processes; physicsnemo-testing's plugin and upstream `skills/physicsnemo-shard-tensor/references/testing.md`); now `pytest test/ --multigpu-dynamic` and `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static`. Round 1's "Not run here" line had the same pairing; corrected.
- Lesson "ROCm Triton's libdevice lacks the fast_* functions": the generic `triton.language.extra.libdevice` has `fast_sinf` on ROCm Triton 3.9, so the bind at import succeeds; the AttributeError (`module 'triton.language.extra.hip.libdevice' has no attribute 'fast_sinf'`) is raised at kernel compile on first launch (base run: 6 failed, 50 passed in `test/datapipes/healda`), and the HIP module does have `fast_expf`, `fast_dividef`, `fast_tanhf`. Lesson text reworded.

### Evidence (checks that found no problem)

- Checks: `jargon.py --port physicsnemo` clean; `prose.py` per commit body as listed above; every commit has a title of 72 characters or fewer, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>` (upstream's DCO convention; upstream commits carry `Signed-off-by`), "Authored with Claude.", a Test Plan with literal commands, and no `Co-Authored-By`. `[ROCm]` sits only on the ROCm-specific commits; the four shared fixes (`e144f8c8`, `ed0e4616`, `144e3590`, `81c45577`) carry none, and `7eb90767`, whose table names AMD wheels, is correctly prefixed.
- GPU run of the changed and related files at `d61a9f8a` (`test_isla_geometry_{fast,band,degenerate,thin}`, `interior_geometry`, `fallback`, `second_stream`, `query_shared`, `test/core/`, `test_point_sobolev`, `test_hidden_syncs`, `test_function_registration`, `test_muon_distributed`, `test/datapipes/healda`, `test_mesh_datapipe`; `-n 8 --dist loadfile`): **1013 passed, 129 skipped, 1 failed**, the failure `second_stream[cuda-after_ready]` (a timing test built on 100 ms sleeps), which passed serially 3 of 3 (41 passed, 1 skipped each): xdist contention, as the porter classified.
- ISLA vote (`bd439bf0`): at base the module fails to build (`static assertion failed ... The mask must be a 64-bit integer`, "HIP kernel build failed with error code 6"; `test_isla_interior_geometry` 1 failed, 9 passed with `-x`); at head every geometry file passes on wave64. Callers use the count only as a wavefront-uniform loop condition (`live = _warp_count(walking)`) and an any-test (`> 0`); per-thread work stays guarded by thread-local state, so a 64-lane vote changes only how long converged lanes idle, not any slot. `__ballot` returns a 64-bit mask on wave32 too; the CUDA (`__ballot_sync`) and CPU branches are byte-identical. The wave32 run is the gfx1100 validator's (item 5 of round 2's list).
- HealDA `sin`/`cos` (`dc288ce8`): the change is inside `if torch.version.hip is not None`; CUDA keeps `fast_sinf`/`fast_cosf`.
- Optional-backend detection (`7eb90767`): A/B of `get_installed_version` at base and head with mocked distributions (`agent_space/rv/vc_ab.py`): identical results for `cupy-cuda12x`, plain `cupy`/`rmm`/`pylibraft`, and nothing installed; only `amd-*` installs change (now found). The one divergence is the unrealistic co-install of `cupy-cuda12x` and `amd-cupy` (amd wins). All three AMD names exist on AMD's index (`pypi.amd.com/rocm-10.0.0/simple/`: `amd-cupy 14.1.1`, `amd-hipmm 5.0.0`, `amd-pylibraft 2.0.0`).
- Guard stream (`10e89dca`, `cad6f313`): probe `agent_space/rv/guard_probe.py`, the fork code ("reuse") against the CUDA path forced on ROCm ("fresh"): two devices get two guards (`cuda:0`, `cuda:1`) and correct results; 8 threads x 200 scopes on their own streams on one device give correct sums with one guard per device; graph capture of a Warp launch inside the scope with `sync_enter=False`, replay and use afterwards all work in both modes; interpreter exit prints nothing. Host time of a scope behind a 0.15 s side-stream kernel: reuse 0.000 s, fresh 0.153 s, which also confirms the `hipStreamDestroy` lesson. The guard is still a blocking Warp stream that waits on the borrowed stream at every exit, so the legacy-stream ordering `SideStream` relies on is unchanged; the unlocked dict can at worst create a second guard once (dropped, one host wait). CUDA's `else` branch is byte-identical to base. `test/core/test_function_spec.py`: 24 passed.
- ROCm-gated tests keep their strength: `fab5dbd1` still requires identical NaN places and every other value bitwise; `adc4da10` (2e-6 on ROCm only) is the measured floor (base on MI300X: "Sobolev adjoint PCG did not converge"; head 1 passed); `d61a9f8a` makes the negative control stronger on ROCm (IEEE products for the control only, the walk still at "high"): base 1 failed 15 passed, head 16 passed with `ISLA_RUN_SLOW_TESTS=1`. The truncation claim holds: a 512x512 product at "high" matches a truncating-TF32 float64 emulation to 1.7e-7 median relative and differs from a rounding one by 8.7e-4 (2048: 3.4e-7 vs 8.8e-4; `agent_space/rv/tf32_probe.py`). `f1fd226c` skips on `not _PTX`, and `_PTX = torch.version.hip is None`, so CUDA always runs it. `6f047501`/`0ff52646`: `HIP_VISIBLE_DEVICES=5 CUDA_VISIBLE_DEVICES=` still shows 1 device, both empty show 0.
- README "AMD GPUs (ROCm)" section, verbatim in a fresh venv under the job venv (`agent_space/rv/readme_check.sh`, own pip cache): the three commands install `torch 2.13.0+rocm10.2.0`, `torchvision 0.28.0+rocm10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `warp-lang 1.17.0+rocm10.2.amd0` (from the release URL), `rocm 10.2.0`, `nvidia-physicsnemo 2.3.0`; an FNO forward/backward and `radius_search` ran on the MI300X; `pip install .` then installed 2.4.0a0 and kept torch, torchvision, triton and warp.
- Remaining failures, samples rerun: CPU BLAS: `test_wigner.py` + `test_isla_goldens.py` with GPUs hidden, ROCm wheel (`BLAS_INFO=open`) 10 failed / 505 passed, PyPI CPU torch (`BLAS_INFO=mkl`) 515 passed / 0 failed. hipBLASLt BGRADB: `bgradb.cpp` rebuilt here against the job venv's 10.2 SDK (`ldd` confirms its `libhipblaslt.so.1`): "bgradb with no algorithm: 94 of 192 shapes"; `test_flare_te_activation_checkpointing` serially: `RuntimeError: Unable to find any suitable algorithms`. Float64 softmax (`softmax_min.py`): 6.95e-16 at 1024, 1.95e-6 at 1025, 2.50e-6 at 4096. Port 12345: bind fails `EADDRINUSE` and a connect succeeds (a listener outside this job).

### Porter round 2's questions (reviewer's view)

1. hipBLASLt BGRADB report: agree it should be filed; it reproduces here unchanged, and the draft is accurate. Before posting, the rule to test newer ROCm is met by round 2's 10.4.0a20261221 nightly run.
2. NVIDIA comparison for `smooth_direction[fp32]`: agree; without it the case stays unclassified, and it should be settled before `pr-ready`, since the gate otherwise carries an intermittent failure.
3. Upstream sharded-knn regression: agree with no action from us; it is upstream's own and visible on NVIDIA, and an issue from AMD on NVIDIA's project is Jeff's call.

### Verdict

Changes requested (findings 1 and 2), back to the porter. Every other item asked for checked out as described.

## Porter round 3 (2026-12-22, linux-gfx942, MI300X, fleet job mi300b-20261221-174656)

Requested by Jeff Daily: fix the two findings of "Review 2026-12-22" as new commits on `d61a9f8a`. Dispatcher pin `HIP_VISIBLE_DEVICES=5` (one MI300X), kept. Lock taken with `set-state physicsnemo linux-gfx942 porting`. Every GPU run under `ulimit -c 0` and a `timeout`, `$FLEET_VENV/bin` first on PATH, `PYTHONPATH` unset.

**Stopped at `ported` with head `1e3ac3c3` (two new commits on `d61a9f8a`), lock released.** Both findings fixed; the reviewer's reproductions now collect and skip.

### Environment

- The review job's venv (with its `cpuref` PyPI CPU torch venv and `docvenv`) and its Warp and Triton caches were copied with `cp -al`. The 296 text files in the venv that named the review job were rewritten into new files (`sed > tmp`, `chmod --reference`, `mv` over the link), none edited in place; afterwards `grep -rl` over the whole venv, binaries included, finds no other job's directory, and no symlink in it points into another job. `venv-base-links` is identical to the review job's. The fork checkout is a fresh `git clone` of `AMD-Ecosystem/physicsnemo` at `d61a9f8a`, `protect-fork` run.
- `utils/timeit.sh` needs `MOAT_PYTHON=/opt/python-3.11-venv/bin/python3` when the job venv is first on PATH (the venv's Python has no `jsonschema`, and timeit refuses).

### Commits (`d61a9f8a..1e3ac3c3`)

- `641c21f7` Skip the apex GroupNorm test modules instead of failing collection: the three `*_agn_amp` files get upstream's `@requires_module("apex")` back and a module-level `pytest.importorskip("apex.contrib.group_norm")`, the idiom upstream already uses for an apex submodule (`test/utils/test_capture.py`: `optimizers = pytest.importorskip("apex.optimizers")`). The conftest change of `81c45577` stays. Against base `c3410844` the three files now differ only by that one line each.
- `1e3ac3c3` Skip the mesh datapipe test without DALI instead of failing collection: `@requires_module(["vtk", "warp"])` restored (byte-identical to base), `pytest.importorskip("nvidia.dali")` as the test's first statement, so each of the two parametrizations reports its own skip and `ed0e4616`'s "2 skipped" stays true.
- Why not `_check_requirement`: the defect is in physicsnemo-testing (`importlib.util.find_spec("a.b")` imports `a` and raises when it is absent; a `try/except ModuleNotFoundError: return False` would fix every caller). That helper is a separate repository pinned at `v0.1.0` in `pyproject.toml`, so fixing it means a change and release there plus a pin bump here, which is neither as small nor confined to this PR; the test-side fix matches upstream's existing pattern. The helper bug could be reported to physicsnemo-testing; that is Jeff's call and nothing was filed.
- Squash: `641c21f7` folds into `81c45577` and `1e3ac3c3` into `ed0e4616` at the PR-preparation squash (no amend, rebase or force-push now). When folding, `81c45577`'s second paragraph ("the `*_agn_amp` files require that module") must say the three modules skip via `pytest.importorskip("apex.contrib.group_norm")` with `@requires_module("apex")` kept, and its Test Plan result should add the no-apex case (collection clean, the three modules skip); `ed0e4616`'s body needs only the `importorskip` wording and its hard-wrap fixed (already on the squash list).

### Evidence

- Finding 1, PyPI `torch 2.13.0+cpu`, no apex (`venv/cpuref`, GPUs hidden), fixed tree vs a worktree at `d61a9f8a`:
  - `pytest test/models/diffusion/ --collect-only -q`: fixed **173 collected, no error**; `d61a9f8a` 173 collected, 3 errors, "Interrupted: 3 errors during collection". (The reviewer's base count of 196 included the 23 tests of these three modules; they are now skipped at module level, not collected.)
  - `pytest test/ --collect-only -q`: fixed **23971 collected, no error**; `d61a9f8a` 23971 collected + 3 errors, Interrupted.
  - The three files run: **3 skipped** ("could not import 'apex.contrib.group_norm': No module named 'apex'").
- Finding 2, ROCm venv with `nvidia` hidden by the reviewer's meta-path finder (`no_nvidia_collect.py`), `test/datapipes/test_mesh_datapipe.py -rs`: fixed **2 skipped** ("could not import 'nvidia.dali': No module named 'nvidia'"); `d61a9f8a` `ModuleNotFoundError: No module named 'nvidia'`, "Interrupted: 1 error during collection".
- GPU (MI300X, ROCm venv, ROCm apex without `contrib.group_norm`, `nvidia` namespace present without DALI):
  - The three amp files plus the mesh datapipe test: **5 skipped** (3 modules, "No module named 'apex.contrib.group_norm'"; 2 mesh cases, "No module named 'nvidia.dali'"). The reviewer's "42 skipped" was per-test; module-level skips report one line per module.
  - `pytest test/models/diffusion/ -n 8 --dist loadfile -rs` (2:46): **227 passed, 70 skipped, 8 xfailed, 2 failed**. Skips: 52 via the conftest's `apex_device` ("apex GroupNorm (apex.contrib.group_norm) is not installed"), 3 amp modules, 8 ONNX runtime not installed, 7 CPU/CUDA-only. The 2 failures are `test_song_unet_checkpoint[cpu]` and `[cuda:0]` on one xdist worker (`FileNotFoundError: 'checkpoint.mdlus'`, then a state_dict mismatch): the shared-cwd `checkpoint.mdlus` class from round 1. Serially, `-k test_song_unet_checkpoint` over the directory: **4 passed, 5 skipped**.
  - `make doctest` (coverage + `pytest --doctest-modules physicsnemo/ ...`): **432 passed, 32 skipped, 0 failed** (1:08). The two `.mdlus` files it leaves in the checkout were deleted.
- Checks: `ruff check` and `ruff format --check` (ruff 0.17.8) clean on the four files. `jargon.py --port physicsnemo`: clean, and confirmed to scan (`--commits main..moat-port` and `--diff main..moat-port` with the fork's local `main` at `c3410844`, 18 commits, both clean; a planted file with two in-house terms is reported, rc 1). `prose.py` on both new commit bodies: clean; no non-ASCII. Titles 66 and 70 characters, no `[ROCm]` (shared test code, names no HIP/ROCm), "Authored with Claude.", Test Plan with literal commands, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, no `Co-Authored-By`.
- Pushed plainly: `d61a9f8a..1e3ac3c3 moat-port -> moat-port`; `ls-remote` shows `1e3ac3c3ed03fb5cf1ad1ab4a407e3a084dfffbe`.

### What the review must check

1. `641c21f7`: the module-level `pytest.importorskip("apex.contrib.group_norm")` skips all three `*_agn_amp` modules wherever apex or its GroupNorm extension is missing, and with an apex that has GroupNorm (NVIDIA's) the import succeeds and the tests run unchanged (not exercised here; no such apex on this host). Confirm every test in those files needs GroupNorm, so a whole-module skip loses nothing (each builds with `use_apex_gn=True`).
2. `1e3ac3c3`: the in-test `importorskip` runs before any DALI-dependent import, and the decorator is byte-identical to base.
3. Rerun the reviewer's two reproductions (CPU torch without apex, collection clean; ROCm with `nvidia` hidden, 2 skipped).
4. The squash notes above (two folds and the message edits for `81c45577`) are on the PR-preparation squash list.

## Review 2026-12-22, round 3 delta (linux-gfx942, reviewer, fleet job mi300b-20261221-182114)

Requested by Jeff Daily: review `d61a9f8a..1e3ac3c3` (porter round 3, `641c21f7` and `1e3ac3c3`) with the pr-review skill; "Review 2026-12-22" stands for everything before `d61a9f8a`. No finding was reported, so the fact-check pass had nothing to check. Environment: port round 3's job venv (with `cpuref` and `docvenv`) and its Warp/Triton/Inductor caches copied with `cp -al`. The 296 venv text files and 2422 cache text files that named the round 3 job were rewritten into new files and moved over the links (none edited in place). 92 Triton cache entries and 13 Warp cache kernels still named the first review job (165110) in compiled artifacts, so they were deleted from this copy. Afterwards `grep -rl fleet/jobs/` over the venv and cache, binaries included, names only this job, and no symlink points into another job. A fresh `git clone` of the fork at `1e3ac3c3`, `protect-fork` run, and a worktree at `d61a9f8a`. One MI300X (`HIP_VISIBLE_DEVICES=5`, the dispatcher's pin), `ulimit -c 0`, `timeout` around every GPU run, `OPENBLAS_NUM_THREADS=8`. `cpuref` gets `typing_extensions` only from the job's `pylib` (`PYTHONPATH=<job>/pylib`), as in round 3. The fleet guard refused a `pip install` into `cpuref`, so nothing was installed.

### Port Review: physicsnemo (moat-port, delta d61a9f8a..1e3ac3c3)

Both commits turn round 2's collection errors into skips with `pytest.importorskip`, with upstream's decorators restored byte-for-byte. **Approve**: no problems found.

### Evidence (checks that found no problem)

- Diff against base `c3410844`: each `*_agn_amp` file differs from upstream by one line, `pytest.importorskip("apex.contrib.group_norm")`. `test_mesh_datapipe.py` differs by one line, the in-test `pytest.importorskip("nvidia.dali")`, which runs before `import vtk` and the `MeshDatapipe` import. The decorator is byte-identical to base. No dotted `requires_module` name remains anywhere in `test/` at base or head, so the physicsnemo-testing `find_spec` defect has no caller left.
- What the guard skips: `importorskip` imports the same module the model imports (`importlib.import_module("apex.contrib.group_norm")` in `physicsnemo/nn/module/group_norm.py:32`). With a GroupNorm-bearing apex, the import succeeds and the tests run as upstream wrote them. pytest 9.2's `importorskip` defaults to `exc_type=ModuleNotFoundError`, so a missing apex, a missing `contrib.group_norm` or an unbuilt `group_norm_cuda` extension skips. An installed but broken extension (a plain `ImportError`) errors loudly; `test/utils/test_capture.py` already uses the same idiom for `apex.optimizers`.
- Every test in the three modules needs apex GroupNorm (shim experiment, GPU). A pytest plugin `agent_space/r3/shim/fakegn.py` installs a stand-in `apex.contrib.group_norm` on top of ROCm apex. Run it two ways with `-p fakegn` on the three files:
  - `FAKE_GN=ok` (torch GroupNorm plus activation): all 42 tests run, **23 passed, 19 skipped**. The skips are 13 "Apex GN is not supported on CPU" and 6 cases of "Proper ONNX runtime is not installed" (3 tests, 2 devices each).
  - `FAKE_GN=boom` (the constructor raises): **23 failed, 19 skipped**, and every failure is `RuntimeError: FAKE_GN boom: apex GroupNorm constructed`.

  No test passes without building an apex GroupNorm, so a whole-module skip hides nothing. With real NVIDIA apex the tests run exactly as at upstream base. Upstream apex was not built: its `contrib.group_norm` is a CUDA extension that cannot be built on this host, and the shim answers the question directly.
- DALI: with `nvidia.dali` present, `importorskip` returns and the test body is upstream's.
- Reproductions rerun:
  - PyPI `torch 2.13.0+cpu` (MKL), no apex, GPUs hidden, `pytest test/ --collect-only -q`: head **23971 collected, no error** (rc 0); `d61a9f8a` 23971 collected, 3 errors, "Interrupted: 3 errors during collection" (rc 2). The three amp files run: **3 skipped** ("No module named 'apex'").
  - ROCm venv with `nvidia` hidden (`agent_space/r3/no_nvidia_collect.py`), `test_mesh_datapipe.py -rs`: head **2 skipped** ("could not import 'nvidia.dali': No module named 'nvidia'"); `d61a9f8a` `ModuleNotFoundError: No module named 'nvidia'` at collection.
- GPU (MI300X, ROCm apex without `contrib.group_norm`, `nvidia` namespace present without DALI, under `timeit.sh`):
  - The four affected files: **5 skipped** (3 modules, 2 mesh cases).
  - `pytest test/models/diffusion/ -n 8 --dist loadfile -rs` (3:29): **227 passed, 70 skipped, 8 xfailed, 2 failed**, the same counts as round 3. Skips: 52 conftest `apex_device`, 3 amp modules, 8 ONNX, 7 CPU/CUDA-only. Failures: `test_unet_checkpoint[cpu]` and `[cuda:0]`, `FileNotFoundError: 'checkpoint.mdlus'`, the shared-cwd xdist class from round 1. Serially, `-k checkpoint` over the directory: **37 passed, 32 skipped, 4 xfailed, 0 failed**.
  - `make doctest`: **432 passed, 32 skipped, 0 failed** (0:51). The two `.mdlus` files it leaves in the checkout were deleted; `git status --porcelain` is clean.
- Commit checks: `jargon.py --port physicsnemo` is clean. It needs a local `main` ref in the clone, which was set to `origin/main` = `c3410844`; before that it refused with "cannot resolve main..moat-port". `prose.py` is clean on both bodies, with no non-ASCII. Titles are 66 and 70 characters, with no `[ROCm]` (shared test code that names no HIP or ROCm). Both have "Authored with Claude.", a Test Plan with literal commands, and `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, with no `Co-Authored-By`. `641c21f7`'s claim that every test builds with `use_apex_gn=True` holds (shim above). `ruff check` and `ruff format --check` (0.17.8) are clean on the four files.

### Squash list (unchanged, does not block)

Round 3's folds stand: `641c21f7` into `81c45577` and `1e3ac3c3` into `ed0e4616`, with the message edits listed under "Porter round 3". The earlier hard-wrap and "8 failures" items stay as well.

### Verdict

Review passed at `1e3ac3c3ed03fb5cf1ad1ab4a407e3a084dfffbe`.

## Validation 2026-12-22 (linux-gfx942, validator, fleet job mi300b-20261221-184440)

Requested by Jeff Daily: validate `1e3ac3c3` on gfx942 with an environment built in the job directory. Two MI300X (dispatcher pin `HIP_VISIBLE_DEVICES=5,1`, kept), `ulimit -c 0`, `timeout` around every GPU run, `$FLEET_VENV/bin` first on PATH, `PYTHONPATH` unset, `OPENBLAS_NUM_THREADS=8`, Warp/Triton/Inductor caches in the job directory. Fork clone at `projects/physicsnemo/src`, `moat-port` = `1e3ac3c3ed03fb5cf1ad1ab4a407e3a084dfffbe`, `protect-fork` run, nothing pushed.

**Verdict: `validation-failed` at `1e3ac3c3`.** One failure belongs to the port: physicsnemo's Warp union-find (`physicsnemo/mesh/utilities/_union_find_warp.py`) returns wrong connected components on MI300X. It is upstream code, but it depends on a single coherent GPU L2, which only holds on CUDA hardware, so it fails at base `c3410844` too, and the fix is small and belongs on `moat-port` (details below). Everything else matches the porter's gfx942 results: the other 40 failures of the full run fall in the classes rounds 1 to 3 recorded, and the shards, `make doctest`, `examples/minimal` and the earth2grid tests pass as before.

### Environment (built fresh, nothing copied from earlier jobs)

- `$FLEET_VENV/bin/python -m pip` with `--ignore-installed --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple`: `rocm[libraries,devel,device-gfx942]==10.2.0`, `torch[device-gfx942]==2.13.0+rocm10.2.0`, `torchvision==0.28.0+rocm10.2.0` (pulls `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `amd-torch-device-gfx942`). `torch.cuda.device_count()` read 0 until a `.pth` put `$(rocm-sdk path --root)/share/amd_smi` first on `sys.path`; then 2.
- Warp: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (the released value), installed `--no-deps`.
- physicsnemo: editable install of the checkout, `.[mesh-extras,model-extras,datapipes-extras,uq-extras,sym] --group dev "tensorboard>=2.22" "protobuf>=6.33.6"` under a constraints file of the ROCm pins (torch, torchvision, triton, warp-lang, rocm, rocm-sdk-*, amd-torch-device-gfx942); pip kept every pin. numpy 2.4.6, `physicsnemo-ops 0.0.1.dev29+gdd1b00c82`, pytest 9.2.0.
- Backends, each built as a wheel with `pip wheel --no-build-isolation --no-deps` (`PYTORCH_ROCM_ARCH=gfx942 FORCE_CUDA=1`, `HIP_DEVICE_LIB_PATH` and `CMAKE_PREFIX_PATH` from the SDK root), the five builds in parallel within `MAX_JOBS`:
  - hipMM and hipRAFT: `amd-hipmm==5.0.0 amd-libhipmm amd-rocmds-logger amd-pylibraft==2.0.0 amd-libraft==2.0.0` from `https://pypi.amd.com/rocm-10.0.0/simple/` (with `rocm-bindings-hip 10.0.0.0.1.2`, `hip-python-interop`); `rmm 5.0.00` imports.
  - CuPy: `ROCm/cupy` `release/14.2.0.amd0` at `8783b15e1` (submodules), `CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942`, cython 3.2.9, fastrlock; 4 min. `cupy 14.2.0`, `is_hip` True, sums and FFT right.
  - apex: `ROCm/apex` `3f0b5b1` with `APEX_BUILD_APEX_C=1 APEX_BUILD_AMP_C=1 APEX_BUILD_FUSED_ADAM=1 APEX_BUILD_FUSED_LAYER_NORM=1`; 2 min. FusedLayerNorm max diff 4.8e-7; no `apex.contrib.group_norm` (as recorded).
  - TransformerEngine: `ROCm/TransformerEngine` tag `v2.19_rocm` (`5035366fa`, submodules depth 1), `NVTE_FRAMEWORK=pytorch NVTE_ROCM_ARCH=gfx942 NVTE_USE_ROCM=1`, `NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0` at build and run time; 11 min. `te.Linear`/`te.LayerNormLinear` forward and backward in fp32, bf16, fp16.
  - PyG: `torch_geometric 2.8.1` (PyPI); `torch_cluster==1.6.3` from the sdist; `torch_scatter` from rusty1s/pytorch_scatter `f514c10`; `torch_sparse` from rusty1s/pytorch_sparse `ef897d8` with the recorded local patch (a `warp_mask_t` typedef, 64-bit on ROCm, for the three `at::Half` `__shfl_*_sync` wrappers in `csrc/cuda/utils.cuh`); 33 min serial.
  - earth2grid: `https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz` -> `earth2grid-2025.11.1+torch213`; `import healpixpad_cuda` from a neutral directory works; torch and torchvision untouched (TheRock `torchvision 0.28.0+rocm10.2.0`, the build for torch 2.13).
  - Not installed, per the ruling: DGL (no ROCm build for torch 2.13), DALI, NATTEN, nvFuser, TensorRT, cuML.
- `$FLEET_VENV/cpuref`: PyPI `torch==2.13.0+cpu` (MKL) and upstream `warp-lang==1.17.0`, physicsnemo editable with `--group dev`, for CPU comparisons. `$FLEET_VENV/docvenv`: the README check.

**torch_sparse spmm is wrong on wave64 (dependency defect; physicsnemo does not reach it).** `torch_sparse.matmul(SparseTensor, dense)` on the GPU: max error 14 to 20 on random 0/1 matrices (CPU 2.4e-6). With an identity 64x64 matrix every odd row is wrong (32 of 64): `spmm_kernel` assumes 32-lane warps (`row = thread_idx >> 5`, `SHFL_SYNC(FULL_MASK, x, i)` for i < 32, which on ROCm is `__shfl(x, i)` with width 64), so lanes 32 to 63 read the other row. Round 1's statement that spmm is correct on the GPU did not hold. physicsnemo's only torch_sparse use is GraphCast's `khop_adj_all_k` (`SparseTensor @ SparseTensor`, through `torch.sparse.mm`), whose GPU result equals the CPU one (checked, 300 nodes, 3 hops). Deferral `torch-sparse-spmm-wave64-shuffle`.

### Results at `1e3ac3c3`

Full suite minus the five graph-capture files (round 2's list), from the checkout, under `utils/timeit.sh physicsnemo test`:

    python -m pytest test/ --ignore-glob='*docs*' --ignore-glob='*examples*' --ignore=test/models/fno/test_fno.py --ignore=test/utils/test_capture.py --ignore=test/models/afno/test_afno.py --ignore=test/models/afno/test_modafno.py --ignore=test/models/mlp/test_fully_connected.py -n 8 --dist loadfile -p no:cacheprovider -rfEs --timeout=1800

**27736 passed, 41 failed, 3862 skipped, 47 xfailed** (53:39, no hang).

| test dir | pass | fail | skip | xfail |
|---|---|---|---|---|
| active_learning | 102 | 0 | 0 | 0 |
| core | 175 | 0 | 5 | 0 |
| datapipes | 1024 | 0 | 124 | 0 |
| diffusion | 7283 | 0 | 232 | 38 |
| distributed | 177 | 4 | 66 | 0 |
| domain_parallel | 51 | 0 | 2424 | 0 |
| experimental | 5608 | 28 | 536 | 1 |
| mesh | 8204 | 1 | 50 | 0 |
| metrics | 299 | 1 | 5 | 0 |
| models | 1543 | 6 | 131 | 8 |
| nn | 2015 | 0 | 144 | 0 |
| optim | 153 | 0 | 32 | 0 |
| sym | 15 | 0 | 0 | 0 |
| utils | 1087 | 1 | 107 | 0 |
| (other) | 0 | 0 | 6 | 0 |

The five capture files serially: with `TORCH_BLAS_PREFER_HIPBLASLT=0`, **91 passed, 14 skipped, 0 failed** (1:42), the same as round 2. Without it, under `--timeout=120 --timeout-method=thread`, the 15th test of `test_fno.py` times out in backward after `Hip error: 'operation not permitted when stream is capturing'(900) at .../hipblaslt/library/src/amd_detail/hipblaslt.cpp:414`: deferral `therock-torch-213-graph-capture-backward-hang`, unchanged.

All 41 failures, rerun serially (`--timeout=600 --timeout-method=thread`): 37 failed, 4 passed. Classified:
- **Port (new): Warp union-find, 1.** `test_duplicate_detection.py::test_contended_pairs_on_cuda_match_the_torch_loop[warp]`, details below.
- **Environment, TheRock torch 2.13 CPU BLAS, 23:** `test_isla_goldens` (13) and `test_wigner` float64 orthogonality (10, CPU and CUDA), the same set as rounds 1 and 2. With GPUs hidden, `test_isla_goldens.py test_wigner.py`: ROCm wheel (`BLAS_INFO=open`) 10 failed, 505 passed; PyPI CPU torch (`BLAS_INFO=mkl`) 515 passed, 0 failed. Deferral `therock-torch-213-openblas-cpu-defects`.
- **Environment, port 12345 held on this host, 5:** `test_manager` x4, `test_metrics_general::test_means_var` (`EADDRINUSE`), as before.
- **Dependency, PyTorch float64 softmax, 2:** `test_tree_read_cuda_matches_cpu_float64[0.0|0.5]` (pytorch#208337).
- **Dependency, hipBLASLt `BGRADB`, 4:** flare, geotransolver and transolver `te_activation_checkpointing`, GraphCast `te_optims[pyg]`, `Unable to find any suitable algorithms`, as before.
- **Open numerics case, 1:** `test_isla_smooth_direction[fp32]`, failed in the xdist run and serially, the intermittent bound recorded in round 2 (still waiting on the NVIDIA comparison).
- **xdist, shared cwd or host load, 5:** passed serially: `test_song_unet_checkpoint[cpu]`, `test_figconvunet_checkpoint[cpu]` (shared `checkpoint.mdlus`), `test_nonblocking_logger::test_device_time_times_the_stream_between_calls` (timing), `test_isla_second_stream::...host_waits...[cuda]`. `test_isla_second_stream::...marks_what_its_work_reads_as_in_use[cuda-not_marked]` also failed in the serial rerun, which ran while a 32-process CPU run loaded the host; the whole file then passed 5 of 5 times (41 passed, 1 skipped each). It is a timing test built on 100 ms sleeps, the class the review recorded.

Compared with round 2 at `d61a9f8a` (27767 passed, 43 failed, 72 not run): the same classes, with fewer xdist-contention cases this time, plus the union-find failure, which no earlier gfx942 run reported (mesh: 8205 passed, 0 failed in round 2).

Skips (3862): 2537 need `--multigpu-*` (run below); 390 slow ISLA (`ISLA_RUN_SLOW_TESTS`); 234 `requires_module`/`importorskip` for absent optional backends (natten, dgl, nvidia.dali, nvfuser, makani, moto, ...); 55 apex GroupNorm (not in ROCm/apex); 49 "the forced-path guard needs sys.monitoring (Python 3.12+)" (this venv is Python 3.11); 41 missing CI data; 32 Gluon/Blackwell; 29 onnxruntime; 27 "no libdevice of torch's CUDA release" (ISLA's torch-matching atan2 tables, a recorded gap); 3 `HEALPixPaddingv2` CPU cases; the rest are upstream's own CPU/CUDA-only and configuration skips.

Two-GPU shards (both MI300X), from the checkout:
- `python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfE --timeout=900`: **36 passed, 0 failed** (12:25), as round 2.
- `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -rfE --timeout=900`: **1073 passed, 235 xfailed, 4 failed** (2:56), as round 2. The 4 are `test/domain_parallel/ops/test_knn.py::test_knn_1dmesh[cuda:0-*]`, `NotImplementedError: Operator physicsnemo_ops.knn.default does not have a sharding strategy registered` (upstream regression, deferral `physicsnemo-sharded-knn-unregistered-op`).

`make doctest`: **432 passed, 32 skipped, 0 failed** (0:50), as round 3. The two `.mdlus` files it leaves were deleted.

`examples/minimal` (datapipe data per the README, 50k to 100k points; sharded and distributed scripts with `torchrun --standalone --nproc-per-node=2`): **29 of 30 commands pass**: neighbor_list, make_bunny, both data generators, tutorial_4 (default and `dataloader.batch_size=8 dataloader.dataset.device=cuda`), tutorial_5, domain_parallel_reading; uq streaming_predictions, force_statistics, feature_scoring, geometry_scoring, weighted_mean, `test_weighted_mean.py` (8 passed), distributed_moments (default and `--member-groups 1`), distributed_calibration; ShardTensor 1 and 2 baseline and sharded, 3 baseline, sharded, ring-sharded ("Neighbors agreement? True") and reshape_subtract, 4 sharded_conv, 5 `test_training_script.py` (4 passed, 19 skipped: more than 2 GPUs or NATTEN), 6 single-GPU and two-rank ring attention. Not passing: `guardrails/geometry_validation.py` (`FileNotFoundError: DrivAerML training directory not found`, a dataset). `bunny.pt` restored with `git checkout`, and the generated `results/` and `outputs/` directories deleted.

earth2grid-marked tests, `pytest test/nn/module/test_healpix.py test/experimental/models/healda/ test/core/test_registry.py`: **176 passed, 3 skipped** (the `HEALPixPaddingv2` CPU cases), as round 2. In the full run: `test_healpix` 76 passed and 3 skipped, `test_healda` 10, `test_video_healda` 3.

### The port's failure: the Warp union-find on MI300X

`test_contended_pairs_on_cuda_match_the_torch_loop[warp]` (one component of 2**18 elements built from 2**20 random pairs) compares `vectorized_connected_components` on the Warp path with the torch fallback loop. The Warp result is wrong: 2 to 11 elements get the least index of a subtree instead of 0. Evidence (scripts in `agent_space/`, which is not kept; the method is described here):
- The torch fallback agrees with scipy's `connected_components` (86 components) and is the right reference.
- It reproduces at base `c3410844` with the same environment (test body repeated in one process: base 2 of 10 right, head 3 of 10), so the port's changes did not cause it. Warp on CPU is always right.
- **The first call in a process is usually right and later calls fail**, which is why runs differ by test order: through the test-body function, 2 of 20 right. Run alone, the test node fails for a different reason. `connected_components` calls `FunctionSpec.warp_launch_context` (`wp.stream_from_torch`) before `wp.init()`, which raises `AttributeError: 'NoneType' object has no attribute 'cuda_devices'` when nothing in the process has initialized Warp yet. That is upstream and the same at base; in the suite some earlier import initializes Warp.
- The union kernel builds the right forest (86 roots, the right partition, every time). The wrong labels come from GPU kernels that read stale values of `parent` after it: after the union kernel and `wp.synchronize()`, a torch kernel reading `parent` (`parent + 0`) differs from a D2H copy of it at 27 to 200 of 262144 entries, and the gather `least[parent]` is wrong on the GPU while the same gather on the host copies is right. `AMD_SERIALIZE_KERNEL=3` does not help; GPU 1 behaves the same.
- **Pure HIP reproducer, no Warp, no torch** (`hipuf/uf.hip`, `hipcc --offload-arch=gfx942 -O3`): an init kernel, a union kernel with the same algorithm (64-bit `atomicCAS` hooks, path-splitting plain stores `parent[x] = g`), `hipDeviceSynchronize()`, then a copy kernel. The kernel copy differs from a `hipMemcpy` D2H of the same array at 41 to 221 entries in **10 of 10 reps** (HIP runtime 7.17, ROCm 10.2.0). Changing only the union kernel: `__threadfence()` at its end gives 0 of 6, agent-scope atomic stores for the splits (`__hip_atomic_store(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)`) give 0 of 6; `-O0` still fails (5 of 6).
- Reading: the path-splitting writes are plain stores that different threads make to the same element concurrently (a data race under the C++ and CUDA memory models, which the kernel's docstring argues is benign). On a GPU with one L2 the last write wins and every later kernel sees it. MI300X has an L2 per XCD; racing plain stores from two XCDs leave two different copies, and a later kernel can read the stale one. Kernel boundaries do not reconcile that for racing non-atomic stores.
- **Fix for the porter (checked as a diagnostic, nothing committed):** make the splitting store atomic. physicsnemo's `_union_kernel` with `parent[x] = g` replaced by `wp.atomic_exch(parent, x, g)` in `_find_splitting` (root kernel unchanged), through `vectorized_connected_components` with the test's input: **20 of 20 right** (unmodified: 2 of 20). It is correct on CUDA as well (it removes the race); gating it on `torch.version.hip` or keeping it shared is the porter's call. Callers that inherit the wrong result: `mesh/utilities/_duplicate_detection.py`, `mesh/boundaries/_topology.py` (3 sites), `mesh/generate/_repair.py`, `mesh/remeshing/_remeshing.py`, `mesh/repair/nonmanifold_edges.py` (4 sites), `mesh/repair/orientation.py`, `mesh/utilities/_topology.py`, and ISLA `_geometry.py:4364`. The `wp.init()` ordering bug above is a separate upstream bug in the same function; one line fixes it.
- After the fix: rerun `test/mesh/utilities/test_duplicate_detection.py` several times in one process and as part of the full `test/mesh` directory, and repeat the test body 20 times.

### CUDA no-regression and CPU

physicsnemo has no compiled code, so there is no nvcc compile. `cuda-not-validated: no compiled code; no NVIDIA host is reachable from this fleet job`. Every package change of the port is `torch.version.hip`-gated or HIP-only, except the shared `e144f8c8` (an upstream import fix) and `7eb90767` (a name table). CPU A/B of the port's changed test files (`test/core/test_function_spec.py test/core/test_version_check.py test/datapipes/test_mesh_datapipe.py test/domain_parallel/test_function_registration.py`, the four changed ISLA files, `test_point_sobolev.py`, `test/models/diffusion/`, `test_muon_distributed.py`, `test/datapipes/healda`) on the PyPI CPU torch with GPUs hidden, `-n 16 --dist loadfile`: base `c3410844` 578 passed, 577 skipped, 4 xfailed, 1 failed; head 579 passed, 559 skipped, 4 xfailed, 1 failed. The failure is `test_song_unet_checkpoint[cpu]` in both (shared cwd under xdist). The skip difference is the three amp modules now skipping at module level, plus the port's added tests.

### Content checks

- `jargon.py --port physicsnemo`: clean (after `git branch -f moat-port origin/moat-port` in the fresh clone; before that it refused with "cannot resolve main..moat-port").
- README "AMD GPUs (ROCm)": the three commands verbatim in a fresh venv (`$FLEET_VENV/docvenv`) installed `torch 2.13.0+rocm10.2.0`, `torchvision 0.28.0+rocm10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `warp-lang 1.17.0+rocm10.2.amd0`, `rocm 10.2.0`, `nvidia-physicsnemo 2.3.0`; `pip install .` from the checkout then gave 2.4.0a0 and kept all four. An FNO forward/backward and `radius_search` ran on the MI300X.
- Integrity: `git -C projects/physicsnemo/src status --porcelain` clean after the runs (generated files deleted, `bunny.pt` restored).

### For the porter (next round)

1. Fix the union-find race (atomic splitting store, above), and decide whether to include the one-line `wp.init()` ordering fix in `connected_components`. Record the CUDA-side scope (shared code or HIP-gated).
2. The same multi-XCD hazard can apply to any physicsnemo Warp or Triton kernel where threads race plain stores to one location; `atomic_cas` appears only in `_union_find_warp.py`, but a reviewer should look for racing plain stores (`parent[x] = ...`-style pointer jumping) in the other Warp kernels.
3. The gfx950 host (also multi-XCD) would show the same; gfx1100 (one L2) is not expected to.

### Questions for jeff

1. **ROCm report on racing plain stores across XCDs?** The pure-HIP reproducer shows a later kernel reading a different value than D2H after `hipDeviceSynchronize`. It involves a data race, which HIP's memory model leaves undefined, so ROCm may call it expected; CUDA hardware hides it. Recommendation: no bug report; fix physicsnemo, and record the lesson below. If you want AMD's view, ask the compiler/runtime team informally first, with `uf.hip`.
2. **Upstream physicsnemo:** the union-find data race (and the `wp.init()` ordering bug) are upstream's. Recommendation: carry the fix on the fork. Whether to tell NVIDIA is the same question as the other upstream items (sharded knn), and stays yours.

## Lesson for cuda-to-rocm: racing plain stores leave MI300X L2s inconsistent across kernels

For faults-memory-streams.md, next to "A last block reduces kernel needs __threadfence()". Lock-free GPU algorithms often let threads race plain (non-atomic) stores to the same word, when every value written is "safe" (pointer jumping or path splitting in a concurrent union-find, label propagation). On a GPU with one L2 the last store wins and every later kernel reads it. MI300X (gfx942) has an L2 per XCD: two XCDs that store different values to the same word each keep their own copy, and **a later kernel, launched after a full device synchronize, can still read the stale one**, while a D2H copy reads the other. Kernel boundaries do not reconcile this for racing non-atomic stores. It takes two writers: a word with one plain writer and many racing plain readers was never stale in a later kernel (0 of 800 reps, against 22 of 800 with a second writer), so a search for this fault looks for store/store races only. Symptoms: right results on the first call in a process, wrong ones after allocations are reused; GPU gathers of the output disagree with host gathers of the same buffer; `AMD_SERIALIZE_KERNEL` changes nothing. Fix: make the racing stores atomic (relaxed, agent scope: `__hip_atomic_store`, `atomicExch`, Warp `wp.atomic_exch`), or put a `__threadfence()` before the kernel ends. Both are correct on CUDA too. Pure-HIP check: run the kernel, `hipDeviceSynchronize`, copy the array with a trivial kernel, and compare that copy with a `hipMemcpy` D2H of the array. (physicsnemo union-find: 2 of 20 calls right before the fix, 20 of 20 after.)

## Porter round 4 (2026-12-22, linux-gfx942, MI300X, fleet job mi300b-20261221-212823)

Requested by Jeff Daily: fix the port's one failure from "Validation 2026-12-22" (the Warp union-find on MI300X) as new commits on `1e3ac3c3`, plus the `wp.init()` ordering bug in the same function. Lock taken with `set-state physicsnemo linux-gfx942 porting`. Dispatcher pin `HIP_VISIBLE_DEVICES=5` (one MI300X), kept. Every GPU run under `ulimit -c 0` and a `timeout`, `$FLEET_VENV/bin` first on PATH, `PYTHONPATH` unset (set only to `agent_space/r4/plug` for the shuffle plugin), `OPENBLAS_NUM_THREADS=8`.

**Stopped at `ported` with head `c099eeda` (two new commits on `1e3ac3c3`), lock released.** The fix is one store made atomic; the validator's input goes from 3 to 4 of 20 correct to 20 of 20.

### Environment

- The validator's (job 184440) venv (with `cpuref` and `docvenv`), Warp/Triton/Inductor/XDG caches and the Warp release download were copied with `cp -al`. Every cache entry that named job 184440 was deleted (they regenerate), every `__pycache__` `.pyc` naming it deleted, and the 391 remaining venv files naming it were rewritten into new files and moved over the links (`copystat`, `os.replace`; none edited in place). 120 of them were binaries (CuPy and TransformerEngine extensions carry the SDK path in their `RUNPATH`); no `patchelf` on the host, so those got a same-length rewrite, `fleet/jobs/` + five extra `/` + this job's (shorter) name, which the loader resolves as the same directory. Afterwards `grep -rlaF` over venv, cache and the download names no other job (2504 hits, all this job), and no symlink points into another job. `venv-base-links` is identical to the validator's. The fork checkout is a fresh `git clone` at `1e3ac3c3`, `protect-fork` run, local `main` = `origin/main` = `c3410844` (needed by `jargon.py`).
- `torch 2.13.0+rocm10.2.0`, `warp-lang 1.17.0+rocm10.2.amd0`, `device_count()` 1, "AMD Instinct MI300X". `utils/timeit.sh` still needs `MOAT_PYTHON=/opt/python-3.11-venv/bin/python3`.

### Reproduced first

- `connected_components` on CUDA in a fresh process: `AttributeError: 'NoneType' object has no attribute 'cuda_devices'` (from `FunctionSpec.warp_launch_context` -> `wp.stream_from_torch` before `wp.init()`).
- The validator's test body (`uf_testbody.py`, 2**20 random pairs on 2**18 elements, Warp result vs the torch loop), 20 calls in one process with an early `wp.init()`: **4 of 20 right** (first call right, later mostly wrong). Its diagnostic (`uf_fixcheck.py`): upstream kernel **3 of 20**, atomic split store **20 of 20**.
- The validator's `uf.hip` / `uf2.hip` (`hipcc --offload-arch=gfx942 -O3`): kernel copy vs D2H differ in **10 of 10** reps with plain splits; `-DATOMIC_STORE` (`__hip_atomic_store`, relaxed, agent scope): **0 of 10**.

### HIP reproducer extended (`uf3.hip`, covers the whole pattern)

Both physicsnemo kernels in plain HIP (union with 64-bit `atomicCAS` hooks and path splitting; root kernel with conditional `parent[a] = r` stores and `atomicMin` on `least`), then a GPU gather `least[parent]`. After each kernel and `hipDeviceSynchronize`, a copy kernel's view of `parent` is compared with a `hipMemcpy` D2H, and the final labels with a sequential union-find on the host. `-DSPLIT_EXCH` makes the split an `atomicExch` (exactly what Warp 1.17 emits for `wp.atomic_exch` on int64: `builtin.h` `atomicExch((unsigned long long*)...)` under `__HIP_DEVICE_COMPILE__`); `-DROOT_EXCH` does the same for the root kernel's stores. 30 reps per cell, `reps n m` as log2 sizes:

| split / root store | n=2**18 m=2**20 (the test) | n=2**12 m=2**20 | n=2**20 m=2**20 | n=2**16 m=2**22 |
|---|---|---|---|---|
| plain / plain | union 30, roots 27, **labels wrong 27** | 0, 0, 0 | 29, 0, 1 | 0, 0, 0 |
| atomicExch / plain | **0, 0, 0** | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| atomicExch / atomicExch | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |

(cells: reps where the copy kernel and D2H differ after the union, after the roots, and reps with wrong labels.) So the split store alone is necessary and sufficient here; the root kernel's racing stores all write the same value (the element's root, fixed in that kernel) and need no atomic. Source of `uf3.hip` (`agent_space` is not kept):

```cpp
// physicsnemo's two union-find kernels in plain HIP; see notes for the flags. usage: uf3 <reps> <log2 n> <log2 m>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)
__device__ uint64_t rank_of(int64_t x) {
  uint64_t z = (uint64_t)x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__device__ void store(int64_t* a, int64_t v, bool exch) {
  if (exch) atomicExch((unsigned long long*)a, (unsigned long long)v); else *a = v;
}
__device__ int64_t find_split(int64_t* parent, int64_t x) {
  int64_t p = parent[x], g = parent[p];
  while (g != p) {
#ifdef SPLIT_EXCH
    store(&parent[x], g, true);
#else
    store(&parent[x], g, false);
#endif
    x = p; p = g; g = parent[p];
  }
  return p;
}
__device__ int64_t find(const int64_t* parent, int64_t x) {
  int64_t p = parent[x];
  while (p != x) { x = p; p = parent[x]; }
  return x;
}
__global__ void init(int64_t* a, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) a[i] = i;
}
__global__ void unite(const int64_t* pairs, int64_t m, int64_t* parent) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= m) return;
  int64_t a = find_split(parent, pairs[2 * i]), b = find_split(parent, pairs[2 * i + 1]);
  while (a != b) {
    int64_t lo = a, hi = b;
    if (rank_of(a) > rank_of(b)) { lo = b; hi = a; }
    int64_t seen = (int64_t)atomicCAS((unsigned long long*)&parent[lo], (unsigned long long)lo, (unsigned long long)hi);
    if (seen == lo) break;
    a = find_split(parent, seen); b = find_split(parent, hi);
  }
}
__global__ void roots(const int64_t* pairs, int64_t m, int64_t* parent, int64_t* least) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= m) return;
  int64_t a = pairs[2 * i], b = pairs[2 * i + 1];
  int64_t r = find(parent, a);
#ifdef ROOT_EXCH
  const bool exch = true;
#else
  const bool exch = false;
#endif
  if (parent[a] != r) store(&parent[a], r, exch);
  if (parent[b] != r) store(&parent[b], r, exch);
  int64_t e = a < b ? a : b;
  if (e < least[r]) atomicMin((long long*)&least[r], (long long)e);
}
__global__ void copy(const int64_t* src, int64_t* dst, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}
__global__ void gather(const int64_t* least, const int64_t* parent, int64_t* dst, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = least[parent[i]];
}
static int64_t hfind(std::vector<int64_t>& p, int64_t x) {
  while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
  return x;
}
int main(int argc, char** argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 10;
  const int64_t n = 1ll << (argc > 2 ? atoi(argv[2]) : 18), m = 1ll << (argc > 3 ? atoi(argv[3]) : 20);
  std::mt19937_64 rng(0); std::vector<int64_t> hp(2 * m);
  for (auto& v : hp) v = rng() % n;
  std::vector<int64_t> hpar(n), ref(n);
  for (int64_t i = 0; i < n; i++) hpar[i] = i;
  for (int64_t i = 0; i < m; i++) {
    int64_t a = hfind(hpar, hp[2 * i]), b = hfind(hpar, hp[2 * i + 1]);
    if (a != b) hpar[std::max(a, b)] = std::min(a, b);
  }
  for (int64_t i = 0; i < n; i++) ref[i] = hfind(hpar, i);
  int64_t *pairs, *parent, *least, *out;
  CK(hipMalloc(&pairs, 2 * m * 8)); CK(hipMalloc(&parent, n * 8)); CK(hipMalloc(&least, n * 8)); CK(hipMalloc(&out, n * 8));
  CK(hipMemcpy(pairs, hp.data(), 2 * m * 8, hipMemcpyHostToDevice));
  std::vector<int64_t> viaKernel(n), viaDma(n);
  int bad_union = 0, bad_root = 0, bad_labels = 0;
  const int B = 256;
  for (int r = 0; r < reps; r++) {
    init<<<(n + B - 1) / B, B>>>(parent, n); init<<<(n + B - 1) / B, B>>>(least, n);
    unite<<<(m + B - 1) / B, B>>>(pairs, m, parent); CK(hipDeviceSynchronize());
    copy<<<(n + B - 1) / B, B>>>(parent, out, n); CK(hipDeviceSynchronize());
    CK(hipMemcpy(viaKernel.data(), out, n * 8, hipMemcpyDeviceToHost)); CK(hipMemcpy(viaDma.data(), parent, n * 8, hipMemcpyDeviceToHost));
    int d1 = 0; for (int64_t i = 0; i < n; i++) d1 += viaKernel[i] != viaDma[i];
    roots<<<(m + B - 1) / B, B>>>(pairs, m, parent, least); CK(hipDeviceSynchronize());
    copy<<<(n + B - 1) / B, B>>>(parent, out, n); CK(hipDeviceSynchronize());
    CK(hipMemcpy(viaKernel.data(), out, n * 8, hipMemcpyDeviceToHost)); CK(hipMemcpy(viaDma.data(), parent, n * 8, hipMemcpyDeviceToHost));
    int d2 = 0; for (int64_t i = 0; i < n; i++) d2 += viaKernel[i] != viaDma[i];
    gather<<<(n + B - 1) / B, B>>>(least, parent, out, n); CK(hipDeviceSynchronize());
    CK(hipMemcpy(viaKernel.data(), out, n * 8, hipMemcpyDeviceToHost));
    int d3 = 0; for (int64_t i = 0; i < n; i++) d3 += viaKernel[i] != ref[i];
    bad_union += d1 != 0; bad_root += d2 != 0; bad_labels += d3 != 0;
  }
  printf("reps with a difference: after union %d, after roots %d, wrong labels %d, of %d\n", bad_union, bad_root, bad_labels, reps);
  return 0;
}
```

Build and run: `hipcc --offload-arch=gfx942 -O3 [-DSPLIT_EXCH [-DROOT_EXCH]] uf3.hip -o uf3 && ./uf3 30 18 20`.

### Commits (`1e3ac3c3..c099eeda`, pushed)

- `0ace1970` Initialize Warp before taking the launch stream in connected_components: `wp.init()` moved from inside `warp_stream_scope` to before `FunctionSpec.warp_launch_context(parent)`. Before: the `AttributeError` above from a fresh process; after: `tensor([0, 0, 2, 2, 4], device='cuda:0')` for pairs `[[0, 1], [2, 3]]` on 5 elements. At this commit the upstream (single-call) contended test passes on its own, which is why the next commit strengthens it.
- `c099eeda` Make the union-find's path-splitting store atomic: `_find_splitting`'s `parent[x] = g` becomes `wp.atomic_exch(parent, x, g)`; the root kernel is unchanged. The module docstring gains two sentences (why the split is atomic, naming MI300X; and that the root kernel's racing writers write the same root; no "AMD", which the commit gate would read as ROCm-specific). `test_contended_pairs_on_cuda_match_the_torch_loop` now labels its input 5 times in a row and checks each. Shared code, no `[ROCm]` prefix: the race is a data race under any memory model, and the fix is correct on CUDA (atomic exchange of a valid pointer). On CPU Warp's `atomic_exch` is a plain read and write, and the CPU path is unchanged.
- Both: titles 71 and 49 characters, "Authored with Claude.", Test Plan with literal commands, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, no `Co-Authored-By`; `prose.py` clean on both bodies, ASCII only; `ruff check` and `ruff format --check` (0.17.8) clean; `moatlib.py audit-commits physicsnemo`: "OK: fork commit messages conform". `jargon.py --port physicsnemo`: clean, and confirmed to scan: a throwaway branch with a planted commit was reported by `-C src --commits main..jargon-plant` (rc 1) and `--diff` (rc 1); `--commits main..moat-port` and `--diff main..moat-port` (20 commits) clean; the branch was deleted. Pushed plainly: `1e3ac3c3..c099eeda moat-port -> moat-port`; `ls-remote` shows `c099eeda73874c0e8954093fe6706aa64793c1ac`.

### Evidence at `c099eeda` (MI300X)

- Validator's test input, no early `wp.init()`: **20 of 20** right in one process (20 calls), and **20 of 20** fresh processes right (one call each). Before: 3 to 4 of 20 in one process.
- The strengthened test run on its own (`pytest test/mesh/utilities/test_duplicate_detection.py::test_contended_pairs_on_cuda_match_the_torch_loop`): with the split store put back to plain (init fix kept), **failed in 10 of 10** fresh processes; with the fix, **passed in 20 of 20**. The upstream single-call version passed 10 of 10 alone with the race present, so it could not catch it.
- Callers' tests, serially in a shuffled order (a `-p shuffle` plugin that shuffles the collected items with `SHUFFLE_SEED`; seeds 1, 2, 3), `test/mesh/utilities/test_duplicate_detection.py test/mesh/boundaries test/mesh/repair test/mesh/generate test/mesh/misc/test_hidden_syncs.py` and the ISLA files that weld meshes (`test_isla_geometry_fast/_thin/_band.py`, `test_isla_condition_quadrature.py`, `test_isla_conditions.py`, `test_isla_nd.py`): **1029 passed, 23 skipped, 0 failed** for each seed (1052 tests). The CPU torch venv (`cpuref`, PyPI `torch 2.13.0+cpu`, upstream `warp-lang 1.17.0`, CPU path of `atomic_exch`): `test_duplicate_detection.py test/mesh/repair test/mesh/boundaries -n 8`: **315 passed, 185 skipped**.
- `test/mesh` (`-n 8 --dist load`, shuffled, seeds 1 to 3): **8203 passed, 52 skipped, 0 failed** each time (validator: 8204 passed, 1 failed, the union-find).
- `test/experimental/models/isla` (`-n 8 --dist load`, shuffled, seeds 1 to 3): 1585/1583/1585 passed, 497 skipped, 1 xfailed, 17/19/17 failed. Every failure is a recorded class: 13 `test_isla_goldens` (TheRock CPU BLAS, deferral `therock-torch-213-openblas-cpu-defects`), 2 `test_tree_read_cuda_matches_cpu_float64` (PyTorch float64 softmax, pytorch#208337), 1 `test_isla_smooth_direction[fp32]` (the open numerics case), and 1 to 3 stream-timing tests under xdist (`second_stream ...marks_what_its_work_reads_as_in_use[cuda-not_marked]`, `...waits_for_its_own_kernels_alone[cuda]`, `query_shared ...caller_s_stream_is_behind[cuda-not_recorded]`). `test_isla_second_stream.py test_isla_query_shared.py` serially, 3 times: **56 passed, 1 skipped, 0 failed** each.
- `test/models/globe` (Barnes-Hut through `ClusterTree`, shuffled, seeds 1 to 3): **339 passed, 0 failed** each.
- Cost on MI300X (`uf_time.py`, 20 calls after warm-up, both kernels launched as the module does, plain and atomic alternated twice): n=2**18, m=2**20: plain 1.84/2.00 ms, atomic 1.97/1.95 ms; n=2**22, m=2**24: plain 5.10/5.08 ms, atomic 5.24/5.16 ms (within noise to about 3% for these two shapes; the round 4 review timed more: about 23% on a mesh-shaped input, up to 1.8 times on small dense ones, at most about 1.1 ms a call).
- `git -C projects/physicsnemo/src status --porcelain`: clean.

### Other Warp kernels: the same racing-store pattern (sweep)

A read-only sweep of all 69 files with `@wp.kernel` or `@triton.jit` in `physicsnemo/` found **no other kernel where two threads plain-store different values to one element in one launch**. What it found, checked:
- `mesh/spatial/_lbvh_warp.py` `_node_boxes_kernel` (bottom-up boxes in one launch: a child's thread writes its box, `_fence()`, `atomic_add(arrivals)`; the second arrival reads the sibling's box). Single writer per box, but it relies on `_fence()`, a native snippet `#if defined(__CUDA_ARCH__) __threadfence(); #endif`. The sweep claimed this compiles out on ROCm; **it does not**: a probe kernel (`func_native` returning whether `__CUDA_ARCH__` / `__HIP_DEVICE_COMPILE__` is defined) reads 1 and 1 on the MI300X (0 and 0 on CPU), so Warp defines `__CUDA_ARCH__` for AMD kernels (as round 1 found for `_warp_count`). Stress (`lbvh_stress.py`): `node_boxes` vs the torch `_node_boxes`, 20 calls each in one process, n = 2**16 and 2**20 random points, morton and midpoint topologies, leaf sizes 1 and 8: **equal in every bit 160 of 160**.
- Same-value racing stores (harmless, as the root kernel): `_point_walk_warp.py:170` and `isla/_tree_intrinsic.py:1139` (`overflow[0] = 1`), `mesh/sampling/_poisson_disk/_warp_impl/_kernels.py:391-392` (`deleted[i] = 1`, `weights[i] = -inf`; the index is in fact never repeated, see the round 4 review), Triton `isla/_geometry_fast.py:163` (one reduced value per program). Covered by `test/mesh` (3 shuffled passes above) and the ISLA runs.
- Unclear, low risk: Triton `isla/_fused_read.py:615` `_nm_cells_kernel` (`gx[cell]` scatter, race-free if `forest.cells` has no duplicate, as the torch reference assumes), and two-pass CSR fills in `nn/functional/neighbors/radius_search/kernels.py:124-129` and `models/figconvnet/warp_neighbor_search.py:78` (disjoint if pass 2 finds what pass 1 counted; deterministic hash-grid queries). Not stressed here; checked in the round 4 review, no duplicate found.
- Cross-launch reads of single-writer stores (bottom-up level kernels in `isla/_geometry.py`, `_fused_read.py`, `_lbvh_warp._node_fill_kernel`) behave like any kernel-to-kernel dependency and need nothing.

### The wider `wp.init()` ordering bug (upstream, not fixed here)

`warp_launch_context` before `wp.init()` is upstream's common pattern, not only `connected_components`: in a fresh process `mesh.spatial._lbvh_warp.node_boxes` and the public `ClusterTree.from_points(torch.rand(1000, 3, device="cuda"), leaf_size=8)` raise the same `AttributeError`. 31 files call `warp_launch_context` without a module-level `wp.init()` (`grep -c "^wp.init()"` is 0): `domain_parallel/shard_utils/point_cloud_ops.py`, `experimental/nn/shell_contact/_bvh_warp.py`, `_narrow_phase_warp.py`, `experimental/nn/symmetry/fused_norm_kernels.py`, `experimental/models/isla/_geometry.py`, `_second_stream.py`, `_tree_intrinsic.py`, `mesh/generate/marching_cubes.py`, `mesh/spatial/_point_walk_warp.py`, `mesh/spatial/_lbvh_warp.py`, `mesh/deformation/_kernels/_warp_impl/energy_op.py`, `mesh/transformations/deform/_kernels/_warp_impl/ffd_op.py`, `rbf_op.py`, `nn/functional/geometry/sdf.py`, the 4 `grid_to_point`/`point_to_grid` interpolation launchers, the 8 `nn/functional/rendering/*/_warp_impl.py`, the 4 `uniform_grid_{curl,divergence,laplacian,gradient}` ops, and `mesh/utilities/_union_find_warp.py` (fixed). Some of them may be reached only after something initialized Warp; only `connected_components`, `node_boxes` and `ClusterTree.from_points` were run. The test suite hides it because an earlier import initializes Warp. The failing step is Warp's runtime lookup in `stream_from_torch` (`runtime` is `None` before `wp.init()`), which has no ROCm branch, so CUDA should fail the same way; not run on NVIDIA (no host reachable). Deferral `physicsnemo-warp-launch-before-init` (question 1 below).

### What the review must check

1. `0ace1970`: `wp.init()` runs before `warp_launch_context`, outside the stream scope; nothing else moved. Rerun the fresh-process call above.
2. `c099eeda`: the only kernel change is the split store; `_root_kernel` and `_find` are byte-identical to base. `wp.atomic_exch` on an `int64` array lowers to `atomicExch` on `unsigned long long` on HIP and CUDA (Warp 1.17 `native/builtin.h`, the `int64` specialization) and to a plain store on CPU. The docstring's claims (why the split is atomic; the root kernel's writers write the same root) match the code, and the correctness argument (each pointer, once changed, leads to an element of higher rank) still holds: an exchange writes the same value as the store did.
3. The strengthened test: 5 calls in a row, each compared with the torch loop. Confirm it fails on MI300X with the plain store (10 of 10 here) and passes with the fix, and that the extra four calls cost little (about 2 ms each on MI300X).
4. Whether leaving the root kernel's stores plain is right (measured: 0 bad reps over 120 with plain root stores after an atomic split; see the `uf3.hip` table). If the reviewer prefers no racing plain store at all, two more `wp.atomic_exch` in `_root_kernel` were measured equally correct.
5. The sweep above: any other racing plain store the reviewer finds, especially the two "unclear" items, which were not stressed.
6. Shared-code scope: no `torch.version.hip` gate, because the race is a defect on every GPU and the fix costs at most about 1.1 ms a call on MI300X (table in the round 4 review). Not run on NVIDIA (no NVIDIA host reachable from this job); physicsnemo has no compiled code, so there is no nvcc compile.
7. Squash list: these two commits stand on their own (fixes to upstream code, not folds of earlier port commits). The earlier squash notes are unchanged.

### For the validator (next round)

Revalidate gfx942 at `c099eeda`: the round's change touches only `_union_find_warp.py` and one test, so the full-suite classes recorded in "Validation 2026-12-22" are expected, minus the union-find failure. Run `test/mesh/utilities/test_duplicate_detection.py` on its own several times (it now repeats the Warp call), and `test/mesh` in more than one order. The gfx950 host (also several XCDs) should see the same fix hold; gfx1100 was never expected to fail.

### Questions for jeff

1. **The wider `wp.init()` ordering bug** (above; deferral `physicsnemo-warp-launch-before-init`). Public calls such as `ClusterTree.from_points` on a GPU fail in a fresh process (measured on MI300X; the code path has no ROCm branch). Recommendation: rule it `now` for a small follow-up commit on the fork that calls `wp.init()` at the top of `FunctionSpec.warp_launch_context` (one line covers all 31 files; `wp.init()` returns at once after the first call), with a fresh-process test; it is upstream's bug, so whether to tell NVIDIA stays with the other upstream items.
2. **Telling NVIDIA about the union-find race.** Recommendation: as the validator suggested, carry the fix on the fork and decide upstream reporting together with the sharded-knn regression and the `wp.init()` ordering bug; nothing was drafted.

## Review 2026-12-22, round 4 delta (linux-gfx942, reviewer, fleet job mi300b-20261221-225649)

Requested by Jeff Daily: review `1e3ac3c3..c099eeda` (porter round 4, `0ace1970` and `c099eeda`) with the pr-review skill, running code. The work lock was held by the first dispatch of this same review (fleet job 222341, 06:26Z; confirmed by recomputing its holder id), which ended when this host's container was recreated at 06:55Z, so it was taken over as a resume. One MI300X (`HIP_VISIBLE_DEVICES=5`), `ulimit -c 0`, `timeout` around every GPU run. Nothing was pushed to the fork.

### Port Review: physicsnemo (moat-port, delta 1e3ac3c3..c099eeda)

Makes the union-find's racing path-splitting store atomic and initializes Warp before `connected_components` takes the launch stream. **Approve**: no blocking problem. Two wording findings in a pushed commit message go on the squash list. A child agent fact-checked every finding and tried to refute the "no other racing store" claim; it refuted nothing.

#### Commit Hygiene (squash list, does not block)

1. `c099eeda` body, last sentence: "The mesh and ISLA test directories pass as before in shuffled orders." ISLA does not pass: 17 to 19 tests failed in each of the porter's orders, all in classes that failed before the change. Replace with: "test/mesh passes in three shuffled orders. The ISLA directory has the same failures as before this change."
2. `c099eeda` body: "Split with `wp.atomic_exch`, which removes the race". It removes the store/store race; the finds still read `parent` with plain loads while other threads write it. Replace with: "which makes the competing stores atomic". ("On CPU ... is a plain store" is a plain read and write; same line.)

#### Records corrected in place (records-only)

- Validation 2026-12-22, callers of the union-find: the list missed `mesh/remeshing/_remeshing.py`, `mesh/repair/nonmanifold_edges.py` (4 sites), `mesh/repair/orientation.py` and `mesh/utilities/_topology.py`.
- Round 4, cost: "within noise to about 3%" held only for the two shapes timed (table below).
- Round 4, sweep: `_mark_wse_deleted_batch`'s index is never repeated (`topk` indices are distinct, and deleted ones are skipped), and the "unclear" items are now checked.
- The lesson on racing plain stores: states that it takes two writers.

### Evidence (checks that found no problem)

Environment, built fresh in the job directory: `rocm[libraries,devel,device-gfx942]==10.2.0`, `torch[device-gfx942]==2.13.0+rocm10.2.0`, `torchvision==0.28.0+rocm10.2.0`, Warp `1.17.0+rocm10.2.amd0` (released wheel, sha256 checked), physicsnemo editable with `[mesh-extras,model-extras,datapipes-extras,uq-extras,sym]` and the dev group. The optional backends (CuPy, apex, TransformerEngine, PyG, hipMM, hipRAFT, earth2grid) and the CPU-only torch venv were not built: the delta's tests do not need them, and `test/mesh` has the same pass and skip counts as the porter's full environment.

- **Validator's input (2**20 random pairs, 2**18 elements), labels against scipy:**

  | tree | 20 calls in one process | 20 fresh processes, one call each |
  |---|---|---|
  | `1e3ac3c3` (needs an early `wp.init()`) | 4 right | 20 right |
  | `0ace1970` (init fix, plain store) | 1 right | 19 right |
  | `c099eeda` | **20 right** | **20 right** |

  Without an early `wp.init()`, `1e3ac3c3` raises the recorded `AttributeError`; `c099eeda` returns `tensor([0, 0, 2, 2, 4], device='cuda:0')` for the commit's one-line example.
- **Strengthened test alone, fresh processes:** plain store (`0ace1970` with the new test file) failed 10 of 10; `c099eeda` passed 20 of 20.
- **Algorithm unchanged:** random graphs (0.3 to 4 pairs per element), chains, sorted chains, stars, and duplicate and self pairs, 2 to 2**20 elements, against scipy: 56 of 56 right on CPU, 168 of 168 on the GPU. By reading: the exchange writes the same value to the same non-root element and its return value is unused; a hook's compare-and-swap succeeds only on a root, so a split cannot undo a hook. The kernel ISA has 4 `global_atomic_swap_x2` where the plain build has plain stores.
- **`uf3.hip` from the notes, 30 reps:** plain: wrong labels 27 (n=2**18, m=2**20) and 2 (n=2**20, m=2**20); atomic split, with plain or atomic root stores: 0 differences of any kind. Leaving the root kernel's same-value stores plain is right.
- **Cost, MI300X, median ms of 100 calls, 3 alternating repeats (range):**

  | input (elements / pairs) | plain | atomic |
  |---|---|---|
  | random 2**12 / 2**14 | 0.26 to 0.27 | 0.26 to 0.28 |
  | random 2**12 / 2**17 | 0.43 to 0.45 | 0.46 to 0.49 |
  | random 2**12 / 2**20 | 1.29 to 1.33 | 2.35 to 2.41 |
  | random 2**14 / 2**20 | 2.22 to 2.28 | 2.93 to 3.07 |
  | random 2**16 / 2**20 | 1.51 to 1.62 | 1.90 to 2.28 |
  | random 2**18 / 2**20 | 1.61 to 1.78 | 1.74 to 1.88 |
  | random 2**20 / 2**20 | 1.66 to 1.68 | 1.79 to 1.82 |
  | random 2**20 / 2**22 | 3.33 to 3.36 | 3.29 to 3.43 |
  | face adjacency of a triangle grid, 980000 / 1468600 | 1.12 to 1.13 | 1.37 to 1.39 |

  So up to 1.8 times on small dense inputs and about 23% on a mesh-shaped one, never more than about 1.1 ms a call. Accepted for a correctness fix; no commit makes a cost claim.
- **Sweep, repeated independently:** an AST pass over every `wp.kernel`/`wp.func` (434 functions, 643 array stores) listed the 214 stores whose index is not purely the thread id; those and the Triton stores with data-dependent indices were read with their callers, by the reviewer and separately by the child agent. No other kernel plain-stores different values to one element in one launch.
  - `_nm_cells_kernel`: `forest.cells` is a permutation by construction (`_tree_intrinsic._scatter`), and at run time in 20 of 20 forests (1 to 200000 cells, 1 or 3 groups, with and without repeated points).
  - Two-pass CSR fills: `radius_search` and the figconvnet search gave the brute-force counts with no duplicate pair, 20 of 20 calls each (84851 pairs). `_write_wse_csr` and `_bvh_warp._fill` have the same structure (same query and predicate in both passes); read, not stressed.
  - **Store/read races, which round 4's sweep did not consider** (Poisson-disk reads `candidate_alive[neighbor]` while its owner writes it): a plain-HIP probe in which every thread reads 32 random words around its one plain write, then a copy kernel compared with a D2H copy. One writer per word: 0 of 800 reps stale (n = 2**10 to 2**22, 200 each). A second writer per word: 22 of 800 stale, so the probe can see the fault. Only words with two writers are at risk.
- **LBVH `__threadfence()` claim is right:** the compiled `_node_boxes_kernel` has `buffer_wbl2 sc1` and `buffer_inv sc1` before the arrival `global_atomic_add`, so the snippet is not compiled out. The fence matters: the same protocol in plain HIP without it is wrong in 79 of 80 reps, with it 0 of 1580. `node_boxes` against the torch boxes: 960 of 960 equal (2**12, 2**16, 2**18, 2**20 points, both topologies, leaf sizes 1 and 8). There is no fence between the atomic and the reads of the sibling's box, which is formally an acquire gap; it was not seen to fail, including 400 reps with a random delay of up to 20000 clock ticks between the fence and the atomic. That is not a proof; the kernel is upstream's and not part of this delta.
- **`test/mesh`, `-n 8 --dist load`, shuffled:** seeds 11 and 13: 8203 passed, 52 skipped, 0 failed; seed 12: 8202 passed, 53 skipped, 0 failed (the extra skip is `test_cluster_tree.py:660`, "needs about 96 GiB of free device memory", with other suites on the same GPU).
- **Callers' tests, serial, shuffled (seeds 21, 22, 23):** `test_duplicate_detection.py`, `boundaries`, `repair`, `generate`, `remeshing`, `test_hidden_syncs.py`: 913 passed, 5 skipped, 0 failed each.
- **`test/experimental/models/isla`, `-n 8`, shuffled:** seed 31: 20 failed, 1582 passed; seed 32: 17 failed, 1585 passed. `1e3ac3c3` with seed 31: also 20 failed, 1582 passed, the same tests except one stream-timing test on each side. The classes are the recorded ones (13 goldens, 2 float64 softmax, 1 smooth direction, the rest stream timing under load); `test_isla_second_stream.py test_isla_query_shared.py` serially: 56 passed, 1 skipped, 3 of 3 times. `test/models/globe`: 339 passed.
- **Hygiene:** titles 49 and 71 characters, no `[ROCm]` prefix (shared code; right), `Signed-off-by` on both as upstream's CONTRIBUTING requires, no agent trailer; `jargon.py --port` clean, `audit-commits` OK, ASCII, `ruff check` clean, 0 commits behind the fork's `main`. The measured claims in both messages reproduced, except the two sentences above. No compiled code, so no nvcc compile; not run on NVIDIA.
- **Deferral `physicsnemo-warp-launch-before-init`:** reproduced with `ClusterTree.from_points` in a fresh process at `c099eeda`; the count of 31 files is right.

### Verdict

`review-passed` at `c099eeda73874c0e8954093fe6706aa64793c1ac`.

### Questions for jeff

1. **The wider `wp.init()` ordering bug** (deferral `physicsnemo-warp-launch-before-init`). In a fresh process, the public `ClusterTree.from_points` on a GPU tensor fails with `AttributeError: 'NoneType' object has no attribute 'cuda_devices'`, and 31 files share the call order. Recommendation: rule it `now`, as one shared commit calling `wp.init()` at the top of `FunctionSpec.warp_launch_context` plus a fresh-process test, and do it before the gfx942 revalidation, since it moves the head.
2. **Telling NVIDIA about the union-find race.** It is upstream's code. Recommendation: no separate report now; carry the fix on the fork and decide it together with the sharded-knn regression and the `wp.init()` ordering bug.

## Validation 2026-12-22 (linux-gfx1100)

Requested by Jeff Daily: the validator role on linux-gfx1100 (wave32, the remaining required gate) at `1e3ac3c3ed03fb5cf1ad1ab4a407e3a084dfffbe`. Fleet job rx7900-20261221-184445, two AMD Radeon PRO W7800 48GB (gfx1100, `get_device_capability()` (11, 0)), dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept; Ryzen Threadripper PRO 5975WX. Every GPU run under `ulimit -c 0` and a timeout, `$FLEET_VENV/bin` first on PATH, `PYTHONPATH` unset, `OPENBLAS_NUM_THREADS=8`, Warp/Triton/Inductor/CuPy caches in the job directory. No weights or datasets were downloaded (the examples' data is generated by their own scripts). The host was shared with other jobs that drove the load average to 50-95 on 64 threads for hours (an `import torch` took 3.5 minutes at the worst point), and the shared disk had 2.8 to 12 GB free during the builds.

**Verdict: validation-failed at `1e3ac3c3`.** The build and almost everything else pass and match gfx942, but on this two-GPU RDNA3 host physicsnemo's default domain-parallel halo transport hangs (torch symmetric memory never completes a signal between the two W7800s), which plan risk 9 says must fall back; and two ISLA fp16 GELU bitwise tests fail on gfx1100 only. Both need a porter decision (below). Nothing was pushed to the fork.

While this ran, gfx942's validation of `1e3ac3c3` failed on the Warp union-find race and porter round 4 moved the head to `c099eeda` (review-passed); this record describes `1e3ac3c3` only, and gfx1100 comes back as port-ready at the new head. Two cross-checks against gfx942's newer findings, at `1e3ac3c3`: `torch_sparse` spmm (deferral `torch-sparse-spmm-wave64-shuffle`) is exact on wave32 (identity and random 0/1 `SparseTensor @ dense` at n=64 and 256, max error 0), as its 32-lane kernel predicts; the Warp union-find race did not show here (every `test/mesh` test passed in the full run, 8204 passed, 0 failed).

### Environment (what was installed, and how)

- ROCm 10.2.0 SDK and Triton: hard links (`cp -al`, no disk) of `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_bootstrap` and `triton 3.9.0+git0a6e13e6.rocm10.2.0` with their dist-infos (`rocm 10.2.0`, `rocm-sdk-device-gfx1100 10.2.0`) from an earlier gfx1100 job's venv on this host; no text file in them named that job (`grep -rlI`), their `__pycache__` were dropped, the console scripts (`rocm-sdk`, `hipcc`, `amd-smi`, ...) were regenerated for this venv from the dist-infos' `entry_points.txt`, the image's 10.1 base-links `.pth` was removed from the job venv and the amdsmi `.pth` points at this venv's SDK. `rocm-sdk version` 10.2.0, HIP 7.17.26434.
- `torch==2.13.0+rocm10.2.0`, `amd-torch-device-gfx1100==2.13.0+rocm10.2.0`, `amd-torch-device-gfx110x==2.13.0+rocm10.2.0`, `torchvision==0.28.0+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` (`--no-deps`). `torch[device-gfx1100]` itself requires both device packages (its metadata), so the README's command is complete for gfx1100. `BLAS_INFO=open`.
- Warp: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (the released value), `--no-deps`; `wp.get_cuda_devices()` lists both GPUs.
- physicsnemo: fresh `git clone` of the fork, `moat-port` at `1e3ac3c3`, `protect-fork` run; `pip install -e ".[mesh-extras,model-extras,datapipes-extras,uq-extras,sym]" --group dev "tensorboard>=2.22" "protobuf>=6.33.6"` under a constraints file of the ROCm pins (torch, torchvision, triton, warp-lang, rocm, rocm-sdk-*, both device packages), all kept. numpy 2.4.6, pytest 9.2.0, physicsnemo-ops `dd1b00c82`.
- earth2grid: `PYTORCH_ROCM_ARCH=gfx1100 pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz`: `earth2grid-2025.11.1+torch213`; `import healpixpad_cuda` works from a neutral directory.
- Optional backends (each build tree deleted after its install):

| backend | how | result on gfx1100 |
|---|---|---|
| hipMM | `amd-hipmm==5.0.0` (+ `amd-libhipmm`, `amd-rocmds-logger`) from `https://pypi.amd.com/rocm-10.0.0/simple/`, plus `rocm-bindings-hip==10.0.0.0.1.2` and `hip-python-interop` from the same index | works: without the hip-python bindings `import rmm` fails with `No module named 'rocm'` (its `rmm.pylibrmm.stream` imports them; round 1 had them for hipRAFT); with them `DeviceBuffer`, `rmm.reinitialize(pool_allocator=True)` and physicsnemo's `RMM_AVAILABLE` True. |
| hipRAFT | not installed | no gfx1100 device code (round 1). |
| CuPy | `ROCm/cupy` `8783b15e1` (`release/14.2.0.amd0`), cloned `--local` from an existing ROCm/cupy clone on this host plus `submodule update --init --recursive --depth 1`; cython 3.2.9, fastrlock; `CUPY_INSTALL_USE_HIP=1 ROCM_HOME=$(rocm-sdk path --root) HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=16 pip install --no-cache-dir --no-build-isolation .` | `cupy 14.2.0`, `is_hip` True, `gfx1100`; sum, FFT, random and torch interop work. |
| PyG | `torch_geometric` (PyPI); `torch_scatter` rusty1s/pytorch_scatter `f514c10`; `torch_cluster==1.6.3` sdist; `torch_sparse` rusty1s/pytorch_sparse `ef897d8` with round 1's local `warp_mask_t` patch to `csrc/cuda/utils.cuh` (needs `--recurse-submodules` for `third_party/parallel-hashmap`, else `parallel_hashmap/phmap.h: No such file`); all `FORCE_CUDA=1 PYTORCH_ROCM_ARCH=gfx1100 --no-build-isolation` | scatter (also fp16 `scatter_max`), `knn_graph`, `SparseTensor` spmm correct on the GPU. |
| apex | `ROCm/apex` `3f0b5b1`, `APEX_BUILD_APEX_C=1 APEX_BUILD_AMP_C=1 APEX_BUILD_FUSED_ADAM=1 APEX_BUILD_FUSED_LAYER_NORM=1` | `apex 1.17.0a0`; FusedLayerNorm (max diff 2.4e-7) and FusedAdam work; no `apex.contrib.group_norm` (as on gfx942). |
| TransformerEngine | `ROCm/TransformerEngine` `v2.19_rocm`, submodules depth 1, `NVTE_FRAMEWORK=pytorch NVTE_ROCM_ARCH=gfx1100 NVTE_USE_ROCM=1 NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0`, `HIP_DEVICE_LIB_PATH=$ROOT/lib/llvm/amdgcn/bitcode`, `CMAKE_PREFIX_PATH=$ROOT` | builds (`transformer_engine 2.19.0+5035366fa`, 17 min); any `te.Linear` with a bias fails in backward (below). |
| DGL, DALI, NATTEN, nvFuser, TensorRT, cuML | not installed | gaps per the ruling. |

Compile-phase telemetry is in stats.jsonl (`timeit.sh physicsnemo compile`).

### Results

| run | gfx1100 at `1e3ac3c3` | gfx942 (round 2/3 at `d61a9f8a`/`1e3ac3c3`) |
|---|---|---|
| full `test/` (xdist, capture files ignored) | 27712 passed, 42 failed, 3835 skipped, 47 xfailed; 50 not run (see below) | 27767 passed, 43 failed, 3901 skipped, 47 xfailed |
| `test/optim/test_muon_distributed.py` serially | 46 passed, 32 skipped | in the full run |
| five capture files, `TORCH_BLAS_PREFER_HIPBLASLT=0` | 91 passed, 14 skipped | 91 passed, 14 skipped |
| five capture files, hipBLASLt, `--timeout=120 --timeout-method=thread` | the first backward under capture hangs after `Hip error: 'operation not permitted when stream is capturing'(900) at .../hipblaslt.cpp:414` | same |
| `--multigpu-dynamic` | 36 passed, 0 failed | 36 passed |
| `--multigpu-static`, defaults | hangs (below) | 1073 passed, 235 xfailed, 4 failed |
| `--multigpu-static`, `PHYSICSNEMO_HALO_BACKEND=funcol`, one Inductor cache per rank, symm-mem equivalence test deselected | 1071 passed, 235 xfailed, 4 failed (`test_knn_1dmesh`, upstream), 4 deselected | (same 4 failures) |
| `make doctest` | 432 passed, 32 skipped, 0 failed | 432 passed, 32 skipped |
| earth2grid-marked (`test_healpix.py`, `healda/`, `test_registry.py`) | 176 passed, 3 skipped (CPU parametrizations of `HEALPixPaddingv2`, by design) | 176 passed, 3 skipped |
| `examples/minimal` | 27 of 28 runs pass (below) | 26 of 27 |

Full run command, from the checkout, under `utils/timeit.sh physicsnemo test`, both GPUs visible:

    python -m pytest test/ --ignore-glob='*docs*' --ignore-glob='*examples*' --ignore=test/models/fno/test_fno.py --ignore=test/utils/test_capture.py --ignore=test/models/afno/test_afno.py --ignore=test/models/afno/test_modafno.py --ignore=test/models/mlp/test_fully_connected.py -n 8 --dist loadfile -p no:cacheprovider -rfEs --timeout=1800 -q --junitxml=full.xml

After 1:31 the last workers were crawling through `test_muon_distributed.py` (spawned CPU process groups under the host load); SIGINT to the controller wrote the junit XML and summary. Collected minus junit is exactly that file's 50 remaining tests, run serially above (6:11, nothing failed).

| test dir | pass | fail | skip | xfail |
|---|---|---|---|---|
| active_learning | 102 | 0 | 0 | 0 |
| core | 175 | 0 | 5 | 0 |
| datapipes | 1024 | 0 | 124 | 0 |
| diffusion | 7283 | 0 | 232 | 38 |
| distributed | 181 | 0 | 66 | 0 |
| domain_parallel | 51 | 0 | 2424 | 0 |
| experimental | 5603 | 33 | 537 | 1 |
| mesh | 8204 | 0 | 51 | 0 |
| metrics | 300 | 0 | 5 | 0 |
| models | 1541 | 8 | 135 | 8 |
| nn | 2014 | 1 | 144 | 0 |
| optim | 131 | 0 | 4 | 0 |
| sym | 15 | 0 | 0 | 0 |
| utils | 1088 | 0 | 107 | 0 |
| (other) | 1 | 0 | 1 | 0 |

The 42 failures, rerun serially (`--timeout=600 --timeout-method=thread`): 7 passed, 35 failed.
- Pass serially (xdist contention or the shared cwd): `checkpoint[cpu]` of healpix_recunet, healpix_unet, meshgraphkan and `swinrnn_checkpoint[cuda:0]` (4), `test_isla_second_stream` (2), `test_isla_query_shared` (1).
- Environment, TheRock torch 2.13 CPU BLAS (26): `test_isla_goldens` (13: "the input differs from the golden's (fixture drift ...)" on CPU-built fixtures), `test_wigner` float64 orthogonality (10), and three that passed on gfx942: deformer `test_processor_checkpoint_segments_match_plain_execution` (bitwise gradient `edge_encoder.0.weight`), strata `test_transformer_torch_compile_matches_eager`, xdeeponet `test_matches_golden[kitchen_sink_core_3d]` (1 of 3072 elements 1.29e-6 vs atol 1e-6). All three fail with the GPUs hidden in the ROCm venv and pass under PyPI `torch 2.13.0+cpu` (MKL) in a CPU reference venv (13 passed); goldens plus Wigner with GPUs hidden: ROCm wheel 10 failed / 505 passed, MKL 515 passed. This CPU differs from the gfx942 host's, which can select different OpenBLAS kernels. Deferral `therock-torch-213-openblas-cpu-defects`.
- Dependency, PyTorch ROCm float64 softmax (2): `test_tree_read_cuda_matches_cpu_float64[0.0|0.5]`; `softmax_min.py` on gfx1100: 4.1e-16 at 1024, 1.95e-6 at 1025, 2.50e-6 at 4096 (gfx942's numbers). pytorch#208337.
- Dependency, hipBLASLt BGRADB (5): flare, geotransolver and transolver `te_activation_checkpointing`, GraphCast `te_optims[pyg]`, and `test_flare_use_te_forward_backward[cuda:0]` (new here). On gfx1100 BGRADB has no algorithm for any shape: `te_tiny_repro.py` 168 of 336 fail, every `bias=True` case in fp32, fp16 and bf16, up to 64x64 (gfx942: 83, small dims only, never bf16); `bgradb.cpp` built `--offload-arch=gfx1100` against this venv's `libhipblaslt.so.1` with dims up to 1024: "bgradb with no algorithm: 300 of 300 shapes" while the default epilogue returns 8 for each. So on RDNA3 TransformerEngine's Linear backward with a bias does not work at all. Deferral `hipblaslt-bgradb-no-algorithm-small-dims` (the report draft in round 2 should add this gfx1100 result).
- **New, gfx1100 only (2): `test_fused_basis_gelu_tables_are_pytorchs_gelu_on_every_input[fp16]` and `test_fused_basis_kernels_read_pytorchs_gelu_on_every_input[fp16]`.** Both require ISLA's table (`gelu(x.float()).to(fp16)`, `_fused_basis._gelu_tables`) to equal PyTorch's native fp16 `gelu(x)` bitwise at all 65536 inputs. On gfx1100 the two PyTorch kernels themselves disagree by 1 ulp at 3 inputs (torch 2.13 and 2.15 alike; bf16 0 mismatches; `gelu16.py`): x=+0.00133895874 native 6.699562e-4, table 6.704330e-4; x=-0.00133895874 native -6.690025e-4, table -6.685257e-4; x=-1.485351562 native -0.1021118, table -0.1020508. Against float64 `0.5*x*(1+erf(x/sqrt(2)))` rounded to fp16, the table is the correctly rounded value at the first two and the native kernel at the third (the float32 path's -0.102081299 vs exact -0.102081321 crosses an fp16 rounding boundary). So the ISLA kernels read their tables correctly; it is PyTorch's two GELU kernels on gfx1100 that are not bit-identical, which the tests assume. Not a port defect in the kernels, but a failure on the gate: the porter's call (a ROCm-gated comparison against the float32 path, or a recorded gap).

### The static shard on two W7800

1. **Default halo transport hangs (port gap, plan risk 9).** With default settings the first (quiet) static run stalled for 18 minutes at 35% with both ranks at 100% CPU and no pytest-timeout dump; the verbose rerun with a fresh Inductor cache stalled at the same 35% point, in `test/domain_parallel/test_halo_scatter_compile.py::test_halo_scatter_correct_1d[cuda:0-aot_eager]`, and that reproduces in isolation (faulthandler on SIGABRT: both ranks at line 82, the first `torch.allclose` after the eager halo exchange). `select_halo_backend` picks the symmetric-memory transport because `_check_symm_mem_ipc`'s rendezvous succeeds (`torch.cuda.can_device_access_peer` is True both ways). With `PHYSICSNEMO_HALO_BACKEND=funcol` the file's correct_1d and scatter_add_1d cases pass (4) and only `test_halo_scatter_symm_mem_equivalence_1d`, which uses symmetric memory explicitly, hangs. Torch-only reproducer (`symm_sig.py` below, `torchrun --standalone --nproc-per-node 2`): `get_symm_mem_workspace` succeeds, the staged buffers fill, and then on torch 2.13.0+rocm10.2.0 `barrier(channel=0)` never returns (killed after 15 min) and in the signal variant both ranks queue `put_signal`/`wait_signal` and never finish the round trip (killed after 10 min). On torch 2.15.0+rocm10.2.0 (a scratch venv in the job directory, nothing from it in the gate): the rank that waited after its peer had signalled completes and pulls the peer's buffer, the rank that was already waiting never sees the peer's later signal (killed after 15 min). That points at a spinning wait that does not observe a later P2P write on gfx1100; gfx942 (MI300X) passes the same test. Deferral `torch-symm-mem-signal-hang-gfx1100` (not yet run on a ROCm nightly or gfx1201). What the port needs: a fallback that does not trust the rendezvous alone on such hosts, for example a bounded signal round trip in `_check_symm_mem_ipc`, or funcol by default on ROCm unless the transport is proven; the porter's or Jeff's choice. ShardTensor `sharded_conv`, `domain_parallel_reading` and the uq distributed examples ran with defaults on two GPUs and passed, so they do not reach this transport.
2. **Inductor cache served across ranks (library).** In the defaults run the static shard also died at `test_compile_ops.py::test_compile_sdpa_chunked_decode_sharded_q[cuda:0-bf16-prime-local-inductor]`: rank 1 (device `cuda:1`) raised `DistBackendError: Attempt to perform collective on tensor not on device passed to init_process_group` ("Tensor found on device cuda:0 but backend constrained to cuda:1") in `ShardTensor.backward` -> `redistribute` -> `all_reduce` during the compiled call, and rank 0 then waited in its matching `all_reduce` forever. Alone: passes with a fresh `TORCHINDUCTOR_CACHE_DIR` and with `TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0`; against that warm cache it fails 2 of 2 (now on rank 0). The run above used one cache directory per rank (a pytest plugin setting `TORCHINDUCTOR_CACHE_DIR` from `LOCAL_RANK`) and passed it. Deferral `torch-inductor-cache-cross-rank-device`; device-independent mechanism, so not a ROCm or port issue, but any CI that shares one cache between ranks can hit it.
3. `test_knn_1dmesh` x4: upstream's sharded-knn regression, as on gfx942 (deferral `physicsnemo-sharded-knn-unregistered-op`).

### Wave32 checks

- `_warp_count` vote (`bd439bf0`): `test_isla_geometry_{fast,band,degenerate,thin}`, `test_isla_interior_geometry`, `test_isla_goldens`' CUDA cases and `experimental/nn/symmetry` (Warp tile reductions), `-n 4 --dist loadfile`: 3021 passed, 116 skipped, 23 failed, the 23 being exactly the CPU-BLAS goldens and Wigner cases above. The wave32 ballot path builds and every geometry result passes.
- `_geo_kernel._blackwell()` reads True on gfx1100 (capability 11), so RDNA takes the compute-capability-10 tuning (`fwd_block(128)=1`, `bwd_block(128)=1`, one warp). Forcing the generic tuning with a pytest plugin (`_blackwell = lambda: False`): `test_isla_smooth_direction.py`, `test_isla_kernels.py`, `test_isla_kernel_refs.py` 98 passed, 81 skipped under both. Timing one fast-kernel training step of the smooth_direction model on a W7800 (10 steps after 3 warm-up, median): 2000 queries 110.1 ms (cc10 tuning) vs 129.2 ms (generic); 20000 queries 196.2 ms vs 225.2 ms. The tuning RDNA already takes fits and is 13 to 15% faster, so no gate on `torch.version.hip` is warranted.
- `smooth_direction[fp32]` margin, three fresh processes per tuning (`sd_probe.py`, the test body with the numbers printed): cc10 tuning, frame_assign d_fast 2.822e-6 vs bound 8.62e-6 (worst group ratio 0.47 to 0.48); generic, frame_assign 4.913e-6 vs bound 7.2e-6 to 8.1e-6 (ratio 0.60 to 0.68). d_ref on gfx1100 is 3.1e-6 to 3.8e-6 (gfx942: 0.75e-6 to 1.15e-6), so the bound is wide here and the test passed in every run; this does not settle the gfx942 question (still needs an NVIDIA comparison).
- `test_intrinsic_walk_is_the_box_walk_certified` with `ISLA_RUN_SLOW_TESTS=1`: 16 passed. 512x512 float32 matmul against float64: "highest" and "high" give identical results (max abs 9.26e-5, median rel 3.3e-7), against 9.0e-2 for a truncating TF32 emulation and 3.0e-2 for a rounding one: on RDNA3 "high" stays IEEE float32, as predicted, so `d61a9f8a`'s gate changes nothing here.

### examples/minimal (two GPUs; sharded and distributed examples with `torchrun --standalone --nproc-per-node 2`)

Passing (27): `neighbor_list/warp_neighbor_list.py`, `mesh/assets/make_bunny.py` (`bunny.pt` restored with `git checkout` afterwards), `generate_regular_data.py -n 4` (the README's `-n 100` at 128^3 would be about 6 GB; this host's disk was nearly full), `generate_variable_points_data.py -n 100 ... --min-points 50000 --max-points 100000 -b zarr`, `tutorial_4_hydra_config.py`, `tutorial_5_iterable_online_simulation.py`, `domain_parallel_reading.py`, uq `streaming_predictions`, `force_statistics`, `feature_scoring`, `geometry_scoring`, `weighted_mean`, `test_weighted_mean.py`, `distributed_moments`, `distributed_calibration`, ShardTensor 1 and 2 baseline and sharded, 3 `knn_brute_force_baseline`, `_sharded`, `_ring_sharded`, `reshape_subtract`, 4 `sharded_conv`, 5 `test_training_script.py`, 6 `benchmark_sharded_attention.py --seq_len 4096 --num_heads 16 --head_dim 64` on one and on two GPUs. Not passing (1): `guardrails/geometry_validation.py` (`FileNotFoundError: DrivAerML training directory not found`, a dataset). The datapipes README names `tutorial_04_hydra_config.py`; the file is `tutorial_4_hydra_config.py` (an upstream doc slip; ran under the real name).

### Content gates and CUDA

- `python3 utils/jargon.py --port physicsnemo`: clean (18 commits, `main..moat-port` with the clone's `main` at `c3410844`).
- Documentation: the README's "AMD GPUs (ROCm)" section is present and names gfx1100; `torch[device-gfx1100]` pulls `amd-torch-device-gfx110x` itself. Not re-run verbatim in a fresh venv here (the review did on gfx942).
- `cuda-not-validated`: physicsnemo has no compiled code (no nvcc build exists); every package change is HIP-gated or test-only, and no NVIDIA host was used.
- Integrity: `git -C projects/physicsnemo/src status --porcelain` clean at `1e3ac3c3` after removing run artifacts (`FullyConnected.mdlus`, `my_model.mdlus`, `model.onnx.data` from the doctest and capture runs, the ring-attention `results/`).

### What the porter must decide (validation-failed)

1. Halo transport on hosts where torch symmetric memory rendezvous works but signals do not (two W7800 here): make `_symm_mem_usable` fall back to funcol there (recommended: a bounded put/wait round trip in `_check_symm_mem_ipc`, or funcol on ROCm unless proven), ROCm-gated so CUDA keeps its selection; then rerun the static shard with defaults on two gfx1100. Upstream would likely accept a capability-probe fix as a shared robustness change.
2. The two fp16 GELU bitwise tests on gfx1100 (numbers above).
3. Record for Jeff: TransformerEngine is unusable for any biased Linear backward on RDNA3 because hipBLASLt has no BGRADB algorithm on gfx1100; the hipBLASLt report draft should include it.

### Reproducers (this validation)

`symm_sig.py` (run with `torchrun --standalone --nproc-per-node 2 symm_sig.py signal|barrier`):

```python
import os, sys, time, torch, torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
g = dist.group.WORLD.group_name
t0 = time.time()
def log(m): print(f"[rank{rank} {time.time()-t0:6.2f}s] {m}", flush=True)
log(f"{torch.cuda.get_device_properties(rank).gcnArchName} torch {torch.__version__}")
h = symm_mem.get_symm_mem_workspace(g, 1 << 20); log("workspace ok")
h.get_buffer(rank, (16,), torch.float32).fill_(rank + 1); torch.cuda.synchronize(); log("staged")
if sys.argv[1:] == ["barrier"]:
    h.barrier(channel=0); torch.cuda.synchronize(); log("barrier ok")
peer = 1 - rank
h.put_signal(peer, channel=1); log("put_signal queued")
h.wait_signal(peer, channel=1); log("wait_signal queued")
torch.cuda.synchronize(); log("signal round trip done")
v = h.get_buffer(peer, (16,), torch.float32).clone(); torch.cuda.synchronize(); log(f"pulled peer buffer {v[0].item()}")
dist.barrier(); dist.destroy_process_group(); log("done")
```

`gelu16.py`:

```python
import torch
for dt in (torch.float16, torch.bfloat16):
    for dev in ("cuda", "cpu"):
        x = torch.arange(1 << 16, dtype=torch.int32, device=dev).to(torch.int16).view(dt)
        ok = torch.isfinite(x)
        a = torch.nn.functional.gelu(x)
        b = torch.nn.functional.gelu(x.float()).to(dt)
        bad = ok & ~((a == b) | (a.isnan() & b.isnan()))
        print(dt, dev, "mismatches", int(bad.sum()))
```

## Lesson for moat-porting: a killed torchrun leaves its ranks running on the GPUs

`timeout ... torchrun` (or `kill` of the launcher) does not kill the rank processes when they are stuck in a GPU wait; they keep spinning, hold both GPUs, and every later GPU process on those devices stalls or times out (here a trivial `torch.ones(...).sum()` timed out at 60 s until the orphans were killed). Also, `pkill -f <pattern>` run from an agent's shell matches that shell's own command line when the pattern appears in it, killing the shell (exit 144). Wrap torchrun in a script that kills the launcher's children by parent PID on timeout, and check `ps` for leftover ranks before the next GPU run. (physicsnemo)

## Porter round 5 (2026-12-22, linux-gfx1100, two Radeon PRO W7800, fleet job rx7900-20261222-015223-port5)

Requested by Jeff Daily: fix the two gfx1100 validation failures at `1e3ac3c3` (notes "Validation 2026-12-22 (linux-gfx1100)", "What the porter must decide" 1 and 2) as new commits on `c099eeda`. Pushed `c099eeda..a8f40291` to the fork's port branch; `advance-head` to `a8f40291`.

### Environment

The validator's job venv (rx7900-20261221-184445) hard-linked with `cp -al` (its `cpuref` and `t215` scratch venvs left out, every `__pycache__` dropped). The 161 text files that named the old job (console-script shebangs, `pyvenv.cfg`, the editable `.pth`, `00_amdsmi_first.pth`, `direct_url.json` files) were rewritten to new files (`sed` to a temp file plus `mv`, so no hard-linked inode was edited); `grep -rl` then finds no reference to the old job in the venv, binaries included, and no symlink points into it. The fork clone is `git clone --local` of the validator's clone (objects hard-linked, fresh worktree) with `origin`/`upstream` reset to GitHub, `moat-port` from `origin`, `protect-fork` run. torch 2.13.0+rocm10.2.0, warp 1.17.0+rocm10.2.amd0, `HIP_VISIBLE_DEVICES=0,1` (dispatcher pin) kept, `ulimit -c 0`, every GPU run under a timeout with torchrun wrapped in the validator's `run2.sh` (kills the ranks too).

### 1. Halo transport: why the signal is lost (diagnosis)

`sig_probe.py` (below): after the rendezvous, each rank `put_signal`s its peer and `wait_signal`s it on a side stream, then reads both signal pads through a second stream. Rank 0 finished; rank 1's wait never did. Rank 0 read rank 1's pad *remotely* as `[0, 0, 1, ...]` (its own signal, slot `world*channel + 0`, is in memory), while rank 1 read its *own* pad as all zeros: the waiting GPU keeps reading a stale value of its own memory, so a peer's P2P write is not visible to the spinning CAS. Writing 1 into rank 1's own slot from rank 1 (a local `fill_` on another stream) released the wait at once and every later NCCL collective and `torch.cuda.synchronize()` completed. Over later runs the loss is in both directions: GPU 1 missed GPU 0's signal in every run, GPU 0 missed GPU 1's in about a third (2 of 6). torch's own device-side `timeout_ms` cannot bound the probe: on timeout the kernel calls `trap()`/`abort()` (`CUDASymmetricMemory-inl.cuh`), which kills the process.

`symm_sig.py` (validator's reproducer) rerun here at the start of the round, 90 s bound each: `signal` -- both ranks queue `put_signal`/`wait_signal` at 0.05 s and never finish; `barrier` -- both ranks stage and never return. So the PyTorch-level hang still stands (deferral `torch-symm-mem-signal-hang-gfx1100`; the diagnosis above should go in that report).

### 1. The fix (`4a52180f`, `[ROCm] Probe symmetric-memory signals before choosing the halo transport`)

`_check_symm_mem_ipc` keeps the rendezvous and, only when `torch.version.hip` is set, calls `_signal_round_trip_ok(handle, group_name)`: `dist.barrier`, then on a side stream four rounds of `put_signal` to every peer followed by `wait_signal` from every peer on channel 0, one event after each step. The host polls each event (10 s deadline per step while all is well, none after a failure). A step still pending is released by hand -- a wait by writing 1 to its own slot, a put by writing 0 to the peer's slot it spins on -- and polled again; if even that fails it warns, skips the synchronize and still joins the agreement. Then the own channel-0 slots are zeroed, and an `all_reduce(MIN)` of the per-rank result makes every rank choose the same backend (`_symm_mem_usable` caches it per group, as before). CUDA's path is unchanged (rendezvous only). `test_halo_scatter_symm_mem_equivalence_1d`'s `_symm_mem_capable` asks `_symm_mem_usable(mesh)` on ROCm after its own rendezvous, so it skips on such a host instead of hanging; on CUDA it is unchanged.

Evidence on the two W7800 (`select_probe.py`: `torchrun --standalone --nproc-per-node 2`, `select_halo_backend(None)` then an NCCL `all_reduce` and `torch.cuda.synchronize()`):
- Real probe: funcol in 16 of 16 runs (13 with one handshake round while iterating, 3 with the final four rounds), about 10.1 s once per process group, the cached call 0.1 ms; the all_reduce and synchronize afterwards complete in every run.
- A put stuck on a non-zero peer slot (`PRESIGNAL=1`, rank 1 pre-writes its slot): before the put release was added the probe fell back but rank 0's later synchronize hung on the spinning put kernel (killed); with it, funcol in 10 s and everything after completes.
- Success branch: with rank 1's waits stubbed out (a proxy handle, one round), symm_mem was chosen in 0.08 to 0.27 s in 4 of 6 runs (the other 2 were GPU 0 missing GPU 1's signal, i.e. the real defect), so the synchronize/zero/agree-True path runs. With four rounds the stub cannot model a healthy host (skipping rank 1's waits leaves rank 0's round-2 put waiting), so the four-round success path is shown only by its identity with the halo backend's own put/wait pattern; gfx942 revalidation is the real check (below).
- `torchrun --standalone --nproc-per-node 2 -m pytest test/domain_parallel/test_halo_scatter_compile.py --multigpu-static -q`, defaults: 4 passed, 8 skipped (6 cpu parametrizations, the 2 symm-mem equivalence cases); before: hang in `test_halo_scatter_correct_1d[cuda:0-aot_eager]`.
- Static shard, defaults (no `PHYSICSNEMO_HALO_BACKEND`), one Inductor cache per rank (`-p rank_cache`, for the separate deferral `torch-inductor-cache-cross-rank-device`): `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -p rank_cache -rfE --timeout=900 -q` -- **1071 passed, 235 xfailed, 4 failed** (`test_knn_1dmesh` x4, upstream, deferral `physicsnemo-sharded-knn-unregistered-op`), 2:51. gfx942's 1073 includes the 2 equivalence cases that skip here.
- Dynamic shard: `python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfE --timeout=900 -q` -- **36 passed**, 7:23.
- `test/distributed/test_halo_scatter_gloo.py` (GPUs hidden): 13 passed.

What MI300X (gfx942) takes: ROCm, so the probe runs once per group. The gfx942 validations recorded the symm-mem equivalence test passing with symm-mem auto-selected (`assert select_halo_backend(mesh).name == "symm_mem"` in that test), so its signals arrive: every step settles within the deadline, no release, `ok` is True on every rank, and `select_halo_backend` returns symm_mem as before, after one barrier, 4 x 2 x (world-1) one-block kernels and one all_reduce. If gfx942 regressed, the same test's assert would fail there (`_symm_mem_capable` now asks the probe on ROCm, and a false probe skips rather than fails, so the reviewer should check gfx942's static run reports the two equivalence cases as passed, not skipped). Not run on gfx942 in this round.

### 2. fp16 GELU (`a8f40291`, `[ROCm] ISLA: build the 16-bit GELU table from PyTorch's 16-bit kernel`)

Measured on gfx1100 (`gelu_paths.py`, `gelu_bwd.py`, both GPUs, below):
- Forward: native fp16 `gelu(x)` vs `gelu(x.float()).to(fp16)`: 3 of 63488 finite inputs, 1 ulp (the validator's three). bf16: 0. Native fp16 is path-independent (strided, misaligned, single-element, 2-D transposed, in-place: 0 differences from contiguous), so it is a well-defined function on ROCm. Correction to the validation record: with mpmath (50 digits) the native kernel is the correctly rounded value at all three inputs (x=0.00133895874: exact 6.70194598e-4, distances 2.3839e-7 native vs 2.3845e-7 table; x=-0.00133895874 the same mirrored; x=-1.48535156: 3.0496e-5 vs 3.0539e-5); every exact value is within 0.0004 ulp of a rounding tie. The validator's float64 check had called the table correct at the first two.
- Backward: `(dy.float() * gelu_backward(1, x.float())).to(fp16)` (what the fused kernel computes) vs native fp16 `gelu_backward(dy, x)`: 29 of 507904 (8 draws of the test's `dy`), all 1 ulp, closer to float64: native 17, table 12; bf16 0; native backward also path-independent. The validator saw only the forward failure because the test's forward assert stops it first.
- Verdict: the forward mismatch is a defect in our path's construction (the table assumes the CUDA build's property that the 16-bit kernel is exactly the float32 kernel rounded, which the module docstring states; on ROCm the kernels are compiled apart), fixable exactly. The backward mismatch is a CUDA-specific assumption in the test that no table can satisfy (the rounding of a float32 product inside PyTorch's ROCm fp16 kernel), unbiased against float64.
- Fix: `_gelu_tables` takes the forward table from `gelu(x16)` when `torch.version.hip` is set (CUDA builds it as before; the module docstring says so); the backward table's first column (`f.float()`) follows. In `test_fused_basis_gelu_tables_are_pytorchs_gelu_on_every_input` the backward comparison allows 1 ulp (int16 bit-pattern distance) on ROCm only; CUDA keeps `torch.equal`. The forward asserts and the kernel-read test are unchanged and bitwise on both.
- `python -m pytest test/experimental/models/isla/test_isla_tree_read.py -k gelu -q`: 4 passed (with `c099eeda`'s files: 2 failed, the two fp16 cases).
- `python -m pytest test/experimental/models/isla -n 8 --dist loadfile -p no:cacheprovider -q --timeout=1200 -rf`: 1587 passed, 15 failed, 497 skipped, 1 xfailed (5:00); the 15 are exactly the validator's known ones (13 `test_isla_goldens` CPU-BLAS fixture cases, 2 `test_tree_read_cuda_matches_cpu_float64`, pytorch#208337).

### Content checks

- `python3 utils/jargon.py --port physicsnemo`: clean; also `--commits main..moat-port` and `--diff main..moat-port` with `-C projects/physicsnemo/src`: clean (22 commits). A planted sample with in-house words fails it (rc 1), so the check runs.
- `python3 utils/prose.py` on both commit messages: clean. `moatlib.py audit-commits physicsnemo`: OK. Titles 72 and 69 characters, `[ROCm]`, one line per paragraph, "Authored with Claude.", Test Plan, `Signed-off-by: Jeff Daily`.
- `ruff check` and `ruff format --check` on the four files: clean.
- `git -C projects/physicsnemo/src status --porcelain`: clean at `a8f40291`.
- `wp.init()` ordering in the other 31 files: untouched (deferral `physicsnemo-warp-launch-before-init`, unruled).

### What the review must check

1. `_signal_round_trip_ok`: the release logic (a wait released by its own slot, a put by the peer's slot), the agreement all_reduce being reached on every rank on every path (including the warning path, which skips the synchronize), and that the probe is collective exactly where the old rendezvous already was (once per group, inside `_symm_mem_usable`, from the custom op's eager implementation).
2. That CUDA's selection is unchanged (`torch.version.hip` gate in `_check_symm_mem_ipc` and in the test's `_symm_mem_capable`; the latter's `return True` moved out of the `try` with the same meaning).
3. The 10 s once-per-group cost on hosts that lose signals, and whether four rounds is the right strength (a host that loses signals only rarely could still pass; the evidence here is 16 of 16 failing at least one direction in one round).
4. The GELU split: forward table from the 16-bit kernel on ROCm only, and the ROCm-only 1-ulp backward tolerance with its measured basis (29 of 507904, unbiased).
5. For the next gfx942 validation: the static shard should show `test_halo_scatter_symm_mem_equivalence_1d[aot_eager|inductor]` passed (not skipped), proving the probe keeps MI300X on symm-mem.

### Reproducers (this round)

`sig_probe.py` (`torchrun --standalone --nproc-per-node 2 sig_probe.py`):

```python
import os, sys, time, torch, torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
g = dist.group.WORLD.group_name
t0 = time.time()
def log(m): print(f"[rank{rank} {time.time()-t0:6.2f}s] {m}", flush=True)
h = symm_mem.get_symm_mem_workspace(g, 1 << 20); log("workspace ok")
peer = 1 - rank; ws = 2; ch = 1
pad = h.get_signal_pad(rank, (64,), torch.uint32)
ppad = h.get_signal_pad(peer, (64,), torch.uint32)
side = torch.cuda.Stream(); aux = torch.cuda.Stream()
def pads():
    with torch.cuda.stream(aux):
        a = pad[:8].to(torch.int64).cpu(); b = ppad[:8].to(torch.int64).cpu()
    aux.synchronize(); return a.tolist(), b.tolist()
dist.barrier()
with torch.cuda.stream(side):
    h.put_signal(peer, channel=ch); e1 = torch.cuda.Event(); e1.record()
    h.wait_signal(peer, channel=ch); e2 = torch.cuda.Event(); e2.record()
dl = time.time() + 10
while time.time() < dl and not (e1.query() and e2.query()): time.sleep(0.05)
log(f"put done {e1.query()} wait done {e2.query()} pads {pads()}")
if not e2.query():
    with torch.cuda.stream(aux):
        pad[ws * ch + peer].fill_(1)
    aux.synchronize()
    dl = time.time() + 10
    while time.time() < dl and not e2.query(): time.sleep(0.05)
    log(f"after local release: wait done {e2.query()} pads {pads()}")
dist.barrier(); torch.cuda.synchronize(); dist.destroy_process_group(); log("done")
```

Output: rank 0 `put done True wait done True pads ([0,0,0,...], [0,0,1,...])`; rank 1 `put done True wait done False pads ([0,0,0,...], [0,0,0,...])`, then `after local release: wait done True`.

`select_probe.py` (`torchrun --standalone --nproc-per-node 2 select_probe.py`):

```python
import os, time, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
from physicsnemo.domain_parallel.shard_utils import halo_scatter as hs
t0 = time.time(); b = hs.select_halo_backend(None); t1 = time.time(); b2 = hs.select_halo_backend(None)
print(f"[rank{rank}] first select {b.name} in {t1-t0:.2f}s, cached {b2.name} in {time.time()-t1:.4f}s", flush=True)
x = torch.ones(4, device="cuda"); dist.all_reduce(x); torch.cuda.synchronize()
print(f"[rank{rank}] all_reduce after probe {x[0].item()}", flush=True)
dist.destroy_process_group()
```

`gelu_bwd.py` (the backward measurement):

```python
import torch
F = torch.nn.functional
for dt in (torch.float16, torch.bfloat16):
    x = torch.arange(1 << 16, dtype=torch.int32, device="cuda").to(torch.int16).view(dt)
    ok = torch.isfinite(x); xf = x.float()
    g = torch.ops.aten.gelu_backward(torch.ones_like(xf), xf)
    gen = torch.Generator(device="cuda").manual_seed(0); n = 0
    for _ in range(8):
        dy = torch.randn(x.shape, generator=gen, device="cuda").mul(4).to(dt)
        ref = torch.ops.aten.gelu_backward(dy, x); tab = (dy.float() * g).to(dt)
        n += int((ok & (ref != tab) & ~(ref.isnan() & tab.isnan())).sum())
    print(dt, "mismatches", n)
```

## Lesson for moat-porting: a probe that polls a pgrep pattern kills its own shell

`pkill -f "<pattern>"` from the agent's shell killed that shell again in this round (exit 144), and a background `until ! pgrep -f "<pattern>"` loop never ended because it matched its own command line; select PIDs with `ps -eo pid,cmd | grep "[p]attern"` (the bracket keeps grep and the shell from matching) instead. Extends the earlier lesson "a killed torchrun leaves its ranks running on the GPUs". (physicsnemo)

## Lesson for cuda-to-rocm: on RDNA3 PCIe peers a spinning GPU misses the peer's write to its own memory

For faults-memory-streams.md (multi-GPU). On two Radeon PRO W7800 (gfx1100, PCIe, peer access True), PyTorch's `get_symm_mem_workspace` rendezvous succeeds, but `barrier()` and `put_signal`/`wait_signal` often hang (torch 2.13 and 2.15 on ROCm 10.2), with both ranks busy and no error. The peer's store reaches the waiting GPU's memory (the peer reads it back over P2P), but the waiting GPU's spinning compare-and-swap keeps seeing the old value; a local store to the same slot releases it at once. The loss is intermittent and happens in both directions.

So neither a successful rendezvous nor a passed handshake proves the transport works: a four-round signal probe passed in 1 of 7 test-shard runs, and a later exchange in that run hung. Choose by topology instead. Use the one-sided transport automatically only when every peer is linked by XGMI, and the collective transport for PCIe, unknown links, or a failed query; have the ranks agree with an all-reduce. Ask the HIP runtime: `hipExtGetLinkTypeAndHopCount` returns the `hsa_amd_link_info_type_t` value (PCIe 2, XGMI 4) and needs nothing installed. `amdsmi` is a worse source: the pip ROCm SDK keeps it outside `sys.path`, and in its 6.3 and 6.4 releases `amdsmi_topo_get_link_type` returns IO-link values that number PCIe and XGMI the other way round from `AmdSmiLinkType`.

A bounded probe is still useful as an extra check. Run the signals on a side stream and poll events from the host with a deadline (PyTorch's device-side timeout traps and kills the process). Release a stuck wait by writing its own slot and a stuck put by clearing the peer slot it spins on. Clear the pads only after all ranks have agreed, because a released put can land late. (physicsnemo)

## Review 2026-12-22, round 5 delta (linux-gfx1100, reviewer, fleet job rx7900-20261222-025320-review4)

Requested by Jeff Daily: review `c099eeda..a8f40291` (porter round 5) on two Radeon PRO W7800 (gfx1100), with the code run. Dispatcher pin `HIP_VISIBLE_DEVICES=0,1` kept, `ulimit -c 0`, every GPU run under a timeout through a wrapper that kills the whole torchrun session, `$FLEET_VENV/bin` first on PATH, `PYTHONPATH` unset except for the reviewer's pytest plugins. A child agent fact-checked every finding against the code, the torch source and the run logs; its corrections are folded in below.

**Verdict: changes-requested.** The probe in `4a52180f` does not reliably detect this host's fault: in 1 of 7 static-shard runs it passed (every signal arrived in all four rounds), symm_mem was auto-selected, and the shard hung with defaults exactly where the validator's did. The GELU commit `a8f40291` is correct and its claims reproduce.

### Environment (built fresh in the job directory, nothing reused)

- Job venv (Python 3.11): the image's 10.1 base-links `.pth` disabled (moved out of site-packages), then `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1100]==2.13.0+rocm10.2.0" "torchvision==0.28.0+rocm10.2.0"`, which pulled `rocm 10.2.0`, `rocm-sdk-core/-libraries/-device-gfx1100 10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `amd-torch-device-gfx1100` and `-gfx110x 2.13.0+rocm10.2.0`. `rocm-sdk version` 10.2.0.
- Warp: `gh release download v1.17.0-amd0 --repo AMD-Ecosystem/warp --pattern '*manylinux*x86_64.whl'`, sha256 `3f1041ff7e1218202f043744f39a94572ca7e4e6bf2f9c0fe4e6280d3eb23486` (the released value), `--no-deps`.
- physicsnemo: a fresh clone of the fork at `a8f40291`, `protect-fork` run, `pip install -c constraints.txt -e ".[mesh-extras,model-extras]" --group dev` with the ROCm pins as constraints, then `-U typing_extensions` (the image's was too old for `Sentinel`) and `"tensorboard>=2.22" "protobuf>=6.33.6"` (as the validator did; the old one fails collection on `np.string_`). No other optional backends, so the dynamic shard runs 17 tests here (the porter's 36 had PyG, apex and others).
- Reviewer plugins: `rank_cache.py` (one Inductor cache per rank, for deferral `torch-inductor-cache-cross-rank-device`) and `logsel.py` (logs each rank's `_check_symm_mem_ipc` result and time and each `select_halo_backend` choice).

### Port Review: physicsnemo (moat-port, delta c099eeda..a8f40291)

1. **Blocking: the probe can pass on this host, and the default halo transport then still hangs.** `physicsnemo/domain_parallel/shard_utils/halo_scatter.py:321-380` (`_signal_round_trip_ok`), used by `_check_symm_mem_ipc` at `:383-395`. The fault it guards against is intermittent: a spinning wait sometimes misses a peer's P2P store (porter round 5: GPU 0 missed GPU 1's in about a third of runs). A finite handshake that happens to see every signal says nothing about the next exchange.
   - In static run 2 (`torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -p rank_cache -p logsel -rfE --timeout=900 -q`), both ranks logged `probe group=0 usable=True 0.02s` and `select ... -> symm_mem`. The run then stalled at 35% with both ranks at 100% CPU. pytest-timeout (900 s) never fired, as in earlier HIP hangs. A SIGABRT after 20 minutes gave the faulthandler stacks: both ranks were in `test_halo_scatter_correct_1d` (`test/domain_parallel/test_halo_scatter_compile.py:117`) -> `run_halo_scatter_correct` line 82. That is the validator's original hang site, reached with the default backend.
   - Tally on this host: the probe chose funcol in 25 of 25 standalone `probe.py` runs, in 3 of 3 runs of the halo test file, and in 6 of 7 static-shard runs. It falsely passed once, in the shard, where the probe runs after many other GPU tests have run in the process.
   - So the porter's open question in "What the review must check" 3 (a host that loses signals only rarely could still pass) is answered: it does happen, about once per seven shard runs here. More rounds would lower the rate but cannot make it zero, because a pass only shows that those particular signals arrived.
   - A fix has to stop trusting a run of good signals on such hosts. The options are a question for Jeff (below).
2. Non-blocking: after a failed probe a rank's channel-0 pad can keep a stale 1. A peer's put that was still in flight, or one released by hand before its kernel started, lands after that rank's zero at `:377`. Seen in `slow1` (rank 1 sleeps 12 s before its first wait): rank 0's pad read `[0, 1]` afterwards. Seen once in `nowait1` (`[1, 0]`; a second `nowait1` run read `[0, 0]`).
   - physicsnemo caches the failure and uses funcol, so it never fences on that pad. The only exposure is `PHYSICSNEMO_HALO_BACKEND=symm_mem` forced later in the same process with a workspace of 1024 bytes or less (a larger request re-rendezvouses with fresh pads), or another symmetric-memory user of the group.
   - If the probe is kept, zero the pad after the agreement all_reduce plus a barrier.
3. Non-blocking: the warning path (`:368-374`) leaves a kernel spinning. The loop breaks, skips the synchronize and still joins the all_reduce, so no rank deadlocks inside the probe. But the spinning kernel stays queued, and that rank's next device synchronize hangs. Stub `stuckwait1` (rank 1 waits on channel 3, which the channel-0 release cannot reach): both ranks agreed on funcol at 20.1 s and rank 0 completed; rank 1 never returned from `torch.cuda.synchronize()` (killed at 90 s).
   - This is inherent, because HIP has no host API to abort one kernel and torch's device `timeout_ms` traps and aborts the process (`CUDASymmetricMemory-inl.cuh` `trap()`; checked in the PyTorch source, not in the 2.13 binary).
   - The warning text should say that a kernel is still spinning on this GPU and that a later synchronize or exit can hang, not only suggest `PHYSICSNEMO_HALO_BACKEND=funcol`.
   - The real fault was always releasable in every run (porter and here), so this path is defensive.
4. Non-blocking, theoretical: the agreement is not exception-safe on one rank. `warnings.warn` at `:369` under warnings-as-errors raises inside `_check_symm_mem_ipc`'s `try`, which returns False on that rank without the all_reduce while its peers wait in it. No physicsnemo config turns warnings into errors today. A one-rank rendezvous failure had the same shape before this commit.
5. Nit: on ROCm the skip reason at `test/domain_parallel/test_halo_scatter_compile.py:331`, "symmetric memory (>=2 P2P/NVSHMEM GPUs) not available", is wrong when the probe is what failed: this host has two P2P GPUs. Suggest "symmetric memory unusable (no rendezvous, or peer signals lost)".

### Squash list (commit messages only, do not block)

- `4a52180f`: "so no kernel is left spinning" is false on the warning path (finding 3).
- `4a52180f`: "On a host where signals work, it adds a few small kernels and picks symmetric memory as before" was measured only as a one-round stub, and no peer-signal-healthy host ran the shipped four rounds. Back it with the gfx942 run (the equivalence test passed, not skipped) or the reviewer's self-signal stub below, or reword it.
- If finding 1's fix changes the approach, `4a52180f`'s whole body changes with it.

### Evidence (checks that found no problem)

- **Release logic and agreement, with stubs** (`probe.py`, a proxy around the workspace handle; 2 ranks; each run under a 150 s bound): `nowait1` (rank 1's waits are no-ops, x2), `noput1` (rank 1's puts are no-ops) and `slow1` (rank 1 12 s late, x2) all chose funcol on both ranks. The local results were 0 on both, `all_gather_object` agreed, and the NCCL `all_reduce` plus `torch.cuda.synchronize()` afterwards completed. Times: 10.1 s, and 22.1 s for `slow1`. No rank was left on the GPUs afterwards, and a fresh process ran on both devices.
- **Probe cost where signals work:** stub `self` maps every put and wait to the rank's own pad, so the real signal kernels run the shipped four rounds and succeed. symm_mem was chosen on both ranks in 0.08 to 0.15 s (3 runs), the cached call took 0.04 ms, and the pad read `[0, 0]` afterwards. Stub `noop` (no signal kernels at all) took 0.07 to 0.09 s, so nearly all of that is the barrier and the all_reduce. On the real fault the cost is 10.1 s once per group.
- **Real probe:** funcol in 25 of 25 standalone runs (5, then 20 more), about 10.08 to 10.15 s each, every rank agreeing.
- **CUDA path:** `cudapath.py` (fake symm_mem module) gave `torch.version.hip=None`: rendezvous only, returns True, `_signal_round_trip_ok` not called. With hip set, the probe is called. A raising rendezvous returns False. On the GPUs with `torch.version.hip = None` forced, both ranks chose symm_mem in 0.07 to 0.11 s with no probe collective (`hipoff.log`), which is the pre-change selection. Under gloo with the GPUs hidden, `_symm_mem_usable` is False and the selection is funcol. The test's `_symm_mem_capable` returns True after the rendezvous when `torch.version.hip is None` (`:258-267`), as before.
- **Pad indexing** matches torch's kernels: put CAS 0->1 on `signal_pads[dst][world*ch + rank]`, wait CAS 1->0 on `signal_pads[rank][world*ch + src]` (`CUDASymmetricMemory-inl.cuh`). The probe's release values (0 for a put, 1 for a wait) are the right ones.
- **Halo test file**, defaults, 3 runs (`torchrun --standalone --nproc-per-node 2 -m pytest test/domain_parallel/test_halo_scatter_compile.py --multigpu-static -p no:cacheprovider -p rank_cache -rs -q --timeout=600`): 4 passed, 8 skipped (6 cpu, the 2 equivalence cases), 25 s each.
- **Static shard**, defaults: runs 1, 3, 4, 5 and 6 gave 1071 passed, 235 xfailed, 4 failed (`test_knn_1dmesh` x4, deferral `physicsnemo-sharded-knn-unregistered-op`), 2:24 to 2:39 each, both ranks probing once (10.02 to 10.03 s, False) and choosing funcol. Run 2 hung (finding 1). The commit's Test Plan command as written (no per-rank cache plugin, one fresh shared cache) gave the same 1071 / 235 / 4.
- **Dynamic shard**, 2 runs (`python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfE --timeout=900 -q`): 17 passed, 0 failed. No halo backend was selected.
- **GELU, high precision** (`gelu_hp.py`, mpmath 50 digits): fp16 forward differs between the native kernel and the rounded float32 kernel at exactly 3 of 63488 finite inputs, the three named. The native kernel is the correctly rounded value at all three: x=+-0.00133895874, |native-exact| 2.3839e-7 vs |table-exact| 2.3845e-7; x=-1.48535156, 3.0496e-5 vs 3.0539e-5. The exact values are 5.9e-5, 5.9e-5 and 3.6e-4 ulp from the rounding tie. bf16 has 0 differences. Backward over the test's 8 draws (seed 0): 29 of 507904 differ, all by 1 ulp; native is closer to float64 at 17 and the table at 12; bf16 0 of 522240. The commit message's numbers all reproduce.
- **GELU allowance scope:** the 1-ulp branch runs only when `torch.version.hip` is set, and CUDA keeps `torch.equal` (`test_isla_tree_read.py:2456-2462`). Both forward asserts and `test_fused_basis_kernels_read_pytorchs_gelu_on_every_input` stay bitwise. The int16 distance can only reject across a sign change, and +0/-0 is handled by `got == ref`. On ROCm the table's forward assert is now true by construction; the kernel-read test and the backward comparison are the checks that matter there.
- **The allowance is needed:** the new `_fused_basis.py` with `c099eeda`'s test fails only the backward bitwise assert.
- **GELU tests:** `python -m pytest test/experimental/models/isla/test_isla_tree_read.py -k gelu -q` gave 4 passed at `a8f40291` and 2 failed (fp16 tables and kernel read) at `c099eeda`. `test_isla_fallback.py -k gelu` gave 8 passed, 1 skipped.
- **ISLA directory** (`python -m pytest test/experimental/models/isla -n 8 --dist loadfile -p no:cacheprovider -q --timeout=1200 -rf`): 1586 passed, 16 failed, 497 skipped, 1 xfailed, 4:45. Fifteen are the known ones (13 `test_isla_goldens` CPU-BLAS fixture cases, 2 `test_tree_read_cuda_matches_cpu_float64`, pytorch#208337). The sixteenth, `test_the_shared_part_runs_beside_the_chunks_before_without_a_graph[cuda]`, is a stream-timing window assert (`[False, False, True, True]`), not a value check. It is flaky at both heads when run alone: 3 of 6 failed at `a8f40291` and 1 of 6 at `c099eeda`. The validator saw it fail under xdist and pass serially.
- `wp.init()` ordering: the delta touches only `halo_scatter.py`, `_fused_basis.py` and the two test files, and none contains a Warp change (deferral `physicsnemo-warp-launch-before-init` untouched).
- **Content gates:** `python3 utils/jargon.py --port physicsnemo` clean; `moatlib.py audit-commits physicsnemo` OK; `utils/prose.py` on both messages clean. Titles are 72 and 69 characters. `[ROCm]` is right on both, since each code change is gated on `torch.version.hip`. Both carry `Signed-off-by: Jeff Daily` (upstream requires sign-off, CONTRIBUTING "Signing Your Work"), "Authored with Claude.", and no trailer. `git -C projects/physicsnemo/src status --porcelain` is clean.

### Lessons (read for promotion)

- "Lesson for cuda-to-rocm: torch symmetric memory can rendezvous but never signal on RDNA3 PCIe peers" overstates "never". Round 5 measured the loss as intermittent, and this review saw all four probe rounds succeed once. Promote one merged lesson built on the round-5 one ("on RDNA3 PCIe peers a spinning GPU misses the peer's write to its own memory"), and change its advice: a bounded probe recovers from a lost signal but cannot prove signals will arrive, so on such hosts the collective transport is the default, not a probe result. The deferral `torch-symm-mem-signal-hang-gfx1100` summary has the same "never complete" wording; amend it when the report is drafted.
- "Lesson for moat-porting: a probe that polls a pgrep pattern kills its own shell": confirmed again here (`pkill -f` from the agent shell exited 144).

### Reproducers (this review)

`probe.py` (`STUB=none|self|noop|nowait1|noput1|slow1|stuckwait1 [HIPOFF=1] [PADS=1] torchrun --standalone --nproc-per-node 2 probe.py`):

```python
import os, sys, time, warnings, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
import torch.distributed._symmetric_memory as symm_mem
from physicsnemo.domain_parallel.shard_utils import halo_scatter as hs
STUB = os.environ.get("STUB", "none")
if os.environ.get("HIPOFF"): torch.version.hip = None
t0 = time.time()
def log(m): print(f"[rank{rank} {time.time()-t0:7.3f}s] {m}", flush=True)
class Proxy:
    def __init__(self, h): self._h = h
    def __getattr__(self, k): return getattr(self._h, k)
    def put_signal(self, p, channel=0):
        if STUB == "self": return self._h.put_signal(self._h.rank, channel=channel)
        if STUB == "noop" or (STUB == "noput1" and rank == 1): return
        return self._h.put_signal(p, channel=channel)
    def wait_signal(self, p, channel=0):
        if STUB == "self": return self._h.wait_signal(self._h.rank, channel=channel)
        if STUB == "noop" or (STUB == "nowait1" and rank == 1): return
        if STUB == "slow1" and rank == 1 and not getattr(self, "_slept", False):
            self._slept = True; time.sleep(12)
        if STUB == "stuckwait1" and rank == 1:
            return self._h.wait_signal(p, channel=3)
        return self._h.wait_signal(p, channel=channel)
if STUB != "none":
    real = symm_mem.get_symm_mem_workspace
    symm_mem.get_symm_mem_workspace = lambda *a, **k: Proxy(real(*a, **k))
real_ar = dist.all_reduce
def ar(t, *a, **k):
    if t.numel() == 1 and t.dtype == torch.int64: log(f"local probe result {int(t.item())}")
    return real_ar(t, *a, **k)
hs.dist.all_reduce = ar
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ta = time.time(); b = hs.select_halo_backend(None); tb = time.time()
    b2 = hs.select_halo_backend(None); tc = time.time()
for x in w: log(f"WARNING {x.message}")
log(f"first select {b.name} in {tb-ta:.3f}s, cached {b2.name} in {(tc-tb)*1e3:.3f}ms")
names = [None, None]; dist.all_gather_object(names, b.name)
log(f"all ranks: {names} agree={len(set(names))==1}")
x = torch.ones(4, device="cuda"); dist.all_reduce(x); torch.cuda.synchronize()
log(f"all_reduce after probe {x[0].item()}; device synchronize ok")
if os.environ.get("PADS"):
    h = real(dist.group.WORLD.group_name, 1024) if STUB != "none" else symm_mem.get_symm_mem_workspace(dist.group.WORLD.group_name, 1024)
    log(f"own pad ch0 {h.get_signal_pad(rank, (2,), torch.uint32).tolist()}")
dist.barrier(); dist.destroy_process_group(); log("done")
```

`logsel.py` (pytest plugin, `-p logsel` with its directory on `PYTHONPATH`, `LOGSEL=<prefix>`):

```python
import os, time
LOG = os.environ.get("LOGSEL", "/tmp/logsel") + f".rank{os.environ.get('RANK', 'p')}.{os.getpid()}"
def pytest_configure(config):
    from physicsnemo.domain_parallel.shard_utils import halo_scatter as hs
    real_check, real_sel, seen = hs._check_symm_mem_ipc, hs.select_halo_backend, set()
    def check(symm_mem, group_name):
        t = time.time(); r = real_check(symm_mem, group_name)
        with open(LOG, "a") as f: f.write(f"probe group={group_name} usable={r} {time.time()-t:.2f}s\n")
        return r
    def sel(group=None, is_cuda=True):
        b = real_sel(group, is_cuda)
        k = (hs._symm_group_name(group) if group is not None or is_cuda else "?", is_cuda, b.name)
        if k not in seen:
            seen.add(k)
            with open(LOG, "a") as f: f.write(f"select group={k[0]} is_cuda={is_cuda} -> {b.name}\n")
        return b
    hs._check_symm_mem_ipc, hs.select_halo_backend = check, sel
```

`gelu_hp.py` compares, for every finite fp16 and bf16 input, `gelu(x16)` against `gelu(x16.float()).to(dtype)`, and judges each difference against mpmath's `x*(1+erf(x/sqrt(2)))/2` at 50 digits. It does the same for the backward over the test's 8 seeded draws, with `dy*(Phi(x)+x*phi(x))`.

### Questions for Jeff

1. **How should ROCm choose the halo transport, given that a probe cannot prove signals arrive?** The options:
   - (a) On ROCm, auto-select symm_mem only when every peer link is XGMI (an amdsmi link-type query), keeping the probe as an extra check. MI300X keeps symm_mem; PCIe RDNA pairs get funcol.
   - (b) On ROCm, default to funcol and make symm_mem opt-in through `PHYSICSNEMO_HALO_BACKEND=symm_mem`. This is simplest, but gfx942 loses the auto-selection, and the equivalence test's `select_halo_backend(mesh).name == "symm_mem"` assert would need a ROCm branch.
   - (c) Keep the probe with more rounds. This lowers the false-pass rate but never to zero.

   Recommendation: (a). It keys on the hardware property that separates the failing host from the working one, and leaves CUDA untouched.

## Porter round 6 (2026-12-22, linux-gfx1100, two Radeon PRO W7800, fleet job rx7900-20261222-114705-port6)

Requested by Jeff Daily: answer "Review 2026-12-22, round 5 delta" (changes-requested at `a8f40291`) with his ruling, option (a): on ROCm, choose symmetric memory automatically only when amdsmi reports every peer link in the group as XGMI, keep the probe as an extra check, and use funcol for any other topology or when amdsmi is missing or fails. One new commit on `a8f40291`: `137e9d2d`.

### Environment

Built in the job directory as the round 5 review records, nothing reused: image base-links `.pth` moved out of site-packages; `torch==2.13.0+rocm10.2.0` with `device-gfx1100`, `torchvision==0.28.0+rocm10.2.0`, `rocm 10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`; Warp `1.17.0+rocm10.2.amd0` from the `v1.17.0-amd0` release assets; physicsnemo editable with `mesh-extras,model-extras` and group `dev` under a constraints file of the ROCm pins. For the dynamic shard's two GNN tests: `rocm-sdk-devel==10.2.0`, `torch_geometric 2.8.1`, `torch_scatter` `f514c10` and `torch_sparse` `ef897d8` (with the recorded local `warp_mask_t` patch), built with `FORCE_CUDA=1 PYTORCH_ROCM_ARCH=gfx1100`. No other optional backend: no test run here needs one. `HIP_VISIBLE_DEVICES=0,1` (dispatcher pin) kept, `ulimit -c 0`, a timeout on every GPU run.

### The fix (`137e9d2d`, `[ROCm] Pick symmetric-memory halos automatically only over XGMI`)

`_check_symm_mem_ipc` sends ROCm to `_check_symm_mem_rocm`; CUDA's body is back to its text before round 5 (rendezvous only). The ROCm steps, each ending in an all-reduce (`_all_ranks`) so every rank takes the same branch:
1. `_group_is_xgmi`: each rank gathers its GPU's PCI address (from torch's device properties, so it does not depend on visible-device numbering), asks amdsmi for the link type to every peer (`amdsmi_topo_get_link_type`), and needs `AMDSMI_LINK_TYPE_XGMI` for all. Any exception counts as "not XGMI".
2. The rendezvous. A failure on one rank is now agreed too; before, its peers would have waited in the probe.
3. The signal probe from round 5.

Errors in the collectives themselves raise instead of being swallowed, as `_group_is_multinode` already does, because ranks that disagree would deadlock.

**amdsmi is not importable after the documented install.** `rocm-sdk-core` ships the module at `_rocm_sdk_core/share/amd_smi/amdsmi`, which is not on `sys.path` (`import amdsmi` gives `ModuleNotFoundError` in this venv). Without handling that, MI300X would also have fallen back to funcol with the README's install. `_import_amdsmi` tries the plain import first, then that directory. Validators' venvs with an amdsmi `.pth` take the first path.

Review findings 2 to 5:
- Stale signal in the pad (2): each rank clears its channel-0 pad after the agreement, then a barrier. `nowait1` and `slow1`, the two stubs that left a 1 behind, now read `[0, 0]` on both ranks.
- Warning on a kernel that cannot be released (3): it now says a kernel is still spinning on `cuda:N`, that a later synchronize or process exit can hang, and to restart with `PHYSICSNEMO_HALO_BACKEND=funcol`. The hang itself remains (HIP cannot abort one kernel).
- Warnings turned into errors (4): the warning is raised after the last collective, so it cannot leave peers waiting.
- Skip reason (5): names the XGMI and probe conditions for ROCm.

### Evidence (two W7800; working tree identical to `137e9d2d`)

amdsmi here: `{'hops': 2, 'type': 1}` between `0000:43:00.0` and `0000:46:00.0`, type 1 being PCIe. A device paired with itself also reports type 1 on 10.2.

`probe.py` (below), two ranks, `select_halo_backend(None)`, then an NCCL all_reduce and `torch.cuda.synchronize()`:

| case | both ranks chose | time | notes |
|---|---|---|---|
| real amdsmi | funcol | 0.10 to 0.13 s | no rendezvous, no probe |
| real amdsmi, already importable through `PYTHONPATH` | funcol | 0.1 s | |
| each rank sees one GPU (`HIP_VISIBLE_DEVICES=$LOCAL_RANK`) | funcol | | PCI addresses still distinct |
| amdsmi link query raises | funcol | 0.1 s | no rendezvous, no probe |
| amdsmi import fails | funcol | 0.06 to 0.14 s | |
| rank 0 mocked XGMI, rank 1 real | funcol | 0.10 to 0.19 s | local answers differ, ranks agree |
| mocked XGMI, real signals (2 runs) | funcol | 10.1 s | rendezvous and probe ran; probe caught the lost signal |
| mocked XGMI, self-signal stub | symm_mem | 0.10 to 0.13 s | the success path; pads `[0, 0]` |
| mocked XGMI, `nowait1` | funcol | 10.1 s | pads `[0, 0]` |
| mocked XGMI, `slow1` | funcol | 22.1 s | pads `[0, 0]` |
| mocked XGMI, `stuckwait1` | funcol | 20.1 s | new warning on rank 1; rank 0 finished; rank 1 hung in synchronize until killed at 90 s, as expected |

`PHYSICSNEMO_HALO_BACKEND=symm_mem` still returned symm_mem on this host in those runs (selection only; no exchange was run with it).

CUDA path, `torch.version.hip` set to None with a fake workspace module: one rendezvous of 1024 bytes and True; a raising rendezvous gives False; the ROCm function is not called. Not run on NVIDIA.

Suites, each run alone on the two GPUs with `PHYSICSNEMO_HALO_BACKEND` unset and one Inductor cache per rank (deferral `torch-inductor-cache-cross-rank-device`), a pytest plugin logging each rank's link answer and backend choice:

| suite | runs | result |
|---|---|---|
| `torchrun --standalone --nproc-per-node 2 -m pytest test/domain_parallel/test_halo_scatter_compile.py --multigpu-static -p no:cacheprovider -p lane_plugin -rs -q --timeout=250` | 10 | 4 passed, 8 skipped (6 cpu, 2 equivalence) in every run, 14 to 15 s |
| `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -p lane_plugin -rfE --timeout=900 -q` | 10 | 1071 passed, 235 xfailed, 4 failed in every run, 118 to 141 s, no hang; the failures are `test_knn_1dmesh` x4 (deferral `physicsnemo-sharded-knn-unregistered-op`) |
| `python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfEs --timeout=900 -q` | 1 | 36 passed, 0 failed, 6:30 |
| `python -m pytest test/distributed/test_halo_scatter_gloo.py -q` (GPUs hidden) | 1 | 18 passed (13 old, 5 new) |

In all 20 static and halo runs both ranks logged `xgmi False`, `usable False` in 0.04 to 0.05 s, and `-> funcol`. The round 5 false pass happened about once in 7 shard runs, so 10 clean runs alone would not prove the fix; the stronger evidence is that the probe no longer runs on this host, so it cannot pass by chance.

The new test `test_xgmi_linked_needs_xgmi_to_every_peer` (CPU, fake amdsmi: all XGMI, one PCIe, one unknown, a query that raises, amdsmi missing) covers the link decision. It does not cover the group agreement, which the `probe.py` cases do.

Not run: gfx942 or any other XGMI host. That the real amdsmi reports XGMI there, and that symm_mem is then chosen, is not shown by this round.

A first attempt ran two static shards and the other suites at the same time on the same two GPUs. It filled the VRAM (48.0 of 48.3 GB per GPU; `HIP failure: 'out of memory'`), which failed tests and left ranks waiting for each other. Those runs are discarded; everything counted above ran alone on the GPUs.

### Lessons

"torch symmetric memory can rendezvous but never signal on RDNA3 PCIe peers" is merged into the round 5 lesson "on RDNA3 PCIe peers a spinning GPU misses the peer's write to its own memory", with the review's correction: a probe cannot prove the transport, so choose by topology.

### Content checks

- `python3 utils/jargon.py --port physicsnemo` clean; `moatlib.py audit-commits physicsnemo` OK; `utils/prose.py` clean on the commit message and on this section. Title 63 characters, `[ROCm]`, `Signed-off-by: Jeff Daily`, "Authored with Claude.", no trailer.
- `ruff check` and `ruff format --check` clean on the three files. The tested trees and the commit have the same diff against `a8f40291` (compared by sha256).
- `git -C projects/physicsnemo/src status --porcelain` clean at `137e9d2d`. The `wp.init()` ordering files are untouched (deferral `physicsnemo-warp-launch-before-init`, unruled).

### What the review must check

1. `_check_symm_mem_rocm`: every rank reaches the same collectives on every path (gather, all-reduce, then possibly rendezvous, all-reduce, probe with its all-reduce and barrier).
2. `_xgmi_linked` swallows every exception and answers False, silently. A host with XGMI but a broken amdsmi loses symmetric memory with no message.
3. `_import_amdsmi`'s lookup in the pip SDK (the question below).
4. GPU partitions: torch's device properties have no PCI function number, so two partitions of one MI300X (CPX mode) map to the same amdsmi handle, which reports PCIe or internal, and a group containing them uses funcol. Before this commit the rendezvous and probe decided. Read from the code, not run.
5. The pad clear after the agreement and the barrier after it, and the warning moved behind both.
6. CUDA's `_check_symm_mem_ipc` body equals the text at `c099eeda`.
7. **gfx942 (required before `completed` there):** `test_halo_scatter_symm_mem_equivalence_1d[aot_eager|inductor]` must pass, not skip, in the static shard, in a venv without an amdsmi `.pth` as well. A skip means MI300X lost symmetric memory.

### Reproducer (this round)

`probe.py` (`AMDSMI=real|xgmi|raise|missing [FAKERANK=0] STUB=none|self|slow1|nowait1|stuckwait1 torchrun --standalone --nproc-per-node 2 probe.py`):

```python
# AMDSMI=real|xgmi|raise|missing  STUB=none|self|slow1|stuckwait1|nowait1
import os, sys, time, types, warnings, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
import torch.distributed._symmetric_memory as symm_mem
from physicsnemo.domain_parallel.shard_utils import halo_scatter as hs
STUB = os.environ.get("STUB", "none"); SMI = os.environ.get("AMDSMI", "real"); FAKE = os.environ.get("FAKERANK")
t0 = time.time()
def log(m): print(f"[rank{rank} {time.time()-t0:7.3f}s] {m}", flush=True)
class Proxy:
    def __init__(self, h): self._h = h
    def __getattr__(self, k): return getattr(self._h, k)
    def put_signal(self, p, channel=0):
        return self._h.put_signal(self._h.rank if STUB == "self" else p, channel=channel)
    def wait_signal(self, p, channel=0):
        if STUB == "self": return self._h.wait_signal(self._h.rank, channel=channel)
        if STUB == "nowait1" and rank == 1: return
        if STUB == "slow1" and rank == 1 and not getattr(self, "_slept", False):
            self._slept = True; time.sleep(12)
        return self._h.wait_signal(p, channel=3 if STUB == "stuckwait1" and rank == 1 else channel)
real = symm_mem.get_symm_mem_workspace
calls = []
def ws(*a, **k):
    calls.append("rendezvous"); h = real(*a, **k); return Proxy(h) if STUB != "none" else h
symm_mem.get_symm_mem_workspace = ws
if SMI != "real" and (FAKE is None or int(FAKE) == rank):
    if SMI == "missing":
        hs._import_amdsmi = lambda: (_ for _ in ()).throw(ImportError("no amdsmi"))
    else:
        m = hs._import_amdsmi()
        def link(a, b):
            if SMI == "raise": raise m.AmdSmiLibraryException(7)
            return {"hops": 1, "type": int(m.AmdSmiLinkType.AMDSMI_LINK_TYPE_XGMI)}
        m.amdsmi_topo_get_link_type = link
rl = hs._xgmi_linked
def xl(b, p):
    r = rl(b, p); log(f"xgmi_linked {b} -> {p}: {r}"); return r
hs._xgmi_linked = xl
rp = hs._signal_round_trip_ok
def pr(h, pg):
    calls.append("probe"); return rp(h, pg)
hs._signal_round_trip_ok = pr
if rank == 0 and SMI == "real":
    m = hs._import_amdsmi(); m.amdsmi_init(); q = m.amdsmi_topo_get_link_type
    hd = [m.amdsmi_get_processor_handle_from_bdf("%04x:%02x:%02x.0" % (d.pci_domain_id, d.pci_bus_id, d.pci_device_id)) for d in map(torch.cuda.get_device_properties, range(2))]
    log(f"amdsmi link {q(*hd)} PCIE={int(m.AmdSmiLinkType.AMDSMI_LINK_TYPE_PCIE)} from {m.__file__.split('site-packages/')[-1]}")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ta = time.time(); b = hs.select_halo_backend(None); tb = time.time()
    b2 = hs.select_halo_backend(None); tc = time.time()
for x in w: log(f"WARNING {x.message}")
log(f"select {b.name} in {tb-ta:.3f}s, cached {b2.name} {(tc-tb)*1e3:.3f}ms, calls {calls}")
names = [None, None]; dist.all_gather_object(names, b.name); log(f"all ranks {names} agree={len(set(names))==1}")
if "probe" in calls and not (STUB == "stuckwait1" and rank == 1):
    h = real(dist.group.WORLD.group_name, 1024); log(f"own pad ch0 {h.get_signal_pad(rank, (2,), torch.uint32).tolist()}")
os.environ["PHYSICSNEMO_HALO_BACKEND"] = "symm_mem"; log(f"forced {hs.select_halo_backend(None).name}")
x = torch.ones(4, device="cuda"); dist.all_reduce(x); torch.cuda.synchronize(); log(f"all_reduce+synchronize ok {x[0].item()}")
dist.barrier(); dist.destroy_process_group(); log("done")
```

### Questions for Jeff

1. **Should the code look for amdsmi inside the pip ROCm SDK when a plain import fails?** Your ruling says funcol when amdsmi is unavailable, and with the README's install it is never importable, so MI300X would never choose symmetric memory. The commit looks in the SDK directory. The alternative is to remove that lookup and accept funcol everywhere unless the user puts amdsmi on the path. Recommendation: keep the lookup; it is what makes your ruling take effect on MI300X.

## Lesson for moat-porting: two-GPU test shards cannot share the GPUs with each other

Running two copies of a multi-GPU pytest shard at once on the same pair of 48 GB GPUs filled their memory, because each process keeps PyTorch's cached memory. One rank fails with `out of memory`, its peer waits in a collective, and the result looks like the hang under investigation. Run GPU shards one at a time and parallelize only CPU work; check `rocm-smi --showmeminfo vram` before calling a stall a transport bug. `torchrun` also starts each rank in its own session, so killing the launcher's session leaves the ranks running: walk the process tree instead. (physicsnemo)

## Review 2026-12-22, round 6 delta (linux-gfx1100, reviewer, fleet job rx7900-20261222-124424-review5)

Requested by Jeff Daily: review `a8f40291..137e9d2d` (porter round 6, his ruling (a)) on two Radeon PRO W7800, with the code run. `HIP_VISIBLE_DEVICES=0,1` kept, `ulimit -c 0`, a timeout on every GPU run, one suite at a time on the GPUs. A child agent fact-checked every finding; its corrections are folded in.

**Verdict: review-passed at `137e9d2d`, no blocking finding.** On this host the defaults choose funcol on both ranks before any rendezvous or probe.

### Environment

The porter's venv was hard-linked (`cp -al`) into this job. The 151 text files naming the porter's job were replaced by rewritten copies, so the porter's originals are unchanged; no text file in the venv, test scripts or test clones names that job any more (compiled `.pyc` files were not checked). `physicsnemo` is a fresh fork clone at `137e9d2d`, and each suite ran from its own clone of it. torch `2.13.0+rocm10.2.0`, Warp `1.17.0+rocm10.2.amd0`.

### Port Review: physicsnemo (moat-port, delta a8f40291..137e9d2d)

All non-blocking; items 1 to 4 can go into the next round with the `wp.init()` change.

1. `physicsnemo/domain_parallel/shard_utils/halo_scatter.py:318-346`: an old `amdsmi` can make PCIe read as XGMI. The wheels 6.3.3, 6.4.0, 6.4.3 and 6.4.4 define `AmdSmiLinkType.AMDSMI_LINK_TYPE_XGMI = 1`, but their `amdsmi_topo_get_link_type` returns `AmdSmiIoLinkType` values, where PCIe is 1. The 6.4.3 wheel with the 6.4.3 native library, run without torch, returned `{'hops': 2, 'type': 1}` for these two PCIe GPUs, which the check would accept as XGMI. 6.2.4 has no `AmdSmiLinkType` (gives False); 7.0.0, 7.0.2 and 27.2.0 agree with themselves.
   - Not reached with the documented install. In a torch 2.13+rocm10.2 process, an old wheel broke `import torch` itself (torch imports `amdsmi`), or, with the 6.4.3 library, the query raised and the answer was False. It needs a torch built on ROCm 6.3 or 6.4.
   - Fix: when the module has `AmdSmiIoLinkType`, compare with its `XGMI` value; or try the SDK's own copy before the plain import.
2. No committed test asserts the SDK lookup in `_import_amdsmi` or the cross-rank agreement in `_group_is_xgmi`. The new gloo test patches the import, and in the multi-GPU tests a failed lookup only makes the equivalence test skip. A CPU test with a fake `_rocm_sdk_core` directory would cover the lookup.
3. `:348`: every amdsmi failure is silent, so an XGMI host with a broken `amdsmi` loses symmetric memory with no message. The fallback is correct, only slower. One warning when the query raises (not when a link is PCIe) would show it.
4. `:429`: the comment "only once every rank's signals have settled" is not true when `stuck` is set; a put that is still spinning could land after the peer's clear. From reading, not run. It matters only if symmetric memory is forced later in that process, which the warning already tells the user not to do.
5. `:446-448`: a local error on one rank inside the probe (`get_signal_pad`, `Stream`, `torch.tensor`) raises there while its peers wait. Before this commit it was swallowed with the same wait, so this is not a regression.

### The five round-5 findings

1 (false pass): fixed by the topology gate. 2 (stale signal): fixed; `nowait1` and `slow1` now leave `[0, 0]` on both ranks. 3 (warning wording) and 4 (warning timing): fixed; the text names the spinning kernel, the device and the possible hang, and is raised after the last collective. 5 (skip reason): fixed; the halo file prints the new text.

### The amdsmi lookup in the pip SDK

- **Correct:** a plain import is tried first. On ImportError the module is loaded from `_rocm_sdk_core/share/amd_smi`, whose wrapper loads `libamd_smi.so.27` by a path relative to itself, so it matches the SDK torch already uses. `probe.py` printed that path on this host, where the plain import fails.
- **Safe:** `sys.path` is restored in every case tried, and the directory is appended, so it cannot shadow an installed package.
- **Incompatible copy in that directory** (`smi_import.py`, planted fakes, CPU): ImportError, OSError, missing functions, renamed enum and a missing directory all give False, so funcol. Only `SystemExit` (or a crash in the native library) escapes `except Exception`. The wheels and SDK copy looked at do not call `exit` on import.
- The pip wheel `amdsmi` 27.2.0 installed beside the SDK also answers False here (both libraries load, type 1).
- An importable `amdsmi` that fails with something other than ImportError gives False without trying the SDK copy.

### Evidence

`probe.py` (the porter's, plus `HIPOFF`), two ranks:

| case | runs | both ranks chose | time | notes |
|---|---|---|---|---|
| real amdsmi | 2 | funcol | 0.10 to 0.20 s | type 1 = PCIe; no rendezvous, no probe |
| link query raises on both ranks / on rank 1 only | 1 / 1 | funcol | 0.09 to 0.18 s | no rendezvous |
| amdsmi missing | 1 | funcol | 0.06 to 0.17 s | no rendezvous |
| XGMI mocked on rank 0 only / rank 1 only | 1 / 1 | funcol | 0.10 to 0.18 s | local answers differ, ranks agree, no rendezvous |
| XGMI mocked on both, real signals | 3 | funcol | 10.1 to 10.2 s | rendezvous and probe ran, probe caught the loss 3 of 3; pads `[0, 0]` |
| XGMI mocked, self-signal stub | 2 | symm_mem | 0.11 to 0.22 s | success path; pads `[0, 0]` |
| XGMI mocked, `nowait1` / `slow1` | 1 / 1 | funcol | 10.1 / 22.1 s | pads `[0, 0]` |
| XGMI mocked, `stuckwait1` | 1 | funcol | 20.1 s | new warning on rank 1, rank 0 synchronized; rank 1 hung in synchronize until killed at 90 s, as expected |
| `torch.version.hip = None` on the GPUs | 1 | symm_mem | 0.07 s | one rendezvous, no amdsmi check, no probe |

In every case that got past selection, `PHYSICSNEMO_HALO_BACKEND=symm_mem` then returned symm_mem (selection only; no exchange was run with it).

**CUDA path:** with hip None, `_check_symm_mem_ipc` is the `c099eeda` body plus the hip check and docstring text (diffed). With a fake workspace module: one 1024-byte rendezvous and True; a raising rendezvous gives False; the ROCm function is not called. Not run on NVIDIA.

Suites (the porter's `lane.sh` commands, `PHYSICSNEMO_HALO_BACKEND` unset, one Inductor cache per rank):

| suite | runs | result |
|---|---|---|
| static shard (`test/ --multigpu-static`) | 10 | 1071 passed, 235 xfailed, 4 failed in every run, 117 to 175 s, no hang; the failures are `test_knn_1dmesh` x4 each time (deferral `physicsnemo-sharded-knn-unregistered-op`) |
| halo file (`test/domain_parallel/test_halo_scatter_compile.py --multigpu-static`) | 5 | 4 passed, 8 skipped (6 cpu, 2 equivalence) in every run, 15 to 16 s |
| dynamic shard (`test/ --multigpu-dynamic`) | 1 | 36 passed, 0 failed, 7:56 |
| `test/distributed/test_halo_scatter_gloo.py`, GPUs hidden | 1 | 18 passed |

In all 15 static and halo runs both ranks logged `xgmi False`, `usable False` in 0.04 to 0.05 s, and only `-> funcol`.

**Gates:** `jargon.py --port physicsnemo` clean, `audit-commits` OK, `audit-clean` OK, `prose.py` clean on the commit message, `ruff check` and `ruff format --check` clean on the three files, fork tree clean and 0 commits behind `main`. Title 63 characters, `[ROCm]`, `Signed-off-by: Jeff Daily`, "Authored with Claude.", no trailer.

**Not covered:** no XGMI host. The gfx942 validator must see `test_halo_scatter_symm_mem_equivalence_1d[aot_eager|inductor]` pass, not skip, in a venv without an amdsmi `.pth`. GPU partitions (CPX) were read, not run. The `wp.init()` ordering is out of scope here (ruled `now` for the next round).

### Squash list (commit messages only, do not block)

- `137e9d2d`: "`amdsmi` reports PCIe and both ranks chose the all-to-all transport in every run" was logged for the static and halo runs, not the dynamic shard; say so.
- `137e9d2d`: the self-signal sentence should say that `amdsmi` was still mocked to report XGMI.
- The two `4a52180f` items from the round 5 review still stand.

### Lessons

The merged lesson "on RDNA3 PCIe peers a spinning GPU misses the peer's write to its own memory" agrees with what was measured here. When promoting it, add that `amdsmi` 6.3 and 6.4 return IO-link values from `amdsmi_topo_get_link_type` while `AmdSmiLinkType` numbers XGMI and PCIe the other way round.

### Questions for Jeff

1. **Should the code keep looking for amdsmi inside the pip ROCm SDK when a plain import fails?** (the porter's question) With the README's install a plain import fails, so without the lookup MI300X would always use funcol. Recommendation: keep it. It loads the copy that ships with the SDK torch is using, every ordinary failure ends in funcol, and it is what gives ruling (a) an effect on MI300X.
2. **Should review items 1 to 4 go into the next porter round, together with the `wp.init()` change?** Recommendation: yes. They are small, and that round moves the head and needs validation anyway.

## Porter round 7 (2026-12-22, linux-gfx942, two MI300X, fleet job mi300b-20261222-135546-port7)

Requested by Jeff Daily, with his rulings: (1) replace `amdsmi` for the XGMI check with the HIP runtime's own `hipExtGetLinkTypeAndHopCount`; (2) call `wp.init()` at the top of `FunctionSpec.warp_launch_context`, with a fresh-process test, in its own commit; (3) the round 6 review's findings. Two new commits on `137e9d2d`, no amend, rebase or force: `c9954314` and `a5efc2d5`.

### Environment

Built in the job directory, nothing reused. The image's base-links `.pth` was moved out of the venv first. Then, as the validation of 2026-12-22 records: `rocm[libraries,devel,device-gfx942]==10.2.0`, `torch[device-gfx942]==2.13.0+rocm10.2.0`, `torchvision==0.28.0+rocm10.2.0` (triton `3.9.0+git0a6e13e6.rocm10.2.0`) from `https://stable.repo.amd.com/rocm/whl-next/`; Warp `1.17.0+rocm10.2.amd0` from the `v1.17.0-amd0` release (sha256 `3f1041ff...3486` checked); physicsnemo editable with `mesh-extras,model-extras` and group `dev` under a constraints file of the ROCm pins; `torch_geometric 2.8.1`; `torch_scatter` `f514c10` and `torch_sparse` `ef897d8` (with the recorded `warp_mask_t` patch) built with `FORCE_CUDA=1 PYTORCH_ROCM_ARCH=gfx942`, both at once, about 12 minutes. No other optional backend. No `amdsmi` `.pth`: `torch.cuda.device_count()` is 2 without one here (the validator's venv needed it).

`HIP_VISIBLE_DEVICES=3,4` (dispatcher pin) kept, `ulimit -c 0`, a timeout on every GPU run, one GPU suite at a time.

### 1. The link query (`a5efc2d5`, `[ROCm] Ask the HIP runtime, not amdsmi, for the halo XGMI check`)

**Confirmed against ROCm 10.2.** `hip/hip_runtime_api.h:2841` declares `hipError_t hipExtGetLinkTypeAndHopCount(int device1, int device2, uint32_t* linktype, uint32_t* hopcount)` and refers to `hsa_amd_link_info_type_t`; `hsa/hsa_ext_amd.h:2550-2570` has HYPERTRANSPORT 0, QPI 1, PCIE 2, INFINBAND 3, XGMI 4. On this pair the query returns success, type 4, 1 hop in both directions. A device with itself returns error 1, an ordinal out of range error 101.

**The loaded runtime.** `ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)`: a symbol lookup on torch's extension module also searches its dependencies. `dladdr` puts the symbol in `_rocm_sdk_core/lib/libamdhip64.so.7`, and the `libamdhip64` and `libhsa-runtime64` mappings of the process are the same before and after. No file name or soname of the HIP library is needed.

**Peers** are matched by PCI domain, bus, device and UUID, because ranks may number the GPUs differently.

**Failures.** All ranks use funcol and rank 0 warns once, naming the cause, when: the symbol is missing, the query returns an error, a peer's GPU is not visible, only some links are XGMI, the rendezvous fails, or the probe loses a signal. The last two were silent before and were added because the ruling says any failure. An all-PCIe group is a normal answer and gives no warning. The existing warning for a kernel the probe cannot release is unchanged and can come on top, from the rank that has it.

**Found on the hardware, not by the mocks: a failed HIP call poisons torch.** HIP keeps the error for the thread, and torch raised it from its next kernel launch (`torch.zeros` inside `all_gather_object`: `AcceleratorError: CUDA error: invalid device ordinal`), so the rank whose query failed crashed instead of falling back. The code now calls `hipGetLastError()`, which clears it, before raising its own error; the mocked test asserts that call.

`amdsmi` is gone from the package and the tests (`git grep -i amdsmi` finds nothing in text files). The README never mentioned it, so no doc changed.

### 2. `wp.init()` (`c9954314`, `Initialize Warp in FunctionSpec.warp_launch_context`)

`wp.init()` sits directly after the Warp import in `warp_launch_context`. The new `test_from_points_on_gpu_in_a_fresh_process` (`test/mesh/spatial/test_cluster_tree.py`) runs `ClusterTree.from_points` on a GPU tensor in a new interpreter. The dummy Warp in `test_warp_launch_context` now has `init` and asserts that it ran first; it fails without the fix too.

### 3. The round 6 review's findings

1. amdsmi numbering: gone with amdsmi.
2. Tests, all on CPU in `test/distributed/test_halo_scatter_gloo.py`: `test_hip_link_type_reads_the_loaded_runtime` (XGMI, PCIe, error 101) and `test_ranks_agree_on_symm_mem_3ranks`. The second runs seven cases on three gloo ranks that number the GPUs differently: all XGMI, all PCIe, one PCIe pair, a query that raises on one rank, a peer hidden from one rank, a rendezvous that raises on one rank, a failing probe. It checks the answer, which steps ran, and the single warning, on every rank.
3. Silent failure: covered by the warning.
4. The wrong comment about stuck signals: corrected.

The agreement test was checked with four faults planted in scratch copies: no all-reduce after the link query (ranks deadlock, killed at 60 s), no all-reduce after the rendezvous, peers taken by rank number instead of identity, and PCIe's value used for XGMI (each an assertion failure).

Finding 5 of that review (a local error inside the probe leaves peers waiting; not a regression) was not in the rulings and is unchanged.

### Evidence (two MI300X)

`probe.py` (below), two NCCL ranks, `select_halo_backend(None)`, then an all_reduce and `torch.cuda.synchronize()`:

| case | both ranks chose | steps run | warning (rank 0 only) |
|---|---|---|---|
| real query, 3 runs | symm_mem, 0.12 to 0.39 s | rendezvous, probe | none |
| PCIe on both ranks (mocked) | funcol | none | none |
| PCIe on rank 1 only (mocked) | funcol | none | `XGMI links only some of the group's GPUs (HSA link types [2, 4])` |
| real failing HIP call on rank 0, on rank 1, on both | funcol | none | `hipExtGetLinkTypeAndHopCount(1, 99) returned HIP error 101` |
| symbol missing | funcol | none | `undefined symbol: ...` |
| each rank sees one GPU (`HIP_VISIBLE_DEVICES` per rank) | funcol | none | `the GPU of rank 1 is not visible to rank 0` |

`PHYSICSNEMO_HALO_BACKEND` set to `symm_mem` and then `funcol` returned that backend in every case.

**One GPU visible per rank:** funcol loses nothing there. With the link check bypassed, PyTorch's own rendezvous refuses that layout on this pair, 2 of 2 runs: `CUDASymmetricMemoryAllocator::rendezvous: detected allocations from overlapping devices from different ranks` (torch 2.13).

Suites, `PHYSICSNEMO_HALO_BACKEND` unset, one Inductor cache per rank for the torchrun suites (deferral `torch-inductor-cache-cross-rank-device`):

| suite | runs | result |
|---|---|---|
| halo file: `torchrun --standalone --nproc-per-node 2 -m pytest test/domain_parallel/test_halo_scatter_compile.py --multigpu-static -p no:cacheprovider -p lane_plugin -v -rs --timeout=250` | 3 | 6 passed, 6 skipped (all "Skip tests on cpu") in every run, 3 to 5 s. `test_halo_scatter_symm_mem_equivalence_1d[cuda:0-aot_eager]` and `[cuda:0-inductor]` **PASSED** |
| static shard: `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -p lane_plugin -rfE --timeout=900 -q` | 1 | 1073 passed, 235 xfailed, 4 failed (4:10). The failures are `test_knn_1dmesh` x4 (deferral `physicsnemo-sharded-knn-unregistered-op`). Same counts as the validation at `1e3ac3c3` |
| dynamic shard: `python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfEs --timeout=900 -q` | 1 | 36 passed, 0 failed (10:45) |
| callers of `warp_launch_context`: `python -m pytest test/mesh test/core test/nn/functional test/experimental/nn -n 8 --dist loadfile -p no:cacheprovider -rfE --timeout=900 -q` | 1 | 11947 passed, 149 skipped, 10 failed (6:17). The failures are `test_wigner` float64 orthogonality; the same 10 fail at `137e9d2d` in this venv (deferral `therock-torch-213-openblas-cpu-defects`) |
| `python -m pytest test/distributed/test_halo_scatter_gloo.py -p no:cacheprovider -q`, GPUs hidden | 1 | 17 passed (13 old, 4 new; the 5 amdsmi cases are gone) |
| `test/mesh/spatial/test_cluster_tree.py -k fresh_process` | before / after | before: 1 failed, `AttributeError: 'NoneType' object has no attribute 'cuda_devices'`; after: 1 passed |
| `test/core/test_function_spec.py` | before / after | before (new assertion, old code): 1 failed, 23 passed; after: 24 passed |

In all four torchrun suites both ranks logged `type 4`, `usable True`, and every automatic choice was `symm_mem` (68 of 68 per run).

**Not covered.** No PCIe pair: **the W7800 check is owed to the reviewer on the gfx1100 host** (item 1 below). Not run on NVIDIA; the CUDA branch of `_check_symm_mem_ipc` is untouched by this round. GPU partitions (CPX) not run.

### Content checks

- `jargon.py --port physicsnemo` clean, `audit-commits` OK, `audit-clean` OK, `prose.py` clean on both commit messages; `ruff check` and `ruff format --check` clean on the six files.
- The committed diff against `137e9d2d` has the same sha256 as the tree the suites ran on. Fork tree clean. Pushed plainly, `137e9d2d..a5efc2d5`.
- Titles 51 and 63 characters; `[ROCm]` only on `a5efc2d5`; "Authored with Claude.", `Signed-off-by: Jeff Daily`, no trailer.

### What the review must check

1. **Owed, on the gfx1100 host with two W7800 over PCIe:** the query reports PCIe (type 2), both ranks choose funcol with no rendezvous, no probe and no warning, and 10 static-shard runs with defaults finish without a hang. This round could not run it.
2. `_check_symm_mem_rocm` and `_group_is_xgmi`: every rank reaches the same collectives on every path, including the extra `all_gather_object` that runs only after the all-reduce said no.
3. `_hip_link_type`: the lookup through `torch._C`, and `hipGetLastError()` on the error path.
4. Matching peers by PCI address and UUID, and the funcol choice when each rank sees one GPU.
5. `wp.init()` in `warp_launch_context`: every caller goes on to use Warp, so initializing it there for CPU tensors as well costs nothing new.
6. Squash: `a5efc2d5` replaces the amdsmi parts of `137e9d2d`; when folded, the message must not mention amdsmi. `0ace1970` (`wp.init()` in `connected_components`) is now redundant and can be dropped at the squash, which brings that function back to upstream's text.

### Reproducer (this round)

`probe.py` (`LINK=real|pcie|raise|missing [FAKERANK=n] torchrun --standalone --nproc-per-node 2 probe.py`):

```python
# LINK=real|pcie|raise|missing [FAKERANK=n]: the transport choice on two GPUs, with faults planted in the link query.
import os, time, warnings, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); torch.cuda.set_device(0 if torch.cuda.device_count() == 1 else rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
import torch.distributed._symmetric_memory as symm_mem
from physicsnemo.domain_parallel.shard_utils import halo_scatter as hs
calls = []
def log(m): print(f"[rank{rank}] {m}", flush=True)
def wrap(o, n, tag):
    f = getattr(o, n)
    def g(*a, **k): calls.append(tag); return f(*a, **k)
    setattr(o, n, g)
wrap(symm_mem, "get_symm_mem_workspace", "rendezvous"); wrap(hs, "_signal_round_trip_ok", "probe")
LINK = os.environ.get("LINK", "real"); FAKE = os.environ.get("FAKERANK"); rl = hs._hip_link_type
def logged(a, b): t = rl(a, b); log(f"link {a}->{b} type {t}"); return t
hs._hip_link_type = logged
if FAKE is None or int(FAKE) == rank:
    if LINK == "pcie": hs._hip_link_type = lambda a, b: 2
    if LINK == "raise": hs._hip_link_type = lambda a, b: rl(a, 99)
    if LINK == "missing":
        R = hs.ctypes.CDLL
        class L:
            def __init__(s, *a, **k): s.l = R(*a, **k)
            def __getattr__(s, n): return getattr(s.l, n + "_gone")
        hs.ctypes.CDLL = L
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); ta = time.time(); b = hs.select_halo_backend(None); tb = time.time()
for x in w: log(f"WARNING {x.message}")
log(f"-> {b.name} in {tb-ta:.3f}s calls {calls}")
n = [None]*2; dist.all_gather_object(n, b.name); assert len(set(n)) == 1, n
os.environ["PHYSICSNEMO_HALO_BACKEND"] = "symm_mem"; f1 = hs.select_halo_backend(None).name
os.environ["PHYSICSNEMO_HALO_BACKEND"] = "funcol"; log(f"override {f1} {hs.select_halo_backend(None).name}")
x = torch.ones(4, device="cuda"); dist.all_reduce(x); torch.cuda.synchronize(); dist.barrier(); dist.destroy_process_group(); log("done")
```

### Questions for Jeff

None. The rulings covered the round.

## Lesson for cuda-to-rocm: a failed HIP call made through ctypes surfaces later as a torch error

For faults-memory-streams.md or diagnosis.md. HIP keeps the last error per thread, and PyTorch checks it after its next kernel launch. A HIP call made outside torch (ctypes, a small extension) that returns an error and is handled by the caller still breaks the next unrelated torch operation: `hipExtGetLinkTypeAndHopCount` with a bad ordinal made a later `torch.zeros` raise `AcceleratorError: CUDA error: invalid device ordinal`. Call `hipGetLastError()` after a handled failure; reading the error clears it. Mocked tests do not show this; make the call fail on a real GPU.

To call a HIP function torch does not expose, look it up through torch's extension module, `ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)`. The lookup searches the module's dependencies, so it finds the runtime torch uses, with no library name to guess and no second copy loaded. (physicsnemo)

## Review 2026-12-23, round 7 delta (linux-gfx1100, reviewer, fleet job rx7900-20261222-164721-review6)

Requested by Jeff Daily: review `137e9d2d..a5efc2d5` (porter round 7) on a PCIe pair, with the code run. The GPUs are two AMD Radeon Pro W7800 48GB (gfx1100), at PCI buses 0x26 and 0x46: the dispatcher pinned `HIP_VISIBLE_DEVICES=1,3`, a different pair of the same model from the earlier rounds (`0,1`). `ulimit -c 0`, a timeout on every GPU run, one GPU suite at a time. A child agent fact-checked every finding from the source; its corrections are folded in.

**Verdict: review-passed at `a5efc2d5`, no blocking finding.** One of 20 static-shard runs was unexplainedly slow (see Evidence). The query reports PCIe (type 2) in both directions, and both ranks choose funcol with no rendezvous, no probe and no warning.

### Environment

The review-5 job's venv was hard-linked (`cp -al`) into this job, and the 151 text files naming that job were replaced by rewritten copies. The originals are unchanged (checksums of two of them checked), and no non-`.pyc` file or symlink in the copy names another job. The fork is a fresh clone at `a5efc2d5`, and each suite ran from its own clone. torch `2.13.0+rocm10.2.0`, Warp `1.17.0+rocm10.2.amd0`.

To hide the GPUs here use an empty `HIP_VISIBLE_DEVICES`. `HIP_VISIBLE_DEVICES=-1` aborts the process in the SDK (`agent.cpp:216 Sequence '-1' ... not recognized`), unrelated to this port.

### Port Review: physicsnemo (moat-port, delta 137e9d2d..a5efc2d5)

All non-blocking.

1. `physicsnemo/domain_parallel/shard_utils/halo_scatter.py:367-374`: `_warn_funcol` ends every warning with "PHYSICSNEMO_HALO_BACKEND overrides the choice". That is the right hint when the query failed, but not after a lost signal or with mixed links: `symm_mem` then skips the link check and the probe, and a wait on a lost signal spins forever (deferral `torch-symm-mem-signal-hang-gfx1100`). Fix: give the hint only for a failed query, or add that forcing `symm_mem` skips these checks and can hang.
2. No committed test makes the real HIP call. One test replaces `ctypes.CDLL`, the other `_hip_link_type`, and a query that always fails only makes `test_halo_scatter_symm_mem_equivalence_1d` skip. A ROCm GPU test could assert that `_hip_link_type(0, 1)` answers (two GPUs), and that a bad ordinal raises `RuntimeError` and the next torch operation works (one GPU).
3. `:367-374`: with warnings turned into errors, `_warn_funcol` raises on rank 0 only, while the other ranks go on to the exchange and would wait for it. Reproduced on two gloo ranks with a failing mocked query and `simplefilter("error")`: rank 0 raised, rank 1 returned False. New in this round, and narrow.
4. Finding 5 of the round 6 review (a local error inside the probe leaves peers waiting) is unchanged, as the porter says.

### What the porter asked to be checked

- **Collectives:** the two extra `all_gather_object` calls run only after an all-reduce answered no, so all ranks enter them together, and `next(...)` always finds an error. World size 1 passes the link check with no links. Read by two reviewers, and run for the cases below.
- **The loaded runtime:** `dladdr` puts `hipExtGetLinkTypeAndHopCount`, `hipGetLastError` and `hipLaunchKernel`, looked up through `torch._C`, in `_rocm_sdk_core/lib/libamdhip64.so.7`. That is the only `libamdhip64` mapped, before and after, also with Warp initialized and with a second copy of the library first on `LD_LIBRARY_PATH`.
- **Constants:** ROCm 10.2 `hsa/hsa_ext_amd.h:2550-2570` has PCIE 2 and XGMI 4; the signature at `hip/hip_runtime_api.h:2841` matches the call.
- **Error clearing:** needed and working. With `hipGetLastError()` disabled, the rank whose query failed crashed in the next `torch.zeros` (`AcceleratorError: CUDA error: invalid device ordinal`). With it, tensor operations, an all_reduce and `synchronize` ran after the failure.
- **CUDA path:** `_check_symm_mem_ipc`, `_symm_mem_usable` and `select_halo_backend` are textually identical to `137e9d2d`. With `torch.version.hip` forced to None: one rendezvous, no link query, no probe. Not run on NVIDIA.
- **`wp.init()`:** `init()` creates the runtime only once. The callers opened all go on to use Warp, CPU paths included.

### Evidence

`probe.py` (the porter's, extended: library check, tensor operations and all_reduce after the choice), two NCCL ranks:

| case | both ranks chose | steps run | warning (rank 0 only) |
|---|---|---|---|
| real query, 3 runs | funcol, 0.03 to 0.35 s | none | none |
| ranks number the GPUs in opposite order (real) | funcol, type 2 both ways | none | none |
| real failing call (ordinal 99) on both ranks, on rank 0, on rank 1 | funcol | none | `returned HIP error 101` |
| real failing call (a GPU with itself) | funcol | none | `returned HIP error 1` |
| symbol missing (planted) | funcol | none | `undefined symbol` |
| XGMI on rank 1 only (mocked) | funcol | none | `XGMI links only some of the group's GPUs (HSA link types [2, 4])` |
| XGMI on both (mocked), real signals | funcol, 10.1 s | rendezvous, probe | `a signal between the GPUs was lost in the probe` |
| each rank sees one GPU | funcol | none | `the GPU of rank 1 is not visible to rank 0` |
| the same, link check bypassed | funcol | rendezvous | `the workspace rendezvous failed (... detected allocations from overlapping devices ...)` |
| `torch.version.hip = None` | symm_mem | rendezvous | none |
| failing call on rank 0, `hipGetLastError()` disabled | crash, as expected | - | - |

Suites, `PHYSICSNEMO_HALO_BACKEND` unset, one Inductor cache per rank:

| suite | runs | result |
|---|---|---|
| static shard: `torchrun --standalone --nproc-per-node 2 -m pytest test/ --multigpu-static -p no:cacheprovider -p lane_plugin -rfE --timeout=900 -q` | 10, then 10 more with a stall logger | 1071 passed, 235 xfailed, 4 failed in all 20; the failures are `test_knn_1dmesh` x4 (deferral `physicsnemo-sharded-knn-unregistered-op`). 123 to 197 s, except run 7 at 990 s (below) |
| halo file: `torchrun --standalone --nproc-per-node 2 -m pytest test/domain_parallel/test_halo_scatter_compile.py --multigpu-static -p no:cacheprovider -p lane_plugin -rs -q --timeout=250` | 5 | 4 passed, 8 skipped (6 cpu, 2 equivalence, with the new skip text) in every run, 19 to 21 s |
| dynamic shard: `python -m pytest test/ --multigpu-dynamic -p no:cacheprovider -rfEs --timeout=900 -q` | 1 | 36 passed, 0 failed, 7:41 |
| `python -m pytest test/distributed/test_halo_scatter_gloo.py -p no:cacheprovider`, GPUs hidden | 1 | 17 passed, 1:56 |
| `test/mesh/spatial/test_cluster_tree.py -k fresh_process` | before / after | with the `physicsnemo` package of `137e9d2d`: 1 failed, `'NoneType' object has no attribute 'cuda_devices'`; at the head: 1 passed |
| `test/core/test_function_spec.py` | 1 | 24 passed |

In every static and halo run both ranks logged type 2 and only `-> funcol`, and the warning function was never called.

**One slow static run, not explained.** Run 7 took 990 s and then ended with the same results as the others. It did not hang, but about 14 minutes were lost. The link query and the transport choice came 57 s before its end, against 49 s in run 6, so the time was lost before this round's halo code ran. No kernel log was readable and no test timed out. The host was busy with another job's CPU tests at the time, which may or may not be the cause. Ten more runs, with a logger that names any test running over 40 s and prints its stacks, took 123 to 136 s and logged no stall. The other nine runs of the first ten, and the ten of round 6, had none either.

Planted faults in scratch copies, new gloo tests only: no `hipGetLastError()`, PCIe's value used for XGMI, peers taken by rank number, the warning on every rank, and no agreement after the rendezvous each fail an assertion; no agreement after the link query deadlocks and was killed at 75 s.

**Gates:** `jargon.py --port physicsnemo` clean, `audit-commits` OK, `audit-clean` OK, `prose.py` clean on both messages, `ruff check` and `ruff format --check` clean on the six files, fork tree clean and 0 commits behind `main`. Titles 51 and 63 characters, `[ROCm]` only on `a5efc2d5`, `Signed-off-by: Jeff Daily`, "Authored with Claude.", no trailer. Nothing was pushed to the fork.

**Not covered:** NVIDIA, GPU partitions (CPX), more than two GPUs, and a machine where only some links are really XGMI. The XGMI side rests on the porter's MI300X runs.

### Squash list (commit messages only, do not block)

- `a5efc2d5`: replace "Two GPUs connected over PCIe were not run with this change" with the result here: two Radeon Pro W7800 over PCIe report PCIe both ways and choose the all-to-all transport without a warning.
- `a5efc2d5`: say that the missing symbol and the PCIe answers on MI300X were simulated.
- `a5efc2d5`: "PyTorch's symmetric memory cannot rendezvous in that layout either" was measured with torch 2.13 on one MI300X pair and now on one W7800 pair; name the version.
- `a5efc2d5`: say that the torchrun suites used one Inductor cache per rank.
- The porter's own item: when `a5efc2d5` is folded into `137e9d2d`, drop amdsmi from the message, and drop `0ace1970`, which is now redundant. The two `137e9d2d` amdsmi and mocking items of round 6 fall away with that; the two `4a52180f` items of round 5 still stand.

### Lessons

"A failed HIP call made through ctypes surfaces later as a torch error" agrees with what was measured here. When promoting it, note that this was seen for one function (`hipExtGetLinkTypeAndHopCount`, errors 1 and 101). The amdsmi numbering remark in the round 6 review still holds for ports that use amdsmi.

### Questions for Jeff

1. **Should findings 1 to 3 (warning text, a real-GPU test of the query, warnings turned into errors) be fixed before validation, or left for a later round?** Recommendation: leave them and validate `a5efc2d5` now. None affects the transport chosen, any fix moves the head and makes both platforms validate again, and they can go into the next round that has to touch this code.
2. **Is one unexplained slow static run in 20 acceptable for passing this round?** Recommendation: yes. It finished with the usual results, the time was lost before the changed halo code ran, and it did not come back in ten instrumented runs. The gfx1100 validator should load the logger below in its static runs, so that a repeat names the test.

### Stall logger (`stall_plugin.py`, `PYTEST_ADDOPTS="-p stall_plugin"`)

Do not use `faulthandler.dump_traceback_later` for this: here it crashed pytest with SIGSEGV at its first dump, in 2 of 2 runs.

```python
# logs phases and tests over 5 s; a thread logs the current test and the Python stacks (taken with the GIL) when one runs over 40 s
import os, sys, threading, time, traceback, pytest
B = os.environ["LOGSEL"] + ".stall.rank" + os.environ.get("LOCAL_RANK", "0")
F = open(B, "a", buffering=1); T0 = time.time(); cur = ["startup", T0]
def w(m): F.write(f"{time.strftime('%H:%M:%S')} +{time.time()-T0:.0f}s load {os.getloadavg()[0]:.0f} {m}\n")
def watch():
    while True:
        time.sleep(20)
        if time.time() - cur[1] > 40:
            w(f"STALL {time.time()-cur[1]:.0f}s in {cur[0]}")
            for t, f in sys._current_frames().items():
                if t != threading.get_ident(): F.write("".join(traceback.format_stack(f)[-6:]) + "--\n")
threading.Thread(target=watch, daemon=True).start(); w("start")
def pytest_collection_finish(session): w(f"collected {len(session.items)}"); cur[:] = ["run", time.time()]
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    cur[:] = [item.nodeid, time.time()]; yield
    if time.time() - cur[1] > 5: w(f"{time.time()-cur[1]:.1f}s {item.nodeid}")
    cur[:] = ["between tests", time.time()]
def pytest_sessionfinish(session): w("finish")
```

## Validation 2026-12-23 (linux-gfx942, validator, fleet job mi300b-20261222-182305)

Requested by Jeff Daily: validate `a5efc2d5` (review-passed; porter rounds 4 to 7 since this platform last ran) on gfx942 with the recipe of "Validation 2026-12-22 (linux-gfx942)". Two MI300X (dispatcher pin `HIP_VISIBLE_DEVICES=3,4`, kept), `ulimit -c 0`, a timeout around every GPU run, one GPU suite at a time. The fork tree is a fresh clone, clean at the end, and nothing was pushed to it.

**Verdict: `completed` at `a5efc2d547cc4345c8b0bcf6fd9347a0be28c889`.** The link query reports XGMI (type 4) in both directions, symmetric memory is chosen automatically every time, and both GPU cases of `test_halo_scatter_symm_mem_equivalence_1d` PASSED in all 5 runs that contain them. The union-find failure of the last validation is gone. Every remaining failure is in a class recorded before, and none is the port's.

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process, at Jeff's request.** This host's driver has the KFD SVM copy race (claude-shared plan `rocm-mi300x-host-copy-partial-write.md`): a GPU-to-host copy over 64 KiB can lose part of its data. The variable makes the runtime use its staging buffer. The earlier validation did not set it. No result here differs in a way that points to that race.

### Environment

- Real copy (`cp -a`, no hard links) of the round 7 job's venv into `$FLEET_VENV`. Its `__pycache__` were deleted, the text files naming that job rewritten, and its `torch_scatter` and `torch_sparse` (binaries with the old path in them) removed and rebuilt. Afterwards no file or symlink in the venv names another job.
- torch `2.13.0+rocm10.2.0`, torchvision `0.28.0+rocm10.2.0`, triton `3.9.0+git0a6e13e6.rocm10.2.0`, Warp `1.17.0+rocm10.2.amd0` (wheel sha256 checked), ROCm 10.2.0, numpy 2.4.6, pytest 9.2.0; editable install with `mesh-extras,model-extras,datapipes-extras,uq-extras,sym` and group `dev`.
- Optional backends built here from the sources and flags of the 2026-12-22 validation, all at once: TransformerEngine 731 s, CuPy 231 s, apex 125 s, torch_scatter 500 s, torch_sparse 642 s (with the `warp_mask_t` patch), torch_cluster 1040 s, earth2grid 66 s. hipMM and hipRAFT from AMD's index.
- `$FLEET_VENV/cpuref`: PyPI `torch 2.13.0+cpu` (MKL), `warp-lang 1.17.0`.
- Settings: `OPENBLAS_NUM_THREADS=8`, `NVTE_FUSED_ATTN_CK=0 NVTE_FUSED_ATTN_AOTRITON=0`, `PHYSICSNEMO_HALO_BACKEND` unset, one Inductor cache per rank for the torchrun suites. **New against the earlier recipe:** `OMP_NUM_THREADS=24` for the full run and everything after it (8 workers on 192 cores). It was not set for the dynamic shard, the halo file and the first static run.
- **`pylibraft` breaks TransformerEngine in the same process.** With hipRAFT's `pylibraft` imported, every `te.Linear` backward fails with `HIPBLASLT Error: 3`; with any of the other backends imported it works, and so does TransformerEngine alone (12 of 12 dtype, size and layer cases). hipRAFT's wheel is built for ROCm 10.0. physicsnemo never imports `pylibraft`, and it cannot load in the suites, which do not set the `LD_LIBRARY_PATH` it needs. Cause not investigated.

### Halo transport

`probe.py` (porter round 7), 3 runs: `link 0->1 type 4`, `link 1->0 type 4`, both ranks `symm_mem` in 0.11 to 0.53 s after the rendezvous and the probe, no warning; the environment override gives `symm_mem` and `funcol` as asked. In the 3 halo-file and 2 static runs all 68 automatic choices per run were `symm_mem`.

### Results against the earlier gfx942 validation

| suite | `1e3ac3c3` (2026-12-22) | `a5efc2d5` | difference |
|---|---|---|---|
| full `test/`, five capture files left out | 27736 passed, 41 failed, 3862 skipped, 47 xfailed | 27738 passed, 44 failed, 3862 skipped, 47 xfailed | 5 new tests (4 gloo, 1 fresh process), all pass; union-find fixed; 4 more tests that fail only under xdist (below) |
| those failures, serially | 37 failed, 4 passed | 35 failed, 9 passed | union-find fixed; `second_stream ...not_marked` passes this time |
| capture files, `TORCH_BLAS_PREFER_HIPBLASLT=0` | 91 passed, 14 skipped | 91 passed, 14 skipped | none |
| `test_fno.py` with hipBLASLt, `--timeout=120 --timeout-method=thread` | hangs in backward under capture | the same | none (deferral `therock-torch-213-graph-capture-backward-hang`) |
| static shard | 1073 passed, 235 xfailed, 4 failed | the same, 2 runs (3:08, 2:30) | none; `test_knn_1dmesh` x4 (deferral `physicsnemo-sharded-knn-unregistered-op`) |
| dynamic shard | 36 passed, 0 failed | 36 passed, 0 failed (17:21) | none in counts; slower because of my own CPU run (below) |
| halo file, 3 runs | 6 passed (round 2) | 6 passed, 6 skipped (all "Skip tests on cpu") | none |
| gloo file, GPUs hidden | 13 passed (round 5) | 17 passed | the 4 tests of round 7 |
| `test/mesh`, shuffled, seeds 1 and 2 | 8203 passed, 52 skipped (round 4, one GPU) | 8206 passed, 50 skipped, 0 failed, both | the fresh-process test, and 2 fewer skips; the 2026-12-22 full run on two GPUs also had 50 |
| `test/experimental/models/isla`, shuffled, seed 1 | 1583 to 1585 passed, 17 to 19 failed, 497 skipped, 1 xfailed (round 4) | 1583 passed, 19 failed, 497 skipped, 1 xfailed | none; 13 goldens, 2 softmax, `smooth_direction[fp32]`, 3 stream-timing |
| `test_isla_second_stream.py test_isla_query_shared.py` serially, 3 runs | 56 passed, 1 skipped (round 4) | the same, each run | none |
| earth2grid-marked tests | 176 passed, 3 skipped | the same | none |
| `make doctest` | 432 passed, 32 skipped | the same | none |
| `examples/minimal` | 29 of 30 | 29 of 30 | none; `geometry_validation.py` needs the DrivAerML dataset. `generate_regular_data.py` ran with `-n 8`, not the README's 100 |

New since the last validation:
- `test/mesh/spatial/test_cluster_tree.py -k fresh_process`: 1 passed. `test/core/test_function_spec.py`: 24 passed.
- Union-find: the contended input, 20 calls in one process with no early `wp.init()`: 20 of 20 right. `test_contended_pairs_on_cuda_match_the_torch_loop` alone in 3 fresh processes: passed each time.
- The fp16 and bf16 GELU tests (`test_fused_basis_gelu_tables_are_pytorchs_gelu_on_every_input`, `test_fused_basis_kernels_read_pytorchs_gelu_on_every_input`): 4 passed.
- No test ran over 40 s without progress in either static run (stall logger of the round 7 review).

Full run by directory (pass / fail / skip / xfail): active_learning 102/0/0/0, core 175/0/5/0, datapipes 1024/0/124/0, diffusion 7283/0/232/38, distributed 181/4/66/0, domain_parallel 51/0/2424/0, experimental 5607/29/536/1, mesh 8206/0/50/0, metrics 299/1/5/0, models 1540/9/131/8, nn 2015/0/144/0, optim 153/0/32/0, sym 15/0/0/0, utils 1087/1/107/0, other 0/0/6/0.

The 44 failures:
- **35 fail serially too, all recorded before:** TheRock torch 2.13 CPU BLAS, 23 (`test_isla_goldens` 13, `test_wigner` float64 10); port 12345 held on this host, 5 (`test_manager` x4, `test_means_var`); PyTorch float64 softmax, 2 (`test_tree_read_cuda_matches_cpu_float64`, pytorch#208337); hipBLASLt `BGRADB`, 4 (flare, geotransolver, transolver, GraphCast TransformerEngine tests); `test_isla_smooth_direction[fp32]`, 1 (open, needs an NVIDIA comparison).
- **9 pass serially:** 5 `checkpoint` tests that write `checkpoint.mdlus` in the shared cwd, 3 ISLA stream-timing tests, `test_device_time_times_the_stream_between_calls`. The earlier run had 5 failures of these kinds.
- CPU BLAS control, goldens and Wigner files with GPUs hidden: ROCm wheel 10 failed, 505 passed; MKL wheel 515 passed. Same as before.

### CUDA no-regression and CPU

`cuda-not-validated: no compiled code, so there is no nvcc build; no NVIDIA host used`. CPU A/B of the port's changed test files plus `test/models/diffusion` and `test/datapipes/healda` under the MKL wheel, GPUs hidden: base `c3410844` 855 passed, 7 failed; head 860 passed, 6 failed. I ran both trees at once, so their gloo tests collided on fixed ports (`EADDRINUSE`, 5 failures in each tree) and `test_unet_checkpoint[cpu]` hit the shared-cwd class in each. Rerun one tree at a time, all of those pass (gloo: base 13, head 17). The base's one other failure is `test_mesh_datapipe` without DALI, which the port turns into a skip. No CPU regression.

### Content checks

- `jargon.py --port physicsnemo` clean; `audit-commits` and `audit-clean` OK.
- README "AMD GPUs (ROCm)": its three commands, taken from the file, installed in a fresh venv, and `pip install .` from a checkout kept torch, torchvision, triton and Warp at the ROCm builds. Install only; no GPU run in that venv this time.

### Mistakes in this run, and what they affected

- The first dynamic run gave 17 passed because `torch_scatter` and `torch_sparse` were not rebuilt yet, so tests skipped. It was discarded and the whole shard rerun: 36 passed.
- The first CPU A/B had no OpenMP cap and put about 7300 threads on this shared host for up to 25 minutes (load average over 3000). Other jobs on the host may have been slowed between about 02:35 and 02:57 UTC. It was stopped and rerun with 4 threads per worker.
- A full run started while the dynamic shard was still running, for 26 s. It was stopped and started again after the shard ended.

### Questions for Jeff

1. **Run the NVIDIA comparison for `test_isla_smooth_direction[fp32]` now?** It failed again in all three runs here (2.825e-6, the value round 2 measured, against bounds of 2.67e-6 to 2.71e-6), and it is the one failure with no settled cause: the fused kernel's `frame_assign` gradient exceeds a bound that depends on the reference kernel's run-to-run error. Round 2 and its review asked for the comparison, and the review wants it settled before `pr-ready`. Recommendation: yes, one short H100 job on the Slurm cluster running that test six times. If CUDA is also near or over the bound, it is upstream's tolerance; if CUDA is well under it, we look at ROCm's float32 `exp` and `log` in that kernel.

## Lesson for moat-porting: cap OpenMP threads when pytest runs under xdist

Each xdist worker that imports torch starts one OpenMP thread per core, so `-n 8` on a 192-core host can run over 1500 threads, and two 16-worker CPU runs reached 7300 threads and a load average above 3000. `OPENBLAS_NUM_THREADS` does not limit this: PyPI's CPU torch uses MKL and OpenMP. Set `OMP_NUM_THREADS` to cores divided by workers. Under that cap a CPU comparison that had not finished in 9 minutes took 5:35 (with half the workers), and physicsnemo's full GPU run took 15:42, against 53:39 a day earlier without the cap; host load differed between those two days, so the cap is not the only cause. Also run two checkouts of one project in turn when its tests use fixed ports. (physicsnemo)
## Validation 2026-12-23 (linux-gfx1100)

Requested by Jeff Daily: the validator role on linux-gfx1100 at `a5efc2d547cc4345c8b0bcf6fd9347a0be28c889`, following the "Validation 2026-12-22 (linux-gfx1100)" recipe. Fleet job rx7900-20261222-182309, two AMD Radeon Pro W7800 48GB at PCI buses 0x46 and 0x26, dispatcher pin `HIP_VISIBLE_DEVICES=1,3` kept. `ulimit -c 0`, a timeout on every GPU run, one suite at a time on the GPUs, `PHYSICSNEMO_HALO_BACKEND` unset, `OPENBLAS_NUM_THREADS=8`.

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process**, because this host has the KFD SVM copy race (claude-shared plan `rocm-mi300x-host-copy-partial-write.md`): pageable copies then go through the runtime's staging buffer. The earlier runs in this file did not set it.

**Verdict: completed at `a5efc2d5`.** Both failures of the previous validation are fixed: the static shard runs with defaults and does not hang, and the two fp16 GELU tests pass. No remaining failure is the port's. Two of the ten static runs were slow, and one of those also failed a test on its own 30 s timeout; see "The slow static runs".

### Environment

- The round 7 review job's venv was copied (`cp -a`, a real copy: no shared inodes). The 151 text files naming that job were rewritten in the copy, `__pycache__` was dropped, and no text file or symlink in it names another job. torch `2.13.0+rocm10.2.0`, torchvision `0.28.0+rocm10.2.0`, triton `3.9.0+git0a6e13e6.rocm10.2.0`, Warp `1.17.0+rocm10.2.amd0`, ROCm 10.2.0; unchanged by everything below.
- Added to match the recipe: extras `datapipes-extras,uq-extras,sym`; and, built here for gfx1100 at the recipe's versions, hipMM 5.0.0 (needs `rocm-bindings-core` as well as `rocm-bindings-hip`), CuPy `8783b15e1`, apex `3f0b5b1`, TransformerEngine `5035366fa`, `torch_cluster` 1.6.3, earth2grid `8fdff5a`. All six work on the GPU. They were installed after the shards and before the full suite.
- Fork: fresh clone at `a5efc2d5`, `protect-fork` run; each suite ran from its own clone.

### Results

| run | `a5efc2d5` | `1e3ac3c3` (2026-12-22) | difference |
|---|---|---|---|
| link query, `probe.py`, 3 runs | PCIe (type 2) both ways, funcol, no rendezvous, no probe, no warning | - | |
| halo file, 5 runs | 4 passed, 8 skipped each | hung | fixed in rounds 5 to 7 |
| `--multigpu-static`, defaults, 10 runs | no hang. 9 runs: 1071 passed, 235 xfailed, 4 failed. Run 2: 1070 passed, 5 failed | hung with defaults; 1071 / 235 / 4 with funcol forced | the 4 are `test_knn_1dmesh` (upstream); the fifth is below |
| `--multigpu-dynamic` | 36 passed, 0 failed | same | |
| full `test/`, `-n 8` | 27692 passed, 43 failed, 3831 skipped, 47 xfailed | 27712 / 42 / 3835 / 47 | see below |
| `test_muon_distributed.py` | 46 passed, 32 skipped | same | gloo and nccl cases run separately |
| five capture files, `TORCH_BLAS_PREFER_HIPBLASLT=0` | 91 passed, 14 skipped | same | |
| `make doctest` | 432 passed, 32 skipped | same | |
| earth2grid-marked files (in the full run) | 176 passed, 3 skipped | same | |
| `test_halo_scatter_gloo.py`, GPUs hidden | 17 passed | 13 tests then | 4 new |
| `test_cluster_tree.py -k fresh_process` | 1 passed | - | new, round 7 |
| `test_function_spec.py` | 24 passed | - | |
| fp16 GELU, serially | 2 passed | 2 failed | fixed by `a8f40291` |
| Warp union-find, `test_contended_pairs_on_cuda_match_the_torch_loop`, 10 fresh processes | 10 of 10 passed | - | |
| certified walk, `ISLA_RUN_SLOW_TESTS=1` | 16 passed | same | |

In all 15 static and halo runs both ranks logged type 2 and only `-> funcol`, and the warning function was never called.

**Collected tests add up.** 31636 before, minus the 28 Muon tests that ran inside that full run and were kept out of this one, plus 5 new tests (4 gloo, 1 mesh), is the 31613 here. By directory: distributed +4, mesh +1 (8205 passed, 0 failed), optim lower by the Muon file. core, datapipes, diffusion, domain_parallel, metrics, nn, sym, utils and active_learning are identical. In models and experimental the totals match once 5 module-level skips, listed without a directory here, are counted back. ISLA directory: 1584 passed, 498 skipped, 18 failed (13 goldens, 2 softmax, 3 that pass serially).

**The 43 failures, rerun serially: 10 passed, 33 failed.** The 33 are the previous 35 without the two GELU tests, with the same errors:
- CPU BLAS of the TheRock torch 2.13 wheel (26): `test_isla_goldens` 13, `test_wigner` 10, deformer, strata, xdeeponet. Deferral `therock-torch-213-openblas-cpu-defects`.
- float64 softmax (2): `test_tree_read_cuda_matches_cpu_float64`. pytorch#208337.
- hipBLASLt BGRADB (5, `Unable to find any suitable algorithms`): flare, geotransolver, transolver, GraphCast `te_optims`, `test_flare_use_te_forward_backward`. Deferral `hipblaslt-bgradb-no-algorithm-small-dims`.
- Pass serially (10): seven checkpoint tests that write the same `checkpoint.mdlus` in the shared working directory, and three ISLA stream and memory tests (`test_isla_second_stream` 2, `test_isla_query_shared` 1). Which ones collide changes from run to run; it was 7 last time.

### The slow static runs

Runs 3 to 10 took 125 to 138 s. Run 1 took 548 s and run 2 took 442 s, with the reviewer's stall logger extended to cover garbage collection and process exit:
- **Run 1:** the tests took 210 s with the usual results. The rest was after the last test, in the `gc.collect()` calls of pytest's shutdown.
- **Run 2:** one such collection took 114.4 s, all of it CPU time, to free 15598 objects. Separately, the first `conv2d` of the process stalled (test time 103 s on rank 0, 115 s on rank 1), which exceeded the 30 s `pytest.mark.timeout` of `test_fsdp_only_forward[scalar_sigma]`: `Failed: Timeout (>30.0s)`. No value was wrong, and the test passed in the other nine runs.
- **A discarded run** between 2 and 3 showed a 102.1 s collection in the middle of the tests, inside a CPU-only mesh test. A stack from rank 0 was in the `__del__` of torch Inductor's compiled graphs (`torch/_inductor/output_code.py:709`). That run is not counted: my gdb left rank 0 stopped, and its peer then waited for it.

What this says:
- The time is not in the halo code, a collective or a test's own work. A collection can fall anywhere, so it could also explain the reviewer's 990 s run, whose time was lost inside the tests; that run had no such logging, so this is not shown.
- Unloading GPU code objects is not slow by itself: 0.25 ms each (200 modules, idle and after kernels).
- The host is the likely trigger, not proven. The load average was 40 to 75 during runs 1, 2 and the discarded one, partly from my own wheel builds, and fell from about 33 to 14 during runs 3 to 10. `GPU_PINNED_MIN_XFER_SIZE` and the extra packages were the same in all of them, so neither is enough to cause it.
- The root cause was not found.

### Gates

`jargon.py --port physicsnemo` clean (needs a local `main` in the fork clone), `audit-commits` OK, `audit-clean` OK, 0 commits behind upstream `main`, README ROCm section present. Every fork clone has no modified tracked file at `a5efc2d5`. `cuda-not-validated`: physicsnemo has no compiled code, and no NVIDIA host was used. Nothing was pushed to the fork.

**Not run:** `examples/minimal` (outside this request; 27 of 28 passed at `1e3ac3c3`), an XGMI host, NVIDIA. The runs were not wrapped in `timeit.sh`, so stats.jsonl has only the session.

### Additions to the stall logger

Append to the reviewer's `stall_plugin.py`:

```python
import atexit, gc
def pytest_unconfigure(config): atexit.register(lambda: w("atexit: first handler")); w("unconfigure")
_g = [0, 0]
def _gc(phase, info):
    if phase == "start": _g[:] = [time.time(), time.thread_time()]
    elif time.time() - _g[0] > 2: w(f"GC gen{info['generation']} {time.time()-_g[0]:.1f}s cpu {time.thread_time()-_g[1]:.1f}s collected {info['collected']} in {cur[0]}")
gc.callbacks.append(_gc)
```

### Questions for Jeff

1. **Are the two slow static runs acceptable for `completed` on gfx1100?** One of them failed a test on its 30 s timeout. Recommendation: yes. No run hung or gave a wrong value, eight runs in a row were normal once the host was quieter, and the time was lost outside the port's code. The gfx942 validator should load the extended logger so that a repeat is identified.

## Lesson for moat-porting: do not attach gdb with a timeout to a rank under test

`timeout 100 gdb -p <rank> -batch ...` on a ROCm PyTorch process can spend the whole timeout reading symbols. When the timeout killed gdb during the attach, the rank stayed in state `T` (stopped) and its peer waited in a collective, which looks exactly like a transport hang. Check `/proc/<pid>/status` for `State: T` before calling a wait a hang, and discard any run a debugger touched. Logging from inside the process is safer: a `gc.callbacks` timer, and `faulthandler.register(signal.SIGUSR1)` for stacks. Do not run heavy builds beside a run whose duration is being judged. (physicsnemo)
