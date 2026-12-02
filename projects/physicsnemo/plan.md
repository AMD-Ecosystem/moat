# physicsnemo plan

Planner run 2026-12-02 on linux-gfx942 (no GPU used, nothing built). The analysis is of upstream `main` at `07b1e7e065d8` (2026-12-02). The fork `AMD-Ecosystem/physicsnemo` `main` is at `67ad3797` (an older mirror), and it has no `moat-port` branch yet.

**Before a porter starts, jeff has to rule on Q1 (which Warp build is the dependency) and Q2 (the scope cut).** Both are written out with their options at the top of the 2026-12-02 planning section in `notes.md`.

## Project

- Upstream: https://github.com/NVIDIA/physicsnemo, default branch `main`, Apache-2.0. The package is `nvidia-physicsnemo`, version in `physicsnemo/__init__.py`.
- Fork: https://github.com/AMD-Ecosystem/physicsnemo (`fork_default_branch` `main`, the mirror).
- Kind: a validation project (jeff's 2026-11-23 adoption ruling). NVIDIA-owned. The fork is the deliverable, plus at most one small documentation PR upstream, which jeff approves like any other upstream write.
- Required gates: `wave64` and `wave32`. `windows` is waived (jeff, 2026-11-12: upstream documents only Linux backends).

## Existing AMD support

None. Upstream has no ROCm documentation, extra, index or CI. There are no ROCm issues or PRs, and there is no AMD or community fork (intake, rechecked against the tree today). The only HIP awareness in the tree is incidental: `physicsnemo/experimental/models/isla/_fused_read.py:81,577,611` drops Triton's `maxnreg` launch option when `torch.version.hip` is set ("ROCm's Triton has no maxnreg"). Decision: a full validation port on our fork. Nothing exists to build on, and there is no AMD effort to defer to.

The real GPU porting lives in the dependencies, not here:
- Warp (`warp-lang>=1.17.0`, a hard install dependency; `uv.lock` pins 1.17.0). This is the gate. See Q1.
- PyTorch `>=2.13` (`uv.lock` 2.13.0): ROCm wheels.
- Triton: ships with ROCm PyTorch.

No mechanical-port-versus-AMD-native-rewrite decision comes up. physicsnemo carries no CUDA C++, and its Warp and Triton kernels are compiled for the target by those JITs.

## Build classification

`python` (pure Python, hatchling). `pyproject.toml` `[build-system] requires = ["hatchling>=1.32.4"]`, `[tool.hatch.build.targets.wheel] packages = ["physicsnemo"]`. The tree has no `setup.py`, no CMake, no `.cu`/`.cuh`/`.cpp`, and no `cpp_extension`/`load_inline`. Recorded with `set-ext-type physicsnemo python`.

## Port strategy

There is neither a compat header nor a hipify step. This is a validation port: install physicsnemo from the fork over a ROCm PyTorch and the ROCm Warp wheel, run upstream's pytest suite on wave64 and wave32, and fix what fails, in the right place:
- a Warp HIP defect is fixed in the Warp port, not here;
- a physicsnemo assumption that only holds on CUDA (`torch.version.cuda` arithmetic, compute-capability gates, missing tolerance for a ROCm numerical difference) is fixed on the fork's `moat-port`, gated on `torch.version.hip` so the CUDA path keeps its behavior;
- an optional backend with no ROCm build is skipped by upstream's own `requires_module`/`importorskip` machinery and recorded as a gap (Q2), not patched around.

Packaging: upstream's uv extras (`cu12`, `cu13`, `natten-cu12/13`, `transformer-engine-cu12/13`) pin CUDA torch indices in `[tool.uv.sources]`. A bare install takes torch from PyPI, which on Linux is the CUDA build. The ROCm route is therefore a documented install, as follows. Install the ROCm torch wheel from the ROCm index first, then the ROCm Warp wheel from the release it is published under, then physicsnemo with `--no-deps` plus its pure-Python requirements, or with pip's resolver once torch and warp are already satisfied. That procedure goes into a ROCm install section of the README on the fork. It is also the candidate for the single upstream docs PR (Q3).

## CUDA surface inventory

`utils/surface.py generate` finds no CUDA files and no CMake components (the tree is pure Python). The surface below is hand-enumerated and written into `surface.json` as components.

**Warp kernels** (JIT-compiled by Warp; correctness is Warp's HIP backend plus physicsnemo's use of it). `import warp` appears in 97 package files, and `wp.from_torch` in 355 places. Interop is `wp.from_torch`/`wp.to_torch`, `wp.stream_from_torch` (1), `wp.ScopedStream` (3) and `wp.init()` at module import (many). Features used: `wp.Mesh` (BVH queries, ray casts, closest point), `wp.HashGrid`, `wp.tile`/`wp.tile_sum`/`tile_atomic_add`/`tile_min`/`tile_max` (`experimental/nn/symmetry/fused_norm_kernels.py`, 20 sites), atomics. Unused: no `wp.Texture*`, `wp.Volume`, `wp.fem`, `wp.sparse` or capture API. That matters because device textures were the historic HIP gap in Warp.
- `physicsnemo/nn/functional/`: derivatives (uniform and rectilinear grid gradient, divergence, curl, Laplacian; mesh Green-Gauss and LSQ gradients), geometry (SDF, deform/shrinkwrap/sobolev, farthest-point sampling, Poisson-disk sampling, mesh-to-voxel fraction, ray-mesh intersect, remeshing), interpolation (grid-to-point, point-to-grid), neighbors/radius_search, rendering (isosurface, LIC, mesh raycast, point cloud, scalar/vector-to-RGBA, volume, wireframe).
- `physicsnemo/mesh/` (spatial BVH queries, generators, utilities, union-find components), `physicsnemo/models/figconvnet`, `physicsnemo/domain_parallel/shard_utils`, `physicsnemo/datapipes/benchmarks/kernels`, `physicsnemo/core/function_spec.py` (backend dispatch), `physicsnemo/experimental/{models/isla, nn/shell_contact, nn/symmetry}`.

**Triton kernels** (about 75 `@triton.jit`, all under `physicsnemo/experimental/`): `models/isla/{_geometry_fast,_fused_basis,_fused_read,_geo_kernel,_triton}.py`, `models/healda/kernels/{obs_tokenizer_film,pixel_attention}.py`, `datapipes/healda/transforms/obs_features{,_ext}.py`, `models/deformer/fused_knn_attention.py`.

**PyTorch CUDA runtime surface:** `torch.cuda.graph`/CUDA-graph capture (`physicsnemo/utils/capture.py` StaticCapture and 57 package files that mention graphs), `torch.compile` (463 sites), AMP with a bf16 check (`capture.py:115` `torch.cuda.is_bf16_supported()`), `get_device_properties().multi_processor_count` (isla `_fused_basis.py:450`, healda `obs_tokenizer_film.py:820`), `total_memory` (`models/globe/field_kernel.py:103`), and NCCL as the default distributed backend (`physicsnemo/distributed/manager.py:323,659`; `domain_parallel/shard_utils/halo_scatter.py:343` tests the backend name for "nccl", which RCCL also reports).

**Optional backends** (imported behind `check_version_spec`/`requires_module`):

| Backend | Used by | ROCm route |
|---|---|---|
| `transformer_engine` | 17 package files, 14+8 test files | ROCm/TransformerEngine (MOAT disposition: ported-elsewhere) |
| `apex` | fused layers and optimizers, 22 test files | ROCm/apex |
| `natten` | neighbourhood attention models, 16 test files | none; MOAT `cant-port` (CUTLASS/CuTe) |
| `cuml`, `pylibraft`, `rmm` | `nn/functional/neighbors/knn/_cuml_impl.py`, `utils/memory.py` | RAPIDS; ROCm-DS owns it (MOAT disposition: ported-elsewhere) |
| `cupy` | `utils/memory.py`, mesh topology, datapipes, histogram | ROCm/cupy (MOAT `cupy`, review-passed) |
| `nvidia.dali` | `datapipes/climate/*`, `datapipes/cae/*` | rocAL (MOAT DALI disposition) is not a drop-in; gap |
| `nvfuser` | `nn/module/{_nvfuser_compat,fused_silu}.py`, `gnn_layers/mesh_graph_mlp.py` | none; the code has a PyTorch fallback |
| `torch_geometric`, `torch_scatter`, `torch_cluster`, `torch_sparse` | GNN models and layers, 39+ test files | pyg-rocm-build wheels or build from sdist (cuda-to-rocm strategy-b-torch.md) |
| `dgl` | legacy GNN paths, 5 test files | ROCm DGL builds; upstream is migrating to PyG (`examples/dgl_to_pyg_migration.md`) |
| `earth2grid` | HEALPix models (DLWP-HEALPix, healda), 33 test markers | NVlabs/earth2grid has a 2-file `.cu` HEALPix-padding extension; no ROCm build; unclaimed in MOAT |
| `onnxruntime`/TensorRT | `nn/module/fft.py` and `fourier_spectral/fft.py` ONNX export, `test/common/inference.py` | ORT ROCm/MIGraphX EP; TensorRT none |
| `nvtx` | hard dependency, 11 files | pure-Python package, a no-op without NVIDIA tools; installs fine |

## Risk list

1. **Warp >= 1.17 on ROCm (gate).** MOAT has validated Warp release lines only for 1.14 and 1.15 (both `review-passed`, wheels `1.14.0+rocm10.2.N` / `1.15.0+rocm10.2.N`). The `warp` development-line project that physicsnemo depends on is still `unclaimed`. Upstream Warp is at v1.20.0. Q1.
2. **ROCm SDK coherence.** The MOAT Warp wheel depends on `rocm>=10.2,<10.3` (the pip SDK). The ROCm torch wheel installed beside it must use the same ROCm SDK, or two HIP runtimes are loaded into one process. The validator records the torch wheel, the warp wheel and `rocm` versions.
3. **Warp wave32 tiles.** `fused_norm_kernels.py` uses Warp tile reductions. Wave32 tile correctness was a defect in AMD's own 1.13 Warp (`WP_TILE_WARP_SIZE` 64 everywhere) that MOAT's 1.14 line fixed. The wave32 gate exercises it here.
4. **Compute-capability gates read as NVIDIA SM numbers.** `experimental/models/isla/_geo_kernel.py:661-693` `_blackwell()` is `get_device_capability()[0] >= 10`. ROCm torch reports the gfx major there (gfx942 -> 9, gfx1100 -> 11, gfx1201 -> 12), so RDNA3/RDNA4 take the Blackwell launch tuning (smaller BLOCK_N, 1 warp) while CDNA takes the generic tuning. Outputs are documented as tuning-independent, so this is a performance and LDS-fit question, not correctness. The porter checks it on wave32, and if it matters, gates it on `torch.version.hip is None`.
5. **`torch.version.cuda` arithmetic.** `test/experimental/models/isla/test_isla_tree_read.py:2969` does `int(torch.version.cuda.split(".")[0])`, which is an `AttributeError` on ROCm (`torch.version.cuda` is `None`). This is a certain fork fix: guard it with `torch.version.cuda is not None`.
6. **Triton on ROCm.** About 75 kernels with `num_warps` tuned for 32-lane warps (wave64 doubles the threads per program), `maxnreg` already dropped on HIP, `enable_fp_fusion=False` paths, and bit-exactness asserts against PyTorch (`test_isla_tree_read.py:2960-2970`). Expect tolerance or exactness failures here. A fix is a `torch.version.hip`-gated tolerance, never a looser CUDA bound.
7. **Numerical tolerances.** In the diffusion, FNO/AFNO (cuFFT -> hipFFT through torch) and Warp derivative tests, AMD hardware differences are handled with ROCm-gated tolerances, per the standing rule.
8. **CUDA graphs** (`StaticCaptureTraining/Evaluate`): HIP graph capture via ROCm torch. Watch for capture-unsafe allocations, and for warp launches inside a torch capture (Warp's HIP mempool-under-capture lesson from the 1.15 port).
9. **Distributed shards** (`--multigpu-static`, `--multigpu-dynamic`, `test/distributed`, `test/domain_parallel`): RCCL. `halo_scatter.py:327-343` uses a symmetric-workspace rendezvous check (torch symmetric memory) that may be unavailable on ROCm and must fall back. These need two GPUs, which an exclusive two-GPU allocation on a multi-GPU host provides.
10. **Data-dependent tests** skip without `--nfs-data-dir`/`TEST_DATA_DIR` (`make get-data` pulls the CI data repo). The validator fetches the data if the target is reachable, and otherwise records those tests as skipped for missing data, separately from ROCm skips.

## File-by-file change list (expected; the porter confirms each against a real run)

On `moat-port` of AMD-Ecosystem/physicsnemo, cut from the mirror after it is fast-forwarded to upstream's tip:
1. `test/experimental/models/isla/test_isla_tree_read.py:2969`: guard the `torch.version.cuda` major-version check (risk 5).
2. `physicsnemo/experimental/models/isla/_geo_kernel.py:661-665`: only if the wave32 run shows a fit or performance problem, keep `_blackwell()` false on HIP (risk 4).
3. ROCm-gated tolerances in the tests the GPU runs actually fail on numerics (risks 6 and 7). Each one gets the measured error recorded in `notes.md`.
4. Any CUDA-only assumption the runs uncover in the package (an `"nccl"`-only backend check, a `torch.cuda` property missing on HIP, a symmetric-memory fallback), each gated on `torch.version.hip` with the CUDA path unchanged.
5. `README.md`: a short "ROCm" install subsection (ROCm torch index, ROCm Warp wheel, then physicsnemo), the material for the possible upstream docs PR (Q3).
6. No change to `pyproject.toml` or `uv.lock` unless jeff rules otherwise (Q3): an upstream `rocm` extra would have to name a Warp wheel index that NVIDIA does not host.

Warp-side defects found here go to the Warp project that produced the wheel, with a reproducer, and are not patched in physicsnemo.

## Build commands

There is nothing to compile. The environment for a validator (job venv, not the shared image):
```
python -m venv "$VENV" && . "$VENV/bin/activate"
pip install --index-url <ROCm torch index for the host's ROCm> "torch>=2.13" torchvision
pip install <ROCm warp-lang wheel, version per Q1>
git clone -b moat-port https://github.com/AMD-Ecosystem/physicsnemo && cd physicsnemo
pip install -e ".[nn-extras,model-extras,datapipes-extras,mesh-extras,uq-extras,sym]" --group dev
python -c "import torch, warp as wp; print(torch.__version__, torch.version.hip, wp.__version__); wp.init(); print(wp.get_cuda_devices())"
```
Then add the optional ROCm backends in scope after Q2: ROCm TransformerEngine and ROCm apex (built from their ROCm repos), PyG wheels (`torch_geometric`, plus `torch_scatter`/`torch_cluster`/`torch_sparse` from pyg-rocm-build or built from sdist), and ROCm CuPy. If `pip install -e` would replace the ROCm torch or warp, install with `--no-deps` and the pure-Python requirements list instead (record which).

## Test plan

The GPU gate is upstream's pytest suite, `test/`: 574 test files in `active_learning core datapipes diffusion distributed domain_parallel examples experimental mesh metrics models nn optim sym utils`. Upstream's runner is `make pytest` (`coverage run ... -m pytest --ignore-glob=*docs* --ignore-glob=*examples*`). The `cuda` marker tests run when `torch.cuda.is_available()`, which ROCm torch satisfies.

Per gate platform (wave64: linux-gfx942 or gfx950 or gfx90a; wave32: linux-gfx1100 or gfx1201):
```
utils/timeit.sh physicsnemo test -- python -m pytest test/ --ignore-glob='*docs*' --ignore-glob='*examples*' -p no:cacheprovider -rfEs --timeout=1800 -q
```
Then, on a host with two exclusive GPUs, the multi-GPU shards:
```
python -m pytest test/ --multigpu-static -m multigpu_static -rfEs
torchrun --nproc_per_node=2 -m pytest test/ --multigpu-dynamic -m multigpu_dynamic -rfEs
```
Plus `make doctest` (`--doctest-modules physicsnemo/`, excluding internal, experimental and onnx paths), and the `examples/minimal` scripts that need no external dataset (Warp neighbor list, mesh, datapipes, guardrails, ShardTensor examples, UQ) as a supplementary smoke run.

Record pass, fail and skip counts per test directory. Classify every skip as missing optional backend (by name), missing data, needs N GPUs, or ROCm skip (a new ROCm skip needs a reason in `notes.md`). The bar: no failures outside recorded, jeff-ruled gaps.

CUDA no-regression: physicsnemo has no compiled code, so there is no nvcc compile. Every fork change is `torch.version.hip`-gated or test-only. The CUDA check is to run the changed test files on an NVIDIA host (V100 Slurm `srun`, bounded) against the CUDA torch and upstream `warp-lang`, or to record `cuda-not-validated: <reason>` if no CUDA environment with torch>=2.13 can be had.

CPU regression: the same suite with `CUDA_VISIBLE_DEVICES=`/`HIP_VISIBLE_DEVICES=` hidden must not lose CPU tests (the `cuda` marker skips cleanly).

## Open questions

These are listed with their options in `notes.md` (2026-12-02 planning section).
- **Q1 (blocking):** which ROCm Warp satisfies physicsnemo's `warp-lang>=1.17.0`, and therefore what `depends_on` should name.
- **Q2 (blocking, scope):** which optional backends and which parts of the tree the gate covers, and which are recorded gaps.
- **Q3 (not blocking the porter):** the upstream deliverable: a README-only docs PR, a `rocm` extra in `pyproject.toml`, or nothing upstream.
