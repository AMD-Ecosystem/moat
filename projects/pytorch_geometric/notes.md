# pytorch_geometric notes

## Intake screen (2026-12-21, upstream master 45d0d08, 2026-12-18)

Requested by a community member (christian-rauch) in port request https://github.com/AMD-Ecosystem/moat/issues/22, which names pyg-lib (request #21, MOAT project `pyg-lib`) as its build dependency.

Recommendation: **fork**, as a validate-lane project sequenced after `pyg-lib`. Decided by a person; the decline case is stated below.

### What it is

PyG (PyTorch Geometric), the graph neural network library: 24k stars, active (pushed 2026-12-19), not archived, version 2.9.0, Python >= 3.11. Upstream is `pyg-team/pytorch_geometric`, default branch `master`.

### Licence

- Top level: **MIT** (`LICENSE`, Copyright 2023 PyG Team). `utils/licenses.py check` reports MIT, tier 1. Recorded with `set-license-spdx pytorch_geometric MIT --evidence https://github.com/pyg-team/pytorch_geometric/blob/45d0d08c62e787291af7cb2e107930795e44481f/LICENSE`.
- Per file: `torch_geometric/distributed/event_loop.py` says it is based on alibaba/graphlearn-for-pytorch, "LICENSE: Apache v2" (permissive). `torch_geometric/graphgym/utils/LICENSE` is an empty (0-byte) file, a stray with no licence content; the directory is PyG's own code under the top-level MIT.
- No submodules, no vendored native code. `utils/licenses.py scan-nvidia agent_space/pyg-screen`: no NVIDIA proprietary licence text.
- Datasets carry their own licences (for example AirfRANS under ODbL); that concerns using the data, not contributing code.

### Viability and CUDA surface

**There is no CUDA source in this repository.** The tree is 1332 `.py` files plus docs; no `.cu`, `.cuh`, `.cpp` or `.h`, no extension build. The request form's "Has .cu/.cuh CUDA kernels in-tree" is not accurate for this repository: PyG's kernels live in the optional extension packages, which since pyg-lib 0.6.0/0.7.0 means pyg-lib (torch-scatter, torch-sparse, torch-cluster and torch-spline-conv are deprecated into it). This makes it a validate-lane project: build nothing, run the GPU tests on ROCm, fix what packaging or tests need, and update the install docs.

GPU-specific surface, all optional at runtime:

- `pyg-lib` (MOAT project `pyg-lib`, stage `screened`, fork exists): neighbor sampling, segment/grouped matmul, scatter, knn/radius/fps, spline. PyG falls back to pure-torch code without it for most ops, but the loader tests need a neighbor sampler. Optional, so not recorded in `depends_on`; the validator needs the pyg-lib port installed for meaningful coverage, so validation should follow pyg-lib's.
- `torch_geometric/nn/conv/cugraph/` (`CuGraphSAGEConv`, `CuGraphGATConv`, `CuGraphRGCNConv`) needs `pylibcugraphops` (RAPIDS, NVIDIA-only); `utils/map.py` uses `cudf` to accelerate `map_index` on GPU, with a CPU fallback; `distributed/` mentions cugraph. A planner question: whether ROCm-DS (hipGRAPH / hipDF) provides drop-in equivalents worth wiring, or these stay NVIDIA-only optional paths named as such.
- `profile/nvtx.py` uses `torch.cuda.nvtx`, which torch maps to roctx on ROCm (not checked here).
- Tests select GPUs through `torch.cuda.is_available()` (`withCUDA`, `onlyCUDA`, `withDevice` in `torch_geometric/testing/decorators.py`), which is true on ROCm torch, so the suite exercises ROCm without changes. 54 test files use those decorators (106 `withCUDA`, 47 `withDevice`, 19 `onlyCUDA`).
- `torch_geometric/typing.py` probes `pyg_lib.ops.segment_matmul` on the GPU at import under pytest and disables GMM/SEGMM if it raises, a workaround for older NVIDIA cards that would also hide a ROCm pyg-lib failure; the validator must check `WITH_SEGMM` is true rather than trust a green run.

Cheap GPU smoke on this host (linux-gfx1100, torch 2.16.0a0 ROCm 7.16 from the image, no pyg-lib or torch-scatter installed, one GPU pinned), from a shallow clone with the runtime deps installed into a scratch `--target` directory:

```
HIP_VISIBLE_DEVICES=2 PYTHONPATH=<deps>:<clone> python -m pytest -q -n 8 -rs -k cuda test/nn test/utils test/loader test/data test/transforms
```

Result: **140 passed, 55 skipped, 0 failed** in 17 s. Every skip is a missing optional package or the non-full test mode: neighbor sampler absent (30), `pyg_lib` (4), `torch_scatter` (5), `faiss` (7), `torch_frame` (1), `torch==2.3` (2), "Fast test run" (`FULL_TEST` unset, 4). This is a screen-level signal, not validation: no full suite, no `FULL_TEST=1`, no pyg-lib, one platform.

Dependencies on other MOAT projects: `pyg-lib` (optional at runtime, see above); `depends_on` left empty because nothing here builds against it.

### Duplicate effort

- Upstream PRs: `gh pr list --state all --search "hip OR rocm OR amd"` finds only #7143 (merged 2023-04, Looong01, "Add ROCm build instructions"), which added the README/docs pointer to pyg-rocm-build. No open ROCm PR, no `hip|rocm|amd` branch. Issue search finds no ROCm support request here (the request issue #711 is on pyg-lib).
- Upstream docs: README "ROCm Wheels" (README.md:453) and `docs/source/install/installation.rst:101` send ROCm users to the external Looong01/pyg-rocm-build repository.
- **Looong01/pyg-rocm-build** (community, 50 stars, latest release "PyTorch 2.14.*" 2026-09-20): ships `torch-scatter-rocm`, `torch-sparse-rocm`, `torch-cluster-rocm`, `torch-spline-conv-rocm` and `pyg-lib-rocm` wheels on PyPI and installs the stock `torch-geometric`. It is a build of the extension packages (pyg-lib from its unmerged PR #507, reviewed in the `pyg-lib` notes), not a change to this repository. Non-authoritative, single maintainer, not AMD.
- **remibourgerie/pyg_rocm_hpc** (1 star, 2026-07-31): extension wheels and install scripts for one Cray MI250X system. Not a port.
- No AMD-Ecosystem or ROCm-org repository or fork (`gh search repos --owner AMD-Ecosystem`, `--owner ROCm`: empty).

So no one, AMD or community, is working on this repository's ROCm support; the community effort is entirely at the extension layer, which MOAT already covers through `pyg-lib`.

### The case, both ways

For a fork: PyG is the user-facing package (24k stars against pyg-lib's 244), and today its docs tell ROCm users to use a third-party wheel repository. Once pyg-lib carries ROCm upstream, the deliverable here is small and concrete: full GPU suite (`FULL_TEST=1`) on wave64, wave32 and Windows with the pyg-lib port installed, fixes for any ROCm-specific test or packaging problem found, the `typing.py` probe checked, a decision on the cugraph/cudf optional paths, and an install-docs change stating ROCm support. It also gives the pyg-lib upstream PR the end-to-end evidence the maintainers asked for (their blocker there is AMD-side validation, not code).

For a decline (`not-a-target`): there is no CUDA code to port; the smoke already passes with no changes, and every GPU kernel PyG uses is in pyg-lib. If the only expected output is a docs line, it could be carried as part of the pyg-lib upstream work instead of as a separate project.

Recommendation is fork, sequenced after pyg-lib, because the full-suite validation and the docs change belong to this repository and its maintainers, and the cugraph/cudf question is real scope.

### Screen commands

```
python3 utils/port_request.py check pyg-team/pytorch_geometric     # already requested in moat#22
python3 utils/licenses.py check pyg-team/pytorch_geometric         # MIT tier 1
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/pyg-team/pytorch_geometric agent_space/pyg-screen
python3 utils/licenses.py scan-nvidia agent_space/pyg-screen       # clean
gh pr list --repo pyg-team/pytorch_geometric --state all --search "hip OR rocm OR amd"
gh api repos/pyg-team/pytorch_geometric/branches --paginate --jq '.[].name' | grep -iE 'hip|rocm|amd'   # none
gh search repos "pyg rocm"                                         # pyg-rocm-build, pyg_rocm_hpc
```
