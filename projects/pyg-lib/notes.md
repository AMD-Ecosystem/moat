# pyg-lib notes

## Intake screen (2026-12-03, upstream main 3270999)

Recommendation: **fork** (adopt as a normal port). jeff had already ruled he wants pyg-lib adopted; this screen is the record and the case.

### What it is

pyg-lib is PyG's low-level C++/CUDA op library (sampling, hash map, grouped/segment matmul, and since 0.6.0/0.7.0 the kernels of the retired torch-cluster, torch-spline-conv and torch-scatter). It ships abi3 wheels, requires Python >= 3.11, and releases roughly every two months: 0.6.0 2026-03-25, 0.7.0 2026-06-05, 0.8.0 2026-07-21, 0.9.0 2026-09-04, 0.10.0 2026-12-04 UTC (torch 2.15). Upstream is active (pushed 2026-12-04), not archived, 244 stars.

### Licence

- Top level: **MIT** (`LICENSE`, Copyright 2022 PyG Team). GitHub reports NOASSERTION because the MIT text is followed by a paragraph noting that `pyg_lib/csrc/ops/cpu/radix_sort.h` is Meta/Intel code under BSD (`LICENSE_radix_sort`, the FBGEMM BSD-3-Clause text). Recorded with `set-license-spdx pyg-lib MIT --evidence https://github.com/pyg-team/pyg-lib/blob/32709998013d479af8c2f7b786c906e090993079/LICENSE` (tier 1).
- Per-file in the main tree: `radix_sort.h` BSD-3-Clause (Meta, Intel); `ops/cpu/utils/KDTreeVectorOfVectorsAdaptor.h` BSD (Jose Luis Blanco). Both CPU-only and permissive.
- Submodules (cloned recursively, shallow): `third_party/cutlass` BSD-3-Clause (NVIDIA, SPDX header in LICENSE.txt), `third_party/cuCollections` Apache-2.0, `third_party/cccl` Apache-2.0 and Apache-2.0 WITH LLVM-exception, `third_party/parallel-hashmap` Apache-2.0, `third_party/METIS` Apache-2.0 (U. Minnesota). No unlicensed submodule.
- `python utils/licenses.py scan-nvidia D:/Develop/moat/agent_space/pyg-lib-screen` (recursive walk, submodules included): **no NVIDIA proprietary licence text**.
- Scope: this clears contributing a fix upstream. A port may add ROCm submodules or deps; PR #507 adds `ROCm/hipCollections` (Apache-2.0) and `ROCm/libhipcxx` (GitHub NOASSERTION, not read here; read it if the port adopts it).

### Viability

Genuine CUDA: 17 files (`.cu`/`.cuh`) under `pyg_lib/csrc/{ops,classes,sampler}/cuda/`, built only under `WITH_CUDA` (CMake `enable_language(CUDA)`; `setup.py` sets it from `torch.cuda.is_available()`). There is no HIP build path on main. Two NVIDIA-library dependencies have no direct ROCm build:

- `ops/cuda/matmul_kernel.cu` (grouped_matmul / segment_matmul) uses **CUTLASS** grouped GEMM. Needs hipBLASLt grouped GEMM, rocBLAS/hipBLAS per-group or batched GEMM, Composable Kernel, or plain kernels.
- `classes/cuda/hash_map.cu` uses **cuCollections** `cuco::static_map`. Options: ROCm/hipCollections (active, Apache-2.0) or an ATen sort + binary-search map.
- Thrust/CUB/libcudacxx come from the `cccl` submodule; on ROCm these are rocThrust/hipCUB/libhipcxx.

Some ROCm awareness is already in tree, inherited from torch-scatter: `ops/cuda/shuffle.cuh` has a `#ifdef USE_ROCM` 64-bit `warp_mask_t` and unsync `__shfl_*` shim, and `spline_kernel.cu` has a `USE_ROCM` guard. `segment_coo_kernel.cu` and `segment_csr_kernel.cu` define `FULL_MASK 0xffffffff` for `__shfl_*_sync`, which the planner must check on wave64. No PTX/asm, textures, or curand found by grep.

Tests: pytest suites under `test/ops` (matmul, scatter, segment_coo/csr, cluster, fps, knn, radius, spline, ...) and `test/classes` (hash_map, neighbor_sampler), plus C++ tests under `test/csrc`.

Dependencies on other MOAT projects: **none** (torch only; `depends_on` left empty). Related dispositions: `rusty1s/pytorch_scatter`, `pytorch_cluster` and `pytorch_sparse` were skipped as already supported upstream (merged hipify paths). Their kernels moved into pyg-lib without that ROCm build path, so the PyG stack's upstream ROCm support ended when those repos were deprecated; pyg-lib is where the gap now lives.

### Duplicate effort (central to this screen)

No AMD-Ecosystem or ROCm-org repository or fork of pyg-lib (`gh search repos pyg --owner AMD-Ecosystem` and `--owner ROCm`, plus the upstream fork list filtered for AMD/ROCm: all empty). No upstream `hip|rocm|amd` branch. pyg-lib's own README and docs mention neither AMD nor ROCm; pytorch_geometric's README and `docs/source/install/installation.rst` point ROCm users to Looong01/pyg-rocm-build. Two open community PRs and one issue:

**PR #507** (Looong01, "Add AMD GPU ROCm/HIP backend", opened 2025-08-15, 42 commits, last commit eaa748a 2026-08-21 "Update & fix bug", head on the author's `master`). State on 2026-12-03: `mergeable=CONFLICTING`, `mergeStateStatus=DIRTY`, `reviewDecision=REVIEW_REQUIRED`, no reviews. Its merge base is upstream 6a12d8f (2026-08-19); main is 23 commits ahead, and 0.9.0 and 0.10.0 have shipped since. 27 files, +6106/-28. What it does:

- Adds a **parallel `rocm/` tree**: a hand-hipified `.hip` copy of every CUDA kernel (`ops/rocm/*.hip`, `classes/rocm/hash_map.hip`, `sampler/rocm/random_walk_kernel.hip`, its own `atomics.cuh`, `shuffle.cuh`, `utils.cuh`), about 5,900 lines duplicated from `cuda/`. Every later upstream CUDA fix must be applied twice; open PR #718 (segment_csr kernels silently dropping rows, 2026-08-20) touches `cuda/segment_csr_kernel.cu` only and would leave the ROCm copy wrong. This is the opposite of a minimal port that preserves one source path, and it is the shape a maintainer with no AMD hardware is least able to accept.
- CMake: a `WITH_ROCM` option that **forces `CMAKE_C/CXX_COMPILER` to `/opt/rocm/bin/hipcc`** before `project()` and requires hipBLASLt, rocBLAS, rocPRIM, rocThrust, Composable Kernel and a libhipcxx in a submodule; adds submodules `ROCm/hipCollections` and `ROCm/libhipcxx`. Linux only (its README says so).
- **Matmul is covered, not stubbed:** a Composable Kernel `DeviceGroupedGemm_Xdl` path (fp16/bf16) with an ATen-matmul fallback, switched by `PYG_ROCM_MATMUL_USE_CK` / `PYG_ROCM_MATMUL_REQUIRE_CK` env vars. Problems: (1) **fp32 inputs are converted to bf16 (then fp16 as a second try) and run through CK by default**, a silent precision downgrade; the test compensates by raising the ROCm fp32 tolerance from `atol=1e-4` to `atol=5e-2, rtol=5e-2`. (2) Its comments say the CK kernel's `has_main_k_block_loop=false` path "can produce silently wrong results for certain M/N/K combinations", worked around by zero-padding K and N and launching each group separately, which removes the point of a grouped GEMM. (3) XDL instances need MFMA (CDNA) hardware; RDNA (our wave32 and Windows gates) always takes the ATen fallback with warnings.
- Hash map via hipCollections `static_map` in the copied `hash_map.hip`.
- Unrelated churn: `setup.py` sets `MAX_JOBS` to `cpu_count()` globally and adds a `PYG_LIB_VERSION_TAG` post-release version scheme commented (in Chinese) as fed by the author's `build.sh`; `CHANGELOG`; 100 README lines of ROCm install text pointing at pyg-rocm-build. Test edits leave dead `if/elif/else: pass` blocks and drop the CUDA bf16 skip.
- Author's evidence: full pytest and benchmark logs posted 2026-02-14 (one Linux host, ROCm 6.x) and "Have Updated to v0.8.0" on 2026-07-06. The same code ships as `pyg-lib-rocm` wheels from Looong01/pyg-rocm-build (latest release "PyTorch 2.14.*", 2026-09-20, 50 stars).

**PR #552** (mcgrof, "feat: add HIP/ROCm support for AMD GPUs", 2025-12-16, 2 commits, body says "Generated-by: Claude AI", tested ROCm 6.2/6.4 with torch 2.6). `CONFLICTING`/`DIRTY`, no review. 7 files, +393/-3: compiles the existing `.cu` files as HIP via CMake with compatibility macros (the right structural shape), rocBLAS per-group GEMM for matmul, an ATen sort + binary-search hash map instead of hipCollections. It predates the torch-scatter/cluster/spline kernel moves (0.6.0/0.7.0), so it covers only a fraction of today's CUDA sources. mcgrof posted a comparison table on #507 asking the maintainers which approach they prefer; no answer.

**Issue #711** (christian-rauch, 2026-07-28, "ROCm support"): asks the maintainers to merge #507; no maintainer reply.

**Maintainer position** (akihironitta on #507, 2025-09-20): happy to support ROCm but "would need to have CI set up for this"; they have no AMD GPUs, are a very small team, and do not see maintaining ROCm builds as feasible "unless, e.g., AMD team can provide assistance". The upstream blocker is therefore not code alone but test coverage and someone accountable for ROCm. Neither PR has addressed it, which is why both sit unreviewed.

### Assessment: what building on #507 means concretely

#507 is the more complete and user-proven effort (it covers every op and has real users through pyg-rocm-build), so we should not open a competing third PR from scratch. It is not sound to merge as it stands: the parallel hipified tree, the fp32-through-bf16 default, the CK correctness workarounds, the forced hipcc compiler and Linux-only build, and the unrelated setup.py changes would each draw rejection, and it no longer applies to main. #552 has the right shape (one source tree, HIP compiled from `.cu`) but is a small, stale subset.

Recommended path:

1. Port on our fork from current main in #552's shape (single source tree; the existing `.cu` files compiled as HIP, no copied `rocm/` directory), reusing #507's correct pieces: hipCollections for the hash map (or #552's ATen map if the dependency is unwanted), its API mappings and atomics where they are needed, its build-dependency list.
2. Matmul keeps the dtype contract: fp32 stays fp32 (hipBLASLt grouped GEMM or rocBLAS/hipBLAS per-group or batched GEMM, which work on CDNA and RDNA alike); a CK or hipBLASLt fast path for fp16/bf16 only where verified correct for all shapes. No env-var behavior switches, no fp32 tolerance loosening.
3. Validate on all three gates (wave64, wave32, Windows) with the full pytest suite and the C++ tests; check the `FULL_MASK` shuffles in segment_coo/csr on wave64.
4. Upstream, coordinate rather than compete: before anything is published, a person comments on #507 (and #711) offering to combine efforts, either our branch landing as the successor to #507 with Looong01 credited as co-author, or a fresh PR that states it supersedes #507/#552 with their agreement. The same comment should answer the maintainers' real blocker: AMD-side validation evidence per release and whatever CI help AMD can commit to (that commitment is a person's call).
5. pyg-rocm-build is the de facto distribution channel today; whether MOAT ROCm wheels for pyg-lib would duplicate it is a question for the wheel-hosting program, not for the port.

This is a coordination question, not a race: Looong01 has 15 months in this and ships wheels; mcgrof asked to be told which approach the maintainers want. Neither is an AMD team effort.

### Screen commands

```
python utils/licenses.py check pyg-team/pyg-lib            # UNPARSED (NOASSERTION)
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/pyg-team/pyg-lib agent_space/pyg-lib-screen
python utils/licenses.py scan-nvidia D:/Develop/moat/agent_space/pyg-lib-screen   # clean
gh pr list --repo pyg-team/pyg-lib --state open --search "hip OR rocm OR amd"     # #507, #552 (+#718 unrelated)
gh pr view 507 --repo pyg-team/pyg-lib --json files,mergeable,mergeStateStatus,reviewDecision,commits
git fetch origin pull/507/head:pr507 pull/552/head:pr552   # diffs read in agent_space/pyg-lib-507
```

## Ruling: PyG's suite is part of this port's validation (2026-12-22, Jeff Daily)

The intake queue row for pyg-team/pytorch_geometric (port request AMD-Ecosystem/moat#22) was answered by folding it into this project: PyG gets no MOAT project of its own (disposition `other`, data/dispositions.json). So every validator for pyg-lib also runs PyG's GPU test suite (`torch_geometric` installed from source at a recorded commit, `pytest` on its CUDA-marked tests with our pyg-lib wheel installed) and records the counts beside pyg-lib's own tests. PyG's ROCm install docs (which point to Looong01/pyg-rocm-build) are revisited once this port's ROCm support is merged into pyg-lib upstream.

Context for the planner: Looong01/pyg-rocm-build (no licence file, one maintainer) ships Linux-only ROCm wheels of pyg-lib 0.8.0 (built from the unmerged #507), torch-scatter, torch-sparse, torch-cluster and torch-spline-conv on PyPI as `*-rocm` packages; its last release (2026-09-20) targets torch 2.14, while upstream pyg-lib is at 0.10.0 for torch 2.15.
