# spconv notes

Earlier screens (seven, 2026-06 to 2026-08, ending in the 2026-08-20 decline) are in
history: `git show 2cc3927f97db:projects/spconv/notes.md`.

## Decisions

- 2026-08-20, Jeff Daily: declined as `already-supported` (spconv-triton). Recorded in
  `data/dispositions.json`, since cleared.
- 2026-11-20, Jeff Daily: "Decision: adopt spconv". Disposition cleared with
  `triage.py unskip` (`data/decisions.jsonl`; commit "dispositions: clear the spconv
  decline").
- 2026-11-23, Jeff Daily: "port/spconv: Option A: delete the old branch." The retired
  `origin/port/spconv` (`683d9b93`, no project folder; its only unique content was the
  cleared skip entry) was deleted from the remote by jeff's session, and this record was
  scaffolded fresh from main without `--force`.
- 2026-11-23, Jeff Daily: "Decision: the existing AMD-side spconv work -- Option A". Proceed with this port independently of `ZJLi2013/spconv_rocm` and `ZJLi2013/cumm-rocm`; do not build on that rewrite, and do not publish under their package names (`cumm-rocm`, `spconv-rocm`): use names per ROCm major such as `cumm-rocm7` and `spconv-rocm7`. The planner does not wait on any contact with them; a heads-up, if any, is jeff's own.
- 2026-11-23, Jeff Daily: cumm licence cleared with a condition (recorded on `port/cumm`): the port must not modify the four GPL-headed nvrtc files; a hipRTC path goes in new files. ccimport declined as already supported (PyPI, no fork).
- 2026-11-23, Jeff Daily: scope ruling "Option B". The port is not complete until an AMD matrix-instruction kernel family (MFMA and WMMA, for fp16 and bf16) exists beside the plain kernels, as with Quest prefill. No pull request, review page or wheels before then; the planner plans both families.

## Intake -- 2026-11-20 to 2026-11-23, linux-gfx942 (fleet job, headless)

Recommendation: **FORK** (adoption already ruled by jeff). Upstream:
https://github.com/traveller59/spconv, default branch `master`, screened at
`263d6b474` (2024-12-15; still the head on 2026-11-23). Hard build dependencies
cumm (fork recommended) and ccimport (no fork recommended; consumed unmodified), both
screened the same day on their own `port/` branches.

### Why the record was late

On 2026-11-20 `scaffold traveller59/spconv` refused (`spconv is already claimed:
port/spconv exists on the remote`), `retire-branch spconv` refused (`no record for
spconv can be read`), and merging main into the old branch conflicted in
`data/dispositions.json` with the old skip entry on the branch side. The screen was kept
in cumm's notes until jeff's 2026-11-23 ruling above; it is moved here verbatim apart
from headings, tense and a
fuller pointer to the study.

### Licence -- Apache-2.0 (with one BSD-3-Clause file), tier 1

    python3 utils/licenses.py check traveller59/spconv             # Apache-2.0, tier 1
    python3 utils/licenses.py scan-nvidia agent_space/spconv-screen  # clean

At `263d6b474` (2024-12-15), 160 files, no submodules, `LICENSE` the only licence file;
headers are `Copyright 2019-2022 Yan Yan` + Apache-2.0. Recorded
`Apache-2.0 AND BSD-3-Clause` with evidence
https://github.com/traveller59/spconv/blob/263d6b474/LICENSE. Exceptions:

| path | licence | compiled/shipped? | port modifies? |
|---|---|---|---|
| `spconv/pytorch/identity.py` (10 lines) | "Copyright 2016-present, Facebook, Inc." with a pointer to "the LICENSE file in the root" -- copied from facebookresearch/SparseConvNet, whose LICENSE is BSD-3-Clause | shipped (Python) | no |
| `spconv/csrc/sparse/all.py:1159` | Stack Overflow popcount snippet (CC BY-SA by origin) | compiled | no |

Binary files: `docs/spconv2_algo.pdf`, `example/libspconv/benchmark-pc.jarr`,
`test/data/benchmark-pc.npz`, `test/data/test_spconv.pkl` (test data and a paper; no
separate terms; the `.pkl` is a pickle the tests load). Nothing needs a person's
clearance.

### Duplicate effort and upstream state

- Upstream: no PR ever mentions HIP/ROCm/AMD; branches `2.1.x`, `develop`,
  `feature/ampere`, `feature/bf16`, `master`, `v1.1`, `v1.2.1`; docs grep: no hits.
- Issue #780 (2026-06-09, "Request: Windows HIP/ROCm build path for spconv + cumm"),
  closed by its author, who said two days later it was closed by accident (it stays
  closed). The only answer is from a
  third party, the spconv-triton author (L-Reichardt, 2026-07-09), pointing at
  spconv-triton. **No maintainer reply.** #774 (Ascend NPU) likewise unanswered.
- Activity: last commit 2024-12-15. 9 PRs ever merged; the last outside one 2020-07-07
  (#177); the last of any kind 2022-12-27 (#547, the author's). 10 open PRs, the newest
  #762 (2025-09-01, Python 3.12/3.13). The latest author comment found on a spconv issue is
  2023-06-02 (#563); none is among the repository's 100 most recent issue comments. Dormant for outside contributions; the same standing rule as cumm applies
  (send a clean, complete port as a PR; fork and wheels are the deliverable).
- Existing AMD work:
  - `L-Reichardt/spconv-triton` (Apache-2.0, PyPI 1.0.0 2026-07-20, 6 stars, no commit
    since): a pure-Triton drop-in replacement verified on MI300X; no Windows (no Triton
    there), autotune/compile on first use. Was the 2026-08-20 decline reason; jeff
    reversed that on 2026-11-20.
  - `JeffreyXiang/FlexGEMM` (MIT, Triton sparse-conv backend) and its HIP downstreams.
  - **`ZJLi2013/spconv_rocm`, branch `rocm`** (`36172b6ac`, 28 commits ahead of
    upstream, last push 2026-06-18, 2 stars, Apache-2.0 fork of spconv; default branch `master` is an unmodified mirror).
    **This corrects the moat-porting skill, which says that repository is empty.** It
    replaces pccm/cumm codegen with about 1.5k lines of Python plus self-contained HIP
    kernels (own Murmur3 hash for index pairs, `at::mm` loop for GEMM, optional
    cumm-rocm FlyDSL implicit GEMM for inference), JIT-built with
    `torch.utils.cpp_extension.load()`; Point2Voxel is stubbed; "27 tests passing on
    MI308X (gfx942)". Not on PyPI.
  - `HYGON-AI/spconv-das` (Apache-2.0, active 2026-11-12): Hygon DCU (HCU/DTK)
    downstream of `ZJLi2013/spconv_rocm`, packaged as `spconv-rocm` built with
    `CXX=hipcc`, no cumm.
  - `jiaqiwang969/spconv-rocm`: README only, not a port.
  None is a port of spconv as it stands (all drop the codegen and the prebuilt
  implicit-GEMM kernels, and none targets Windows), and none is authoritative. They are
  a coordination question (ZJLi2013), not an `already-supported` case.

### Viability, dependencies, deliverable

- Viable: yes, per jeff's study (`~/.claude/plans/moat-cumm-hip-backend-study.md`, summarised in `projects/cumm/notes.md` on `port/cumm`, Viability). fp32 SubMConv3d and SparseConv3d (Native, MaskImplicitGemm, MaskSplitImplicitGemm, fwd/dgrad/wgrad) match the CPU on gfx942 after the cumm-side fixes; the fp16 wall is spconv's own descriptor selection. spconv-side work: thrust
  `thrust::cuda::par` -> `thrust::hip::par` (8 sites), the fp16 tensor-op descriptor
  gating in `spconv/algo.py`, arch lists, wheel scripts; 10 to 14 files.
- `depends_on: [cumm, ccimport]` (recorded at scaffold): spconv's `setup.py` requires
  `pccm>=0.4.16`, `ccimport>=0.4.4` and a `cumm-cuXXX` build; its CUDA sources are
  generated by cumm at build time.
- Releases: PyPI `spconv-cu124`/`cu126` 2.3.8, manylinux_2_28 x86_64 and win_amd64,
  built by its own GitHub Actions with cumm's build system. A ROCm deliverable is the
  fork's `moat-port` plus `spconv-rocm7`-style wheels built against the ported cumm.
- Recommendation: `set-intake spconv fork`, `--viable yes`; duplicate effort names
  spconv-triton, FlexGEMM and ZJLi2013/spconv_rocm. Adoption itself is jeff's ruling
  (below); the fork is an admin's act.

### Recorded

    python3 utils/moatlib.py scaffold traveller59/spconv --branch master --deps cumm ccimport
    python3 utils/moatlib.py set-license-spdx spconv "Apache-2.0 AND BSD-3-Clause" --evidence https://github.com/traveller59/spconv/blob/263d6b474/LICENSE
    python3 utils/moatlib.py set-intake spconv fork ...
    python3 utils/moatlib.py set-state spconv linux-gfx942 awaiting-fork --agent intake

The intake queue issue was not published from this job (a GitHub write outside its
limits). Open questions jeff is ruling on separately (recorded in cumm's and ccimport's
notes): cumm licence clearance, whether ccimport gets a fork, the ZJLi2013 effort, and
whether a SIMT-only port is complete.

## Planning -- 2026-11-26, linux-gfx90a (fleet job, headless)

Plan written to `plan.md`; surface accounting in `surface.json` (`surface.py check spconv` clean; the regex census sees one `.cu` file because all device code is generated from Python, so 33 components were added by hand and 4 scoped out with reasons). `set-ext-type spconv pccm`. Read-only analysis of upstream `263d6b474`, built on cumm's plan (`port/cumm` `1614d936`) and read against cumm `d971d02a0`, pccm `860790f`, ccimport `f5af43d`, cloned into the job's `agent_space`; nothing built, fork untouched.

Decisions in the plan:
- Same HIP build route as cumm, taken from cumm: ccimport unmodified, `.cu` mapped to logical `clang++` via `build_pybind(suffix_to_compiler=...)`, `clang++` bound to `amdclang++` via `CCIMPORT_COMPILER_LINKER_MAP`, HIP flags in cumm's `clang++` bucket; `setup.py` gets a `build_ext` on HIP because `PCCMExtension` cannot forward `suffix_to_compiler`.
- Option B in spconv: HIP descriptor lists for cumm's MFMA (CDNA) and WMMA (RDNA) families, f16 in / f32 accumulate, mirroring the Turing f16 coverage; NVIDIA tensor-op lists not generated on HIP; `ALL_NATIVE_PARAMS`/`ALL_IMPGEMM_PARAMS` become backend-selected and are used by `setup.py`, `build.py` and `gencode` (CUDA output unchanged).
- Selection by device family, not CC tuple, at the four filter sites (Python `SimpleGemm`/`SimpleConv`, C++ `GemmTunerSimple`/`ConvTunerSimple`, the C++ one being the default path). Today fp16 on gfx9 skips SIMT at "CC >= 7.0" and picks Turing descriptors: the study's fp16 wall.
- int8 kept, on cumm's SimtDP4A family: upstream's int8-inference descriptors are tensor-op only, and upstream's own `test/test_all_algo.py` runs only int8 and asserts descriptors exist, so leaving int8 without kernels would fail upstream's test and cut a feature.
- rocThrust has no `thrust::cuda::par` (checked in the ROCm 10.1 SDK headers on this host: `thrust/system/hip/detail/par.h` defines `thrust::hip::par`; `thrust/system/cuda` is the CUDA-only CCCL copy). Seven live sites branch to `thrust::hip::par`. This also settles cumm's open rocThrust question.
- libspconv: pccm's `gen_cmake` emits CUDA-language CMake only (`pccm/core/__init__.py:2386-2490`); on HIP `spconv.gencode` adds a CMake fragment setting `LANGUAGE HIP` on the generated `.cu` sources and cumm's HIP options, and the example CMake gets a HIP branch. spconv_cpp's planner should build on this route.
- cumm version: spconv pins `cumm<0.8.0`, but cumm's 0.8.0 bump was a CI gcc/ABI change ("change version to 0.8.0 to avoid break spconv", cumm `e6a95bd`), not an API change; the HIP release pins `cumm-rocm<major>` at the cumm port's version. CUDA pins unchanged.

Dependencies: `depends_on` stays `[cumm, ccimport]` (ccimport dispositioned already supported). No new hard dependency; pccm is a PyPI build requirement and ROCm PyTorch a runtime environment requirement, neither a MOAT project. ROCm components: amdhip64, hipRTC, rocThrust (via cumm), hipBLASLt (`SimpleExternalSpconvMatmul`, JIT build and libspconv only). Optional, not hard: Boost (`BOOST_ROOT`, `BoxOps` rotated-box ops), tqdm and pytest (tests), torchvision (mnist examples), TensorRT (`custom_fx2trt.py`, scoped out). The selector currently reports spconv dep-blocked on cumm (adopted, no arch started); that clears when cumm completes on a platform of the host's OS.

### Interface spconv needs from the cumm port

For the cumm porter, so the names are exposed once (spconv's porter consumes them; neither project's plan is changed by this list):
1. One helper returning the HIP `build_pybind` kwargs and environment (cumm plan's `get_hip_build_kwargs()`), and preferably the HIP `build_ext` class, importable from `setup.py` at build time.
2. A Python HIP-build constant beside `CUMM_CPU_ONLY_BUILD`, and the ROCm version used for `cumm-rocm<major>` naming.
3. Device family availability keyed by gcnArchName, callable from Python and from generated C++ (spconv's C++ tuners run inside `core_cc` and libspconv), plus a device-arch-name binding.
4. The AMD `GemmAlgo` values and exported tuned parameter sets for gemm shuffle (gather A/C, scatter) and conv (fwd, dgrad, wgrad; mask_sparse, increment_k_first, access_per_vector 0/1, dynamic mask, split-K).
5. SimtDP4A implicit-GEMM conv with the `int8_inference` epilogue working on HIP (cumm's own SimtDP4A conv lists are commented out upstream, so this combination is untested there).
6. hipRTC for `ConstantMemory` mode with `CummNVRTCModule`, and `CompileInfo.arch_is_compiled_gemm`/`arch_is_compatible` semantics on HIP (spconv calls them with the CC tuple).
7. The HIP compile options as a list a CMake consumer can read (for spconv's gencode fragment).

### Questions for jeff (none blocks the porter; none is a scope cut)

1. int8 on HIP. Planned: cumm's SimtDP4A kernels (correct, slower), which keeps upstream's int8 quantized inference and its test working. Alternative: extend cumm's AMD families to int8 (MFMA i8, WMMA iu8; cumm question 1) and use AMD int8 descriptors instead.
2. bf16. Upstream spconv has no bf16 GEMM or conv descriptors on any backend (bf16 only in gather/pooling/inference). Planned: upstream parity, no HIP-only bf16 descriptors. Your Option B ruling names fp16 and bf16 for the matrix families; say if spconv should gain bf16 conv on HIP (a feature CUDA users do not have).
3. Wheel name, venue and gfx list for `spconv-rocm7`, after the port is complete (same decision as cumm's).

## Porter round 1 -- 2026-12-08, linux-gfx942 (fleet job, headless)

Requested by Jeff Daily: porter role for spconv on an MI300X (gfx942, wave64, `gfx942:sramecc+:xnack-`), GPU pinned by the dispatcher (`HIP_VISIBLE_DEVICES=5`). Lock taken with `set-state spconv linux-gfx942 porting` (straight from `planned`). The fork had no `moat-port`; it was created from `master` (`263d6b4`), `protect-fork spconv` run, and **4 commits** pushed (`moat-port` 263d6b4 -> **8ac60b1**), plain push, no force. Stage left at `porting` (work remains, below); `advance-head spconv 8ac60b1c27448dd2cc514bd0c96e24f867a855c7` run.

**cumm used for every result below: AMD-Ecosystem/cumm `3d37de3b0e42dd36dac197f8779518721e548d1c`** (`moat-port`, review-passed), cloned into the job directory, installed editable (`cumm-rocm102 0.8.2`) with `CUMM_HIP_ARCH_LIST=gfx942`. No cumm file was edited.

### Environment

- ROCm 10.2.0 pip SDK: `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries` copied in ONE `cp -a` (together with the `rocm_sdk*` packages and the 10.2.0 dist-infos incl. `rocm_sdk_device_gfx942`, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2) from the job venv of `mi300c-20261208-010440-val1-cumm-gfx942-prompt` (copied, not moved). The venv's inherited ROCm 10.1 symlinks (`venv-base-links`, symlinks only) and its lark 0.12.0 were moved aside to `moved-aside/` in the job directory; the 26 ROCm console scripts were copied with their shebang pointed at this venv. Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 18.8 s).
- `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel`. **Compiler the builds invoke** (from `spconv/build/core_cc/build.ninja`): `<root>/lib/llvm/bin/amdclang++` for `.cu`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)"; system g++ for `.cc`. core_cc links `libamdhip64.so.7` from `_rocm_sdk_devel/lib` (RUNPATH).
- PyTorch: the image's torch is a 10.1 source build and is not visible in the job venv, so `torch==2.15.0+rocm10.2.0` plus `amd-torch-device-gfx942==2.15.0+rocm10.2.0` were installed into the job venv from `https://stable.repo.amd.com/rocm/whl-next/` (it redirects to `/rocm/pytorch/whl-next/`; it also pulled triton 3.9.0+rocm10.2.0, rocm-bootstrap 0.3.0, fsspec). Without the device package every kernel launch fails with `hipErrorInvalidKernelFile`. `torch.version.hip` 7.17.26434, same HIP as the SDK.
- Python 3.11 venv (`$FLEET_VENV`), ninja through a job-local wrapper passing `-j$MAX_JOBS` (192; 2x96 physical cores). All GPU runs under `ulimit -c 0` and `timeout`, `AMD_COMGR_CACHE_DIR` job-local.

### Commits on `moat-port`

| sha | title |
|---|---|
| 7f594f5 | [ROCm] Build spconv's kernels with cumm's ROCm backend |
| 1a03dc4 | [ROCm] Select kernels by gfx target on AMD GPUs |
| cc08279 | [ROCm] Test kernel selection and the float kernels on AMD GPUs |
| 8ac60b1 | [ROCm] Document the ROCm build |

(cc08279 and 8ac60b1 were recreated locally before the first push: the commits gate refused the test commit without `[ROCm]` because its added lines name AMD GPUs. Nothing had been pushed, so no published commit was rewritten.)

### Design as built

- **Build route** (plan step 1): `spconv/build.py` (JIT) and `setup.py` (wheel, `HipPCCMBuild`, a copy of cumm's) pass `cumm.common.get_hip_build_kwargs()` to `build_pybind`. The JIT path also needs `std="c++17"` on HIP (pccm's default C++14 fails in rocPRIM's headers: `no template named 'is_integral_v'`). `spconv/constants.py` reads `CUMM_HIP_BUILD` with `getattr(..., False)` so a cumm release without ROCm support still means a CUDA/CPU build. Name: `spconv-rocm<major><minor>` from `cumm.constants.CUMM_ROCM_BUILD_VERSION` (installed as `spconv-rocm102 2.3.8`), dependency `cumm-rocm102>=0.8.2` (no `<0.8.0` cap, per the plan); `CUMM_CUDA_VERSION` on a ROCm build raises. CUDA naming unchanged.
- **Descriptor lists** (plan step 2): `spconv/core.py` on HIP builds SIMT (unchanged lists) + MFMA + WMMA f16 (`f16,f16,f16,f32,f32`, `TensorOp((16,16,16))`, 2 stages) + SimtDP4A int8 inference. Native (shuffle) tiles 64x64/32x32, 128x64/64x32, 64x128/32x64, 128x128 (warp 64x64 for MFMA, 64x32 for WMMA, following cumm round 3's gfx11 spill finding). Implicit GEMM fwd+dgrad tiles 32x64, 64x32, 64x64, 128x64, 64x128, 128x128, each with `access_per_vector` 0 and 1; wgrad tiles 32x64, 64x32, 64x64, 128x64 with tile K 32 (divides every forward tile M). Counts at 8ac60b1 (HIP): native 69 (SIMT 45, AmdMfma 12, AmdWmma 12, all prebuilt); implicit GEMM 268 (SIMT 50+50, AmdMfma 32+32, AmdWmma 32+32, SimtDP4A 20+20, as prebuilt + runtime-compiled dynamic-mask variants). `BUILD_NATIVE_PARAMS`/`BUILD_IMPGEMM_PARAMS` replace the hand concatenations in setup.py and build.py (CUDA: same four lists in the same order as before). AMD lists are generated only on HIP builds. `ALL_*_PARAMS` on CUDA unchanged.
- **int8**: SimtDP4A forward-only (upstream's int8 test is forward-only) int8-inference kernels, tiles 64x64, 32x64, 64x32, 128x64, dtypes `s8,s8,s8,s32,f32`, `s8,s8,f32,s32,f32`, `s8,s8,f32,s32,f16`, `s8,s8,f16,s32,f32`, `s8,s8,f16,s32,f16`. **Left out: `s8,s8,s8,s32,f16`** (f16 epilogue, int8 output): it fails to compile, see the interface section.
- **Selection** (plan step 3): new `_get_algo_checks()` and a `HipDeviceAlgos` pccm class in `convops.py`; the C++ tuners on HIP admit a descriptor when `desp.algo` is in cumm's family list for the device's gfx (gcnArchName read once per device, cached), mark it `is_nvrtc` when `CompileInfo::hip_arch_is_compiled(gfx)` is false (no PTX), drop the CC-7.0 SIMT-f16 skip, and drop SIMT f16 afterwards only when a matrix descriptor survived. The Python tuners (`spconv/algo.py`) do the same through `_get_available_algos`. The family table in C++ is generated from cumm's Python lists (`_AMD_MFMA_GFX`, `AMD_WMMA_GFX11/12/1250`, `get_available_algo_str_from_gfx`). Existing sort by `min_arch` descending puts AMD (1000,0) first.
- **CUDA text check**: `agent_space/render_cmp.py` renders `get_all_available` and `get_available_algo_str_from_arch` of both tuners with `CUMM_HIP_BUILD` forced False and compares to the upstream file rendered the same way: all four IDENTICAL (1713, 732, 3520, 732 chars); the HIP rendering differs.
- **Thrust** (plan step 4): `THRUST_PAR` in constants.py (`thrust::hip::par` on HIP); 7 live sites in all.py and indices.py; `CustomThrustLib` adds `-fvisibility=hidden` for clang++ on HIP (Linux).
- **cuBLASLt debug matmul**: not built on HIP in the JIT build (`build.py` filters `SimpleExternalSpconvMatmul` out): cumm's `shim/cublasLt.h` maps only `cublasLtCreate/Destroy`, the handle and status types; the first build failed with `'CUDA_R_16F' was not declared` etc.
- **Unaligned channels**: the `access_per_vector=0` MFMA kernels accept channel counts that are not multiples of 8 and are selected for them; measured correct (fp16 vs fp32, `SubMConv3d`, MaskImplicitGemm and MaskSplitImplicitGemm, fwd/dgrad max abs 5e-4 to 1.5e-3, wgrad relative 6e-4) at C,K = (47,47), (13,29), (64,62), (3,16). The SIMT f16 fallback is kept for shapes no matrix kernel takes.
- Generated stub: a HIP JIT build rewrites the tracked `spconv/core_cc/csrc/sparse/convops/__init__.pyi` (drops `SimpleExternalSpconvMatmul`); it was restored with `git checkout` before every commit and is not part of the port. `spconv/core_cc/cumm/common.pyi` is committed with cumm's new `CompileInfo` HIP functions (present in every build with the cumm port).

### Results on gfx942 at 8ac60b1 (cumm 3d37de3)

Clean build (`rm -rf spconv/build spconv/core_cc/*.so`), empty comgr cache, the JIT build of core_cc runs at import inside the pytest process:

    CUMM_HIP_ARCH_LIST=gfx942 timeout 3500 python -m pytest -v -rs -p no:cacheprovider --durations=0 test/test_conv.py test/test_multi_impl.py test/test_algo_selection.py test/test_all_algo.py
    12 passed, 11 warnings in 464.27 s   (includes the clean core_cc build, 0 compiler errors; core_cc .so 60.6 MB; 548 comgr cache entries afterwards, so hipRTC compiled for real)

Per test: test_spconv3d 19.3 s, test_spdeconv3d 19.6 s, test_spmaxpool3d 1.5 s, test_spglobalmaxpool3d 0.6 s, test_multi_impl 49.5 s (fp32/fp16 networks, all algorithms, against `test/data/test_spconv.pkl`), test_algo_selection 5 tests (f16 fwd and dgrad conv -> only AmdMfma; 47-channel f16 conv -> only AmdMfma with access_per_vector 0; f16 shuffle GEMM -> AmdMfma first; int8 inference -> only SimtDP4A), **test_all_algo_unit 149.7 s** (upstream int8 sweep, subm and regular, through SimtDP4A including runtime-compiled dynamic-mask kernels for 5x5x5), **test_all_algo_float 81.4 s** (new: same sweep for f32 and f16; f16 goes through AmdMfma by selection). **No skips, no failures.** Warnings: torch's non-tuple indexing deprecation in spconv/pytorch/core.py and test_conv.py (upstream code, not port-related).

Earlier incremental runs at the same source: test_conv.py + test_multi_impl.py 5 passed in 110 s; selection + test_all_algo 7 passed in 242 s.

fp16 check that MFMA is selected: `test_algo_selection.py` asserts it on the C++ tuner (the default path, `SPCONV_CPP_GEMM = True`). Smoke (fp32 and fp16 `SubMConv3d` 32->64, ~19k voxels, all three algorithms, vs a CPU f64 dense reference): fp32 max abs 1.9e-7 to 4.8e-7, fp16 8.6e-4 to 1.2e-3 (|ref| up to 1.46).

Timing (evidence only; `SubMConv3d` forward, ~280k voxels in 160^3, mean of 20 after 5 tuning/warm-up calls, indices cached):

| C=K | f32 MaskImplicitGemm (SIMT) | f32 Native (SIMT) | f16 MaskImplicitGemm (MFMA) | f16 Native (MFMA) |
|---|---|---|---|---|
| 64 | 3.89 ms | 2.59 ms | 2.47 ms | 2.18 ms |
| 128 | 8.76 ms | 5.04 ms | 5.35 ms | 3.78 ms |

The plan's bar is MFMA vs **SIMT f16**; that comparison is not measured yet (the tuner never selects SIMT f16 here, so it needs a forced descriptor run).

### What remains (for the next porter round)

1. **libspconv / gencode** (plan step 5): `spconv/gencode/__main__.py` still concatenates the CUDA lists and emits CUDA-language CMake; the HIP CMake fragment, the `example/libspconv` HIP branch and `run_build.sh` variables are not done. Needs the cuBLASLt mappings below for `SimpleExternalSpconvMatmul` (the example uses it).
2. **`tools/build-wheels-rocm.sh`** and a wheel build (`SPCONV_DISABLE_JIT=1 ... pip wheel`), plus the runtime-only (`rocm[libraries]`, no devel) check of runtime compilation from an installed spconv wheel, as cumm has.
3. Port tests from the plan not written yet: `force_nvrtc` pass through hipRTC for prebuilt descriptors, the native GEMM sweep (`_test_native_conv_cuda`, commented out upstream), `test_point2voxel.py` (GPU vs CPU), `test_hash.py`; examples (`example/mnist/mnist_sparse.py --fp16`, `example/voxel_gen.py`); benchmark of MFMA vs forced SIMT f16.
4. CPU-only regression build (`CUMM_ROCM=0` cumm + spconv import) and Python-side generation of the CUDA lists without a GPU; the generated-source diff on the mi355 host (below).
5. Hardware runs owed by other platforms: WMMA (gfx1100, gfx1201, gfx1250; gfx1151 laptop last), gfx90a/gfx950 MFMA, Windows round.

### Interface spconv needs from the cumm port

None of these blocked this round; each is a separate cumm round if Jeff wants it.
1. **`NumericConverter<int8_t, half_t>` in the HIP host pass.** The HIP specializations sit under `__HIP_DEVICE_COMPILE__` only; the host pass of an HD caller instantiates the generic `static_cast<int8_t>(half_t)`, which clang rejects as ambiguous (`numeric_convert.h:74`, via `Int8Inference.h:64`). Hit by the SimtDP4A int8-inference kernel with f16 epilogue and int8 output (`s8,s8,s8,s32,f16`), which upstream builds for Turing/Ampere. spconv leaves that dtype out on HIP.
2. **cuBLASLt names in `shim/cublasLt.h`.** spconv's `SimpleExternalSpconvMatmul` (JIT build and libspconv example) needs `CUDA_R_{16F,32F,32I,8I,32U}`, `CUBLAS_COMPUTE_*`, `cublasOperation_t`, `CUBLAS_OP_N/T`, `CUBLAS_STATUS_NOT_SUPPORTED`, `cublasLtMatmul{,Desc*,AlgoGetHeuristic,HeuristicResult,Preference*}`, `cublasLtMatrixLayout{,Create,Destroy}`, `CUBLASLT_MATMUL_DESC_TRANSA/B/C`, `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` mapped to hipBLASLt, and `hipblaslt` as a library on HIP.
3. **A public list of the gfx targets with matrix families.** spconv's generated C++ family table reads cumm's private `_AMD_MFMA_GFX` (plus the public `AMD_WMMA_GFX*` lists); a public name (or a C++ helper in cumm, item 3 of the planner's list) would avoid that.
4. `get_hip_build_kwargs()` does not set the C++ standard; consumers using pccm's default (C++14) fail in rocPRIM. spconv sets `std="c++17"` itself; cumm could return it.

### What the review must check

- The four commits 263d6b4..8ac60b1.
- 7f594f5: the AMD tile tables (WMMA warp tiles avoid 64x64; all unvalidated on RDNA); wgrad tile K 32 against every forward tile M; `access_per_vector=0` AMD kernels being selected for unaligned channels (measured correct only on gfx942, MFMA); the dropped `s8,s8,s8,s32,f16` int8 variant; `getattr` fallback for `CUMM_HIP_BUILD`; setup.py importing `cumm.constants` at top level (guarded by `ImportError`); `std="c++17"` only for the HIP JIT build; the `-fvisibility=hidden` clang flag in `CustomThrustLib` (no multi-module test was run); `SimpleExternalSpconvMatmul` filtered out of the HIP JIT build.
- 1a03dc4: `HipDeviceAlgos` caching (static mutex + map per device id); `hip_arch_is_compiled` -> `is_nvrtc` for every descriptor on an uncompiled gfx (not exercised: gfx942 was compiled); the SIMT-f16 post-filter (C++ and Python) vs CUDA's unconditional skip; byte-identical CUDA rendering (`agent_space/render_cmp.py` is job-local; reproduce by rendering the methods with `CUMM_HIP_BUILD=False`).
- cc08279: `test_algo_selection.py` asserts AmdMfma or AmdWmma by gfx; `test_all_algo_float` runtime (81 s here).
- 8ac60b1: README claims vs evidence (WMMA targets listed from cumm, not run with spconv; "compiled at run time with hipRTC" for uncompiled GPUs follows from the code, not measured with spconv).
- `jargon.py --port spconv` clean, `prose.py` clean on all four messages, `check.py commits` ok.

### CUDA-side changes (for the nvcc check on the mi355 host)

Everything HIP-specific is a Python-side `CUMM_HIP_BUILD` branch, so CUDA-generated text should be identical; lines a CUDA build runs that changed:
- `setup.py`: top-level `from cumm.constants import CUMM_HIP_BUILD, CUMM_ROCM_BUILD_VERSION` in try/except; naming branch; `HipPCCMBuild` class (unused on CUDA); build lists now `BUILD_NATIVE_PARAMS`/`BUILD_IMPGEMM_PARAMS` (same lists, same order: SIMT, VOLTA, TURING, AMPERE).
- `spconv/build.py`: same list change; `build_kwargs` empty on CUDA.
- `spconv/constants.py`: imports `cumm.constants`; `CUMM_HIP_BUILD`, `THRUST_PAR = "thrust::cuda::par"` on CUDA.
- `spconv/core.py`: `ConvFwd` import; `BUILD_*` aggregates; `_gen_amd_*` helpers defined but not called on CUDA.
- `spconv/csrc/sparse/all.py`, `indices.py`: thrust policy now an f-string substitution (same text on CUDA); `CustomThrustLib` branch.
- `spconv/csrc/sparse/convops.py`: `_get_algo_checks()` returns the original CUDA text; `HipDeviceAlgos` defined but not a dependency on CUDA; `fp16_check`/`fp16_filter` placeholders.
- `spconv/algo.py`: `_get_available_algos` helper (CUDA: `get_available_algo_str_from_arch` + `arch_is_compiled_gemm`, hoisted out of the loop), `CUMM_HIP_BUILD` checks.
- spconv now needs the cumm port for `cumm.common.get_hip_build_kwargs` only on HIP; CUDA builds against upstream cumm should still work (untested).
- Suggested check: with the cumm port's CUDA path (`CUMM_CUDA_VERSION=12.8 CUMM_CUDA_ARCH_LIST=8.0`), `SPCONV_DISABLE_JIT=1 pip wheel . --no-build-isolation --no-deps`, import, and `python -m spconv.gencode` into two trees (263d6b4 vs 8ac60b1): identical.

### Questions for Jeff (none blocks the next round)

1. Whether the two cumm gaps (int8 f16-epilogue converter, cuBLASLt mappings) should become a cumm round now, or spconv should carry HIP-only cuBLASLt mappings itself for libspconv.
2. Whether `access_per_vector=0` matrix kernels should keep taking unaligned channel counts (correct here, possibly slower than SIMT f16 for tiny C), pending the forced-SIMT benchmark.
