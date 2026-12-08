# cumm notes

## Intake -- 2026-11-20, linux-gfx942 (fleet job, headless)

Recommendation: **FORK.** cumm is where most of a spconv HIP port lands (the code
generator, tensorview headers and build discovery), so spconv cannot be ported without
changing it. jeff ruled spconv adopted on 2026-11-20 (`data/decisions.jsonl`, unskip of
the 2026-08-20 decline); cumm is its hard build dependency. The fork is a person's act;
nothing here created one.

Upstream: https://github.com/FindDefinition/cumm, default branch `main`, screened at
`d971d02a0` (2026-03-21). 268 tracked files, no submodules, no binary files.

### Licence -- top level Apache-2.0; recorded as a compound expression, tier 3 by the gate

    python3 utils/licenses.py check FindDefinition/cumm            # Apache-2.0, tier 1 (top level only)
    git clone https://github.com/FindDefinition/cumm agent_space/cumm-screen
    python3 utils/licenses.py scan-nvidia agent_space/cumm-screen  # clean: no NVIDIA proprietary licence text

Recorded with `set-license-spdx`:
`Apache-2.0 AND BSD-3-Clause AND MIT AND BSL-1.0 AND Unlicense AND GPL-3.0-or-later WITH GCC-exception-3.1`
(evidence: `LICENSE` at `d971d02a0`). `tier_of` tiers the WITH part by its base, so the
gate reports **tier 3, needs approval before anything is offered upstream**. That is
deliberate: the four GPL-headed files below are real and are shipped in every wheel, and
recording only `Apache-2.0` would have hidden them from the gate.

Per-file scan (every tracked file read for copyright, SPDX and licence text; provenance
comments grepped for "taken/adapted/copied from" and GitHub blob links). `LICENSE` is the
only licence file in the tree; `third_party/` holds only a README (CI clones NVIDIA CCCL
into it at wheel-build time, see below). 159 files carry `Copyright 2024 Yan Yan` +
Apache-2.0 headers.

Components whose terms differ from the top-level Apache-2.0:

| path | licence | origin | compiled/shipped? | would the port modify it? |
|---|---|---|---|---|
| `include/tensorview/core/nvrtc_std.h`, `core/nvrtc/core.h`, `core/nvrtc/limits.h`, `core/nvrtc/type_traits.h` | **GPL-3.0-or-later WITH GCC-exception-3.1** (libstdc++ headers, "Copyright (C) 2008-2021 Free Software Foundation") | copied from GCC's libstdc++ for NVRTC, which has no std library | Shipped as headers in every cumm wheel (`setup.py` copies `include/` into the package); included by `tensorview.h`, `dtypes.h`, `half.h`, `bfloat16.h`, `float8.h`, `tf32.h`, `parallel/ops.h`, `mp_helper.h`, so compiled into every device TU when built by NVRTC (pre-12.6 CUDA) | Possibly. `nvrtc_std.h` is in fact cumm's own 52-line dispatcher (CUDA >= 12.6 uses libcu++ instead) wearing the GPL header; a hipRTC path would most naturally add a branch there. `type_traits.h:492` also carries a snippet from NVIDIA CCCL libcudacxx (Apache-2.0 WITH LLVM-exception) |
| `include/tensorview/gemm/arch/{memory.h,memory_sm75.h,semaphore.h,transpose.h}`, `gemm/dtypes/{bfloat16,complex,half,subint,tf32,uint128}.h`, `gemm/math/{functional,numeric_convert}.h`, `math/fastmath.h` | BSD-3-Clause, "Copyright (c) 2017-2021, NVIDIA CORPORATION" | CUTLASS | Compiled into the generated kernels | **Yes**: `memory.h` and `semaphore.h` were changed in the HIP study (inline PTX); others hold PTX behind arch guards. Keep the notice; tier 1 |
| `include/tensorview/gemm/dtypes/float8.h` | BSD-3-Clause (SPDX header), NVIDIA CORPORATION & AFFILIATES 2017-2022 | CUTLASS | compiled | maybe (PTX behind guards) |
| `include/tensorview/cuda/driver.h` | Apache-2.0, NVIDIA 2021 | TensorRT `cudaDriverWrapper` | compiled (NVRTC/driver path) | likely, for a hipModule path; same licence as top level |
| `include/tensorview/core/cc17.h`, a block in `include/tensorview/tensor.h` | BSD-3-Clause (PyTorch/Caffe2 licence text: Facebook, Idiap, Deepmind, NEC, NYU, Google) | PyTorch c10 helpers | compiled (host) | `tensor.h` likely (allocation/streams); notice stays |
| `include/tensorview/core/mp_helper.h` (part) | BSL-1.0, Peter Dimov 2015-2017 | Boost.Mp11 fragment | compiled | unlikely |
| `include/tensorview/prettyprint.h` | BSL-1.0, Louis Delacroix 2010-2014 | cxx-prettyprint | compiled (host) | no |
| `include/tensorview/thirdparty/nlohmann/json.hpp` | MIT (SPDX), Niels Lohmann 2013-2023 | nlohmann/json | compiled (host) | no |
| `include/tensorview/thirdparty/tsl/robin_{growth_policy,hash,map,set}.h` | MIT, Thibaut Goetghebuer-Planchon 2017 | Tessil/robin-map | compiled (host) | no |
| `include/tensorview/core/arrayops/linalg.h` | Unlicense (no header in file; comment "from https://github.com/sgorsten/linalg", which is Unlicense) | sgorsten/linalg | compiled | no |
| `include/tensorview/profile/cuda_profiler.h` (about 20 lines) | PSF-2.0 by origin, no header ("adapted from cpython pytime.c") | CPython | compiled (host, `TV_USE_LIBRT`) | no |
| Stack Overflow snippets (`core/array.h:525`, `utility/tuplehash.h`, `pybind.h:254`, `cumm/nvrtc/__init__.py`) | CC BY-SA by origin, a few lines each | Stack Overflow | compiled | no |

Not in the tree but put into upstream's CUDA wheels by its build: NVIDIA CCCL
`libcudacxx/include` (cloned by `.github/workflows/build.yaml` and
`tools/build-wheels-dev.sh` into `third_party/cccl`, copied to `cumm/libcudacxx_include`,
Apache-2.0 WITH LLVM-exception) and, on Linux, `/usr/local/cuda/lib64/libcudadevrt.a`
(NVIDIA CUDA EULA redistributable). A ROCm wheel would ship neither; the port's wheel
script must not copy them.

Metadata inconsistency to know about: `setup.py` says `license='MIT'` and the MIT trove
classifier, so PyPI shows cumm-cu12x as MIT, while `LICENSE` and every header say
Apache-2.0. The `LICENSE` file governs; nothing to do unless a PR touches `setup.py`.

**What needs a person's clearance:** one item. The tier-3 component (the four
GPL-3.0-or-later WITH GCC-exception-3.1 headers) means `license-gate cumm` stays closed
until someone runs `record-license-clearance`. Two things for that person to decide:
(1) contributing to an Apache-2.0 project that already ships these headers is the
question the tier asks about; (2) if the port has to edit `nvrtc_std.h` (likely for a
hipRTC branch), that edit lands in a GPL-headed file. The planner can avoid (2) by adding
the hipRTC std dispatch in a new Apache-2.0 header or in `common.py`'s include list
rather than editing the GPL-headed files. Everything else is tier 1 (BSD-3-Clause, MIT,
BSL-1.0, Unlicense, PSF-2.0, Apache-2.0 WITH LLVM-exception) and needs only its notices
kept. Scope: this is about contributing; shipping ROCm wheels of cumm that include the
GPL-with-exception headers is the same distribution upstream already does on PyPI, but a
use/ship question is separate from the tier.

### Duplicate effort and upstream state

- Upstream PRs, issues and branches mentioning HIP/ROCm/AMD: **none** (`gh pr list`
  and `gh issue list --search "hip OR rocm OR amd" --state all`; branches are `0.2.x`,
  `feature/ampere`, `feature/debug`, `main`). Docs grep `amd|rocm|hip|gfx`: no hits.
- AMD-Ecosystem and ROCm orgs: no cumm, spconv, ccimport or pccm repository.
- **`ZJLi2013/cumm-rocm`** (fork of cumm, Apache-2.0, 2 stars): the work is on the
  non-default branch `rocm` (`31e1a2f1c`, 110 commits ahead of upstream, last push 2026-05-09; `main` is an unmodified
  mirror at `d971d02a0`). It is a **rewrite, not a port**: its README says it "replaces
  the entire codegen + nvcc pipeline" with ROCm FlyDSL (MLIR) kernels, a dense
  `FlyDSLGemmTuner` plus fused implicit-GEMM MFMA kernels for spconv inference; large
  channels and training fall back to `at::mm`; experimental kernels have documented
  correctness issues. Not on PyPI (`cumm-rocm` does not resolve). It is consumed by
  `ZJLi2013/spconv_rocm` (branch `rocm`), which in turn is the base of
  `HYGON-AI/spconv-das` (Hygon DCU downstream, active 2026-11-12) -- but the Hygon tree
  says "cumm and FlyDSL are not build or runtime dependencies of the current HCU path".
  Single author (profile shows only a name and a city), FlyDSL and MI308X in the
  README suggest an AMD-adjacent engineer. **Coordination question for jeff:** is
  ZJLi2013 an AMD colleague, and does a cumm codegen HIP backend compete with or
  complement that FlyDSL rewrite? It is dormant six months, not authoritative, and
  covers a different design point (inference speed on gfx942 via MFMA, no CUDA codegen
  path), so it does not make this an `already-supported` case.
- The Triton replacements (`L-Reichardt/spconv-triton`, `JeffreyXiang/FlexGEMM`) replace
  spconv, not cumm; they are why spconv was declined on 2026-08-20 and are covered in
  the spconv section below.
- Activity: last commit 2026-03-21 ("fix some nvrtc bug in cuda 13.0"); 11 commits since
  2025, all by the author, mostly new-CUDA-version enablement (v0.8.2, CUDA 12.8,
  2025-05-28). 3 PRs ever merged, the last 2022-12-22; only 1 from outside (#10, a README
  fix, 2022). Open outside PRs: #34 (2025-08-21, "Fix hardcoded Linux CUDA path in
  common.py" -- the same discovery code a HIP port changes) and #36 (2026-04-22, int64
  gather indices), both unanswered. The author's last comment on a cumm issue was
  2023-04-06; he is active elsewhere on GitHub (triton, torchtitan, accelerate in
  2026-11), so the account is alive but this repository gets only his own maintenance.
- Destination: upstream is effectively dormant for outside contributions. Under the
  standing rule a clean, complete port is still sent as a PR (after approval), with no
  expectation of a merge; the fork's `moat-port` branch and its ROCm wheels are the
  real deliverable. If the maintainer declines or never answers, the person ruling it
  records `set-maintained`. A partial port (for example SIMT-only with fp16 tensor-op
  algorithms just switched off) is a scope cut that needs jeff's answer first.

### Viability -- yes (from jeff's study, not redone)

Source: `~/.claude/plans/moat-cumm-hip-backend-study.md`, Results and "Follow-up: the
index-pair bug" (gfx942, cumm v0.7.13, spconv `263d6b4`).

- A throwaway shim (fake nvcc calling hipcc after hipify, fake CUDA root) built
  spconv's whole SIMT kernel set (265 generated `.cu`, 168 host `.cc`) for gfx942. All
  45 gather/scatter GEMMs were correct in f32/f16 after one wave64 fix (the kernel
  prologue `warp_idx` broadcast needs `__shfl_sync(..., 0, 32)`).
- The one wrong-result bug was an uninitialised local `warp_res` in tensorview's
  `atomicAggInc` (`tensorview/cuda/device_ops.h:84`, `tensorview/parallel/ops.h:149`):
  undefined behaviour nvcc tolerates and clang optimises on (counters reached c^2). A
  two-line fix made pair generation and fp32 SubMConv3d / SparseConv3d (Native,
  MaskImplicitGemm, MaskSplitImplicitGemm, fwd/dgrad/wgrad) match the CPU.
- cumm-side walls, all in cumm: nvcc discovery and `/usr/local/cuda` assumptions
  (`common.py`), inline PTX (10 `asm_block` sites in the generator plus
  `memory.h`/`semaphore.h`), `__CUDA_ARCH__` kernel-body gates (HIP never defines it),
  `TV_ASSERT_*` in host-device code (clang strictness), nvcc extended-lambda trait,
  CC collision (gfx942 reports 9.4; `arch_is_compiled` exact match), NVRTC path ->
  hipRTC/hipModule (50 of 100 SIMT implicit-GEMM configs are NVRTC-only).
- Second known wall: fp16 selects NVIDIA tensor-op kernel descriptors (gfx942's (9,4)
  passes Turing's `min_arch`); fix is to admit only prebuilt `tensorop == 0`
  descriptors on HIP (a few lines in spconv `algo.py`).
- Size, all three repos: 38 to 48 files, 900 to 1500 lines, 4 to 6 porter rounds;
  cumm is about 25 to 30 of the files. Doublers left: the hipRTC path, upstream-quality
  abstraction instead of `__HIP_PLATFORM_AMD__` branches, Windows (MSVC host + clang
  device). An MFMA tensor-op family (fp16/bf16 speed) is separate, 3,000 to 6,000 new
  lines, and not needed for correctness.
- NVIDIA libraries: thrust (spconv), curand (tensor.h); rocThrust and hipRAND cover
  them. No CUTLASS library dependency (cumm reimplements it); cuBLASLt only in a debug
  class.

### Dependencies and release

- Build chain: cumm -> `pccm` (FindDefinition/pccm, MIT, pure-Python code generator)
  -> `ccimport` (ninja-file writer). cumm's `setup.py` requires `pccm>=0.4.15` and
  `pybind11`; ccimport arrives through pccm. `depends_on: [ccimport]` is recorded (at
  scaffold) for the edge jeff named; it clears when ccimport is completed or carries an
  `already-supported` disposition, which is the ccimport recommendation (see
  `projects/ccimport/notes.md` on `port/ccimport`): ccimport already routes the `nvcc`
  compiler slot to whatever `CUDACXX` names, and its nvcc rule is a plain
  gcc-style command line hipcc accepts.
- `pccm` is not a MOAT project and not recorded as a dependency. The study changed no
  pccm file; pccm's PTX DSL (`pccm/targets/cuda_ptx.py`) only emits the `asm` text, and
  the probe replaced those sites in cumm's generator. If the planner wants a C++ lowering
  in the DSL itself instead, pccm needs its own intake request first.
- spconv depends on cumm (`cumm>=0.7.11,<0.8.0` on spconv master; cumm head is 0.8.2;
  spconv PR #749 about the pin is open and unmerged).
- Releases: cumm publishes per-CUDA wheels to PyPI (`cumm-cu124`, `cumm-cu126`, 0.8.2,
  manylinux_2_28 x86_64 and win_amd64, 5 Python versions each) from its own GitHub
  Actions (`.github/workflows/build.yaml`), using pccm/ccimport to build the prebuilt
  `core_cc` module. A ROCm deliverable would be the fork's `moat-port` branch plus
  wheels named in the same style per ROCm major (for example `cumm-rocm7`), prebuilt for
  a fixed gfx list, with a documented source build as fallback. Where such wheels are
  published (fork releases, an AMD index, PyPI) is a person's decision. Note
  `ZJLi2013` already uses the names `cumm-rocm`/`spconv-rocm` (not on PyPI).

### Recorded

    python3 utils/moatlib.py scaffold FindDefinition/cumm --deps ccimport
    python3 utils/moatlib.py set-license-spdx cumm "Apache-2.0 AND BSD-3-Clause AND MIT AND BSL-1.0 AND Unlicense AND GPL-3.0-or-later WITH GCC-exception-3.1" --evidence https://github.com/FindDefinition/cumm/blob/d971d02a0/LICENSE
    python3 utils/moatlib.py set-intake cumm fork ...
    python3 utils/moatlib.py set-state cumm linux-gfx942 awaiting-fork --agent intake

The intake queue issue was not published (`intake_queue.py publish --apply` is a GitHub
write outside this job's limits); run it from a session that may.

### Rulings 2026-11-23 (Jeff Daily)

- Licence: cleared with a condition (`record-license-clearance`): the port must not modify the four GPL-headed nvrtc files; a hipRTC path goes in new files.
- ZJLi2013: proceed independently, do not use the package names `cumm-rocm` and `spconv-rocm`.
- 2026-11-23, Jeff Daily: scope ruling "Option B". The port is not complete until an AMD matrix-instruction kernel family (MFMA and WMMA, for fp16 and bf16) exists beside the plain kernels, as with Quest prefill. No pull request, review page or wheels before then; the planner plans both families.
- ccimport: declined as already supported, installed from PyPI.

### Questions for jeff

1. Licence clearance for the GPL-3.0-or-later WITH GCC-exception-3.1 headers
   (`record-license-clearance cumm`), or a ruling that the port must not edit them.
2. Is `ZJLi2013` (cumm-rocm / spconv_rocm, FlyDSL rewrite) an AMD colleague to
   coordinate with?
3. Scope: is a Tier-1 port (SIMT kernels on HIP, tensor-op descriptors excluded, MFMA
   family deferred) the complete port for PR purposes, or a scope cut?

## spconv screen

Moved to `projects/spconv/notes.md` (on `port/spconv`) on 2026-11-23, after jeff's ruling to delete the old branch let the record be scaffolded.

## Lesson for moat-porting: spconv_rocm is not empty; its work is on branch `rocm`

Promoted to moat-porting/SKILL.md in 870ce842.

The Dispositions section says the GitHub repository `spconv_rocm` is empty, as checked
2026-11 by the Pointcept port. `ZJLi2013/spconv_rocm` is a fork of spconv whose default
branch `master` is an unmodified upstream mirror, so it looks empty of ROCm work; the
port is on the non-default branch `rocm` (28 commits ahead of `master`, 165 files
changed, last 2026-06-18), and its cumm counterpart `ZJLi2013/cumm-rocm` likewise on
`rocm` (110 commits ahead, 296 files). Correct the line, and note that
it is a FlyDSL rewrite usable as environment, not a ROCm build of spconv as published.

## Lesson for cuda-to-rocm: list every branch of a fork before calling it empty

Promoted to cuda-to-rocm/references/assess-existing-support.md, cuda-to-rocm/references/strategy-b-torch.md in 926f6138.

For assess-existing-support.md. A fork whose default branch is an untouched upstream
mirror can hold a complete port on another branch (`rocm`, `hip`, `amd`), and GitHub's
repository page, description and search show only the default branch. When a candidate
port repository looks empty or identical to upstream, list its branches
(`gh api repos/<owner>/<repo>/branches`) and compare each tip to upstream before
concluding there is no prior work. Seen on a spconv/cumm FlyDSL rewrite (2026-11).

## Planning -- 2026-11-25, linux-gfx90a (fleet job, headless)

Plan written to `plan.md`; surface accounting in `surface.json` (39 components, `surface.py check cumm` clean). Read-only analysis of upstream `d971d02a0`, pccm `860790f` (PyPI 0.4.16) and ccimport `f5af43d` (PyPI 0.4.4), cloned into the job's `agent_space`; nothing built, fork untouched.

Decisions in the plan:
- Build class: pccm/ccimport code generation (`set-ext-type cumm pccm`). Strategy-A-shaped: a HIP build target at the flag level, CUDA spelling kept, one compat header, fixes behind `__HIP_PLATFORM_AMD__`, no build-time hipify.
- ccimport stays unmodified (jeff's ruling): `.cu` is mapped to the logical compiler `clang++` through `build_pybind(suffix_to_compiler=...)`, `clang++` is bound to `amdclang++` through `CCIMPORT_COMPILER_LINKER_MAP`, and HIP flags go in the `clang++` bucket. `PCCMExtension` cannot carry `suffix_to_compiler`, so `setup.py` gets its own `build_ext` on HIP. One Windows unknown: ccimport's default meta adds `-fPIC` for `clang++` on every OS (`writer.py:940`); if an msvc-target clang rejects it, a fix needs either a launcher in cumm or a ccimport change, which reopens the ruling (question 3 below).
- Biggest silent risk found: `include/tensorview/core/defs.h:17` does not recognise hip-clang (`__HIP__`/`__HIPCC__`), so every tensorview device macro falls to the host branch. The study did not see it because its shim hipified the headers.
- The GPL nvrtc headers stay byte-identical: a new `core/rtc_std.h` dispatcher selects a new clean-room `core/hiprtc_std.h` under `__HIPCC_RTC__`, and the includers (all Apache files) are repointed. Under hipRTC the GPL `type_traits.h`/`limits.h` come out empty anyway (guarded by `__CUDACC_RTC__`).
- Option B: two new generator families, MFMA (CDNA wave64, warp = one 64-lane wavefront) and WMMA (RDNA wave32; gfx11 and gfx12 layouts selected per device pass), fp16/bf16 with fp32 accumulate, gemm and conv. They reuse the SIMT input and output stages and add a warp MMA, LDS-to-fragment warp iterators and D-layout output iterators. Estimate 3,000-5,000 generator lines; whole port 45-70 files, 4,500-8,000 lines, 6-10 porter rounds.
- Upstream has no assertion-bearing GPU tests; the port ships a pytest harness (`test/test_gemm.py`, `test/test_conv.py`, `test/test_tensorview_gpu.py`). wave32 needs both a gfx11 and a gfx12 run to cover both WMMA layouts.

Corrections to the study, at this revision: the probe's `asm_block` sites in `mask_iters.py` and `input_iters.py` are dead code (commented out or after `return`); the live generator PTX is `gemm/arch/memory.py:59` (emitted by both branches of its `#if`) and four sites in `conv/sparse_iters.py` (293, 327, 886, 917). The commented C++ next to the sparse_iters sites writes 0 when the predicate is false, while the PTX leaves the destination unchanged; keep the PTX semantics. `include/tensorview/gemm/arch/memory.h` load/store PTX has no arch guard at all and sits on the SIMT epilogue path.

Dependencies: `depends_on` stays `[ccimport]` (dispositioned already supported, so it does not block). No new hard dependency. pccm is a PyPI build requirement, not a MOAT project. ROCm components used: amdhip64, hipRTC, rocThrust, hipRAND (tensor.h random fill), hipBLASLt (debug-only cublasLt context). Optional, test-time only: numpy (already required), numba (imported by `test/math/test_array.py`), llvmlite (CPU JIT tests), torch (optional conv reference; the harness falls back to numpy).

### Questions for jeff (none blocks the porter)

1. int8 and tf32 matrix kernels. The ruling names fp16 and bf16, so int8 (spconv's int8 inference path, Turing/Ampere `imma` on CUDA) and tf32 stay on the SIMT kernels on HIP: correct, slower. AMD has int8 matrix instructions on every target (MFMA i8, WMMA iu8). Extend the families to int8 now, or later?
2. SimtDP4A acceleration with `__builtin_amdgcn_sdot4`/`sudot4` (availability differs by target). Planned off.
3. Windows `-fPIC`: tested first in the Windows round; only a question if clang rejects it.
4. Wheel venue and gfx list for `cumm-rocm7`, after the port is complete.

## Ruling 2026-12-07: ROCm wheel package names

Jeff ruled the ROCm wheels are named `cumm-rocm102` and `spconv-rocm102`, with ROCm major and minor in the name, mirroring upstream's per-CUDA-minor `cumm-cu124` / `spconv-cu124`. A later ROCm minor gets its own name (for example `cumm-rocm103`). This replaces the plan's "per ROCm major (for example `cumm-rocm7`)". The names stay off ZJLi2013's `cumm-rocm` / `spconv-rocm` (2026-11-23 ruling). Under the binary-hosting rules of 2026-12-04, the name is stamped at build time, not written into the source. Where and how the wheels are published is still to be decided once the port is complete.
## Porting -- 2026-12-07, linux-gfx942 (fleet job, headless)

Porter round on an MI300X (gfx942, wave64), GPU pinned by `HIP_VISIBLE_DEVICES`. Jeff's scope ruling (Option B) and the plan's defaults for open questions 1-4 (int8 and tf32 on SIMT, SimtDP4A acceleration off) apply.

Toolchain: TheRock ROCm 10.2.0 wheels in the job venv (`rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-gfx942` from `https://stable.repo.amd.com/rocm/whl-next/`); `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel`. Compiler the builds invoke: `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)"; HIP 7.17 (`CompileInfo.get_compiled_cuda_version()` returns (7, 17) on HIP). Host compiler for `.cc`: system g++. Python 3.11 venv, pccm 0.4.16, ccimport 0.4.4 (unmodified, from PyPI), pybind11 3.0.1, ninja 1.13. Driver: amdgpu 6.16.13.

### Batch 1 (pushed, head b283225): HIP build target, tensorview device layer, SIMT GEMM

Commits on `moat-port`: d97ee3c `[ROCm] Add a HIP build target and run the SIMT GEMM kernels on it`, b283225 `Initialize warp_res in atomicAggInc` (shared-code fix, no prefix).

Design as built (differs from the plan in these points):
- **Shim headers instead of editing include sites.** `include/tensorview/hip/shim/` holds `cuda.h`, `cuda_runtime.h`, `cuda_runtime_api.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cooperative_groups.h`, `curand.h`, `cublasLt.h`, `cuComplex.h`, `nvrtc.h`, each including `../compat.h` (relative, so no include path is assumed). `include/tensorview/hip/compat.h` maps runtime/driver/hipRAND/hipBLASLt/hipRTC names. The shim dir is added (global includes) only on HIP builds, by `TensorViewCompileLinkFlags` and through `_get_cuda_include_lib()`, which returns `[shim, <rocm>/include], <rocm>/lib` on HIP. No include site changed.
- **`defs.h` includes `hip/compat.h` in its hip-clang branch**, the analogue of nvcc's implicit `cuda_runtime.h`; without it `__forceinline__` was undefined in TUs that reach `cc17.h` before any HIP header.
- **32-bit-mask `*_sync` overloads in compat.h** (more specialized than HIP's `template <MaskT, T>`, so they win for `0xffffffff`): shuffles default to width 32, `__ballot_sync`/`__all_sync`/`__any_sync` cover the caller's 32-lane half (`__ballot(p) >> (__lane_id() & 32)`). This keeps every CUDA call site (generator prologue `__shfl_sync(0xffffffff, threadIdx.x / 32, 0)`, mask xor reductions, `parallel/ops.h`) unchanged and correct on wave64; on wave32 the shift is 0. `lane_index()` = `__lane_id() & 31`, `lanemask_lt`, `active_mask` branch in ops.h. The plan's per-site edits were not needed.
- **Build plumbing:** `get_hip_build_kwargs()` sets `CCIMPORT_COMPILER_LINKER_MAP=clang++:<amdclang++>` and returns `suffix_to_compiler={".cu": "clang++"}, disable_pch=True` (PCH off: ccimport's clang++ PCH rule goes through its MSVC path and a `.cu` first in a PCH group would make clang++ the PCH compiler). `.cc` stays on g++, the link stays on g++ (non-rdc objects carry their own fatbin registration), `-lamdhip64` plus `-Wl,-rpath,<rocm>/lib` (pip SDK lib dir is not on the loader path). HIP device flags: `-x hip --rocm-path=<root> -fno-gpu-rdc --offload-arch=<gfx>... -D__HIP_PLATFORM_AMD__ -Wno-unused-value` (hipError_t is `[[nodiscard]]` under C++17; tensorview ignores cleanup results on purpose, 322 warnings otherwise); g++ gets `-D__HIP_PLATFORM_AMD__ -Wno-unused-result`.
- **Global vs public flags:** the HIP flags must be *global* (on `TensorViewCompileLinkFlags`), because `.cu` files of classes that do not depend on the kernel-flag classes (`CompileInfo.get_compiled_cuda_version`) otherwise reach clang++ without `-x hip` and clang treats `.cu` as CUDA ("cannot find libdevice for sm_52"). `TensorViewNVRTC` added `-DTV_ENABLE_HARDWARE_ACC` under the `nvcc` key only; on HIP it is also added for `clang++` (without it `complex.h`/`float8.h` are not included and the kernels fail to compile).
- **Detection:** nvcc wins when present (unchanged CUDA behavior); otherwise ROCm from `ROCM_PATH`/`HIP_PATH`, `python -m rocm_sdk path --root`, `/opt/rocm`. `CUMM_ROCM=1` forces ROCm next to nvcc, `CUMM_ROCM=0` keeps a CPU-only build on a ROCm machine. Note: a machine with ROCm and no nvcc used to get a CPU-only build and now gets a HIP build.
- `CUMM_HIP_ARCH_LIST` (";", "," or spaces; `all` = gfx90a, gfx942, gfx950, gfx1100-1102, gfx1151, gfx1200, gfx1201), default = `amdgpu-arch` output. `CompileInfo` on HIP: `get_compiled_cuda_version` = HIP version, `get_compiled_cuda_arch` = HIP major/minor per target (gfx942 -> (9, 4); colliding, never select by it), new `is_hip_build()`, `get_compiled_hip_arch()`, `hip_arch_is_compiled(str)` (feature suffix stripped). `algo_can_be_nvrtc_compiled` returns true on HIP.
- Generator: kernel body gate `cumm.gemm.constants.kernel_body_guard()` = `defined(__HIP_DEVICE_COMPILE__)` on HIP; `GlobalLoad.run` and the four `sparse_iters.py` predicated index loads get plain C++ on HIP (`if (pred) dst = src;`, destination unchanged when false). All generator branches are Python-side on `CUMM_HIP_BUILD`, so CUDA-generated text is byte-identical.
- Headers: `memory.h` generic predicated load/store on HIP; `semaphore.h` `__hip_atomic_load/store` acquire/release agent scope; `transpose.h` `__byte_perm`; `numeric_convert.h` float->int32 gate `TV_DEVICE_COMPILE`, float/half->int8 saturating via `__float2int_rn/rz` + clamp; `__CUDACC__` gates for fp16/bf16 (mathbase.h, half.h, bfloat16.h) also on `__HIPCC__`; `tv::__floats2bfloat162_rn` (missing in hip_bf16.h; declared in namespace tv so a future HIP definition cannot conflict); `cuda/driver.h` wraps itself and includes `hip/driver.h` (direct hipModule calls; cuLink* -> hipErrorNotSupported; FuncSetAttribute is a no-op).
- The GPL nvrtc headers are untouched (`git diff --stat d971d02 -- include/tensorview/core/nvrtc_std.h include/tensorview/core/nvrtc/{core,limits,type_traits}.h` is empty).
- fp8 type lists (`CUDA_VERSION >= 11080` gates) stay off on HIP; bf16 type lists in `tensor.h`/`dtypes.h` are not yet enabled on HIP (see open items).

Results on gfx942 (all GPU runs under `timeout`, `ulimit -c 0`):

    CUMM_HIP_ARCH_LIST=gfx942 python -c "import cumm.tensorview"     # JIT-builds core_cc: 38 ninja steps, clean
    python -m pytest -q test/test_gemm.py       # 2 passed: 26 SIMT kernels (f32; f16 with f16 and f32 acc; s8 DP4A; split-K serial; ShuffleAC/AB), all trans, sizes 129x67x77, 1000x130x264, 128x64x256 vs fp64 numpy
    python -m pytest -q test/test_tensorview_gpu.py   # 26 passed: atomicAggInc (tv::cuda and tv::parallel, int32/uint64, partly active warps), 32-lane warp ops at block sizes 64/96/256, block reduce, LinearHashTable insert/lookup/iterate count (int32, int64 keys)
    python -m pytest -q test/test_tensors.py    # 1 passed

With `T warp_res;` restored (the upstream code) `test_tensorview_gpu.py` fails 22 of 26 (agg-inc counts and hash entry counts wrong), confirming the study's finding and the regression test.

Test harness gotchas: `tv.from_numpy(tmp_array).cuda()` on a temporary numpy array reads freed memory (from_numpy keeps no reference; the temporary dies before `.cuda()` runs) -- the first 16 fp16 elements came back as allocator garbage. Keep the array in a variable. GEMM tolerance: absolute, `max|ref| * (4 eps_acc sqrt(K) + 2 eps_out)`; fp16 accumulation over K=264 legitimately misses by 0.067.

### Batch 2 (pushed, head a08ac5a): SIMT implicit-GEMM convolution

Commit a08ac5a `[ROCm] Run the SIMT implicit-GEMM convolution kernels on HIP`.
- The sparse `ConvParams` ctor is host+device and its `TV_ASSERT_INVALID_ARG` throws; upstream excluded it for nvcc/NVRTC only, hip-clang emits the HD ctor for the device and rejects `throw`. Now also excluded under `__HIP_DEVICE_COMPILE__` (Python-side, HIP only).
- `tv::math::fast_divmod` used the signed host fallback in the HIP device pass (`__CUDA_ARCH__` undefined); now `__umulhi` under `TV_DEVICE_COMPILE`, matching CUDA's unsigned semantics for negative offsets.
- `test/test_conv.py`: dense NHWC fwd + dgrad (2D f32/f16, 3D f32), sparse mask iterators fwd (with per-tile `mask_output`), wgrad driven by that mask output, dgrad, on submanifold pairs of random voxels (3000 points, 24^3 grid, 3x3x3), f32 and f16, two channel configs.
- Semantics learned (for the spconv porter too): `mask` must be the row masks **permuted by `mask_argsort`** (spconv sorts the mask in place with `sort_1d_by_key`); passing unsorted masks makes each tile's OR mask wrong and drops contributions (looked like a kernel bug: each bad row lost its lowest kernel offset). Backward weight takes the forward's `mask_output` (one OR mask per forward tile) with `mask_width` = forward tile M; backward input with `reverse_mask=False` takes masks built from the backward pair table.
- **Upstream defect found (not port-specific, identical on CUDA):** the dense "Optimized" iterators build `layout_npq` from `problem.input_dims` for forward (and `output_dims` for backward input) while the GEMM row index runs over the output (input) positions (`cumm/conv/input_iters.py` ctor around line 83, `is_output`), so dense conv is only correct when the output spatial size equals the input's (size-preserving padding, stride 1). A valid (pad 0) or strided forward is wrong in ~95% of elements; dense backward input with non-preserving padding behaves as if padding were `R-1-pad`. spconv uses the sparse iterators, which are fine. Also `calc_output_dims` uses `(in + 2p - k*d)/s + 1`, which differs from the usual formula for dilation > 1. Dense backward weight (`ConvAllOp` with a dense layout) fails to compile upstream (`mask_width` member missing). The test keeps dense cases size-preserving. Candidate upstream issue for a person to decide on.
- `test/test_gemm.py`/`test_conv.py` build modules with distinct names (`gemm_simt`, `conv_simt`); two modules named `simt` in one pytest process collide in `sys.modules`.

### Batch 3 (pushed, head cf13215): hipRTC

Commit cf13215 `[ROCm] Compile kernels at run time with hipRTC`.
- **hipRTC compiles against the host libstdc++** (comgr's include search ends in `/usr/include/c++/13`, `__GLIBCXX__` defined), so no clean-room std headers were needed: new `include/tensorview/core/rtc_std.h` includes `<array> <cassert> <cmath> <cstddef> <cstdint> <limits> <tuple> <type_traits> <utility>` under `__HIPCC_RTC__` and `nvrtc_std.h` otherwise; the five `TV_PARALLEL_RTC` includers (tensorview.h, dtypes.h, core/array.h, core/mp_helper.h non-Apple branch, hash/hash_core.h) point at it. The four GPL headers are byte-identical (`git diff --stat d971d02 -- include/tensorview/core/nvrtc_std.h include/tensorview/core/nvrtc/` empty). Consequence: runtime JIT on HIP needs the system C++ headers (libstdc++ dev package) on the machine that runs it, unlike NVRTC.
- hipRTC defines `__HIPCC__`, `__HIP__`, `__HIP_PLATFORM_AMD__`, `__HIP_DEVICE_COMPILE__` and `__HIPCC_RTC__` (probed). `defs.h` hipRTC branch: `TV_CUDA_CC`, `TV_CUDA_RTC`, `TV_PARALLEL_RTC`, HD inline functions (device-only like NVRTC breaks host functions in `numeric_limits` specializations), includes `hip/compat.h`; compat includes `hip_fp16.h`/`hip_bf16.h` under hipRTC too (they work there).
- Options: `--offload-arch=<gcnArchName without features>` from new `tv.get_device_arch()` (binding returns `prop.gcnArchName` on HIP, `sm_XY` on CUDA), `-D` flags from the clang++ buckets, `-I<path>` joined.
- No PTX: `CummNVRTCModuleBase.const_values` parsed from the code object's ELF `.symtab` (STT_OBJECT, 4/8-byte, PROGBITS initial value; demangled with `tv.cufilt`). Keys match CUDA's `.const` form (`ns::kSizeOfParams`). Gotcha hit: `self.program.cubin().numpy_view()` on the temporary tensor read freed memory (ELF header clobbered); keep the tensor in a variable.
- `cubin()` threw "cubin not implemented for CUDA < 11" because `CUDA_VERSION` is undefined on HIP; gate extended.
- `DynamicParallism` raises `NotImplementedError` on HIP at kernel generation.
- pccm writes out-of-line member functions **inside the class with a qualified name** (`ConvParams::ConvParams(...)`) in header-only (RTC) generation; nvcc accepts, clang rejects ("extra qualification"). The conv `ConvParams` ctor is now `inline=CUMM_HIP_BUILD` (GEMM's was already inline). Other generated classes may hit the same when new RTC paths are exercised.
- `tv::printf2_once` and friends now test `TV_DEVICE_COMPILE` (printed from every thread on HIP before).
- Kernel attributes via `hipFuncGetAttribute` work on HIP; unsupported ones return -1 (`const_size_bytes`, carveout); `ptx_version`/`binary_version` report 94 on gfx942.
- Under hipRTC with `-std=c++17`, `std::swap` (constexpr only from C++20 in libstdc++) is a host function and cannot be called in device code; `test/cutest_nvrtc_std.py` (upstream dev script) compiles with `std="c++20"` and runs. NVRTC users rely on nvrtc_std's HD versions. Kernels for HIP RTC should avoid non-constexpr std functions or use C++20.

Results on gfx942 after a clean rebuild (`rm -rf cumm/build test/build`):

    python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    41 passed

Upstream tests outside the harness: `test/reduce/test_reduce.py` passes (inliner + block reduce through hipRTC); `test/math/test_quat.py` fails in upstream's double-precision grad-check helper (`tv::array_nd<float,3,3> out = ... * grad_scale` with double inputs; no converting ctor; same on CUDA); `test/math/test_array.py` needs numba (not installed).

### Batch 4 (pushed, head 2be1c04): bf16 tensors, MFMA GEMM family

Commits 8e90546 `[ROCm] Enable bfloat16 tensors on HIP` (CUDA_VERSION gates in tensor.h/dtypes.h/tensorview.h also accept `__HIP_PLATFORM_AMD__`; pre-11.0 branches exclude HIP; fp8 stays off) and 2be1c04 `[ROCm] Add an MFMA GEMM kernel family for CDNA GPUs`.

MFMA 16x16x16 layout verified on gfx942 with a standalone probe (`agent_space/mfma/probe.hip`, f16 and bf16_1k both exact): lane l holds A[l%16][4(l/16)+i], B[4(l/16)+i][l%16], D[4(l/16)+i][l%16], i<4 -- the plan's Quest layout.

Design as built (`GemmAlgo.AmdMfma`, TensorOp (16,16,16)):
- `cumm/gemm/algospec/amd.py`: `InputAmd` (existing `MaskTileIterator` + `PitchLinearWarpRaked`, 128-bit accesses, threads raked in logical groups of 32), `MmaAmd`, `OutputAmd`, `AlgoSpecificAmd` (exposes `warp_size`=64 and `device_guard`). `_FAMILY_INFO` table is where the WMMA family slots in (warp 32, D row base/step per gfx11/gfx12).
- `cumm/gemm/amd_iters.py`: `AmdSmemIterator` (smem A as [M][K], B as [N][K], K contiguous, stages side by side along K, row length `TK*stages + 16 bytes`; transposing scalar stores when the global operand is M/N-contiguous), `AmdWarpIterator` (one 64/128-bit LDS read per 16-row block; `lane % (16*inst_k/kpack)` handles WMMA's repeated lanes), `AmdOutWarpIterator` (stages one 16-row block of every warp tile per epilogue iteration).
- `cumm/gemm/wmma/amd.py`: `WarpMmaAmd` (`__builtin_amdgcn_mfma_f32_16x16x16f16` / `_bf16_1k`, operands memcpy'd into ext_vector types), compiled only under `MFMA_ARCH_GUARD` (gfx90a/gfx942/gfx950); min_arch (1000,0) so no compute capability selects it.
- Epilogue reuse: `Out5DLinear` part_shape (1,1,warps_m,16,TN), dilation (1,1,1,WM/16,1) -> epilogue iteration t writes tile rows warp_m*WM + 16t + [0,16); staging tile = warps_m*16 rows x (TN+4) floats (matches the kernel's `OutputSmemStorage(TM/num_out_iters, TN)`); epilogue thread maps get the logical warp count `num_threads/32`. Output access 128 bits (8 for f16/bf16 C, 4 for f32), so N must be a multiple of 8/4 (`desp.supported` checks).
- `BlockMmaStorage` sizes smem as (K*stages)x(rows+pad); `MmaAmd.padding_mn` picks pad so it holds rows x (K*stages + K padding).
- kernel.py: `warp_size`/`device_guard` from the algo spec; prologue `warp_idx = threadIdx.x / 64; lane_idx = threadIdx.x % 64` for the family; `kernel_body_guard(arch_num, device_guard)`.
- `get_available_algo_str_from_gfx(gfx)` in `algospec/core.py`: AmdMfma for gfx90a/942/950, plus the SIMT families. **spconv must select by this on HIP**, never by `min_arch` vs compute capability.
- Constraints: dtype_a == dtype_b in {f16, bf16}, acc f32, warp K == tile K (no in-block split K), warp tile multiples of 16, tile K multiple of 16.

Results on gfx942, clean rebuild:

    python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    42 passed   (test_matrix_instruction_kernels[AmdMfma]: 28 kernels -- f16/bf16 in; f16/bf16/f32 out; tiles 64x64x32/32x32, 128x128x32/64x64, 128x64x32/64x32; all trans; split-K serial (4 slices, K=1024); ShuffleAC/AB; sizes 136x72x96 and 1000x136x264)

Performance, MI300X, 4096^3, 10-run average after 3 warm-up (`agent_space/mfma/bench1.py`). Every row, the cumm kernels and hipBLAS alike, used zero-filled operands (`tv.zeros`, `hipMemset 0`; reviewer correction 2026-12-07), which can inflate MI300X throughput against random data:

| kernel | ms | TFLOPS |
|---|---|---|
| AmdMfma f16->f16, 128x128x32 / 64x64, B row-major | 1.44 | 95.5 |
| AmdMfma bf16->bf16, same | 1.41 | 97.2 |
| AmdMfma f16, B column-major (`tnt`) | 1.18 | 116.6 |
| Simt f32 128x128x8 | 26.30 | 5.2 |
| Simt f16 (f32 acc) 128x128x8 | 293.33 | 0.5 |
| hipblasGemmEx f16 (f32 compute) | 0.160 | 857 |
| hipblasGemmEx bf16 | 0.171 | 804 |

The MFMA family clears the plan's "clearly faster than SIMT" bar (~200x fp16 SIMT) but is at ~12-14% of hipBLAS: the performance round still owes work (candidates: wider warp tiles / more blocks per warp, LDS layout for the transposed-store path, 32x32x8 instructions, gfx950's 16x16x32 forms, prefetch depth).

### Batch 5 (pushed, head 7e7e5aa): MFMA implicit-GEMM convolution

Commit 7e7e5aa `[ROCm] Add MFMA implicit-GEMM convolution kernels`. `cumm/conv/algospec/amd.py` = the conv `InputTuring` (now takes `warp_size`, default 32, so it thread-maps a 64-lane wavefront) + `MmaAmd` + `OutputAmd`. conv/kernel.py follows the family warp size; the per-tile sparse mask OR (num_mask_per_thread = TM/32, xor shuffles of width 32) keeps the 32-lane `lane_idx = threadIdx.x % 32`, while Mma/Output get `wave_lane_idx`. `test/test_conv.py` was restructured so the same dense and sparse cases run for SIMT and the matrix families; bf16 via bit patterns in `test/gpu_utils.py`. MFMA conv passed on the first build: dense 2D fwd/dgrad f16+bf16, sparse fwd/wgrad/dgrad f16+bf16 at C,K = (32,64) and (64,48).

### Batch 6 (pushed, head ce9325a): ROCm wheels, README

Commit ce9325a `[ROCm] Build ROCm wheels and document the ROCm build`.
- `setup.py`: `HipPCCMBuild` (subclass of pccm's `PCCMBuild`) wraps `pccm.builder.build_pybind` during `build_extension` to add `get_hip_build_kwargs()` -- `PCCMExtension` cannot forward `suffix_to_compiler` (ccimport/pccm stay unmodified). `CUMM_ROCM_VERSION=10.2` names the wheel `cumm-rocm10` (jeff: never `cumm-rocm`/`spconv-rocm`). On ROCm, `CopyHeaderCallback` copies `include/` only (no cccl libcu++, no libcudadevrt) and writes `cumm/rocm_prebuilt.txt` (gfx list); `constants.py` treats that marker as "HIP prebuilt" even without the ROCm devel files.
- Run path: JIT/dev builds keep `-Wl,-rpath,<rocm>/lib`; wheels (`CUMM_DISABLE_JIT=1`) have none, and `cumm/__init__.py` calls `rocm_sdk.preload_libraries("amdhip64", "hiprtc")` when `rocm_sdk` is importable (Linux and Windows DLL dirs).
- Verified: `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST="gfx90a;gfx942;gfx1100" CUMM_ROCM_VERSION=10.2` wheel build -> `cumm_rocm10-0.8.2-cp311-cp311-linux_x86_64.whl` (1.7 MB, 253 files, `cumm/rocm_prebuilt.txt` = "gfx90a gfx942 gfx1100", shims included, no libcudacxx); installed with `--target` into a scratch dir and imported from `/tmp` with an empty LD_LIBRARY_PATH: `is_hip_build() True`, `get_compiled_hip_arch()` = the three targets, GPU round trip OK.
- README: "Build for AMD GPUs (ROCm)" section (detection order, `CUMM_ROCM`, `CUMM_HIP_ARCH_LIST`, families per GPU, JIT and wheel steps, GPU tests, hipRTC needs system C++ headers), TheRock RELEASES.md link checked. Linux only until the Windows round.
- CPU-only regression: `CUMM_ROCM=0` on this ROCm host with no nvcc, from a copy of the tree -> `CUMM_CPU_ONLY_BUILD True`, `tv.is_cpu_only() True`, `get_compiled_cuda_version() (-1, -1)`, `is_hip_build() False`.

### Batch 7 (pushed, head a387b5f): WMMA family (built, not run)

Commit a387b5f `[ROCm] Add a WMMA GEMM and convolution kernel family for RDNA GPUs` (its commit message has a cosmetic markdown nit -- a paragraph right after a list -- left in place because of the no-amend rule).
- `GemmAlgo.AmdWmma`, warp = 32 lanes (the kernel uses the regular 32-lane prologue), fp16/bf16, GEMM and conv, one kernel for both layouts: gfx11 `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32(16-vec, 16-vec, float8)` (lane holds 16 K of row l%16, lanes 16-31 repeat; D rows 2i + l/16), gfx12 `..._w32_gfx12(8-vec, 8-vec, float8)` (K = 8(l/16)+i; D rows 8(l/16)+i), selected by `__GFX11__`/`__GFX12__` inside `WarpMmaAmd`, `AmdWarpIterator(rdna_layouts=True)` (32-byte loads per block on gfx11, 16 on gfx12, fragment sized for gfx11) and the epilogue iterator's per-target row base/step. Body guard `defined(__GFX11__) || defined(__GFX12__)`; `get_available_algo_str_from_gfx` offers it on gfx11*/gfx12*.
- Built with `CUMM_HIP_ARCH_LIST="gfx942;gfx1100;gfx1201"`: 32 GEMM + 10 conv kernels compile; the unbundled `.hip_fatbin` of an AmdWmma GEMM kernel holds 8 `v_wmma` instructions for gfx1100 and for gfx1201 (2x2 blocks x 2 K steps) and none (body guarded off) for gfx942. Builtin names/signatures probed in `agent_space/mfma/wmma_probe.hip`.
- **Not run on RDNA hardware.** The wave32 validator must run `test_matrix_instruction_kernels[AmdWmma]` and `test_matrix_instruction_conv[AmdWmma]` on gfx11 and on gfx12 (skipped on gfx942 here).

### Batch 8 (pushed, head 8ddf07f): CMake export

Commit 8ddf07f `[ROCm] Export the cumm::cumm CMake target for HIP`: when CUDAToolkit is absent, `find_package(hip)` and an INTERFACE `cumm::cumm` with `include/` + `include/tensorview/hip/shim`, `hip::host`, `TV_ENABLE_HARDWARE_ACC`, `__HIP_PLATFORM_AMD__`; the installed config's `find_dependency` is `@CUMM_GPU_PACKAGE@` (CUDAToolkit as before, or hip). Verified with a consumer project (add_subdirectory, HIP source including tensor.h/parallel ops, kernel through `tv::cuda::Launch`) built with the pip SDK's clang and run on gfx942: "sum 100.000000".

### Where this round stopped

Head 8ddf07f, everything pushed, `advance-head` run after each batch. Final full run (clean rebuild before the last kernel batches, incremental after): `python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py` -> 43 passed, 2 skipped (AmdWmma, no RDNA device). `surface.py check cumm` clean; owed items (surface.json): WMMA runs on gfx11 and gfx12, launch-smem 64 KiB filter, test:math (upstream helper bug, numba), cutest_nvrtc_std (c++20 under hipRTC), the CUDA nvcc check, the Windows round.

Open work for later rounds (none blocks review of what exists):
1. **Performance**: MFMA is ~200x SIMT fp16 but ~12-14% of hipblasGemmEx at 4096^3 (table in batch 4). Plan's performance round.
2. **Windows** round (MSVC host for .cc, amdclang++ through the clang++ slot for .cu; ccimport adds `-fPIC` for clang++ on every OS -- test first; hipRTC DLL via `rocm_sdk`).
3. **WMMA** validation on gfx11 and gfx12 hardware.
4. Filtering of >64 KiB shared-memory configurations on HIP.

### CUDA-side changes (for the nvcc compile check on the gfx950 host)

Everything HIP-specific sits behind `__HIP_PLATFORM_AMD__`/`__HIPCC__`/`__HIPCC_RTC__`/`__HIP_DEVICE_COMPILE__` or a Python `CUMM_HIP_BUILD` branch, so the generated CUDA kernel text is unchanged. Lines a CUDA build compiles differently, or code it runs, that changed:
- `include/tensorview/cuda/device_ops.h`, `include/tensorview/parallel/ops.h`: `T warp_res = T(0);` (b283225; shared fix).
- `include/tensorview/core/defs.h`: new `TV_DEVICE_COMPILE` (= `__CUDA_ARCH__` on CUDA); the `TV_PRAGMA_UNROLL` gate is now `#if defined(TV_DEVICE_COMPILE)` with `|| defined(__HIP__) || defined(__HIPCC_RTC__)` added to the `_Pragma` condition (same result on CUDA).
- `include/tensorview/math/fastmath.h`: `fast_divmod` gates `#if defined(TV_DEVICE_COMPILE)` instead of `__CUDA_ARCH__` (identical on CUDA).
- `include/tensorview/gemm/math/numeric_convert.h`: float->int32 gate `TV_DEVICE_COMPILE` (identical on CUDA); float/half->int8 block is now `#if __HIP_DEVICE_COMPILE__ ... #elif defined(__CUDA_ARCH__)` (CUDA takes the same branch as before).
- `include/tensorview/core/printf2.h`: five `#if defined(__CUDA_ARCH__)` -> `TV_DEVICE_COMPILE` (identical on CUDA).
- `include/tensorview/core/{array.h,mp_helper.h}`, `tensorview.h`, `dtypes.h`, `hash/hash_core.h`: the `TV_PARALLEL_RTC` include of `nvrtc_std.h` now goes through new `core/rtc_std.h`, which includes `nvrtc_std.h` when not hipRTC (NVRTC path: one more include level).
- `tensorview.h` (6), `core/array.h` (3), `cuda/kernel_all.h` (1): `#ifndef __CUDACC_RTC__` -> `#if !defined(__CUDACC_RTC__) && !defined(__HIPCC_RTC__)`.
- `tensor.h`, `dtypes.h`, `tensorview.h`: `CUDA_VERSION >= 11000` gates gained `|| defined(__HIP_PLATFORM_AMD__)`; `CUDA_VERSION < 11000` branches gained `&& !defined(__HIP_PLATFORM_AMD__)`.
- `core/arrayops/mathbase.h`, `gemm/dtypes/{half,bfloat16}.h`: `#ifdef __CUDACC__` -> `#if defined(__CUDACC__) || defined(__HIPCC__)` (and `__CUDACC_VER_MAJOR__` checks `|| defined(__HIPCC__)`).
- `gemm/arch/{memory.h,semaphore.h,transpose.h}`, `cuda/driver.h` (whole file wrapped), `cuda/nvrtc.h` (cubin gate `&& !defined(__HIP_PLATFORM_AMD__)`): new `#if defined(__HIP_PLATFORM_AMD__)` branches; CUDA text in `#else`.
- `parallel/ops.h`: `lane_index`, `lanemask_lt`, `active_mask` HIP branches.
- Python run on CUDA: `cumm/constants.py` (detection; nvcc still wins), `cumm/common.py` (new HIP helpers; `CompileInfo` gains `is_hip_build`, `get_compiled_hip_arch`, `hip_arch_is_compiled` in every build), `cumm/tensorview_bind.py` (new `get_device_arch` binding, returns `"sm_XY"` on CUDA), `cumm/tensorview/__init__.py`, `cumm/nvrtc/__init__.py` (include-option loop restructured: CUDA still emits `-I` `<path>` as two options), `cumm/gemm/constants.py` (`kernel_body_guard`), `cumm/gemm/kernel.py`/`cumm/conv/kernel.py` (warp_size/device_guard from the algo spec, default 32 -> same text), `cumm/conv/algospec/turing.py` (`warp_size` parameter, default 32), `cumm/gemm/algospec/core.py` (new enum values, min-arch entry (1000,0), `get_available_algo_str_from_gfx`), `cumm/gemm/algospec/all.py`, `cumm/conv/algospec/all.py`, `setup.py` (`HipPCCMBuild` used only on ROCm), `CMakeLists.txt`/`cmake/cummConfig.cmake.in` (CUDA branch unchanged; config uses `@CUMM_GPU_PACKAGE@` = CUDAToolkit).
- New files (AMD families) are imported by `algospec/all.py` on CUDA too; constructing an AMD kernel on a non-HIP build raises.
Suggested check: `CUMM_CUDA_ARCH_LIST=8.0 pip install -e .`, `python -c "import cumm.tensorview"`, then `pytest test/test_gemm.py -k simt` compile phase (build only, no NVIDIA GPU needed for the build), plus `nvcc` compile of `GemmMainUnitTest`/`ConvMainUnitTest` default param lists (SIMT + Volta + Turing + Ampere).

## Install as a dependency

For spconv's porter (and anything else that builds kernels with cumm on ROCm):

- **Build/install cumm for ROCm**: ROCm SDK from TheRock pip (`rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-<gfx>`, index `https://stable.repo.amd.com/rocm/whl-next/`), then an editable install of the cumm fork (`moat-port`) or a wheel built with `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=<gfx list>`. From c65dcfa every ROCm build (editable or wheel) is named `cumm-rocm<major><minor>` from the ROCm version of the root it builds against (`cumm-rocm102` for 10.2); `CUMM_ROCM_VERSION` is gone, and `CUMM_CUDA_VERSION` on a ROCm build is refused. A prebuilt wheel refuses to import next to a pip `rocm_sdk` of another ROCm minor. Needs pccm>=0.4.15 and ccimport 0.4.4 from PyPI, unmodified. nvcc must not be on PATH, or set `CUMM_ROCM=1`. Do not set `CXX`: ccimport maps every CPU compiler slot, including the clang++ slot cumm uses for `.cu`, to `$CXX`.
- **Building spconv's own kernels**: pass `**cumm.common.get_hip_build_kwargs()` to every `pccm.builder.build_pybind` (and wrap `PCCMExtension` builds like cumm's `setup.py` `HipPCCMBuild`). It maps `.cu` to the clang++ slot bound to ROCm's amdclang++ (via `CCIMPORT_COMPILER_LINKER_MAP`) and disables PCH. HIP device flags (`-x hip --offload-arch=... -D__HIP_PLATFORM_AMD__`) and the shim include path are global flags of `TensorViewCompileLinkFlags`, so any class depending on `cumm.common.TensorView` gets them. Targets come from `CUMM_HIP_ARCH_LIST` (`all` = gfx90a, gfx942, gfx950, gfx1100, gfx1101, gfx1102, gfx1151, gfx1200, gfx1201, and from aa481c8 gfx1250).
- **Kernel selection on HIP**: never compare `min_arch` with `tv.get_compute_capability()` (gfx90a reports (9,0), gfx11xx share (11,0)). Use `tv.get_device_arch()` and `cumm.gemm.algospec.core.get_available_algo_str_from_gfx(arch)`, and `CompileInfo.hip_arch_is_compiled(arch)` / `get_compiled_hip_arch()` instead of `arch_is_compiled((maj, min))`. NVIDIA tensor-op descriptors (Volta/Turing/Ampere) must not be generated or selected on HIP; AMD families are `AmdMfma` (gfx90a/942/950) and `AmdWmma` (gfx1100-1103, gfx1150-1153, gfx1200-1201, gfx1250, gfx1250-strict; run on gfx1100, 2026-12-08), fp16/bf16 in, fp32 accumulate, `TensorOp((16, 16, 16))`, tile K a multiple of 16, warp K == tile K, warp M/N multiples of 16; channel counts (contiguous dims) must be multiples of 8 (16-byte access) and the output width a multiple of 8 for fp16/bf16 output, 4 for fp32 -- keep SIMT fallbacks for misaligned shapes, as spconv already does for CUDA.
- **AMD kernel param lists**: the families' tested configurations are in `test/test_gemm.py::_matrix_params` and `test/test_conv.py::matrix_conv_params` (e.g. tile (64,64,32)/(32,32,32), (128,128,32)/(64,64,32), (128,64,32)/(64,32,32); sparse conv (64,64,32)/(32,32,32) with `mask_sparse=True, increment_k_first=True`).
- **Sparse conv semantics** (unchanged from CUDA, but easy to get wrong in a new test): `mask` must be the row masks permuted by `mask_argsort`; backward weight takes the forward's `mask_output` with `mask_width` = forward tile M.
- **Runtime compilation (hipRTC)**: works for SIMT and AMD kernels in `ConstantMemory`, `KernelAndCPU` and `Direct` modes; `DynamicParallism` raises `NotImplementedError` on HIP. `algo_can_be_nvrtc_compiled` returns true on HIP. hipRTC compiles against the host libstdc++ headers, so the machine that JIT-compiles needs them (build-essential). From aa481c8 a ROCm wheel compiles at run time with `rocm[libraries]` only (no `rocm[devel]`); HIP headers come from the runtime package next to libhiprtc. Constants are read from the code object (`mod.const_values` works as on CUDA).
- **Runtime libraries**: importing cumm preloads amdhip64 and hiprtc from the pip SDK; import cumm before loading spconv's own extension (spconv already does).
- **Known upstream limits to keep in mind**: dense (non-sparse) conv iterators are only correct for size-preserving convolutions (see batch 2); fp8 types are off on HIP.

## Lesson for cuda-to-rocm: 32-bit-mask `*_sync` overloads keep 32-lane code correct on wave64

For faults-wavefront.md. HIP declares `__shfl_sync`, `__ballot_sync`, `__all_sync`, `__any_sync` as `template <typename MaskT, ...>` with `static_assert(sizeof(MaskT) == 8)`, so CUDA code passing `0xffffffff` does not compile. When the code was written for 32-lane warps (lane math with `% 32`, 32-bit vote masks), adding non-template-mask overloads in the port's compatibility header -- `template <typename T> __device__ T __shfl_sync(unsigned mask, T var, int src, int width = 32)` forwarding to `__shfl(var, src, width)`, and votes returning the caller's 32-lane half `static_cast<unsigned>(__ballot(p) >> (__lane_id() & 32)) & mask` -- makes every call site compile unchanged and behave as 32-lane warps on wave64 (two logical warps per wavefront) and on wave32 (shift 0). Partial ordering prefers the overloads for `unsigned` masks. Pair them with `lane = __lane_id() & 31` wherever the code reads `%laneid`. Seen on a codegen GEMM library, 2026-12, ROCm 10.2.

## Lesson for cuda-to-rocm: hipRTC has a standard library; NVRTC's replacement headers are not needed

For platform-limits.md ("Runtime-compiled kernels"). NVRTC has no C++ standard library, so projects ship their own `<type_traits>`/`<limits>`/`<tuple>` subsets for it (sometimes copied from libstdc++ under GPL). hipRTC (comgr) compiles against the host's C++ standard library headers (libstdc++ on Linux; its search path ends in `/usr/include/c++/<ver>`) and predefines `__HIPCC__`, `__HIP__`, `__HIP_PLATFORM_AMD__`, `__HIP_DEVICE_COMPILE__` and `__HIPCC_RTC__`. Route the project's NVRTC std include through a small dispatcher that includes the real headers under `__HIPCC_RTC__`; this also avoids touching licence-restricted copies. Consequences: the machine that JIT-compiles needs the system C++ headers installed, and only constexpr std functions are device-callable (`std::swap` is constexpr only from C++20 in libstdc++, so a C++17 kernel calling it fails under hipRTC). Seen 2026-12, ROCm 10.2 pip SDK.

## Lesson for cuda-to-rocm: a code generator's PTX constants come from the code object on HIP

For platform-limits.md. Generators that read kernel constants (`__constant__ int kSizeOfParams = ...`) by parsing NVRTC's PTX text have nothing to parse on HIP: `hiprtcGetCode` returns an AMDGPU ELF. Read 4/8-byte STT_OBJECT symbols from `.symtab` with their initial bytes from the owning PROGBITS section and demangle the names; no module load is needed. Seen 2026-12.

## Lesson for moat-porting: pccm/ccimport projects build HIP without changing either tool

For moat-porting SKILL.md (build recipes). In pccm/ccimport builds (cumm, spconv), map `.cu` to the `clang++` compiler slot with `build_pybind(suffix_to_compiler={".cu": "clang++"}, disable_pch=True)`, bind the slot to ROCm's amdclang++ with `CCIMPORT_COMPILER_LINKER_MAP=clang++:<path>`, and put HIP flags in the `clang++` bucket as global flags (a class that doesn't depend on the kernel-flag classes otherwise sends `.cu` to clang without `-x hip`, which compiles it as CUDA). `PCCMExtension` can't forward `suffix_to_compiler`; wrap `pccm.builder.build_pybind` in a `PCCMBuild` subclass. `CXX` in the environment overrides every CPU slot, including the one used for `.cu`. Seen on cumm, 2026-12.

## Review 2026-12-07 (linux-gfx942, fleet job, headless)

Reviewer on `moat-port` 8ddf07f against upstream main d971d02, with the pr-review skill. Four child agents reviewed the port (wave64 and header semantics, the matrix families and tests, hipRTC and the licence boundary, build, packaging and CUDA text identity). Three independent child agents then fact-checked every finding: F8 was dropped (a zero-initialized `__constant__` lands in `.rodata` PROGBITS, so the code-object constant reader keeps it), and four findings were reworded. GPU use: one probe on the pinned gfx942 to reproduce finding 4. No validation run, nothing pushed to the fork. Verdict: **changes requested**.

Checks run (evidence, not findings):
- The four GPL headers are byte-identical to d971d02 and to upstream's tip (sha256 of `core/nvrtc_std.h`, `core/nvrtc/{core,limits,type_traits}.h`). The new `core/rtc_std.h`, `hip/compat.h`, `hip/driver.h` and the shims copy nothing from them or from libstdc++. Every added line over 30 characters was compared against those files and against `/usr/include/c++/*/{type_traits,limits,tuple,cmath}`, plus an identifier grep (`__and_`, `_Tp`, `_GLIBCXX`, ...). The only overlap is the POSIX `M_PI` literal. No HIP path compiles a GPL header.
- CUDA generated text: GEMM and conv kernels were generated from `GemmMainUnitTest` and `ConvMainUnitTest` with their default lists (SIMT, Volta, Turing, Ampere), plus the core_cc classes. The run used a fake nvcc banner with `CUMM_ROCM=0 CUMM_CUDA_VERSION=12.4 CUMM_CUDA_ARCH_LIST="7.5;8.0;8.6+PTX"` and a recorder in place of ccimport (nothing compiled), at d971d02 and at 8ddf07f. Result: `diff -r` is empty for `gemm_build/` and `conv_build/`. core_cc differs only in additive entries: `is_hip_build`, `get_compiled_hip_arch`, `hip_arch_is_compiled` and `get_device_arch`, which takes the `sm_XY` branch on CUDA. Build flags are identical apart from the three new files. A real nvcc compile is still owed.
- Wave64: no remaining 32-lane fault. Every `*_sync` call site passes the `unsigned` literal `0xffffffff`, so the 32-bit-mask overloads in `compat.h` are selected. The conv sparse mask OR is complete on the 64-lane MFMA warp, because each 32-lane half covers the whole tile (`lane_idx = threadIdx.x % 32`, `i < TM/32`). The MFMA/WMMA wave lane goes only to Mma and Output. `atomicAggInc` is consistent over a 64-lane `coalesced_threads()`.
- MFMA: the A/B/D layouts match the 16x16x16 layout recorded in batch 4, and accumulation is fp32 across K and stages. `MFMA_ARCH_GUARD` admits gfx90a/942/950 and excludes gfx908 (no `bf16_1k`) and gfx906/900. The builtins compile for gfx90a, gfx942 and gfx950. LDS stays under 64 KiB for every test configuration; the largest uses about 37 KiB.
- The branch is 0 commits behind the fork's `main` and upstream `main`. `utils/jargon.py --port cumm` is clean.

### Findings

1. **Wheel name violates the 2026-12-07 ruling.** `setup.py:29-33` appends `-rocm{major}`, so `CUMM_ROCM_VERSION=10.2` gives `cumm-rocm10`; the ruling is `cumm-rocm102` (major and minor, like `cumm-cu124`), and 10.2 and 10.3 wheels would collide. `README.md:101` documents `cumm-rocm10`. Setting both `CUMM_CUDA_VERSION` and `CUMM_ROCM_VERSION` gives `cumm-cu124-rocm10` (`setup.py:26-33`, no exclusion). Fix: `"".join(rocm_ver.strip().split(".")[:2])` (so 10.2.0 gives 102), update the comment and README, and refuse a build with both variables set, or with `CUMM_ROCM_VERSION` on a non-HIP build. The ce9325a message carries the old name (finding 12).
2. **AmdWmma breaks any gfx1250 build.** `cumm/gemm/wmma/amd.py:25` guards with `defined(__GFX11__) || defined(__GFX12__)`, and `cumm/gemm/algospec/core.py:79-80` offers AmdWmma for every `gfx12*`. The ROCm 10.2 clang defines `__GFX12__` for gfx1250, and there `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12` fail at codegen: "needs target feature wmma-128b-insts,wavefrontsize32" (reproduced with `--cuda-device-only -c`; `-fsyntax-only` does not show it). So a module containing an AmdWmma kernel fails to build when gfx1250 is targeted (auto-detect, explicit list, or hipRTC on that device), and the selector offers the family there. The same `__GFX12__` branches are in `cumm/gemm/amd_iters.py:166,192` and `cumm/gemm/algospec/amd.py:29,36`. Fix: key the gfx12 layout on `__gfx1200__ || __gfx1201__`, or on `__GFX12__ && !__gfx1250__`, and offer AmdWmma only for `gfx11*` and `gfx120*`.
3. **A kernel on a target whose body is guarded off is a silent no-op.** `cumm/gemm/constants.py:25-33` (`kernel_body_guard`) wraps the body in `#if defined(__HIP_DEVICE_COMPILE__) && (<device_guard>)` with no `#else` (`gemm/kernel.py:613`, `conv/kernel.py:777`). Nothing on the host compares the family with the device: `matmul2`/`implicit_gemm2` match the descriptor and launch, `min_arch` (1000,0) is never compared on HIP, and only the tests call `get_available_algo_str_from_gfx`. An AmdMfma kernel launched on gfx1100 from a multi-arch binary or a hipRTC module succeeds and writes nothing, so the output keeps its old contents with no error. The same holds for AmdWmma on CDNA. Fix: on HIP, emit `#elif defined(__HIP_DEVICE_COMPILE__)` + `__builtin_trap();` (HIP-only text, so CUDA output is unchanged), or check the family against `get_device_arch()` before launch.
4. **HIP float/half to int8 saturating conversion maps NaN to -128; CUDA gives 0.** `include/tensorview/gemm/math/numeric_convert.h:174-181`: `fminf(fmaxf(s, -128.0f), 127.0f)` returns -128 for NaN because `fmaxf` returns the non-NaN operand. Reproduced on gfx942: NaN and -NaN give -128, while raw `__float2int_rn(NaN)` gives 0. The CUDA path uses `cvt.rni/rzi.sat.s8.f32`, which converts NaN to 0. The path is reachable: SimtDP4A is offered on every gfx, and int8-output epilogues (`LinearCombination`, `Int8Inference`) convert element-wise through this code. Fix: return 0 for NaN before the clamp, and add an int8-output case with a NaN input to `test/test_gemm.py`, which today tests only `s8,s8,s32,s32,s32`.
5. **Output rounding of the matrix families is untested, and so is int8 output.** The tolerance (`test/gpu_utils.py:59-65`) is about 2 output ulps. Only the two 64x64x32 GEMM descriptors have f32 output (`test/test_gemm.py:200-202`). With 128x128, 128x64, split-K, Shuffle and every MFMA conv descriptor writing f16/bf16, simulation shows bf16 truncation in place of round-to-nearest-even passes every case (at most 0.81x atol). An accumulator rounded to fp16/bf16 per K step is caught only by the K=264, split-K and conv cases (1.1-3x atol) and passes at K=96. Fix: add an f32-output descriptor for each tile shape and at least one conv, and compare the f16/bf16 outputs against the fp64 reference rounded to the output type with round-to-nearest-even, with a tolerance of about 1 ulp.
6. **hipRTC from a ROCm wheel needs the ROCm devel files.** In the prebuilt branch, `cumm/constants.py:83-86` sets `CUMM_ROCM_PATH = _find_rocm_root()`, which is None without `include/hip/hip_runtime.h`. Every hipRTC kernel build reaches `TensorViewNVRTC.__init__` (`cumm/common.py:954-955`) -> `_get_hip_include_lib()` -> `_get_rocm_path()`, which fails with `AssertionError: ROCm not found, set ROCM_PATH` (`common.py:367-369`). The arch list it would compute is discarded anyway (`cumm/nvrtc/__init__.py:285-293` keeps only `-D` flags and takes `--offload-arch` from the device). So `cumm-rocm102` with `rocm[libraries]` alone, or with the core SDK a ROCm torch wheel brings, cannot JIT any kernel; prebuilt kernels are unaffected. Fix: on the prebuilt hipRTC path skip the arch list and tolerate a missing root (hipRTC carries its HIP headers; `compat.h` already skips `hip_runtime.h` under `__HIPCC_RTC__`), or require and document `rocm[devel]` with a clear error.
7. **`import cumm` preloads the pip HIP runtime regardless of what cumm was built against.** `cumm/__init__.py:29-33` calls `rocm_sdk.preload_libraries("amdhip64", "hiprtc")` whenever `CUMM_HIP_BUILD` holds and `rocm_sdk` is importable, with no prebuilt check and no try/except. A JIT build against `/opt/rocm` (rpath `/opt/rocm/lib`, `common.py:524-527`) in an environment that also has `rocm_sdk` (any TheRock torch wheel) runs on the pip runtime instead, or loads two runtimes when the sonames differ; a dlopen error makes `import cumm` fail. Fix: preload only for a prebuilt install, or when `CUMM_ROCM_PATH` is under the `rocm_sdk` root, and fall back to the normal loader on error.
8. **Windows: every hipRTC module raises FileNotFoundError.** `cumm/tensorview_bind.py:862-867` binds `cufilt` to return an empty string on Windows. `cumm/nvrtc/__init__.py:48-57` then shells out to `cu++filt`, which a ROCm machine does not have. `_code_object_int_constants` (`:198`) calls it for every mangled 4/8-byte symbol, and cumm's namespaced constants are always mangled (`_ZN...`). Fix: on HIP use `tv.cufilt` and fall back to the SDK's `llvm-cxxfilt` (or skip the symbol), never `cu++filt`. This belongs to the Windows round, but the code is on the branch now.
9. **`include/tensorview/hip/driver.h` does not compile on its own.** It uses `CUlinkState`/`CUjitInputType`, mapped in `compat.h:36-37` to `hiprtcLinkState`/`hiprtcJITInputType`, and includes only `<cuda.h>` and `core/common.h`. A standalone `-fsyntax-only` fails at lines 38, 42 and 48 ("unknown type name 'hiprtcLinkState'"). It builds today only because `cuda/nvrtc.h:24-26` includes `<nvrtc.h>` first. Fix: `#include <hip/hiprtc.h>`.
10. **`ptx()` and kPTX serialization return the binary code object on HIP.** `include/tensorview/hip/shim/nvrtc.h:19-20` maps `nvrtcGetPTX{,Size}` to `hiprtcGetCode{,Size}`. As a result the public `program.ptx()` / `tv.NVRTCModule.get_ptx()` (`cumm/tensorview/__init__.py:337-338`) fails in the Python str conversion, and `to_binary(kPTX)` (`cuda/nvrtc.h:161-164`) writes ELF bytes into a JSON string. No cumm path calls them on HIP, but downstream users can. Fix: throw "PTX is not available on HIP" from `ptx()` under `__HIP_PLATFORM_AMD__`, or map kPTX to the code object explicitly.
11. **Build-flag and detection hazards.**
    - (a) `-Wno-unused-value` (`cumm/common.py:436`) is a global clang++ flag (`:553`), so it reaches every downstream `.cu` file. It also silences `-Wunused-comparison`, probed: `a == b;` is no longer reported. Fix: re-enable that warning after it (`-Wunused-comparison`), or `(void)`-cast the ignored `hipError_t` results.
    - (b) `CUMM_ROCM=1` with no ROCm root found silently builds CPU-only (`cumm/constants.py:86-104`). Fix: raise.
12. **Commit messages claim what was not measured.** History stays (no amend). The fix round's commit body must state each correction, and the PR body must claim only measured facts. Where cheap, measure the claim instead of withdrawing it.
    - d97ee3c: "test/test_gemm.py ... runs on CUDA too", "On a CUDA machine nothing changes" and the unchanged generated CUDA kernels. There is no CUDA build or run. The generated-text identity is now shown by this review (above), but a CUDA compile and run are not.
    - d97ee3c: "CUMM_ROCM=1 selects ROCm when both are installed". Never exercised; only `CUMM_ROCM=0` was tested.
    - b283225: "nvcc happens to produce the expected code". Not measured on CUDA.
    - cf13215: "spconv uses this for about half of its implicit GEMM configurations". There is no source or measurement for it.
    - 2be1c04: MFMA "for gfx90a, gfx942 and gfx950". Run only on gfx942, gfx90a only compiled (in the wheel), and gfx950 never compiled by the porter. A reviewer probe compiled the two builtins for gfx950, but not the family. README.md:88 repeats the gfx950 claim.
    - 2be1c04: every throughput figure (MFMA, SIMT and hipblasGemmEx) was measured on zero-filled operands, undisclosed. "about 850 TFLOPS" is the f16 run only; bf16 was 804.
    - ce9325a: `cumm-rocm<major>` / `cumm-rocm10` (finding 1).
    - 8ddf07f: "The installed config declares the dependency the build used". Only the add_subdirectory path was tested, and the Test Plan sets `-DCUMM_DISABLE_CMAKE_INSTALL=ON`.
13. **README ROCm section.**
    - `README.md:88` names only AmdMfma and says "the SIMT kernels cover the other types and GPUs". AmdWmma is offered on gfx11/gfx12, and nothing in the README or the code (`cumm/gemm/wmma/amd.py`, `cumm/gemm/algospec/core.py:79`) says it has not run on RDNA hardware. Add that statement in both places, plus the gfx90a/gfx950 evidence state from finding 12.
    - `README.md:92` "from the ROCm package index" should give the exact index and the per-target `rocm-sdk-device-<gfx>` package the port was built with.
    - Finding 6's `rocm[devel]` need belongs here if it is not fixed in code.

Records corrected in place by this review: `plan.md` (lines 11, 49, 112, 173) and `surface.json` (packaging component) now name `cumm-rocm102`. In `notes.md`, the Install-as-a-dependency entry now carries the ruling's name, and the batch 4 performance table now discloses zero-filled operands for every row instead of the hipBLAS row only. The batch 6 lines that record the `cumm-rocm10` build are history and stay.

Lessons in this file: the four `## Lesson for ...` sections were checked against the code. The `*_sync` overload, hipRTC standard library, code-object constants and pccm/ccimport recipe lessons match it, and no correction is needed. The hipRTC lesson's "the machine that JIT-compiles needs the system C++ headers installed" is accurate: clang's HIP runtime wrapper provides no std headers under `__HIPCC_RTC__`.

Open questions for jeff are in the job's report: the upstream dense-iterator defect (batch 2), the empty-kernel fix choice, the commit-message corrections, AmdWmma before RDNA validation, and hipRTC from a wheel.
## CUDA 12.8 compile check at 8ddf07fb (2026-12-07, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check before review. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8, comparing fork `moat-port` 8ddf07fb6cf8 against its merge base, upstream d971d02 (`git merge-base origin/moat-port d971d02` = d971d02a0b29, 10 commits). Run-time behavior on CUDA is `cuda-not-validated`.

**Result:** pass. No CUDA regression found. With generator defaults the generated GEMM and convolution kernel source is byte-identical at both commits, nvcc command lines and warnings are identical, and every device code section of every cubin is byte-identical (the only whole-file differences come from the tree path). The NVRTC option list, generated code, PTX and cubins are identical too. Every difference found is an intended HIP-side addition or the `warp_res` initialization fix.

- Toolchain: nvcc 12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 in a venv made from the job venv, pccm 0.4.16, ccimport 0.4.4, pybind11 3.1.0, ninja 1.13.2 (capped at `-j64` by a wrapper because ccimport calls bare `ninja`), cmake 3.31.6. The two trees are worktrees at paths of the same length (`<job>/w-cumm/up` = d971d02, `<job>/w-cumm/hd` = 8ddf07fb), so `__FILE__` strings have the same length. cumm itself was not pip-installed: each tree goes on `PYTHONPATH`, with `cumm/__version__.py` written from `version.txt` (`<job>/w-cumm/scripts/prep_tree.sh`). Environment: `<job>/w-cumm/scripts/env.sh` (`ulimit -c 0`, `/usr/local/cuda/bin` on PATH, `CUMM_CUDA_ARCH_LIST=8.0`, and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX` unset).
- Detection: with nvcc on PATH, head reports `CUMM_HIP_BUILD False`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PATH None`, and `get_hip_build_kwargs()` returns `{}`. No command line in any build has `-x hip`, `--offload-arch` or clang++. Control run with nvcc removed from PATH: this host's `/opt/rocm` has no HIP headers, so head falls back to a CPU-only build. Precedence is from reading the code: the nvcc probe runs first, and `_find_rocm_root` is not called once it succeeds.
- core_cc (tensorview pybind extension): `python <job>/w-cumm/scripts/build_core_cc.py <tree>` calls `pccm.builder.build_pybind([ArrayPtr(), TensorViewBind(), AppleMetalImpl()], ..., std="c++14", verbose=True, **get_hip_build_kwargs())` exactly as `cumm/__init__.py` does, with an explicit build dir. Both commits build. Steps: 54 at d971d02, 57 at 8ddf07fb. After normalizing the tree path, the sorted command lines (56 vs 59) differ only by three added g++ TUs: `CompileInfo_is_hip_build.cc`, `CompileInfo_get_compiled_hip_arch.cc` and `CompileInfo_hip_arch_is_compiled.cc`. Flags of shared TUs are unchanged. Only one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`) exists at each commit, with the same command line. Generated source diff: the three `CompileInfo` declarations and pybind lines, plus the new `get_device_arch` binding (returns `"sm_XY"` under `#else` of `__HIP_PLATFORM_AMD__`). Warnings: 8 lines at each commit, identical (6x `#pragma once in main file` from ccimport's PCH step; 2 lines of nvcc's "architectures prior to sm_75" notice for that `.cu`, which has no `-gencode`). The import-time JIT build (`cumm/build/core_cc`, run by `cumm/__init__.py` because pccm reports the tree as an editable install) produces the same `build.ninja` apart from the same three added TUs.
- Import (step 7): `PYTHONPATH=<tree> python <job>/w-cumm/scripts/import_check.py`. `import cumm.tensorview` works at both commits. `CompileInfo.get_compiled_cuda_version()` = (12, 8) and `get_compiled_cuda_arch()` = [(8, 0)] at both. At head, `is_hip_build()` = False and `get_compiled_hip_arch()` = []. `tv.get_compute_capability()` (both) and `tv.get_device_arch()` (head) raise RuntimeError from `cudaGetDevice`, as expected with no NVIDIA driver.
- Kernel generation and nvcc compile (`<job>/w-cumm/scripts/run_kgen.sh`, which runs `<job>/w-cumm/scripts/gen_kernels.py <tree> gemm|conv`; cumm's own pccm generation through `build_pybind`, `std="c++17"`, as the test build phases do):
  - GEMM, sm_80: `GemmMainUnitTest().all_params` (the default list, `CUMM_DEBUG` unset), plus 14 Ampere kernels (f16 TensorOp 16x8x16 and 16x8x8, stages 3/4; s8 16x8x32/16x8x16 row-col-row). That is 226 kernels: Simt 78, SimtDP4A 30, Volta 36, Turing 68, Ampere 14. The list is the same at both commits (`kgen_gemm_names.txt` identical). Results: 9125 generated files and 656830 lines, byte-identical (`diff -r`, only the binary `.gch` differs); 253 ninja steps (243 nvcc) at both, all OK; command lines identical after path normalization; warnings: 1 at each commit (`#pragma once` in the PCH header), identical.
  - Convolution, sm_75 + sm_80: 30 kernels. Simt 12 (dense 2D/3D f32, dense 2D f16, sparse 3D fwd/dgrad/wgrad f32 and f16); Volta TensorOp 8x8x4 and Turing 16x8x8 (each: dense 2D fwd/dgrad, sparse 3D fwd/dgrad/wgrad, f16); Ampere 16x8x16 stage 3 (sparse 3D only); and a Turing s8 sparse forward with `int8_inference`. Dense Ampere was left out because cumm always picks the multistage mainloop for dense Ampere, and the dense Optimized iterators have no multistage load (an AttributeError at both commits). Results: 1394 files and 104310 lines, byte-identical; 103 commands (97 nvcc) at both, identical; warnings identical at both commits: 12x `#177-D` unused `result`/`op_type` in the `matmul_split_*` host files, and 30x the pre-sm_75 notice for the host-only `.cu` files.
- Device code (`python -I <job>/w-cumm/scripts/cubin_compare.py`): `cuobjdump -xelf all` extracts every embedded cubin, then every ELF section is compared. No SASS listing: `nvdisasm` is not in `/usr/local/cuda/bin` on this host, and the fleet guard refused a pip install of `nvidia-cuda-nvdisasm-cu12` into the scratch venv. The raw byte comparison of code sections is stricter anyway. GEMM: 243 objects, 243 cubins, 226 `.text.*` kernel sections, all byte-identical. Conv: 67 objects, 104 cubins (sm_75 + sm_80), 60 `.text.*` sections, all byte-identical. Every cubin file differs as a whole, from two path-derived things only: nvcc's `_INTERNAL_<hash>_` symbol prefix in `.strtab` (the hash comes from the source path), and, in 4 sm_75 cubins (the 3 Ampere convs and the s8 conv), the `__FILE__` string of the "this arch isn't supported!" assert in `.nv.global.init`. With those two normalized, 0 sections differ.
- NVRTC (step 5): `<job>/w-cumm/scripts/nvrtc_check.py` calls `cumm.nvrtc.create_nvrtc_code` with `add_arch_flag=False`, because `get_compute_capability` needs a device; it appends `--gpu-architecture=sm_80` and compiles with real NVRTC through core_cc's `NVRTCProgram` binding (no device or driver needed). `<job>/w-cumm/scripts/nvrtc_compare.py` does the comparison. Cases: 21 per configuration (4 GEMM kernels, Simt f32/f16, Turing f16, Ampere f16, plus 3 sparse conv kernels, Simt f32 fwd, Turing f16 fwd, Ampere f16 wgrad, each in ConstantMemory, KernelAndCPU and Direct mode). The option list is identical at both commits, with `-I` and the path still two separate options. Head's list for the default configuration: `["-std=c++14","-DTV_ENABLE_HARDWARE_ACC","-I","/usr/local/cuda/targets/x86_64-linux/include","-I","<job>/w-cumm/hd/include","--gpu-architecture=sm_80"]`. Four configurations, with identical results and error text at both commits:
  - cumm's default for a source/JIT install (c++14, no bundled libcudacxx): 21/21 fail with `identifier "FP_NAN" is undefined` (and the other `FP_*` names) in `gemm/dtypes/half.h`/`bfloat16.h`.
  - c++17: the same failure.
  - libcudacxx from cccl v2.8.0 (6d02e11d, the wheel layout's `libcudacxx_include`) put first, as `TensorViewNVRTC` does for a wheel: fails with `qualified name is not allowed` at `namespace CUDA_NAMESPACE_STD` (`cuda::std` needs C++17).
  - c++17 plus libcudacxx: the 9 conv cases compile. PTX (4266-9739 lines each), cubins (184-278 KB) and lowered names are identical after path normalization. The 12 GEMM cases fail with `namespace "std" has no member "min"` in the generated `MaskTileIterator.h`, which comes from `std::min` in `cumm/gemm/mask_iters.py` line 844.

  These failures are upstream and NVRTC-environment behavior, identical at d971d02, and not caused by the port. The c++17 plus libcudacxx PTX identity also covers the `core/rtc_std.h` -> `nvrtc_std.h` indirection, because the NVRTC TU includes `tensorview.h`, `core/array.h` and `dtypes.h` through it.
- Changed headers alone (step 6, `<job>/w-cumm/scripts/header_check.sh`): each header goes into a one-line `.cu` built with `nvcc -std=c++17 -arch=sm_80 --expt-relaxed-constexpr -I<tree>/include`, with and without `-DTV_ENABLE_HARDWARE_ACC`. That is 22 headers (`git diff --name-only d971d02 8ddf07fb -- include/` without `include/tensorview/hip/`; `core/rtc_std.h` exists only at head). The 12 HIP-only files (`hip/compat.h`, `hip/driver.h`, 10 `hip/shim/*.h`) are excluded; on CUDA they are installed but never included. With `-DTV_ENABLE_HARDWARE_ACC`, all 22 compile at both commits with 0 warnings (head: `core/array.h`, `core/arrayops/mathbase.h`, `core/defs.h`, `core/mp_helper.h`, `core/printf2.h`, `core/rtc_std.h`, `cuda/device_ops.h`, `cuda/driver.h`, `cuda/kernel_all.h`, `cuda/nvrtc.h`, `dtypes.h`, `gemm/arch/{memory,semaphore,transpose}.h`, `gemm/dtypes/{bfloat16,half}.h`, `gemm/math/numeric_convert.h`, `hash/hash_core.h`, `math/fastmath.h`, `parallel/ops.h`, `tensor.h`, `tensorview.h`). Without the define, `gemm/dtypes/half.h` and `bfloat16.h` (41 errors), `gemm/math/numeric_convert.h` (66) and `parallel/ops.h` (2) fail at both commits, and `cuda/nvrtc.h` gives 2x `#550-D` at both. The logs match apart from source line numbers.
- Preprocessing (`<job>/w-cumm/scripts/preprocess_compare.sh`): `nvcc -keep` on `tensorview.h`, `tensor.h`, `core/all.h` and `parallel/ops.h` (the same flags with `-DTV_ENABLE_HARDWARE_ACC`), comparing the device pass `.cpp1.ii` and the host pass `.cpp4.ii` after normalizing the tree path, line markers and the `__LINE__` value inside the assert/check macro strings. `tensorview.h` (74275/72891 lines), `tensor.h` (86291/84907) and `core/all.h` (49494/48075) are identical at both commits. `parallel/ops.h` (78740/77901) differs in exactly one line per pass: `T warp_res;` -> `T warp_res = T(0);` (b283225). The rtc_std.h level does not appear on the nvcc path because `TV_PARALLEL_RTC` is not defined there, as expected.
- CMake (`<job>/w-cumm/scripts/cmake_check.sh`): configure and install at both commits finds CUDAToolkit 12.8.93, and the installed `share/cmake/cumm/{cummConfig,cummConfigVersion,cummTargets}.cmake` are identical. On CUDA the install now also ships `core/rtc_std.h` and the 12 `include/tensorview/hip/` headers (inert). A small CUDA consumer (`<job>/w-cumm/scripts/consumer/`, `find_package(cumm)`, a kernel through `tv::cuda::Launch` on a `tv::Tensor`) builds against each install with the same nvcc command line. It was not run.
- Python files that run on CUDA (`algospec/all.py` imports of the AMD families, `gemm/kernel.py`/`conv/kernel.py` warp_size/device_guard defaults, `kernel_body_guard`, `turing.py` `warp_size`) were all exercised by the generation above and gave byte-identical CUDA text.
- Scratch side effect: the nvcc-less control import rebuilt head's import-time core_cc as CPU-only; importing again with nvcc on PATH restored the CUDA build before the final import check. Tracked files in both worktrees are unmodified.

Not checked: running anything on an NVIDIA GPU (GEMM/conv results, NVRTC module load and launch, `get_device_arch` returning `sm_XY`, `atomicAggInc`/hash behavior with the `warp_res` fix), SASS listings (no nvdisasm), sm_86/sm_90 targets, the CUDA wheel build (`CUMM_DISABLE_JIT=1` with bundled libcudacxx), and Windows/MSVC.

## Porter round 2 -- 2026-12-07, linux-gfx942 (fleet job, headless)

Requested by Jeff Daily: fix review findings 1, 2, 4, 5, 6 (except runtime compilation from an installed wheel), the README finding, and the commit-message corrections; measure what is cheap; leave the rest for his rulings. MI300X, GPU pinned by `HIP_VISIBLE_DEVICES`. Fork `moat-port` 8ddf07f -> **c65dcfa**, 7 new commits on top (no rebase, amend or force), pushed; `advance-head cumm c65dcfa86362b9d885b0fbe8b6a47b58a37215ed` run from `porting`.

Environment: the ROCm 10.2 SDK, pccm 0.4.16 and ccimport 0.4.4 were copied (cp -a, not moved) from the previous porter job's venv into this job's venv, plus `portalocker` and `fire` from PyPI (the hipRTC inliner tests fail with `ModuleNotFoundError: portalocker` without it). The fork clone was copied too, then `git clean -fdX` (its build trees held the old job's absolute paths), `protect-fork cumm` re-run (its pre-push hook named the old job's paths), and `pip install --no-build-isolation --no-deps -e .` (installs `cumm-rocm102` now). Re-verified from scratch: core_cc JIT build 54 steps, 0 compiler warnings; full suite below.

### Commits

| sha | title | review finding |
|---|---|---|
| dacfdf1 | [ROCm] Name ROCm builds after the ROCm version they were built with | 1, 7 (import preload) |
| f60ca93 | [ROCm] Build the WMMA kernels only for targets that have WMMA | 2 |
| 1972004 | [ROCm] Convert NaN to 0 in the HIP float to int8 conversion | 4 |
| 2b1f2a3 | Test output rounding and int8 outputs of the GEMM and conv kernels | 5 |
| f6a3ce9 | Discard ignored runtime API results explicitly (shared code, no prefix) | 11a |
| 4bc995b | [ROCm] Fix runtime compilation and build details on HIP | 8, 9, 10, 11a, 11b |
| c65dcfa | [ROCm] Document the AMD kernel families and the ROCm package index | 13, 12 |

(Finding numbers are the Review 2026-12-07 list above.)

### What changed, per finding

- **1, wheel name.** `setup.py` names every ROCm build `cumm-rocm<major><minor>` from the ROCm root the build uses (`include/rocm-core/rocm_version.h`, else `.info/version`); `CUMM_ROCM_VERSION` removed; `CUMM_CUDA_VERSION` on a ROCm build and an undeterminable ROCm version are refused. setup.py loads `cumm/constants.py` by file path, so naming does not import the cumm package. Decision taken here (not in the ruling): the name is stamped on every ROCm build, editable installs included, not only when building a wheel, so a ROCm build can never be published as plain `cumm`.
- **7, runtime preload.** `rocm_prebuilt.txt` gains a second line, the ROCm `major.minor`. `cumm/__init__.py` preloads `amdhip64`/`hiprtc` from `rocm_sdk` only for a prebuilt wheel, only when `rocm_sdk.__version__` has the wheel's major.minor (else ImportError naming both), and falls back to the normal loader with a warning if the preload throws. JIT/editable builds don't import rocm_sdk.
- **2, gfx1250.** WMMA guard and the gfx12 layout branches use explicit target macros: gfx11 layout `__gfx1100__`..`__gfx1103__`, `__gfx1150__`..`__gfx1153__`; gfx12 layout `__gfx1200__`, `__gfx1201__` (`AMD_WMMA_GFX11`/`AMD_WMMA_GFX12` + `amd_target_guard()` in `cumm/gemm/algospec/core.py`). Probe: the f16 builtins compile for all ten of those and for gfx11-generic/gfx12-generic, and fail for gfx1250 and gfx1251 ("needs target feature wmma-128b-insts,wavefrontsize32"). Generic targets are deliberately not in the list (their macros differ; no generic targets are built).
- **4, int8 NaN.** `HipFloatToInt8Saturate` returns 0 for NaN before the fminf/fmaxf clamp. Finding on reachability (corrects the review's "the path is reachable" claim): every int8 kernel HIP can build is SIMT, whose output op count is 1 (`cumm/gemm/algospec/simt.py:364`), and both `LinearCombination` (through `gemmmath.Clamp`) and `Int8Inference` (count == 1 branch) clamp with `tv::math::maximum<float>` = `fmaxf` before converting, on CUDA and on HIP alike. So NaN gives -128 in those epilogues on both platforms (CUDA by source reading plus the documented fmaxf semantics; HIP measured), and the converter difference was only visible through direct use of the public converter. A generator change making HIP skip the Int8Inference clamp like CUDA sm72+ was written, found to affect no HIP kernel (count is always 1), and reverted.
- **5, tests.** `gpu_utils.assert_rounded_output`: fp16/bf16 output of an fp32 accumulator must be the fp64 reference rounded to nearest even, at most 1 ulp (+ accumulator allowance) everywhere and at most 5% of elements different; applied in `run_gemm_case` (except split-K serial, which rounds per slice) and in every conv check (`_check`). New descriptors: AmdMfma GEMM f32 output for the 128x128 and 128x64 tiles, MFMA dense conv forward with f32 output; SIMT DP4A GEMM `s8,s8,s8,s32,s32` and `s8,s8,s8,s32,f32`; SIMT DP4A int8 inference conv (per-channel scale with one NaN channel, bias). New `test_float_to_int8` (all four float/half to int8 converters, NaN, inf, out of range, ties).
- **8, cu++filt.** `cumm.nvrtc.cufilt` on HIP falls back to `llvm-cxxfilt` from the ROCm root or PATH, else raises.
- **9, driver.h** includes `<hip/hiprtc.h>`; standalone `-fsyntax-only` compiles.
- **10, ptx()** throws "PTX is not available on HIP, use cubin() for the code object" under `__HIP_PLATFORM_AMD__`; the shim's `nvrtcGetPTX*` -> `hiprtcGetCode*` mapping is removed, so nothing maps PTX to the code object any more.
- **11a, warning flag.** `-Wno-unused-value` (clang++) and `-Wno-unused-result` (g++) removed. clang has no narrower switch for nodiscard-on-a-type (it is part of `-Wunused-value`) and HIP's `__HIP_NODISCARD` has no opt-out macro, so the 8 ignoring sites (23 warnings per TU) got `(void)` casts instead: `core/common.h` (`cuGetErrorString` in `TV_CUDADRV_RESULT_CHECK`, 16 sites), `tensor.h` (3), `contexts/core.h`, `profile/cuda_profiler.h`, `cuda/nvrtc.h` (2).
- **11b.** `CUMM_ROCM=1` with no ROCm root found raises RuntimeError.
- **13, README.** Families with targets and evidence (AmdMfma tested gfx942, built gfx90a/gfx950; AmdWmma built, not run on RDNA; gfx1250 SIMT only), selection by gfx, `--index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.*" rocm-sdk-device-gfx942` (index checked: HTTP 200, lists rocm-sdk-device-gfx90a/942/950; TheRock RELEASES.md names it as the stable index), the `cumm-rocm<major><minor>` name and the import-time version check.
- **12, commit-message corrections** are in the bodies of dacfdf1 (cumm-rocm10), 4bc995b (CUMM_ROCM=1), 1972004 (int8 PTX semantics) and c65dcfa (CUDA claims, warp_res, the withdrawn "spconv uses this for about half", MFMA target evidence, zero-filled benchmarks, CMake install). **Correction to c65dcfa itself:** its body says "Nothing in this series has been compiled with nvcc or run on an NVIDIA GPU". That was true when written, but the mi355 CUDA 12.8 compile check of 8ddf07f (section above) landed during this round. The PR body must say that 8ddf07f was compiled with nvcc 12.8, that c65dcfa is still owed that check, and that nothing has run on an NVIDIA GPU.

### Measurements (all GPU runs under `timeout`, `ulimit -c 0`)

    CUMM_HIP_ARCH_LIST=gfx942 python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    46 passed, 2 skipped in 47.79s     (clean test/build; skips = AmdWmma GEMM and conv, no RDNA device)

- Mutation checks: NaN check removed -> `test_float_to_int8` fails, 8 elements -128 instead of 0. HIP `NumericConverter<bfloat16_t, float, round_to_nearest>` changed to truncation -> the bf16 AmdMfma GEMM and conv cases fail the new rounding check (50.6% / 49.9% of outputs differ) and pass the old tolerance. Numpy model of an accumulator rounded to the output type every 16 K: old tolerance passes at K=96 and fails at K=264; new check fails at both, for fp16 and bf16. (A first mutation, the epilogue converter switched to `round_toward_zero`, wrote all zeros: the generic half rz array path is not usable as a mutation probe.)
- **gfx1250**: `CUMM_HIP_ARCH_LIST="gfx942;gfx1100;gfx1151;gfx1201;gfx1250"`, AmdWmma GEMM test module (40 kernels) and conv module (11 kernels) build with 0 errors (`agent_space/g1250/build_wmma.py`). Code object of `AmdWmma_f16f16f16f32f32ttt_m64n64k32m32n32k32` unbundled per target (`objcopy --only-section=.hip_fatbin`, `clang-offload-bundler --unbundle --targets=hip-amdgcn-amd-amdhsa--<gfx>`, `llvm-objdump -d | grep -c v_wmma`): gfx1100 8, gfx1151 8, gfx1201 8, gfx1250 0, gfx942 0. Negative control: old guard, `"gfx1201;gfx1250"` -> build fails with the review's error. Selector: AmdWmma offered for gfx1100/1151/1201, not for gfx1250, gfx1251, gfx1030.
- **gfx950 MFMA (compile only; no gfx950 GPU reachable from this job)**: `CUMM_HIP_ARCH_LIST="gfx90a;gfx942;gfx950"`, AmdMfma GEMM (40) and conv (11) modules build with 0 errors. v_mfma per kernel: f16 128x128x32 GEMM 32x `v_mfma_f32_16x16x16_f16` on gfx942/gfx950 (`16x16x16f16` on gfx90a); bf16 128x64x32 GEMM 16x `v_mfma_f32_16x16x16_bf16` (gfx90a `16x16x16bf16_1k`); bf16 64x64 conv 8 per target.
- **Benchmarks**, MI300X, 4096^3, operands uniform in [-1, 1], 10-run mean after 3 warm-up (`agent_space/bench/bench2.py`, `agent_space/bench/blas_bench2.cpp`):

| kernel | random ms | random TFLOPS | zeros TFLOPS |
|---|---|---|---|
| AmdMfma f16->f16, 128x128x32 / 64x64, B row-major | 1.48 | 92.9 | 96.1 |
| AmdMfma bf16->bf16, same | 1.43 | 96.3 | 97.1 |
| AmdMfma f16, B column-major (`tnt`) | 1.25 | 109.8 | 116.6 |
| Simt f32 128x128x8 | 30.97 | 4.4 | 5.2 |
| Simt f16 (f32 acc) 128x128x8 | 297.58 | 0.5 | 0.5 |
| hipblasGemmEx f16 (f32 compute) | 0.267 | 514.5 | 863.6 |
| hipblasGemmEx bf16 | 0.246 | 557.9 | 885.1 |

  On random data AmdMfma reaches 18% (f16), 17% (bf16), 21% (f16 tnt) of hipBLAS; zero-filled operands inflate hipBLAS by about 1.6x and the cumm kernels by 1-6%.
- **CMake install path** (`agent_space/cmakeinstall`): `cmake -S <src> -B build-cumm -G Ninja -DCMAKE_INSTALL_PREFIX=<prefix> -DCMAKE_PREFIX_PATH=<rocm root> -DCMAKE_CXX_COMPILER=<root>/lib/llvm/bin/amdclang++ && cmake --build build-cumm && cmake --install build-cumm`; installed `cummTargets.cmake` has `INTERFACE_INCLUDE_DIRECTORIES "${_IMPORT_PREFIX}/include;${_IMPORT_PREFIX}/include/tensorview/hip/shim"`, `TV_ENABLE_HARDWARE_ACC;__HIP_PLATFORM_AMD__`, `hip::host;OpenMP::OpenMP_CXX`; `cummConfig.cmake` has `find_dependency(hip)`. Consumer (`find_package(cumm REQUIRED)`, `cumm::cumm`, HIP_ARCHITECTURES gfx942) configured with `-DCMAKE_PREFIX_PATH="<prefix>;<root>" -DCMAKE_HIP_COMPILER=<amdclang++> -DCMAKE_CXX_COMPILER=<amdclang++> -DCMAKE_HIP_COMPILER_ROCM_ROOT=<root>`, built with 0 warnings, run with empty LD_LIBRARY_PATH: "sum 100.000000".
- **Wheel**: `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST="gfx90a;gfx942;gfx950" pip wheel <src> --no-build-isolation --no-deps` -> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1.7 MB, 253 files, no libcudacxx), marker "gfx90a gfx942 gfx950" / "10.2". Installed with `--target`, imported with `python -I` from /tmp with empty LD_LIBRARY_PATH: prebuilt True, `(10, 2)`, GPU round trip OK, libamdhip64 from `_rocm_sdk_core/lib`. Marker edited to 10.3 -> ImportError naming both versions. Editable install: rocm_sdk not imported, libamdhip64 from the run path. `python setup.py --name` -> cumm-rocm102; with `CUMM_CUDA_VERSION=12.4` -> ValueError.
- **Detection** (`agent_space/rocm_env.py` loads constants.py with rocm_sdk hidden; this host has no /opt/rocm): `CUMM_ROCM=1` -> RuntimeError; unset or 0 -> CPU-only. With a stand-in `nvcc` on PATH (prints a 12.4 banner): unset -> CUDA build (HIP False), `CUMM_ROCM=1` -> HIP build. No nvcc build was done.
- **Demangler fallback**: with `tv.cufilt` replaced by a stub returning "", `cufilt("_ZN8rtc_conv13kSizeOfParamsE")` -> `rtc_conv::kSizeOfParams` via `<root>/lib/llvm/bin/llvm-cxxfilt`. Not run on Windows.
- **ptx()**: a one-kernel `tv.NVRTCModule` compiles (code object 4640 bytes); `get_ptx()` and `to_binary(kPTX)` raise the new RuntimeError.
- Observed, not changed: test-module builds print `-Wdeprecated-literal-operator` from `gemm/dtypes/float8.h` (1536 lines in the 5-target WMMA build) and `-Wparentheses-equality` from generated `matmul_split_*` host files; neither comes from this round and neither was hidden by the removed flags. pip reports pccm 0.4.16 wants `lark>=1.0.0` while the venv has lark 0.12.0 (pre-existing in the image-derived venv; nothing failed).

### Pending, for Jeff's rulings (not changed this round)

1. **Finding 3, silent no-op kernels.** A kernel whose body is compiled out for the device it runs on (AmdMfma on RDNA, AmdWmma on CDNA, and now also AmdWmma on gfx1250/gfx1251 or a generic target) still launches and writes nothing. Options: emit `#elif defined(__HIP_DEVICE_COMPILE__)` + `__builtin_trap();` in `kernel_body_guard` users (HIP-only text; a trap aborts the process with a GPU fault), or a host check of the descriptor's family against `get_device_arch()` before launch in `matmul2`/`implicit_gemm2` (clear exception, generated host code changes on HIP only). Ruling needed: device trap or host check.
2. **Runtime compilation from an installed wheel (finding 6).** Unchanged: a `cumm-rocm102` wheel with `rocm[libraries]` only (no devel files) fails every hipRTC build in `_get_rocm_path()` with "ROCm not found". Ruling needed: code fix (tolerate a missing root on the prebuilt hipRTC path, skip the discarded arch list) or a documented requirement (`rocm[devel]`) with a clear error.
3. **Whether AmdWmma is offered before RDNA validation.** It is offered by `get_available_algo_str_from_gfx` on the ten gfx11/gfx120x targets and the README says it has not run on an RDNA GPU. Ruling needed: keep offering it, or withhold it until the wave32 validators pass on gfx11 and gfx12.
4. **Upstream dense-iterator defect** (batch 2: dense Optimized iterators correct only for size-preserving convolutions; `calc_output_dims` with dilation; dense backward weight does not compile). The mi355 check also hit "dense Ampere has no multistage load" (AttributeError at both commits). Ruling needed: file an upstream issue (a person's GitHub write) or leave it.

### What the review must check

- The seven commits 8ddf07f..c65dcfa only; earlier commits were reviewed at 8ddf07f.
- dacfdf1: setup.py loading `cumm/constants.py` by path at the top of setup.py on every platform (it runs the nvcc probe and, without nvcc, the ROCm search); naming on every ROCm build including editable installs (my choice, see finding 1 above); the marker format change (second line) and its parsing; the ImportError on a ROCm minor mismatch, which also fires when a TheRock torch wheel brings another `rocm_sdk` minor -- intended, but it is a hard failure.
- f60ca93: the target lists against the ISA (gfx1103 and gfx1150-1153 were only compile-probed, not checked against documentation); `from cumm.gemm.algospec.core import` in `wmma/amd.py` and `from cumm.gemm.wmma.amd import WMMA_GFX12_GUARD` in `amd_iters.py` (import cycles on CUDA builds, where `algospec/all.py` imports the AMD modules).
- 1972004 / 2b1f2a3: the reachability conclusion for finding 4 (the int8 epilogues clamp with fmaxf first, NaN -> -128 on both platforms, tests encode that); the 5% mismatch threshold and the 1-ulp bound of `assert_rounded_output` (wgrad reduces over 3000 points); that the new SIMT tests also run on CUDA (f16 SIMT outputs now get the strict check there, and `test_float_to_int8` needs `TV_DEVICE_COMPILE`).
- f6a3ce9: the eight `(void)` casts are in shared CUDA code (compiles identically; needs the nvcc check).
- 4bc995b: removal of both warning flags (no remaining nodiscard warning in core_cc or the test modules); `cufilt` fallback; `ptx()` throw and the removed shim mapping (anything else that relied on `nvrtcGetPTX` on HIP?); the CUMM_ROCM=1 error.
- c65dcfa: README claims vs the evidence above; the stale "nothing compiled with nvcc" sentence in its body (see finding 12 above) for the PR body.
- `python3 utils/jargon.py --port cumm` clean and `utils/prose.py` clean on all seven bodies at push time.

### CUDA-side changes in 8ddf07f..c65dcfa (for the nvcc check on the mi355 host)

Lines a CUDA build compiles or runs that changed:
- Headers compiled by nvcc: `include/tensorview/core/common.h` (`(void)cuGetErrorString` inside `TV_CUDADRV_RESULT_CHECK`), `tensor.h` (3x `(void)cudaFree/cudaFreeHost`), `contexts/core.h` (`(void)cudaStreamDestroy`), `profile/cuda_profiler.h` (`(void)cudaEventDestroy`), `cuda/nvrtc.h` (2x `(void)wrapper_.cuDrv...`; `ptx()` gains an `#if defined(__HIP_PLATFORM_AMD__)` branch with the CUDA code in `#else`). `gemm/math/numeric_convert.h` changes only inside `#if defined(__HIP_DEVICE_COMPILE__)`; `hip/driver.h` and `hip/shim/nvrtc.h` are HIP-only.
- Python that runs on CUDA: `setup.py` (executes `cumm/constants.py` by path at import; CUDA naming unchanged, should still give `cumm-cu128` with `CUMM_CUDA_VERSION=12.8`); `cumm/constants.py` (new `_read_rocm_version`, `CUMM_ROCM_BUILD_VERSION` None on CUDA; `CUMM_ROCM=1` without ROCm now raises); `cumm/__init__.py` (preload only for a ROCm prebuilt; new `re`/`warnings` imports); `cumm/nvrtc/__init__.py` (cufilt HIP branch; new `shutil` import); `cumm/common.py` (HIP-only flag lists); `cumm/gemm/algospec/core.py` (new `AMD_WMMA_GFX11/12`, `amd_target_guard`), `cumm/gemm/wmma/amd.py`, `cumm/gemm/amd_iters.py`, `cumm/gemm/algospec/amd.py` (module-level guard strings, imported on CUDA through `algospec/all.py`; new cross-imports).
- Tests that run on CUDA: `test/test_gemm.py` (new SimtDP4A `s8,s8,s8,s32,s32` and `s8,s8,s8,s32,f32` descriptors, `params.alpha`/`beta` now set, strict rounding check for f16 SIMT outputs), `test/test_conv.py` (`_check`, new `test_int8_inference_conv` with SimtDP4A), `test/test_tensorview_gpu.py` (`to_int8_kernel`, body under `TV_DEVICE_COMPILE`), `test/gpu_utils.py`.
- Suggested check: rerun the 8ddf07f scripts at c65dcfa -- generated GEMM/conv kernel text identical to 8ddf07f, header compile of the six headers above with and without `-DTV_ENABLE_HARDWARE_ACC`, core_cc build, `CUMM_CUDA_VERSION=12.8 python setup.py --name`, and an nvcc build of the `test_gemm.py` SIMT module (with the new int8 descriptors), the `test_conv.py` int8 inference module and the `test_tensorview_gpu.py` module.

## Lesson for cuda-to-rocm: replacing `cvt.sat` to int8 with fminf/fmaxf turns NaN into -128

For faults-numeric (or wherever saturating conversions are listed). CUDA's saturating float-to-integer conversions (`cvt.rni.sat.s8.f32`, `cvt.rzi.sat.s8.f32`, and the `__float2int_*` family with saturation) convert NaN to 0. A HIP replacement written as `fminf(fmaxf(x, -128.f), 127.f)` followed by `__float2int_rn` returns -128 for NaN, because `fmaxf` returns its non-NaN operand. Check `__builtin_isnan(x)` first and return 0. Before changing callers, check whether they clamp with `fmaxf`/`fminf` themselves before converting (CUTLASS-style epilogues do for scalar outputs): those give -128 on CUDA too, and a test should expect that. Seen on a codegen GEMM library, 2026-12, ROCm 10.2.

## Lesson for cuda-to-rocm: `__GFX12__` includes gfx1250, which lacks the gfx12 WMMA builtins

For faults-wavefront.md or the matrix-instruction notes. With the ROCm 10.2 clang, `__GFX12__` is defined for gfx1250 and gfx1251, where `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12` fail at code generation ("needs target feature wmma-128b-insts,wavefrontsize32"). `-fsyntax-only` does not show it; compile with `--cuda-device-only -c`. In the device pass, `__has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)` is target-aware (probed: true for gfx1201, false for gfx1250 and gfx942), so it is a usable guard where a builtin-level check fits. Otherwise guard WMMA code with explicit target macros (`__gfx1100__` ... `__gfx1103__`, `__gfx1150__` ... `__gfx1153__` for the gfx11 layout, `__gfx1200__`/`__gfx1201__` for the gfx12 layout) and select kernels on the host by the same target list, not by a `gfx11`/`gfx12` prefix. Seen 2026-12.

## Ruling 2026-12-07: kernels compiled out for the running GPU trap (review finding 3)

Jeff ruled (a): a device trap only. In each matrix-instruction family's mismatched branch (MFMA on RDNA, WMMA on CDNA or gfx1250), use `#elif defined(__HIP_DEVICE_COMPILE__)` followed by `__builtin_trap();`, with a short comment saying why (kernel selection on HIP offers only supported families, so reaching this means a selection bug or a forced algorithm, and failing loudly beats silent zero output). No host-side pre-launch check. HIP-only text, so the generated CUDA kernels stay identical.

## Ruling 2026-12-07: runtime compilation from an installed wheel (review question 5)

Jeff ruled (a): fix it in code, so that a `cumm-rocm102` wheel installed with only the ROCm runtime packages can compile kernels at run time through hipRTC, without `rocm[devel]`. The reviewer traced the failure to an arch-list lookup this path does not use; hipRTC supplies its own HIP headers. Prove it from a clean venv that has only the runtime packages.

## Ruling 2026-12-07: WMMA covers every RDNA target and is validated, not footnoted (review question 4)

Jeff ruled: WMMA is part of cumm for gfx11 and gfx12, including gfx115x and gfx1250, so each of those targets needs validation on hardware. A README or release note is not a substitute. gfx1250 therefore needs its own WMMA kernels (its WMMA instructions differ from gfx11/gfx120x), not an exclusion. Validation order: gfx1100 (rx7900) and gfx1201 first, then gfx1250 (the shared mi450 host, when free), and gfx1151 on the Windows laptop last, per the laptop rule.

## Porter round 3 -- 2026-12-08, linux-gfx1100 (fleet job, headless)

Ordered by Jeff Daily's rulings of 2026-12-07 (trap, runtime compilation, WMMA above). The project was `ported` at c65dcfa and moatlib refuses `porting` from `ported`, so by Jeff's instruction the lock was taken with `port-lock cumm --take linux-gfx1100` (2026-12-08T00:16:07Z). Host: Radeon Pro W7800 48GB (gfx1100, wave32), GPU pinned by `HIP_VISIBLE_DEVICES` (HIP device 3 = PCI 26:00.0, idle; another container was loading a different GPU). Fork `moat-port` c65dcfa -> **aa481c8**, 4 commits on top (no rebase, amend or force), pushed; `advance-head cumm aa481c8b0b603f8376ba2d8c954815a01de0e9c1` run; stage stays `ported`.

Toolchain: TheRock ROCm 10.2.0 wheels installed into the job venv (`rocm[libraries,devel]==10.2.*` + `rocm-sdk-device-gfx1100==10.2.*`, index `https://stable.repo.amd.com/rocm/whl-next/`); the venv's inherited 10.1 symlinks (job-local `venv-base-links`) were moved aside so only 10.2 is visible. `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel`; `rocm-sdk test` OK (27 tests). Compiler the builds invoke: `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)". pccm 0.4.16, ccimport 0.4.4, pybind11 3.0.1, Python 3.11.17. Fork cloned fresh into `projects/cumm/src`, `protect-fork cumm` run, `pip install --no-build-isolation --no-deps -e .` (cumm-rocm102).

### Commits

| sha | title | item |
|---|---|---|
| e4e6dfb | [ROCm] Give HIP GEMM and conv kernels launch bounds of their block size | 1 (WMMA performance, found while benchmarking) |
| 13a5091 | [ROCm] Add gfx1250 to the WMMA GEMM and convolution kernels | 2 (WMMA ruling) |
| 5e7f4bc | [ROCm] Trap in AMD matrix kernels run on a GPU without the instructions | 3 (finding 3, trap ruling) |
| aa481c8 | [ROCm] Compile kernels at run time from a ROCm runtime-only install | 4 (finding 6, runtime-compilation ruling), 5 (README) |

### 1. WMMA on gfx1100

At c65dcfa, unchanged: `CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -q -k AmdWmma test/test_gemm.py test/test_conv.py` -> 2 passed (GEMM: 28 descriptors, f16/bf16 in, f16/bf16/f32 out, 64x64/128x128/128x64 tiles, all trans, split-K serial, ShuffleAC/AB, sizes 136x72x96 and 1000x136x264, rounding-exact check; conv: dense 2D fwd/dgrad f16+bf16, sparse fwd/wgrad/dgrad f16+bf16 at C,K=(32,64),(64,48)). Full suite (`test_conv test_gemm test_tensorview_gpu test_tensors test_nvrtc_gemm test_nvrtc_inliner`, clean `test/build`): 46 passed, 2 skipped (AmdMfma). Nothing failed, so no WMMA layout fix was needed for the gfx11 layout. The gfx120x layout cannot run here; its code compiles for gfx1200/gfx1201 (8 `v_wmma_f32_16x16x16_{f16,bf16}` per 64x64 kernel) and is the gfx1201 validator's to run.

Benchmark, 4096^3, operands uniform in [-1, 1] (and zeros for comparison), mean of 10 runs after 3 warm-up (`agent_space/bench/bench_wmma.py`, `agent_space/bench/blas_bench.cpp`):

| kernel | random TFLOPS | zeros TFLOPS |
|---|---|---|
| hipblasGemmEx f16 NN (fp32 compute) | 73.1 | 88.6 |
| hipblasGemmEx f16 TN | 49.0 | 57.4 |
| hipblasGemmEx bf16 NN | 71.8 | 84.7 |
| hipblasGemmEx bf16 TN | 50.0 | 57.3 |
| AmdWmma f16 128x128x32 / warp 64x64, c65dcfa | 7.1 (spills 273 VGPRs at a 192 cap) | 9.4 |
| AmdWmma bf16 same, c65dcfa | 8.8 (spills 306) | 10.0 |
| AmdWmma f16 64x64x32 / 32x32, c65dcfa | 28.5 | 30.6 |
| Simt f32 128x128x8, c65dcfa | 5.2 | 5.7 |
| Simt f16 (f32 acc) 128x128x16, c65dcfa | 0.21 | 0.21 |
| with launch bounds (e4e6dfb): AmdWmma f16 128x128x32 / 64x64 | 6.4 (spills 53 at 256) | 8.1 |
| bf16 same | 21.5 (spills 126) | 23.1 |
| f16 64x64x32 / 32x32 | 28.3 | 30.6 |
| f16 128x128x32 / 64x32 | 29.9 | |
| f16 128x128x32 / 32x64 | 30.9 | |
| **f16 128x64x32 / 64x32** | **33.3 (46% of hipBLAS NN)** | |
| f16 64x128x32 / 32x64 | 19.4 | |
| bf16 128x128x32 / 64x32, 32x64 | 31.6, 31.7 | |
| **bf16 128x64x32 / 64x32** | **34.2 (48%)** | |
| Simt f32 | 11.3 | 12.5 |
| Simt f16 | 0.17 | 0.16 |

Cause of the 128x128 collapse: no `__launch_bounds__`, so HIP-clang assumed 1024-thread blocks and capped VGPRs at 192 (gfx1100) / 128 (gfx942) (the skill's platform-limits entry). e4e6dfb adds `__launch_bounds__(num_threads)` to the generated gemm/conv kernels on HIP only. Remaining f16-128x128/64x64 spill: the gfx11 operand layout duplicates operands across half-waves, so 64x64 warp tiles need >256 VGPRs on gfx11; f16 kernels also keep 644-728 B private segment with 0 spills (stack objects, not investigated). AmdMfma built for gfx90a/942/950 after e4e6dfb: max_flat_workgroup_size 256, 128x128 f16 kernel 136-138 VGPRs, 0 spills (above gfx942's former 128 cap, so it likely spilled before); not run here -- the gfx942 validator should re-measure the batch-4 MFMA table. Tuning guidance for spconv on gfx11: prefer 128x64x32/64x32 or 128x128x32 with 64x32/32x64 warps over 64x64 warps.

### 2. gfx1250 WMMA (compile-checked; hardware run is the gfx1250 validator's)

Evidence for the instructions: `__has_builtin` probes with the 10.2 compiler (`agent_space/g1250/probe.hip`): gfx1250 and gfx1250-strict have `__builtin_amdgcn_wmma_f32_16x16x32_{f16,bf16}(bool neg_a, v16 A, bool neg_b, v16 B, short c_mod, v8f C, bool reuse_a, bool reuse_b)` (assembles to `v_wmma_f32_16x16x32_{f16,bf16}`), not the 16x16x16 forms; gfx1201 has only `_w32_gfx12`, gfx1100 only `_w32`. The operand layout came from rocWMMA in the SDK (`include/rocwmma/internal/wmma_impl.hpp`, `config.hpp`): rocWMMA groups gfx1250 with the gfx12 register layout and runs its 16x16x16 shape on gfx1250 by zero-padding A/B into the 16x16x32 builtin (`concat(regsA, ARegsT{0})`), so operand elements 0-7 are exactly the gfx12 16x16x16 layout (K = 8(l/16)+i) and elements 8-15 hold K = 16+8(l/16)+i; accumulator layout = gfx12 (8 f32, row 8(l/16)+i). The public AMD ISA document for gfx1250 was not consulted (not found locally); the layout rests on rocWMMA's code.

Design: gfx1250 keeps the gfx12 iterators/epilogue and issues one 16x16x32 instruction per 16-K step with operand elements 8-15 zero (same as rocWMMA's 16x16x16-on-gfx1250). Half of each instruction's K is wasted; a native 32-K step needs a warp K step of 32, which would double the gfx11 fragments shared by the same kernel (gfx11 already spills at 64x64 warps). Performance follow-up for after gfx1250 hardware validation: a separate gfx1250 kernel layout with a 32-K step. Targets: `AMD_WMMA_GFX1250 = ("gfx1250", "gfx1250-strict")` (the 10.2 clang accepts `gfx1250-strict`, macro `__gfx1250_strict__`, same instructions); `amd_target_guard` maps `-` to `_`; `CUMM_HIP_ARCH_LIST` accepts the `-strict` suffix; `hip_arch_to_cc` strips it; gfx1250 joined the `all` list.

Check (`CUMM_HIP_ARCH_LIST="gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201;gfx1250;gfx1250-strict;gfx942"`, test modules 40 GEMM + 11 conv kernels): builds clean, both AmdWmma tests pass on gfx1100 from that 13-target build. Per target (`agent_space/co_extract.sh` + `llvm-objdump`): f16 64x64x32 GEMM has 8 `v_wmma_f32_16x16x16_f16` on gfx1100-1103, gfx1150-1153 (gfx115x stays in the gfx11 family), gfx1200, gfx1201; 8 `v_wmma_f32_16x16x32_f16` on gfx1250 and gfx1250-strict; none on gfx942 (after 5e7f4bc: one `s_trap`). bf16 128x64 GEMM: 16 per target, same split. bf16 conv: 8, same split. 0 VGPR spills on every target. gfx1250 and gfx1201 issue the same 24 `ds_load_b128`; gfx1250 operands get their upper halves from `v_mov_b64 ..., 0`. Selector: AmdWmma for gfx1100, gfx1151, gfx1201, gfx1250, gfx1250-strict, gfx1250:xnack-; not gfx1030, gfx942.

### 3. Trap (finding 3)

Measured correction to the review: the generated kernels already had `#else printf2_once(...); assert(0);`. At c65dcfa a forced AmdMfma GEMM on gfx1100 aborted with "Device-side assertion `0' failed" + HSA hardware exception + error 719 -- not silent. With `-DNDEBUG` added to the device flags (probe-only monkeypatch of `_get_hip_device_cflags`), the same launch returned normally and left the output at its fill value (all 7.0): the silent no-op is real for NDEBUG builds. 5e7f4bc adds, on HIP for kernels with a device guard only, `#elif defined(__HIP_DEVICE_COMPILE__)` + one-line comment + `__builtin_trap();` before the `#else` (`constants.add_hip_target_trap`). After: GEMM and conv (forced AmdMfma on gfx1100), with and without NDEBUG, all abort with "HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016" and error 719 (`agent_space/trap/*.log`); the gfx1100 code object of the MFMA kernel is a single `s_trap 2`. The inner `#if` in `WarpMmaAmd` was left without a trap: it sits inside a body guarded by the same target list and cannot be reached. SIMT kernels (no device guard) and CUDA text unchanged.

### 4. Runtime compilation from a runtime-only install (finding 6)

Reproduced first: gfx1100 wheel (`CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1100 pip wheel . --no-build-isolation --no-deps`) in a clean venv with only `rocm[libraries]==10.2.*` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0; no devel; `rocm_sdk path --root` fails) -> `AssertionError: ROCm not found, set ROCM_PATH` from `TensorViewNVRTC.__init__` -> `_get_cuda_include_lib` -> `_get_hip_include_lib` -> `_get_rocm_path`. After making the lookups tolerate no root, hipRTC failed with `'hip/hip_fp16.h' file not found`: hipRTC builds in hip_runtime.h but not hip_fp16.h/hip_bf16.h, so the review's "hipRTC carries its HIP headers" was only partly right. The `rocm-sdk-core` wheel ships `_rocm_sdk_core/include/hip/*`.

Fix (aa481c8), all in the no-root branch (only a ROCm wheel can be HIP with no root): `_get_hip_include_lib` -> shim + the include dir next to the runtime's hipRTC library (`rocm_sdk.find_libraries("hiprtc")[0].parent.parent / "include"`, if it has `hip/hip_fp16.h`), lib None; `_get_hip_device_cflags` -> `["-D__HIP_PLATFORM_AMD__"]`; `get_hip_archs` -> the wheel's marker list (`CUMM_ROCM_PREBUILT_ARCHS`, new in constants.py); `_get_rocm_path` message now says compiling HIP sources needs `rocm[devel]` and hipRTC doesn't. Tests: `test_sparse_conv_nvrtc` no longer builds a prebuilt SIMT module (it fills the ConvAlgoDesp from the kernel, `_rtc_conv_desp`, asserted equal to `get_algo_name()`) and also runs the device's matrix family (f16 sparse fwd); new `test_nvrtc_matrix_instruction_gemm` (AmdMfma/AmdWmma, f16 and bf16, 3 modes); `test_nvrtc_gemm` body moved into `_run_rtc_gemm` (same cases, tolerance via `gpu_utils.rounding_atol`).

Proof: the runtime-only venv was created at `$FLEET_VENV/rtvenv` (the fleet guard allows pip only under the job venv path; it is job-local), wheel installed from PyPI deps (pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0), tests copied to `agent_space/rt/tests` and run from there with `CUMM_HIP_ARCH_LIST` unset: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc` -> 12 passed, 2 skipped (AmdMfma): 6 SIMT GEMM, AmdWmma GEMM f16 and bf16 (each in ConstantMemory/KernelAndCPU/Direct), DynamicParallism refusal, inliner, sparse conv (SIMT f32 + AmdWmma f16) in ConstantMemory and KernelAndCPU. In that venv `cumm.__file__` is the venv's site-packages, `CUMM_ROCM_PATH` None, prebuilt archs ['gfx1100'], rocm (10, 2), RTC includes = shim + `_rocm_sdk_core/include`; `get_hip_build_kwargs()` raises the new message. The host has libstdc++-13-dev (hipRTC still compiles against the system C++ headers).

### 5. README

AmdWmma line now lists gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151, gfx1152, gfx1153, gfx1200, gfx1201, gfx1250, gfx1250-strict with no "built, not yet run" note (13a5091); the hipRTC paragraph says a ROCm wheel compiles at run time with `rocm[libraries]` alone and building needs `rocm[devel]` (aa481c8). The AmdMfma line ("Tested on gfx942; built, not run, for gfx90a and gfx950") was left as is: the order covered WMMA only. No code comment says WMMA is untested (grep for untested/not run/unvalidated: README only).

### Final measurements at aa481c8 (gfx1100)

    rm -rf cumm/build test/build; CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped (AmdMfma x4)

Each intermediate commit was tested on its own tree: e4e6dfb, 13a5091 and 5e7f4bc each 46 passed, 2 skipped. `jargon.py --port cumm` clean; `prose.py` clean on all four bodies. Integrity: `git -C projects/cumm/src status --porcelain` shows no modified tracked files.

### What the review must check

- The four commits c65dcfa..aa481c8 only.
- e4e6dfb: `__launch_bounds__` on every HIP gemm/conv kernel (SIMT too); the measured mixed effect (f16 128x128/64x64 and SIMT f16 slower, bf16 128x128 and SIMT f32 faster); MFMA unmeasured on CDNA after the change. That `add_pre_attr` text is accepted by hipRTC (hipRTC tests pass).
- 13a5091: the gfx1250 operand/accumulator layout rests on rocWMMA's padded mapping, not on the ISA document; the zero-padded 16x16x32 call (half the instruction's K unused); `gfx1250-strict` as a target (runtime gcnArchName of a strict device not observed); `all` list gains gfx1250; regex and `hip_arch_to_cc` changes.
- 5e7f4bc: the review's "silent no-op" was true only under NDEBUG (measured); trap only where a device guard exists; no trap in `WarpMmaAmd`'s unreachable inner branch.
- aa481c8: the no-root branch (prebuilt wheel only); include lookup via `rocm_sdk.find_libraries`, which ties runtime-only hipRTC to TheRock's wheels (an `/opt/rocm` runtime would be found by `_find_rocm_root` only if it has `include/hip/hip_runtime.h`); `get_hip_archs` ignoring `CUMM_HIP_ARCH_LIST` when no root; the conv test's Python descriptor duplicating `get_all_conv_algo_desp`; the test changes also run on CUDA (NVRTC), where the matrix cases skip.

### CUDA-side changes in c65dcfa..aa481c8 (for the nvcc check on the mi355 host)

No header or generated CUDA kernel text changes: launch bounds and the trap are emitted only under `CUMM_HIP_BUILD`. Python that runs on CUDA builds:
- `cumm/gemm/constants.py`: new `add_hip_target_trap`, `add_hip_launch_bounds` (no-ops on CUDA), called from `cumm/gemm/kernel.py` (`gemm_kernel`) and `cumm/conv/kernel.py` (`conv_kernel`).
- `cumm/gemm/algospec/core.py` (new `AMD_WMMA_GFX1250`, `amd_target_guard` `-`->`_`, selector), `cumm/gemm/wmma/amd.py` (new `WMMA_K32_GUARD`), `cumm/gemm/amd_iters.py` and `cumm/gemm/algospec/amd.py` (comments): imported on CUDA through `algospec/all.py`.
- `cumm/common.py`: `_HIP_ALL_ARCHS`, `get_hip_archs` regex/no-root branch, `hip_arch_to_cc`, `_get_rocm_path` message, `_get_hip_device_cflags`, new `_find_hip_runtime_include`, `_get_hip_include_lib` (HIP-only functions; module-level import of `CUMM_ROCM_PREBUILT_ARCHS`). `cumm/constants.py`: new `CUMM_ROCM_PREBUILT_ARCHS` (empty on CUDA).
- Tests that run on CUDA: `test/test_nvrtc_gemm.py` (`_run_rtc_gemm` refactor: data via `gpu_utils.gen_data`, output tensor via `tv.zeros`, tolerance via `rounding_atol`; new matrix-family test skips), `test/test_conv.py` (`test_sparse_conv_nvrtc` no longer takes `simt_lib`; descriptor from `_rtc_conv_desp`, which uses `tv.gemm.ConvAlgoDesp`, `ConvIterAlgo`, `ConvLayoutType`, `ShuffleStrideType` bindings).
- Suggested check: rerun the 8ddf07f scripts at aa481c8 -- generated GEMM/conv kernel text byte-identical to c65dcfa, core_cc build, and an NVRTC run of `test_nvrtc_gemm.py` / `test_conv.py::test_sparse_conv_nvrtc` compile phase if a GPU is available.

### Open for Jeff

- Native 32-K gfx1250 kernels (performance), after the gfx1250 hardware run.
- gfx11 tuning: 64x64 warp tiles spill on gfx11; spconv's gfx11 configurations should use 64x32/32x64 warps.

## Lesson for cuda-to-rocm: hipRTC builds in hip_runtime.h but not hip_fp16.h or hip_bf16.h

For platform-limits.md ("Runtime-compiled kernels"). A hipRTC compile resolves `hip_runtime.h` internally, but `#include <hip/hip_fp16.h>` and `<hip/hip_bf16.h>` need a real include directory: without one, the compile fails with "'hip/hip_fp16.h' file not found". A runtime-only install still has those headers, because the HIP runtime package ships `include/hip` (TheRock's `rocm-sdk-core` wheel puts it at `_rocm_sdk_core/include`). Find it next to the hipRTC library (`<lib dir>/../include`) and pass `-I` to hipRTC instead of requiring the development packages. Seen 2026-12, ROCm 10.2 pip SDK.

## Lesson for cuda-to-rocm: gfx1250 WMMA is 16x16x32 with the gfx12 operand layout in its low half

For the matrix-instruction notes. gfx1250 (and gfx1250-strict) has no 16x16x16 fp16/bf16 WMMA builtins; it has `__builtin_amdgcn_wmma_f32_16x16x32_{f16,bf16}(neg_a, A16, neg_b, B16, c_mod, C8, reuse_a, reuse_b)`. Operand elements 0-7 of lane l hold K = 8(l/16)+i, the gfx12 16x16x16 layout, and elements 8-15 hold K = 16+8(l/16)+i; the 8-float accumulator has the gfx12 layout. Code written for the gfx12 layout runs on gfx1250 by zero-filling elements 8-15 (rocWMMA does this for its 16x16x16 shape), at half the instruction's K; a native port packs two 16-K steps per instruction. Guard by target macro (`__gfx1250__`, `__gfx1250_strict__`), not `__GFX12__`. Seen 2026-12, ROCm 10.2.

## CUDA 12.8 compile check at aa481c8 (2026-12-07, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter rounds 2 and 3. It repeats the procedure of "CUDA 12.8 compile check at 8ddf07fb": compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` aa481c8b0b60 with the last checked commit 8ddf07fb6cf8 and with upstream d971d02a0b29 (`git merge-base origin/moat-port d971d02` is still d971d02). 8ddf07fb..aa481c8 is 11 commits (dacfdf1, f60ca93, 1972004, 2b1f2a3, f6a3ce9, 4bc995b, c65dcfa, e4e6dfb, 13a5091, 5e7f4bc, aa481c8). Running on CUDA is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork.

**Result:** pass, no CUDA regression found. With generator defaults, the generated GEMM and convolution kernel source is byte-identical at all three commits, and so are nvcc command lines and warnings. Every device code section of every cubin is byte-identical to 8ddf07fb and d971d02 after the same path normalization as before. The NVRTC option lists, results, error text and PTX of the runtime-compilation cases are identical at all three commits too. The only CUDA-visible source change since 8ddf07fb is f6a3ce9's `(void)` casts on ignored CUDA runtime/driver results, plus the 5 lines `cuda/nvrtc.h` gained in `ptx()`; that shifts `__LINE__` values in host code and changes no device code. The CUDA wheel is still named `cumm-cu128` (`cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`).

- Setup: everything is in `<job>/w-cumm`, where `<job>` is this fleet job's directory. Scripts, the repository clone and the cccl v2.8.0 clone (6d02e11d) were copied with `cp -a` and `git clone --no-local` (copied, not moved) from the 8ddf07fb job's `w-cumm` on this host. The fork and upstream remotes were re-fetched, with push URLs set to `DISABLED`. Three worktrees at same-length paths: `up` = d971d02, `pv` = 8ddf07fb, `hd` = aa481c8. The scripts were adapted for three trees (`TREES`, `pv` in the path normalization), and `env.sh` now uses the job venv. Toolchain: nvcc 12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), libnvrtc 12.8.93, g++ 13.3.0, and Python 3.11.17 from `$FLEET_VENV` with `$FLEET_VENV/bin` first on PATH. That venv has pccm 0.4.16 and ccimport 0.4.4 (installed there for this check), pybind11 3.0.1 (3.1.0 last time), numpy 1.26.4, ninja 1.13.0 (wrapped to `-j$MAX_JOBS` = 42) and cmake 3.31.6. Also `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0`, and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm itself is not installed; each tree goes on `PYTHONPATH`.
- Detection: with nvcc on PATH, head reports `CUMM_HIP_BUILD False`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PATH None`, `CUMM_ROCM_BUILD_VERSION None` and `CUMM_ROCM_PREBUILT_ARCHS []`, and `get_hip_build_kwargs()` returns `{}`. No build log has `-x hip`, `--offload-arch` or amdclang.
- core_cc with nvcc (`scripts/build_core_cc.py <tree>`, fresh `build/core_cc`): builds at all three, in 54/57/57 steps. The command lines at 8ddf07fb and head are identical. Against d971d02, the only difference is the same three added g++ TUs as before (`CompileInfo_is_hip_build.cc`, `_get_compiled_hip_arch.cc`, `_hip_arch_is_compiled.cc`). The one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`) is unchanged. Warnings: the same 4 lines at all three (3x `#pragma once in main file` from ccimport's PCH step, 1x nvcc's pre-sm_75 notice). The generated core_cc source is byte-identical between 8ddf07fb and head. Object code, 53 objects, 8ddf07fb vs head: 22 are byte-identical and 28 have identical `objdump -d`. The other 3 (`TensorViewBind_bind_tensorview`, `_run_nvrtc_gemm_kernel`, `_run_nvrtc_conv_kernel`) differ only in `mov $imm,%esi` immediates that are `__LINE__` values from `cuda/nvrtc.h`: +4 inside the new `#if` block and +5 after it (38 immediates in `bind_tensorview`).
- Import (`scripts/import_check.py`): at all three, `get_compiled_cuda_version()` = (12, 8) and `get_compiled_cuda_arch()` = [(8, 0)]. At 8ddf07fb and head, `is_hip_build()` = False and `get_compiled_hip_arch()` = []. `get_compute_capability`/`get_device_arch` raise RuntimeError from `cudaGetDevice` (no driver), as expected.
- Kernel generation and nvcc (`scripts/run_kgen.sh`, the same `gen_kernels.py` as at 8ddf07fb):
  - GEMM, sm_80: 226 kernels (Simt 78, SimtDP4A 30, Volta 36, Turing 68, Ampere 14), with the same name list at all three. 9125 generated files and 656830 lines, byte-identical at all three (`diff -r`, binaries excluded). 253 steps (243 nvcc) at all three, all OK, with identical command lines after path normalization. Warnings are identical (1 line).
  - Convolution, sm_75 + sm_80: 30 kernels (Simt 12, Volta 7, Turing 8, Ampere 3). 1394 files and 104310 lines, byte-identical at all three. 103 commands (97 nvcc), identical. Warnings identical (67 lines: the `#177-D` unused-variable warnings and the pre-sm_75 notices from last time).
  - So the HIP-only additions since 8ddf07fb (`add_hip_launch_bounds`, `add_hip_target_trap`, `AMD_WMMA_GFX1250`, `amd_target_guard`, `WMMA_K32_GUARD`) emit nothing on CUDA.
- Device code (`python -I scripts/cubin_compare.py`, `cuobjdump -xelf all`, then each ELF section compared). It was run for pv vs hd and for up vs hd. GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences in both pairs. Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences in both pairs. Before normalization, 4 raw `.nv.*` section differences remain (the `__FILE__` assert string in 4 sm_75 cubins) and whole-cubin bytes differ (243 GEMM, 74 conv) from nvcc's path-hashed `_INTERNAL_<hash>_` prefix, exactly as at 8ddf07fb.
- Changed headers alone (`scripts/header_check.sh`, `nvcc -std=c++17 -arch=sm_80 --expt-relaxed-constexpr`, with and without `-DTV_ENABLE_HARDWARE_ACC`). These are the 6 headers changed since 8ddf07fb outside `include/tensorview/hip/`: `contexts/core.h`, `core/common.h`, `cuda/nvrtc.h`, `gemm/math/numeric_convert.h`, `profile/cuda_profiler.h`, `tensor.h`. With the define, all 6 compile at all three commits with 0 warnings. Without it, everything matches the earlier results at all three: `numeric_convert.h` fails with 66 errors, and `cuda/nvrtc.h` compiles with the 2x `#550-D`. The logs are identical apart from source line numbers. `hip/driver.h` and `hip/shim/nvrtc.h` also changed; they are HIP-only and never included on CUDA.
- Preprocessing (`scripts/preprocess_compare.sh` with the 6 headers plus `tensorview.h`, `tensor.h`, `core/all.h`, `parallel/ops.h`; device `.cpp1.ii` and host `.cpp4.ii`, normalized as before). 8ddf07fb vs head: `tensorview.h`, `core/all.h`, `core/common.h`, `numeric_convert.h` and `parallel/ops.h` are identical. `tensor.h` (20 lines), `contexts/core.h` (17), `cuda/nvrtc.h` (22) and `cuda_profiler.h` (21) differ only by inserted `(void)`: with every `(void)` removed, the two sides are the same. The casts are on 64x `cuGetErrorString` (in the `TV_CUDA_DRIVER_CHECK` macro), 6x `cudaFree`, 3x `cudaFreeHost`, 4x `cudaStreamDestroy`, 1x `cudaEventDestroy`, `cuDrvModuleUnload` and `cuDrvLinkDestroy`. The new HIP branch in `NVRTCProgram::ptx()` and the NaN check in `HipFloatToInt8Saturate` (1972004) are removed by the preprocessor on CUDA. d971d02 vs head adds only the `warp_res = T(0)` line from last time.
- NVRTC kernels (`scripts/nvrtc_check.py` plus `nvrtc_compare.py`, the same 21 cases and four configurations as at 8ddf07fb). Results are identical at all three commits, with 0 differences in options, code, headers, PTX, cubin sections and lowered names, pv-hd and up-hd. Default c++14 and c++17: 21/21 fail with `identifier "FP_NAN" is undefined`. With cccl first: 21/21 fail with `qualified name is not allowed`. c++17 plus cccl: 9 conv cases compile (PTX 4266-9739 lines, cubins 183888-278288 bytes) and 12 GEMM cases fail with `namespace "std" has no member "min"`. These are the same upstream behaviors as last time. The 9 compiled cases call `ptx()` in head's core_cc, so the CUDA branch of the changed `NVRTCProgram::ptx()` works.
- The two runtime-compilation tests named by the porter (`test/test_nvrtc_gemm.py`, `test/test_conv.py::test_sparse_conv_nvrtc`), compile only:
  - Plain pytest at head (`PYTHONPATH=<hd> python -m pytest -p no:cacheprovider -q test_nvrtc_gemm.py test_conv.py::test_sparse_conv_nvrtc` from `hd/test`): 8 failed, 5 skipped. All 8 fail at the first device query (`cudaGetDevice`, no driver), before any compile. The 5 skips are the 4 `test_nvrtc_matrix_instruction_gemm` cases and `test_dynamic_parallelism_refused_on_hip`, which skip on CUDA by design.
  - Compile phase (`python -I scripts/rtc_tests_compile.py <tree> <hd>/test <out>`, new). It runs the tests' own code up to the device: test_nvrtc_gemm's 6 parametrizations x 3 modes through its `_compile()`, and test_conv's `_rtc_sparse_fwd_params()` (1 kernel on CUDA, SIMT f32 sparse forward) x 2 modes through the test body up to `mod.load()`, plus `_rtc_conv_desp()`. Patched for no device: `tv.get_compute_capability` returns (8, 0), and `load()` is recorded instead of run. When the module constructor stops with "load CUDA Driver library failed" after NVRTC compiled, the program is rebuilt from the same code, headers, options and names so the PTX constants and lowered names can be read. Head's test files were used with each tree's cumm. For d971d02 only, two port-only names the tests import are filled with their CUDA values (`CUMM_HIP_BUILD = False`, `_device_algos() = []`).
  - Results (20 cases per configuration) are identical at d971d02, 8ddf07fb and head, including error text, PTX and option lists. With the source tree's options (c++14, no cccl, as the tests run from a checkout), all 20 fail at compile with `FP_NAN`, so on CUDA these tests cannot pass from a source install at upstream either. c++17: the same. cccl first: `qualified name is not allowed`. c++17 plus cccl: both conv cases compile (PTX 4422/4424 lines; `_rtc_conv_desp` gives `Simt_f32f32f32f32f32tnt_m64n32k32m32n32k8A1_200_C301LLL_SK`, equal to `get_algo_name()`; `kSizeOfParams` 368). The 18 GEMM cases fail with `std::min` in `MaskTileIterator.h`.
  - With the unpacked CUDA wheel (below) as the package, it uses its own option list. That list puts `cumm/libcudacxx_include` first, then the image's triton `backends/nvidia/include`, which upstream's `_locate_cudart_includes_for_nvrtc` prefers. All 20 fail with `this declaration has no storage class or type specifier` in triton's `cuda_fp8.hpp`. With triton hidden (`HIDE_TRITON=1`, so it falls back to `/usr/local/cuda`), all 20 fail with `qualified name is not allowed`. Both results are identical between the d971d02 and head wheels. Running the tests on CUDA is `cuda-not-validated`.
- CUDA wheel name (`cp -a` of cccl v2.8.0 into `third_party/cccl`, as upstream CI clones `v2.8.0` for CUDA 12.8; then `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps` in each tree). All three build `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`, with METADATA `Name: cumm-cu128`. `python setup.py --name` gives `cumm-cu128` with `CUMM_CUDA_VERSION=12.8` and `cumm` with it unset, at all three. This is upstream's `cumm-cu1xx` convention. dacfdf1's rewrite now runs `cumm/constants.py` from setup.py to pick a `-rocm` suffix, and on CUDA it adds nothing. The head wheel has no `rocm_prebuilt.txt`, ships 715 `libcudacxx_include` files like the d971d02 wheel, and its core_cc links `libcudart.so.12`, `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8`. File list: identical to 8ddf07fb's (968 files). Against d971d02's (951) it adds only the 4 AMD Python modules, `core/rtc_std.h` and the 12 `include/tensorview/hip/` headers. Importing the unpacked head wheel reports CUDA (12, 8), arch [(8, 0)], `is_hip_build()` False.
- CMake (`scripts/cmake_check.sh`): configure, install and the small `find_package(cumm)` CUDA consumer build at all three, with CUDAToolkit 12.8.93. The installed CMake files are identical at all three, and the consumer's nvcc command lines are identical. The installed headers differ from 8ddf07fb in exactly the 8 changed headers. The consumer was not run.
- Integrity: `git status --porcelain --untracked-files=no` is empty in all three worktrees (build output, `third_party/cccl` and `cumm/__version__.py` are untracked).

Not checked: anything running on an NVIDIA GPU (GEMM/conv results, NVRTC module load and launch, the two tests' numerical checks), SASS listings (no nvdisasm), sm_86/sm_90 targets, Windows/MSVC, and CUDA 13.
For the matrix-instruction notes. gfx1250 (and gfx1250-strict) has no 16x16x16 fp16/bf16 WMMA builtins; it has `__builtin_amdgcn_wmma_f32_16x16x32_{f16,bf16}(neg_a, A16, neg_b, B16, c_mod, C8, reuse_a, reuse_b)`. Its operand elements 0-7 are the 8 operand slots of the gfx12 16x16x16 form and elements 8-15 add 16 more K values; the 8-float accumulator has the gfx12 layout (D row 8(l/16)+i, column l%16). Loading K = 8(l/16)+i into elements 0-7 of both A and B (rocWMMA's convention) is correct, because A and B share one slot-to-K assignment and any permutation applied to both gives the same product; do not present that as the hardware's labeling, since AMD's matrix instruction calculator labels the gfx12 slots differently (lanes 0-15 hold K 0-3 and 8-11). Code written for the gfx12 layout runs on gfx1250 by zero-filling elements 8-15 of both A and B (rocWMMA does this for its 16x16x16 shape), at half the instruction's K; a native port packs two 16-K steps per instruction. Guard by target macro (`__gfx1250__`, `__gfx1250_strict__`), not `__GFX12__`. Seen 2026-12, ROCm 10.2.

## Review 2026-12-08 (linux-gfx942, fleet job, headless): porter rounds 2 and 3

Reviewer on `moat-port` aa481c8, scope 8ddf07fb..aa481c8 (11 commits), with the pr-review skill. Three child agents reviewed in parallel (gfx1250 WMMA and target families; runtime-only install and wheel naming; trap, launch bounds and CUDA text identity), and one independent child agent fact-checked every finding (finding 3 reworded, finding 6 narrowed to wording, none dropped). GPU use: the gfx942 test suite and the launch-bounds timing below, and the runtime-only hipRTC tests. Nothing validated, nothing pushed to the fork. Verdict: **changes requested** (findings 1-6).

Environment: ROCm 10.2.0 pip SDK in the job venv (`rocm[libraries,devel]==10.2.*`, `rocm-sdk-device-gfx942`, index `https://stable.repo.amd.com/rocm/whl-next/`; the venv's inherited 10.1 links moved aside to a job-local directory), AMD clang 24.0.0git, pccm 0.4.16, ccimport 0.4.4, Python 3.11; MI300X pinned by `HIP_VISIBLE_DEVICES`.

### Status of the 13 findings of 2026-12-07

| # | status |
|---|---|
| 1 wheel name | resolved (dacfdf1): `cumm-rocm102` from `include/rocm-core/rocm_version.h` of the root the build uses; `ROCM_PATH=<10.1 root> python setup.py --name` gives `cumm-rocm101` and the compiler, `--rocm-path`, includes and lib come from the same root; no version file -> ValueError; `CUMM_CUDA_VERSION` on a ROCm build -> ValueError |
| 2 gfx1250 | resolved (f60ca93), then extended by the ruling (13a5091) |
| 3 silent no-op | resolved (5e7f4bc), matches the ruling (below) |
| 4 int8 NaN | resolved (1972004); `test_float_to_int8` passes here |
| 5 rounding tests | resolved (2b1f2a3) |
| 6 runtime-only hipRTC | resolved in code by the ruling (aa481c8); three new defects in that change, findings 1-3 below |
| 7 preload | resolved (dacfdf1); ImportError fires only on a major.minor difference (10.3.0, 11.2.0 raise; 10.2.7, 10.2.0rc1 import) |
| 8 cu++filt | resolved in code (4bc995b); the Windows run is the Windows round's |
| 9 driver.h | resolved: standalone `-fsyntax-only` compiles |
| 10 ptx() | resolved: `get_ptx()` raises "PTX is not available on HIP"; the one library caller (`cumm/nvrtc/__init__.py:389`) is after the HIP return |
| 11a/b | resolved: no nodiscard warning in a TU of the eight touched headers (`-Wall`: 0 unused-result/unused-value); `CUMM_ROCM=1` without ROCm raises |
| 12 messages | corrected in the bodies of dacfdf1, 1972004, 4bc995b, c65dcfa. Pending, already recorded by round 2: c65dcfa's "Nothing in this series has been compiled with nvcc" is stale since the 8ddf07f CUDA 12.8 check; the PR body must correct it |
| 13 README | resolved; per the WMMA ruling AmdWmma carries no "not run" note |

### Checks run (evidence, not findings)

- **Trap (ruling of 2026-12-07):** generated HIP text of the AmdMfma GEMM and an AmdWmma split-K wgrad conv is `#if (defined(__HIP_DEVICE_COMPILE__) && (<targets>))` body `#elif defined(__HIP_DEVICE_COMPILE__)` comment `__builtin_trap();` `#else` printf/assert `#endif`; SIMT kernels get none; a directive-balance scan of 1505 generated HIP files found 0 unbalanced. The c65dcfa..aa481c8 HIP diff has exactly 13 trap blocks, one per AMD kernel of the test lists. `kernel_body_guard` is used only by `gemm/kernel.py` and `conv/kernel.py`, both trap; no other generator has an AMD-guarded body; HIP NVRTC text traps in Direct, KernelAndCPU and ConstantMemory (DynamicParallism is refused on HIP). No host check, as ruled.
- **CUDA text unchanged:** with a fake nvcc (12.4 banner), `CUMM_ROCM=0 CUMM_CUDA_ARCH_LIST="7.5;8.0;8.6+PTX"` and ccimport stubbed: default `GemmMainUnitTest()` (212 kernels) `diff -r` 0 lines between c65dcfa, 8ddf07fb and aa481c8 (8359 files); a 16-kernel conv list (the default conv list is empty) 0 lines (602 files); CUDA NVRTC text (Turing f16, Simt GEMM, Simt sparse conv, all four modes) 0 lines (608 files); CUDA trees contain no `__launch_bounds__`, `__builtin_trap` or `__HIP_DEVICE_COMPILE__`.
- **gfx1250 WMMA:** rocWMMA 10.2 (`internal/wmma_impl.hpp`) runs its 16x16x16 shape on gfx1250 as `__builtin_amdgcn_wmma_f32_16x16x32_{f16,bf16}(false, concat(A, 0), false, concat(B, 0), 0, C, false, false)`: A and B both zero-padded in elements 8-15, the same call cumm makes; `config.hpp` puts gfx1250 and gfx1250-strict in its gfx12 group, accumulator MaxVW 8 (D row 8(l/16)+e), which matches `_RDNA_ROW_BASE`/`_RDNA_ROW_STEP`. The ISA document was not reachable. The product is correct for any slot-to-K labeling because A and B use one mapping and both upper halves are zero (finding 6 is wording only). Disassembly of the real gfx1250 f16 64x64x32 kernel: every `v_wmma_f32_16x16x32_f16` gets its upper operand halves from a register set to 0 before the loop and never rewritten.
- **Target families** (AmdWmma GEMM 40 + conv 11 kernels built for gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250, gfx1250-strict, gfx942): f16 64x64x32 GEMM has 8 `v_wmma_f32_16x16x16_f16` and 40 `ds_load_b128` on gfx11x/115x (gfx11 layout, two pieces), 8 of the same with 24 loads on gfx120x, 8 `v_wmma_f32_16x16x32_f16` with 24 loads on gfx1250/-strict, one `s_trap` on gfx942; bf16 conv the same with bf16; no spills at 64x64x32. The compiler defines `__GFX11__` (not `__GFX12__`) for gfx1150-1153, AMD's calculator maps them to RDNA3 and rocWMMA's gfx11 list includes them, so gfx115x correctly stays in the gfx11 family. `--offload-arch=gfx1250-strict` defines `__gfx1250_strict__`, so the `-` to `_` mapping is right; libhsa-runtime64 10.2 can report the strict ISA (`HSA_DISABLE_GFX12_STRICT=0`), and the selector, the arch regex and `hip_arch_to_cc` (-> (12, 5)) accept it. Selector: AmdWmma for the 12 listed targets and feature-suffixed forms, SIMT only for gfx1251 and gfx1030, AmdMfma for gfx90a/942/950 and `gfx942:sramecc+:xnack-`.
- **Launch bounds:** `__launch_bounds__(num_threads)` equals the block size at every launch: host launches (`dim3({ker.num_threads})`, `gemm/main.py:1229,1289`, `conv/main.py:689,930`; 17 sites in the generated text, 0 mismatches) and NVRTC launches (`nvrtc_params.num_threads`, always set from `ker.num_threads`; `kNumThreads` equals the bound in every HIP NVRTC text). Placement `__global__ __launch_bounds__(N) void ...` in all modes; emitted only under `CUMM_HIP_BUILD`.
- **Runtime-only install (gfx942):** wheel `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (`CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel . --no-build-isolation --no-deps`), marker `gfx942` / `10.2`. Clean venv with only `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries` 10.2.0 (`rocm_sdk path --root` fails) plus the wheel and PyPI deps; tests copied out of the tree, `CUMM_HIP_ARCH_LIST` unset: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc` -> 12 passed, 2 skipped (AmdWmma): SIMT f32/f16 GEMM in 3 transposes, **AmdMfma f16 and bf16 GEMM in 3 modes**, DynamicParallism refusal, inliner, sparse conv forward (SIMT f32 + AmdMfma f16) in 2 modes. hipRTC options: shim, `_rocm_sdk_core/include`, `cumm/include`, `--offload-arch=gfx942` (from `tv.get_device_arch()`, so ignoring `CUMM_HIP_ARCH_LIST` without a root cannot affect a hipRTC compile). `rocm_sdk.find_libraries` only globs (no dlopen); on Linux it gives `_rocm_sdk_core/lib/libhiprtc.so.7`; Windows uses `bin/` so `parent.parent` is still the core root (not run). The no-root branch is reachable only from a prebuilt wheel.
- **README:** the AmdMfma line (tested gfx942, built gfx90a/gfx950) and the AmdWmma target list match the code and the evidence; the runtime-only statement holds (above).
- `utils/jargon.py --port cumm` clean; `utils/prose.py` clean on all 11 bodies; titles at most 71 characters; `[ROCm]` exactly on the ROCm-specific commits; no `Co-Authored-By`.

### gfx942 test run and launch-bounds timing (owed by round 3)

    rm -rf test/build; CUMM_HIP_ARCH_LIST=gfx942 python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped (AmdWmma x4) in 55.6 s (clean), 8.2 s (modules cached); 9 runs, all identical

One earlier run segfaulted 74 s in; cause found: a child agent's import with `ROCM_PATH=<10.1 root>` JIT-rebuilt the editable tree's core_cc against ROCm 10.1 at that moment (the suite then rebuilt it against 10.2). Not a port defect; core_cc RUNPATH is the 10.2 SDK again and every later run passed.

Timing, MI300X, 4096^3, operands uniform in [-1, 1], 3 warm-up then mean of 10 runs (3 for SIMT), same build with `add_hip_launch_bounds` disabled for "before" (`agent_space/bench/bench_lb.py`). Results checked against fp64 numpy at 4096^3 with launch bounds: max error half an output ulp (f16 0.031, bf16 0.25 at |ref| about 110; f32 SIMT 4e-4).

| kernel | before TFLOPS (VGPRs, spilled) | after TFLOPS (VGPRs, spilled) |
|---|---|---|
| AmdMfma f16 128x128x32/64x64 ttt | 93.0 (128, 14) | 94.9 (136, 0) |
| AmdMfma f16 same tnt | 109.4 (124, 0) | 109.2 (124, 0) |
| AmdMfma bf16 128x128x32/64x64 ttt | 96.4 (128, 11) | 96.4 (136, 0) |
| AmdMfma bf16 same tnt | 112.8 (124, 0) | 112.6 (124, 0) |
| AmdMfma f16 128x64x32/64x32 ttt | 125.6 (90, 0) | 125.0 (90, 0) |
| AmdMfma f16 64x64x32/32x32 ttt | 117.2 (64, 0) | 117.4 (64, 0) |
| Simt f32 128x128x8 ttt | 4.4 (128, 152) | 44.4 (232, 0) |
| Simt f16 (f32 acc) 128x128x16 ttt | 0.5 (128, 925) | 1.0 (388, 0) |

On gfx942 the change is neutral for AmdMfma (within 2%; the 128x128 `ntt` kernels went from 47-48 spilled VGPRs to none) and 10x / 2x for SIMT f32 / f16; the 128-VGPR cap without bounds that e4e6dfb's message states is measured here. Judgment: the commit belongs. It is HIP-only text, the standard fix for HIP-clang's 1024-thread default, the only measured regressions are on gfx1100 (f16 128x128 with 64x64 warps 7.1 -> 6.4, SIMT f16 0.21 -> 0.17), and its message reports them.

### Findings

1. **A ROCm wheel takes its hipRTC headers from any ROCm root it finds, of any version.** `cumm/constants.py:108` sets `CUMM_ROCM_PATH = _find_rocm_root()` (ROCM_PATH, HIP_PATH, the rocm_sdk devel root, `/opt/rocm`) in the prebuilt branch with no comparison against `CUMM_ROCM_BUILD_VERSION`, and `cumm/common.py:487-488` then passes `<root>/include` to hipRTC; the lookup next to the hipRTC library (`_find_hip_runtime_include`) runs only when no root exists. Measured in the runtime-only 10.2 venv with `ROCM_PATH=<10.1 devel root>`: hipRTC options carry `-I<10.1>/include` while the loaded `libhiprtc.so.7`/`libamdhip64.so.7` are 10.2's. The two `include/hip` trees differ in 20 files, including behavior in `amd_hip_bf16.h` (a `||` vs `&&` in an inequality, and a `__hgt` branch returning ONE in both arms in one version). The hipRTC tests still passed, so it is silent. Any user with a system `/opt/rocm` or a `ROCM_PATH` in the shell gets this. Fix: for a prebuilt wheel, take the hipRTC include from `_find_hip_runtime_include()` whenever rocm_sdk provides it, and use a found root only when `_read_rocm_version(root) == CUMM_ROCM_BUILD_VERSION` (otherwise ignore it with a warning).
2. **A runtime install whose HIP headers are not found fails with an unexplained compile error.** `cumm/common.py:463-486`: `_find_hip_runtime_include()` swallows every exception and returns None, and the include list silently becomes the shim alone. Reproduced (function forced to None): every hipRTC compile, even f32, fails with `compat.h:17:10: fatal error: 'hip/hip_fp16.h' file not found`, naming no package or variable. Also reached by a system runtime-only ROCm without rocm_sdk. Fix: raise there, naming `rocm-sdk-core` / `rocm[libraries]` and `ROCM_PATH`.
3. **`get_cudadevrt_path()` raises TypeError in a runtime-only install.** `cumm/nvrtc/__init__.py:38-41` computes `lib64 / _cudadevrt_libname`, and since aa481c8 `_get_cuda_include_lib()` returns `lib=None` on HIP without a root: `TypeError: unsupported operand type(s) for /: 'NoneType' and 'str'` (reproduced). Before aa481c8 it failed earlier with the "ROCm not found" assertion, so the failure changed type. Library and test paths never call it (NVRTC modules default `cudadevrt_path` to ""); the only caller is the developer script `cumm/gemm/dev_gemm.py:61`, but it is a public helper. Fix: skip the candidate when `lib64` is None (HIP has no cudadevrt; return None).
4. **gfx1250 bf16 WMMA passes `short` vectors to a builtin declared with `__bf16` vectors.** `cumm/gemm/wmma/amd.py:87` makes bf16 operands `short` ext vectors, right for the gfx11/gfx12 builtins (which take short), but the 10.2 table declares `__builtin_amdgcn_wmma_f32_16x16x32_bf16` as `V8fIbV16yIbV16yIsV8fIbIb` (16 x `__bf16`), so the call at `:149-153` compiles only through clang's lax vector conversion (default `all`; the driver passes no flag). With `-flax-vector-conversions=integer` or `none` it is a hard error on gfx1250 (probe), while gfx1201 compiles under every setting. Fix: in the `WMMA_K32_GUARD` branch convert the operands bitwise (`__builtin_bit_cast` to a 16 x `__bf16` vector) or declare the gfx1250 bf16 operand type as `__bf16`.
5. **e4e6dfb's message overstates a measurement.** It says the AmdMfma kernels built for gfx90a, gfx942 and gfx950 "report max_flat_workgroup_size 256 and up to 138 VGPRs with no spill". The same test module built from that code with the same compiler reports a maximum of 148 VGPRs on gfx90a and 147 on gfx942 and gfx950 (the f16 128x128x32/64x64 `ntt` kernels); 256 and no spill are right. History stays: the next fix commit's body corrects the figure, and carries the gfx942 timing above, which round 3 did not have.
6. **The WMMA docstring states an unverified hardware operand layout.** `cumm/gemm/wmma/amd.py:9-14` says gfx12 lane l holds "K = 8 * (l / 16) + i" and gfx1250 elements 8-15 "K = 16 + 8 * (l / 16) + i" as the instruction's layout, and 13a5091's message repeats it. rocWMMA and AMD's GPUOpen RDNA4 article use that convention, but AMD's matrix instruction calculator (InstCalcGfx12, dense wave32 16-bit) labels the slots differently (lanes 0-15 hold K 0-3 and 8-11), and no test can tell them apart because A and B share one slot assignment. The code is correct either way. Fix the docstring to say what the code relies on: lane l%16 selects the A row and B column, A and B load the same K into the same slot (K = 8*(l/16)+i, the rocWMMA convention), the accumulator is D[8*(l/16)+i][l%16], and on gfx1250 elements 8-15 of both operands are zero. The matching lesson in this file was corrected in place by this review.

Records corrected in place by this review: the `## Lesson for cuda-to-rocm: gfx1250 WMMA is 16x16x32 ...` section (finding 6's wording). The other lessons of rounds 2 and 3 (`cvt.sat` NaN, `__GFX12__` includes gfx1250, hipRTC builds in hip_runtime.h only) match the code and the measurements.

Observation, not a finding: an isolated pip build (`pip wheel .` or `pip install -e .` without `--no-build-isolation`, as README's JIT step 2 says) cannot see a pip-installed ROCm SDK, so it is named plain `cumm`. Such a build compiles nothing for HIP (a JIT install builds HIP at import, a `CUMM_DISABLE_JIT=1` one is CPU-only), so the stamp still follows the ROCm the build uses.

### Questions for Jeff

1. Wheel dependencies: `cumm-rocm102`'s metadata has no ROCm requirement, so `pip install cumm-rocm102` alone gives an import that cannot load the HIP runtime. Recommendation: add `Requires-Dist: rocm[libraries]==<major>.<minor>.*`, stamped at build time with the name, so the wheel pulls the runtime it was built against; decide with the wheel venue.
2. gfx1251: the 10.2 compiler accepts it and emits the same 16x16x32 WMMA, but cumm (like rocWMMA 10.2) gives it SIMT only. Recommendation: leave it out until rocWMMA or TheRock ships gfx1251, since nothing can validate it now.
3. Still unruled from round 2: the upstream dense-iterator defect (dense Optimized iterators correct only for size-preserving convolutions). Recommendation: file it upstream after the port's PR is open, as a person's GitHub write.

## Porter round 4 -- 2026-12-08, linux-gfx1100 (fleet job, headless)

Ordered by Jeff Daily to fix findings 1-6 of "Review 2026-12-08"; questions 1-3 of that review (wheel `rocm[libraries]` dependency, gfx1251, upstream dense-iterator issue) were left alone for Jeff. moatlib accepted `set-state cumm linux-gfx1100 porting` straight from `changes-requested` (lock taken 2026-12-08T01:49:44Z). Host: Radeon Pro W7800 48GB (gfx1100), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=3` (another container was loading GPU 2). Fork `moat-port` aa481c8 -> **845acc3**, 4 commits on top (no rebase, amend or force), pushed with `git -C projects/cumm/src push origin moat-port`; `advance-head cumm 845acc37b7143ad5dcdd8cf09eb873a4e84757e9` run.

Environment, reused from the round-3 job on this host by copying (never moving): the ROCm 10.2.0 wheels (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_sdk_device_gfx1100` and dist-infos), pccm 0.4.16 and ccimport 0.4.4 were `cp -a`'d into this job's venv site-packages, and the 27 ROCm console scripts were copied with their shebang pointed at this venv; the venv's inherited 10.1 links were moved aside to a job-local directory (symlinks only). Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests; 3 failures before the console scripts amdflang, amdlld, amd-smi were copied), AMD clang 24.0.0git (bdc35841c97f). Added to the venv: portalocker 4.4.2, fire 0.7.1, lark 1.3.1 (the round-3 venv's versions; without portalocker the hipRTC conv and inliner tests fail at import). ccimport runs ninja without `-j` (66 jobs on this 64-core host), so the venv's `ninja` is a job-local wrapper that passes `-j$MAX_JOBS` (10). The fork clone was copied from round 3 and re-fetched; its build trees carried round 3's absolute paths, so every run below starts from a clean build. The runtime-only venv was copied from round 3 to `$FLEET_VENV/rtvenv` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0; no devel). All GPU runs under `ulimit -c 0` and `timeout`.

Baseline re-verified at aa481c8 from a clean worktree: `CUMM_HIP_ARCH_LIST=gfx1100 pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py` -> 48 passed, 4 skipped (AmdMfma), 2784 s under heavy host load. (A first attempt in the editable tree is void: Python edits landed mid-run and portalocker was missing.)

### Commits

| sha | title | finding |
|---|---|---|
| 526f0c3 | [ROCm] Pass __bf16 vectors to the gfx1250 bf16 WMMA builtin | 4; body carries 5 |
| 5623467 | [ROCm] Describe WMMA operand layouts as AMD's calculator gives them | 6 |
| 7976fba | [ROCm] Give hipRTC the HIP headers of the loaded runtime | 1, 2 |
| 845acc3 | [ROCm] Return None from get_cudadevrt_path on HIP | 3 |

### Findings 1 and 2 (7976fba): hipRTC headers follow the loaded runtime

Choice: locate first, then check the version, then fail; no fallback to a near version. `cumm/common.py` `get_hiprtc_hip_include()`: the HIP runtime libraries the process has mapped (`/proc/self/maps`, `libamdhip64.so*`/`libhiprtc.so*`; off Linux, `rocm_sdk.find_libraries("amdhip64", "hiprtc")`, which is what a ROCm wheel preloads), the runtime version from `hipRuntimeGetVersion` (ctypes on the mapped library), candidates `<lib>/../include` for each library, then `CUMM_ROCM_PATH/include`; the first whose `hip/hip_version.h` HIP_VERSION (major*1e7+minor*1e5+patch) equals the runtime's exactly wins. Anything else raises a RuntimeError naming the runtime's HIP version and library, the other HIP versions found, `pip install "rocm[libraries]"` and `ROCM_PATH`. Justification: mismatched headers compile without a diagnostic (20 files of `include/hip` differ between ROCm 10.1 and 10.2 here, `diff -rq`), so the only safe outcomes are the runtime's own headers, a root with byte-for-byte the same HIP version (a same-release `/opt/rocm` when the runtime ships no headers), or a clear error. `cumm/nvrtc/__init__.py` `create_nvrtc_code`: for HIP device code the include list becomes shim, runtime include, then the rest with the kernel flags' HIP include directories (`_get_hip_include_lib()[0]`) removed. `_get_hip_include_lib()` with no root now returns the shim alone (`_find_hip_runtime_include` removed). `cumm/constants.py`: a ROCm wheel ignores, with a UserWarning, a found root whose `rocm_version.h` major.minor differs from the wheel's build version (the reviewer's suggested fix), so building against it cannot mix releases either. README: one sentence on the rule.

Evidence (gfx1100, runtime-only venv, tests copied out of the tree, `CUMM_HIP_ARCH_LIST` unset; ROCm 10.1 root = the image's `_rocm_sdk_devel`, HIP 7.16.26385; 10.2 runtime HIP 7.17.26434):
- Before (aa481c8 wheel), `ROCM_PATH=<10.1>`: `CUMM_ROCM_PATH` = the 10.1 root and the hipRTC `-I` list of a SIMT GEMM (`CummNVRTCModule(...).params.opts`) = shim, `<10.1>/include`, cumm include -- the review's finding 1 reproduced.
- 7976fba wheel: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc` 12 passed, 2 skipped (AmdMfma); with `ROCM_PATH=<10.1>` the warning "ignoring the ROCm installation at <10.1>: this cumm was built with ROCm 10.2", `test_nvrtc_gemm.py` 9 passed, 2 skipped, and the `-I` list = shim, `_rocm_sdk_core/include`, cumm include, with or without that ROCM_PATH. Loaded libraries `_rocm_sdk_core/lib/libhiprtc.so.7`, `libamdhip64.so.7`.
- Forced paths (probe patches `_hip_header_version` to hide the runtime include): `ROCM_PATH` = this venv's 10.2 devel root -> accepted (`_rocm_sdk_devel/include`); `CUMM_ROCM_PATH` = 10.1 root -> "hipRTC needs the HIP 7.17.26434 headers of the loaded HIP runtime (.../_rocm_sdk_core/lib/libhiprtc.so.7), and none were found (found only HIP 7.16.26385 in .../_rocm_sdk_devel/include). Install the ROCm runtime package of the same version in this Python environment (pip install "rocm[libraries]"), or set ROCM_PATH to a ROCm installation with HIP 7.17.26434 headers."; no root -> the same without the parenthesis.
- Source tree at 7976fba (development SDK, PYTHONPATH worktree): the three hipRTC test files 12 passed, 2 skipped; chosen include `_rocm_sdk_devel/include` (the SDK hard-links libamdhip64 into `_rocm_sdk_devel/lib`, which core_cc's RUNPATH loads).
- Scripts: `agent_space/r4/rt_probe.py`, `rt_probe_opts.py`, `rt_probe_same.py`, `final_runs.sh` (job-local).

### Finding 3 (845acc3)

`get_cudadevrt_path()` returns None on HIP before touching the library directory. Runtime-only venv: 7976fba wheel -> "TypeError: unsupported operand type(s) for /: 'NoneType' and 'str'"; 845acc3 wheel -> None; its hipRTC tests 12 passed, 2 skipped, and 9 passed, 2 skipped with the 10.1 ROCM_PATH.

### Finding 4 (526f0c3)

`_call_wmma` typedefs the operand element per device pass: `__bf16` for bf16 under `WMMA_K32_GUARD` (gfx1250, gfx1250-strict), `short` for bf16 on gfx11/gfx12, `_Float16` for f16; still filled by `__builtin_memcpy`. Proof with `agent_space/r4/build_wmma.py` (builds the AmdWmma GEMM, 40 kernels, and conv, 11 kernels, test modules; extra flags appended to `_get_hip_device_cflags`), `CUMM_HIP_ARCH_LIST="gfx1100;gfx1201;gfx1250;gfx1250-strict"`:
- aa481c8 + `-flax-vector-conversions=none`: 6 bf16 GEMM TUs fail on gfx1250 with "cannot initialize a parameter of type '... __bf16' ... with an rvalue of type 'short __attribute__((ext_vector_type(16)))'" before ninja stopped; none of the TUs that compiled had an error for gfx1100, gfx1201 or gfx1250-strict (ninja stops at the first failures, so not every TU was reached).
- 526f0c3 tree + `-flax-vector-conversions=none`: all 51 kernels build for all four targets, 0 errors, the same warning set as the default build (pre-existing `-Wdeprecated-literal-operator` in `float8.h`, `-Wparentheses-equality`).
- Default flags, aa481c8 vs the round-4 tree (`agent_space/r4/co_compare.sh`: unbundle each target, `llvm-objdump -d --no-show-raw-insn --no-leading-addr`, module name normalized; `llvm-readelf --notes` vgpr_count, vgpr_spill_count, sgpr_count, private_segment_fixed_size): GEMM 40 objects and conv 11 objects per target, 0 instruction differences and 0 metadata differences on gfx1100, gfx1201, gfx1250 and gfx1250-strict; v_wmma count 576 + 88 on each. gfx1250: 408 `v_wmma_f32_16x16x32_f16`, 256 `v_wmma_f32_16x16x32_bf16`; gfx1100/gfx1201: the same counts of `v_wmma_f32_16x16x16_{f16,bf16}`.
- gfx11 WMMA tests on the 526f0c3 tree (clean worktree): `pytest -v -k 'AmdWmma or AmdMfma' test/test_conv.py test/test_gemm.py test/test_nvrtc_gemm.py` -> 4 passed (AmdWmma GEMM, conv, hipRTC f16 and bf16), 4 skipped (AmdMfma).

### Finding 5 (in 526f0c3's body)

The body corrects e4e6dfb's "up to 138 VGPRs" and carries the reviewer's gfx942 table (MFMA within 2%; SIMT f32 4.4 -> 44.4, f16 0.5 -> 1.0 TFLOPS). Re-measured here: AmdMfma GEMM + conv test modules (51 kernels) built at aa481c8 (MFMA kernel code unchanged since e4e6dfb) for gfx90a/gfx942/gfx950: max vgpr_count 148 / 147 / 147 (GEMM module), max spill 0, max_flat_workgroup_size 256 on all.

### Finding 6 (5623467)

Read from the source of ROCm/amd_matrix_instruction_calculator (clone 94b1f16, 2026-11-11; read as text, not run): InstCalcGfx12 dense 16-bit A/B wave32: lane = 16*((k/4)%2) + i, register 2*(k/8) + (k/2)%2, bits 16*(k%2), so operand element 4*(k/8) + k%4, i.e. element e holds K = 8*(e/4) + 4*(l/16) + e%4 (lanes 0-15: K 0-3, 8-11); output lane 16*(i/8)+j, register i%8. InstCalcGfx11: A element K = e in lanes i and i+16; f32 output register i/2, lane 16*(i%2)+j. The rdna4 table lists gfx1200/gfx1201 only; gfx1250 is not in the calculator. The docstring now gives those layouts, says the kernels load K = 8*(l/16)+i into element i of A and B alike (rocWMMA's order) and why the product is the same, and for gfx1250 that elements 8-15 of both operands are zero. `AmdWarpIterator`'s docstring and comment no longer call that order the WMMA register layout. Neither text reaches generated code (`grep -rl` over the built test modules: 0 files).

### Final measurements at 845acc3 (gfx1100)

    rm -rf cumm/build test/build cumm/core_cc*.so; CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -q test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped (AmdMfma x4) in 217 s

(A real rebuild: e.g. the AmdWmma GEMM module's 58 ninja steps took 229 s of compile time vs 1768 s in the loaded baseline run; the host load had dropped.) Runtime-only proof at 845acc3: 12 passed, 2 skipped (above). `jargon.py --port cumm` clean. `prose.py`: clean on 526f0c3, 5623467 and 845acc3; on 7976fba's body it flags only the package identifiers `rocm[libraries]`, `rocm`, `rocm-sdk-core` written without backticks (clean once backticked); identifiers stay as written and the commit is not amended. Titles 49-67 characters, `[ROCm]` on all four (all HIP-only), no Signed-off-by or Co-Authored-By. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty.

### What the review must check

- The four commits aa481c8..845acc3 only.
- 7976fba: the exact HIP_VERSION equality (patch included) as the acceptance rule for a non-adjacent root, and that it is the right strictness; `/proc/self/maps` as "loaded" on Linux and the `rocm_sdk.find_libraries` fallback elsewhere (Windows path not run; `<lib>/../include` from `bin/` there); the include list rewrite in `create_nvrtc_code` (shim forced first, every `_get_hip_include_lib()[0]` entry removed, runtime include second) and that no other hipRTC path bypasses it; the import-time warning that drops a mismatched root for ROCm wheels (constants.py); the error text names `rocm[libraries]` and ROCM_PATH as asked.
- 526f0c3: per-target element typedef; the code-object identity evidence; the e4e6dfb correction and gfx942 table in its body.
- 5623467: the calculator formulas above against the docstring; the gfx1250 wording (not in the calculator).
- 845acc3: None on HIP before the library lookup.
- Still open for the PR body (from round 2): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale.

### CUDA-side changes in aa481c8..845acc3 (for the nvcc check on the mi355 host)

No header or generated CUDA kernel text changes. Python that runs or imports on CUDA builds:
- `cumm/gemm/wmma/amd.py`: module docstring; `_call_wmma` text (emitted only for AmdWmma, HIP-only kernels). Imported on CUDA through `algospec/all.py`.
- `cumm/gemm/amd_iters.py`: docstring and comment only.
- `cumm/common.py`: new `import ctypes`; new `_loaded_hip_runtime_libs`, `_hip_runtime_version`, `_hip_header_version`, `_hip_version_str`, `get_hiprtc_hip_include` (called only on HIP); `_get_hip_include_lib` no-root branch; `_find_hip_runtime_include` removed.
- `cumm/constants.py`: new `import warnings`; the root check is inside the ROCm-wheel branch only.
- `cumm/nvrtc/__init__.py`: new import of `_get_hip_include_lib`, `get_hiprtc_hip_include` from `cumm.common` (module import on CUDA too); `create_nvrtc_code` builds the include list through a new `all_includes` variable for every backend, rewritten only under `CUMM_HIP_BUILD and not cpu_code`; `get_cudadevrt_path` returns early only under `CUMM_HIP_BUILD`.
- `README.md`: one sentence in the ROCm paragraph.
- Suggested check: the aa481c8 scripts at 845acc3 -- generated GEMM/conv kernel text byte-identical, NVRTC option lists of the 21 cases identical (the include list path changed shape on CUDA), and `import cumm.nvrtc` on a CUDA build.

## Lesson for cuda-to-rocm: give hipRTC the HIP headers of the runtime your extension is bound to

For platform-limits.md ("Runtime-compiled kernels"), next to the hip_runtime.h lesson. hipRTC builds in hip_runtime.h but takes hip_fp16.h, hip_bf16.h and the rest from the include directories it is given, and it compiles against another ROCm release's headers without a diagnostic (ROCm 10.1 and 10.2 differ in 20 files of include/hip, including bf16 comparisons). Do not take the first ROCm root you find (ROCM_PATH, /opt/rocm, a pip SDK), and do not take the first libamdhip64 in `/proc/self/maps`: with two HIP runtimes in one process that is address order, not the copy your extension uses. Let the extension report it: in C++, `&hipRuntimeGetVersion` and `&hiprtcCreateProgram` resolve through the same dynamic-linker lookup as the calls, so `dladdr` on those addresses names the bound libamdhip64 and libhiprtc, and the extension's own `hipRuntimeGetVersion()` gives the version. `dlsym` on a handle to the extension is not equivalent: it searches only the extension's dependency list, while the linker searches `RTLD_GLOBAL` libraries first (the ROCm pip SDK's `preload_libraries` loads its runtime that way), so it can name the other copy. Use `<lib dir>/../include` of the bound runtime, and accept any other directory only if its `hip/hip_version.h` HIP_VERSION equals that version (the same major*10000000 + minor*100000 + patch encoding). Otherwise fail with a message naming the runtime package and the override variable. Seen 2026-12, ROCm 10.2 pip SDK (corrected after a two-runtime test: the first version of this lesson recommended `/proc/self/maps`).

## Lesson for cuda-to-rocm: the gfx1250 bf16 WMMA builtin takes __bf16 vectors, not short

For the matrix-instruction notes. The gfx11 and gfx12 bf16 WMMA builtins (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`, `..._w32_gfx12`) take vectors of short, but gfx1250's `__builtin_amdgcn_wmma_f32_16x16x32_bf16` is declared with vectors of 16 `__bf16`. Passing short vectors compiles only through clang's default lax vector conversions and fails with `-flax-vector-conversions=none`. Choose the element type per target and compile matrix-instruction code once with `-flax-vector-conversions=none` to catch it; the code objects are identical either way. Seen 2026-12, ROCm 10.2.

## Review 2026-12-08 (linux-gfx942, fleet job, headless): porter round 4

Reviewer on `moat-port` 845acc3, scope aa481c8..845acc3 (526f0c3, 5623467, 7976fba, 845acc3), with the pr-review skill. Three child agents reviewed in parallel (hipRTC runtime lookup robustness; gfx1250 bf16 compile and WMMA docstrings against AMD's calculator; CUDA invariance of the Python changes), and one independent child agent fact-checked the finding with its own scripts (valid, reworded). Nothing validated, nothing pushed to the fork. Verdict: **changes requested** (finding 1).

Environment: ROCm 10.2.0 pip SDK installed in the job venv (`rocm[libraries,devel]==10.2.*`, `rocm-sdk-device-gfx942`, index `https://stable.repo.amd.com/rocm/whl-next/`; the venv's inherited 10.1 links moved aside to a job-local directory), HIP 7.17.26434, pccm 0.4.16, ccimport 0.4.4, Python 3.11; MI300X pinned by `HIP_VISIBLE_DEVICES`; ninja capped at `-j96` by a job-local wrapper.

### Status of findings 1-6 of the previous review

| # | status |
|---|---|
| 1 hipRTC headers from any root | resolved for the single-runtime case: the include comes from next to the mapped HIP runtime, another root only at an exact HIP_VERSION match. `hipRuntimeGetVersion` uses the `hip_version.h` encoding (10.2 core lib 71726434 = 7.17.26434 headers; 10.1 71626385 = 7.16.26385). Only 10.2 loaded with the 10.1 devel SDK as the extra root: 10.2 core include. Nothing mapped (rocm_sdk fallback): 10.2 core include. A ROCm wheel drops a root of another ROCm major.minor with a warning. `/opt/rocm` -> `/opt/rocm-X` resolves through maps. With two runtimes mapped the selection is wrong: new finding 1 |
| 2 unexplained compile error | resolved: the RuntimeError names the runtime's HIP version, the headers found, `pip install "rocm[libraries]"` and `ROCM_PATH` (wording issue folded into new finding 1) |
| 3 get_cudadevrt_path TypeError | resolved: returns None under `CUMM_HIP_BUILD` before the library lookup (in-process here: `None`). The runtime-only venv run is the porter's (gfx1100); not repeated here because the fleet guard refused a pip install into a fresh venv |
| 4 gfx1250 bf16 short vectors | resolved: under `-flax-vector-conversions=none` aa481c8 fails exactly the 6 bf16 kernel/target pairs on gfx1250 and gfx1250-strict (5-kernel subset: f16 and bf16 GEMM m64n64k32/w32x32, f16 m128n128k32/w64x64, bf16 m128n64k32/w64x32, bf16 conv fwd m64n64k32), 845acc3 compiles all 40 (5 kernels x 4 targets x 2 flag modes); with default flags disassembly and vgpr/sgpr/agpr/spill/private-segment notes identical aa481c8 vs 845acc3 on gfx1100, gfx1201, gfx1250, gfx1250-strict. The 10.2 builtin takes 16 x `__bf16`; `WMMA_K32_GUARD` is tested before `WMMA_GFX12_GUARD` |
| 5 e4e6dfb VGPR figure | resolved in 526f0c3's body: the gfx942 test build at 845acc3 here has 51 AmdMfma kernels, max vgpr_count 147 (f16 128x128x32/64x64 `ntt`), 0 spills, max_flat_workgroup_size 256; the `ttt` 128x128 kernel has 136, as in the table. The table matches the previous review's measurement row for row |
| 6 WMMA docstring | resolved: `matrix_calculator.py` (ROCm/amd_matrix_instruction_calculator 94b1f16) run for rdna3 and rdna4 `v_wmma_f32_16x16x16_{f16,bf16}` and cdna3 `v_mfma_f32_16x16x16_{f16,bf16}`, A, B and D, CSV parsed against the docstring formulas: all 18 tables match (gfx11 element i = K i, lanes 16-31 repeat, D[2i + l/16][l%16]; gfx12 K = 8(i/4) + 4(l/16) + i%4, D[8(l/16)+i][l%16]; the MFMA line too). gfx1250 is absent from the calculator. The K-order argument holds (both operands use one bijection onto K) |

### Checks run (evidence, not findings)

- **gfx942 tests at 845acc3** (clean worktree, editable install, `rm -rf test/build cumm/build` first): `CUMM_HIP_ARCH_LIST=gfx942 python -m pytest -q -rs test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py` -> 48 passed, 4 skipped (AmdWmma x4) in 140 s, AmdMfma GEMM, conv and hipRTC f16/bf16 included.
- **CUDA invariance:** with a fake nvcc (12.4 banner), a fake CUDA tree, core_cc stubbed, `CUMM_ROCM=0 CUMM_DISABLE_JIT=1 CUMM_CUDA_ARCH_LIST="7.5;8.0;8.6+PTX"`: `create_nvrtc_code` for Simt f32, Simt f16 and Turing f16 GEMMs in ConstantMemory, KernelAndCPU and Direct, options, includes, code and header hashes, libraries and `get_cudadevrt_path()` byte-identical aa481c8 vs 845acc3; CPU-only import identical with UserWarnings as errors. Statically: the include rewrite, `get_hiprtc_hip_include` and the cudadevrt early return sit under `CUMM_HIP_BUILD`; the constants.py block is inside the ROCm-prebuilt branch; every `_get_hip_include_lib` caller is HIP-only; the amd.py/amd_iters.py changes are docstrings and AmdWmma-only text.
- **hipRTC paths:** `hiprtcCreateProgram` is reached only through `tv.NVRTCProgram` from `CummNVRTCModuleBase`, whose parameters all come from `create_nvrtc_code`; every ROCm include in build metadata comes from `_get_hip_include_lib()` (one resolved root), so the string filter is exact. Cost about 1 ms per call.
- **Messages:** `jargon.py --port cumm` clean; `prose.py` clean on 526f0c3, 5623467, 845acc3. Titles 50-68 characters, `[ROCm]` on all four (all HIP-only), AI disclosure in each body, no Co-Authored-By or Signed-off-by. Each message claims what was measured at its own commit; 526f0c3's gfx942 table is labeled as measured since, on code unchanged by that commit.
- **7976fba prose flags:** `prose.py` reports "miscases ROCm" on lines 3, 10 and 17 of its body for the pip package names `rocm[libraries]`, `rocm` and `rocm-sdk-core`. These are the correct identifiers, only without backticks; the publish gate runs `prose.py` on the PR title and body, not on commit bodies, and changing the body needs an amend and force-push. Judgment: no message fix now; backtick them when the series is squashed or its text is reused in the PR body at PR preparation.
- Observations, not findings: a CPU inline kernel on a HIP build now runs `get_hiprtc_hip_include()` (`cumm/inliner/__init__.py:845` calls `create_nvrtc_code` with `cpu_code=False` before choosing the CPU path; pre-existing upstream call), so it can raise when no HIP headers are found, a state in which every GPU kernel fails too; changing the upstream call is a larger footprint than the gap. A ROCm wheel with a system `/opt/rocm` of another release warns once per process that it ignores it; informative.

### Findings

1. **With two HIP runtimes mapped, hipRTC gets the headers of the wrong one, silently.** `cumm/common.py:464-497` (`_loaded_hip_runtime_libs`, `_hip_runtime_version`) takes the first `libamdhip64*` in `/proc/self/maps`, which is address order: the most recently mapped copy, not the one core_cc's `DT_NEEDED libamdhip64.so.7` / `libhiprtc.so.7` bound to (the first loaded). Reproduced with the commit's functions copied verbatim: 10.2 `libamdhip64.so.7`/`libhiprtc.so.7` dlopened by path, then 10.1's, then the real core_cc; `LD_DEBUG=bindings` shows core_cc's `hipMalloc`, `hipGetDevice` and `hiprtcCreateProgram` bound to 10.2, and `get_hiprtc_hip_include()` returns the 10.1 `_rocm_sdk_core/include` (HIP 7.16.26385) with no error, which is the silent mismatch 7976fba exists to prevent. (The reverse order fails at the second load and then picks correctly.) Plausible trigger: a library that brings its own HIP runtime copy and is imported before cumm, after which `_preload_pip_rocm_runtime` maps rocm_sdk's copy by path; not reproduced with a real wheel (the local torch is a source build that shares rocm_sdk's libraries). The same lookup also names `libs[0]` as "the loaded HIP runtime" in the error (`cumm/common.py:541-545`), and that is `libhiprtc.so.7` even with a single runtime loaded (the porter's own error text shows it). Fix: identify the bound copies through core_cc: `ctypes.CDLL(<core_cc path>)` and resolve `hipRuntimeGetVersion` and `hiprtcCreateProgram` through that handle, take their library paths with `dladdr`, call that `hipRuntimeGetVersion`, use `<libamdhip64 dir>/../include` first and name the bound libamdhip64 (and libhiprtc) in the error. The fact-check ran this in both load orders and it returned the bound copy and matching headers each time. Keep the `/proc/self/maps` or rocm_sdk lookup only as a fallback where `dladdr` is unavailable.

Records corrected in place by this review: none. The two lessons of round 4 (hipRTC headers of the loaded runtime; gfx1250 bf16 `__bf16` vectors) match the measurements, but the first says "find the libamdhip64/libhiprtc the process actually mapped (`/proc/self/maps` on Linux)", which is what finding 1 shows is wrong when two copies are mapped; the porter should correct it with the fix ("the copy the extension is bound to, via dladdr on a symbol resolved through it").

Still open for the PR body (from round 2): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale.

### Questions for Jeff

Questions 1-3 of the previous review (wheel `rocm[libraries]` requirement, gfx1251, upstream dense-iterator issue) are still unruled; no new question.

## CUDA 12.8 compile check at 845acc3 (2026-12-07, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 4. It repeats the procedure of "CUDA 12.8 compile check at aa481c8": compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 845acc37b714 with the last checked commit aa481c8b0b60 and with upstream d971d02a0b29 (`git merge-base origin/moat-port d971d02` is still d971d02). aa481c8..845acc3 is 4 commits (526f0c3, 5623467, 7976fba, 845acc3) touching only `README.md`, `cumm/common.py`, `cumm/constants.py`, `cumm/gemm/amd_iters.py`, `cumm/gemm/wmma/amd.py` and `cumm/nvrtc/__init__.py`. Running on CUDA is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-4 review (changes requested) landed while this ran; head is still 845acc3.

**Result:** pass, no CUDA regression found. With generator defaults, the generated GEMM and convolution kernel source is byte-identical at all three commits, and so are nvcc command lines and warnings. Every device code section of every cubin is byte-identical to aa481c8 and d971d02 after the same path normalization as before. `import cumm.nvrtc` works on the CUDA build (source tree and wheel). The NVRTC option lists of the 21 runtime-compilation cases are identical to aa481c8's and d971d02's in all four configurations, and so are the results, error text and PTX. The round-4 include-list rewrite in `create_nvrtc_code` runs only under `CUMM_HIP_BUILD and not cpu_code`, and on CUDA the list it iterates is the same. The CUDA wheel is still named `cumm-cu128` (`cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`).

- Setup: everything is in `<job>/w-cumm`, where `<job>` is this fleet job's directory (its path has the same length as the aa481c8 job's). Scripts and the cccl v2.8.0 clone were copied with `cp -a`, and the repository with `git clone --no-local` (copied, not moved), from the aa481c8 job's `w-cumm` on this host. Remotes were set to the fork and upstream and re-fetched, with push URLs `DISABLED`. Three worktrees at same-length paths: `up` = d971d02, `pv` = aa481c8, `hd` = 845acc3. The scripts' job paths were updated, and the ninja wrapper now passes `-j$MAX_JOBS` (128, the exported value, = physical cores). Toolchain: nvcc 12.8.93, libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV` with `$FLEET_VENV/bin` first on PATH. pccm 0.4.16 and ccimport 0.4.4 were pip-installed into that venv (the same versions, and the same fire 0.7.1, lark 1.3.1, portalocker 4.4.2, as the aa481c8 venv); pybind11 3.0.1, numpy 1.26.4, ninja 1.13.0, cmake 3.31.6. Also `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0`, and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm itself is not installed; each tree goes on `PYTHONPATH`. New driver scripts: `run_core.sh`, `run_nvrtc.sh`, `run_rtct.sh`, `run_wheels.sh`, `rtct_compare.py`.
- Detection: with nvcc on PATH, head reports `CUMM_HIP_BUILD False`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PATH None`, and `get_hip_build_kwargs()` returns `{}`. No build log has `-x hip`, `--offload-arch` or amdclang.
- core_cc with nvcc (`run_core.sh`: `build_core_cc.py <tree>`, fresh `build/core_cc` and no old `core_cc*.so`): builds at all three, in 54/57/57 steps, with one nvcc TU. The command lines at aa481c8 and head are identical, and so is the generated core_cc source. Against d971d02, the only difference is the same three added g++ TUs as before (`CompileInfo_is_hip_build.cc`, `_get_compiled_hip_arch.cc`, `_hip_arch_is_compiled.cc`). Warnings: the same 4 lines at all three. Objects, aa481c8 vs head: of 53, 22 are byte-identical and the other 31 have identical `objdump -d`; none differ in code. (A first pass also removed the tracked `cumm/core_cc/` stub directory; pccm regenerated `__init__.pyi` without its licence header. It was restored with `git checkout`, the script fixed to remove only the `.so`, and everything above comes from the rebuild.)
- Import (`import_check.py`): at all three, `get_compiled_cuda_version()` = (12, 8) and `get_compiled_cuda_arch()` = [(8, 0)]. At aa481c8 and head, `is_hip_build()` = False and `get_compiled_hip_arch()` = []. Device queries raise RuntimeError (no driver), as expected.
- `import cumm.nvrtc` on the CUDA build: works at all three from the source tree, and from the unpacked aa481c8 and head wheels. At head, `get_cudadevrt_path()` returns `/usr/local/cuda/lib64/libcudadevrt.a` (the new HIP early return is not taken), as at aa481c8 and d971d02. `cumm.common.get_hiprtc_hip_include` exists at head and is never called on CUDA. `cumm.gemm.algospec.all`, `cumm.gemm.wmma.amd` and `cumm.gemm.amd_iters` import at aa481c8 and head.
- Kernel generation and nvcc (`run_kgen.sh`, the same `gen_kernels.py`):
  - GEMM, sm_80: 226 kernels, the same name list at all three. 9125 generated files and 656830 lines, byte-identical at all three (`diff -r`, binaries excluded). 253 ninja steps (243 nvcc) at all three, all OK, with identical command lines after path normalization; they are also identical to the previous job's aa481c8 list. Warnings identical (1 line).
  - Convolution, sm_75 + sm_80: 30 kernels. 1394 files and 104310 lines, byte-identical at all three. 73 ninja steps (67 nvcc), identical at all three and to the previous job's aa481c8 list. (The "103 commands (97 nvcc)" of the earlier sections counted raw log lines, some repeated; the deduplicated steps match.) Warnings identical (67 lines).
  - So round 4's `_call_wmma` element typedef and the docstring changes emit nothing on CUDA.
- Device code (`python -I cubin_compare.py`, `cuobjdump -xelf all`, then each ELF section compared), pv vs hd and up vs hd. GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences in both pairs. Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences in both pairs. Before normalization the same 4 raw `.nv.*` differences remain (the `__FILE__` assert string in 4 sm_75 cubins), and whole-cubin bytes differ (243 GEMM, 74 conv) from nvcc's path-hashed `_INTERNAL_<hash>_` prefix, exactly as at aa481c8.
- Changed headers alone: none. `git diff --name-only aa481c8 845acc3 -- include/` is empty and `diff -r pv/include hd/include` reports nothing, so `header_check.sh` and `preprocess_compare.sh` have no input; their aa481c8 results stand for head.
- NVRTC kernels (`run_nvrtc.sh`: `nvrtc_check.py` plus `nvrtc_compare.py`, the same 21 cases and four configurations). 0 differences in options, code, headers, PTX, cubin sections and lowered names, pv-hd and up-hd. Each case's `opts.json` is also identical to the previous job's aa481c8 output after path normalization (21/21 in each configuration). The default list is `-std=c++14 -DTV_ENABLE_HARDWARE_ACC -I /usr/local/cuda/targets/x86_64-linux/include -I <tree>/include --gpu-architecture=sm_80`. Results as before: default c++14 and c++17 21/21 fail with `identifier "FP_NAN" is undefined`; cccl first 21/21 fail with `qualified name is not allowed`; c++17 plus cccl, 9 conv cases compile and 12 GEMM cases fail with `namespace "std" has no member "min"`.
- The two runtime-compilation tests named by the porter (`test/test_nvrtc_gemm.py`, `test/test_conv.py::test_sparse_conv_nvrtc`), compile only:
  - Plain pytest at head (`PYTHONPATH=<hd> python -m pytest -p no:cacheprovider -q test_nvrtc_gemm.py test_conv.py::test_sparse_conv_nvrtc -rs` from `hd/test`): 8 failed, 5 skipped. All 8 fail in `tv.get_compute_capability()` with CUDA error 35 (no driver), before any compile. The 5 skips are the 4 AmdMfma/AmdWmma cases and the HIP-only dynamic-parallelism case.
  - Compile phase (`run_rtct.sh`: `rtc_tests_compile.py <tree> <hd>/test <out>` in four configurations, head's test files with each tree's cumm). The script now also saves the option list of every case, failing ones included (`<tag>.created_opts.json`, captured from `create_nvrtc_code` with the real `add_arch_flag=True` path), and `rtct_compare.py` compares summaries, the compiler message of each failure, PTX and those lists. 20 cases per configuration; 0 differences pv-hd and up-hd in every configuration, all 20 option lists included, and head's summaries equal the previous job's aa481c8 summaries. Default and c++17: 20/20 `FP_NAN`. cccl first: 20/20 `qualified name is not allowed`. c++17 plus cccl: both conv cases compile (PTX 4422/4424 lines, `Simt_f32f32f32f32f32tnt_m64n32k32m32n32k8A1_200_C301LLL_SK`, `kSizeOfParams` 368) and the 18 GEMM cases fail with `std::min`.
  - With each unpacked CUDA wheel as the package: its own list (`cumm/libcudacxx_include`, then the image's triton `backends/nvidia/include`, linked into the job venv, then `cumm/include`); 20/20 fail with `this declaration has no storage class or type specifier`. With `HIDE_TRITON=1` (falls back to `/usr/local/cuda`): 20/20 `qualified name is not allowed`. 0 differences pv-hd and up-hd in both. Running the tests on CUDA is `cuda-not-validated`.
- CUDA wheel name (`run_wheels.sh`: `cp -a` of cccl v2.8.0 into `third_party/cccl`, then `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps` in each tree). All three build `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl` with METADATA `Name: cumm-cu128`; `python setup.py --name` gives `cumm-cu128` with `CUMM_CUDA_VERSION=12.8` and `cumm` with it unset. This is upstream's `cumm-cu1xx` convention. Each wheel's core_cc is setup.py's own build (its hash differs from the tree's). The head wheel has no `rocm_prebuilt.txt`, ships 715 `libcudacxx_include` files, and its core_cc links `libcudart.so.12`, `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8`. File list identical to aa481c8's (968 files); against d971d02's (951) it adds only the 4 AMD Python modules, `core/rtc_std.h` and the 12 `include/tensorview/hip/` headers. The unpacked head wheel reports CUDA (12, 8), arch [(8, 0)], `is_hip_build()` False.
- CMake (`cmake_check.sh`): configure, install and the small `find_package(cumm)` CUDA consumer build at all three, with CUDAToolkit 12.8.93. Installed CMake files identical at all three; installed headers identical between aa481c8 and head; the consumer's nvcc command line identical at all three. The consumer was not run.
- Integrity: `git status --porcelain --untracked-files=no` is empty in all three worktrees (build output, `third_party/cccl` and `cumm/__version__.py` are untracked).

Not checked: anything running on an NVIDIA GPU (GEMM/conv results, NVRTC module load and launch, the two tests' numerical checks), SASS listings (no nvdisasm), sm_86/sm_90 targets, Windows/MSVC, and CUDA 13.

## Porter round 5 -- 2026-12-08, linux-gfx1100 (fleet job, headless)

Ordered by Jeff Daily to fix finding 1 of "Review 2026-12-08 ... porter round 4" (hipRTC headers picked through `/proc/self/maps` with two HIP runtimes loaded), fix the error text that called `libhiprtc` "the loaded HIP runtime", and correct the round-4 cuda-to-rocm lesson. Questions 1-3 (wheel `rocm[libraries]` dependency, gfx1251, upstream dense-iterator issue) left alone for Jeff; 7976fba's backtick prose flags left for the squash at PR preparation, as the review said. moatlib accepted `set-state cumm linux-gfx1100 porting` straight from `changes-requested` (lock 2026-12-08T06:31:05Z). Host: Radeon Pro W7800 48GB (gfx1100), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=3` (another container had GPU 2 at 100%). Fork `moat-port` 845acc3 -> **19caa1c**, 1 commit on top (no rebase, amend or force), pushed with `git -C projects/cumm/src push origin moat-port` (fork pre-push hook ran); `advance-head cumm 19caa1cee372ac770207e2be0419d29b662ce909` run.

Environment, reused from the round-4 job on this host by copying (never moving): the ROCm 10.2.0 wheels (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_sdk_device_gfx1100` and dist-infos), pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1 and lark 1.3.1 `cp -a`'d into this job's venv site-packages (the venv's own lark 0.12.0 moved aside to a job-local directory); 26 ROCm console scripts copied with their shebang pointed at this venv; the venv's inherited ROCm 10.1 links moved aside to a job-local directory (symlinks only); `ninja` replaced by a job-local wrapper passing `-j$MAX_JOBS` (8); the fork clone copied (its copied worktree metadata, which named round 4's worktrees, deleted from this clone's `.git/worktrees` only; stale `__pycache__` and build trees removed); the runtime-only venv copied to `$FLEET_VENV/rtvenv` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0, no devel). Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests), AMD clang 24.0.0git (bdc35841c97f). The first copy, made with one `cp -a` per SDK tree, broke the hard links between `_rocm_sdk_core`, `_rocm_sdk_devel` and `_rocm_sdk_libraries` and `rocm-sdk test` failed `testLibrariesMirroredIntoDevel` (32 files "not hardlinked"); recopying the three trees in one `cp -a` fixed it (lesson below). The 845acc3 wheel was copied from round 4 (`wheels-final`) and verified (its `common.py`, `constants.py`, `nvrtc/__init__.py` byte-identical to `git show 845acc3:...`). The fork's editable install (`pip install -e . --no-build-isolation --no-deps` in `$FLEET_VENV`) supplies the source-tree runs. All GPU runs under `ulimit -c 0` and `timeout`.

### Commit

| sha | title | finding |
|---|---|---|
| 19caa1c | [ROCm] Ask core_cc which HIP runtime it uses for hipRTC headers | 1 (and the error wording) |

### The review's suggested fix is wrong in one load order; what was done instead

First implementation (not committed): the review's method, `ctypes.CDLL(<core_cc>)` and `dladdr` on `hipRuntimeGetVersion` / `hiprtcCreateProgram` looked up through that handle. It fixed the review's case, but `LD_DEBUG=bindings` showed it naming the wrong copy when ROCm 10.1 is loaded first (RTLD_LOCAL) and the wheel's own preload then loads 10.2: core_cc's real `hipMalloc`, `hipGetDevice` and `hiprtcCreateProgram` references were bound to **10.2**, while the handle lookup returned 10.1's libraries. Cause: `rocm_sdk.preload_libraries` (called by `cumm._preload_pip_rocm_runtime`) opens the SDK runtime with `RTLD_GLOBAL` (its default, `rocm_sdk/__init__.py:116-139`), and the dynamic linker resolves core_cc's references through the global scope first; `dlsym(handle, ...)` searches only core_cc's own dependency list, where the soname matches the first-loaded copy. (The review's fact-check ran only orders in which one runtime loaded or the first copy was also the global one.)

Committed design (19caa1c): core_cc reports it. New pybind static `CompileInfo.get_hip_runtime_info()` -> `(version, address of hipRuntimeGetVersion, address of hiprtcCreateProgram)`; on HIP the body calls `hipRuntimeGetVersion` and takes `&hipRuntimeGetVersion` / `&hiprtcCreateProgram` (resolved through core_cc's GOT, the same lookup as its calls); off HIP it returns `(-1, size_t(0), size_t(0))`. Includes through `_CudaInclude` plus a new `_HipRTCInclude` (`cstdint`, `hip/hiprtc.h`), both used only in the HIP branch. Python `_bound_hip_runtime()` names the libraries with `dladdr` (from `CDLL(None)`, else `libdl.so.2`), realpath'd; without `dladdr` (Windows) the libraries are `rocm_sdk.find_libraries("amdhip64", "hiprtc")` as before, the version still from core_cc. `_loaded_hip_runtime_libs`, `_hip_runtime_version` and the `/proc/self/maps` scan are removed (no fallback to maps: on Linux `dladdr` always exists). `get_hiprtc_hip_include()` keeps round 4's rule: candidates `<libamdhip64 dir>/../include`, `<libhiprtc dir>/../include`, then `CUMM_ROCM_PATH/include`, exact HIP_VERSION equality, same error otherwise. Error text now: "hipRTC (<libhiprtc>) needs the HIP X headers of the HIP runtime cumm uses (<libamdhip64>), and none were found ..."; no-version error "can't find the HIP runtime library cumm uses, ...". `cumm/core_cc/common.pyi` regenerated by pccm (one line). README sentence and the `create_nvrtc_code` comment now say "the ROCm runtime cumm is linked to" / "the runtime cumm uses" instead of "loaded".

### Evidence (gfx1100)

Script `agent_space/r5/two_rt.py` (job-local): loads `libamdhip64.so.7`, `libhiprtc.so.7` by path from two ROCm lib dirs in order (`--hsa <dir>` first loads that dir's `libhsa-runtime64.so.1`, needed for 10.2 after 10.1: 10.2's libamdhip64 needs `hsa_amd_vmem_get_vmem_info@ROCR_1`, which 10.1's ROCr lacks; `--global` loads the first dir RTLD_GLOBAL), imports cumm, prints the hipRTC include and its HIP version and the `-I` options of a SIMT GEMM from `create_nvrtc_code`, then compiles and loads it; run under `LD_DEBUG=bindings`, whose core_cc lines are the ground truth (`run_two.sh`). 10.2 = rtvenv `_rocm_sdk_core/lib` (HIP 7.17.26434); 10.1 = the image's `_rocm_sdk_core/lib` (HIP 7.16.26385).

Runtime-only venv (wheel; cumm preloads the 10.2 SDK runtime RTLD_GLOBAL):

| case | core_cc bound to (LD_DEBUG) | 845acc3 headers | 19caa1c headers |
|---|---|---|---|
| A: 10.2, then 10.1 (the review's case) | 10.2 | 10.1 (wrong; compiled and loaded with no error) | 10.2 (compiles, loads) |
| B: 10.1 local, then 10.2 (`--hsa`) | 10.2 (global preload wins) | 10.2 | 10.2 |
| C: 10.1, then 10.2 (10.2 load fails, the review's reverse) | 10.1 | 10.1 | 10.1 |
| D: 10.1 RTLD_GLOBAL, then 10.2 (`--hsa --global`) | 10.1 | 10.2 (wrong) | 10.1 |

Source tree (development SDK, no preload, so the first copy loaded wins), 845acc3 worktree vs the 19caa1c tree: A bound 10.2, before 10.1 headers, after 10.2; B bound 10.1, before 10.2 headers, after 10.1; C bound 10.1, both 10.1; D bound 10.1, before 10.2 headers, after 10.1. So both orders are shown wrong before and right after: 10.2-first (A, wheel and source) and 10.1-first (D wheel; B and D source). In every run of 19caa1c the chosen include is next to the libamdhip64 that LD_DEBUG shows core_cc bound to. The handle-dlsym lookup disagrees with the binding only in wheel case B (it names 10.1, core_cc is bound to 10.2; both wheel runs); in the source tree, which has no global preload, it agrees in every case. Logs: `two-before.log`, `two-after.log`, `two-src-before.log`, `two-src-after.log`.

Every run bound to 10.1 fails the kernel compile with "'stddef.h' file not found" before and after: ROCm 10.1's hipRTC (the image's pip SDK) fails the same on a 3-line kernel including `<stddef.h>` with no cumm involved (`rtc_min.py`: 10.1 compile result 6 with that error, 10.2 result 0). In case B the bound hipRTC is 10.2's but the comgr it uses is 10.1's (`libamd_comgr.so.3` soname matched to the first-loaded copy), with the same failure. Not a cumm issue; the header selection is the evidence.

Single runtime and forced error paths, 19caa1c wheel in the runtime-only venv (`rt_probe.py`, `rt_probe_same.py`, `probes.sh`; log `probes-fix.log`):
- bound `[.../_rocm_sdk_core/lib/libamdhip64.so.7, .../libhiprtc.so.7]`, HIP 7.17.26434, include `_rocm_sdk_core/include`, `-I` = shim, `_rocm_sdk_core/include`, cumm include; same with `ROCM_PATH=<10.1 devel>` after the warning "ignoring the ROCm installation at <10.1>: this cumm was built with ROCm 10.2"; `get_cudadevrt_path()` None.
- runtime headers hidden: `ROCM_PATH` = this venv's 10.2 devel root -> accepted (`_rocm_sdk_devel/include`); 10.1 root -> "hipRTC (.../_rocm_sdk_core/lib/libhiprtc.so.7) needs the HIP 7.17.26434 headers of the HIP runtime cumm uses (.../_rocm_sdk_core/lib/libamdhip64.so.7), and none were found (found only HIP 7.16.26385 in <10.1>/_rocm_sdk_devel/include). Install the ROCm runtime package of the same version in this Python environment (pip install "rocm[libraries]"), or set ROCM_PATH to a ROCm installation with HIP 7.17.26434 headers."; no root -> the same without the parenthesis; version unavailable -> "can't find the HIP runtime library cumm uses, so hipRTC can't be given its HIP headers". Same behavior as round 4 apart from the wording.
- `dladdr` patched out (Windows path): libraries from `rocm_sdk.find_libraries`, HIP 7.17.26434, include `_rocm_sdk_core/include` (`fallback.log`).
- Source tree: `CompileInfo.get_hip_runtime_info()` = (71726434, <addr>, <addr>), libraries `_rocm_sdk_devel/lib/libamdhip64.so.7`, `libhiprtc.so.7`, include `_rocm_sdk_devel/include`.
- CPU-only build (`CUMM_ROCM=0`, worktree at 19caa1c): core_cc builds (55 steps; only the existing 3 "#pragma once in main file" warnings), `get_hip_runtime_info()` = (-1, 0, 0), `is_hip_build()` False.

### Final measurements at 19caa1c (gfx1100)

    rm -rf cumm/build test/build cumm/core_cc*.so; CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -q -rs test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped (AmdMfma x4) in 143 s

(212 objects rebuilt; the working-tree diff hash at the run equals the committed change.) Runtime-only venv, 19caa1c wheel, tests copied out of the tree, `CUMM_HIP_ARCH_LIST` unset, empty job-local `AMD_COMGR_CACHE_DIR`: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc` -> 12 passed, 2 skipped (AmdMfma) in 78 s; with `ROCM_PATH=<10.1 devel>`, `test_nvrtc_gemm.py` -> 9 passed, 2 skipped in 69 s. (A first run against the shared `~/.cache/comgr` took 3.6 s: comgr served cached code objects; lesson below.) The same suite on the first, handle-dlsym implementation was also 48 passed, 4 skipped. `jargon.py --port cumm` clean; `prose.py` clean on the commit message (the quoted error text is in backticks so `rocm[libraries]` is code). Title 63 characters, `[ROCm]` (HIP-only behavior), AI disclosure in the body, no Signed-off-by or Co-Authored-By. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty.

### What the review must check

- 19caa1c only (845acc3..19caa1c).
- The claim that `&hipRuntimeGetVersion` / `&hiprtcCreateProgram` in core_cc (GLOB_DAT through the GOT) resolve to the same definitions as core_cc's calls: the LD_DEBUG tables above, and whether a lazy (`RTLD_LAZY`, e.g. `sys.setdlopenflags`) import could make them differ (both are resolved through the same scope; the address is bound at load, a lazy call at first use).
- That `dlsym` through a core_cc handle is wrong in case B (the reason the review's suggested method was not used), reproducible with `two_rt.py` / `run_two.sh`.
- The new pybind function on non-HIP builds (`(-1, 0, 0)`, one new g++ TU), the `_HipRTCInclude` include class (HIP branch only), the regenerated stub.
- Exact HIP_VERSION rule, candidates order and error text unchanged apart from wording; the Windows path (`rocm_sdk.find_libraries`, version from core_cc) is still not run on Windows.
- Still open for the PR body (from round 2): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale; 7976fba's body needs backticks around `rocm[libraries]`, `rocm`, `rocm-sdk-core` at the squash.

### CUDA-side changes in 845acc3..19caa1c (for the nvcc check on the mi355 host)

No header, kernel generator or generated CUDA kernel text changes. On CUDA and CPU-only builds:
- `cumm/common.py` `CompileInfo.get_hip_runtime_info` (pybind static, `pccm.static_function`): core_cc gains one g++ TU, `CompileInfo_get_hip_runtime_info.cc`, whose body is `return std::make_tuple(-1, size_t(0), size_t(0));`, and one Python method. `_HipRTCInclude` is defined but referenced only in the HIP branch.
- `cumm/common.py`: `_DlInfo`, `_get_dladdr`, `_bound_hip_runtime` replace `_loaded_hip_runtime_libs` and `_hip_runtime_version`; reached only from `get_hiprtc_hip_include` (HIP only).
- `cumm/core_cc/common.pyi`: one stub line.
- `cumm/nvrtc/__init__.py`: comment text only. `README.md`: one sentence in the ROCm paragraph.
- Suggested check: core_cc with nvcc builds with exactly that one added g++ TU and otherwise identical command lines; `CompileInfo.get_hip_runtime_info()` == (-1, 0, 0) on the CUDA build; generated GEMM/conv kernel text byte-identical to 845acc3; NVRTC option lists of the 21 cases identical; `import cumm.nvrtc`.

Scripts and logs: `agent_space/r5/` (job-local): `two_rt.py`, `run_two.sh`, `rtc_min.py`, `rt_probe.py`, `rt_probe_same.py`, `probes.sh`, `suite.sh`, `msg.txt`.

## Lesson for cuda-to-rocm: comgr caches runtime-compiled code objects across processes

For validation.md, where runtime-compilation tests are discussed. ROCm's code-object manager keeps a content-keyed cache of hipRTC output in `~/.cache/comgr` (here 6.2 GB, shared by every process of the user), so a rerun of hipRTC tests can skip compilation entirely: the same 14 tests took 77 s with an empty cache and 3.6 s against the shared one. The key covers the inputs, so a cached result is not wrong, but a "does it still compile" check should set `AMD_COMGR_CACHE_DIR` to an empty directory. Seen 2026-12, ROCm 10.2 pip SDK.

## Lesson for moat-porting: copy the pip ROCm SDK trees with a single cp -a

For the fleet build recipes. `_rocm_sdk_core`, `_rocm_sdk_devel` and `_rocm_sdk_libraries` share files through hard links (libamdhip64 in core and devel is one inode). Copying them into another job's venv with one `cp -a` per tree breaks those links: `rocm-sdk test` then fails `testLibrariesMirroredIntoDevel` (32 files "not hardlinked"), and a build that links devel's libamdhip64 loads a different file from the runtime's. Copy the three trees in one `cp -a` invocation, then run `rocm-sdk test`. Seen 2026-12, ROCm 10.2.

## CUDA 12.8 compile check at 19caa1c (2026-12-07, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 5. It repeats the procedure of "CUDA 12.8 compile check at 845acc3": compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 19caa1cee372 with the last checked commit 845acc37b714 and with upstream d971d02a0b29 (`git merge-base origin/moat-port d971d02` is still d971d02). 845acc3..19caa1c is one commit (19caa1c) touching `README.md`, `cumm/common.py`, `cumm/core_cc/common.pyi` (2 added lines: the `@staticmethod` decorator and the stub) and one comment in `cumm/nvrtc/__init__.py`; nothing under `include/` or `test/`. Running on CUDA is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-5 review (linux-gfx942 took the lock) started while this ran; head is still 19caa1c.

**Result:** pass, no CUDA regression found. core_cc builds with nvcc, and its command lines are identical to 845acc3's apart from the one added g++ unit `CompileInfo_get_hip_runtime_info.cc`. `CompileInfo.get_hip_runtime_info()` returns (-1, 0, 0) on the CUDA build (source tree and wheel). With generator defaults, the generated GEMM and convolution kernel source is byte-identical at all three commits, and so are the nvcc command lines and warnings. Every device code section of every cubin is byte-identical to 845acc3 and d971d02. `import cumm.nvrtc` works. The NVRTC option lists of the 21 runtime-compilation cases are identical to 845acc3's and d971d02's in all four configurations, and so are the results, error text and PTX. The CUDA wheel is still `cumm-cu128` (`cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`).

- Setup: everything is in `<job>/w-cumm`, where `<job>` is this fleet job's directory (its path has the same length as the 845acc3 job's). Scripts and the cccl v2.8.0 clone were copied with `cp -a`, the repository with `git clone --no-local`, and the 845acc3 job's logs, NVRTC outputs, compile-phase outputs and wheel file list into `w-cumm/prev` with `cp -a`. Everything was copied, not moved, from the 845acc3 job's `w-cumm` on this host. Remotes were set to the fork and upstream and re-fetched, with push URLs `DISABLED`. Three worktrees at same-length paths: `up` = d971d02, `pv` = 845acc3, `hd` = 19caa1c. Only the job paths in the scripts changed (`env.sh`, the ninja wrapper, the path pattern in `rtct_compare.py`), plus the commit range in `header_check.sh`. Toolchain: nvcc 12.8.93, libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV` with `$FLEET_VENV/bin` first on PATH, after only the ninja wrapper's directory. The wrapper passes `-j$MAX_JOBS` (128, the exported value, = physical cores). pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2 were pip-installed into that venv (the same versions as before); pybind11 3.0.1, numpy 1.26.4, ninja 1.13.0, cmake 3.31.6. Also `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm itself is not installed; each tree goes on `PYTHONPATH`.
- Two operator errors, both corrected and rerun; neither is a port defect. (1) Three one-off import checks ran without `env.sh`, so nvcc was not on PATH. cumm's import-time JIT then rebuilt each tree's `cumm/core_cc*.so` for what it detected: a CPU-only build at d971d02, and at 845acc3 and 19caa1c a HIP build against the image's ROCm 10.1 (`is_hip_build()` True, `get_hip_runtime_info()` = (71626385, ...)). That is the port's documented detection order, not a CUDA regression. Both trees' `build/` and `cumm/build/` were removed and `run_core.sh` rerun; every later command sourced `env.sh`, and all results below come from the rerun. (2) An import check run while `run_kgen.sh` was compiling conv at d971d02 rebuilt that tree's core_cc for the other arch list. ccimport copies the result over the loaded `.so` in place (`shutil.copy`, `ccimport/core.py:177`), and the kgen process segfaulted at exit after `BUILD OK` (rc 139). Conv at d971d02 was rerun alone from a clean `build/kgen_conv`: rc 0. Rule for this procedure: run nothing that imports cumm from a tree while another job builds in it.
- Detection: with nvcc on PATH, head reports `CUMM_HIP_BUILD False`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PATH None`, and `get_hip_build_kwargs()` returns `{}`. No build log has `-x hip`, `--offload-arch` or amdclang. core_cc at each tree links `libcudart.so.12`, `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8`, and no HIP library.
- core_cc with nvcc (`run_core.sh`): builds at all three in 54/57/58 steps, with one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`). 845acc3 vs head: the explicit build's normalized command lines differ only by the added `g++ ... CompileInfo_get_hip_runtime_info.cc` line, and the import-time JIT build's step list only by the same unit. The 845acc3 command lines are identical to the previous job's 845acc3 list. Against d971d02, the difference is that unit plus the three HIP-query units from earlier rounds (`CompileInfo_is_hip_build.cc`, `_get_compiled_hip_arch.cc`, `_hip_arch_is_compiled.cc`). Warnings are identical at all three after normalization (the `#pragma once in main file` lines from both builds and nvcc's sm_52 deprecation note). The generated core_cc source differs from 845acc3's only in the `get_hip_runtime_info` declaration in `CompileInfo.h`, the new `CompileInfo_get_hip_runtime_info.cc` (body `return std::make_tuple(-1, size_t(0), size_t(0));`, no HIP include), and one `def_static("get_hip_runtime_info", ...)` line in `PyBindCompileInfo_bind_CompileInfo.cc`. Objects, 845acc3 vs head: of the 53 common objects, 21 are byte-identical and 31 have identical `objdump -d`. The one remaining is `PyBindCompileInfo_bind_CompileInfo.cc.o`, which differs because of that added binding. The nvcc object differs in 3 bytes (nvcc's path hash; d971d02 vs 845acc3 differs the same way). Its host `objdump -d` and its embedded sm_52 cubin are byte-identical at all three. pccm's regenerated `cumm/core_cc/common.pyi` equals the committed one (`git status` clean).
- Import (`import_check.py` plus a direct call): at all three, `get_compiled_cuda_version()` = (12, 8) and `get_compiled_cuda_arch()` = [(8, 0)]. At 845acc3 and head, `is_hip_build()` = False and `get_compiled_hip_arch()` = []. At head, `get_hip_runtime_info()` = (-1, 0, 0). Device queries raise RuntimeError (no driver), as expected.
- `import cumm.nvrtc` on the CUDA build: works at all three, from the source tree and from the unpacked wheels. `get_cudadevrt_path()` returns `/usr/local/cuda/lib64/libcudadevrt.a` from the source trees, and the wheel's own `cumm/lib/libcudadevrt.a` from each unpacked wheel, the same at all three. At head, `cumm.common` has `get_hiprtc_hip_include` and `_bound_hip_runtime`, and no longer `_loaded_hip_runtime_libs`. None of them is called on CUDA. `cumm.gemm.algospec.all`, `cumm.gemm.wmma.amd` and `cumm.gemm.amd_iters` import at 845acc3 and head.
- Kernel generation and nvcc (`run_kgen.sh`, the same `gen_kernels.py`, fresh build directories):
  - GEMM, sm_80: 226 kernels, the same name list at all three. 9125 generated files and 656830 lines, byte-identical at all three (`diff -r` over `build/kgen_gemm/build`, excluding objects, dependency files, `.gch` and `.so`). 253 ninja steps (243 nvcc), all OK at all three. The command lines are identical after path normalization, leaving out the import-time core_cc JIT lines, and also identical to the previous job's 845acc3 list. Warnings identical (1 line).
  - Convolution, sm_75 + sm_80: 30 kernels. 1394 files and 104310 lines, byte-identical at all three. 73 ninja steps (67 nvcc), identical at all three and to the previous job's 845acc3 list. Warnings identical (67 lines, compared sorted because parallel output interleaves).
- Device code (`python -I cubin_compare.py`), pv vs hd and up vs hd. GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences in both pairs. Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences in both pairs. As at 845acc3, the same 4 raw `.nv.*` differences remain before normalization (the `__FILE__` assert string in 4 sm_75 cubins). Whole-cubin bytes also differ (243 GEMM, 74 conv) because of nvcc's path-hashed `_INTERNAL_<hash>_` prefix.
- Changed headers alone: none. `git diff --name-only 845acc3 19caa1c -- include/` is empty (`header_check.sh` gets an empty list), and the installed headers of the CMake check are identical between 845acc3 and head. The 845acc3 and aa481c8 header results stand for head.
- NVRTC kernels (`run_nvrtc.sh`: the same 21 cases in four configurations): 0 differences in options, code, headers, PTX, cubin sections and lowered names, pv-hd and up-hd. Each case's `opts.json` at head is also identical to the previous job's 845acc3 output after path normalization (21/21 in each configuration). The default list is unchanged: `-std=c++14 -DTV_ENABLE_HARDWARE_ACC -I /usr/local/cuda/targets/x86_64-linux/include -I <tree>/include --gpu-architecture=sm_80`. Results as before: default c++14 and c++17 fail 21/21 with `identifier "FP_NAN" is undefined`; cccl first fails 21/21 with `qualified name is not allowed`; with c++17 plus cccl, the 9 conv cases compile and the 12 GEMM cases fail with `namespace "std" has no member "min"`.
- The two runtime-compilation tests named by the porter (`test/test_nvrtc_gemm.py`, `test/test_conv.py::test_sparse_conv_nvrtc`), compile only. Head's test files are unchanged since 845acc3.
  - Plain pytest at head (`PYTHONPATH=<hd> python -m pytest -p no:cacheprovider -q test_nvrtc_gemm.py test_conv.py::test_sparse_conv_nvrtc -rs` from `hd/test`): 8 failed, 5 skipped, as at 845acc3. All 8 fail in `tv.get_compute_capability()` with CUDA error 35 (no driver), before any compile. The 5 skips are the 4 AmdMfma/AmdWmma cases and the HIP-only case.
  - Compile phase (`run_rtct.sh`: `rtc_tests_compile.py` in four configurations, head's test files with each tree's cumm): 20 cases per configuration, with the option list of every case compared, failing ones included. There are 0 differences pv-hd and up-hd in every configuration, and 0 between head and the previous job's 845acc3 outputs. Default and c++17: 20/20 `FP_NAN`. cccl first: 20/20 `qualified name is not allowed`. c++17 plus cccl: both conv cases compile (PTX 4422/4424 lines, `Simt_f32f32f32f32f32tnt_m64n32k32m32n32k8A1_200_C301LLL_SK`, `kSizeOfParams` 368), and the 18 GEMM cases fail with `std::min`.
  - With each unpacked CUDA wheel as the package, the wheel uses its own include list: `cumm/libcudacxx_include`, then the image's triton `backends/nvidia/include` (reached through the job venv's base links), then `cumm/include`. 20/20 fail with `this declaration has no storage class or type specifier`. With `HIDE_TRITON=1`, 20/20 fail with `qualified name is not allowed`. Both modes show 0 differences pv-hd, up-hd, and head vs the previous job's 845acc3. Running the tests on CUDA is `cuda-not-validated`.
- CUDA wheel name (`run_wheels.sh`: `cp -a` of cccl v2.8.0 into `third_party/cccl`, then `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps` in each tree). All three build `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl` with METADATA `Name: cumm-cu128`. `python setup.py --name` gives `cumm-cu128` with `CUMM_CUDA_VERSION=12.8` and `cumm` with it unset. This is upstream's `cumm-cu1xx` convention. The head wheel has no `rocm_prebuilt.txt` and ships 715 `libcudacxx_include` files. Its core_cc links `libcudart.so.12`, `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8`, and reports CUDA (12, 8), arch [(8, 0)], `is_hip_build()` False and `get_hip_runtime_info()` (-1, 0, 0). Its file list (968 files) is identical to 845acc3's and to the previous job's 845acc3 list. Against d971d02's (951 files), it adds only the same 17 files as before (the AMD Python modules, `core/rtc_std.h` and the `include/tensorview/hip/` headers).
- CMake (`cmake_check.sh`): configure, install and the small `find_package(cumm)` CUDA consumer build succeed at all three, with CUDAToolkit 12.8.93. The installed CMake files are identical at all three, the installed headers identical between 845acc3 and head, and the consumer's nvcc command line identical at all three. The consumer was not run.
- Integrity: `git status --porcelain --untracked-files=no` is empty in all three worktrees (build output, `third_party/cccl` and `cumm/__version__.py` are untracked).

Not checked: anything running on an NVIDIA GPU (GEMM/conv results, NVRTC module load and launch, the two tests' numerical checks), SASS listings (no nvdisasm), sm_86/sm_90 targets, Windows/MSVC, and CUDA 13.
