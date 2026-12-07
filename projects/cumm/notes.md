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

Performance, MI300X, 4096^3, 10-run average after 3 warm-up (`agent_space/mfma/bench1.py`):

| kernel | ms | TFLOPS |
|---|---|---|
| AmdMfma f16->f16, 128x128x32 / 64x64, B row-major | 1.44 | 95.5 |
| AmdMfma bf16->bf16, same | 1.41 | 97.2 |
| AmdMfma f16, B column-major (`tnt`) | 1.18 | 116.6 |
| Simt f32 128x128x8 | 26.30 | 5.2 |
| Simt f16 (f32 acc) 128x128x8 | 293.33 | 0.5 |
| hipblasGemmEx f16 (f32 compute), zero data | 0.160 | 857 |
| hipblasGemmEx bf16 | 0.171 | 804 |

The MFMA family clears the plan's "clearly faster than SIMT" bar (~200x fp16 SIMT) but is at ~12-14% of hipBLAS: the performance round still owes work (candidates: wider warp tiles / more blocks per warp, LDS layout for the transposed-store path, 32x32x8 instructions, gfx950's 16x16x32 forms, prefetch depth).
