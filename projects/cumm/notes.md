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
- **Upstream defect found (not port-specific, identical on CUDA):** the dense "Optimized" iterators build `layout_npq` from `problem.input_dims` for forward (and `output_dims` for backward input) while the GEMM row index runs over the output (input) positions (`cumm/conv/input_iters.py` ctor around line 83, `is_output`), so dense conv is only correct when the output spatial size equals the input's (size-preserving padding, stride 1). A valid (pad 0) or strided forward is wrong in ~95% of elements; dense backward input with non-preserving padding is also wrong (corrected 2026-12-09 by the round-8 review, on Jeff Daily's word: an NVIDIA reproduction showed it follows the row-decomposition model, not the `R-1-pad` padding this line first said). spconv uses the sparse iterators, which are fine. Also `calc_output_dims` uses `(in + 2p - k*d)/s + 1`, which differs from the usual formula for dilation > 1. Dense backward weight (`ConvAllOp` with a dense layout) fails to compile upstream (`mask_width` member missing). The test keeps dense cases size-preserving. Filed upstream by Jeff Daily as https://github.com/FindDefinition/cumm/issues/37 (recorded 2026-12-09).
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
- Under hipRTC with `-std=c++17`, `std::swap` (constexpr only from C++20 in libstdc++) is a host function and cannot be called in device code; `test/cutest_nvrtc_std.py` (upstream dev script) asks for `std="c++17"` and fails there; our run used a copy changed to `std="c++20"`, which compiles and runs (corrected 2026-12-08, porter round 8 addendum). NVRTC users rely on nvrtc_std's HD versions. Kernels for HIP RTC should avoid non-constexpr std functions or use C++20.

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
- Constraints: dtype_a == dtype_b in {f16, bf16}, acc f32, warp K == tile K (no in-block split K), warp tile multiples of 16, tile K multiple of 16. (Review 2026-12-09 round 10: from ae59204 tile K must be a multiple of 32. Porter round 11: from 76f35c7 both input load thread maps must also cover the tile.)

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
- **Kernel selection on HIP**: never compare `min_arch` with `tv.get_compute_capability()` (gfx90a reports (9,0), gfx11xx share (11,0)). Use `tv.get_device_arch()` and `cumm.gemm.algospec.core.get_available_algo_str_from_gfx(arch)`, and `CompileInfo.hip_arch_is_compiled(arch)` / `get_compiled_hip_arch()` instead of `arch_is_compiled((maj, min))`. NVIDIA tensor-op descriptors (Volta/Turing/Ampere) must not be generated or selected on HIP; AMD families are `AmdMfma` (gfx90a/942/950) and `AmdWmma` (gfx1100-1103, gfx1150-1153, gfx1200-1201, gfx1250, gfx1250-strict; run on gfx1100, 2026-12-08), fp16/bf16 in, fp32 accumulate, `TensorOp((16, 16, 16))`, tile K a multiple of 32 (ae59204) and a global load thread map that covers the tile (76f35c7 refuses the rest at generation: tile K 96, 160, 192 and 224 with K-contiguous A or B, and block warp counts of 3, 6, 9 or 12 at any tile K (Review 2026-12-09 round 11); use 32 or 64 with a power-of-two warp count; gfx1250 takes 32-K steps only at tile K a multiple of 64), warp K == tile K, warp M/N multiples of 16; channel counts (contiguous dims) must be multiples of 8 (16-byte access) and the output width a multiple of 8 for fp16/bf16 output, 4 for fp32 -- keep SIMT fallbacks for misaligned shapes, as spconv already does for CUDA.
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

1. Wheel dependencies: `cumm-rocm102`'s metadata has no ROCm requirement, so `pip install cumm-rocm102` alone gives an import that cannot load the HIP runtime. Recommendation: add `Requires-Dist: rocm[libraries]==<major>.<minor>.*`, stamped at build time with the name, so the wheel pulls the runtime it was built against; decide with the wheel venue. **Answered 2026-12-08 (Jeff Daily, Decision 9): yes; done in 33d8200, see "Porter round 8, part 4".**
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

For platform-limits.md ("Runtime-compiled kernels"), next to the hip_runtime.h lesson. hipRTC builds in hip_runtime.h but takes hip_fp16.h, hip_bf16.h and the rest from the include directories it is given, and it compiles against another ROCm release's headers without an error (ROCm 10.1 and 10.2 differ in 20 files of include/hip, including bf16 comparisons). Do not take the first ROCm root you find (ROCM_PATH, /opt/rocm, a pip SDK), and do not take the first libamdhip64 in `/proc/self/maps`: with two HIP runtimes in one process that is address order, not the copy your extension uses. Let the extension report it: in C++, `&hipRuntimeGetVersion` and `&hiprtcCreateProgram` resolve through the same dynamic-linker lookup as the calls, so `dladdr` on those addresses names the bound libamdhip64 and libhiprtc, and the extension's own `hipRuntimeGetVersion()` gives the version. That holds under immediate binding (`RTLD_NOW`, Python's default for extensions), and with GNU ld even under lazy binding, because a function that is both called and address-taken gets one GOT slot bound at load. lld gives the call its own lazily bound PLT slot, so under `RTLD_LAZY` a runtime made global later can take the call but not the address. Check that the libhiprtc belongs to the same release as the runtime, too: hipRTC builds in its own hip_runtime.h, and a package that loads another release's libhiprtc `RTLD_GLOBAL` before your extension wins its hipRTC references while the runtime stays yours, so the right runtime headers then compile with the wrong hipRTC and no error. `hiprtcVersion` does not tell releases apart (ROCm 10.1 and 10.2 both report 9.0), but hipRTC predefines `HIP_VERSION_MAJOR`, `HIP_VERSION_MINOR` and `HIP_VERSION_PATCH` of its own release with no header (they come from libhiprtc, not comgr: 10.1's libhiprtc on 10.2's comgr reports 10.1's version). So compile a header-less source whose `#pragma message` stringizes the three macros through the bound libhiprtc (dlopen the path dladdr gave; no options are needed), read them from the program log, compare them with the extension's `hipRuntimeGetVersion()`, and cache the result for the process: about 0.34 s with an empty comgr cache and 25 ms with a warm one. If the compile reports no version, fail rather than guess. That decides the release whatever the layout. Header-based rules fail one way or the other: requiring the release's headers next to the libhiprtc refuses a correct libhiprtc whose directory has no headers next to it, and trusting two libraries that share a directory passes a hand-assembled directory holding two releases' libraries. Neither kind of check sees which comgr does the compile; a comgr of another release already loaded before your extension does the compile even when the libhiprtc is the right one. The mix is not entirely silent: a kernel that includes `hip/hip_version.h` from another release gets `-Wmacro-redefined` warnings for the version macros in the hipRTC program log, which callers rarely show; one that includes only `hip_runtime.h` and `hip_fp16.h` gets none. `dlsym` on a handle to the extension is not equivalent: it searches only the extension's dependency list, while the linker searches `RTLD_GLOBAL` libraries first (the ROCm pip SDK's `preload_libraries` loads its runtime that way), so it can name the other copy. Try `<lib dir>/../include` of the bound runtime first, and accept it or any other directory only if its `hip/hip_version.h` HIP_VERSION equals that version (the same major*10000000 + minor*100000 + patch encoding). Otherwise fail with a message naming the runtime package and the override variable. Seen 2026-12, ROCm 10.2 pip SDK (corrected after a two-runtime test: the first version of this lesson recommended `/proc/self/maps`; binding and libhiprtc caveats added by the round-5 review; the libhiprtc rule as implemented and measured in porter round 6; the predefined version macros, the one-installation assumption and the warning added by the round-6 review; the libhiprtc rule replaced by the predefined-macro check, as implemented and measured in porter round 7; "without a diagnostic" made "without an error" and the include rule made exact by the round-7 review, after measuring the warnings in both directions).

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

## Review 2026-12-08 (linux-gfx942, fleet job, headless): porter round 5

Reviewer on `moat-port` 19caa1c. Scope: 845acc3..19caa1c (one commit, 19caa1c), reviewed with the pr-review skill. One independent child agent fact-checked the review's conclusions with its own scripts (see below). Nothing was validated and nothing was pushed to the fork. Verdict: **changes requested** (finding 1: a gap left in the same header rule, not a regression of this commit). One record corrected in place: the round-4 lesson (see below).

Environment: the ROCm 10.2.0 pip SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, copied with one `cp -a`), `rocm_sdk*` and `rocm_sdk_device_gfx942`, plus pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1 and lark 1.3.1, all `cp -a`'d from the round-4 review job's venv on this host into this job's venv. The venv's inherited 10.1 links and its lark 0.12.0 were moved aside to job-local directories, and the 26 ROCm console scripts were copied with their shebang pointed at this venv. Checked: `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests). HIP 7.17.26434, Python 3.11, MI300X pinned by `HIP_VISIBLE_DEVICES`, ninja capped at `-j96` by a job-local wrapper. ROCm 10.1 for the two-runtime runs is the image's pip SDK, `/opt/python-3.11-venv/.../_rocm_sdk_core/lib` (HIP 7.16.26385). Builds: the fork's editable install (`$FLEET_VENV/bin/python -m pip install -e . --no-build-isolation --no-deps`; core_cc built by the JIT with `CUMM_HIP_ARCH_LIST=gfx942`); ROCm wheels of 19caa1c and 845acc3 from clean worktrees (`CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel . --no-build-isolation --no-deps`), unzipped and used through `PYTHONPATH` (they carry `rocm_prebuilt.txt`, so cumm preloads the SDK runtime RTLD_GLOBAL, as an installed wheel does); a source tree at 845acc3 whose core_cc the JIT built in place. All GPU runs ran under `ulimit -c 0` and `timeout`, with an empty job-local `AMD_COMGR_CACHE_DIR` per run.

### Status of finding 1 of the previous review

Resolved. core_cc reports the runtime it is bound to, and the include chosen for hipRTC sits next to the libamdhip64 that `LD_DEBUG=bindings` shows core_cc bound to in every case below. The error text is also fixed: it now names the hipRTC library and the HIP runtime library separately.

Script `agent_space/two_rt.py` (job-local, independent of the porter's): loads `libamdhip64.so.7` and `libhiprtc.so.7` by path in the given order (`hsa=` first loads that directory's `libhsa-runtime64.so.1`, which 10.2 after 10.1 needs), imports cumm, and prints three things: `dlsym` through a ctypes handle to core_cc (the previous review's suggested method), `get_hip_runtime_info()` with `dladdr`, and `get_hiprtc_hip_include()` with its HIP_VERSION. It then compiles with hipRTC, loads and runs a kernel that stores `HIP_VERSION`, which proves which headers the compile really used. Each run is under `LD_DEBUG=bindings` (`run_two.sh`, `matrix.sh`; log `matrix.log`).

| case | build | core_cc bound to (LD_DEBUG: hipMalloc, hiprtcCreateProgram) | 845acc3 include / kernel HIP_VERSION | 19caa1c include / kernel HIP_VERSION | handle dlsym |
|---|---|---|---|---|---|
| A: 10.2, then 10.1 (local) | wheel | 10.2 | 10.1 / 71626385 (wrong, no error) | 10.2 / 71726434 | 10.2 |
| B: 10.1 local, then 10.2 | wheel | 10.2 (the global preload wins) | 10.2 / 71726434 | 10.2 / 71726434 | **10.1 (wrong)** |
| C: 10.1, then 10.2 (no hsa, 10.2 fails to load) | wheel | 10.1 | 10.1 / 71626385 | 10.1 / 71626385 | 10.1 |
| D: 10.1 RTLD_GLOBAL, then 10.2 | wheel | 10.1 | 10.2 / 71726434 (wrong) | 10.1 / 71626385 | 10.1 |
| A | source | 10.2 | 10.1 (wrong) | 10.2 | 10.2 |
| B | source | 10.1 (first loaded) | 10.2 (wrong) | 10.1 | 10.1 |
| C | source | 10.1 | 10.1 | 10.1 | 10.1 |
| D | source | 10.1 | 10.2 (wrong) | 10.1 | 10.1 |

So 845acc3 is wrong in both load orders (10.2 first: A; 10.1 first: wheel D, source B and D), and 19caa1c is right in all eight. The porter's reason for not using the review's suggested method holds: in wheel case B, `dlsym` on the core_cc handle names 10.1 while core_cc is bound to 10.2. In B, LD_DEBUG logs one extra `hiprtcCreateProgram` lookup against 10.1, and that line is the script's own handle `dlsym`. On gfx942, ROCm 10.1's hipRTC compiled this kernel without error (it includes `hip_fp16.h`, not `stddef.h`), so the "'stddef.h' file not found" failure the porter saw on gfx1100 did not come up here.

### The porter's open question: can RTLD_LAZY separate the address from the calls?

For these two functions it cannot, with the GNU ld link this build uses. For other functions it can, but then the process is already broken before headers matter.

- Relocations (`readelf -rW`, the editable core_cc and the wheel's): `hipRuntimeGetVersion@hip_4.2` and `hiprtcCreateProgram` have only `R_X86_64_GLOB_DAT`, and no `JUMP_SLOT`. Their call sites (`call hipRuntimeGetVersion@plt`, `call hiprtcCreateProgram@plt`) go to `.plt.got` stubs that `jmp *` through that same GOT slot (`objdump -d -j .plt.got`). GNU ld emits this layout when a function is both called and address-taken. A GLOB_DAT relocation is bound at load even under RTLD_LAZY, so the reported address and every call of these two functions use one slot. core_cc has no `DT_FLAGS` BIND_NOW. 39 other HIP/hipRTC imports (for example `hipMalloc`, `hipGetDevice`, `hiprtcCompileProgram`) are `JUMP_SLOT`.
- Measured (`lazy.sh`, log `lazy.log`; the fact-check reproduced it with flushed output). Source tree, `sys.setdlopenflags(os.RTLD_LAZY)`, core_cc imported (bound to the 10.2 devel copy through its RUNPATH), then 10.1 loaded RTLD_GLOBAL before anything in core_cc is called: `get_hip_runtime_info()` returns 71726434 with both addresses in 10.2, and the include is 10.2's. LD_DEBUG then shows the lazy `hipMalloc` and `hiprtcCompileProgram` binding to **10.1**, because the global scope is searched before core_cc's local scope. The allocation through 10.1's `hipMalloc` returns. The process segfaults (rc 139) at the first `hiprtcCompileProgram`, which 10.1 receives for a program that 10.2's `hiprtcCreateProgram` created, so no kernel is ever compiled with the wrong headers. (This review first wrote "at the first allocation"; its own run had lost stdout in the crash, and the fact-check located the crash.) The same run without the late load (lazy control), or with RTLD_NOW (Python's default, `sys.getdlopenflags()` = 2), binds everything to 10.2 and the kernel reports 71726434. Wheel with lazy plus a late global 10.1: everything stays on 10.2, because the preloaded global 10.2 comes first in the global scope.
- Judgment: no finding. Python loads extensions RTLD_NOW. The split needs RTLD_LAZY plus a second runtime made global after cumm's import, and when that happens it breaks the process through the JUMP_SLOT functions, whatever headers are chosen. A linker that gives the call its own JUMP_SLOT changes this in principle: the fact-check linked a toy .so that calls `foo` and takes `&foo`, and `-fuse-ld=lld` emitted GLOB_DAT plus a separate JUMP_SLOT, so under lazy binding even the same function could split. By default ccimport links core_cc with `g++` (build.ninja `core_cc_ld_gplusplus_core_cc`, GNU ld 2.42). It switches the linker to `$CXX` when CXX is set, though (ccimport `buildtools/writer.py:167-172`), and `CXX=amdclang++` links with ld.lld. So the guarantee holds for the default toolchain and, with any linker, under Python's RTLD_NOW.

### Checks run (evidence, not findings)

- **Forced paths, 19caa1c wheel** (`probes.py`, log `probes.log`): bound `[_rocm_sdk_core/lib/libamdhip64.so.7, libhiprtc.so.7]`, 71726434, include `_rocm_sdk_core/include`. With the runtime include hidden, `CUMM_ROCM_PATH` = the 10.2 devel root is accepted (`_rocm_sdk_devel/include`). With the 10.1 devel root it raises "hipRTC (.../_rocm_sdk_core/lib/libhiprtc.so.7) needs the HIP 7.17.26434 headers of the HIP runtime cumm uses (.../_rocm_sdk_core/lib/libamdhip64.so.7), and none were found (found only HIP 7.16.26385 in <10.1>/_rocm_sdk_devel/include). Install the ROCm runtime package of the same version in this Python environment (pip install "rocm[libraries]"), or set ROCM_PATH to a ROCm installation with HIP 7.17.26434 headers.". With no root, the same message without the parenthesis. With version -1: "can't find the HIP runtime library cumm uses, so hipRTC can't be given its HIP headers". With `_get_dladdr` returning None (the Windows path, emulated on Linux): libraries from `rocm_sdk.find_libraries`, include `_rocm_sdk_core/include`.
- **Round 4's rule unchanged:** in `get_hiprtc_hip_include` only the source of `libs`/`version` and the message wording changed. Candidates are still `<lib dir>/../include` for each bound library (now libamdhip64 first, then libhiprtc), then `CUMM_ROCM_PATH/include`, accepted only on exact `HIP_VERSION` equality, with the same raise otherwise.
- **CPU-only build** (`CUMM_ROCM=0 CUMM_DISABLE_JIT=1 pip wheel` of a 19caa1c worktree): builds; core_cc needs no HIP library; the generated `CompileInfo_get_hip_runtime_info.cc` body is `return std::make_tuple(-1, size_t(0), size_t(0));`. Imported with `CUMM_ROCM=0` and UserWarnings as errors: `CUMM_HIP_BUILD` False, `CUMM_CPU_ONLY_BUILD` True, `is_hip_build()` False, `get_hip_runtime_info()` (-1, 0, 0), `import cumm.nvrtc` OK.
- **CUDA invariance (static):** the only caller of `get_hip_runtime_info` is `_bound_hip_runtime`; its only caller is `get_hiprtc_hip_include`, whose callers are HIP-only (`create_nvrtc_code` under `CUMM_HIP_BUILD and not cpu_code`). `_HipRTCInclude` is a dependency only in the HIP branch. The non-HIP body is the same g++ TU the CPU-only build compiled. The `nvrtc/__init__.py` and README changes are a comment and a sentence. `importlib.util` is still used in `common.py` (line 297), so the removal of the maps code orphans no import. The nvcc compile check at 19caa1c on the mi355 host (section "CUDA 12.8 compile check at 19caa1c") passed: one added g++ TU, (-1, 0, 0) on CUDA, kernels, cubins and NVRTC option lists identical.
- **Lessons:** the corrected round-4 lesson (line 904) matches the measurements: dladdr on the extension's own references, handle `dlsym` wrong under an RTLD_GLOBAL preload (`rocm_sdk.preload_libraries(..., rtld_global=True)` default, `rocm_sdk/__init__.py:116-139`), exact HIP_VERSION. The comgr-cache and `cp -a` lessons are consistent with what was seen here (`rocm-sdk test` passed after a single `cp -a` of the three trees).
- **Message:** `jargon.py --port cumm` clean (after fetching the fork's `main` into this clone); `prose.py` clean on 19caa1c's body; title 63 characters, `[ROCm]` (HIP-only behavior), AI disclosure present, no Co-Authored-By or Signed-off-by, ASCII only. Each claim in it is from its own gfx1100 runs. Every two-runtime statement it makes (A, B with the handle `dlsym` naming 10.1, D; source tree first-copy-wins) is reproduced on gfx942 above.
- **gfx942 tests at 19caa1c** (editable install, `rm -rf cumm/build test/build cumm/core_cc*.so` first, empty `AMD_COMGR_CACHE_DIR`): `CUMM_HIP_ARCH_LIST=gfx942 python -m pytest -q -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py` -> 48 passed, 4 skipped (AmdWmma x4) in 139 s. Rerun with `-v -k Mfma` (test_conv, test_gemm, test_nvrtc_gemm): `test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm[f16,...-AmdMfma]` and `[bf16,...-AmdMfma]` PASSED (4 passed; the build and comgr cache were warm from the suite). Integrity: `git status --porcelain --untracked-files=no` empty, HEAD 19caa1c..

### Fact-check (independent child agent)

The child used its own scripts (`agent_space/factcheck/`: probe.py, run.sh, rtc.py, err.py; runs under `runs/<tag>/`), the same wheels, and a copy of the source tree imported with `CUMM_DISABLE_JIT=1`. It confirmed: the two-runtime table in both load orders, wheel and source, with a kernel writing `HIP_VERSION` and `HIP_VERSION_PATCH` (19caa1c right in every case, 845acc3 wrong in at least one case per order); handle `dlsym` naming 10.1 in wheel case B; the relocations and `.plt.got` stubs; round 4's rule unchanged; the error texts (845acc3's single-runtime maps order was `[libhiprtc, libamdhip64]`, so the old message named libhiprtc); the CPU-only (-1, 0, 0) and the callers. It reworded the lazy-binding crash point (corrected above) and the linker caveat (folded in above). It raised two points about records: the lesson's address-equals-call statement holds only under immediate binding or a GNU ld link, and the lesson says nothing about a hipRTC from another release. Both are corrected in the lesson. It also found the gap that is finding 1, which this review then reproduced with its own script. On gfx942 it confirmed the commit's `stddef.h` statement: 10.1's hipRTC on a one-line `#include <stddef.h>` kernel returns 6 with "'stddef.h' file not found", and 10.2 returns 0.

### Findings

1. **A hipRTC library from another ROCm release is used silently with the runtime's headers.** `cumm/common.py:522-553` (`get_hiprtc_hip_include`) checks headers against the HIP runtime's version only. 19caa1c now identifies the libhiprtc that core_cc is bound to (`_bound_hip_runtime`, `cumm/common.py:478-501`) and names it in the error, but never checks that it belongs to the same release. Yet hipRTC builds in its own `hip_runtime.h` and takes the other HIP headers from `-I`, so this is the same silent cross-release compile that 7976fba and 19caa1c exist to prevent. Reproduced on gfx942 (`two_rt.py hsa=<10.2 lib> gfile=<10.1 lib>/libhiprtc.so.7`, i.e. another package loaded ROCm 10.1's libhiprtc RTLD_GLOBAL before cumm; 10.1's libhiprtc does not need libamdhip64, log `two/rtc101-*`). For the 19caa1c wheel, LD_DEBUG shows core_cc's `hiprtcCreateProgram` and `hiprtcCompileProgram` bound to 10.1's libhiprtc and `hipMalloc`/`hipRuntimeGetVersion` to 10.2's libamdhip64. `get_hip_runtime_info` reports exactly that (71726434, 10.2 libamdhip64, 10.1 libhiprtc), and still the include is 10.2's `_rocm_sdk_core/include`: the kernel compiles and runs with no error or warning, `HIP_VERSION` 71726434. 845acc3 behaves the same (not a regression), and the fact-check reproduced it for the wheel and the source tree. Likelihood is low, but it is the same class of trigger as the previous review's finding 1. Fix: accept a header directory only when the bound libhiprtc is of the runtime's release too, e.g. require `<libhiprtc dir>/../include/hip/hip_version.h` to carry the runtime's HIP_VERSION (or the two libraries to share a directory), and otherwise raise the existing error naming both libraries. `hiprtcVersion` cannot tell them apart: both 10.1's and 10.2's libhiprtc return 9.0 here. Re-run the two-runtime matrix and this case after the fix.

Records corrected in place by this review: the round-4 cuda-to-rocm lesson "give hipRTC the HIP headers of the runtime your extension is bound to" now says when the address equals the call (immediate binding, or GNU ld), why lld under `RTLD_LAZY` differs, and that the libhiprtc must be checked to belong to the runtime's release (`hiprtcVersion` cannot tell 10.1 from 10.2). Finding 1's fix should be reflected there once it lands.

Still open for the PR body (from rounds 2 and 4): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale, and 7976fba's body needs backticks around `rocm[libraries]`, `rocm`, `rocm-sdk-core` at the squash.

### Questions for Jeff

Questions 1-3 of the 2026-12-08 review (wheel `rocm[libraries]` requirement, gfx1251, upstream dense-iterator issue) are still unruled.

1. Finding 1 needs a foreign libhiprtc loaded RTLD_GLOBAL before cumm, which no real wheel was shown to do. Fix it now, or record it as a known limitation and pass the review? Recommendation: fix it now. The check is a few lines in `get_hiprtc_hip_include`, it closes the last silent path of a rule this port has spent two rounds on, and the error text already names both libraries.

## Porter round 6 -- 2026-12-08, linux-gfx1100 (fleet job, headless)

Ordered by Jeff Daily to fix finding 1 of "Review 2026-12-08 ... porter round 5" (a `libhiprtc` from another ROCm release, loaded globally before cumm, used silently with the runtime's headers), without `hiprtcVersion`. Questions 1-3 (wheel `rocm[libraries]` dependency, gfx1251, upstream dense-iterator issue) left alone for Jeff; 7976fba's backtick prose flags left for the squash at PR preparation. moatlib accepted `set-state cumm linux-gfx1100 porting` straight from `changes-requested` (lock 2026-12-08T07:38:15Z). Host: Radeon Pro W7800 48GB (gfx1100), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=3`. Fork `moat-port` 19caa1c -> **26f86fd**, 1 commit on top (no rebase, amend or force), pushed with `git -C projects/cumm/src push origin moat-port` (the guard refused the push spelled through a shell variable; the literal path passed, fork pre-push hook ran); `advance-head cumm 26f86fd4d64b6d89cb4e5f4149af6e28c0718934` run.

Environment, reused from the round-5 job on this host by copying (never moving): the three SDK trees `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries` in ONE `cp -a` (hard links kept), then `rocm_sdk*` packages and dist-infos (10.2.0, `rocm_sdk_device_gfx1100`), pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1, lark 1.3.1 into this job's venv site-packages; the venv's inherited ROCm 10.1 links and its lark 0.12.0 moved aside to job-local directories (symlinks only for the links); the 26 ROCm console scripts copied with their shebang pointed at this venv; `ninja` replaced by a job-local wrapper passing `-j$MAX_JOBS` (16); the runtime-only venv copied to `$FLEET_VENV/rtvenv` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0, no devel); the fork clone copied (no worktree metadata in it; build trees and `__pycache__` removed before any build). Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, first try), AMD clang 24.0.0git (bdc35841c97f). `import fire` fails (no termcolor) as in earlier rounds' venvs; nothing in the build or tests imports it. The rtvenv's 19caa1c wheel was confirmed byte-identical to `git show 19caa1c:` for `common.py`, `constants.py`, `nvrtc/__init__.py` before the "before" runs. pip into the rtvenv must be spelled `$FLEET_VENV/rtvenv/bin/python -m pip` for the fleet guard to see it is this job's venv. All GPU runs under `ulimit -c 0` and `timeout`, each with its own empty job-local `AMD_COMGR_CACHE_DIR`.

### Commit

| sha | title | finding |
|---|---|---|
| 26f86fd | [ROCm] Refuse a hipRTC library from another ROCm release | 1 |

### The fix, and one deliberate difference from the order's wording

`get_hiprtc_hip_include` (cumm/common.py), after the existing version check and before the unchanged candidate loop: take the bound `libhiprtc` and `libamdhip64` from `_bound_hip_runtime()` (dladdr on the addresses core_cc reports). If the `libhiprtc` is known and is NOT in the bound `libamdhip64`'s directory (or the runtime library is unknown), `<libhiprtc dir>/../include/hip/hip_version.h` must carry the runtime's HIP_VERSION; otherwise `RuntimeError`: "hipRTC (<libhiprtc>) needs the HIP X headers of the HIP runtime cumm uses (<libamdhip64>), but it isn't from the same ROCm release: HIP Y headers are next to it, in <dir>. Load the hipRTC library of the runtime's ROCm release, or none, before importing cumm." ("no HIP headers are next to it" when there is no `hip_version.h`). The existing error is otherwise unchanged; only its two library strings are now computed once, before the new check (`hiprtc_str`, `runtime_str`). No `hiprtcVersion`. 23 lines added, 5 removed, Python only.

Difference: the order said "require that the headers next to the bound libhiprtc carry the runtime's HIP version". Applied unconditionally, that also refuses the single-installation case whose library directory has no headers next to it, which is exactly when `ROCM_PATH` is the header source: the "same-version root accepted" forced path (runtime headers hidden, `ROCM_PATH` = the 10.2 devel root) would raise, so the forced paths would not "behave as before". Two libraries in one directory come from one installation, so the header check is skipped for them (the review itself offered "or the two libraries to share a directory" as an alternative). Every two-runtime case where the libraries come from different releases is in different directories, and the review's case is caught. If Jeff wants the strict form instead, it is a one-condition change (drop `runtime is None or hiprtc.parent != runtime.parent`), at the cost of that ROCM_PATH fallback.

### Evidence (gfx1100)

Scripts in `agent_space/r6/` (job-local), adapted from round 5: `two_rt.py` gains `--gfile <lib>` (load one library `RTLD_GLOBAL` after `--hsa`), prints `get_hip_runtime_info` + dladdr, catches the include error, and compiles a probe kernel with the BOUND hipRTC (opened by the dladdr path) and the chosen include, whose `#pragma message` prints `HIP_VERSION` (the HIP headers that compile really used); `run_two.sh` adds case E and a fresh comgr cache per case, and counts `hiprtcCompileProgram` in the LD_DEBUG summary. Case E = `--hsa <10.2 lib> --gfile <10.1 lib>/libhiprtc.so.7` (10.1's libhiprtc loads 10.1's ROCr unless 10.2's `libhsa-runtime64.so.1` is loaded first). 10.2 = rtvenv `_rocm_sdk_core/lib` (HIP 7.17.26434); 10.1 = the image's `_rocm_sdk_core/lib` (HIP 7.16.26385).

Case E (the review's case), LD_DEBUG: core_cc's `hiprtcCreateProgram`/`hiprtcCompileProgram` -> 10.1 `libhiprtc`, `hipMalloc`/`hipGetDevice`/`hipRuntimeGetVersion` -> 10.2 `libamdhip64` (devel copy in the source tree). `get_hip_runtime_info` reports exactly that pair, 71726434.

| build | 19caa1c | 26f86fd |
|---|---|---|
| wheel (runtime-only venv) | include `_rocm_sdk_core/include` 7.17.26434, no error; probe kernel compiles rc 0 with 10.1's hipRTC, `HIP_VERSION=(7 * 10000000 + 17 * 100000 + 26434)` (silent mix) | RuntimeError naming 10.1 `libhiprtc`, 10.2 `libamdhip64`, "HIP 7.16.26385 headers are next to it, in <image>/_rocm_sdk_core/include" |
| source tree (19caa1c worktree vs editable 26f86fd) | include `_rocm_sdk_devel/include` 7.17.26434, no error; probe kernel rc 0, HIP_VERSION 7.17.26434 (silent mix) | the same RuntimeError (runtime = `_rocm_sdk_devel/lib/libamdhip64.so.7`) |

In both "before" runs the SIMT GEMM then fails with "'stddef.h' file not found" (10.1's hipRTC, as in round 5); the probe kernel avoids `stdlib.h` and shows the mix compiles silently. Logs: `two-before-E.log`, `two-src-before-E.log`, `two-after-wheel.log`, `two-src-after.log`.

Round-5 cases at 26f86fd (bound pair from `get_hip_runtime_info`, include, probe HIP_VERSION): wheel A 10.2/10.2 headers/7.17.26434 (GEMM compiles and loads), B 10.2/10.2/7.17.26434 (GEMM fails `stddef.h`: 10.1's comgr, as round 5), C 10.1/10.1/7.16.26385, D 10.1/10.1/7.16.26385; source A 10.2 (rtvenv copy)/10.2/7.17.26434 (GEMM OK), B, C, D 10.1/10.1/7.16.26385. Identical to round 5's "after" column for both builds; in each, both bound libraries share a directory, so the new check is skipped.

Forced paths, 26f86fd wheel in the runtime-only venv (`probes.sh`, `rt_probe_new.py`; log `probes-r6.log`): single runtime bound `[_rocm_sdk_core/lib/libamdhip64.so.7, libhiprtc.so.7]`, 7.17.26434, include `_rocm_sdk_core/include`, `-I` shim / `_rocm_sdk_core/include` / cumm include, `get_cudadevrt_path()` None; same with `ROCM_PATH=<10.1 devel>` after the "ignoring the ROCm installation" warning. Runtime headers hidden: 10.1 root -> the round-5 "none were found (found only HIP 7.16.26385 in <10.1>/_rocm_sdk_devel/include)" text verbatim; no root -> the same without the parenthesis; version unavailable -> "can't find the HIP runtime library cumm uses ..."; `ROCM_PATH` = 10.2 devel root accepted (`_rocm_sdk_devel/include`). New branches: dladdr patched out (Windows path) -> SDK libraries, `_rocm_sdk_core/include`; a `libhiprtc` in another directory with no headers -> the new error with "no HIP headers are next to it"; a `libhiprtc` in another directory whose `include/hip` is a copy of the runtime's -> accepted; runtime library unknown, `libhiprtc` next to matching headers -> accepted.

### Final measurements at 26f86fd (gfx1100)

    rm -rf cumm/build test/build cumm/core_cc*.so; CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -q -rs test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped (AmdMfma x4) in 163.55 s

(empty `AMD_COMGR_CACHE_DIR`; the working-tree diff hash at the wheel build and at the suite, a84f3343..., equals `git diff 19caa1c 26f86fd`.) Runtime-only venv, 26f86fd wheel (`CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1100 pip wheel . --no-build-isolation --no-deps`, installed with `--force-reinstall --no-deps`; its `common.py` equals the tree's), tests copied out of the tree (byte-identical to the fork's), `CUMM_HIP_ARCH_LIST` unset, empty `AMD_COMGR_CACHE_DIR`: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc` -> 12 passed, 2 skipped (AmdMfma) in 73 s; with `ROCM_PATH=<10.1 devel>`, `test_nvrtc_gemm.py` -> 9 passed, 2 skipped in 67 s. `jargon.py --port cumm` clean; `prose.py` clean on the commit message; title 56 characters, `[ROCm]` (HIP-only behavior); AI disclosure in the body; no Signed-off-by or Co-Authored-By; ASCII. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty. Not run: a CPU-only build (the change is Python inside the HIP-only `get_hiprtc_hip_include`; no generated C++ changed).

### What the review must check

- 26f86fd only (19caa1c..26f86fd), `cumm/common.py` `get_hiprtc_hip_include`.
- The same-directory exemption (see "one deliberate difference"): that skipping the header check when `libhiprtc` and `libamdhip64` share a directory cannot let a cross-release pair through in any layout cumm supports, and whether Jeff's strict wording should win over keeping the `ROCM_PATH` fallback.
- Case E fixed for the wheel and the source tree (`two_rt.py --hsa <10.2 lib> --gfile <10.1 lib>/libhiprtc.so.7`), and that the probe kernel's `HIP_VERSION` is a fair witness of the headers a compile used.
- Round-5 cases A-D unchanged; forced error texts unchanged; the new error's wording; the "no HIP headers" branch; the Windows path still not run on Windows (both libraries come from `rocm_sdk.find_libraries`, one directory, so the new check is skipped there).
- Still open for the PR body (from rounds 2 and 4): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale; 7976fba's body needs backticks around `rocm[libraries]`, `rocm`, `rocm-sdk-core` at the squash.

### CUDA-side changes in 19caa1c..26f86fd (for the nvcc check on the mi355 host)

None that a CUDA or CPU-only build executes. The only change is Python inside `get_hiprtc_hip_include` (`cumm/common.py`), whose only caller is `create_nvrtc_code` under `CUMM_HIP_BUILD and not cpu_code`. No header, C++, pybind, generated-kernel, build-file, test or README change; core_cc's generated sources are unchanged. Suggested check: core_cc nvcc command lines and objects identical to 19caa1c; generated GEMM/conv kernel text byte-identical; NVRTC option lists of the 21 cases identical; `import cumm.nvrtc`.

Scripts and logs: `agent_space/r6/` (job-local): `two_rt.py`, `run_two.sh`, `probes.sh`, `rt_probe.py`, `rt_probe_same.py`, `rt_probe_new.py`, `suite.sh`, `msg.txt`, and the logs named above.

### Open for Jeff

- Questions 1-3 of the 2026-12-08 review (wheel `rocm[libraries]` requirement, gfx1251, upstream dense-iterator issue) are still unruled.
- The same-directory exemption versus the strict wording of the order (above).

## CUDA 12.8 compile check at 26f86fd (2026-12-08, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 6. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 26f86fd4d64b with the last checked commit 19caa1cee372. Running on CUDA is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-6 review (linux-gfx942 holds the lock) was in progress while this ran; head is still 26f86fd.

**Result:** pass, no CUDA regression found. `git diff --stat 19caa1c 26f86fd` is one commit (26f86fd), `cumm/common.py | 28 +++++++++++++++++++++++-----`, all inside `get_hiprtc_hip_include` (the hipRTC-release check and its docstring). Its only caller is `create_nvrtc_code` in `cumm/nvrtc/__init__.py`, under `if CUMM_HIP_BUILD and not cpu_code`. core_cc's nvcc command lines are identical to 19caa1c's, and its objects are byte-identical or `objdump -d`-identical. The generated GEMM and convolution kernel text, the nvcc command lines and warnings, and every device code section are identical. The NVRTC option lists (and code, headers, results, error text and PTX) of the 21 runtime-compilation cases are identical to 19caa1c's in all four configurations. `import cumm.nvrtc` works on the CUDA build from the source tree and the wheel. The wheel is still `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl` (`Name: cumm-cu128`).

- Setup: everything is in `<job>/w-cumm`, where `<job>` is this fleet job's directory (its path has the same length as the 19caa1c job's). Copied with `cp -a`, not moved, from the 19caa1c job's `w-cumm` on this host: the scripts, the cccl v2.8.0 clone, and its logs, 19caa1c NVRTC outputs and wheel file list (into `w-cumm/prev`). The repository came over with `git clone --no-local`, remotes set to the fork and upstream and re-fetched (`origin/moat-port` = 26f86fd), with push URLs `DISABLED`. Two worktrees: `pv` = 19caa1c, `hd` = 26f86fd. Only the job paths in `env.sh`, the ninja wrapper and the path pattern in `rtct_compare.py` changed. Toolchain: nvcc 12.8.93, libnvrtc 12.8.93, g++ 13.3.0, Python 3.11 from `$FLEET_VENV` with `$FLEET_VENV/bin` first on PATH after only the ninja wrapper's directory, then `/usr/local/cuda/bin`; every build and import check sourced `env.sh`, so nvcc was on PATH for all of them (checked with `which nvcc`). The wrapper passes `-j$MAX_JOBS` (128, the exported value). pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2 were pip-installed into that venv (the same versions as before). Also `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm is not installed; each tree goes on `PYTHONPATH`. No operator errors this time.
- Detection, both trees: `CUMM_HIP_BUILD False`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PATH None`, `get_hip_build_kwargs()` = `{}`. No build log has `-x hip`, `--offload-arch` or amdclang.
- core_cc with nvcc (`run_core.sh`): rc 0 at both, 58 steps, one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`). The normalized command lists (116 lines) are identical pv vs hd, and the 19caa1c list is identical to the previous job's 19caa1c list after normalizing the job directory. Warnings are the same 8 lines (compared sorted; parallel order differs) and match the previous job's. The generated core_cc source is identical (`diff -r` excluding objects, dependency files, `.gch`, `.so`; `build.ninja` identical after the tree name). Objects: all 54 present in both; 23 byte-identical, the other 31 with identical `objdump -d` (they differ only by the embedded `pv`/`hd` tree path). The nvcc object differs in 4 bytes (nvcc's path hash), and its embedded sm_52 cubin is byte-identical.
- Import (with nvcc on PATH): at both, `get_compiled_cuda_version()` = (12, 8), `get_compiled_cuda_arch()` = [(8, 0)], `is_hip_build()` False, `get_compiled_hip_arch()` = [], `get_hip_runtime_info()` = (-1, 0, 0). `import cumm.nvrtc` works; `get_cudadevrt_path()` = `/usr/local/cuda/lib64/libcudadevrt.a`. `cumm.gemm.algospec.all`, `cumm.gemm.wmma.amd` and `cumm.gemm.amd_iters` import. Device queries raise RuntimeError (no driver), as expected.
- Kernel generation and nvcc (`run_kgen.sh`, `gen_kernels.py`, fresh build directories), all rc 0 with `BUILD OK`:
  - GEMM, sm_80: 253 ninja steps (243 nvcc). 9125 generated files, 656830 lines, byte-identical pv vs hd and also identical to the previous job's 19caa1c tree (read in place). Normalized command lines identical pv vs hd and to the previous job's 19caa1c list; warnings identical (1 line).
  - Convolution, sm_75 + sm_80: 73 ninja steps (67 nvcc). 1394 files, 104310 lines, byte-identical pv vs hd and to the previous job's 19caa1c tree. Command lines and warnings (67 lines, sorted) identical, also to the previous list.
- Device code (`python -I cubin_compare.py`, absolute paths), pv vs hd. GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences. Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences; the same 4 raw `.nv.*` differences as before remain before normalization (the `__FILE__` assert string in 4 sm_75 cubins). Whole-cubin bytes differ (243 GEMM, 74 conv) only through nvcc's path-hashed `_INTERNAL_<hash>_` prefix, as at 19caa1c. These counts equal the previous job's.
- NVRTC kernels (`run_nvrtc.sh`, the same 21 cases in four configurations): 0 differences pv vs hd in options, code, headers, PTX, cubin sections and lowered names. Head's `opts.json`, `headers.json`, `code.cu` and `summary.json` are also identical to the previous job's 19caa1c outputs after path normalization (21/21 in each configuration), and so are the 9 PTX files. The default option list is unchanged: `-std=c++14 -DTV_ENABLE_HARDWARE_ACC -I /usr/local/cuda/targets/x86_64-linux/include -I <tree>/include --gpu-architecture=sm_80`. Results as before: default, c++17 and cccl fail 21/21 (`FP_NAN`, `FP_NAN`, `qualified name is not allowed`); c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases on `std::min`. The test-file compile phase (`run_rtct.sh`) and pytest were not rerun: the test files and include tree are unchanged since 19caa1c and the 19caa1c results stand.
- CUDA wheel (`run_wheels.sh`, cccl v2.8.0 copied into `third_party/cccl`, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`): both build `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`, METADATA `Name: cumm-cu128`. `python setup.py --name` gives `cumm-cu128` with `CUMM_CUDA_VERSION=12.8` and `cumm` unset. The file list (968 files) is identical pv vs hd and to the previous job's 19caa1c list. The wheel's `cumm/common.py` equals the tree's. From each unpacked wheel (nvcc on PATH, no JIT rebuild), `import cumm.nvrtc` works, `get_cudadevrt_path()` is the wheel's own `cumm/lib/libcudadevrt.a`, `CUMM_HIP_BUILD` False, CUDA (12, 8), arch [(8, 0)], `is_hip_build()` False, `get_hip_runtime_info()` (-1, 0, 0). Head's wheel core_cc links `libcudart.so.12`, `libnvrtc.so.12`, `libnvrtc-builtins.so.12.8`, and no HIP library.
- Not rerun because nothing they read changed: header-alone compiles (`git diff --name-only 19caa1c 26f86fd -- include/` is empty) and the CMake check.
- Integrity: `git status --porcelain --untracked-files=no` is empty in both worktrees.

Not checked: anything running on an NVIDIA GPU (GEMM/conv results, NVRTC module load and launch, the tests' numerical checks), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, and CUDA 13. The new code path itself (`get_hiprtc_hip_include` with a hipRTC from another release) is HIP-only and is not exercised by this check.

## Review 2026-12-08 (linux-gfx942, fleet job, headless): porter round 6

Reviewer on `moat-port` 26f86fd. Scope: 19caa1c..26f86fd (one commit, 26f86fd, `cumm/common.py` only, +23/-5), reviewed with the pr-review skill. One independent child agent fact-checked every conclusion with its own scripts (see below). Nothing was validated and nothing was pushed to the fork. Verdict: **changes requested** (finding 1, the new error's wording in one branch; finding 2, 26f86fd's message). One record corrected in place: the round-4 lesson (see below).

Environment: this job's venv with the ROCm 10.2.0 pip SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`) copied in ONE `cp -a` from the round-5 review job's venv on this host, plus `rocm_sdk*` 10.2.0 (`rocm_sdk_device_gfx942`), pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1, lark 1.3.1; the venv's inherited 10.1 links (symlinks only) and its lark 0.12.0 moved aside to job-local directories; the 26 ROCm console scripts copied with their shebang pointed at this venv; ninja capped at `-j96` by a job-local wrapper. `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests). MI300X pinned by `HIP_VISIBLE_DEVICES`. ROCm 10.1 for the two-runtime runs is the image's pip SDK (`/opt/python-3.11-venv/.../_rocm_sdk_core`, HIP 7.16.26385); 10.2 is HIP 7.17.26434. Builds: the fork clone's editable install at 26f86fd (`$FLEET_VENV/bin/python -m pip install -e . --no-build-isolation --no-deps`, core_cc built by the JIT with `CUMM_HIP_ARCH_LIST=gfx942`); a 26f86fd wheel from a clean worktree (`CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel . --no-build-isolation --no-deps`), unzipped and used through `PYTHONPATH` (it carries `rocm_prebuilt.txt`, so cumm preloads the SDK runtime RTLD_GLOBAL as an installed wheel does; its `common.py` equals `git show 26f86fd:cumm/common.py`); the round-5 review's 19caa1c wheel from this host for "before" (its `common.py` equals `git show 19caa1c:`). Every GPU run under `ulimit -c 0`, `timeout`, and its own empty `AMD_COMGR_CACHE_DIR`. Scripts and logs are job-local in `agent_space/` (`two_rt.py`, `run_two.sh`, `matrix.sh` -> `matrix.log`; `probes.py`, `probes_new.py`, `probes.sh` -> `probes.log`; `rtcver.py`; `suite.sh` -> `suite.log`).

### Status of finding 1 of the previous review

Fixed for the case it named. Case E (`two_rt.py hsa=<10.2 lib> gfile=<10.1 lib>/libhiprtc.so.7`: 10.2's ROCr loaded, then 10.1's libhiprtc RTLD_GLOBAL, then `import cumm`). In all three builds below, LD_DEBUG shows core_cc's `hiprtcCreateProgram`/`hiprtcCompileProgram` bound to 10.1's libhiprtc and `hipMalloc`/`hipGetDevice`/`hipRuntimeGetVersion` bound to 10.2's libamdhip64, and `get_hip_runtime_info` reports exactly that pair at 71726434 (`matrix.log`):

| build | include / result |
|---|---|
| 19caa1c wheel | `_rocm_sdk_core/include` (10.2), no error; kernel compiles and runs, HIP_VERSION 71726434 (the silent mix) |
| 26f86fd wheel | RuntimeError: "hipRTC (<10.1>/_rocm_sdk_core/lib/libhiprtc.so.7) needs the HIP 7.17.26434 headers of the HIP runtime cumm uses (<venv>/_rocm_sdk_core/lib/libamdhip64.so.7), but it isn't from the same ROCm release: HIP 7.16.26385 headers are next to it, in <10.1>/_rocm_sdk_core/include. Load the hipRTC library of the runtime's ROCm release, or none, before importing cumm." |
| 26f86fd source tree | the same RuntimeError, runtime = `_rocm_sdk_devel/lib/libamdhip64.so.7` |

The fact-check reproduced all three with its own script.

### The same-directory exemption, and the strict form

What the exemption leaves open: a single directory holding libraries from two releases. Measured with constructed layouts (real copies, because `_bound_hip_runtime` takes the realpath; 10.2's hsa, comgr, kpack and rocprofiler-register loaded first, then both libraries of the layout RTLD_GLOBAL; `matrix.log`, cases `mixA`, `mixB`):

| layout | 26f86fd (wheel and source) | strict form (header check always) |
|---|---|---|
| mixA: 10.2 libamdhip64 + 10.1 libhiprtc in one `lib/`, `../include` = 10.2 headers | include `mixA/include`, no error; kernel compiles with 10.1's hipRTC (silent mix) | passes too (silent mix) |
| mixB: the same libraries, `../include` = 10.1 headers, ROCM_PATH = 10.2 devel | falls through to `_rocm_sdk_devel/include`, no error (silent mix) | raises |
| one 10.2 installation, no headers next to `lib/` (fact-check `samenohdr`; `probes_new.py` "same dir, no headers") | `_rocm_sdk_devel/include` through ROCM_PATH (correct) | raises (loses the ROCM_PATH fallback) |

So the strict form is not better. It closes only mixB, leaves mixA open, and refuses a correct single installation whose library directory has no headers next to it. Debian/Ubuntu multiarch packages are one real layout like that: `/usr/lib/x86_64-linux-gnu/../include` is not `/usr/include`. No installation seen in this port produces mixA or mixB (the pip SDK ships both libraries in one wheel's `lib/`), and they need a hand-assembled directory or a partial upgrade. The porter's exemption is the right trade between those two forms.

A check that needs no layout assumption exists. hipRTC predefines `HIP_VERSION_MAJOR/MINOR/PATCH` of its own release, with no header (`rtcver.py`: a header-less source with `#pragma message` prints 7.16.26385 with 10.1's libhiprtc and 7.17.26434 with 10.2's). The fact-check showed the macros come from libhiprtc, not comgr: 10.1's libhiprtc on 10.2's comgr still reports 7.16.26385. A one-off compile through the bound hipRTC can read them, and comparing them with `hipRuntimeGetVersion` decides the release directly. That closes mixA and mixB, keeps the ROCM_PATH fallback, and removes the header inference behind finding 1. It costs about 0.3 s for the first compile in a process with an empty comgr cache, and about 20 ms warm (fact-check). `HIP_VERSION` itself is not predefined, and `hiprtcVersion` is 9.0 for both releases.

### Checks run (evidence, not findings)

- **Round-5 cases A-D at 26f86fd** (`matrix.sh`, same load orders as round 5's `matrix.sh`). Wheel: A 10.2/10.2 include/71726434, B 10.2/10.2/71726434 (handle `dlsym` names 10.1, as in round 5), C 10.1/10.1/71626385 (10.2 fails to load), D 10.1/10.1/71626385. Source: A 10.2, B 10.1, C 10.1, D 10.1, each with matching include and kernel HIP_VERSION. These equal round 5's "after" column. In every case both bound libraries share a directory, so the new check is skipped. The fact-check got the same results.
- **Forced paths** (`probes.sh` -> `probes.log`): `probes.py` output on the 19caa1c wheel and on the 26f86fd wheel is byte-identical (`diff`: IDENTICAL). It covers the default include `_rocm_sdk_core/include`; runtime headers hidden with ROCM_PATH = 10.2 devel accepted; ROCM_PATH = 10.1 devel raising "... and none were found (found only HIP 7.16.26385 in <base>/_rocm_sdk_devel/include) ..."; no root raising the same text without the parenthesis; version unavailable raising "can't find the HIP runtime library cumm uses, ..."; and no dladdr (the Windows path, emulated) using the SDK libraries and `_rocm_sdk_core/include`. New branches (`probes_new.py`, wheel and source): libhiprtc elsewhere next to 10.1 headers raises the new error with "HIP 7.16.26385 headers"; elsewhere next to the runtime's headers it is accepted; runtime unknown with a libhiprtc next to runtime headers is accepted; runtime unknown with 10.1 headers raises the new error without a runtime path; libhiprtc unknown skips the check; same directory with no headers falls back to ROCM_PATH. Those texts are accurate, except the no-headers branch (finding 1). The Windows path itself was still not run on Windows.
- **CUDA invariance:** `git diff --stat 19caa1c 26f86fd` lists only `cumm/common.py`. `get_hiprtc_hip_include`'s only caller is `cumm/nvrtc/__init__.py:349`, under `if CUMM_HIP_BUILD and not cpu_code`. `_bound_hip_runtime`'s only caller is `get_hiprtc_hip_include`. No C++, generated source, build file, test or README changed, so a CUDA or CPU-only build cannot reach the change.
- **Lesson** (cuda-to-rocm, "give hipRTC the HIP headers of the runtime your extension is bound to"): its libhiprtc rule matches the code at 26f86fd. It was corrected in place by this review (see below).
- **Message:** `jargon.py --port cumm` clean (after creating the fork clone's local `main` from `origin/main`); `prose.py` clean on 26f86fd's body; title 56 characters, `[ROCm]` (HIP-only behavior), AI disclosure present, no Co-Authored-By or Signed-off-by, ASCII only. Its content is finding 2.
- **gfx942 tests at 26f86fd** (`suite.sh`; `rm -rf cumm/build test/build cumm/core_cc*.so` first, empty `AMD_COMGR_CACHE_DIR`): `CUMM_HIP_ARCH_LIST=gfx942 python -m pytest -q -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py` -> 48 passed, 4 skipped (AmdWmma x4) in 139 s. Then with a fresh comgr cache, `-v -k Mfma test/test_conv.py test/test_gemm.py test/test_nvrtc_gemm.py`: `test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdMfma]` and `[bf16,bf16,f32,f32,f32-AmdMfma]` PASSED (4 passed in 8.5 s). Integrity: `git status --porcelain --untracked-files=no` empty, HEAD 26f86fd.

### Fact-check (independent child agent)

The child used its own scripts (`agent_space/factcheck/`: fc.py, run.sh, errtext.py, rtunk.py, rtcver.py, misc.py, maps.py) and its own layouts (`factcheck/lay/`: mixA, mixB, nohdr101, nohdr102, samenohdr). It confirmed: case E for the 19caa1c wheel (silent), the 26f86fd wheel and the source tree (error); mixA and mixB silent at 26f86fd; the strict form passing mixA, refusing mixB and refusing samenohdr; the predefined macros and their cost; error texts identical between the wheels; A-D equal to round 5; CUDA invariance. It added finding 2 and the comgr point (question 2), and it reproduced finding 1 with a real same-release libhiprtc (`nohdr102`, whose header-less probe reports 7.17.26434). This review re-ran finding 2's measurement itself (`redef.py` -> `redef.log`).

### Findings

1. **The new error claims a mismatch when it found only missing headers.** `cumm/common.py:543-553`: when no `hip/hip_version.h` is next to the bound libhiprtc, the error says "but it isn't from the same ROCm release: no HIP headers are next to it". The code has not established that. The fact-check bound a 10.2 libhiprtc from a directory with no headers next to it (`factcheck/lay/nohdr102`), beside the 10.2 core libamdhip64; a header-less compile through it reports 7.17.26434, the runtime's own release. It got this error, and its advice ("Load the hipRTC library of the runtime's ROCm release") tells the user to fix something that is already right. The same text comes out when the runtime library is unknown. Fix: either say what is known ("and there are no HIP headers next to it, in <dir>, to show it is from the same ROCm release"), or replace the header inference with the predefined-macro check above, which leaves no such branch (question 1).
2. **26f86fd's message says the cross-release compile gave no warning, but it does give one.** The Test Plan says "the probe kernel compiled with no error or warning and printed `HIP_VERSION=(7 * 10000000 + 17 * 100000 + 26434)`". That probe includes `hip/hip_version.h` (`HIP_VERSION` is not predefined), and under 10.1's hipRTC with the 10.2 headers that include logs `hip_version.h:7:9: warning: 'HIP_VERSION_MINOR' macro redefined [-Wmacro-redefined]` and the same for PATCH, by default (`redef.log`, gfx942; 10.2's hipRTC with 10.2 headers logs none). The porter's notes record only "no error" and "rc 0". A kernel that includes only `hip_runtime.h` and `hip_fp16.h` gets no diagnostic (`redef.log`), so the commit's general "without a diagnostic" holds for cumm's kernels but needs that qualifier. The body also states "Two libraries in one directory come from one installation" as fact; it is the assumption the exemption rests on (mixA, mixB). Fix: "with no error" (rc 0), qualify "without a diagnostic" by the hip_version.h case, and call the one-directory rule an assumption. Make these corrections in the next commit's body, and carry them into the squashed body at PR preparation; no amend.

Records corrected in place by this review: the round-4 cuda-to-rocm lesson now says hipRTC predefines its release's `HIP_VERSION_MAJOR/MINOR/PATCH` (a header-free release check of the bound libhiprtc), that the same-directory rule assumes one installation per directory, and that a kernel including `hip_version.h` gets `-Wmacro-redefined` warnings in the program log, which callers rarely show. If question 1 is ruled yes, the porter rewrites the lesson's libhiprtc sentences to match the new check.

Still open for the PR body (from rounds 2 and 4): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale, and 7976fba's body needs backticks around `rocm[libraries]`, `rocm` and `rocm-sdk-core` at the squash.

### Questions for Jeff

Questions 1-3 of the 2026-12-08 review (wheel `rocm[libraries]` requirement, gfx1251, upstream dense-iterator issue) are still unruled. The porter's "same-directory exemption versus the strict wording" is answered above: keep the exemption, because the strict form is not better.

1. Should the next round replace the headers-next-to-libhiprtc test with the predefined-macro check? That means one header-less compile through the bound hipRTC, cached per process, comparing `HIP_VERSION_MAJOR/MINOR/PATCH` with `hipRuntimeGetVersion`. Recommendation: yes. A round is needed for finding 1 anyway, and this check makes finding 1 disappear instead of rewording it. It also closes the hand-assembled one-directory mixes (mixA, mixB) and keeps the ROCM_PATH fallback. It costs about 0.3 s once per process, cold, at the first runtime compile, which itself takes seconds.
2. Neither the current check nor the predefined-macro check sees which comgr does the compile. In round 5's wheel case B, 10.2's hipRTC ran on 10.1's comgr (globally loaded first); the SIMT GEMM then failed loudly ("'stddef.h' file not found"), but a simple kernel compiled. Address it, or record it as a known limitation? Recommendation: record it as a known limitation in notes.md and do not change code. It needs a foreign comgr made global before cumm, the headers cumm passes are already right in that case, and no check of comgr's release is exposed (it would need another probe on comgr's own version API) for a case nobody has seen outside a constructed test.

## Porter round 7 -- 2026-12-08, linux-gfx1100 (fleet job, headless)

Ordered by Jeff Daily as the last round on the hipRTC header rule: replace round 6's headers-next-to-`libhiprtc` test with the predefined-macro check the round-6 review found (its question 1, ruled yes by the order), which removes finding 1's branch; finding 2 in the new commit's message; question 2 (comgr) recorded in notes only and registered for a ruling. Questions 1-3 of the first 2026-12-08 review (wheel `rocm[libraries]` dependency, gfx1251, upstream dense-iterator issue) left alone for Jeff; 7976fba's backtick prose flags left for the squash at PR preparation. moatlib accepted `set-state cumm linux-gfx1100 porting` straight from `changes-requested` (lock 2026-12-08T08:23:20Z). Host: Radeon Pro W7800 48GB (gfx1100), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=3`. Fork `moat-port` 26f86fd -> **3d37de3**, 1 commit on top (no rebase, amend or force), pushed with `git -C projects/cumm/src push origin moat-port` as a command of its own (the guard refused it inside a compound command); `advance-head cumm 3d37de3b0e42dd36dac197f8779518721e548d1c` run.

Environment, reused from the round-6 job on this host by copying (never moving): the three SDK trees `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries` in ONE `cp -a`, then `rocm_sdk*` packages and dist-infos (10.2.0, `rocm_sdk_device_gfx1100`), pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1, lark 1.3.1 into this job's venv site-packages; the venv's inherited ROCm 10.1 links (symlinks only, from `venv-base-links`) and its lark 0.12.0 moved aside to job-local directories; the 26 ROCm console scripts copied with their shebang pointed at this venv; `ninja` replaced by a job-local wrapper passing `-j$MAX_JOBS` (32); the runtime-only venv copied to `$FLEET_VENV/rtvenv` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0, no devel); the fork clone copied, re-fetched, build trees and `__pycache__` removed before any build. Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, first try), AMD clang 24.0.0git (bdc35841c97f). Source tree: `pip install -e . --no-build-isolation --no-deps`, core_cc built by the JIT (`CUMM_HIP_ARCH_LIST=gfx1100`). Wheel: `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1100 pip wheel . --no-build-isolation --no-deps`, unzipped and used through `PYTHONPATH` with the runtime-only venv's python for the cases (its `rocm_prebuilt.txt` makes cumm preload the SDK runtime as an installed wheel does), then installed into the runtime-only venv with `$FLEET_VENV/rtvenv/bin/python -m pip install --force-reinstall --no-deps` for the tests; its `common.py` equals the tree's. "Before" = round 6's 26f86fd wheel from that job (its `common.py` equals `git show 26f86fd:`). Every GPU run under `ulimit -c 0`, `timeout`, and its own empty `AMD_COMGR_CACHE_DIR`. 10.2 = rtvenv `_rocm_sdk_core` (HIP 7.17.26434); 10.1 = the image's `_rocm_sdk_core` (HIP 7.16.26385).

### Commit

| sha | title | finding |
|---|---|---|
| 3d37de3 | [ROCm] Check hipRTC's release with its predefined HIP version | 1, 2 (review question 1) |

### The change

`cumm/common.py` only, +50/-16, Python only. New `_hiprtc_hip_version(hiprtc)` (`functools.lru_cache`): `ctypes.CDLL` on the bound `libhiprtc` path from `_bound_hip_runtime()`, `hiprtcCreateProgram` of a header-less source whose `#pragma message` stringizes `HIP_VERSION_MAJOR/MINOR/PATCH`, `hiprtcCompileProgram` with no options (hipRTC targets the current device; the probe measured the same values with `--offload-arch=gfx1100`), the program log parsed for `cumm_hiprtc_version <major> <minor> <patch>`, encoded as major*10000000 + minor*100000 + patch; `None` if creation fails or the log has no version. `get_hiprtc_hip_include`: whenever the `libhiprtc` is known, compare that with the runtime version (`hipRuntimeGetVersion` through core_cc). `None` raises "hipRTC (<lib>) didn't report its HIP version in a test compile, so cumm can't tell whether it is from the ROCm release of the HIP runtime cumm uses (<rt>)"; a mismatch raises "hipRTC (<lib>) is from HIP Y, but the HIP runtime cumm uses (<rt>) is from HIP X. hipRTC builds in its own hip_runtime.h, so it must come from the runtime's ROCm release: load that release's hipRTC library, or none, before importing cumm." The same-directory exemption and the `<libhiprtc dir>/../include` read are gone (no same-directory reasoning left in the code); the header candidate loop, the `ROCM_PATH` fallback and round 4's exact-version rule for the headers are unchanged; the unknown-runtime-version and no-headers errors are unchanged. The docstring's "compile without a diagnostic" became "without an error" (finding 2's qualifier). A first draft said "failed a test compile" for the `None` case; forced probe 4 (a source that compiles but prints no version) showed that wording was wrong, so it was changed before the commit and every run below is on the final text.

### Evidence (gfx1100)

Scripts in `agent_space/r7/` (job-local): `two_rt.py` (round 6's, plus repeatable `--pre <lib>` (local) and `--gfile <lib>` (global), the predefined version with first-call and cached-call timing, and the probe kernel's warning lines), `run_two.sh` (cases A-E, N, MA, MB; LD_DEBUG bindings of core_cc), `probes.sh` with `rt_probe.py`, `rt_probe_same.py` (round 6's, unchanged) and `rt_probe_new.py`, `cost.py`, `redef.py`, `macro_probe.py`, `maps_check.py`, `suite.sh`, `msg.txt`. Layouts in `agent_space/r7/lay/` are real copies (`_bound_hip_runtime` takes the realpath): `nohdr102/lib` = 10.2's `libhiprtc.so.7` + `libhiprtc-builtins.so.7`, no include; `mixA/lib` = 10.2's `libamdhip64.so.7` + 10.1's `libhiprtc.so.7` + builtins, `mixA/include` = 10.2's include; `mixB` = the same libraries with 10.1's include, run with `ROCM_PATH` = the 10.2 devel root. N, MA, MB load 10.2's hsa, comgr, kpack and rocprofiler-register first, then the layout's libraries `RTLD_GLOBAL`. LD_DEBUG confirmed core_cc's hipRTC and runtime references bind to exactly the pair `get_hip_runtime_info` reports in every case.

Header-less probe (`macro_probe.py`, no options): 10.2's libhiprtc prints `hipver 7 17 26434`, 10.1's `hipver 7 16 26385`, about 0.34-0.38 s each with an empty cache. The values come from libhiprtc: in MA and MB, 10.1's libhiprtc runs on 10.2's comgr and still reads 7.16.26385.

| case | bound runtime / hipRTC | 26f86fd wheel | 3d37de3 wheel | 3d37de3 source tree |
|---|---|---|---|---|
| E: 10.2 ROCr, then 10.1 libhiprtc global | 10.2 / 10.1 | error "HIP 7.16.26385 headers are next to it" | reads 7.16.26385, mismatch error | same (runtime `_rocm_sdk_devel/lib`) |
| N: 10.2 libhiprtc alone, no headers next to it | 10.2 / 10.2 (copy) | refused, "no HIP headers are next to it" (finding 1) | reads 7.17.26434; include `_rocm_sdk_core/include`; GEMM compiles and loads | include `_rocm_sdk_devel/include`; GEMM OK |
| MA: one dir, 10.2 runtime + 10.1 hipRTC, 10.2 headers | 10.2 / 10.1 | silent mix: include `mixA/include`, probe kernel rc 0 with 2 `-Wmacro-redefined` (MINOR, PATCH), GEMM compiles and loads | reads 7.16.26385, mismatch error | same |
| MB: as MA with 10.1 headers, ROCM_PATH 10.2 devel | 10.2 / 10.1 | silent mix via `_rocm_sdk_devel/include`, same warnings, GEMM OK | mismatch error | same |

Round-5 cases at 3d37de3 (bound pair, hipRTC read, include, GEMM): wheel A 10.2/10.2, 71726434, 10.2 headers, GEMM OK; B 10.2/10.2, 71726434, 10.2 headers, GEMM fails `stddef.h` (10.1's comgr; question 2); C 10.1/10.1, 71626385, 10.1 headers, GEMM fails `stddef.h`; D the same as C. Source A 10.2 (rtvenv copy), GEMM OK; B, C, D 10.1/10.1, 71626385, GEMM fails `stddef.h`. Bound pairs, includes and GEMM results equal round 6's "after" logs for both builds; in every case the hipRTC read equals the runtime version. Logs: `two-w26.log`, `two-w27.log`, `two-src.log` (`two-*-<case>.full` per case).

Forced paths (`probes.sh`, `probes-w27.log`, `probes-w26.log`, `probes-src-new.log`): the `rt_probe.py`/`rt_probe_same.py` sections (single runtime: bound `_rocm_sdk_core/lib` pair, 7.17.26434, include `_rocm_sdk_core/include`, `-I` shim / `_rocm_sdk_core/include` / cumm include, `get_cudadevrt_path()` None; `ROCM_PATH`=10.1 devel warned and ignored; the "none were found (found only HIP 7.16.26385 in ...)" and plain no-headers errors; "can't find the HIP runtime library cumm uses ..."; `ROCM_PATH`=10.2 devel accepted with runtime headers hidden) are byte-identical between the 26f86fd and 3d37de3 wheels after the wheel-directory name (`diff`: IDENTICAL). `rt_probe_new.py`, wheel and source: no dladdr (Windows path, emulated) -> SDK `_rocm_sdk_core/lib` pair, `_rocm_sdk_core/include`, check run; `libhiprtc` unknown -> no check, include as usual; runtime library unknown -> check against the version, accepted; probe source patched to print no version, to name undefined macros (`NO_HIP_VERSION_*`, the case of a hipRTC that does not predefine them), or to have a syntax error -> the "didn't report its HIP version" error; runtime version patched one lower -> the mismatch error naming both libraries, 7.17.26434 vs 7.17.26433; five calls -> `CacheInfo(hits=4, misses=1)`.

Finding 2's measurement (`redef.py`, `redef.log`; `--offload-arch=gfx1100 -I<10.2>/include`): 10.1's libhiprtc, kernel including `hip/hip_version.h` -> rc 0, warnings `'HIP_VERSION_MINOR' macro redefined [-Wmacro-redefined]` and the same for PATCH; kernel including only `hip/hip_runtime.h` + `hip/hip_fp16.h` -> rc 0, none. 10.2's libhiprtc: none for either. This matches the review's gfx942 `redef.log`.

Cost (`cost.py`, fresh process each, wheel, `_hiprtc_hip_version` timed directly): empty comgr cache 342.0, 340.5, 342.0 ms; warm cache (one priming run, then three) 24.9, 25.5, 25.2 ms; cached call 1.5-3.3 us; `get_hiprtc_hip_include` after the cached probe 0.47-0.55 ms. In the case runs, first calls were 330-345 ms with empty caches.

### Final measurements at 3d37de3 (gfx1100)

    rm -rf cumm/build test/build cumm/core_cc*.so; CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -q -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped (AmdMfma x4) in 152.40 s

(empty `AMD_COMGR_CACHE_DIR`; the working-tree diff hash at the wheel build and at the suite, 591747e1..., equals `git diff 26f86fd 3d37de3`.) Runtime-only venv, 3d37de3 wheel installed, tests copied out of the tree, `CUMM_HIP_ARCH_LIST` and `ROCM_PATH` unset, empty `AMD_COMGR_CACHE_DIR`: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc` -> 12 passed, 2 skipped (AmdMfma) in 73.39 s; with `ROCM_PATH=<10.1 devel>` and a fresh cache, `test_nvrtc_gemm.py` -> 9 passed, 2 skipped in 67.58 s. `jargon.py --port cumm` clean; `prose.py` clean on the commit message; title 61 characters, `[ROCm]` (HIP-only behavior); AI disclosure in the body; no Signed-off-by or Co-Authored-By; ASCII. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at 3d37de3. Not run: a CPU-only build (the change is Python inside the HIP-only `get_hiprtc_hip_include`; no generated C++ changed), and the Windows path on Windows.

### Known limitation: neither check sees which comgr compiles (review question 2)

Recorded here only, no code change, pending Jeff's ruling; registered as `cumm-hiprtc-comgr-release-unchecked` (`deferred.py add other --project cumm`). Neither the predefined-macro check nor the header rule before it can tell which `libamd_comgr` does the compile, because the macros come from libhiprtc (MA/MB above: 10.1's libhiprtc on 10.2's comgr reads 7.16.26385). In wheel case B (10.2's ROCr, then 10.1's libamdhip64 and libhiprtc, then 10.2's), cumm is bound to 10.2's runtime and hipRTC and gets the right 10.2 headers, but 10.1's comgr, loaded first, does the compile; the SIMT GEMM fails loudly ("'stddef.h' file not found") and a simple kernel compiles. Checking comgr's release would need another probe on comgr's own version API, for a case that needs a foreign comgr loaded before cumm. The reviewer recommended recording it as a known limitation.

### What the review must check

- 3d37de3 only (26f86fd..3d37de3), `cumm/common.py`: `_HIPRTC_VERSION_SRC`, `_hiprtc_hip_version`, `get_hiprtc_hip_include`.
- That the predefined-macro check is a fair release test (the values come from libhiprtc, not comgr or headers) and that calling it with no compile options is right everywhere cumm runs hipRTC (hipRTC targets the current device; cumm's own compiles pass `--offload-arch` of the device).
- Finding 1's branch is gone: case N passes for the wheel and the source tree; E, MA and MB raise the mismatch error; the error texts (mismatch, and "didn't report its HIP version") say only what was established.
- The `lru_cache` on the library path: one probe per process per library (5 calls -> 1 miss); `ctypes.CDLL` on the realpath of an already-loaded library maps no second copy (`maps_check.py`, case E load order with the wheel: the set of mapped `libhiprtc`/`libamd_comgr` files is the same before and after the probe, and the probe reads 10.1's 7.16.26385 through the bound 10.1 `libhiprtc`; `maps_check.log`). The same log shows only 10.1's `libamd_comgr` mapped in case E, which is the comgr limitation below.
- Round-5 cases A-D unchanged, forced texts byte-identical to 26f86fd, the Windows path still emulated only.
- Finding 2 in 3d37de3's message: what was measured (`-Wmacro-redefined` from the probe that includes `hip_version.h`; none for `hip_runtime.h` + `hip_fp16.h`), "with no error" instead of "no warning", and the one-directory rule called an assumption.
- The lesson ("give hipRTC the HIP headers of the runtime your extension is bound to"): its libhiprtc sentences were rewritten to the implemented check and the comgr limitation.
- Still open for the PR body (from rounds 2 and 4): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale; 7976fba's body needs backticks around `rocm[libraries]`, `rocm`, `rocm-sdk-core` at the squash; 26f86fd's and 3d37de3's bodies are superseded by the final rule and should be merged into one account at the squash.

### CUDA-side changes in 26f86fd..3d37de3 (for the nvcc check on the mi355 host)

None that a CUDA or CPU-only build executes. The only change is Python in `cumm/common.py`: the new module-level `_HIPRTC_VERSION_SRC` bytes constant and `_hiprtc_hip_version` function (defined at import, called only from `get_hiprtc_hip_include`), `import functools`, and `get_hiprtc_hip_include` itself, whose only caller is `create_nvrtc_code` under `CUMM_HIP_BUILD and not cpu_code`. No header, C++, pybind, generated-kernel, build-file, test or README change; core_cc's generated sources are unchanged. Suggested check: `import cumm.common` and `import cumm.nvrtc` on the CUDA build (the new import and definitions run there); core_cc nvcc command lines and objects identical to 26f86fd; generated GEMM/conv kernel text byte-identical; NVRTC option lists of the 21 cases identical.

### Open for Jeff

- `cumm-hiprtc-comgr-release-unchecked` (above): defer as a known limitation, or add a comgr check.
- Questions 1-3 of the first 2026-12-08 review (wheel `rocm[libraries]` requirement, gfx1251, upstream dense-iterator issue) are still unruled.

## Review 2026-12-08 (linux-gfx942, fleet job, headless): porter round 7

Reviewer on `moat-port` 3d37de3. Scope: 26f86fd..3d37de3 only (one commit, `cumm/common.py`, +50/-16), reviewed with the pr-review skill. One independent child agent fact-checked every conclusion with its own scripts and layouts (`agent_space/factcheck/`, job-local). Nothing was validated and nothing was pushed to the fork. Verdict: **review-passed**, no findings. One record corrected in place: the round-4 cuda-to-rocm lesson (see below).

Environment: this job's venv with the ROCm 10.2.0 pip SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`) copied in ONE `cp -a` from the round-6 review job's venv on this host, plus `rocm_sdk*` 10.2.0 (`rocm_sdk_device_gfx942`), pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1, lark 1.3.1; the venv's lark 0.12.0 moved aside to a job-local directory; the 26 ROCm console scripts copied with their shebang pointed at this venv; ninja capped at `-j96` by a job-local wrapper. `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests). MI300X pinned by `HIP_VISIBLE_DEVICES`. ROCm 10.1 = the image's pip SDK (HIP 7.16.26385); 10.2 = HIP 7.17.26434. Builds: the fork clone's editable install at 3d37de3 (core_cc built by the JIT, `CUMM_HIP_ARCH_LIST=gfx942`); a 3d37de3 wheel from a clean worktree (`CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel . --no-build-isolation --no-deps`), unzipped and used through `PYTHONPATH` (carries `rocm_prebuilt.txt`; its `common.py` equals `git show 3d37de3:`); "before" = the round-6 review's 26f86fd wheel (its `common.py` equals `git show 26f86fd:`). Every GPU run under `ulimit -c 0`, `timeout`, its own empty `AMD_COMGR_CACHE_DIR`. Layouts are real copies: `lay/nohdr102/lib` (10.2 libhiprtc + builtins, no include), `lay/mixA/lib` (10.2 libamdhip64 + 10.1 libhiprtc + builtins, include = 10.2), `lay/mixB` (same libraries, include = 10.1, run with ROCM_PATH = 10.2 devel). Scripts and logs job-local in `agent_space/` (`two_rt.py`, `run_two.sh`, `matrix.sh` -> `matrix.log`, `bcd.sh` -> `bcd.log`, `probes.py`/`probes27.py`/`probes.sh` -> `probes-u2{6,7}.log`, `probes27.log`, `extra.py` -> `extra.log`, `nogpu.py` -> `nogpu.log`, `suite.sh` -> `suite.log`). The SIMT GEMM below is `test_nvrtc_gemm._run_rtc_gemm` (f32, 64x64x8 / 32x32x8, 133x70x96, all three NVRTC modes, compared with numpy).

### Cases reproduced (wheel and source tree)

| case | bound runtime / hipRTC | 26f86fd wheel | 3d37de3 wheel | 3d37de3 source tree |
|---|---|---|---|---|
| E: 10.2 ROCr, then 10.1 libhiprtc global | 10.2 / 10.1 | error "HIP 7.16.26385 headers are next to it" | reads 7.16.26385, raises "hipRTC (<10.1>/lib/libhiprtc.so.7) is from HIP 7.16.26385, but the HIP runtime cumm uses (<10.2>/lib/libamdhip64.so.7) is from HIP 7.17.26434. ..." | same, runtime `_rocm_sdk_devel/lib` |
| N: 10.2 libhiprtc alone, no headers next to it | 10.2 / 10.2 copy | refused, "no HIP headers are next to it" | reads 7.17.26434, include `_rocm_sdk_core/include`, probe kernel no diagnostics, SIMT GEMM compiles, loads, matches numpy | include `_rocm_sdk_devel/include`, GEMM OK |
| MA: one dir, 10.2 runtime + 10.1 hipRTC, 10.2 headers | 10.2 / 10.1 | silent: include `mixA/include`, probe kernel rc 0 with `-Wmacro-redefined` (MINOR, PATCH), GEMM OK with 10.1's hipRTC | mismatch error naming the mixA paths | same |
| MB: as MA with 10.1 headers, ROCM_PATH 10.2 devel | 10.2 / 10.1 | silent via `_rocm_sdk_devel/include`, same warnings, GEMM OK | mismatch error | same |

LD_DEBUG bindings of core_cc (`hiprtcCreateProgram`, `hiprtcCompileProgram`, `hipRuntimeGetVersion`, `hipMalloc`, `hipGetDevice`) equal the pair `get_hip_runtime_info` reports in every case, so each message names the right libraries. Round-5 cases and the single runtime (`bcd.log`, include / GEMM): wheel A 10.2 headers, GEMM OK; B 10.2/10.2 headers, GEMM `'stddef.h' file not found` (10.1's comgr; the comgr limitation); C, D 10.1/10.1 headers, GEMM `stddef.h`; single 10.2, GEMM OK. The 26f86fd and 3d37de3 wheels give identical includes and GEMM results in all five; in each the hipRTC read equals the runtime version. Source tree: A 10.2, B, C, D 10.1 (GEMM `stddef.h`), single `_rocm_sdk_devel/include`, GEMM OK. These match porter round 7's figures.

### Checks run (evidence, not findings)

- **Probe compile:** the header-less `#pragma message` source reads 7.17.26434 through 10.2's libhiprtc and 7.16.26385 through 10.1's; in MA/MB only 10.2's comgr is mapped and 10.1's libhiprtc still reads 7.16.26385, so the values come from libhiprtc. Five calls -> `CacheInfo(hits=4, misses=1)`. `ctypes.CDLL` on the realpath maps no second libhiprtc or comgr (`/proc/self/maps` set identical before and after; glibc dedups by file identity). ctypes calls without argtypes are correct (int returns, handle by value, bytes, NULL), log buffer is size+1, destroy is in `finally`, the encoding matches `hipRuntimeGetVersion`. A compile error before or after the pragma does not stop the version being read (rc 6, log still carries it); the result is deliberately ignored. The porter's "patched to fail to compile -> didn't report" holds only for a patch that breaks the pragma itself; worth one accurate phrase in the squashed body, not a finding.
- **Cost** (fresh processes, wheel): empty comgr cache 289.7, 289.1, 290.3 ms (fact-check 291.6-294.1); warm 22.8, 23.5, 22.8 ms (fact-check 23.2-23.4); cached call 2.3-3.5 us; `get_hiprtc_hip_include` after the cached probe 0.41-0.45 ms. Consistent with the porter's gfx1100 340 ms / 25 ms.
- **Error texts:** the old forced paths (`probes.py`: default include; ROCM_PATH 10.2 devel with runtime headers hidden accepted; ROCM_PATH 10.1 devel "none were found (found only HIP 7.16.26385 in ...)"; no root; "can't find the HIP runtime library cumm uses ..."; no dladdr) are byte-identical between the wheels (`diff`: IDENTICAL; fact-check the same). New branches (`probes27.py`, wheel and source): probe printing nothing or naming undefined macros -> "didn't report its HIP version in a test compile, so cumm can't tell whether it is from the ROCm release of the HIP runtime cumm uses (<rt>)", which says only that; runtime version one lower -> mismatch naming both libraries, 7.17.26434 vs 7.17.26433; runtime library unknown -> check against the version, no runtime path in the text (accurate); libhiprtc unknown -> no check. The Windows path was still emulated only.
- **No visible GPU:** with `HIP_VISIBLE_DEVICES=-1` a direct `get_hiprtc_hip_include()` raises "didn't report" on 3d37de3 (26f86fd returned an include), but `create_nvrtc_code` calls `_get_hip_device_arch()` (`cumm/nvrtc/__init__.py:311`, "no ROCm-capable device") before the include at :349 in both versions (`nogpu.log`), so no cumm compile reaches the probe without a device.
- **Commit message:** finding 2 of the round-6 review is addressed. Fact-check on gfx942: 10.1's hipRTC with 10.2 headers and a kernel including `hip_version.h` -> rc 0, `-Wmacro-redefined` for MINOR and PATCH; `hip_runtime.h` + `hip_fp16.h` -> none; 10.2's hipRTC with 10.2 headers -> none for both. "with no error" replaces "no warning", the one-directory rule is called an assumption. `jargon.py --port cumm` clean; `prose.py` clean; title 61 characters, `[ROCm]` (HIP-only behavior); AI disclosure present; no Co-Authored-By or Signed-off-by; ASCII only.
- **CUDA invariance:** `git diff --stat 26f86fd 3d37de3` lists only `cumm/common.py`; `_hiprtc_hip_version`'s only caller is `get_hiprtc_hip_include`, whose only caller is `cumm/nvrtc/__init__.py:349` under `CUMM_HIP_BUILD and not cpu_code`; import adds only `import functools`, a bytes constant and a function definition. A CUDA or CPU-only build cannot reach the change.
- **Comgr limitation:** recorded in "Porter round 7" (Known limitation) and registered as `cumm-hiprtc-comgr-release-unchecked` (open, unruled); 3d37de3 has no comgr code.
- **gfx942 tests at 3d37de3** (`suite.sh`; `rm -rf cumm/build test/build cumm/core_cc*.so` first, empty comgr cache): `CUMM_HIP_ARCH_LIST=gfx942 python -m pytest -q -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py` -> 48 passed, 4 skipped (AmdWmma x4) in 139.71 s. Fresh cache, `-v -k Mfma test/test_conv.py test/test_gemm.py test/test_nvrtc_gemm.py`: `test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdMfma]` and `[bf16,bf16,f32,f32,f32-AmdMfma]` PASSED (4 passed in 8.91 s). Integrity: `git status --porcelain --untracked-files=no` empty, HEAD 3d37de3.

### Known limitations added by this review (no code change)

- **A warning-suppressing hipRTC option hides the probe's output.** With `HIPRTC_COMPILE_OPTIONS_APPEND=-w` (or `-Wno-#pragma-messages`) in the environment, the `#pragma message` is suppressed, so every cumm runtime compile fails with "didn't report its HIP version" where 26f86fd worked (`extra.log`; fact-check `envw-u2{6,7}.log`). `-Werror` does not affect it. It needs that variable set. If it is ever wanted, the fix is measured: `#pragma GCC error("cumm_hiprtc_version " ...)` or `static_assert(false, "cumm_hiprtc_version " ...)` with the same stringized macros survive `-w` and log 7.17.26434 / 7.16.26385 on the two releases (plain `#error` does not expand macros); the compile result is already ignored (fact-check `probe-variants*.log`).
- `lru_cache` also caches a `None` result, so a failed first probe stays failed for the process; unreachable through cumm's own path (the device-arch query fails first).

Records corrected in place by this review: the round-4 cuda-to-rocm lesson's opening said hipRTC compiles against another release's headers "without a diagnostic"; the fact-check measured `-Wmacro-redefined` in both directions (10.2's hipRTC with 10.1's headers too), so it now says "without an error", matching the docstring. Its include sentence now says the bound runtime's `<lib dir>/../include` is also accepted only at the runtime's version, as the code does. The rest of the lesson matches the code at 3d37de3.

Still open for the PR body (from rounds 2, 4 and 7): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale; 7976fba's body needs backticks around `rocm[libraries]`, `rocm`, `rocm-sdk-core`; 26f86fd's and 3d37de3's bodies are superseded by the final rule and merge into one account at the squash.

### Questions for Jeff

Questions 1-3 of the first 2026-12-08 review (wheel `rocm[libraries]` requirement, gfx1251, upstream dense-iterator issue) are still unruled.

1. `cumm-hiprtc-comgr-release-unchecked`: defer as a known limitation, or add a comgr version check? Recommendation: defer (`deferred.py decide cumm-hiprtc-comgr-release-unchecked --choice defer`). It needs a foreign comgr loaded before cumm, cumm's headers are right in that case, and the failure is loud (`stddef.h`), not a silent mix.
2. The `HIPRTC_COMPILE_OPTIONS_APPEND=-w` limitation: change the probe to `#pragma GCC error(...)`, or leave it recorded? Recommendation: leave it recorded, no new round. It needs a user to suppress all hipRTC warnings through that variable, the error it raises names the probe, and the one-line change is measured and documented above if a report ever comes in.

## CUDA 12.8 compile check at 3d37de3 (2026-12-08, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 7. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 3d37de3b0e42 with the last checked commit 26f86fd4d64b. Running on CUDA is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-7 review passed (bc2f3860) while this ran; head is still 3d37de3.

**Result:** pass, no CUDA regression found. `git diff --stat 26f86fd 3d37de3` is one commit (3d37de3), `cumm/common.py | 66 ++++++++++++++++++++++++++++++++++++++++++++--------------` (50 insertions, 16 deletions): `import functools`, the module-level `_HIPRTC_VERSION_SRC` bytes constant and `@functools.lru_cache` function `_hiprtc_hip_version`, and the body and docstring of `get_hiprtc_hip_include`. `_hiprtc_hip_version` is called only from `get_hiprtc_hip_include`, whose only caller is `create_nvrtc_code` in `cumm/nvrtc/__init__.py` under `if CUMM_HIP_BUILD and not cpu_code`. core_cc's nvcc command lines are identical to 26f86fd's, and its objects are byte-identical or `objdump -d`-identical. The generated GEMM and convolution kernel text, the nvcc command lines and warnings, and every device code section are identical. The NVRTC option lists (and code, headers, results, error text and PTX) of the 21 runtime-compilation cases are identical to 26f86fd's in all four configurations. `import cumm.common` and `import cumm.nvrtc` work on the CUDA build from the source tree and the wheel, and the new definitions are created but never called (`_hiprtc_hip_version.cache_info()` 0 hits, 0 misses after all imports). The wheel is still `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl` (`Name: cumm-cu128`).

- Setup: everything is in `<job>/w-cumm`, where `<job>` is this fleet job's directory (its path has the same length as the 26f86fd job's). Copied with `cp -a`, not moved, from the 26f86fd job's `w-cumm` on this host: the scripts, the cccl v2.8.0 clone, and its logs, 26f86fd NVRTC outputs and wheel file list (into `w-cumm/prev`). The repository came over with `git clone --no-local`, remotes set to the fork and upstream and re-fetched (`origin/moat-port` = 3d37de3), with push URLs `DISABLED`. Two worktrees: `pv` = 26f86fd, `hd` = 3d37de3. Only the job paths in `env.sh`, the ninja wrapper and the path pattern in `rtct_compare.py` changed; new this round are `import_nvrtc_check.py` (the import check below) and `kgen_compare.sh`. Toolchain: nvcc 12.8.93, libnvrtc 12.8.93, Python 3.11 from `$FLEET_VENV` with `$FLEET_VENV/bin` first on PATH after only the ninja wrapper's directory, then `/usr/local/cuda/bin`; every build and import check sourced `env.sh`, so nvcc was on PATH for all of them (each import log prints `which nvcc` = `/usr/local/cuda/bin/nvcc`). The wrapper passes `-j$MAX_JOBS` (128, the exported value). pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2 were pip-installed into that venv (the same versions as before). Also `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm is not installed; each tree goes on `PYTHONPATH`.
- Detection, both trees: `CUMM_HIP_BUILD False`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PATH None`, `get_hip_build_kwargs()` = `{}`. No build log has `-x hip`, `--offload-arch` or amdclang.
- core_cc with nvcc (`run_core.sh`): rc 0 at both, 58 steps, one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`). The normalized command lists (116 lines) are identical pv vs hd, and this job's 26f86fd list is identical to the previous job's 26f86fd list after normalizing the job directory. Warnings are the same 8 lines after the tree name and match the previous job's. The generated core_cc source is identical (`diff -r` excluding objects, dependency files, `.gch`, `.so`, ninja files; `build.ninja` identical after the tree name). Objects: all 54 present in both; 23 byte-identical, the other 31 with identical `objdump -d`. The nvcc object differs in 3 bytes (nvcc's path hash), and its embedded sm_52 cubin is byte-identical.
- Import (`import_nvrtc_check.py` and `import_check.py`, nvcc on PATH, run after the kernel builds finished): at both, `get_compiled_cuda_version()` = (12, 8), `get_compiled_cuda_arch()` = [(8, 0)], `is_hip_build()` False, `get_compiled_hip_arch()` = [], `get_hip_runtime_info()` = (-1, 0, 0). `import cumm.common` works; at 3d37de3 `functools` is bound in the module, `_HIPRTC_VERSION_SRC` holds the expected 3-line probe source, and `_hiprtc_hip_version` is an `lru_cache` wrapper with `CacheInfo(hits=0, misses=0)` before and after importing `cumm.nvrtc`, `cumm.gemm.algospec.all`, `cumm.gemm.wmma.amd` and `cumm.gemm.amd_iters` (all import). `import cumm.nvrtc` works; `get_cudadevrt_path()` = `/usr/local/cuda/lib64/libcudadevrt.a`. The pv and hd logs differ only in those three new-definition lines and the tree path. Device queries raise RuntimeError (no driver), as expected. A first import run overlapped the background kernel generation and rebuilt the in-tree JIT core_cc's four arch-dependent `CompileInfo` files for `CUMM_CUDA_ARCH_LIST=8.0` (the conv build had just built them for 7.5;8.0); that is the existing arch-list rebuild, the same at 26f86fd, and the logs quoted here are from the clean rerun.
- Kernel generation and nvcc (`run_kgen.sh`, `gen_kernels.py`, fresh build directories), all rc 0 with `BUILD OK`:
  - GEMM, sm_80: 253 kernel ninja steps (243 nvcc). 9125 generated files, 656830 lines (`src` and `include`), byte-identical pv vs hd and also identical to the previous job's 26f86fd tree (read in place). Normalized command lines identical pv vs hd and to the previous job's 26f86fd list; warnings identical (1 line). The 5 JIT core_cc lines in the log (above) are left out of the comparison; hd's build had none because the overlapping import had already rebuilt it.
  - Convolution, sm_75 + sm_80: 73 kernel ninja steps (67 nvcc). 1394 files, 104310 lines, byte-identical pv vs hd and to the previous job's 26f86fd tree. Command lines and warnings (67 lines, sorted) identical, also to the previous lists.
- Device code (`python -I cubin_compare.py`), pv vs hd. GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences. Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences; the same 4 raw `.nv.*` differences as before remain before normalization (the `__FILE__` assert string in 4 sm_75 cubins). Whole-cubin bytes differ (243 GEMM, 74 conv) only through nvcc's path-hashed `_INTERNAL_<hash>_` prefix, as at 26f86fd. These counts equal the previous job's.
- NVRTC kernels (`run_nvrtc.sh` limited to pv and hd, the same 21 cases in four configurations): 0 differences pv vs hd in options, code, headers, PTX, cubin sections and lowered names. Head's `opts.json`, `headers.json`, `code.cu` and `summary.json` files are also identical to the previous job's 26f86fd outputs after path normalization (64/64, 64/64, 64/64 and 82/82 files per configuration), and so are the 9 PTX files. The default option list is unchanged: `-std=c++14 -DTV_ENABLE_HARDWARE_ACC -I /usr/local/cuda/targets/x86_64-linux/include -I <tree>/include --gpu-architecture=sm_80`. Results as before: default, c++17 and cccl fail 21/21 (`FP_NAN`, `FP_NAN`, `qualified name is not allowed`); c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases on `std::min`. The test-file compile phase (`run_rtct.sh`) and pytest were not rerun: the test files and include tree are unchanged since 26f86fd.
- CUDA wheel (`run_wheels.sh`, cccl v2.8.0 copied into `third_party/cccl`, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`): both build `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`, METADATA `Name: cumm-cu128`. `python setup.py --name` gives `cumm-cu128` with `CUMM_CUDA_VERSION=12.8` and `cumm` unset. The file list (968 files) is identical pv vs hd and to the previous job's 26f86fd list. The wheel's `cumm/common.py` equals the tree's. From each unpacked wheel (nvcc on PATH, no JIT rebuild), `import cumm.common` and `import cumm.nvrtc` work with the same output as the source tree, `get_cudadevrt_path()` is the wheel's own `cumm/lib/libcudadevrt.a`, CUDA (12, 8), arch [(8, 0)], `is_hip_build()` False, `get_hip_runtime_info()` (-1, 0, 0), `_hiprtc_hip_version` never called. Head's wheel core_cc links `libcudart.so.12`, `libnvrtc.so.12`, `libnvrtc-builtins.so.12.8`, and no HIP library.
- Not rerun because nothing they read changed: header-alone compiles and the CMake check (`git diff --name-only 26f86fd 3d37de3 -- include/ setup.py CMakeLists.txt cmake test` is empty).
- Integrity: `git status --porcelain --untracked-files=no` is empty in both worktrees.

Not checked: anything running on an NVIDIA GPU (GEMM/conv results, NVRTC module load and launch, the tests' numerical checks), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, and CUDA 13. The new code path itself (`_hiprtc_hip_version` and the hipRTC release check) is HIP-only and is not exercised by this check.

## Validation 2026-12-08 (linux-gfx942, fleet job, headless)

Validator on an MI300X (gfx942, wave64; device reports `gfx942:sramecc+:xnack-`), GPU pinned by the dispatcher with `HIP_VISIBLE_DEVICES=4`. Fork `moat-port` at **3d37de3** (`projects/cumm/src` cloned fresh, HEAD 3d37de3b0e42, `protect-fork cumm` run). Nothing pushed to the fork. Result: **pass**, `completed` at 3d37de3. All GPU runs under `ulimit -c 0` and `timeout`.

Environment: the ROCm 10.2.0 pip SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`), `rocm_sdk*` packages, the `rocm`/`rocm_sdk_*`/`rocm_sdk_device_gfx942` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2 copied into this job's venv in ONE `cp -a` from the round-7 review job's venv on this host (copied, not moved); the venv's inherited ROCm 10.1 symlinks moved aside to a job-local directory (symlinks only) and its lark 0.12.0 moved aside; the 26 ROCm console scripts copied with their shebang pointed at this venv; jsonschema pip-installed into the job venv for MOAT's tools; ninja through a job-local wrapper passing `-j$MAX_JOBS` (192). Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk test` OK (27 tests in 20.1 s). No `/opt/rocm` on the host; `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_ROCM`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH` unset. Python 3.11.17, pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0, g++ 13.3.0, amdgpu 6.16.13.

Compiler the builds invoke (read from the generated `build.ninja` of core_cc, of the test modules and of the wheel build): `<root>/lib/llvm/bin/amdclang++` for `.cu`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", with `--offload-arch=gfx942`; system g++ for `.cc`. The editable core_cc links `libamdhip64.so.7` and `libhiprtc.so.7` with RUNPATH `<venv>/.../_rocm_sdk_devel/lib`.

Full suite, editable install (`pip install --no-build-isolation --no-deps -e .`), clean `test/build`, empty job-local `AMD_COMGR_CACHE_DIR`:

    rm -rf cumm/build test/build cumm/core_cc*.so
    CUMM_HIP_ARCH_LIST=gfx942 timeout 3600 python -m pytest -q -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped in 140.30 s

Skips, all `device has no AmdWmma` (WMMA is RDNA-only; gfx942 has MFMA): `test_conv.py:377` `test_matrix_instruction_conv[AmdWmma]`, `test_gemm.py:261` `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_gemm.py:136` `test_nvrtc_matrix_instruction_gemm[...-AmdWmma]` x2 (f16 and bf16). No other skips, no failures. AmdMfma confirmed by name with a fresh comgr cache (`-v -k Mfma test/test_conv.py test/test_gemm.py test/test_nvrtc_gemm.py`): `test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdMfma]` and `[bf16,bf16,f32,f32,f32-AmdMfma]` PASSED (4 passed in 8.73 s). Same counts as the round-7 review's gfx942 run (48/4 in 139.71 s).

Wheel, from a clean worktree of 3d37de3: `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 python -m pip wheel . --no-build-isolation --no-deps` (21 s) -> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1721671 bytes, sha256 77c6d9be64e1987d138c1970747c775a45660fbe740a2ead8ef04baf4e72e199, 253 files). METADATA `Name: cumm-rocm102`; `cumm/rocm_prebuilt.txt` = `gfx942` / `10.2`, matching `include/rocm-core/rocm_version.h` of the root the build used (10.2.0); core_cc needs `libamdhip64.so.7`, `libhiprtc.so.7` and has no RUNPATH. Stamp follows the root: in the same tree `python setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 devel root>` it gives `cumm-rocm101`.

Runtime-only install: fresh venv `$FLEET_VENV/rtvenv` (job-local; created with `python -m venv`), `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries]==10.2.*"` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 only (no devel; `rocm-sdk path --root` fails "rocm[devel] ... not installed"), then the wheel and pytest from PyPI (pccm 0.4.16, ccimport 0.4.4, pybind11 3.1.0, numpy 2.4.6). Tests copied out of the tree, run from the copy under `env -i` (PATH = that venv's bin, /usr/bin, /bin), `CUMM_HIP_ARCH_LIST` and `ROCM_PATH` unset, new empty `AMD_COMGR_CACHE_DIR` (3.6 MB of `llvmcache-*` objects after the run, so the compiles were real): `cumm.__file__` is the venv's site-packages, `CUMM_ROCM_PATH` None, prebuilt archs `['gfx942']`, ROCm (10, 2), `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`.

    timeout 1800 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc
    12 passed, 2 skipped in 70.49 s

Passed: `test_nvrtc_gemm` x6 (f32 and f16 in 3 transposes), `test_nvrtc_matrix_instruction_gemm` AmdMfma f16 and bf16, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`. Skipped: the two AmdWmma cases (`device has no AmdWmma`).

Pre-completion checks: `jargon.py --port cumm` clean (after creating the clone's local `main` from `origin/main`; the fresh `-b moat-port` clone had none and jargon could not resolve `main..moat-port`). README documents the ROCm build ("Build for AMD GPUs (ROCm)") where the CUDA build is documented. CUDA gate not rerun: "CUDA 12.8 compile check at 3d37de3" above already records it at this head. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3d37de3.
## Validation 2026-12-08 (linux-gfx1100, fleet job, headless)

Validator on a Radeon Pro W7800 48GB (gfx1100, wave32 gate), GPU pinned by the dispatcher with `HIP_VISIBLE_DEVICES=3`; the other GPUs were idle at the start. Fork `moat-port` at **3d37de3** (`review-passed`, no upstream PR), cloned fresh into `projects/cumm/src`, `protect-fork cumm` run. Nothing was pushed to the fork. Every GPU run under `ulimit -c 0` and `timeout`. Result: **completed at 3d37de3**.

Environment: this job's venv (`$FLEET_VENV`, Python 3.11, `$FLEET_VENV/bin` first on PATH). The ROCm 10.2.0 pip SDK was copied, not moved, from the round-7 porter job on this host in one `cp -a` (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*` with `rocm_sdk_device_gfx1100-10.2.0` and the dist-infos; i.e. `rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-gfx1100` from `https://stable.repo.amd.com/rocm/whl-next/`), together with pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, fire 0.7.1 and lark 1.3.1; the venv's lark 0.12.0 and its inherited ROCm 10.1 links (symlinks only) were moved aside to job-local directories; the 26 ROCm console scripts were copied with their shebang pointed at this venv; `ninja` is a job-local wrapper passing `-j$MAX_JOBS` (32, the exported value). pybind11 3.0.1 and g++ (host `.cc`) from the venv/system. `rocm-sdk version` 10.2.0; `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (its `include/rocm-core/rocm_version.h` says 10.2.0); `rocm-sdk test` OK (27 tests, run once). Compiler the builds invoke for `.cu`: `<root>/lib/llvm/bin/amdclang++` (the only HIP compiler in the generated `build.ninja` of the editable and the wheel build; the `compiler__hip = hipcc` slot is defined by ccimport but no rule uses it), "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx1100`.

Build: `CUMM_HIP_ARCH_LIST=gfx1100 python -m pip install --no-build-isolation --no-deps -e .` (cumm-rocm102), core_cc built on first import (55 ninja steps). `CompileInfo`: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx1100'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434; `tv.get_device_arch()` gfx1100.

Full suite, clean `test/build`, empty job-local `AMD_COMGR_CACHE_DIR`:

    rm -rf test/build; CUMM_HIP_ARCH_LIST=gfx1100 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped, 2 warnings in 133.32s

- Passed, among them: `test_matrix_instruction_kernels[AmdWmma]` and `test_matrix_instruction_conv[AmdWmma]` (the gfx11 16x16x16 WMMA GEMM and convolution families), `test_nvrtc_matrix_instruction_gemm[f16...-AmdWmma]` and `[bf16...-AmdWmma]` (hipRTC), `test_dense_conv`, `test_sparse_conv`, `test_sparse_conv_nvrtc[ConstantMemory]`, `[KernelAndCPU]`, `test_int8_inference_conv`, the three SIMT GEMM tests, all 26 `test_tensorview_gpu` cases (atomic aggregation, warp ops at 64/96/256, block reduce, hash tables, float->int8), `test_tensor_basic`, the six SIMT `test_nvrtc_gemm` cases, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`.
- Skipped (4), each "device has no AmdMfma": `test_conv.py:377` `test_matrix_instruction_conv[AmdMfma]`, `test_gemm.py:261` `test_matrix_instruction_kernels[AmdMfma]`, and `test_nvrtc_gemm.py:136` for the f16 and bf16 `test_nvrtc_matrix_instruction_gemm[...-AmdMfma]`. MFMA exists only on CDNA (gfx90a/942/950); the gfx942 review run passed these four at 3d37de3.
- The 2 warnings are numpy cast warnings in the test helpers (`vals.astype(np.float16)`), not cumm.

Forced MFMA on gfx1100 (the trap ruling): round 3's `force_family.py` (copied into `agent_space/val/`) builds one AmdMfma kernel, f16 64x64x32 / 32x32x32, for gfx1100 and launches it. GEMM and sparse conv both abort with "HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016" naming the AmdMfma kernel, then `RuntimeError ... cuda failed with error 719 unspecified launch failure` (GEMM at `device_synchronize`, conv at the next dev2host copy). The gfx1100 code object of the forced GEMM kernel (`.hip_fatbin` unbundled, `llvm-objdump -d`) starts with `s_trap 2`. No silent output.

Wheel, from a clean `git clone --no-local` of the fork at 3d37de3:

    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1100 python -m pip wheel . --no-build-isolation --no-deps -w <dir>
    cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl (1721703 bytes, sha256 b5a748089c47d05a4d0226d7e9dd29f8251ca77c74c65c4b7a31396fddbb1b0d)

METADATA `Name: cumm-rocm102`, `Version: 0.8.2`. The name comes from `CUMM_ROCM_BUILD_VERSION`, read from the build root's `rocm_version.h` (10.2.0, the SDK above; `CUMM_ROCM_VERSION`/`CUMM_CUDA_VERSION` unset); `cumm/rocm_prebuilt.txt` = `gfx1100` / `10.2`. The wheel's core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7` and has no RPATH/RUNPATH.

Runtime-only install: a fresh venv `$FLEET_VENV/rtvenv` from `/usr/bin/python3.11`, `pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries]==10.2.*" <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (no devel, no device package; `rocm-sdk path --root` errors "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, portalocker 4.4.2, lark 1.3.1, fire 0.7.1, numpy 2.4.6, pybind11 3.1.0. Run with `env -i` (PATH = the rtvenv's bin, /usr/bin, /bin; `HIP_VISIBLE_DEVICES` kept; `CUMM_HIP_ARCH_LIST` and `ROCM_PATH` unset), the 3d37de3 tests copied out of the tree. Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), prebuilt archs ['gfx1100'], runtime 71726434, hipRTC include `_rocm_sdk_core/include`. With a newly emptied `AMD_COMGR_CACHE_DIR`:

    python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc
    12 passed, 2 skipped in 73.48s

Passed: the six SIMT GEMM cases, AmdWmma f16 and bf16 GEMM (each in ConstantMemory, KernelAndCPU and Direct), the DynamicParallism refusal, the inliner, sparse conv (SIMT f32 + AmdWmma f16) in ConstantMemory and KernelAndCPU. Skipped: the two AmdMfma cases ("device has no AmdMfma"). The cache held 64 entries afterwards, so every kernel was compiled in this run.

Gates: CUDA no-regression already recorded at 3d37de3 ("CUDA 12.8 compile check at 3d37de3", gfx950 host), not rerun. `jargon.py --port cumm` clean (after fetching the fork's `main` into the clone). Documentation: the README's "Build for AMD GPUs (ROCm)" section documents the ROCm build next to the CUDA one. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3d37de3. Not run here: the gfx120x WMMA layout (gfx1201 validator), gfx1250, Windows. Logs job-local in `agent_space/val/` (`suite.log`, `trap/gemm.log`, `trap/conv.log`, `wheel.log`, `rtvenv-install.log`, `rt.log`).
## Validation 2026-12-08 (linux-gfx1201, fleet job, headless)

Requested by Jeff Daily: validator for linux-gfx1201 (wave32) at fork `moat-port` 3d37de3 (`review-passed`, no upstream PR). First hardware run of the gfx120x WMMA layout. Host GPU: AMD Radeon AI PRO R9700 (gfx1201, RX 9070-class), pinned by `HIP_VISIBLE_DEVICES`; amdgpu module 7.2.3.31700000, kernel 6.11.0-26. Every GPU run under `ulimit -c 0` and `timeout`. Nothing pushed to the fork (clone's push URL set to `DISABLED`). The CUDA gate is already recorded at 3d37de3 (linux-gfx950 section above), so it was not rerun.

**Result: pass.** Both AmdWmma families run and pass on gfx1201 on the gfx12 16x16x16 path.

Toolchain: no earlier cumm job directory exists on this host, so nothing was copied. The job venv's inherited 10.1 symlinks (job-local `venv-base-links`: `_rocm_sdk_*`, `rocm_sdk*`, `rocm-10.1.0.dist-info`, `rocm_origami`) were moved aside into the job directory so only 10.2 is visible. `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]==10.2.*" "rocm-sdk-device-gfx1201==10.2.*"` into `$FLEET_VENV` -> rocm, rocm-sdk-core, rocm-sdk-devel, rocm-sdk-libraries, rocm-sdk-device-gfx1201 all 10.2.0. `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h`: 10.2.0); `rocm-sdk test`: 27 tests OK. Compiler the builds invoke for `.cu` (`compiler__cu` in core_cc's `build.ninja`, and the same path in the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)"; `.cc` through system g++ 13.3.0. Python 3.11.17, pccm 0.4.16, ccimport 0.4.4, pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0. nvcc not on PATH, `CXX` unset. Fork cloned fresh into `projects/cumm/src` (HEAD 3d37de3), `protect-fork cumm` run, `CUMM_HIP_ARCH_LIST=gfx1201 python -m pip install --no-build-isolation --no-deps -e projects/cumm/src` -> `cumm-rocm102-0.8.2`. JIT core_cc: `is_hip_build()` True, `get_compiled_cuda_version()` (7, 17), `get_compiled_hip_arch()` ['gfx1201'], `tv.get_device_arch()` gfx1201, `CUMM_ROCM_BUILD_VERSION` (10, 2).

### Full suite (clean build, empty comgr cache)

    rm -rf cumm/build test/build cumm/core_cc*.so   # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx1201 timeout 5400 python -m pytest -q -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped, 2 warnings in 114.82s

Skips, all four the CDNA family this RDNA GPU lacks: `test_conv.py:377` and `test_gemm.py:261` "device has no AmdMfma" (`test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`), `test_nvrtc_gemm.py:136` x2 "device has no AmdMfma" (`test_nvrtc_matrix_instruction_gemm` f16 and bf16 AmdMfma). Same counts as gfx1100 and gfx942 at this head (their 4 skips are AmdMfma and AmdWmma respectively). Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast inside `test_float_to_int8`'s own reference computation (passed). Nothing failed.

AmdWmma on its own, fresh comgr cache: `CUMM_HIP_ARCH_LIST=gfx1201 python -m pytest -v -k Wmma test/test_conv.py test/test_gemm.py test/test_nvrtc_gemm.py` -> `test_matrix_instruction_conv[AmdWmma]`, `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdWmma]`, `[bf16,bf16,f32,f32,f32-AmdWmma]` PASSED (4 passed in 7.35 s). These are the tests round 3 ran on gfx1100: GEMM descriptors from `_matrix_params` (tiles 64x64x32/32x32x32, 128x128x32/64x64x32, 128x64x32/64x32x32, f16/bf16 in, f16/bf16/f32 out, all transposes, split-K serial, ShuffleAC/AB) at sizes 136x72x96 and 1000x136x264 with the rounding-exact check; conv: dense 2D fwd/dgrad and sparse fwd/wgrad/dgrad, f16 and bf16.

Code objects (each `.cu.o` in `test/build`, `.hip_fatbin` unbundled for `hip-amdgcn-amd-amdhsa--gfx1201`, `llvm-objdump -d`, `llvm-readelf --notes`): `gemm_amdwmma` 40 kernel TUs, 576 `v_wmma_f32_16x16x16_{f16,bf16}` in total; `conv_amdwmma` 11 TUs, 88; `.vgpr_spill_count` 0 in every kernel (e.g. conv f16 64x64x32/32x32x32: 106 VGPRs). So the kernels that passed are the gfx12 operand layout, not a fallback.

### Wheel

    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1201 python -m pip wheel projects/cumm/src --no-build-isolation --no-deps -w <job>/scratch/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1721740 bytes, sha256 9ddc0392eb1fbafee88698042a5e57fc5e263ca5e7043a5973309492adc7ae0a, 253 files). METADATA `Name: cumm-rocm102`; `cumm/rocm_prebuilt.txt` = `gfx1201` / `10.2`, read from the root the build used (`_rocm_sdk_devel`, `rocm_version.h` 10.2.0; `cumm.constants.CUMM_ROCM_BUILD_VERSION` (10, 2)).

### Runtime-only venv (no devel)

`$FLEET_VENV/bin/python -m venv $FLEET_VENV/rtvenv` (job-local), `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries]==10.2.*"` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0, no devel, no device package), then the wheel and pytest from PyPI (pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0). Tests copied out of the tree (`test/` without `build/`) and run from the copy, with `PYTHONPATH`, `CUMM_HIP_ARCH_LIST`, `ROCM_PATH`, `HIP_PATH`, `CXX` unset, PATH = the venv's `bin` plus system dirs, and a new empty `AMD_COMGR_CACHE_DIR` (64 entries afterwards). `rocm-sdk path --root` fails there ("rocm_sdk_devel module ... is not installed"). In that venv: `cumm.__file__` in the venv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), prebuilt archs ['gfx1201'], device gfx1201, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't".

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc
    12 passed, 2 skipped in 64.56s

Passed: 6 SIMT `test_nvrtc_gemm` (3 transposes x f32/f16), `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`. Skipped: the two AmdMfma cases ("device has no AmdMfma"). Same as gfx1100 at this head.

### Content checks

`jargon.py --port cumm` clean (after creating the local `main` branch from `origin/main` in the fresh clone). README documents the ROCm build beside the CUDA one, with gfx1200/gfx1201 in the AmdWmma list. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3d37de3b0e42.

## Lesson for moat-porting: a fresh fork clone needs a local `main` before `jargon.py --port`

`jargon.py --port <name>` resolves `main..moat-port` in `projects/<name>/src` and fails with "cannot resolve main..moat-port ... is the fork clone fetched?" in a clone made with `git clone -b moat-port`, which has only `origin/main`. `git -C projects/<name>/src branch main origin/main` fixes it; the tool could also fall back to `origin/<fork_default_branch>`. Seen 2026-12-08.

## Validation 2026-12-08 (linux-gfx950, fleet job, headless)

Requested by Jeff Daily: validator for linux-gfx950 (wave64, extra evidence beside the gfx942 wave64 pass) at fork `moat-port` 3d37de3 (`review-passed`, no upstream PR). Host GPU: AMD Instinct MI355X (device `gfx950:sramecc+:xnack-`), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=7`; amdgpu 6.19.14, kernel 6.8.0-101. Every GPU run under `ulimit -c 0` and `timeout`. Fork cloned fresh into `projects/cumm/src` (HEAD 3d37de3, local `main` from `origin/main`, push URL `DISABLED`), `protect-fork cumm` run. Nothing pushed to the fork. **Result: pass**, `completed` at 3d37de3. The CUDA gate is already recorded at 3d37de3 ("CUDA 12.8 compile check at 3d37de3", this host), not rerun.

Toolchain: the earlier cumm job directories on this host are the CUDA compile checks and hold no ROCm 10.2 SDK, so nothing was copied. The job venv's inherited ROCm 10.1 links (symlinks only: `_rocm_sdk_*`, `rocm_sdk*`, `rocm-10.1.0.dist-info`, `rocm_origami`, the 10.1 device dist-infos) were moved from `venv-base-links` into a job-local directory, and the venv's lark 0.12.0 moved aside. `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]==10.2.*" "rocm-sdk-device-gfx950==10.2.*" pccm==0.4.16 ccimport==0.4.4 lark fire portalocker jsonschema` -> rocm, rocm-sdk-core, rocm-sdk-devel, rocm-sdk-libraries, rocm-sdk-device-gfx950 10.2.0, pccm 0.4.16, ccimport 0.4.4, lark 1.3.1, fire 0.7.1, portalocker 4.4.2. `rocm-sdk version` 10.2.0; `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h` 10.2.0); `rocm-sdk test` run once: 27 tests OK in 11.8 s. No `/opt/rocm`. Python 3.11.17, pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0 through a job-local wrapper passing `-j$MAX_JOBS` (128, the exported value), g++ 13.3.0 for `.cc`.

HIP path on a host that also has CUDA 12.8 (`/usr/local/cuda/bin/nvcc`): every build and test ran with PATH = the ninja wrapper's directory, `$FLEET_VENV/bin`, then system dirs only, so `nvcc` was not on PATH (`which nvcc` empty), and with `CUMM_ROCM=1` as well, which skips the nvcc probe in `cumm/constants.py` outright. The image's `ROCM_VERSION=10.1`, and `ROCM_PATH`, `HIP_PATH`, `CXX`, `CC`, `CUDA_HOME`, `CUDA_PATH`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH` were unset. Result: `CUMM_HIP_BUILD` True, `CUMM_CPU_ONLY_BUILD` False, `CUMM_ROCM_PATH` = the 10.2 `_rocm_sdk_devel`, `CUMM_ROCM_BUILD_VERSION` (10, 2). Compiler the builds invoke for `.cu` (`compiler__cu` in the generated `build.ninja` of core_cc, of all six test modules and of the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx950` only; 0 occurrences of `nvcc` in any of those `build.ninja` files. The editable core_cc links `libamdhip64.so.7` and `libhiprtc.so.7`, RUNPATH `<root>/lib`.

Build: `CUMM_HIP_ARCH_LIST=gfx950 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -e .` -> `cumm-rocm102-0.8.2`; core_cc built by the JIT on first import (55 ninja steps). `CompileInfo`: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx950'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434; `tv.get_device_arch()` `gfx950:sramecc+:xnack-`.

### Full suite (clean build, empty comgr cache)

    rm -rf cumm/build test/build cumm/core_cc*.so   # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx950 timeout 5400 $FLEET_VENV/bin/python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped, 2 warnings in 89.36s

- AmdMfma ran and passed: `test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdMfma]` and `[bf16,bf16,f32,f32,f32-AmdMfma]`.
- Skipped (4), each "device has no AmdWmma" (WMMA is the RDNA family; gfx950 has MFMA): `test_conv.py:377` `test_matrix_instruction_conv[AmdWmma]`, `test_gemm.py:261` `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_gemm.py:136` x2 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16 AmdWmma). No other skips, no failures. Same counts as gfx942 at this head.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast in `test_float_to_int8`'s own reference computation (passed).
- The comgr cache held 64 entries (3.6 MB) afterwards, so the hipRTC compiles were real.

Code objects (each `.cu.o` of `test/build/*/gemm_amdmfma` and `conv_amdmfma`, `.hip_fatbin` unbundled for `hipv4-amdgcn-amd-amdhsa--gfx950`, `llvm-objdump -d`, `llvm-readelf --notes`): `gemm_amdmfma` 40 TUs, 576 MFMA instructions; `conv_amdmfma` 11 TUs, 88; in total 408 `v_mfma_f32_16x16x16_f16` and 256 `v_mfma_f32_16x16x16_bf16`; `.vgpr_spill_count` 0 in all 51. So the kernels that passed are the gfx950 MFMA path, not a fallback.
## Validation 2026-12-08 (linux-gfx1250, fleet job, headless)

Requested by Jeff Daily: validator for linux-gfx1250 (MI450, wave32) at fork `moat-port` 3d37de3 (`review-passed`, no upstream PR); first hardware run of the gfx1250 16x16x32 WMMA kernels with the zero-padded upper half. The selector offered nothing on this platform (wave32 already satisfied by gfx1100 and gfx1201), so this is additive evidence. Shared host: GPU pinned by the dispatcher (`HIP_VISIBLE_DEVICES=0`, device reports `gfx1250`, not `-strict`), amdgpu 7.2.4.31300009, kernel 6.14.0-37. Every GPU run went through a job-local wrapper (`scratch/guarded.sh`: `ulimit -c 0`, `timeout`, its own session, abort if any process outside that session opens `/dev/kfd`); no foreign `/dev/kfd` opener appeared during any run. Nothing pushed to the fork (clone's push URL `DISABLED`). The CUDA gate is already recorded at 3d37de3 (linux-gfx950 section above), not rerun. Scratch in `<job>/scratch` (`df -h /`: 2.2 TB free at start).

**Result: pass.** Both AmdWmma families (GEMM and convolution, f16 and bf16) and the hipRTC AmdWmma GEMM run and pass on gfx1250's `v_wmma_f32_16x16x32_{f16,bf16}` path, also with `-flax-vector-conversions=none` and from a runtime-only install.

Toolchain: no earlier cumm job directory exists on this host, so nothing was copied. The job venv's inherited ROCm 10.1 links (job-local `venv-base-links`: `_rocm_sdk_*`, `rocm_sdk*`, the `rocm*` dist-infos; symlinks only) were moved aside to job-local `venv-base-links-aside` so only 10.2 is visible. `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]==10.2.*" "rocm-sdk-device-gfx1250==10.2.*"` into `$FLEET_VENV` -> rocm, rocm-sdk-core, rocm-sdk-devel, rocm-sdk-libraries, rocm-sdk-device-gfx1250 all 10.2.0 (pip's "Can't uninstall ... 10.1.0, no files" lines are the moved-aside links; nothing outside the job was touched). `rocm-sdk version` 10.2.0; `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h` 10.2.0); `rocm-sdk test` once: 27 tests OK in 11.0 s. pccm 0.4.16, ccimport 0.4.4 (fire 0.7.1, lark 1.3.1, portalocker 4.4.2) pip-installed into the job venv; Python 3.11.17, pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0 through a job-local wrapper passing `-j$MAX_JOBS` (128); g++ 13.3.0 for `.cc`. nvcc not on PATH; `CXX`, `ROCM_PATH`, `HIP_PATH` unset; no `/opt/rocm`.

Compiler the builds invoke for `.cu` (`compiler__cu` in the generated `build.ninja` of the editable core_cc, of the test modules and of the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx1250` only. The `compiler__hip = hipcc` slot is defined by ccimport but no rule uses it.

Build: fork cloned fresh into `projects/cumm/src` (HEAD 3d37de3), local `main` from `origin/main`, `protect-fork cumm` run; `CUMM_HIP_ARCH_LIST=gfx1250 python -m pip install --no-build-isolation --no-deps -e projects/cumm/src` -> `cumm-rocm102-0.8.2`; core_cc JIT-built on first import (55 ninja steps, 15 s). `CompileInfo`: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx1250'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434; `tv.get_device_arch()` gfx1250; `CUMM_ROCM_BUILD_VERSION` (10, 2).

### Full suite (clean `test/build`, empty comgr cache)

    rm -rf test/build    # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx1250 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    48 passed, 4 skipped, 2 warnings in 98.69s

- Passed, among them: `test_matrix_instruction_kernels[AmdWmma]` and `test_matrix_instruction_conv[AmdWmma]` (the descriptors of `_matrix_params` / `matrix_conv_params`: GEMM tiles 64x64x32/32x32x32, 128x128x32/64x64x32, 128x64x32/64x32x32, f16/bf16 in, f16/bf16/f32 out, all transposes, split-K serial, ShuffleAC/AB, sizes 136x72x96 and 1000x136x264 with the rounding-exact check; conv dense 2D fwd/dgrad and sparse fwd/wgrad/dgrad, f16 and bf16), `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdWmma]` and `[bf16,bf16,f32,f32,f32-AmdWmma]` (hipRTC), the SIMT GEMM/conv tests, `test_int8_inference_conv`, all `test_tensorview_gpu` cases, `test_tensor_basic`, the six SIMT `test_nvrtc_gemm` cases, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]`/`[KernelAndCPU]`.
- Skipped (4), each "device has no AmdMfma": `test_conv.py:377` `test_matrix_instruction_conv[AmdMfma]`, `test_gemm.py:261` `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_gemm.py:136` x2 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16 AmdMfma). MFMA is CDNA-only; gfx942 passed these at 3d37de3. Same counts as gfx1100 and gfx1201 at this head.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast inside `test_float_to_int8`'s own reference computation (passed). Nothing failed.

Code objects (every AmdWmma `.cu.o` in `test/build`, `.hip_fatbin` extracted with `llvm-objcopy`, unbundled for `hipv4-amdgcn-amd-amdhsa--gfx1250`, `llvm-objdump -d`, `llvm-readelf --notes`): `gemm_amdwmma` 40 kernel TUs, 360 `v_wmma_f32_16x16x32_f16` + 216 `v_wmma_f32_16x16x32_bf16`; `conv_amdwmma` 11 TUs, 48 f16 + 40 bf16. Totals 408 f16 + 256 bf16 = 664, exactly round 4's compile-time count; no `v_wmma_f32_16x16x16_*`, no `s_trap`, `.vgpr_spill_count` and `.sgpr_spill_count` 0 in all 51; VGPRs 104-305 (GEMM), 126-136 (conv). So the kernels that passed are the gfx1250 16x16x32 path, not a fallback or a trap.

### bf16 with `-flax-vector-conversions=none` (once)

A job-local pytest plugin (`scratch/laxplug/laxnone.py`) appends `-flax-vector-conversions=none` to `cumm.common._get_hip_device_cflags()`; fresh build dirs and comgr cache:

    CUMM_HIP_ARCH_LIST=gfx1250 CUMM_TEST_BUILD_DIR=<scratch>/laxbuild/gemm python -m pytest -v -p no:cacheprovider -p laxnone -k AmdWmma test/test_gemm.py   # 1 passed
    CUMM_HIP_ARCH_LIST=gfx1250 CUMM_TEST_BUILD_DIR=<scratch>/laxbuild/conv python -m pytest -v -p no:cacheprovider -p laxnone -k AmdWmma test/test_conv.py   # 1 passed

The flag is on the `.cu` compile rule of both generated `build.ninja` files (`... --offload-arch=gfx1250 -D__HIP_PLATFORM_AMD__ -flax-vector-conversions=none -std=c++17 ...`); all 51 TUs (40 GEMM + 11 conv, including every bf16 kernel) compiled with 0 warnings or errors in the log, and their gfx1250 code objects hold the same 408 f16 + 256 bf16 `v_wmma_f32_16x16x32` instructions. Both tests (f16 and bf16 descriptors) passed.

### Wheel

From a clean `git clone --no-local` of the fork clone, checked out at 3d37de3:

    CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx950 CUMM_DISABLE_JIT=1 timeout 3600 $FLEET_VENV/bin/python -m pip wheel . --no-build-isolation --no-deps -w <job>/scratch/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1721694 bytes, sha256 a58452142da67076fc74b15880d32713424ac46726a2c3dde80cbf4ba8257fcc, 253 files; 15.5 s). METADATA `Name: cumm-rocm102`, `Version: 0.8.2`. `cumm/rocm_prebuilt.txt` = `gfx950` / `10.2`, from the root the build used (the 10.2 `_rocm_sdk_devel`, `rocm_version.h` 10.2.0). The wheel's core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7` and has no RPATH/RUNPATH; its `cumm/common.py` equals the tree's. Stamp follows the root: in the same clone `setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 devel root>` it gives `cumm-rocm101`. Clone status clean afterwards.

### Runtime-only venv (no devel)

`$FLEET_VENV/bin/python -m venv $FLEET_VENV/rtvenv` (job-local), `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries]==10.2.*"` (rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0, no devel, no device package), then the wheel and pytest (pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0). `rocm-sdk path --root` fails there ("rocm_sdk_devel module ... is not installed"). Tests copied out of the clone (`test/` without `build/`), run from the copy under `env -i` (HOME, PATH = the rtvenv's `bin`, /usr/bin, /bin, `HIP_VISIBLE_DEVICES`, `AMD_COMGR_CACHE_DIR` only; no `PYTHONPATH`, `CUMM_*`, `ROCM_PATH`). Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), prebuilt archs ['gfx950'], device gfx950, runtime 71726434, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't". The cache directory was then emptied again before the run:

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc
    12 passed, 2 skipped, 1 warning in 43.29s

Passed: 6 SIMT `test_nvrtc_gemm` (3 transposes x f32/f16), `test_nvrtc_matrix_instruction_gemm` AmdMfma f16 and bf16, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`. Skipped: the two AmdWmma cases ("device has no AmdWmma"). Warning: ccimport's locale deprecation. The cache held 64 entries (3.6 MB) afterwards.

### Content checks

`jargon.py --port cumm` clean. README documents the ROCm build ("Build for AMD GPUs (ROCm)") beside the CUDA one. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3d37de3b0e42. Logs job-local in `scratch/` (`sdktest.log`, `core.log`, `suite.log`, `wheel.log`, `rt-install.log`, `rt-probe.log`, `rt.log`).

Fleet note: the guard refuses `python -m pip ...` when the command text shows a bare `python`, even with `$FLEET_VENV/bin` first on PATH; spell `$FLEET_VENV/bin/python`.
    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1250 python -m pip wheel <clone> --no-build-isolation --no-deps -w <scratch>/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1721641 bytes, sha256 cc9fc18de195f11dceff44a3d7052978a868a2054b088f69ea5b26736e6c861f, 253 files), 17 s. METADATA `Name: cumm-rocm102`, `Version: 0.8.2`; `cumm/rocm_prebuilt.txt` = `gfx1250` / `10.2`, from the root the build used (10.2.0 `rocm_version.h`). core_cc needs `libamdhip64.so.7`, `libhiprtc.so.7`, no RPATH/RUNPATH. Stamp follows the root: in the same clone `python setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 devel root>` it gives `cumm-rocm101`.

### Runtime-only venv (no devel)

`$FLEET_VENV/bin/python -m venv $FLEET_VENV/rtvenv` (job-local), `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries]==10.2.*"` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), then the wheel and pytest from PyPI (pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0). Tests copied out of the tree (`test/` without `build/`), run from the copy under `env -i` (PATH = the rtvenv's bin, /usr/bin, /bin; `HIP_VISIBLE_DEVICES` kept; `CUMM_HIP_ARCH_LIST`, `ROCM_PATH`, `PYTHONPATH` unset) with a new empty `AMD_COMGR_CACHE_DIR`. Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), prebuilt archs ['gfx1250'], device gfx1250, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't".

    python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc
    12 passed, 2 skipped, 1 warning in 61.62s

Passed: 6 SIMT `test_nvrtc_gemm` (3 transposes x f32/f16), `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16 (each in ConstantMemory, KernelAndCPU and Direct), `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]` (SIMT f32 + AmdWmma f16). Skipped: the two AmdMfma cases ("device has no AmdMfma"). Warning: ccimport's locale deprecation. The cache held 64 entries (4.6 MB) afterwards, so every kernel was compiled by hipRTC in this run.

### Content checks

`jargon.py --port cumm` clean. README's "Build for AMD GPUs (ROCm)" documents the ROCm build beside the CUDA one, with gfx1250 and gfx1250-strict in the AmdWmma list. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3d37de3b0e42. Not run here: `gfx1250-strict` (no such device), performance (the zero-padded path wastes half of each instruction's K; native 32-K kernels remain the open item for Jeff from round 3).

## Surface accounting 2026-12-08 (moat-port-next session, after the 3d37de3 validations)

Moved from `owed` to `covered` in surface.json, on the evidence recorded above at fork head 3d37de3:
- `generator:amd-wmma-gfx11`: AmdWmma GEMM, conv and hipRTC tests pass on linux-gfx1100 (Validation 2026-12-08, linux-gfx1100). gfx1151 runs in the Windows round.
- `generator:amd-wmma-gfx12`: AmdWmma tests pass on linux-gfx1201 (576 + 88 `v_wmma_f32_16x16x16`, no spills); the gfx1250 16x16x32 kernels pass on linux-gfx1250 (Validation 2026-12-08, linux-gfx1201 and linux-gfx1250).
- `check:cuda-no-regression`: nvcc 12.8 compile check at 3d37de3 on linux-gfx950 passed (generated kernels, cubin `.text` and NVRTC option lists identical to d971d02).

Still owed: `generator:launch-smem`, `test:math`, `test:cutest_nvrtc_std`, `platform:windows`.

## Porter round 8 -- 2026-12-08, linux-gfx90a (fleet job, headless)

Ordered by Jeff Daily on 2026-12-08: (1) the gfx90a f16 test inputs (found by spconv's gfx90a validator, `port/spconv` notes, "Validation 2026-12-08 (linux-gfx90a ...)"): fix the tests, not the kernels, no tolerance loosened, CUDA tests unchanged; (2) the owed `generator:launch-smem`: filter configurations over HIP's 64 KiB per-block limit on the ROCm path, CUDA path byte-identical, with a test that fails without the filter; (3) records only: `test:math` to `scoped_out`. `test:cutest_nvrtc_std`, `platform:windows` and Jeff's other open questions left alone. Host: AMD Instinct MI250X (device `gfx90a:sramecc+:xnack-`), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=2`. orient on `port/cumm` offered nothing on linux-gfx90a (cumm was `review-passed`); moatlib accepted `set-state cumm linux-gfx90a porting` from `review-passed` (lock 2026-12-08T22:13:41Z). Fork `moat-port` 3d37de3 -> **62a777d**, 2 commits on top (no rebase, amend or force), pushed with a plain `git -C projects/cumm/src push origin moat-port`; `advance-head cumm 62a777dfd8e4cbb18f8981f9c23121daba0556ab` run.

Environment: `df -h /` 348 GB free at the start. The job venv's inherited ROCm 10.1 links (symlinks only, from `venv-base-links`) and its lark 0.12.0 moved aside to job-local `moved-aside/`; the three SDK trees `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries` plus `rocm_sdk*` packages and the `rocm`/`rocm_sdk_*`/`rocm_sdk_device_gfx90a` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2 and termcolor copied in ONE `cp -a` (copied, not moved) from the spconv gfx90a validator's job venv on this host (its packages were installed from `rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-gfx90a` on `https://stable.repo.amd.com/rocm/whl-next/`); the 26 ROCm console scripts copied with their shebang pointed at this venv; ninja through a job-local wrapper passing `-j$MAX_JOBS` (64). `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk test` OK (27 tests in 23.6 s). PATH = wrapper dir, `$FLEET_VENV/bin`, system dirs; `CUMM_ROCM=1`, `CUMM_HIP_ARCH_LIST=gfx90a`; `ROCM_PATH`, `HIP_PATH`, `CXX`, `CC`, `CUDA_HOME`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH` unset; every GPU run under `ulimit -c 0`, `timeout` and its own empty `AMD_COMGR_CACHE_DIR`. Fork cloned fresh into `projects/cumm/src` (local `main` from `origin/main`), `protect-fork cumm` run, `pip install --no-build-isolation --no-deps -e .` (cumm-rocm102 0.8.2, core_cc JIT 55 steps). Scripts and logs job-local in `agent_space/` (`repro.log`, `fix1.log`, `ftz/`, `smem/`, `spc/`, `suite.log`, `math.log`, `quat.log`).

### Commits

| sha | title | item |
|---|---|---|
| 91e2a25 | [ROCm] Keep f16 test inputs out of the subnormal range on HIP | 1 |
| 62a777d | [ROCm] Leave out kernels over the 64 KiB HIP shared memory limit | 2 |

### 1. gfx90a f16 test inputs (91e2a25, tests only)

Reproduced at 3d37de3 first: `-k Mfma test/test_conv.py test/test_gemm.py test/test_nvrtc_gemm.py` -> 2 failed, 2 passed: `test_matrix_instruction_conv[AmdMfma]` (`AmdMfma_f16f16f32f32f32tnt_m64n64k32m32n32k32A1T161616_200_C201LLL`, 29 / 10608 beyond atol 4.42116e-05, max abs diff 5.28689707e-05) and `test_matrix_instruction_kernels[AmdMfma]` (`..._f16f16f16f32f32ttt_m64n64k32m32n32k32A1T161616_200`: -0.01541900634765625 vs rounded reference -0.01537322998046875), the same figures as spconv's validator. spconv's `ftz_probe.py` (copied, run against the 3d37de3 test files in `agent_space/ftz/test`; it runs `run_gemm_case` over all 80 AmdMfma GEMM cases of `_matrix_params` with `uniform` wrapped): unchanged 67 passed / 13 failed, every failure with 3 subnormal inputs in A; |x| < 1e-4 set to 0: 80 / 0; 1% set to +-3e-5: 38 / 42. With the new test files and unchanged draws: 80 / 0.

The change: `test/gpu_utils.py` `gen_data` sets f16 values with |x| < `np.finfo(np.float16).tiny` to 0 when `CUMM_HIP_BUILD` (docstring names gfx90a's f16 MFMA flush); `test/test_gemm.py` `run_gemm_case` takes float operands from `gen_data` instead of its own identical draw (`bf16_round` import and `npa` removed, now unused). No tolerance changed. Chosen over a flushed reference because it needs no per-family or per-arch knowledge in the reference, and over an arch gate because only the f16 subnormal entries change (about 6e-5 of the draws). Data check (`agent_space/smem/gen_check.py`, new vs 3d37de3 `gen_data`, f16/f32/bf16, 20 seeds, 7 shapes): `CUMM_HIP_BUILD` False -> identical arrays; True -> differences exactly the f16 subnormals, set to 0 (510 of 8252160 f16 values). After: `-k Mfma` -> 4 passed in 12.75 s.

### 2. Shared-memory limit (62a777d)

Device limit measured (`agent_space/smem/prop.hip`, amdclang++ `--offload-arch=gfx90a`): `sharedMemPerBlock` 65536, `sharedMemPerBlockOptin` 65536, `maxSharedMemoryPerMultiProcessor` 65536; `hipFuncSetAttribute(MaxDynamicSharedMemorySize)` + launch: 65536 OK, 65552 and 98304 `invalid argument`.

The change: `cumm/gemm/constants.py` `HIP_MAX_SMEM_PER_BLOCK = 64 << 10`; `GemmAlgoParams.kernel_smem_size()` (builds the GEMM kernel), overridden in `ConvAlgoParams` (builds the conv kernel); `GemmAlgoParams.skipped()` returns `kernel_smem_size() > HIP_MAX_SMEM_PER_BLOCK` on HIP after the existing int8 rule (conv's `skipped()` reaches it through `super()`), so every generator that drops skipped params (`gen_gemm_params`, `gen_shuffle_params*`, conv `gen_gemm_params`, ...) never lists an over-limit kernel, and that includes spconv's `ALL_NATIVE_PARAMS`/`ALL_IMPGEMM_PARAMS`, which feed both its prebuilt module and its runtime-compile offers; `filter_hip_smem_limit` in `GemmMainUnitTest.__init__` and `ConvMainUnitTest.__init__` (HIP only) drops over-limit kernels from a directly passed list and raises ValueError if none is left. No generated C++ changes; CUDA builds take none of the new branches.

Sizes found (`agent_space/smem/find.py`): f32 SIMT 128x128x32 / 32x64x32 GEMM 65792 (ta=F,tb=F), 66048 (F,T), 65536 (T,F), 65792 (T,T); conv fwd 66048; AmdMfma f16 128x128x64 69632, 256x128x64 104448, 256x128x32 f32-out 55296; 128x128x32 (spconv's largest) 36864. Every kernel in the tests' lists (max 36864) and in spconv's AMD lists (69 GEMM + 268 conv at a91b921, max 36864) fits.

What it prevents (`agent_space/smem/launch.py`, module of the 65792- and 65536-byte SIMT kernels, 256x256x256): at 3d37de3 the 65792-byte kernel fails at `GemmMainUnitTest_matmul_split_Simt_f32f32f32_0.cu(313)` "result == cudaSuccess assert faild" (the `cudaFuncSetAttribute` check), and the 65536-byte kernel run after it in the same process fails too ("error with params"), while run first it passes; at 62a777d the module holds only the 65536-byte kernel, which passes.

Tests: `test_gemm.py::test_hip_smem_limit` (the four transposes' sizes asserted exactly, `skipped()` [True, False], the AmdMfma 69632 skipped, `gen_gemm_params` keeps only (T, F), `GemmMainUnitTest` keeps only the 65536-byte kernel, ValueError when nothing fits) and `test_conv.py::test_hip_smem_limit` (conv generator returns [] for 128x128x32 f32 and 2 params for 128x128x16, a directly built over-limit conv param is skipped, `ConvMainUnitTest` drops it, ValueError). Both pure Python, skipped on CUDA builds. With the `cumm/` change stashed: both fail (`[False, False] == [True, False]`; the conv generator returns 2 params). With it: 2 passed.

Cost, measured: spconv's lists (its `core.py` at a91b921 loaded from a private copy in `agent_space/spc/`, `spconv.constants` stubbed) build in 3.47-3.71 s instead of 0.27-0.30 s, same 69 + 268 kernel names (sha 11037872aafd4b36 both); `skipped()` builds 920 distinct candidate kernels (812 conv). The size needs the full algo spec (paddings, output spec), so a cheaper path would duplicate kernel internals; left for the review (question below).

### 3. Records

`surface.json`: `generator:launch-smem` moved to `covered` (plain id); `test:math` moved to `scoped_out`. Evidence measured here at 62a777d: `pytest test/math` -> `test_array.py` collection error `ModuleNotFoundError: No module named 'numba'`; `pytest test/math/test_quat.py` -> 1 failed, hipRTC error at the inlined `tv::array_nd<float, 3, 3> out_arr = inp_arr.op<op::uqmat_colmajor>() * grad_scale;`: "no viable conversion from 'array<array<... double ...>>'". `git diff main moat-port -- test/math` is empty, so this is upstream's test code, and the failure is a C++ type error (no converting constructor from a double array to `array_nd<float>`), not a HIP path. Not compiled with NVRTC here (no CUDA on this host); listed for the mi355 check below. `surface.py check cumm`: fully accounted for. Still owed: `test:cutest_nvrtc_std`, `platform:windows`.

### Final measurements at 62a777d (gfx90a)

    rm -rf cumm/build test/build cumm/core_cc*.so    # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py
    50 passed, 4 skipped, 2 warnings in 209.82s

- 50 passed: the 48 of earlier rounds (AmdMfma conv, GEMM and both hipRTC AmdMfma GEMMs among them, now passing on gfx90a) plus the two `test_hip_smem_limit`. The working-tree diff at the suite equals `git diff 3d37de3 62a777d` (sha256 334469c3...).
- Skipped (4), each "device has no AmdWmma" (WMMA is RDNA; gfx90a has MFMA): `test_conv.py:377` `test_matrix_instruction_conv[AmdWmma]`, `test_gemm.py:257` `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_gemm.py:136` x2 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16 AmdWmma). No other skips, no failures.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation; numpy's overflow-in-cast in `test_float_to_int8`'s own reference (passed). The comgr cache held 64 entries afterwards.

Wheel, from a clean `git clone --no-local` at 62a777d: `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx90a python -m pip wheel . --no-build-isolation --no-deps` -> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1722180 bytes, sha256 707953faf09e5e8361d464540d74bacbadc21dcc8d89f49717223165ff85f2f6, 253 files), METADATA `Name: cumm-rocm102`, `cumm/rocm_prebuilt.txt` = `gfx90a` / `10.2`; clone clean afterwards.

Runtime-only venv: fresh `$FLEET_VENV/rtvenv` (`/usr/bin/python3.11 -m venv`), `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries]==10.2.*"` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (no devel; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), then the wheel and pytest (pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0). Tests copied out of the tree, run under `env -i` (HOME, PATH = rtvenv bin + /usr/bin + /bin, `HIP_VISIBLE_DEVICES`, `AMD_COMGR_CACHE_DIR`, `TMPDIR`). Probe: `cumm.__file__` in the rtvenv, `CUMM_ROCM_PATH` None, build version (10, 2), device gfx90a, hipRTC include `<rtvenv>/.../_rocm_sdk_core/include`, the 65792-byte SIMT param `skipped()` True. With a new empty cache:

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit
    14 passed, 2 skipped, 1 warning in 103.26s

Passed: 6 SIMT `test_nvrtc_gemm`, `test_nvrtc_matrix_instruction_gemm` AmdMfma f16 and bf16, the DynamicParallism refusal, the inliner, `test_sparse_conv_nvrtc` ConstantMemory and KernelAndCPU, both `test_hip_smem_limit`. Skipped: the two AmdWmma cases. Cache: 64 entries (3.6 MB) afterwards.

Checks: `jargon.py --port cumm` clean; `prose.py` clean on both messages; titles 61 and 64 characters, `[ROCm]` (both changes are HIP-only behavior); AI disclosure in both bodies; no Signed-off-by or Co-Authored-By; ASCII. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at 62a777d. Not run: a CPU-only build, Windows, the CUDA build (no CUDA on this host; list below).

Incident, repaired: a first census script imported spconv from the finished spconv gfx90a validator job's worktree, and spconv's import started its core_cc JIT build there (it created `spconv/build/` and rewrote one tracked stub). Killed within about 3 minutes; `spconv/build/` (created by this run, birth 22:17:39) removed and the stub restored with `git checkout`; that worktree's `git status --porcelain` is empty again (other stubs were rewritten with identical content, mtimes only). The census was then rerun from a private copy of `core.py`.

### What the review must check

- 3d37de3..62a777d: 91e2a25 (`test/gpu_utils.py`, `test/test_gemm.py`) and 62a777d (`cumm/gemm/constants.py`, `cumm/gemm/main.py`, `cumm/conv/main.py`, the two new tests).
- Item 1: that zeroing f16 subnormals on HIP (all AMD targets, not only gfx90a) is the right scope; that no tolerance changed; that `run_gemm_case` draws the same values as before on CUDA (f32 via `get_npdtype`, bf16 via `bf16_round`, f16 via `astype`), and `gen_check.py`'s CUDA identity.
- Item 2: that `skipped()` is where every list cumm offers passes (the generators), that the main-class filter covers directly built lists, that `kernel_smem_size` builds the right kernel class for conv params (override, not the GEMM kernel), and that the CUDA path takes no new branch (`CUMM_HIP_BUILD` guards; new imports and methods only). The fixed 64 KiB is the floor HIP grants per block; gfx950/gfx1250 have more LDS per CU, which this does not use.
- The cost: spconv's list construction 0.3 s -> 3.5 s on HIP. Acceptable, or should the size come from a cheaper computation (or only the main-class filter, which costs nothing but lets spconv's runtime-compile path offer an over-limit kernel)?
- The sticky-error observation (a failed `cudaFuncSetAttribute` check also failed the next kernel in the process); not changed here, now unreachable for over-limit kernels on HIP.
- Still open for the PR body (rounds 2, 4, 7): c65dcfa's "Nothing in this series has been compiled with nvcc" is stale; 7976fba's backticks; 26f86fd's and 3d37de3's bodies merge into one account at the squash.

### CUDA-side changes in 3d37de3..62a777d (for the nvcc check on the mi355 host)

- `cumm/gemm/main.py`: `from cumm.constants import CUMM_HIP_BUILD, CUTLASS_MODE`; `from cumm.gemm.constants import HIP_MAX_SMEM_PER_BLOCK, NVRTCMode`; new method `GemmAlgoParams.kernel_smem_size()` (not called on CUDA); `skipped()` gains `if CUMM_HIP_BUILD:` before `return False`; new module function `filter_hip_smem_limit` (not called on CUDA); `GemmMainUnitTest.__init__` gains an `if CUMM_HIP_BUILD:` block.
- `cumm/conv/main.py`: import of `CUMM_HIP_BUILD` and `filter_hip_smem_limit`; new `ConvAlgoParams.kernel_smem_size()`; `ConvMainUnitTest.__init__` gains the same `if CUMM_HIP_BUILD:` block.
- `cumm/gemm/constants.py`: new constant `HIP_MAX_SMEM_PER_BLOCK`.
- Tests: `test/gpu_utils.py` `gen_data` gains an `if CUMM_HIP_BUILD and dtype == float16` branch and imports `CUMM_HIP_BUILD`; `test/test_gemm.py` `run_gemm_case` draws through `gen_data`; two new `test_hip_smem_limit` tests that skip on CUDA.
- No header, C++, pybind, build-file or README change. Suggested check: generated GEMM/conv kernel text and nvcc command lines byte-identical to 3d37de3; the parameter lists the generators return identical on CUDA (the `skipped()` change is HIP-only); `import cumm.gemm.main`, `cumm.conv.main` on the CUDA build; `test_hip_smem_limit` x2 skip on CUDA; `gen_data` output identical to 3d37de3's on CUDA; and, for `test:math`, compile `test/math/test_quat.py`'s inlined kernel with NVRTC to confirm the same "no viable conversion" error on CUDA.

## Lesson for moat-porting: importing a pccm project from another job's checkout builds into that checkout

A pccm/ccimport project (spconv, cumm) compiles its core_cc on first import when no prebuilt one is present, and writes the build tree and regenerated `.pyi` stubs into the source tree it was imported from. Putting another job's worktree on `sys.path` to read a Python list therefore starts a full device build inside that job's directory. To read such a project's configuration lists, load the one module file from a private copy with `importlib.util.spec_from_file_location` and stub the package modules it imports. Seen 2026-12-08 (cumm porter round 8).

## Porter round 8 addendum -- 2026-12-08, linux-gfx90a: `test:cutest_nvrtc_std` (staged locally, NOT pushed)

Ordered by Jeff Daily on 2026-12-08 for this round, before any review: make the hipRTC path supply device-callable standard pieces as NVRTC's `nvrtc_std` headers do, so upstream's unchanged `test/cutest_nvrtc_std.py` passes at `std="c++17"`; cumm's `-std` defaults (`c++14`) and the CUDA path unchanged.

**State: the code is done and validated as local commit 887a68f, but it is not on the fork, and `head_sha` is still 62a777d (stage `ported`, no lock).** The order said to re-enter porting with `set-state cumm linux-gfx90a porting`; moatlib refused it ("illegal transition ported -> porting"; `ported` exits only to `reviewing`). The only route back is `ported -> reviewing -> changes-requested -> porting`, which would record a review verdict no review produced, and the harness denied that sequence. So no lock was taken, nothing was pushed, `advance-head` was not run, and `test:cutest_nvrtc_std` stays `owed` in surface.json until the commit is on `moat-port`. Needed from Jeff: either a ruling on how to re-enter porting from `ported` (for example `port-lock cumm --take linux-gfx90a` plus a moatlib edge, or recording the changes-requested route as his ruling), or a reviewer run that lands on `changes-requested` naming this item. Then the next porter on any Linux host applies the patch below on top of 62a777d (`git am`), pushes, runs `advance-head`, and moves `test:cutest_nvrtc_std` to `covered`; every measurement below was taken at exactly this tree.

### Why the nvrtc_std headers are not used, or not sufficient, under hipRTC

- `include/tensorview/core/rtc_std.h` (round 3) sends `__HIPCC_RTC__` to the real standard library headers and only NVRTC to `nvrtc_std.h`. hipRTC then reads the host's libstdc++ (`/usr/lib/gcc/x86_64-linux-gnu/14/../../../../include/c++/14/` in the diagnostics on this host).
- clang makes only constexpr functions of a host header callable from device code. libstdc++ marks `std::swap` (`bits/move.h:226`) and `tuple::operator=` (`tuple:1909-1942`) `_GLIBCXX20_CONSTEXPR`, so at C++14/17 they are host-only. Measured at 62a777d, `std="c++17"`: "no matching function for call to 'swap'" (candidate "call to __host__ function from __global__ function") and "no viable overloaded '='" for `std::tie(val0) = std::move(tup3)`. At `c++20` the script compiles and runs.
- `nvrtc_std.h` cannot just be used under hipRTC (experiment: `rtc_std.h` with its hipRTC branch disabled): the CUDA >= 12.6 branch needs libcu++ (`cuda/std/*`), and ROCm's libhipcxx ships only in the development package (`_rocm_sdk_devel/include/hipccl/{hip,cuda}/std`), absent from the runtime packages; the older branch (cumm's GPL libstdc++ copies, which do have `swap`, `tie`, `make_tuple` and tuple assignment) stops at "'cuda/std/cassert' file not found" from `nvrtc/core.h` (under `TV_PARALLEL_RTC`), and the bodies of `nvrtc/type_traits.h`, `limits.h` and `tuple.h` sit under `#ifdef __CUDACC_RTC__`. Making them work would mean editing those GPL files, which intake ruled stay unmodified.

### The change (887a68f, `include/tensorview/core/rtc_std.h` only)

hipRTC branch: `<cstddef>` and `<new>` first, then `<utility>`, `<tuple>`, `<array>` inside `#pragma clang force_cuda_host_device begin/end` (the mechanism clang's own `cuda_wrappers/complex` uses), then the remaining headers as before. Two traps found on the way: with `<utility>` first inside the pragma, clang's `cuda_wrappers/bits/c++config.h` device overload of `std::__glibcxx_assert_fail` conflicts ("exception specification in declaration does not match previous declaration"), fixed by reading `<cstddef>` before the pragma; at `c++20`, `<tuple>` pulls in `<new>` and every `operator new`/`delete` overload conflicts with `cuda_wrappers/new` ("__host__ __device__ function 'operator new' cannot overload __device__ function"), fixed by reading `<new>` before the pragma. Commit title 67 characters, `[ROCm]`; message in the patch below (`prose.py` clean, ASCII, AI disclosure, Test Plan, no trailers); `jargon.py --port cumm` clean with 887a68f in the clone.

### Evidence (gfx90a, each run with its own empty `AMD_COMGR_CACHE_DIR`)

- `test/cutest_nvrtc_std.py` unchanged, `std="c++17"`: 62a777d fails (2 errors above); 887a68f passes. The kernel prints 2 (rank), then `tuple_size` 1, 1.000000, 1, then 1.000000 0 1.000000 (val0 after the `std::tie` assignment, val1, `get<0>(tup)`), all as the source implies. The string literal `"tuple_size"` prints as garbage with both headers and also at 62a777d with `c++20`: a pre-existing `tv::printf2` string issue on HIP, not this change (recorded, not fixed).
- Copies of the script with `c++20`: passes at 62a777d and at 887a68f. With `c++14`: fails at both on the script's own C++17 code (`std::is_same_v`, structured bindings), so the header compiles there.
- Runtime-compiled kernels unaffected (`agent_space/std/dump_co.py`, `program.cubin()` per module): the 28 code objects of the test kernels (SIMT f32/f16 GEMM x3 transposes and AmdMfma f16/bf16 GEMM, each in ConstantMemory, KernelAndCPU, Direct; SIMT f32 and AmdMfma f16 sparse conv in ConstantMemory and KernelAndCPU) are byte-identical between the 62a777d and 887a68f headers. They compile at cumm's default `-std=c++14`.
- Full suite at 887a68f (`rm -rf cumm/build test/build cumm/core_cc*.so`, empty cache; working-tree diff = `git diff 62a777d 887a68f`): `CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py` -> **51 passed, 4 skipped** in 202.64 s (skips: the 4 AmdWmma cases, "device has no AmdWmma"; `cutest_nvrtc_std` passed). 66 cache entries.
- Wheel from a clean clone at 887a68f: `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1722408 bytes, sha256 ee013ab62928afa5e22983bdfa01b68faeee443ea2b11cc6e4bf50a5662fc4bb, 253 files, `rocm_prebuilt.txt` gfx90a / 10.2; its `cumm/include/tensorview/core/rtc_std.h` carries the pragma.
- Runtime-only venv (`/var/lib/jenkins/fleet/jobs/mi200-20261208-140736-fix8-cumm-prompt/venv/rtvenv`, rocm/rocm-sdk-core/rocm-sdk-libraries 10.2.0, no devel; wheel force-reinstalled; tests copied out; `env -i`; new empty cache): `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py` -> **15 passed, 2 skipped** (AmdWmma) in 104.57 s; 66 cache entries afterwards.
- Note: hipRTC compiles against the host's libstdc++ (here GCC 14's), so this, like round 3's choice, assumes a host with libstdc++ headers; a runtime-only install on a machine without them was not tested.

### What the review must check (once 887a68f is on the fork)

- That forcing host+device on `<utility>`, `<tuple>`, `<array>` is safe across libstdc++ versions (only GCC 14's was tested) and across `-std` (c++14/17/20 measured with the script; the test kernels at c++14 byte-identical); that `<cstddef>`/`<new>` before the pragma cover clang's wrappers that these headers reach.
- That no NVRTC, nvcc or hipcc build reads the changed branch (`#if defined(__HIPCC_RTC__)` only).
- The pre-existing `tv::printf2` string garbling on HIP (not fixed).
- Items from "Porter round 8" above stand.

### CUDA-side changes in 62a777d..887a68f (for the nvcc check on the mi355 host)

None that a CUDA build reads: the only change is inside `#if defined(__HIPCC_RTC__)` in `include/tensorview/core/rtc_std.h`; the `#else` branch (`#include "nvrtc_std.h"`) is unchanged. Suggested check: header-alone compiles, generated kernels and NVRTC option lists/code/PTX identical to 62a777d; plus the round-8 list above (3d37de3..62a777d).

### The patch (`git am` on 62a777d)

````
From 887a68fc725fb01ba1fb80bb780d4ff78c99d059 Mon Sep 17 00:00:00 2001
From: Jeff Daily <jeff.daily@amd.com>
Date: Tue, 8 Dec 2026 22:56:31 +0000
Subject: [PATCH] [ROCm] Make the standard library device-callable for hipRTC
 kernels

`test/cutest_nvrtc_std.py` compiles its kernel with `std="c++17"` and failed under hipRTC with two errors: no matching function for `std::swap(val0, val01)` ("call to __host__ function from __global__ function") and no viable `operator=` for `std::tie(val0) = std::move(tup3)`. NVRTC has no standard library, so `nvrtc_std.h` supplies device-callable pieces (libcu++ from CUDA 12.6, cumm's own copies before that). hipRTC does not use it: `rtc_std.h` includes the real standard library headers under `__HIPCC_RTC__`, and hipRTC reads the host's libstdc++. clang makes only constexpr functions of a host header callable from device code, and libstdc++ declares `std::swap` and tuple assignment constexpr only from C++20, so at C++14 and C++17 they are host-only. `nvrtc_std.h` cannot simply be used instead. Its CUDA 12.6 branch needs libcu++, which ROCm ships as libhipcxx only in the development package, not in the runtime packages a wheel install uses. Its older branch, cumm's own copies, stops under hipRTC at `'cuda/std/cassert' file not found` (included by `nvrtc/core.h`), and the bodies of `nvrtc/type_traits.h`, `nvrtc/limits.h` and `nvrtc/tuple.h` are compiled only under `__CUDACC_RTC__`.

`rtc_std.h` now includes `<utility>`, `<tuple>` and `<array>` first, inside `#pragma clang force_cuda_host_device begin/end`, the mechanism clang's own CUDA wrapper headers use for `<complex>`: their functions are declared host and device at any `-std`. `<cstddef>` and `<new>` are included before the pragma, because clang's wrappers already add device functions to the configuration header and to `<new>`, and forcing those declarations host and device makes them conflict (an exception specification mismatch on `std::__glibcxx_assert_fail`, and the `operator new` and `operator delete` overloads at C++20). The other headers are unchanged. Only the `__HIPCC_RTC__` branch changes; NVRTC, nvcc and hipcc builds read the same headers as before. The `-std` defaults are unchanged (`c++14`).

This change was written with the help of an AI coding agent (Claude).

Test Plan:
On an MI250X (gfx90a), with ROCm 10.2 from the pip SDK, an editable install and an empty `AMD_COMGR_CACHE_DIR` per run:
```
CUMM_HIP_ARCH_LIST=gfx90a python -m pytest -v -s test/cutest_nvrtc_std.py
```
Before: failed with the two errors above. After: passed. The kernel prints 1 for `tuple_size`, 1.0 for the element, 1 for `is_same_v`, and 1.0 for `val0` after the `std::tie` assignment. The test is unchanged. With the script's `std` changed to `c++20` it passes before and after; with `c++14` it fails before and after on its own C++17 code (`std::is_same_v`, structured bindings).

The 28 code objects of the runtime-compiled kernels the tests build (SIMT f32 and f16 GEMM in three transposes and AmdMfma f16 and bf16 GEMM, each in ConstantMemory, KernelAndCPU and Direct mode; SIMT f32 and AmdMfma f16 sparse convolution in ConstantMemory and KernelAndCPU mode) are byte-identical before and after this change.

The full suite from a clean build:
```
rm -rf cumm/build test/build cumm/core_cc*.so
CUMM_HIP_ARCH_LIST=gfx90a python -m pytest -v test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py
```
51 passed, 4 skipped (the AmdWmma tests; gfx90a has no WMMA).
---
 include/tensorview/core/rtc_std.h | 19 ++++++++++++++-----
 1 file changed, 14 insertions(+), 5 deletions(-)

diff --git a/include/tensorview/core/rtc_std.h b/include/tensorview/core/rtc_std.h
index 33af388..7fe7cc8 100644
--- a/include/tensorview/core/rtc_std.h
+++ b/include/tensorview/core/rtc_std.h
@@ -1,19 +1,28 @@
 // SPDX-License-Identifier: Apache-2.0
 
 // Standard library for runtime-compiled kernels. NVRTC has none, so
-// nvrtc_std.h supplies the parts tensorview uses; hipRTC compiles against
-// the host C++ standard library, so the real headers are used there.
+// nvrtc_std.h supplies the parts tensorview uses, callable from device code.
+// hipRTC compiles against the host C++ standard library, where clang makes
+// only constexpr functions callable from device code, and before C++20
+// std::swap and tuple assignment are not constexpr. Declaring <utility>,
+// <tuple> and <array> host and device gives hipRTC kernels the same parts
+// at any -std. They come first so no other header has included them yet;
+// <cstddef> and <new> go before them, outside the pragma, because clang's
+// wrappers already add device functions to those two.
 #pragma once
 #if defined(__HIPCC_RTC__)
+#include <cstddef>
+#include <new>
+#pragma clang force_cuda_host_device begin
+#include <utility>
+#include <tuple>
 #include <array>
+#pragma clang force_cuda_host_device end
 #include <cassert>
 #include <cmath>
-#include <cstddef>
 #include <cstdint>
 #include <limits>
-#include <tuple>
 #include <type_traits>
-#include <utility>
 #ifndef M_PI
 #define M_PI 3.14159265358979323846
 #endif
-- 
2.56.0
````

## Records 2026-12-08: round 8 reopened for Jeff's rulings (no review held)

Porter round 8 stopped at `ported` (62a777d) with two more items Jeff ruled for the same round still to land: Decision 5 (cutest_nvrtc_std: the hipRTC path gets device-callable standard-library code, patch 887a68f in "Porter round 8" turn 2) and Decision 6 (spconv question 1: `NumericConverter<int8_t, half_t>` on the HIP host pass and the missing cuBLASLt names in the hipBLASLt shim). No review was run; `ported -> reviewing -> changes-requested` was recorded only to reach `porting`, the one route the state table allows, so the same round can finish. The review of 3d37de3..<round 8 tip> happens once, after all three items.

## Porter round 8, continued -- 2026-12-08, linux-gfx90a: 887a68f landed; spconv's two cumm gaps (2bfa685, bcc98fd)

After "Records 2026-12-08: round 8 reopened" put cumm at `changes-requested`, `set-state cumm linux-gfx90a porting` was accepted (lock 2026-12-08T23:04:29Z). 887a68f (the staged patch above; already on top of 62a777d in this clone, the exact tree the addendum validated) was pushed (62a777d..887a68f), `advance-head` run, and `test:cutest_nvrtc_std` moved to `covered`; the addendum's "not pushed" state is superseded. Then Jeff's third item (2026-12-08, spconv question 1, answer a): fill in cumm the two gaps spconv needs, so spconv only drops its two ROCm filters. Fork `moat-port` 887a68f -> **bcc98fd**, 2 commits, plain push, `advance-head cumm bcc98fd5d1147cbc07f18673426c4cf92b1d08ae`. Symptoms from spconv's `port/spconv` notes (round 1 "Interface spconv needs from the cumm port", items 1 and 2; review 1 question 2).

| sha | title | item |
|---|---|---|
| 2bfa685 | [ROCm] Convert f16 to int8 in the HIP host pass | 1 |
| bcc98fd | [ROCm] Map the cuBLASLt matmul API to hipBLASLt | 2 |

### 1. `NumericConverter<int8_t, half_t>` in the HIP host pass (2bfa685)

Cause: the int8 epilogue (`LinearCombination` with an int8 output) is host and device, so the HIP host pass instantiates the converter; the HIP specializations sit under `__HIP_DEVICE_COMPILE__`, the host branch (`#elif !defined(__CUDACC_RTC__)`) has `int8_t <- float` only, and the generic `static_cast<int8_t>(half_t)` is ambiguous under clang. The existing `test_float_to_int8` never saw it because its kernel hides the host pass (`#if defined(TV_DEVICE_COMPILE)`). Fix: in that host branch, under `#if defined(__HIPCC__)`, `NumericConverter<int8_t, half_t>` for round_to_nearest and round_toward_zero via `HipHostFloatToInt8Saturate` (NaN -> 0, clamp to [-128, 127], trunc then ties-to-even by hand, so independent of `fesetround`, which the host float converters change globally). Same results as the device pass (`HipFloatToInt8Saturate`) and CUDA's `cvt.{rni,rzi}.sat.s8.f32`.

Tests: new `test_tensorview_gpu.py::test_half_to_int8_host_and_device` (separately built module; a `TV_HOST_DEVICE_INLINE` helper converting 32 values in a kernel and on the host: NaN, +-inf, +-0, ties 0.5..3.5, 126.5, 127.5, -127.5, -128.5, saturation to +-65504, f16 underflow 6e-8; both compared with numpy). `test_conv.py::test_int8_inference_conv` parametrized `comp` in {f32, f16}: f32 draws the same data as before (`integers(-8, 9)`, bias `integers(-80, 81)`, NaN scale); f16 uses inputs in [-2, 2] and biases in quarter steps up to +-150, so every product and every unsaturated sum is exact in f16 (checked: max |acc| 127; of 6336 outputs 446 saturate high, 781 low, 861 in-range ties). Before (fix stashed): the converter test and `[f16]` fail to build with `numeric_convert.h:74:12: error: ambiguous conversion for static_cast from 'const source_type' (aka 'const tv::half_t')`, `[f32]` passes; after: all pass.

### 2. cuBLASLt names for hipBLASLt (bcc98fd)

Names spconv's `SimpleExternalSpconvMatmul` uses (counted from `spconv/csrc/sparse/convops.py` at spconv a91b921): `CUDA_R_{16F,32F,32I,8I,32U}`, `CUBLAS_COMPUTE_{16F,32F,32I}`, `cublasOperation_t`, `CUBLAS_OP_N/T`, `CUBLAS_STATUS_{SUCCESS,NOT_SUPPORTED}`, `cublasLtMatmul`, `...AlgoGetHeuristic`, `...Desc{Create,Destroy,SetAttribute}`, `cublasLtMatmulDesc_t`, `...HeuristicResult_t`, `...Preference{Create,Destroy,SetAttribute}`, `cublasLtMatmulPreference_t`, `cublasLtMatrixLayout{Create,Destroy}`, `cublasLtMatrixLayout_t`, `CUBLASLT_MATMUL_DESC_TRANSA/B/C` (TRANSC only in commented-out code; hipBLASLt has none, not mapped), `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`, plus `build_meta.add_libraries("cublasLt")`. Two traps: HIP defines no `CUDART_VERSION`, so spconv's `#if CUDART_VERSION >= 11000` takes the CUDA 10 two-argument `cublasLtMatmulDescCreate(desc, type)`; and `-lcublasLt` must resolve.

The change: `include/tensorview/hip/shim/cublasLt.h` maps the data types, compute types, operations, status codes, descriptor types and functions to hipBLASLt (all names checked present in the 10.2 headers), with `cublasLtMatmulDescCreate` as two inline overloads: the CUDA 11 form forwards to `hipblasLtMatmulDescCreate`; the CUDA 10 form maps the one type to compute 16F/32F/64F/32I and passes it as scale type (the pairs spconv's CUDA 11 branch picks for f16/f16/f16 and the f32-scaled cases), else `HIPBLAS_STATUS_NOT_SUPPORTED`. New `include/tensorview/hip/link/libcublasLt.so`, a GNU ld script `INPUT(-lhipblaslt)` (force-added; `*.so` is gitignored), on the library path through `CUDALibs` on HIP (`TENSORVIEW_HIP_LINK_PATH` in `cumm/common.py`); the wheel copies `include/`, so it ships as `cumm/include/tensorview/hip/link/libcublasLt.so` (checked in the bcc98fd wheel).

Test: new `test/test_cublaslt.py` (separately built class with `add_libraries("cublasLt")` and `#include "cublasLt.h"`, only cuBLASLt names, workspace 0 like spconv): 133x70x96 row-major matmul on the GPU, B plain or transposed, f16->f16 (16F compute and scale), f32->f32, f16->f32, each with the CUDA 11 form and (HIP only) the CUDA 10 form, against numpy: 12 passed. Inputs through `gpu_utils.gen_data`: with raw uniform f16 inputs the four f16->f32 cases missed by 5.26e-05/5.36e-05 (93-104 of 9310 elements), the gfx90a f16 MFMA subnormal flush of item 1 of round 8, inside hipBLASLt this time; with subnormal-free inputs all pass. The module is NEEDED `libhipblaslt.so.1` (RUNPATH the SDK lib). Before: with the old shim, `'CUDA_R_16F' was not declared`, `'CUDA_R_32F' ...`, `'cudaDataType_t' ...`; with the new shim but no linker script, `/usr/bin/ld: cannot find -lcublasLt`.

### Scratch spconv build (own job directory, nothing committed)

`git clone -b moat-port https://github.com/AMD-Ecosystem/spconv <job>/scratch-spconv` (a91b921, push URL `DISABLED`); in that copy only: `spconv/core.py` adds `"s8,s8,s8,s32,f16"` to `IMPLGEMM_SIMT_INT8_PARAMS`, `spconv/build.py` drops the `SimpleExternalSpconvMatmul` filter line, and `spconv/__version__.py` written (setup.py generates it). JIT build with the editable cumm at bcc98fd (`PYTHONPATH=<scratch>`, `import spconv`): 520 ninja steps, 0 errors, including all five `SimpleExternalSpconvMatmul` units and the `SimtDP4A_s8s8s8s32f16` kernels; `core_cc` NEEDED `libamdhip64.so.7`, `libhiprtc.so.7`, `libhipblaslt.so.1`. Loaded: `spconv.core_cc.csrc.sparse.convops.SimpleExternalSpconvMatmul` present; `ConvMainUnitTest.get_all_conv_algo_desp()` 276 descriptors, 8 of them `SimtDP4A_s8s8s8s32f16...`. Not run here: spconv's tests or the matmul class on the GPU (no torch in this venv), libspconv/gencode, the example program.

### What spconv must change to drop its filters

1. `spconv/build.py`: delete `cus = [c for c in cus if not isinstance(c, SimpleExternalSpconvMatmul)]` and its comment under `if CUMM_HIP_BUILD:` (keep `get_hip_build_kwargs()` and `std="c++17"`). In `SimpleExternalSpconvMatmul` (`spconv/csrc/sparse/convops.py`), link hipBLASLt by name on ROCm: `self.build_meta.add_libraries("hipblaslt" if CUMM_HIP_BUILD else "cublasLt")` (Jeff's Decision 10, 2026-12-08: cumm ships no `libcublasLt.so`; corrected in place 2026-12-09, after 6e71d50 removed bcc98fd's linker script). The rest of the class, its `cublasLt.h` include and its `CUDART_VERSION` branches, needs no change.
2. `spconv/core.py`: add `"s8,s8,s8,s32,f16"` to the `IMPLGEMM_SIMT_INT8_PARAMS` dtype list and drop the comment that says it is left out.
3. Depend on cumm at 6e71d50 or later (the mappings are from bcc98fd; 6e71d50 removed the linker script, so the `hipblaslt` name in step 1 is required). `depends_on` stays `cumm`; the wheel's `cumm-rocm102>=0.8.2` does not express the head.
4. Not covered by this round, for spconv's own round: `spconv/gencode/__main__.py` also drops the class on ROCm (libspconv). pccm's CMake export writes `target_link_libraries(<lib> PRIVATE ... cublasLt ...)` without library directories, so libspconv's HIP CMake fragment would need `<cumm include>/tensorview/hip/link` and the ROCm lib directory as link directories (or link `hipblaslt` itself) before that filter can go; and the example program's Native branch then needs a run. spconv's owed surface items `lib:hipblaslt-matmul`, `descriptors:int8-simtdp4a`, `example:main` stay spconv's to close with GPU evidence. **Ruled 2026-12-08 (Jeff Daily, Decision 11): libspconv's CMake link path belongs to spconv's round, not cumm's.** With no linker script in cumm, that fragment links `hipblaslt` by name too.

### Final measurements at bcc98fd (gfx90a)

    rm -rf cumm/build test/build cumm/core_cc*.so    # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    65 passed, 4 skipped, 2 warnings in 229.09s

65 = the 51 of 887a68f + `test_int8_inference_conv[f16]` + `test_half_to_int8_host_and_device` + 12 `test_cublaslt_matmul`. Skips (4), each "device has no AmdWmma": `test_conv.py:377`, `test_gemm.py:257`, `test_nvrtc_gemm.py:136` x2. Warnings: ccimport's locale deprecation, numpy's overflow-in-cast in `test_float_to_int8`'s reference. 72 comgr cache entries. Tree clean at bcc98fd during the run.

Wheel (clean clone at bcc98fd, `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx90a pip wheel . --no-build-isolation --no-deps`): `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1723876 bytes, sha256 96a1e39cc867b6ad5c26d63a8064a8ccacc6e2394182116207fa91d2f9dd1a3a, 254 files (the new one is the linker script), `rocm_prebuilt.txt` gfx90a / 10.2. Runtime-only venv (`$FLEET_VENV/rtvenv`, no devel, wheel force-reinstalled, tests copied out, `env -i`, new empty cache): `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py` -> **15 passed, 2 skipped** (AmdWmma) in 104.52 s, 66 cache entries. (The two new compile-time tests need the development files, so they are not in the runtime-only set.)

Checks: `jargon.py --port cumm` clean; `prose.py` clean on both messages; titles 47 and 47 characters, `[ROCm]`; AI disclosure; no trailers; ASCII. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at bcc98fd.

### What the review must check

- 62a777d..bcc98fd: 887a68f (as in the addendum above), 2bfa685, bcc98fd.
- 2bfa685: the host converters' results equal the device pass and `cvt.{rni,rzi}.sat.s8.f32` (NaN 0, saturation, ties to even, round toward zero), independent of the floating-point environment; scope `#if defined(__HIPCC__)` inside the host branch only; the f16 conv reference argument (exact products, saturating sums only round). The f16 epilogue's NaN behavior is not tested (the f16 case has no NaN scale; CUDA's half `maximum` with NaN was not measured).
- bcc98fd: each macro maps to the hipBLASLt name with the same meaning (enum values differ, so code must not hard-code cuBLASLt numbers); the CUDA 10 `cublasLtMatmulDescCreate` form's compute-type choice; the linker script approach (GNU ld and lld read it; no Windows equivalent, `platform:windows` owed); `CUDALibs` now adds a second library path on HIP for every consumer (harmless unless `-lcublasLt` is asked for, but visible).
- Questions for Jeff: whether shipping a file named `libcublasLt.so` (a linker script) in the ROCm wheel is acceptable, versus asking spconv to link `hipblaslt` by name on HIP (a one-line spconv change). And whether to extend the same alias to libspconv's CMake path in cumm (pccm's CMake export drops library paths) or leave it to spconv's round.

### CUDA-side changes in 887a68f..bcc98fd (for the nvcc check on the mi355 host)

- `include/tensorview/gemm/math/numeric_convert.h`: new code only inside `#if defined(__HIPCC__)` within the existing host branch; nvcc defines `__CUDACC__`, not `__HIPCC__`, so the CUDA host and device passes see the file as before.
- `include/tensorview/hip/shim/cublasLt.h` and `include/tensorview/hip/link/libcublasLt.so`: HIP-only directories (the shim is on the include path only for HIP builds; the link directory only through the HIP branch of `CUDALibs`).
- `cumm/common.py`: new module constant `TENSORVIEW_HIP_LINK_PATH`; one line in the `if CUMM_HIP_BUILD:` branch of `CUDALibs`.
- Tests that also run on CUDA: `test_int8_inference_conv` is now parametrized (`[f32]` the old case with the same data; `[f16]` new, SimtDP4A int8 inference with an f16 epilogue, also exercises CUDA's `cvt` path); `test_half_to_int8_host_and_device` (new; on CUDA it uses the CUDA device specializations and, for the host loop, the generic `static_cast`, which nvcc's host compiler accepted upstream; worth running); `test_cublaslt.py` (new; on CUDA it links the real cuBLASLt; the CUDA 10 form is skipped).
- Suggested check: header-alone compiles of `numeric_convert.h`, generated GEMM/conv kernel text and nvcc command lines identical to 887a68f for the existing lists; compile (and on an NVIDIA GPU, run) the three tests above.

## Records 2026-12-08: round 8 reopened again for Jeff's Decisions 8 and 9 (no review held)

Round 8 stopped at `ported` (bcc98fd) after its third part. Jeff ruled two more items for the same round: Decision 8 (the hipRTC release probe reports through `#pragma GCC error` so `HIPRTC_COMPILE_OPTIONS_APPEND=-w` cannot hide it) and Decision 9 (the ROCm wheel requires `rocm[libraries]==<major>.<minor>.*`, stamped from the ROCm used, as review question 1 recommended). `ported -> reviewing -> changes-requested` recorded only to reach `porting`; the single review of the round follows.

## Porter round 8, part 4 -- 2026-12-08, linux-gfx90a: probe survives -w (8186e72); wheel requires its ROCm runtime (33d8200)

After "Records 2026-12-08: round 8 reopened again", `set-state cumm linux-gfx90a porting` (lock 2026-12-08T23:37:01Z). Two items Jeff Daily ruled 2026-12-08, one commit each. Fork `moat-port` bcc98fd -> **33d8200**, plain push, `advance-head cumm 33d82001e4054f77a0c5137343bb5ba676175fcd`.

| sha | title | item |
|---|---|---|
| 8186e72 | [ROCm] Read hipRTC's release from an error, not a warning | the `HIPRTC_COMPILE_OPTIONS_APPEND=-w` limitation (review of round 7, question 2) |
| 33d8200 | [ROCm] Require the ROCm runtime packages in the ROCm wheel | Decision 9 (first 2026-12-08 review, question 1) |

### 8186e72: probe through `#pragma GCC error`

Measured first (`agent_space/pw/variants.py`: the three probe forms straight through the bound 10.2 `libhiprtc`, fresh process and empty comgr cache each): `#pragma message` reads 7.17.26434 unset and with `-Werror`, nothing with `-w` or `-Wno-#pragma-messages` (rc 0, ~540 ms); `#pragma GCC error` reads 7.17.26434 under all four (rc 6, ~100 ms); `static_assert(false, ...)` reads it under all four (rc 6, ~525 ms). `#pragma GCC error` chosen (survives and is cheapest: the error ends the compile before code generation). The image's 10.1 `libhiprtc` reads 7.16.26385 through it, with and without `-w`.

Change: `cumm/common.py` `_HIPRTC_VERSION_SRC` uses `#pragma GCC error` with the same text, plus a comment; compile result still ignored (now always rc 6), `lru_cache` kept, mismatch and "didn't report" error texts unchanged. Python only.

Evidence (`agent_space/pw/probe.py` via `run.sh`, each setting in fresh processes with its own empty `AMD_COMGR_CACHE_DIR`, cold then warm; logs `before.log` = bcc98fd's `common.py`, `after.log`):

| `HIPRTC_COMPILE_OPTIONS_APPEND` | before: probe / runtime GEMM | after: probe / runtime GEMM |
|---|---|---|
| unset | 71726434 / OK | 71726434 / OK |
| `-w` | None, "didn't report" / fails with that error | 71726434 / OK |
| `-Wno-#pragma-messages` | None / fails | 71726434 / OK |
| `-Werror` | 71726434 / fails (`float8.h`) | 71726434 / fails (`float8.h`) |

Forced mismatch (runtime version lowered by one after `cache_clear`): after, in all four settings, the unchanged "hipRTC (...libhiprtc.so.7) is from HIP 7.17.26434, but the HIP runtime cumm uses (...) is from HIP 7.17.26433 ..." error; before, the same unset and with `-Werror`, the "didn't report" error with `-w`/`-Wno-#pragma-messages`. `CacheInfo` misses=1 per process, hits=1 on the second call. Tests `test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc cutest_nvrtc_std.py`, fresh cache each: with `-w` and with `-Wno-#pragma-messages`, before 12 failed, 1 passed, 2 skipped; after **13 passed, 2 skipped** (103.9 s, 104.3 s).

**`-Werror` finding (not changed, for Jeff):** with `HIPRTC_COMPILE_OPTIONS_APPEND=-Werror` every cumm runtime compile fails before and after this change, on upstream's `include/tensorview/gemm/dtypes/float8.h` (unchanged from upstream main): 4 errors `identifier '_fe4m3' preceded by whitespace in a literal operator declaration is deprecated [-Werror,-Wdeprecated-literal-operator]` (and `_fe5m2`), from `operator "" _fe4m3(...)`. The probe itself reads the version under `-Werror`. Fixing it means editing a shared header (`operator""_fe4m3`), which changes the CUDA source text; left alone because this item's CUDA change is "none".

Probe cost (first call in a process, `_hiprtc_hip_version` timed directly, gfx90a): before 464.1-477.0 ms with an empty cache and 35.7-37.4 ms warm; after 29.7-30.8 ms both cold and warm (a probe-only run leaves only an empty `llvmcache.timestamp` in a new cache directory: the failed compile caches no code object). Round 7's figures: gfx1100 340.5-342.0 ms cold / 24.9-25.5 ms warm; the round-7 review on gfx942 289-294 ms / 22.8-23.5 ms.

Full suite at 8186e72 (`rm -rf cumm/build test/build cumm/core_cc*.so`, empty cache, the eight test files of part 3): **65 passed, 4 skipped** (AmdWmma x4) in 230.22 s, 70 cache entries; the diff under test equals the committed change.

### 33d8200: `Requires-Dist: rocm[libraries]==<major>.<minor>.*`

Change: `setup.py` appends `rocm[libraries]=={}.{}.*` formatted from `CUMM_ROCM_BUILD_VERSION` (the value the name's `-rocm{}{}` uses, read from the build root's `include/rocm-core/rocm_version.h`) when `CUMM_HIP_BUILD`; README's runtime-only sentence says the wheel requires its release's `rocm[libraries]`. Metadata checks (`setup.py egg_info` in a copy): ROCm 10.2 build -> `cumm-rocm102` + `rocm[libraries]==10.2.*`; `ROCM_PATH` = the image's 10.1 devel root -> `cumm-rocm101` + `rocm[libraries]==10.1.*`; `CUMM_ROCM=0` (CPU-only) -> `cumm` with the previous list (pccm, pybind11, fire, numpy, sympy, contextvars). CUDA wheels take the same branch as CPU-only (not built here; for the mi355 check).

Wheel (clean clone at 33d8200, `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx90a pip wheel . --no-build-isolation --no-deps`): `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1724049 bytes, sha256 1220e1aff710e9847743361fb32f79682687227546b92270da9f6ea2c1648205, 254 files; METADATA `Name: cumm-rocm102`, ..., `Requires-Dist: rocm[libraries]==10.2.*`.

Install alone: a fresh venv `$FLEET_VENV/rtvenv2` (`/usr/bin/python3.11 -m venv`, no ROCm package in it), then one install of the wheel and pytest with `--index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple` -> rocm 10.2.0, rocm-sdk-core 10.2.0, rocm-sdk-libraries 10.2.0 pulled by the requirement (no devel: `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, pytest 9.2.0. Under `env -i` (PATH = that venv's bin, /usr/bin, /bin; tests copied out): `cumm.__file__` in that venv, `CUMM_ROCM_PATH` None, build version (10, 2), prebuilt archs ['gfx90a'], device gfx90a, hipRTC include `<rtvenv2>/.../_rocm_sdk_core/include`. With a new empty cache: `pytest -v test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py` -> **15 passed, 2 skipped** (AmdWmma) in 104.74 s, 64 cache entries. This is also the runtime-only proof for 8186e72's probe (same wheel).

33d8200's commit message has the Test Plan commands but not these figures (the commit was made before the install proof; no amend): add the figures at the squash.

Checks: `jargon.py --port cumm` clean; `prose.py` clean on both messages; titles 57 and 58 characters, `[ROCm]`; AI disclosure; no trailers; ASCII; `git status --porcelain --untracked-files=no` empty at 33d8200.

### What the review must check

- bcc98fd..33d8200: 8186e72 (`cumm/common.py`, probe text and comment only) and 33d8200 (`setup.py`, README).
- 8186e72: the probe reads the right release under all four option settings and for both releases; the compile result is ignored by design (always rc 6 now); the `-Werror` row fails for an unrelated pre-existing reason (`float8.h`), recorded above for Jeff. The round-7 review's two other known limitations: the comgr limitation is unchanged; "`lru_cache` caches a `None`" is unchanged.
- 33d8200: the requirement uses the build root's version (the same value as the name), `==X.Y.*` admits patch releases only; a source install (`pip install -e .` without `--no-deps`) on a host with a different ROCm now pulls `rocm[libraries]` of the build root's version as well. The requirement is only installable from the ROCm package index (PyPI has no `rocm` 10.2), which the README's TheRock instructions already use.
- Still open for Jeff from part 3: the `libcublasLt.so` linker script in the ROCm wheel, and cumm covering libspconv's CMake link path. New: the `-Werror` + `float8.h` finding.
- PR-body squash list additions: 33d8200's message needs its figures.

### CUDA-side changes in bcc98fd..33d8200 (for the nvcc check on the mi355 host)

- 8186e72: none. Python inside `_hiprtc_hip_version`'s source constant, reached only from `get_hiprtc_hip_include` under `CUMM_HIP_BUILD`.
- 33d8200: `setup.py` appends to `REQUIRED` only when `CUMM_HIP_BUILD`; a CUDA wheel's metadata should equal bcc98fd's (check `Requires-Dist` of `cumm-cu128`). README text only otherwise.

## Records 2026-12-08: round 8 reopened for Jeff's Decisions 10 and 11 (no review held)

Jeff ruled: no `libcublasLt.so` linker script in the ROCm wheel (spconv links `hipblaslt` by name on ROCm, Decision 10), and libspconv's CMake link path belongs to spconv's next round, not cumm (Decision 11). `ported -> reviewing -> changes-requested` recorded only to reach `porting` for the Decision 10 commit.

## Porter round 8, part 5 -- 2026-12-09, linux-gfx90a: no libcublasLt.so in the wheel (6e71d50)

After the third "round 8 reopened" records commit, `set-state cumm linux-gfx90a porting` (lock 2026-12-09T00:00:28Z). Jeff Daily's rulings of 2026-12-08 on part 3's two questions:
- **Decision 10:** do not ship a file named `libcublasLt.so` in the ROCm wheel. Remove bcc98fd's `hip/link/` linker script and the `CUDALibs` line, keep the `cublasLt.h` name mappings, and link hipBLASLt by name on HIP (cumm's `test_cublaslt.py` here; spconv in its own round).
- **Decision 11:** libspconv's CMake link path goes to spconv's round. Both are recorded in "What spconv must change to drop its filters" above (corrected in place).

Fork `moat-port` 33d8200 -> **6e71d50**, 1 commit on top (no history rewrite), plain push, `advance-head cumm 6e71d5047a1d79836fdb29f1df40a3b2b27a5374`.

| sha | title |
|---|---|
| 6e71d50 | [ROCm] Link hipBLASLt by name instead of a libcublasLt.so script |

Change: `git rm include/tensorview/hip/link/libcublasLt.so`; `cumm/common.py` loses `TENSORVIEW_HIP_LINK_PATH` and the `libpaths.append` line in `CUDALibs` (against 887a68f, `cumm/common.py` now differs only by 8186e72's probe); `test/test_cublaslt.py` uses `add_libraries("hipblaslt" if CUMM_HIP_BUILD else "cublasLt")` and a docstring without "the cublasLt library name". `cublasLt.h` unchanged.

Evidence (gfx90a, empty `AMD_COMGR_CACHE_DIR` each):
- **`test_cublaslt.py`:** after `rm -rf test/build/test_cublaslt`, **12 passed**. The module's `build.ninja` links `-lamdhip64 -lhipblaslt`, and it is NEEDED `libhipblaslt.so.1`.
- **Full suite** (clean build, eight test files): **65 passed, 4 skipped** (AmdWmma x4) in 229.05 s, 70 cache entries. The suite ran on the staged change; the commit message carries the figures.
- **Wheel** (clean clone at 6e71d50): `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1723618 bytes, sha256 50ddbb5bc5a1d554da3455a51aa4bfe8bbf613b923ad753b43d509316dbf829c, 253 files. It holds 0 `libcublasLt*` files and 0 `hip/link` entries; `cumm/include/tensorview/hip/shim/cublasLt.h` is present; `Requires-Dist: rocm[libraries]==10.2.*`.
- **Runtime-only venv:** `$FLEET_VENV/rtvenv2` (made by part 4's install-alone proof), wheel force-reinstalled. It has no `libcublasLt*` under `cumm/`. Run under `env -i` with tests copied out and a new empty cache: the runtime-compilation set (`test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py`) gives **15 passed, 2 skipped** (AmdWmma) in 104.27 s, 64 cache entries.
- **Scratch spconv** (own job directory, part 3's copy plus step 1's line in `SimpleExternalSpconvMatmul`, nothing committed): relinked against cumm 6e71d50 in one ninja step, with `-lamdhip64 -lhipblaslt -lhiprtc` and no `-lcublasLt`. `core_cc` is NEEDED `libhipblaslt.so.1`. Loaded: `SimpleExternalSpconvMatmul` present, 276 conv descriptors, 8 `SimtDP4A_s8s8s8s32f16`.

Checks: `jargon.py --port cumm` clean; `prose.py` clean; title 64 characters, `[ROCm]`; AI disclosure; no trailers; ASCII; `git status --porcelain --untracked-files=no` empty at 6e71d50.

### What the review must check

- 62a777d..6e71d50 as a whole: bcc98fd plus 6e71d50 leave the `cublasLt.h` mappings and `test_cublaslt.py` (linking `hipblaslt` on HIP, `cublasLt` on CUDA), and no linker script or extra library path. Review bcc98fd's linker-script paragraph as superseded; its commit message describes the script, so it goes on the squash list (it is history now).
- Part 4's items stand (8186e72, 33d8200).
- Still open for Jeff: the `-Werror` + upstream `float8.h` finding (part 4).
- PR-body squash list additions: bcc98fd's message describes the removed linker script; 33d8200's message needs its figures.

### CUDA-side changes in 33d8200..6e71d50 (for the nvcc check on the mi355 host)

None in cumm proper: the removed file and the removed `CUDALibs` line were HIP-only. `test/test_cublaslt.py` on CUDA still links `cublasLt` (the expression picks it when `CUMM_HIP_BUILD` is False). Worth compiling and running there, as part 3 listed.

## Records 2026-12-08: round 8 reopened for Jeff's Decision 21 (no review held)

Jeff ruled the `-Werror` / `float8.h` literal-operator respelling into round 8 (unprefixed shared-code commit). `ported -> reviewing -> changes-requested` recorded only to reach `porting`.

## Porter round 8, part 6 -- 2026-12-09, linux-gfx90a: float8 literal operators (83faea2), last item of round 8

After the fourth "round 8 reopened" records commit, `set-state cumm linux-gfx90a porting` (lock 2026-12-09T00:19:06Z). Jeff Daily's Decision 21 (2026-12-08): fix the `-Werror` failure found in part 4. Fork `moat-port` 6e71d50 -> **83faea2**, one commit with no `[ROCm]` prefix (shared code), plain push, `advance-head cumm 83faea262f09c645dd6a58d52a3eff9de99debc3`.

**Change.** `include/tensorview/gemm/dtypes/float8.h`: the four literal-operator declarations become `operator""_fe4m3` and `operator""_fe5m2`, spelled without the space (lines 1140-1155).

**Grep of `include/` and `cumm/` for `operator ""` followed by a space and an identifier.** The other hits are not live:
- the commented-out `_bf16`, `_hf` and `_tf32` operators in `bfloat16.h`, `half.h` and `tf32.h`;
- the vendored nlohmann `json.hpp` 3.11.3. It already spells `operator ""_json` and keeps the spaced form only in an `#else` for GCC older than 4.9, which cannot parse the unspaced form. A TU including it gives no warning with clang `-Wdeprecated-literal-operator`.

Left unchanged. `float8.h` is included only under `TV_HARDWARE_ACC_CUDA` (`dtypes/all.h`), which `-DTV_ENABLE_HARDWARE_ACC` sets.

**Evidence** (gfx90a, empty `AMD_COMGR_CACHE_DIR` per run):
- **Runtime-compilation tests** (`test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc cutest_nvrtc_std.py`), before = 6e71d50's header:

  | `HIPRTC_COMPILE_OPTIONS_APPEND` | before | after |
  |---|---|---|
  | `-Werror` | 12 failed, 1 passed, 2 skipped (24 `_fe4m3` and 24 `_fe5m2` errors: `identifier '_fe4m3' preceded by whitespace in a literal operator declaration is deprecated [-Werror,-Wdeprecated-literal-operator]`) | **13 passed, 2 skipped** |
  | unset | 13 passed, 2 skipped | **13 passed, 2 skipped** |

- **Literal behavior:** a program using `1.5_fe4m3`, `2_fe5m2` and `0.375_fe5m2` (`-DTV_ENABLE_HARDWARE_ACC`) compiles with g++ 13.3 (host) and with amdclang++ (`-x hip --offload-arch=gfx90a -Werror=deprecated-literal-operator`). Types are `tv::float_e4m3_t` and `tv::float_e5m2_t`; both builds print `1.5 2 0.375`.
- **Full suite** (clean build): **65 passed, 4 skipped** (AmdWmma x4) in 230.51 s, 70 cache entries. It ran on the staged change.
- **Wheel** (clean clone at 83faea2): 1723604 bytes, sha256 134091d8abe7ffc4ba3e11bde7f05bce578c747d41e0f292e9cefe423271c0b2, 253 files, 0 `libcublasLt*`. Its `float8.h` has the 4 new spellings; `Requires-Dist: rocm[libraries]==10.2.*`.
- **Runtime-only venv** (`$FLEET_VENV/rtvenv2`, wheel force-reinstalled, `env -i`, tests copied out, new empty cache each): the 15-test runtime set gives **15 passed, 2 skipped** (AmdWmma) unset, and **15 passed, 2 skipped** with `HIPRTC_COMPILE_OPTIONS_APPEND=-Werror`. 64 cache entries each.

**Checks.** `jargon.py --port cumm` clean; `prose.py` clean; title 50 characters, no prefix; AI disclosure; no trailers; ASCII; tree clean at 83faea2.

## What the review must check: rounds 8 and 9, 3d37de3..5d42823 (all in one place)

Fork `moat-port` 3d37de3 -> 5d42823: 10 commits on top, no rewrite. 16 files changed, +555/-35. Every commit was validated on gfx90a (MI250X); the per-part sections above hold the evidence. Round 9 (5d42823) is the fix for the one finding of "Review 2026-12-09"; the review of round 9 needs to read only 83faea2..5d42823 plus items 7 and 9 below.

| sha | title | ruling |
|---|---|---|
| 91e2a25 | [ROCm] Keep f16 test inputs out of the subnormal range on HIP | item 1 |
| 62a777d | [ROCm] Leave out kernels over the 64 KiB HIP shared memory limit | item 2 |
| 887a68f | [ROCm] Make the standard library device-callable for hipRTC kernels | Decision 5 |
| 2bfa685 | [ROCm] Convert f16 to int8 in the HIP host pass | Decision 6 (spconv q1a) |
| bcc98fd | [ROCm] Map the cuBLASLt matmul API to hipBLASLt | Decision 6 |
| 8186e72 | [ROCm] Read hipRTC's release from an error, not a warning | -w limitation ruling |
| 33d8200 | [ROCm] Require the ROCm runtime packages in the ROCm wheel | Decision 9 |
| 6e71d50 | [ROCm] Link hipBLASLt by name instead of a libcublasLt.so script | Decision 10 |
| 83faea2 | Spell the float8 literal operators without a space | Decision 21 |
| 5d42823 | [ROCm] Require the ROCm runtime only in wheels built with the pip SDK | finding 1 of "Review 2026-12-09" |

### Per change

1. **91e2a25 (tests only).**
   - f16 subnormals are zeroed in `gen_data` on all HIP targets, not only gfx90a. Is that the right scope?
   - No tolerance changed.
   - `run_gemm_case` draws the same values on CUDA (identity checked for f16/f32/bf16).
2. **62a777d.**
   - On HIP, `GemmAlgoParams.skipped()` drops kernels over 64 KiB, so every generator does; conv reaches it through the `kernel_smem_size` override, which builds the conv kernel.
   - `GemmMainUnitTest` and `ConvMainUnitTest` filter directly passed lists and raise if nothing fits.
   - The fixed 64 KiB is the floor HIP grants per block; gfx950/gfx1250 have more LDS, which is not used.
   - Cost: spconv's list construction goes from 0.3 s to 3.5 s on HIP (920 kernel builds). Acceptable, or compute the size more cheaply?
   - A failed `cudaFuncSetAttribute` check also failed the next kernel in the process. Not changed; now unreachable for over-limit kernels.
3. **887a68f.**
   - `#pragma clang force_cuda_host_device` around `<utility>`, `<tuple>` and `<array>` in the `__HIPCC_RTC__` branch only, with `<cstddef>` and `<new>` before it.
   - Safe across libstdc++ versions? Only GCC 14's was tested.
   - Across `-std`: c++14/17/20 were measured; the 28 runtime code objects are byte-identical.
   - Pre-existing `tv::printf2` string garbling on HIP: not fixed.
   - hipRTC depends on the host's libstdc++ headers.
4. **2bfa685.**
   - HIP host-pass `NumericConverter<int8_t, half_t>` under `#if defined(__HIPCC__)`: NaN gives 0, saturation, ties to even or toward zero, independent of `fesetround`.
   - The f16 int8-inference conv reference is exact (products exact; only sums that saturate round).
   - The f16 epilogue's NaN behavior is not tested.
5. **bcc98fd + 6e71d50 (read together).**
   - Each `cublasLt.h` macro maps to the hipBLASLt name with the same meaning (enum values differ).
   - The CUDA 10 `cublasLtMatmulDescCreate` form, reached because HIP has no `CUDART_VERSION`, picks the compute type for the given data type.
   - TRANSC is not mapped.
   - After 6e71d50 there is no linker script and no extra library path; HIP consumers link `hipblaslt` by name (cumm's `test_cublaslt.py` does).
   - bcc98fd's message describes the removed script (squash list).
6. **8186e72.**
   - The `#pragma GCC error` probe reads the right release under unset, `-w`, `-Wno-#pragma-messages` and `-Werror`, for 10.2 and 10.1.
   - The compile result is ignored (always rc 6); the cache is per library; the mismatch error is unchanged.
   - Cost went from about 470 ms to 30 ms cold, and from 36 ms to 30 ms warm.
   - Still known limitations: comgr's own release is unchecked (`cumm-hiprtc-comgr-release-unchecked`), and the `lru_cache` keeps a `None`.
7. **33d8200.**
   - `Requires-Dist: rocm[libraries]==X.Y.*` comes from the same `rocm_version.h` value as the `rocmXY` name. CPU-only and CUDA requirement lists are unchanged.
   - Narrowed by 5d42823 (item 9): only a build from the pip SDK root carries the requirement.
   - The message lacks its figures (squash list).
8. **83faea2.**
   - Meaning unchanged; `-Werror` runtime compiles now pass.
   - The grep's other hits are deliberately untouched (comments; `json.hpp`'s old-GCC branch).
9. **5d42823 (round 9).**
   - `CUMM_ROCM_FROM_PIP_SDK` is true when the resolved build root is named `_rocm_sdk_devel` (found by `rocm_sdk`, or named by `ROCM_PATH`/`HIP_PATH`, including another environment's pip SDK such as the image's 10.1); only then does `setup.py` append `rocm[libraries]==X.Y.*`.
   - Any other root (classic layout via `ROCM_PATH`/`HIP_PATH`, `/opt/rocm`) gives the pre-33d8200 requirement list; the wheel name still follows the root's version.
   - Measured: metadata matrix of 8 cases before/after; the README's editable source install from a classic 7.2-labelled root fails before (`No matching distribution found for rocm==7.2.*`) and installs after; classic-root wheels (10.2 and 7.2 labels) have no ROCm requirement; the pip SDK wheel keeps `rocm[libraries]==10.2.*`, installs alone with the 10.2 runtime and passes the 15-test runtime set with an empty cache; full suite 65 passed, 4 skipped.
   - Not reproduced: an isolated build where `/opt/rocm` exists (this host has none and `/opt` is shared); same code path as the classic-root cases.
   - Is the directory-name test the right identification, against comparing with `rocm_sdk path --root`? Answered by "Review 2026-12-09, round 9": keep the directory-name test.
10. **Records.** `surface.json` (`generator:launch-smem`, `test:cutest_nvrtc_std` covered; `test:math` scoped out; `platform:windows` owed), review question 1 answered, Decisions 10/11 and the spconv change list.

### Open for Jeff after this round

- The CUDA compile failure of `test_tensorview_gpu.py::test_half_to_int8_host_and_device` ("CUDA 12.8 compile check at 83faea2"): options (a) widen 2bfa685's host converter to every non-RTC host pass, or (b) make the test's host part HIP-only. Not touched in round 9; Jeff rules.
- The 64 KiB filter's list-construction cost (item 2 above); the review of 2026-12-09 recommends keeping the exact filter.
- A stale `cumm/rocm_prebuilt.txt` in the source tree (left by a `CUMM_DISABLE_JIT=1` editable install) overrides the build root in later setup.py runs, and since 5d42823 also drops the pip SDK requirement ("Review 2026-12-09, round 9"). Pre-existing; Jeff rules whether a porter round fixes it.
- `cumm-hiprtc-comgr-release-unchecked`: ruled defer by Jeff Daily (recorded 2026-12-09 with `deferred.py decide`).
- gfx1251 (`cumm-wmma-gfx1251`): ruled defer by Jeff Daily (recorded 2026-12-09). The upstream dense-iterator defects: filed by Jeff Daily as https://github.com/FindDefinition/cumm/issues/37.

### PR-body squash list (cumulative)

- c65dcfa's "Nothing in this series has been compiled with nvcc" is stale.
- 7976fba needs backticks around `rocm[libraries]`, `rocm`, `rocm-sdk-core`.
- 26f86fd and 3d37de3 are superseded by the final hipRTC release rule: merge them into one account.
- bcc98fd describes the linker script that 6e71d50 removed.
- 33d8200 lacks its install-proof figures (in part 4 above).
- 33d8200's Test Plan presents "`ROCM_PATH` at a ROCm 10.1 installation" (a pip devel root) as the general `ROCM_PATH` case; reword with the fix of finding 1 of "Review 2026-12-09" (added by that review).
- 33d8200 and 5d42823 should become one account: the requirement is added only for a wheel built from the pip SDK.

### CUDA-side changes in 3d37de3..5d42823 (for the nvcc check on the mi355 host, one list)

- **Shared header text changed, so nvcc must compile it:** `include/tensorview/gemm/dtypes/float8.h` (83faea2, the four literal operators respelled). The generated GEMM/conv kernel text that includes it changes by those four lines. The nvcc command lines, objects and cubins should be identical to 3d37de3's (`.text` sections and `objdump -d` identical); `1.5_fe4m3` should still compile in a CUDA TU.
- **Headers changed under HIP-only guards; check the CUDA preprocessed output is unchanged:**
  - `numeric_convert.h` (2bfa685, `#if defined(__HIPCC__)` in the host branch);
  - `rtc_std.h` (887a68f, `#if defined(__HIPCC_RTC__)`; NVRTC still takes `nvrtc_std.h`);
  - `hip/shim/cublasLt.h` (HIP include path only).
- **Python under `CUMM_HIP_BUILD`:**
  - `cumm/gemm/main.py`, `cumm/conv/main.py` and `cumm/gemm/constants.py` (62a777d): new imports, `kernel_smem_size`, `filter_hip_smem_limit` and `HIP_MAX_SMEM_PER_BLOCK`, unused on CUDA. The generator outputs on CUDA must be identical.
  - `cumm/common.py` (8186e72, the probe source): HIP-only.
  - `setup.py` (33d8200, 5d42823) and `cumm/constants.py` (5d42823, `CUMM_ROCM_FROM_PIP_SDK`, set only on a ROCm root): a CUDA wheel's `Requires-Dist` must equal 3d37de3's.
- **Tests that also run on CUDA (compile; run on an NVIDIA GPU if possible):**
  - `test_gemm.py` and `test_conv.py`: the new `test_hip_smem_limit` skips on CUDA. `run_gemm_case` uses `gen_data`, which gives the same data on CUDA.
  - `test_int8_inference_conv[f32]` is the old case; `[f16]` is new.
  - `test_tensorview_gpu.py::test_half_to_int8_host_and_device` (new): fails to compile with nvcc at 83faea2 (ambiguous generic `static_cast<int8_t>(half_t)` in the host pass); unchanged in 5d42823, awaiting Jeff's ruling.
  - `test_cublaslt.py` (new; real cuBLASLt on CUDA; the one-type form skips).
- **README:** text only.
- **Suggested check:** a CUDA 12.8 build of core_cc and of the GEMM (sm_80) and conv (sm_75/sm_80) kernel sets, compared with 3d37de3 as in the earlier compile checks; NVRTC option lists of the 21 cases identical; the CUDA wheel's metadata; the three new tests compiled.

## Review 2026-12-09 (linux-gfx90a, fleet job, headless): round 8, 3d37de3..83faea2

Reviewer role, ordered by Jeff Daily. Host MI250X (`gfx90a:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=2`. Lock taken from `ported`. Fork clone fresh at 83faea2 (`protect-fork` run), editable install. Environment: the SDK trees, `rocm_sdk*` packages and dist-infos, pccm, ccimport, fire, lark 1.3.1, portalocker, termcolor copied in one `cp -a` from the mi200-20261208-140736-fix8-cumm-prompt job venv (its lark 0.12.0 moved aside first); 26 ROCm console scripts re-shebanged; `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 22.9 s). Every GPU run under `ulimit -c 0`, `timeout`, its own empty `AMD_COMGR_CACHE_DIR`. Reviewed with the pr-review skill. One independent child agent fact-checked the finding and the cost input below, and the f16 converter.

### Finding (changes requested)

1. **`setup.py:63-65` (33d8200): the `rocm[libraries]` requirement is stamped into every HIP build, not only builds from the pip SDK.** `CUMM_ROCM_BUILD_VERSION` comes from whatever root `_find_rocm_root()` picks (`cumm/constants.py:51-71`: `ROCM_PATH`/`HIP_PATH` first, then the `rocm_sdk` root, then `/opt/rocm`), and `REQUIRED.append(...)` has no other condition. A build from a classic ROCm therefore declares a pip package that does not exist. Reproduced: a fake root with `rocm_version.h` 7.2 (`include/hip` linked to the SDK's), `ROCM_PATH=<root> python setup.py egg_info` in a clean clone at 83faea2 gives `Name: cumm-rocm72` and `rocm[libraries]==7.2.*`; `pip install --dry-run "rocm[libraries]==7.2.*"` finds no version on PyPI ("from versions: none") or on https://stable.repo.amd.com/rocm/whl-next/ ("from versions: 10.0.0, 10.1.0, 10.2.0"). So the README's ROCm source install (`pip install -e .`, README lines 99-101) now fails resolution whenever a non-pip root wins: `ROCM_PATH`/`HIP_PATH` set to a classic install (the child agent confirmed they win over an installed pip SDK), an isolated build where `/opt/rocm` exists (step 2 has no `--no-build-isolation`, so `rocm_sdk` is not visible, as notes line ~819 records), or no pip SDK at all. Before 33d8200 those installs resolved. README line 88 documents `ROCM_PATH` and `/opt/rocm` as build sources. Decision 9 covers "the ROCm wheel", stamped from the ROCm used; nothing rules that classic-ROCm source installs should fail. Fix: append the requirement only when the build root is the pip SDK (for example a `CUMM_ROCM_FROM_PIP_SDK` flag in `cumm/constants.py`, true when the resolved root is the `rocm_sdk path --root` directory, `.../_rocm_sdk_devel`, which also covers `ROCM_PATH` pointed at a pip SDK), and make the README sentence say the requirement is for wheels built with the pip SDK. A wheel built from the pip SDK keeps `Requires-Dist: rocm[libraries]==10.2.*`. 33d8200's message (its "ROCM_PATH at a ROCm 10.1 installation" case was a pip devel root) goes on the squash list either way.

### Records corrected in place (no verdict impact)

- Notes line 291 (dense-iterator defect): "behaves as if padding were `R-1-pad`" replaced, on Jeff Daily's word, by: it follows the row-decomposition model (NVIDIA reproduction); the candidate issue is now filed as https://github.com/FindDefinition/cumm/issues/37.
- "Open for Jeff after this round": comgr release check and gfx1251 marked ruled defer; `deferred.py decide cumm-hiprtc-comgr-release-unchecked --choice defer --by "Jeff Daily"` and the same for `cumm-wmma-gfx1251` recorded.

### Checks run (evidence, not findings)

- **Full suite**, clean (`rm -rf cumm/build test/build cumm/core_cc*.so`), empty cache: `CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **65 passed, 4 skipped** (AmdWmma x4, "device has no AmdWmma") in 229.96 s, 70 cache entries. Tree clean at 83faea2 afterwards.
- **Wheel** (clean `git clone --no-local`, `CUMM_DISABLE_JIT=1 pip wheel . --no-build-isolation --no-deps`): `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1723591 bytes, sha256 4e489597fd22fcd20c6fe423cb0585f677f1a9ed2a8343f6b2ec1a5987798ac9, 253 files, 0 `libcublasLt*`/`hip/link` entries, `rocm_prebuilt.txt` gfx90a / 10.2, `Requires-Dist: rocm[libraries]==10.2.*`, `float8.h` with the 4 unspaced operators, `rtc_std.h` with the pragma.
- **Runtime-only venv, installed alone**: fresh `$FLEET_VENV/rtvenv` (`/usr/bin/python3.11 -m venv`), one install of the wheel plus pytest with `--index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 pulled by the requirement (no devel), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0. Tests copied out, `env -i`, new empty cache per setting. Probe: `cumm.__file__` in the rtvenv, `CUMM_ROCM_PATH` None, (10, 2), ['gfx90a'], hipRTC include `<rtvenv>/.../_rocm_sdk_core/include`. The 15-test runtime set (`test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py`): `HIPRTC_COMPILE_OPTIONS_APPEND` unset **15 passed, 2 skipped** (104.29 s); `-w` **15 passed, 2 skipped** (107.59 s); `-Werror` **15 passed, 2 skipped** (104.33 s); 64 cache entries each. Skips: the two AmdWmma cases.
- **887a68f**: upstream `test/cutest_nvrtc_std.py` unchanged passes at c++17 with libstdc++ 13 and 14 (`HIPRTC_COMPILE_OPTIONS_APPEND="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/<v> -H"`; the `-H` trace shows `include/c++/13/{utility,tuple,array}` and `c++/14/...` respectively), each 1 passed with a fresh cache, so the pragma is not tied to GCC 14's headers. Code objects (`program.cubin()`) of the 28 runtime-compiled test kernels with the 83faea2 headers versus the whole `include/` of 3d37de3 (restored afterwards, tree clean): **28 compared, 0 differ**.
- **91e2a25**: `gen_data` and `run_gemm_case` read; CUDA draws unchanged (same `uniform` call and dtype casts; f16 zeroing only under `CUMM_HIP_BUILD`). No tolerance touched.
- **62a777d**: launch uses `ker.smem_size` as the dynamic size (`cumm/conv/main.py:697-702`, `cumm/conv/nvrtc_code.py:250-314`); `>` keeps exactly 65536, which the porter measured launching; `ConvAlgoParams.skipped()` reaches the HIP branch through `super()` with its own `kernel_smem_size`; CUDA path takes no new branch.
- **2bfa685**: the child agent extracted `HipHostFloatToInt8Saturate` verbatim into a host test and compared all 2^32 float bit patterns with NaN->0, round (ties-even) or trunc, saturate: 0 mismatches for both styles; same semantics as the device pass and `cvt.{rni,rzi}.sat.s8.f32`.
- **bcc98fd + 6e71d50**: all 52 `#define` names of `hip/shim/cublasLt.h` plus both `cublasLtMatmulDescCreate` forms compile against the 10.2 hipBLASLt headers (`amdclang++ -x hip -fsyntax-only`, no errors). `test_cublaslt`'s module is NEEDED `libhipblaslt.so.1` and loads the SDK's real `libhipblaslt.so.1`; no file named `libcublasLt*` in the wheel.
- **8186e72**: parser regex unchanged and matches the `#pragma GCC error` text; `-w` and `-Werror` runtime runs above pass.
- **83faea2**: four declarations only; `-Werror` runtime set passes (above).
- Commit hygiene: titles 47-67 characters, `[ROCm]` on the eight HIP-specific commits and none on 83faea2 (shared code), AI disclosure in each, no trailers, ASCII; `jargon.py --port cumm` clean.

### The 64 KiB filter's list-building cost (Jeff's open item): judgment

Measured here with spconv a91b921's `core.py` (from the scratch copy, which adds the `s8,s8,s8,s32,f16` int8 entry, so 69 GEMM + 276 conv) loaded from a private copy: 1.80-1.86 s with the filter, 0.02 s with `skipped()`'s HIP branch disabled; the child agent got 1.82 s / 0.01 s. 928 `skipped()` calls. spconv builds these lists at module level and `spconv/__init__.py` imports `.core`, so every `import spconv` on a ROCm build pays it (CUDA pays nothing). A cheaper exact size is not available without duplicating kernel internals: `smem_size` needs the algo spec's padding and output storage, and building the algo spec alone is about 90% of the kernel build; the raw tile footprint underestimates by up to 1.26x (128x128x8 f16 SIMT: 10304 vs 8192), so a footprint prefilter would rest on an assumed slack bound. Caching the kernel from `skipped()` would only save the second build in `GemmMainUnitTest`/`ConvMainUnitTest` (spconv's build step), not import. Recommendation: keep the exact filter as is (the failure it prevents is a launch error that also poisons the next launch), accept about 2-3.5 s per `import spconv` on ROCm, and do not add a prefilter.

## CUDA 12.8 compile check at 83faea2 (2026-12-08, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for round 8. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 83faea262f09 with 3d37de3b0e42 (the last head that passed this check) and with upstream d971d02a0b29 (`git merge-base origin/moat-port d971d02` is still d971d02). Anything that needs an NVIDIA GPU to run is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-8 review (changes requested, 1f766d96) landed while this ran; head is still 83faea2.

**Result: one CUDA failure, in a test; no regression in library code.** The new `test_tensorview_gpu.py::test_half_to_int8_host_and_device` (2bfa685) does not compile with nvcc (details below). Everything else on the consolidated CUDA-side list passes. The generated GEMM and convolution kernel text, nvcc command lines, warnings and every cubin `.text` section are identical to 3d37de3 and to d971d02. Every kernel and core_cc object is identical to 3d37de3, byte for byte or by `objdump -d`. The respelled `float8.h` operators compile in every GEMM and conv nvcc TU and change no object. The CUDA preprocessed output of `numeric_convert.h`, `rtc_std.h` and `<cublasLt.h>` is unchanged apart from those four operator lines. The generator lists and the NVRTC cases are identical, and the CUDA wheel's name and `Requires-Dist` are unchanged. `test_int8_inference_conv[f16]` and `test_cublaslt.py` compile and link; the cuBLASLt module links the real `libcublasLt.so.12`.

### Finding: `test_half_to_int8_host_and_device` fails to compile on CUDA

- nvcc's host pass (g++ 13.3) stops on `TvInt8HostDeviceTest_half_to_int8.cu` with two errors at `numeric_convert.h:74`: `conversion from 'const tv::half_t' to 'signed char' is ambiguous`, once for `round_to_nearest` and once for `round_toward_zero`. The candidates are `half_t::operator float`, `operator double` and `operator bool`.
- Cause: on a CUDA host pass, `NumericConverter<int8_t, half_t, *>` has no specialization. The `__CUDA_ARCH__` branch has the device ones, the `!__CUDACC_RTC__` host branch has only `int8_t <- float`, and 2bfa685 added the host `int8_t <- half_t` ones under `#if defined(__HIPCC__)` only. So the generic `static_cast<int8_t>(half_t)` is used, and it is ambiguous. The notes' expectation that "on CUDA the host loop uses the generic `static_cast`" is what fails.
- Upstream already behaves this way. A standalone TU with the test's `TV_HOST_DEVICE_INLINE half_to_int8` and its kernel (`<job>/w-cumm/h2i8/h2i8.cu`, `nvcc -std=c++17 -arch=sm_80 --expt-relaxed-constexpr -DTV_ENABLE_HARDWARE_ACC`) gives the same 2 errors at d971d02, 3d37de3 and 83faea2, with or without a host caller. A non-template host-device function is compiled in the host pass either way. Nothing else on CUDA is affected: the int8 conv with an f16 epilogue (`test_int8_inference_conv[f16]`) builds, because its converter is reached only from device code.
- What the porter could do (a ruling for Jeff, not taken here):
  - (a) Widen 2bfa685's host specialization from `__HIPCC__` to every non-RTC host pass. That adds a CUDA host conversion where today's code fails to compile, so no compiled CUDA object can change, but it edits a CUDA-visible header path.
  - (b) Keep the header and make the test's host part HIP-only (or skip the test on CUDA).
  - Either way, the test as written cannot pass on CUDA.

### Evidence

- **Setup:** everything is in `<job>/w-cumm` (`<job>` = this fleet job's directory, the same path length as the 3d37de3 job's). Copied, not moved, from the 3d37de3 job (`mi355-20261208-004122-nvcc6-cumm-prompt`) on this host with `cp -a`: the scripts, the cccl v2.8.0 clone, and its logs, NVRTC outputs and wheel file list (into `w-cumm/prev`). The repository came over with `git clone --no-local`, with remotes set to the fork and upstream, re-fetched (`origin/moat-port` = 83faea2), and push URLs `DISABLED`. Three worktrees: `up` = d971d02, `pv` = 3d37de3, `hd` = 83faea2. Only the job paths in `env.sh`, the ninja wrapper, `kgen_compare.sh` and `rtct_compare.py` changed. New scripts: `objdump_compare.sh`, `f8_check.sh`, `gen_lists.py`, `gen_data_check.py`, `run_tests.sh` and `prev_rename.py`.
  - Toolchain: nvcc 12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), libnvrtc 12.8.93, g++ 13.3.0, and Python 3.11.17 from `$FLEET_VENV`, with `$FLEET_VENV/bin` first on PATH after only the ninja wrapper's directory, then `/usr/local/cuda/bin`. pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2 were pip-installed into that venv (the same versions as before). The venv also has pybind11 3.0.1, numpy 1.26.4, ninja 1.13.0 (wrapped to `-j$MAX_JOBS` = 42, the exported value), cmake 3.31.6 and pytest 7.3.2.
  - Environment: `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm is not installed; each tree goes on `PYTHONPATH`.
- **core_cc with nvcc** (`run_core.sh`): rc 0 at all three, in 54/58/58 steps (108/116/116 normalized command lines), with one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`).
  - pv vs hd: command lines, warnings (8 lines) and generated source are identical. The command lines also match the 3d37de3 job's list. Objects: all 54 are identical (23 byte-identical, 31 by `objdump -d`).
  - Against d971d02: the 4 added g++ TUs (`CompileInfo_is_hip_build`, `_get_compiled_hip_arch`, `_hip_arch_is_compiled`, `_get_hip_runtime_info`) and the earlier rounds' differences, as before.
  - Import: `get_compiled_cuda_version()` (12, 8), arch [(8, 0)], `is_hip_build()` False. The pv and hd logs differ only in the tree path.
- **Kernel generation and nvcc** (`run_kgen.sh`, fresh build directories, rc 0 at all three, `BUILD OK`). GEMM sm_80: 253 kernel steps, 243 nvcc. Conv sm_75 + sm_80: 73 kernel steps, 67 nvcc. Each log also has the same 5 JIT core_cc lines, left out of the comparison.
  - Kernel command lines and warnings (GEMM 1 line, conv 67) are identical at d971d02, 3d37de3 and 83faea2, and match the 3d37de3 job's lists.
  - Generated `src` + `include` text is byte-identical at all three trees and to the 3d37de3 job's tree (GEMM 9125 files, 656830 lines; conv 1394 files, 104310 lines). The text has no copy of `float8.h`; the kernels include it from `<tree>/include`. The `.gch` precompiled headers differ, but they also differ between this job's 3d37de3 build and the previous job's, so they are not reproducible to compare. The notes' expectation that the generated text would change by the four operator lines does not hold.
  - `float8.h` in the kernels: `ninja -t deps` lists `tensorview/gemm/dtypes/float8.h` for 245 of 252 GEMM objects (all 243 `.cu.o`) and 69 of 72 conv objects (all 67 `.cu.o`).
- **Device code** (`python -I cubin_compare.py`), for both pv vs hd and up vs hd:
  - GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences.
  - Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences. The same 4 raw `.nv.*` differences remain before normalization (the `__FILE__` assert string in 4 sm_75 cubins).
  - Whole cubins (243 GEMM, 74 conv) differ only through nvcc's path-hashed `_INTERNAL_<hash>_` prefix, as before.
- **Kernel host objects** (`objdump_compare.sh`). pv vs hd: GEMM 251/251 and conv 71/71 are identical (3 + 248 and 2 + 69 byte- or `objdump -d`-identical).
  - up vs hd: 16 GEMM and 6 conv `matmul_split_*` dispatch objects differ in 1284 instruction lines. Every one is a `mov $imm,%esi` immediate, that is a `__LINE__` value moved by earlier rounds' header edits; none come from this round.
- **`float8.h` literal operators** (`f8_check.sh`). The TU static-asserts `decltype(1.5_fe4m3)` = `tv::float_e4m3_t` and `decltype(2_fe5m2)` = `tv::float_e5m2_t`, and uses `1.5_fe4m3`, `2_fe5m2`, `0.375_fe5m2` and `3_fe4m3` in a kernel and on the host. Built with `nvcc -arch=sm_80 -DTV_ENABLE_HARDWARE_ACC -Xcompiler -Wall,-Wextra,-Wdeprecated,-Werror`, `-std=c++14` and `c++17`.
  - It compiles at all three trees with the same 2 nvcc `#20208-D` warnings (`'long double' is treated as 'double' in device code`, from the `long double` operators, upstream's).
  - The host part prints `1.5 2 0.375 3`.
  - The objects (`objdump -d`), the sm_80 cubins (byte-identical) and the compiler output are identical up/pv vs hd.
  - No clang host compiler is installed here, so clang's `-Wdeprecated-literal-operator` could not be exercised through nvcc.
- **Preprocessed CUDA output** (`preprocess_compare.sh`, device `.cpp1.ii` and host `.cpp4.ii`, `-DTV_ENABLE_HARDWARE_ACC`, normalized as before):
  - pv vs hd: `numeric_convert.h`, `gemm/dtypes/float8.h` and `gemm/dtypes/all.h` differ in exactly the 4 `operator ""_fe4m3/_fe5m2` lines (8 diff lines each), and nothing else. `HipHostFloatToInt8Saturate` is absent from every CUDA preprocessed file.
  - `core/rtc_std.h` (nvcc takes the `nvrtc_std.h` branch), `<cublasLt.h>`, `tensorview.h`, `tensor.h` and `core/all.h` are identical.
  - `<cublasLt.h>` with `-I<tree>/include` resolves to `/usr/local/cuda/targets/x86_64-linux/include/cublasLt.h` at all three trees (identical output, no `hipblas`). The shim directory is on the include path only in `common.py`'s HIP branch and CMake's `hip_FOUND` branch.
  - Against d971d02, the same 4 lines, `tensor.h`'s known `(void)` casts (40 lines), and `rtc_std.h`, which does not exist there.
- **Changed headers alone** (`header_check.sh` over `git diff --name-only 3d37de3 83faea2 -- include/` without `hip/`: `rtc_std.h`, `float8.h`, `numeric_convert.h`). With `-DTV_ENABLE_HARDWARE_ACC`, all compile with 0 warnings at each tree. Without it, `float8.h` (41 errors) and `numeric_convert.h` (66) fail at every tree, as before; the logs match apart from line numbers.
- **Generator lists** (`python -I gen_lists.py`). The script calls every `gen_*params` function in `cumm/gemm/main.py` (9) and `cumm/conv/main.py` (sparse 3D, dense 2D, `gen_spwgrad_params`) over Ampere, Turing, Volta and SIMT tiles, including 256x128 and 128x256 tiles. It also takes the default `GemmMainUnitTest` and `ConvMainUnitTest` lists. That is 87 lists and 371 kernels, 41 of them over 64 KiB of shared memory. The algo names, `skipped()` and `smem_size` are byte-identical at d971d02, 3d37de3 and 83faea2; CUDA keeps all 41 over-64 KiB kernels.
- **NVRTC** (`run_nvrtc.sh`, the same 21 cases in four configurations). 0 differences pv vs hd and up vs hd in options, code, headers, error text, PTX, cubin sections and lowered names. The same holds against the 3d37de3 job's outputs, after renaming the job directory (`prev_rename.py`).
  - Default options: `-std=c++14 -DTV_ENABLE_HARDWARE_ACC -I /usr/local/cuda/targets/x86_64-linux/include -I <tree>/include --gpu-architecture=sm_80`.
  - Results as before: default, c++17 and cccl fail 21/21; c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases.
- **CUDA wheel** (`run_wheels.sh`, cccl v2.8.0 in `third_party/cccl`, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`).
  - All three build `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`. `python setup.py --name` gives `cumm-cu128` with `CUMM_CUDA_VERSION=12.8` and `cumm` with it unset.
  - METADATA `Name`, `Version`, `Requires-Python` and `Requires-Dist` are identical at all three: `pccm>=0.4.15`, `pybind11>=2.6.0`, `fire`, `numpy`, `sympy`, `contextvars; python_version == "3.6"`, with no `rocm[libraries]`.
  - File list: 968 files, identical to 3d37de3's here and in the 3d37de3 job. Against d971d02's 951, the same 17 additions as before. 0 `libcublasLt*` files.
  - The wheel's `float8.h` (4 unspaced operators), `numeric_convert.h`, `rtc_std.h` and `hip/shim/cublasLt.h` equal the tree's.
  - Its core_cc NEEDs `libcudart.so.12`, `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8`, and no HIP library.
  - From the unpacked wheel, `import cumm.common` and `import cumm.nvrtc` work. The import reports CUDA (12, 8), arch [(8, 0)] and `is_hip_build()` False, and `_hiprtc_hip_version` is never called (`CacheInfo(hits=0, misses=0)`). pv and hd differ only in `_HIPRTC_VERSION_SRC`'s `#pragma message` -> `#pragma GCC error` (8186e72).
- **Tests under CUDA at 83faea2** (`run_tests.sh`: pytest from `hd/test`, `CUMM_TEST_BUILD_DIR` per file):
  - `test_conv.py::test_int8_inference_conv`: `[f32]` and `[f16]` both build their modules (`conv_int8_f32`, `conv_int8_f16`, nvcc rc 0). Both then fail at the first device tensor with `cuda failed with error 35 CUDA driver version is insufficient` (no driver). Results: `cuda-not-validated`.
  - `test_tensorview_gpu.py::test_half_to_int8_host_and_device`: **fails to compile** (the finding above).
  - `test_cublaslt.py`: the module builds and links, with 6 skipped (`type_only`, "the one-type form is the CUDA 10 API") and 6 failed at the first device tensor (error 35). Results: `cuda-not-validated`.
    - The `.so` NEEDs `libcudart.so.12` and `libcublasLt.so.12`; `ldd` resolves the latter to `/usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.12`.
    - It imports 12 `cublasLt*` symbols (`cublasLtCreate` ... `cublasLtMatrixLayoutDestroy`), and the link line is `-L /usr/local/cuda/lib64 -lcublasLt -lcudart`.
    - `ninja -t deps` shows CUDA's own `cublasLt.h` and no `hip/shim` header.
  - `test_conv.py::test_hip_smem_limit` and `test_gemm.py::test_hip_smem_limit`: skipped ("HIP build only"), as intended.
  - `gen_data` (`gen_data_check.py`, each tree's `test/gpu_utils.py`): identical arrays pv vs hd for f16, f32 and bf16 (sha256). That includes the 3 f16 values below the normal range, which CUDA keeps.
- **Integrity:** `git status --porcelain --untracked-files=no` is empty in all three worktrees.

Not checked: anything running on an NVIDIA GPU (GEMM/conv results, the int8 f16 epilogue's values, cuBLASLt matmul results, NVRTC module load and launch), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, CUDA 13, and clang as nvcc's host compiler. The README change is text only and was not checked.

## Porter round 9 -- 2026-12-09, linux-gfx90a (fleet job, headless): `rocm[libraries]` only from the pip SDK (5d42823)

Porter role, ordered by Jeff Daily, to fix the one finding of "Review 2026-12-09" and nothing else. Host MI250X (`gfx90a:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=2`, `ulimit -c 0`, `timeout` around every GPU run. `set-state cumm linux-gfx90a porting` (lock 2026-12-09T01:11:22Z). Fork `moat-port` 83faea2 -> **5d42823**, one commit, plain push, `advance-head cumm 5d42823af3f8634eef84e7b82704acfd1cf21510`. The CUDA compile failure of `test_half_to_int8_host_and_device` (nvcc check at 83faea2) is left alone for Jeff's ruling.

Environment: copied, not moved, from the mi200-20261208-164152-review8-cumm-prompt job (finished, exit 0). The SDK trees, `rocm_sdk*` packages and dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 in one `cp -a` into `$FLEET_VENV` (its lark 0.12.0 and lark-stubs moved aside first); 26 ROCm console scripts copied and re-shebanged; `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 24.4 s). The fork clone `cp -a` from that job's `projects/cumm/src` (83faea2, = `origin/moat-port`, pre-push hook present), then `pip install -e . --no-build-isolation --no-deps` into `$FLEET_VENV`. The copied `test/__pycache__` held `.pyc` files compiled in the review8 checkout, so the first suite run printed skip locations under that path; nothing was imported from or written into that directory (`find <review8 job> -newermt <this job's start>` empty). All `__pycache__` were removed and the runtime set and full suite rerun; the figures below are from the reruns (first runs: identical counts, 65/4 in 229.93 s and 15/2 in 103.37 s).

### Change (5d42823, `[ROCm] Require the ROCm runtime only in wheels built with the pip SDK`)

- `cumm/constants.py`: new `CUMM_ROCM_FROM_PIP_SDK`, default False; in the build branch it is `CUMM_ROCM_PATH.name == "_rocm_sdk_devel"` (`_find_rocm_root` returns a resolved path, so `ROCM_PATH`/`HIP_PATH` at a pip SDK root, or a symlink to one, counts). The prebuilt-wheel branch never sets it (setup.py does not run there). (Corrected by "Review 2026-12-09, round 9": setup.py does reach the prebuilt branch when a `cumm/rocm_prebuilt.txt` sits in the source tree, which a `CUMM_DISABLE_JIT=1` editable install leaves; the flag is then False.)
- `setup.py`: reads it and appends `rocm[libraries]=={}.{}.*` only when `CUMM_HIP_BUILD and CUMM_ROCM_FROM_PIP_SDK`. Wheel name unchanged (`-rocm<major><minor>` from the root used).
- README: "...and a wheel built with the ROCm SDK installed from pip requires those of its ROCm release (`cumm-rocm102` requires `rocm[libraries]==10.2.*`), so installing it from the package index of that release brings them (a wheel built from any other ROCm installation requires no ROCm package); ...".
- Identification by directory name rather than by comparing with `rocm_sdk path --root`, so a pip SDK root of another environment named by `ROCM_PATH` (the image's 10.1) is also recognized; its `rocm[libraries]==10.1.*` exists on the index.

### Classic ROCm root

This host has no system ROCm (no `/opt/rocm`; `find / -name rocm_version.h -path '*rocm-core*'` finds only pip SDK trees), so two classic-layout roots were built in `agent_space`: `rocm-classic`, symlinks to every top-level entry of the 10.2 `_rocm_sdk_devel` except `__init__.py`/`__pycache__`, with `include/` a real directory of symlinks (resolved name `rocm-classic`, ROCm 10.2 as shipped); and `rocm-classic72`, the same with `include/rocm-core/rocm_version.h` changed to 7.2 (the review's case). The "isolated build where `/opt/rocm` exists" case cannot be reproduced without writing `/opt/rocm` on a shared host; it takes the same code path (root not named `_rocm_sdk_devel`).

### Evidence

- **Metadata matrix** (`python setup.py egg_info`, clean clones at 83faea2 without and with the change, `ROCM_PATH`/`HIP_PATH` unset unless named; `agent_space/md/egg_info.log`):

  | build root | before (83faea2) | after (5d42823) |
  |---|---|---|
  | pip SDK, found by `rocm_sdk` | `cumm-rocm102`, `rocm[libraries]==10.2.*` | same |
  | `ROCM_PATH` = pip SDK root | `cumm-rocm102`, `==10.2.*` | same |
  | `HIP_PATH` = pip SDK root | `cumm-rocm102`, `==10.2.*` | same |
  | `ROCM_PATH` = image's 10.1 pip root | `cumm-rocm101`, `==10.1.*` | same |
  | `ROCM_PATH` = rocm-classic (10.2) | `cumm-rocm102`, `==10.2.*` | `cumm-rocm102`, none |
  | `ROCM_PATH` = rocm-classic72 | `cumm-rocm72`, `==7.2.*` | `cumm-rocm72`, none |
  | `HIP_PATH` = rocm-classic72 | `cumm-rocm72`, `==7.2.*` | `cumm-rocm72`, none |
  | `CUMM_ROCM=0` | `cumm`, none | same |

- **README source install from the classic root** (new empty venvs `$FLEET_VENV/ev-before` and `ev-after`, `env -u HIP_PATH ROCM_PATH=<rocm-classic72> python -m pip install -e .`, build isolation on, default index): before **rc 1**, `ERROR: No matching distribution found for rocm==7.2.*`; after **rc 0**, `Successfully installed ... cumm-rocm72-0.8.2 ...` (pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, no ROCm package).
- **Wheels** (clean clone + the change, `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx90a python -m pip wheel . --no-build-isolation --no-deps`, about 28 s each), all rc 0, 253 files, `rocm_prebuilt.txt` gfx90a, 0 `libcublasLt*`:

  | root | wheel | bytes | sha256 | ROCm `Requires-Dist` |
  |---|---|---|---|---|
  | `ROCM_PATH`=rocm-classic | `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` | 1723689 | f829a62c662de30e4e68f4a46d8592f82465955f6f7dfc31a0dd7718b5e6046e | none (the six of a CUDA/CPU build) |
  | `ROCM_PATH`=rocm-classic72 | `cumm_rocm72-0.8.2-cp311-cp311-linux_x86_64.whl` | 1723687 | 86de8c23fdf4a716c52c18124077d13a66c7b34ee2605cb35d3cb242b43aa45e | none |
  | pip SDK | `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` | 1723670 | 1a9a479750a7921a90311ad97181bcbcc8452776c15374c597c6fa4942d42a1c | `rocm[libraries]==10.2.*` |

- **pip SDK wheel installed alone**: fresh `$FLEET_VENV/rtvenv` (`/usr/bin/python3.11 -m venv`), `env -i`, one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> `rocm`, `rocm-sdk-core` and `rocm-sdk-libraries` 10.2.0 pulled by the requirement (no devel: `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, pytest 9.2.0. Probe: `cumm.__file__` in the rtvenv, `CUMM_ROCM_PATH` None, (10, 2), ['gfx90a'], device `gfx90a:sramecc+:xnack-`. Tests copied out, new empty `AMD_COMGR_CACHE_DIR`: `pytest -v -rs test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py` -> **15 passed, 2 skipped** (AmdWmma) in 103.61 s, 64 cache entries.
- **Full suite** at the change (`rm -rf cumm/build test/build cumm/core_cc*.so`, empty cache): `CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **65 passed, 4 skipped** (AmdWmma x4) in 228.59 s, 70 cache entries. The diff under test equals 5d42823.
- **Checks:** `jargon.py --port cumm` clean; `prose.py` clean on the message; title 69 characters, `[ROCm]`; AI disclosure; no Signed-off-by or Co-Authored-By; ASCII; `git status --porcelain --untracked-files=no` empty at 5d42823; `origin/moat-port` = 5d42823.

### CUDA-side changes in 83faea2..5d42823 (for the nvcc check)

- `cumm/constants.py`: one module-level flag, set only in the ROCm-root branch (unreachable when nvcc is found or `CUMM_CUDA_VERSION` selects CUDA). `setup.py`: the `rocm[libraries]` append now also needs the flag; a CUDA wheel's `Requires-Dist` must stay equal to 83faea2's (no `rocm[libraries]`). README text only. No C++ or header change.

## Review 2026-12-09, round 9 (linux-gfx90a, fleet job, headless): 83faea2..5d42823

Reviewer role, ordered by Jeff Daily. Host MI250X (`gfx90a:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=2`, `ulimit -c 0`, `timeout` around every GPU run. Lock taken from `ported`. Fork cloned fresh at 5d42823 (= `origin/moat-port`, push URL disabled, `protect-fork cumm` run). Environment: the SDK trees, `rocm_sdk*` packages and dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied (`cp -a`, not moved) from the mi200-20261208-170706-fix9-cumm-prompt job venv into `$FLEET_VENV` (its lark 0.12.0 and lark-stubs moved aside first), copied `__pycache__` deleted, 26 ROCm console scripts copied and re-shebanged; `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 34.4 s). The fix9 job's classic-root fixtures link into that job's venv, so they were rebuilt here against this job's SDK (`agent_space/rocm-classic`, `rocm-classic72`, same layout). Reviewed with the pr-review skill; one independent child agent fact-checked every conclusion below.

**Verdict: review-passed. No finding in code, tests, docs or an unpushed message.** 5d42823 fixes finding 1 of "Review 2026-12-09" as asked: the `rocm[libraries]` requirement is added only for a build whose resolved ROCm root is the pip SDK's `_rocm_sdk_devel`. The round-8 conclusions for 3d37de3..83faea2 still hold: 83faea2 is an ancestor of 5d42823 (no rewrite) and 5d42823 changes only `README.md`, `cumm/constants.py`, `setup.py` (+6/-2); 3d37de3..5d42823 is 16 files, +555/-35.

### Records corrected in place (no verdict impact)

- Porter round 9, "Change": "The prebuilt-wheel branch never sets it (setup.py does not run there)" is not true for a source tree holding a stale `cumm/rocm_prebuilt.txt` (below); annotated.
- Consolidated item 9's question answered; the stale marker added to "Open for Jeff after this round".

### Pip SDK detection: directory name versus `rocm_sdk path --root` (recommendation: keep the name test)

- The name is rocm_sdk's own formula: `rocm_sdk/_dist_info.py:177` builds the devel root as `"_" + "rocm-sdk-devel".replace("-", "_") + PY_PACKAGE_SUFFIX_NONCE`, and `get_devel_root()` (what `rocm-sdk path --root` prints) returns `site-packages/<that name>`. The nonce is `''` in every published release read: the `rocm` sdists 7.12.0 and 7.13.0 (https://repo.amd.com/rocm/whl/gfx90a/) and 10.0.0, 10.1.0, 10.2.0 (https://stable.repo.amd.com/rocm/whl-next/), so the root is `_rocm_sdk_devel` in all of them. The nonce is fixed per sdist, so Windows gets the same name. (`_devel.py`'s docstring mentioning `_rocm_sdk_devel_linux_x86_64` is stale text; the code does not produce it.)
- The comparison would lose two real cases the name test gets right:
  - An isolated build (`pip install -e .`, build isolation on) with `ROCM_PATH` at the pip SDK: `rocm_sdk` is not importable in the build environment, so there is nothing to compare with. Measured (`pip install --dry-run --no-deps --report r.json -e .` in a clean 5d42823 clone): `ROCM_PATH`=pip SDK gives `cumm-rocm102` with `rocm[libraries]==10.2.*`; no `ROCM_PATH` gives `cumm` (CPU-only, pre-existing: no `rocm_sdk` in isolation and no `/opt/rocm` here); `ROCM_PATH`=rocm-classic72 gives `cumm-rocm72`, no requirement (child agent).
  - `ROCM_PATH` at another environment's pip SDK (the image's 10.1): the name test gives `rocm[libraries]==10.1.*`, which exists on whl-next; the comparison with this venv's 10.2 root would drop it.
- The only input where the comparison is right and the name test wrong is a non-pip tree whose resolved directory is literally named `_rocm_sdk_devel`; a symlink with that name to a classic root resolves to the real name and correctly gets no requirement (child agent). A future release with a non-empty nonce would make the name test miss, and the result is the safe pre-33d8200 state (no requirement), not an install failure.

### Checks run (evidence, not findings)

- **Metadata matrix** (`python setup.py -q egg_info`, clean `--no-local` clones at 83faea2 and 5d42823, `ROCM_PATH`/`HIP_PATH` unset unless named; `agent_space/md/run.sh`):

  | build root | before (83faea2) | after (5d42823) |
  |---|---|---|
  | pip SDK, found by `rocm_sdk` | `cumm-rocm102`, `rocm[libraries]==10.2.*` | same |
  | `ROCM_PATH` = pip SDK root | `cumm-rocm102`, `==10.2.*` | same |
  | `HIP_PATH` = pip SDK root | `cumm-rocm102`, `==10.2.*` | same |
  | `ROCM_PATH` = symlink to the pip SDK root | `cumm-rocm102`, `==10.2.*` | same |
  | `ROCM_PATH` = image's 10.1 pip root | `cumm-rocm101`, `==10.1.*` | same |
  | `ROCM_PATH` = rocm-classic (10.2) | `cumm-rocm102`, `==10.2.*` | `cumm-rocm102`, none |
  | `ROCM_PATH` = rocm-classic72 | `cumm-rocm72`, `==7.2.*` | `cumm-rocm72`, none |
  | `HIP_PATH` = rocm-classic72 | `cumm-rocm72`, `==7.2.*` | `cumm-rocm72`, none |
  | `CUMM_ROCM=0` | `cumm`, none | same |

  The child agent's own matrix agrees and adds: trailing slash and `SDK/../_rocm_sdk_devel` (requirement kept), `ROCM_PATH=/nonexistent` (falls through to the SDK, kept), `CUMM_ROCM=1` with rocm-classic72 (none), `CUMM_CUDA_VERSION=` (`cumm`, none), `CUMM_CUDA_VERSION=12.8` (the existing ValueError), a pip SDK root without a version header (the existing ValueError before line 64). CUDA and CPU-only requirement lists unchanged.
- **Pip SDK wheel** (clean clone at 5d42823, `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx90a python -m pip wheel . --no-build-isolation --no-deps`): `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1723725 bytes, sha256 adaf32a2a877ab5f8fb2f37094d55299fdc950f2eef1b5881d9a261fbb3da4ec, 253 files, `rocm_prebuilt.txt` gfx90a / 10.2, `Requires-Dist` the six of a CUDA build plus `rocm[libraries]==10.2.*`; the only `cublasLt` name is `include/tensorview/hip/shim/cublasLt.h`.
- **Installed alone in a fresh venv**: `$FLEET_VENV/rtvenv` (`/usr/bin/python3.11 -m venv`), `env -i`, one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (no devel: `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, pytest 9.2.0. Probe: `cumm.__file__` in the rtvenv, `CUMM_ROCM_PATH` None, (10, 2), ['gfx90a'], `CUMM_ROCM_FROM_PIP_SDK` False. Tests copied out (`__pycache__` removed), new empty `AMD_COMGR_CACHE_DIR`: `pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py` -> **15 passed, 2 skipped** (AmdWmma) in 104.00 s, 64 cache entries.
- **Full suite** (editable install of the fork clone, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, empty cache): `CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **65 passed, 4 skipped** (AmdWmma x4) in 230.69 s, 70 cache entries. `git status --porcelain --untracked-files=no` empty at 5d42823 afterwards.
- **Commit and docs:** 5d42823's message and the new README sentence checked statement by statement (child agent): "as before the previous change" holds (`git show 33d8200^:setup.py` has no `rocm[` line), the quoted pip error is pip's exact text, whl-next lists only 10.0.0/10.1.0/10.2.0. Title 69 characters with `[ROCm]` (HIP-only change), AI disclosure, no trailers, ASCII; `jargon.py --port cumm` clean. "The previous change" wording is covered by the existing squash-list item (33d8200 and 5d42823 become one account).

### Stale `cumm/rocm_prebuilt.txt` in a source tree (pre-existing; for Jeff, not a round-9 finding)

- A `CUMM_DISABLE_JIT=1` editable install builds in place (setuptools sets `inplace=True` for editable builds), so setup.py's header callback writes `cumm/rocm_prebuilt.txt` into the source tree (untracked, not gitignored); the child agent reproduced it with `build_editable` (27 s). Every later setup.py run in that tree takes `constants.py`'s prebuilt branch, which never sets `CUMM_ROCM_FROM_PIP_SDK`.
- Reproduced here with the marker written by hand (`gfx90a` / `10.2`): before 5d42823 every root gives `cumm-rocm102` with `rocm[libraries]==10.2.*`, including rocm-classic72 and `CUMM_ROCM=0` (already wrong: the marker overrides the root and `CUMM_ROCM=0`); after, every root gives `cumm-rocm102` with no requirement, so a real pip SDK rebuild now also loses it.
- Not a finding for this round: the marker overriding the build root predates round 8, the README's ROCm paths (JIT editable install; `bdist_wheel`, which writes the marker under `build/lib`) never create it, and the new result is the no-requirement state the README promises for non-pip roots. Question for Jeff below.

Not checked: an isolated build where `/opt/rocm` exists (no `/opt/rocm` on this host; `/opt` is shared), Windows, CUDA (no C++ change in the delta; the CUDA wheel's requirement list is unaffected by reading, `CUMM_HIP_BUILD` False there).

## Records 2026-12-09: reopened for Jeff's Decision 15 b (no review held)

Jeff Daily ruled on 2026-12-08 (Decision 15 b) that cumm gets native 32-K gfx1250 WMMA kernels in their own round. moatlib refuses `porting` from `review-passed`, so by his instruction `set-state cumm linux-gfx1250 reviewing` and then `changes-requested` were recorded (2026-12-09T08:53Z, linux-gfx1250 fleet job) only to reopen the port for that round. No review was held and there is no review finding; the round-9 review's verdict (review-passed at 5d42823, no finding) stands for 83faea2..5d42823.

## Porter round 10 -- 2026-12-09, linux-gfx1250 (fleet job, headless): native 32-K gfx1250 WMMA (Decision 15 b)

Ordered by Jeff Daily: gfx1250's AmdWmma kernels used `v_wmma_f32_16x16x32_{f16,bf16}` with operand elements 8-15 zero (a 16-K step on a 32-K instruction); Decision 15 b (2026-12-08) gives cumm native 32-K kernels in their own round. Records: `reviewing` then `changes-requested` (records only, see "Records 2026-12-09" above), then `porting` (lock taken 2026-12-09T08:53Z). Host: MI450, `HIP_VISIBLE_DEVICES=0` (device `gfx1250`), shared with other teams: every GPU run went through a job-local guard (`agent_space/probe/guard.sh`: `ulimit -c 0`, `timeout`, refuse if `sudo -n fuser /dev/kfd /dev/dri/renderD*` shows any holder); no foreign holder was seen during the round. Fork `moat-port` 5d42823 -> **ca18d65**, 3 commits on top (no amend, rebase or force), pushed; `advance-head cumm ca18d65...` run.

Toolchain: the ROCm 10.2.0 SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_sdk_device_gfx1250` dist-info), pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied with one `cp -a` from the mi450-20261208-010448-val1-cumm-gfx1250-prompt job venv into `$FLEET_VENV` (the venv's inherited 10.1 links moved aside to job-local `venv-base-links-aside`, its lark 0.12.0 and lark-stubs to `venv-aside`; copied `__pycache__` removed); 26 ROCm console scripts copied and re-shebanged; `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 12.0 s). AMD clang 24.0.0git (bdc35841c97f). ninja through a job-local wrapper with `-j$MAX_JOBS` (128). Fork cloned fresh into `projects/cumm/src`, `protect-fork` run, `pip install --no-build-isolation --no-deps -e .` (cumm-rocm102 0.8.2). Comparison worktrees `agent_space/w/base` (5d42823) and `agent_space/w/head` (the round's tree), paths of equal length.

### Commits

| sha | title |
|---|---|
| ae59204 | [ROCm] Refuse AMD matrix kernels whose tile K is not a multiple of 32 |
| d6dd959 | [ROCm] Step K by 32 in gfx1250 WMMA kernels with tile K 64 |
| ca18d65 | [ROCm] Run the runtime-compiled matrix GEMM test with tile K 64 too |

### Operand layout, measured on the GPU

`agent_space/probe/layout.hip`: one `__builtin_amdgcn_wmma_f32_16x16x32_f16` with A holding a single 1 at (lane la, element ea) and B(l, e) = 16 l + e + 1, for la in {0, 5, 16, 21} and all 16 elements. In all 64 cases D holds exactly 16 nonzero values, at the gfx12 D position of row la % 16, and each equals the B value of lane (la / 16) * 16 + column, element ea. So A and B pair by lane half and element for all 16 elements, and D has the gfx12 layout: any K order shared by A and B is a correct 32-K operand. The kernels use elements 0-7 = K 8(l/16)+i (as before) and 8-15 = K 16+8(l/16)+i (rocWMMA's order for the 32-K instruction).

### Design, and why the 32-K step needs tile K 64

One generated kernel serves gfx11, gfx12 and gfx1250 (layouts chosen per device pass), but the mainloop's warp step count was a Python integer. The WMMA warp MMA is now a subclass, `WarpWmmaAmd`, with a constexpr `k_steps()` whose value depends on the device pass, and `MmaAmd.num_warp_mma_iters` is the C++ text `WarpMma::k_steps()` for WMMA (an integer for MFMA, so MFMA text is unchanged). pccm does not inherit decorated member functions, so the subclass redeclares `operator()` delegating to the base body. With `k32_step` (tile K % 64 == 0), the gfx1250 pass takes tile K / 32 steps, `AmdWarpIterator.load` reads two 16-byte pieces per block at K offsets 32 k + 8(l/16) and +16, and the warp MMA passes the full 16-element vectors to the instruction.

A first attempt took 32-K steps for tile K 32 (one step per tile). Every gfx1250 AmdWmma test failed; a least-squares fit of the output (`agent_space/dbg/dbg.py`) gave exactly 2 * T0 + T1 for three K tiles. Cause: cumm's two-stage mainloop (`blockmma/mma.py`, CUTLASS's structure) loads the next global tile at warp step 0 and stores the previous one to shared memory at the last step, so with one step the store comes first and re-stores the old tile; it also double buffers warp fragments by `warp_mma_k % 2`, which needs an even count. A fragment swap for odd counts (tried, then reverted: `mma.py` is untouched) fixed the parity but not the ordering. So the 32-K step needs at least two, and an even number of, 32-K steps: tile K a multiple of 64. Tile K 32 kernels keep the 16-K step on gfx1250 (their code objects are identical to 5d42823's). The same constraint applies to the 16-K step on every target, which led to ae59204 below.

### ae59204: a pre-existing defect, tile K 16 or 48

`_check_family` accepted any tile K % 16 == 0. A 64x64x16 AmdWmma GEMM (one 16-K step per tile, on every target, at 5d42823 as well) with K = 48 gave 2 * T0 + T1 (residual 7e-24). No table uses such a tile (cumm's tests and spconv's tables are all tile K 32). ae59204 refuses tile K not a multiple of 32 at generation ("tile K must be a multiple of 32"); checked for AmdWmma and AmdMfma: 16 and 48 refused, 32 and 64 generate. Not run on CDNA here (no MFMA on gfx1250); MFMA shares the mainloop, so the same defect applies there by construction.

(Porter round 11 correction: the account of tile K 48 above and in ae59204's message is incomplete. A tile K 48 kernel with K-contiguous A or B also loads only part of each tile: its global load warp is 6 threads along K by 5 rows, 30 of 32 threads, so it is wrong even for a single K tile (measured on gfx942 by the round-10 review), which the odd-step argument does not predict. The odd-step breakage itself is reasoned from `blockmma/mma.py`, not measured on its own; the one-step case (tile K 16, a complete 2 x 16 load map) is measured, on gfx1250 here and on gfx942 by the review. The partial-load class, which also covers tile K 96, 160 and 192, is refused from 76f35c7; see "Porter round 11".)

### Code objects: what changed and what did not

Built with `agent_space/scripts/build_mods.py` (the AmdWmma and AmdMfma GEMM and conv test modules, `_matrix_params` and `matrix_conv_params`), `CUMM_HIP_ARCH_LIST="gfx1100;gfx1201;gfx1250;gfx90a;gfx942;gfx950"`, at 5d42823 and at the round's tree; compared per kernel (`agent_space/scripts/co_extract.sh`: unbundle each target, `llvm-objdump -d` without addresses, `llvm-readelf --notes` VGPR/SGPR/spill/private/LDS):
- All 102 kernels of 5d42823 (51 AmdWmma, 51 AmdMfma) have identical instructions and metadata on all six targets, gfx1250 included. The 5 new tile-K-64 test kernels are the only additions.
- Generated sources: AmdMfma modules byte-identical (`build.ninja` identical after path normalization). AmdWmma kernels differ only by the class name (`WarpMmaAmd` -> `WarpWmmaAmd`), the `k_steps()` function, and `WarpMma::k_steps()` in place of the literal step count in the mainloop; tile-K-64 kernels also carry the gfx1250 branch of the warp iterator and warp MMA.
- gfx1250, the same tile-K-64 kernels before (16-K steps, padded) and after (benchmark module, 35 kernels, `agent_space/scripts/co_table.py`): WMMA 680 -> 480 (each tile-K-64 kernel halves: 64x64x64 16 -> 8, 128x64x64 and 64x128x64 32 -> 16; tile K 32 kernels identical), instructions 447207 -> 446448, VGPRs per tile-K-64 kernel -2 to +27 (e.g. bf16 64x64x64 B-transposed 127 -> 154, 128x64x64 224 -> 242), 0 VGPR and 0 SGPR spills before and after. In every head tile-K-64 kernel, every WMMA operand's upper half (elements 8-15) is the destination of a `ds_load_b128` (`agent_space/scripts/upper_half.py`: 8/8, 12/12, 12/12 operands); the source path has no zero vector. The new dense-conv tile-K-64 test kernels spill 41 and 43 SGPRs on gfx1250 (to VGPR lanes), 0 on gfx1100/gfx1201; VGPRs 154-162 (gfx1250), 160-206 (gfx1100), 116-164 (gfx1201).

### Tests (gfx1250)

- Full suite, editable install, `rm -rf cumm/build test/build cumm/core_cc*.so`, `__pycache__` removed, empty `AMD_COMGR_CACHE_DIR`: `CUMM_HIP_ARCH_LIST=gfx1250 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` at d6dd959's tree -> **53 passed, 4 skipped (AmdMfma), 12 failed** in 155.7 s (64 cache entries). The 12 failures are all `test_cublaslt.py::test_cublaslt_matmul` (f16/f16, f32/f32 and the third dtype pair, both transposes, both API forms): "stat == CUBLAS_STATUS_SUCCESS assert faild. heuristic 3" from `cublasLtMatmulAlgoGetHeuristic` (hipBLASLt). Pre-existing: the base worktree at 5d42823 gives the same 12 failures on this GPU (`CUMM_TEST_BUILD_DIR=<scratch> PYTHONPATH=<base> pytest test/test_cublaslt.py` -> 12 failed). The test was added in round 8 and had run only on gfx90a; the 3d37de3 gfx1250 validation predates it. Not investigated further (question for Jeff below).
- `test_matrix_instruction_kernels[AmdWmma]` and `test_matrix_instruction_conv[AmdWmma]` pass, including the new tile-K-64 descriptors (GEMM f16 NN and TT, bf16 B-transposed to f32; dense conv fwd/dgrad f16), all `supported()` at the test sizes. Ad hoc, the f16 tile-K-64 GEMM gives exact integer results at K = 64, 192, 256 (fit: each tile counted once).
- hipRTC: `test_nvrtc_gemm.py` at ca18d65, empty cache -> 11 passed, 4 skipped (AmdWmma f16 and bf16 at tile K 32 and 64, each in three launch modes). (Review 2026-12-09 round 10: the parenthetical lists the AmdWmma cases that passed; the 4 skipped are AmdMfma.) The hipRTC code object was not disassembled: `program.cubin()` on HIP is not an ELF or offload bundle (first bytes F0 AE F1 09), `clang-offload-bundler --list` finds no target, the comgr cache holds no ELF, and `AMD_COMGR_SAVE_TEMPS=1` left no files in the working directory; stopped after those three attempts. The runtime-compiled kernel is the same generator text as the prebuilt one, whose code objects are above.
- `-flax-vector-conversions=none` (`agent_space/laxplug/laxnone.py`, absolute `CUMM_TEST_BUILD_DIR`): `pytest -p laxnone -k AmdWmma test/test_gemm.py` and `test/test_conv.py` -> 1 passed each; the flag is on the `.cu` rule of both `build.ninja`; 0 warnings.
- Wheel and runtime-only install: clean `--no-local` clone at d6dd959, `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1250 python -m pip wheel . --no-build-isolation --no-deps` -> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1724517 bytes, sha256 7766e2c6866cfacab440210410859431a1b64bdbe601a3b6da7d8d236690e7c4, 253 files, `rocm_prebuilt.txt` gfx1250 / 10.2, `Requires-Dist: rocm[libraries]==10.2.*` plus the six usual. New venv `$FLEET_VENV/rtvenv` (`/usr/bin/python3.11 -m venv`), one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` under `env -i` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (no devel), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6. Probe: `cumm.__file__` in the rtvenv, `CUMM_ROCM_PATH` None, (10, 2), ['gfx1250'], hipRTC include `_rocm_sdk_core/include`. Tests from `git archive ca18d65 test` (ca18d65 changes only a test, so the d6dd959 wheel is the same package), `env -i`, empty cache: `pytest -v -rs test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py` -> **17 passed, 4 skipped** (AmdMfma), 76 cache entries.
- Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at ca18d65.

### Speed (gfx1250), before and after

`agent_space/bench/bench.py` (one process per tree and tile, `runall.sh`; 5 warm-up and 20 timed launches between `tv.CUDAEvent`s; a correctness check per kernel at 256x192x320 first). GEMM f16 and bf16 in and out (f32 accumulate), A row-major, B row-major (`tt` in cumm's names) or transposed (`tn`); sparse 3D conv forward, f16, 100000 random voxels in a 64^3 grid, 3x3x3 submanifold pairs (1060496 valid pairs). Tiles: spconv's AmdWmma tile-K-32 set (64x64/32x32, 128x64/64x32, 64x128/32x64, 128x128/64x32) and tile-K-64 versions of the first three (128x128x64 exceeds the 64 KiB shared memory limit). TFLOPS, best tile per row; "before" is 5d42823's best over every tile (its tile-K-64 kernels take padded 16-K steps), "after" the round's best:

| case | before best (tile) | after best (tile) | after/before |
|---|---|---|---|
| GEMM 4096^3 f16 tt | 451.1 (128x64x64, padded) | 459.5 (128x64x64) | 1.02 |
| GEMM 4096^3 f16 tn | 444.1 (64x128x64, padded) | 449.7 (64x128x64) | 1.01 |
| GEMM 4096^3 bf16 tt | 457.7 (128x64x64, padded) | 469.1 (128x64x64) | 1.02 |
| GEMM 4096^3 bf16 tn | 454.4 (64x128x64, padded) | 460.7 (64x128x64) | 1.01 |
| GEMM 262144x128x128 f16 tt / tn | 126.1 / 144.7 (tile K 32) | 136.6 / 144.4 | 1.08 / 1.00 |
| GEMM 262144x128x128 bf16 tt / tn | 142.8 / 176.1 | 171.1 / 181.2 | 1.20 / 1.03 |
| GEMM 262144x64x64 f16 tt / tn | 75.5 / 80.0 (tile K 32) | 75.1 / 80.6 (tile K 32) | 0.99 / 1.01 |
| GEMM 262144x64x64 bf16 tt / tn | 89.4 / 99.2 (tile K 32) | 92.0 / 99.7 | 1.03 / 1.00 |
| sparse conv fwd 64 -> 64 | 73.5 (64x64x32) | 73.7 (64x64x32) | 1.00 |
| sparse conv fwd 128 -> 128 | 136.7 (64x128x64, padded) | 143.1 (64x128x64) | 1.05 |

Against tile-K-32 kernels only (what spconv's tables offer today): 4096^3 GEMM 1.40x to 1.99x, sparse conv 128 -> 128 1.44x (99.7 -> 143.1), the other rows as above. Most of that is the larger tile K (half the block iterations and barriers), which 5d42823 could already compile with padded 16-K steps. Same tile, 32-K step against padded 16-K steps: mostly 0.98x to 1.05x, 1.54x (f16 tn 128x64x64 at 4096^3, 271 -> 418), 1.23x and 1.14x (f16 64x64x64 at 4096^3), and slower for the bf16 64x64x64 B-transposed kernel: 0.79x at 4096^3 and 0.85x at 262144x64x64 and 262144x128x128 (its VGPRs rise from 127 to 154). Single runs, not repeated for variance.

Base's padded 128x64x64 kernel (in no kernel list) is intermittent on this GPU: in 7 processes running its four 4096^3 GEMMs, 4 failed (HSA memory fault / error 700 or 719, twice on the fourth kernel, bf16 B-transposed; once a bus error at start right after a timed-out process) and 3 passed, including that kernel alone twice. The round's native version of the same tile passed all 6 processes it ran in. Not investigated (pre-existing path, unused tile; could also be this shared host).

### What spconv's next round needs (spconv not edited)

Today's tables (AMD-Ecosystem/spconv `moat-port` 26c948f, `spconv/core.py` 1342-1400) have tile K 32 only, so spconv on gfx1250 gets nothing from this round until it adds tile-K-64 entries; the kernels it already has are unchanged on every target (code objects identical). Its selector needs no change: the algo stays `AmdWmma` with `TensorOp((16, 16, 16))`, and its tuner times every available kernel and keeps the fastest (`spconv/algo.py` 490-549). Recommended additions, from the measurements above:
- `_AMD_SHUFFLE_TILES[GemmAlgo.AmdWmma]` and `_AMD_FWD_TILES[GemmAlgo.AmdWmma]`: add `((128, 64, 64), (64, 32, 64))` and `((64, 128, 64), (32, 64, 64))`; keep every tile-K-32 entry (fastest at 64 channels). Not 64x64x64 (slower than tile K 32 everywhere measured, and the bf16 B-transposed kernel loses 15-21% against its padded version). No 128x128x64 (over 64 KiB).
- `_AMD_BWD_WEIGHT_TILES` (shared by MFMA and WMMA): not measured here; leave unless spconv's round measures wgrad. Its constraint (tile K divides the forward tile M) allows 64 with forward tile M 64 or 128.
- Cost: each tile adds f16 kernels for every target in spconv's arch list (gfx11 and gfx12 take 16-K steps there; never timed on those GPUs). Validate on gfx1250 (the gain) and on gfx1100/gfx1201 (correctness of the new tiles there).

### What the review must check

- The three commits 5d42823..ca18d65 only.
- ae59204: that tile K % 32 is the right rule for MFMA as well as WMMA (the defect was measured only for WMMA on gfx1250; MFMA shares the mainloop), and that no caller generates a tile K 16 or 48 AMD kernel (cumm tests, spconv tables: none found). Its Test Plan names a scratch script (`gemm_case.py`) and an elided `python -c`: squash list.
- d6dd959: `num_warp_mma_iters` as C++ text only for WMMA and every use of it in `blockmma/mma.py` (all are emitted into C++; `mma_multistage.py` does Python arithmetic on it, reached only with more than 2 stages, which AMD kernels never use: check that nothing builds an AMD kernel with 3+ stages); `WarpWmmaAmd` redeclaring `operator()` because pccm does not inherit decorated functions; the even-step argument and the `tile_k % 64` gate; the operand order (elements 8-15 = K 16 + 8(l/16) + i) against the probe; the identity evidence for gfx11, gfx12, CDNA and gfx1250 tile-K-32 kernels; the bf16 64x64x64 slowdown; the SGPR spills of the dense-conv tile-K-64 test kernels on gfx1250. Its message overstates the same-tile gain ("1 to 3 percent ... up to 1.39x on the 262144-row ones" compares different tiles; the measured same-tile range is 0.79x to 1.54x): squash list. Its Test Plan names a scratch script (`build_test_modules.py`): squash list.
- ca18d65: the new `tile_k` parametrization doubles the case count on every platform (MFMA cases at tile K 64 are new on CDNA and have not run anywhere yet); test ids do not depend on the GPU.
- Owed to validators, not run here: the new tile-K-64 test kernels on gfx1100, gfx1201 (16-K steps, 4 per tile) and CDNA (hipRTC MFMA tile K 64).

### CUDA-side changes in 5d42823..ca18d65 (for the nvcc check on the mi355 host)

No header changes and no generated CUDA kernel text changes: the AMD families raise `NotImplementedError` in `_check_family` on a non-HIP build before any of the changed generator code runs. `blockmma/mma.py` is unchanged. Python that is imported on CUDA builds:
- `cumm/gemm/algospec/amd.py` (imported through `algospec/all.py`): `_check_family` assertion text, `MmaAmd` construction (HIP only).
- `cumm/gemm/wmma/amd.py`: new `WarpWmmaAmd` class (pccm class with a decorated `operator()` and `k_steps()`, defined at import), `WarpMmaAmd.__init__` gains `tile_k`.
- `cumm/gemm/amd_iters.py`: new import of `WMMA_K32_GUARD`, `AmdWarpIterator` gains `k32_step`.
- Tests collected on CUDA: `test/test_gemm.py` (`_matrix_params` AmdWmma branch; the test skips on CUDA), `test/test_conv.py` (`matrix_conv_params` imports `GemmAlgo`; skips), `test/test_nvrtc_gemm.py` (`tile_k` parametrization: 8 matrix-instruction cases instead of 4, all skip on CUDA).
- Suggested check: `import cumm.gemm.algospec.all` and `import cumm.conv.algospec.all` on a CUDA build; generated GEMM (sm_80) and conv (sm_75/sm_80) kernel text byte-identical to 5d42823 as in the earlier compile checks; `pytest --collect-only` of the three test files, then a run where an NVIDIA GPU exists (the new cases skip).

### PR-body squash list (additions)

- ae59204's Test Plan: replace `gemm_case.py` and the elided `python -c` with literal commands.
- d6dd959: the same-tile gain sentence is wrong (above); its Test Plan names `build_test_modules.py`, a scratch script.

## Lesson for cuda-to-rocm: a two-stage CUTLASS-style mainloop needs an even number of warp K steps, at least two, and a load map that covers the tile

For the matrix-instruction notes (and faults-*). A pipelined GEMM mainloop of the CUTLASS two-stage kind loads the next global tile at warp step 0, stores the previous one to shared memory at the last warp step, and double buffers the warp fragments by step parity (`fragment[step % 2]`). With one warp step per block tile, the store runs before the load in the same iteration and re-stores the old tile, so every tile after the first is computed from stale data (measured: the output equals 2 * T0 + T1 for three K tiles). With an odd count the fragment slots should trade places at each tile; that case is reasoned from the code, not measured on its own. Neither raises an error. So when a port moves to a matrix instruction with a larger K per instruction (gfx1250's 16x16x32 WMMA instead of a 16-K step), the block tile K must grow with it: tile K / instruction K must be even and at least 2 (here tile K 64 for a 32-K step). Tile K has a second, independent constraint when an operand is K-contiguous in memory: a raked global-load map that puts min(K / vector, 32) threads along K and 32 / that many rows uses fewer than 32 threads whenever K / vector (at most 32) does not divide 32 (tile K 48, 80, 96, 112, 160, 192, 224 and the other such values with 16-byte f16 vectors), so part of every tile is never loaded and leftover threads can read outside it, again silently (measured: a 64x64x96 f16 GEMM wrong in about 5.7% of outputs, a 64x64x48 one wrong even for a single K tile). Code generators should refuse both: the step rule from the instruction K, and load-map coverage checked from the thread map itself (warps x iterations x warp shape equals the tile's access shape, and the warps use every thread), not from a list of K values, since the same tile K is fine when neither operand is K-contiguous, and because the same map breaks in a second way: when the number of warps in the block does not divide the tile's access rows (3, 6, 9 or 12 warps), part of the tile is never loaded at any tile K, whichever operand layout. Seen 2026-12, cumm on gfx1250 and gfx942.

## Lesson for cuda-to-rocm: gfx1250 16x16x32 WMMA pairs A and B by lane half and element for all 16 elements

For the matrix-instruction notes, completing "gfx1250 WMMA is 16x16x32 with the gfx12 operand layout in its low half". A one-hot probe on gfx1250 hardware (`v_wmma_f32_16x16x32_f16`, A with a single 1 at (lane, element), B with distinct values) shows that A's element e in lane half h multiplies B's element e in the same lane half, for all 16 elements, and that D has the gfx12 layout. So any K order shared by A and B gives the same product; loading elements 0-7 as K = 8(l/16)+i and 8-15 as K = 16+8(l/16)+i (two 16-byte LDS reads per 16x16 block) fills the instruction with no zero padding. Seen 2026-12, ROCm 10.2.

### Open for Jeff after this round

(Review 2026-12-09 round 10: the questions "below" were never written here; they are answered under that review's "Questions for Jeff".)

- `test_cublaslt.py` fails all 12 cases on gfx1250 (hipBLASLt heuristic status 3), at 5d42823 too: question 1 below.
- spconv's tile-K-64 entries (above): question 2 below.
- Retiring the padded 16-K path on gfx1250: question 3 below.

## Investigation 2026-12-09: test_cublaslt.py on gfx1250

Requested by Jeff Daily: a read-only investigation (linux-gfx1250, MI450, fleet job, headless) of porter round 10's 12 `test/test_cublaslt.py` failures on gfx1250 (hipBLASLt status 3 from `hipblasLtMatmulAlgoGetHeuristic`; round 10's question 1). No lock taken, no state changed, nothing pushed to the fork; this section is the only write. Shared host: every GPU run went through a job-local guard (`ulimit -c 0`, `timeout 120`, refuse if `sudo -n fuser -v /dev/kfd /dev/dri/renderD*` shows a holder); no holder was seen. `HIP_VISIBLE_DEVICES=0` as pinned.

**Result: (c), a ROCm 10.2 packaging defect, already tracked upstream as https://github.com/ROCm/rocm-libraries/issues/17176 (open). Neither cumm's cuBLASLt mapping (bcc98fd) nor the test is at fault, and no cumm change is needed.** spconv's `TORCH_BLAS_PREFER_HIPBLASLT=0` requirement on this host has the same cause (spconv's notes quote the identical hipBLASLt message).

### Cause

This MI450 is an A0 stepping (ASIC revision 0) that reports plain `gfx1250`. hipBLASLt 1.5 (`hipblasLtGetVersion` 100500, ROCm 10.2.0) then loads `lib/hipblaslt/library/gfx1250v0/` and by design refuses to fall back to `gfx1250/`. Its log, on the first handle:

    rocblaslt error: gfx1250 device with asicRevision 0 (A0) needs the gfx1250v0 GEMM library, but ".../_rocm_sdk_devel/lib/hipblaslt/library/gfx1250v0" holds no Tensile library. Build with the gfx1250v0 subtree (the default for -a gfx1250), or run with HSA_DISABLE_GFX12_STRICT=0 and a gfx1250-strict build. Not falling back to ".../library/gfx1250": its kernels give wrong results on A0.
    rocblaslt error: Cannot read ".../library/gfx1250v0/TensileLibrary_lazy_gfx1250.dat" (or .zlib variant): No such file or directory

The 10.2.0 wheel ships `gfx1250v0/` without any Tensile index. `rocm_sdk_device_gfx1250-10.2.0.dist-info/RECORD` lists 436 `gfx1250v0/` entries (218 files each under `_rocm_sdk_devel` and `_rocm_sdk_libraries`), none of them `.dat`. The same RECORD lists 452 `.dat` entries under `gfx1250/`. So the files were never in the wheel; the job copies did not lose them. Per arch directory (both trees identical):

| directory | files | `.dat.zlib` | `.co` | also missing in v0 |
|---|---|---|---|---|
| `gfx1250/` | 452 | 226 (incl. `TensileLibrary_lazy_gfx1250`, `TensileLiteLibrary_lazy_gfx1250_Mapping`, `hipblasltExtOpLibrary_gfx1250`) | 224 | |
| `gfx1250v0/` | 218 | 0 | 217 | `extop_gfx1250.co`, `hipblasltTransform_gfx1250.hsaco`, and 9 solution code objects (`SS_SS_UA` plain f32 NN/NT/TN and CU96/CU192, `BB_BB_UA` NN, 3 `F8F8_F8F8_UA`) |

Of the 215 code objects the two directories share by name, 111 differ in content, so v0 is a real separate build, not a copy. The image's ROCm 10.1 (`/opt/python-3.11-venv`, used by the image torch) has the same gap: `gfx1250v0/` 194 files, 0 `.dat`. The `.kpack` archives carry only device code embedded in `libhipblaslt.so.1.5`, not Tensile indexes.

Upstream's account (rocm-libraries#17176, hipBLASLt maintainer comment 2026-12-03): the 10.2 packaging step drops `gfx1250v0/`'s `.dat.zlib` files. The packaging fix is ROCm/rocm-systems#13780, which reached TheRock on 2026-10-22 (ROCm/TheRock#9425) but is not in the 10.2 release pins. The 10.3 BKC (`release/bkc/therock-10.3-20261027`) and nightlies from 2026-10-22 ship a complete `gfx1250v0/` (validated there with full `hipblaslt-test`). Develop builds since 2026-11-09 (rocm-libraries PR #15123) drop revision-based selection: an A0 part reports `gfx1250-strict` and loads `library/gfx1250-strict/` (needs `HSA_DISABLE_GFX12_STRICT=0` and a package carrying that directory). Internal ticket ROCM-30193. The upstream check, `ls <prefix>/lib/hipblaslt/library/gfx1250v0/*.dat.zlib | wc -l`, prints 0 here.

### Reproducer and measurements

Standalone hipBLASLt C++ (source at the end of this section), no cumm or pccm involved. It builds the same problem as the test: row-major 133x70x96 computed column-major as c^T = op(b^T) a^T, so A = b (n x k, or k x n with TRANSA T), B = a (TRANSB N), C = D = c. It sweeps 7 type/compute combinations x TRANSA N/T x TRANSB N/T x workspace 0 / 32 MiB, requests 1 algorithm, and when one is found runs it and checks against a float64 host reference. Build: `hipcc -O2 --offload-arch=gfx1250 -std=c++17 repro.cpp -o repro -I$ROOT/include -L$ROOT/lib -lhipblaslt -Wl,-rpath,$ROOT/lib` with `ROOT=$(rocm-sdk path --root)`.

1. Default library path: **56 of 56 fail**, all `heuristic 3 found 0` (`HIPBLAS_STATUS_INVALID_VALUE`), with and without workspace, for f16/f16 compute 16F (the test's f16 case), f16/f16 compute 32F, f32/f32 compute 32F (test), f32 `32F_FAST_TF32`, f16->f32 compute 32F (test), bf16/bf16 and bf16->f32 compute 32F. So the failure has nothing to do with the test's zero workspace, compute types or layouts.
2. `HIPBLASLT_TENSILE_LIBPATH=<root>/lib/hipblaslt/library/gfx1250`, heuristic query only (`REPRO_HEURISTIC_ONLY=1`; no kernel launched, because hipBLASLt says those kernels give wrong results on A0): **56 of 56 return status 0, found 1, `workspaceSize` 0**, including every test combination with workspace 0. So with a complete library, hipBLASLt accepts exactly the attributes the test and cumm's mapping pass (including `HIPBLAS_COMPUTE_16F` with an f16 scale, which gfx90a also serves from its HPA f16 libraries; no architecture ships a non-HPA `HH_HH` library). This rules out (b). The `gfx1250` kernels were deliberately not run on this A0 part.

Note for anyone repeating step 2: with `HIPBLASLT_TENSILE_LIBPATH` set, hipBLASLt reads the index straight from that directory (no arch subdirectory appended), and the A0 guard does not apply. Never use it to run GEMMs on A0.

Comparison with gfx90a (round 8, bcc98fd): the same 12 cases pass there with the same attributes and workspace 0. The image's ROCm 10.1 gfx90a directory ships its `.dat` files (202 files, 101 `.dat`); the 10.2 gfx90a wheel was not inspected here.

### The image torch is not a substitute here

The image torch (`2.16.0a0+git6c3af02`, HIP 7.16, `/opt/python-3.11-venv`) has no gfx1250 kernels (`PYTORCH_ROCM_ARCH` lacks gfx1250): `torch.randn(..., device="cuda")` fails with `hipErrorInvalidImage` on this GPU, with or without `TORCH_BLAS_PREFER_HIPBLASLT=0`. spconv's gfx1250 validation used `torch==2.15.0+rocm10.2.0` with `amd-torch-device-gfx1250` from `stable.repo.amd.com/rocm/whl-next` and recorded the identical hipBLASLt message (spconv notes, "Validation" on linux-gfx1250: plain `torch.mm` fails for f32, f16 and bf16; rocBLAS through `TORCH_BLAS_PREFER_HIPBLASLT=0` is correct). nunchaku's notes record the same with torch 2.14 (lesson "TheRock torch 2.14 on gfx1250 A0 parts"). One cause covers cumm, spconv and nunchaku.

### What is reachable now

`stable.repo.amd.com/rocm/whl-next/` offers `rocm-sdk-device-gfx1250` 10.0.0, 10.1.0 and 10.2.0 only. The public nightly index (`rocm.nightlies.amd.com/whl-multi-arch/rocm-sdk-device-gfx1250/`) ends at 10.1.0a20260822, before the 2026-10-22 fix; `whl-staging-multi-arch` has no gfx1250 device wheel. No wheel with a complete `gfx1250v0/` (or `gfx1250-strict/`) was reachable from this host, so a passing run on this A0 part was not possible.

### For cumm

- No change to cumm, its shim or `test/test_cublaslt.py`. A skip on "no algorithm" would hide a real environment failure, and the test is correct as written.
- On this host with ROCm 10.2, `test_cublaslt.py` fails all 12 cases for an environment reason. A gfx1250 validation at 10.2 should run it, record the 12 failures with the hipBLASLt message and rocm-libraries#17176, and not count them against the port. The other 53 tests are unaffected (round 10: 53 passed, 4 skipped).
- Expected to pass on gfx1250 production parts with 10.2 (the step 2 heuristic result), and on this A0 part with a ROCm build carrying a complete `gfx1250v0/` (10.3 BKC) or `gfx1250-strict/`. Neither was run here.
- No draft issue: rocm-libraries#17176 already has the cause, the fix and the supported pairings from a hipBLASLt maintainer. Our data adds nothing new.

For the nunchaku lesson when it is promoted to `diagnosis.md`: the 10.2 A0 hipBLASLt failure covers f32 too (not only fp16/bf16) and every caller, not only torch. The one-line check is `ls <rocm root>/lib/hipblaslt/library/gfx1250v0/*.dat.zlib | wc -l` (0 means broken), and the upstream reference is rocm-libraries#17176.

### Questions for Jeff

1. How should gfx1250 validation at ROCm 10.2 treat `test_cublaslt.py`'s 12 failures on this A0 host? Recommendation: run it, record the failures as an environment failure citing rocm-libraries#17176, and count the platform on the other tests. Do not skip it in the test, because it passes everywhere the library is complete.
2. Should we add a comment to rocm-libraries#17176 (cumm and spconv as more affected callers, f32 included)? Recommendation: no. The issue already has the root cause, the fix commits and the supported pairings, and our data changes none of them.

### Reproducer source (`repro.cpp`)

```cpp
// Standalone hipBLASLt reproducer for cumm test/test_cublaslt.py.
// The test computes row-major c[m,n] = a[m,k] @ b (b [k,n] or [n,k]) as the
// column-major c^T = op(b^T) a^T: A = b (n x k, or k x n with TRANSA=T),
// B = a (k x m, TRANSB=N), C = D = c (n x m). m, n, k = 133, 70, 96.
// usage: repro [m n k]   (sweeps types, transposes, workspace)
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIPCHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(2);} } while (0)

struct Case {
  const char* name;
  hipDataType in, out, scale;
  hipblasComputeType_t compute;
};

static size_t esize(hipDataType t) {
  switch (t) {
    case HIP_R_16F: case HIP_R_16BF: return 2;
    case HIP_R_32F: return 4;
    default: return 0;
  }
}
static float load(const void* p, size_t i, hipDataType t) {
  switch (t) {
    case HIP_R_16F: return __half2float(((const __half*)p)[i]);
    case HIP_R_16BF: return float(((const hip_bfloat16*)p)[i]);
    default: return ((const float*)p)[i];
  }
}
static void store(void* p, size_t i, hipDataType t, float v) {
  switch (t) {
    case HIP_R_16F: ((__half*)p)[i] = __float2half(v); break;
    case HIP_R_16BF: ((hip_bfloat16*)p)[i] = hip_bfloat16(v); break;
    default: ((float*)p)[i] = v;
  }
}

int main(int argc, char** argv) {
  int64_t m = 133, n = 70, k = 96;
  if (argc == 4) { m = atoll(argv[1]); n = atoll(argv[2]); k = atoll(argv[3]); }
  const char* only = getenv("REPRO_ONLY");
  bool heur_only = getenv("REPRO_HEURISTIC_ONLY") != nullptr;
  hipDeviceProp_t prop;
  HIPCHECK(hipGetDeviceProperties(&prop, 0));
  int ver = 0;
  hipblasLtHandle_t handle;
  if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) { printf("create failed\n"); return 2; }
  hipblasLtGetVersion(handle, &ver);
  printf("device %s (%s), CUs %d, hipBLASLt version %d, m n k %ld %ld %ld\n",
         prop.name, prop.gcnArchName, prop.multiProcessorCount, ver, (long)m, (long)n, (long)k);

  Case cases[] = {
    {"f16 in/out, compute 16F, scale 16F (test f16/f16)", HIP_R_16F, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F},
    {"f16 in/out, compute 32F, scale 32F", HIP_R_16F, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F},
    {"f32 in/out, compute 32F, scale 32F (test f32/f32)", HIP_R_32F, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F},
    {"f32 in/out, compute 32F_FAST_TF32", HIP_R_32F, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F_FAST_TF32},
    {"f16 in, f32 out, compute 32F (test f16/f32)", HIP_R_16F, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F},
    {"bf16 in/out, compute 32F", HIP_R_16BF, HIP_R_16BF, HIP_R_32F, HIPBLAS_COMPUTE_32F},
    {"bf16 in, f32 out, compute 32F", HIP_R_16BF, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F},
  };
  hipblasOperation_t ops[2] = {HIPBLAS_OP_N, HIPBLAS_OP_T};
  size_t workspaces[2] = {0, size_t(32) << 20};
  void* dws = nullptr;
  HIPCHECK(hipMalloc(&dws, workspaces[1]));

  int failures = 0;
  for (auto& cs : cases) {
    if (only && !strstr(cs.name, only)) continue;
    for (int ta = 0; ta < 2; ++ta) for (int tb = 0; tb < 2; ++tb) for (size_t ws : workspaces) {
      hipblasOperation_t opA = ops[ta], opB = ops[tb];
      // column-major A: rows x cols as stored; op(A) is n x k, op(B) is k x m
      int64_t ar = opA == HIPBLAS_OP_N ? n : k, ac = opA == HIPBLAS_OP_N ? k : n;
      int64_t br = opB == HIPBLAS_OP_N ? k : m, bc = opB == HIPBLAS_OP_N ? m : k;
      size_t ie = esize(cs.in), oe = esize(cs.out);
      std::vector<char> hA(ar * ac * ie), hB(br * bc * ie), hD(n * m * oe);
      for (int64_t i = 0; i < ar * ac; ++i) store(hA.data(), i, cs.in, float((i * 7 + 3) % 17 - 8) / 8.f);
      for (int64_t i = 0; i < br * bc; ++i) store(hB.data(), i, cs.in, float((i * 5 + 1) % 13 - 6) / 8.f);
      void *dA, *dB, *dD;
      HIPCHECK(hipMalloc(&dA, hA.size())); HIPCHECK(hipMalloc(&dB, hB.size())); HIPCHECK(hipMalloc(&dD, hD.size()));
      HIPCHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
      HIPCHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));
      HIPCHECK(hipMemset(dD, 0, hD.size()));

      hipblasLtMatmulDesc_t op; hipblasLtMatrixLayout_t lA, lB, lD; hipblasLtMatmulPreference_t pref;
      hipblasStatus_t st = hipblasLtMatmulDescCreate(&op, cs.compute, cs.scale);
      if (st) { printf("desc create %d\n", st); return 2; }
      hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
      hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
      hipblasLtMatrixLayoutCreate(&lA, cs.in, ar, ac, ar);
      hipblasLtMatrixLayoutCreate(&lB, cs.in, br, bc, br);
      hipblasLtMatrixLayoutCreate(&lD, cs.out, n, m, n);
      hipblasLtMatmulPreferenceCreate(&pref);
      uint64_t wsz = ws;
      hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz));
      hipblasLtMatmulHeuristicResult_t heur[1];
      memset(heur, 0, sizeof(heur));
      int found = 0;
      st = hipblasLtMatmulAlgoGetHeuristic(handle, op, lA, lB, lD, lD, pref, 1, heur, &found);
      char result[160] = "";
      bool ok = st == HIPBLAS_STATUS_SUCCESS && found > 0;
      if (ok && heur_only) {
        snprintf(result, sizeof(result), "(heuristic only, not run) wsNeeded %zu", heur[0].workspaceSize);
      } else if (ok) {
        int alpha[2] = {0, 0}, beta[2] = {0, 0};
        if (cs.scale == HIP_R_16F) { *(__half*)alpha = __float2half(1.f); *(__half*)beta = __float2half(0.f); }
        else { *(float*)alpha = 1.f; *(float*)beta = 0.f; }
        hipblasStatus_t ms = hipblasLtMatmul(handle, op, alpha, dA, lA, dB, lB, beta, dD, lD, dD, lD,
                                             &heur[0].algo, ws ? dws : nullptr, ws, 0);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(hD.data(), dD, hD.size(), hipMemcpyDeviceToHost));
        double maxerr = 0;
        for (int64_t j = 0; j < m; ++j) for (int64_t i = 0; i < n; ++i) {
          double ref = 0;
          for (int64_t l = 0; l < k; ++l) {
            float a = opA == HIPBLAS_OP_N ? load(hA.data(), i + l * ar, cs.in) : load(hA.data(), l + i * ar, cs.in);
            float b = opB == HIPBLAS_OP_N ? load(hB.data(), l + j * br, cs.in) : load(hB.data(), j + l * br, cs.in);
            ref += double(a) * b;
          }
          maxerr = fmax(maxerr, fabs(ref - load(hD.data(), i + j * n, cs.out)));
        }
        snprintf(result, sizeof(result), "matmul %d, max|err| %.3g, wsNeeded %zu", ms, maxerr, heur[0].workspaceSize);
        if (ms || maxerr > 0.5) ok = false;
      }
      printf("%-52s A%c B%c ws %8zu: heuristic %d found %d %s%s\n", cs.name,
             opA == HIPBLAS_OP_N ? 'N' : 'T', opB == HIPBLAS_OP_N ? 'N' : 'T', ws, st, found, result,
             ok ? "" : "  <-- FAIL");
      failures += !ok;
      hipblasLtMatmulPreferenceDestroy(pref);
      hipblasLtMatrixLayoutDestroy(lA); hipblasLtMatrixLayoutDestroy(lB); hipblasLtMatrixLayoutDestroy(lD);
      hipblasLtMatmulDescDestroy(op);
      HIPCHECK(hipFree(dA)); HIPCHECK(hipFree(dB)); HIPCHECK(hipFree(dD));
    }
  }
  HIPCHECK(hipFree(dws));
  hipblasLtDestroy(handle);
  printf("failures: %d\n", failures);
  return failures ? 1 : 0;
}
```

## CUDA 12.8 compile check at ca18d65 (2026-12-09, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 10. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` ca18d654987d with 5d42823 (round 9's head) and with upstream d971d02a0b29 (`git merge-base origin/moat-port d971d02` is still d971d02, upstream `HEAD` is still d971d02). Anything that needs an NVIDIA GPU to run is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-10 review holds the lock on another host; head is still ca18d65.

**Result: no CUDA regression.** 5d42823..ca18d65 touches no header, no core_cc source and no build file (`git diff --stat 5d42823 ca18d65 -- include` is empty; the six changed files are `cumm/gemm/{algospec/amd.py,amd_iters.py,wmma/amd.py}` and `test/test_{conv,gemm,nvrtc_gemm}.py`). The generated GEMM and conv kernel text, nvcc command lines, compiler warnings and every cubin `.text` section are identical at 5d42823 and ca18d65, and to d971d02. Every kernel and core_cc object is identical 5d42823 vs ca18d65. ae59204's tile K assertion is never reached on CUDA: `_check_family` is not called at all for any CUDA kernel list or test, and when AMD kernels are requested on a CUDA build it raises `NotImplementedError` on its first line, before the assertion. The new tests are collected and skip cleanly on CUDA without building anything. The known `test_half_to_int8_host_and_device` CUDA host-pass failure is unchanged and reported separately below.

### Evidence

- **Setup:** everything is in `<job>/w-cumm` (`<job>` = this fleet job's directory). Copied, not moved, from the 83faea2 job (`mi355-20261208-164203-nvcc7-cumm-prompt`) with `cp -a`: the scripts, the cccl v2.8.0 clone, and its logs (into `w-cumm/prev/logs`). The repository came over with `git clone --no-local`, remotes set to the fork and upstream, re-fetched (`origin/moat-port` = ca18d65), and push URLs `DISABLED`. Three worktrees of equal path length: `up` = d971d02, `pv` = 5d42823, `hd` = ca18d65. Changed in the copies: the job paths in `env.sh`, the ninja wrapper and `rtct_compare.py`; `kgen_compare.sh` points at the 83faea2 job and its path regex accepts a two-digit job number; `run_wheels.sh`'s `rm -rf` guards its variables (`${W:?}`). New scripts: `trace_check.py` (wraps `_check_family` in both `cumm.gemm.algospec.amd` and `cumm.conv.algospec.amd`, counts calls and tile K assertion failures, then runs a script or pytest) and `amd_on_cuda.py`.
  - Toolchain: nvcc 12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV`, with `$FLEET_VENV/bin` first on PATH after only the ninja wrapper's directory, then `/usr/local/cuda/bin`. pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2 pip-installed into that venv (the same versions as before); it also has pybind11 3.0.1, numpy 1.26.4, ninja 1.13.0 (wrapped to `-j$MAX_JOBS` = 128, the exported value), cmake 3.31.6, pytest 7.3.2.
  - Environment: `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm is not installed; each tree goes on `PYTHONPATH`.
- **core_cc with nvcc** (`run_core.sh`): rc 0 at all three trees, 58 steps, one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`). pv vs hd: command lines identical (58), warnings identical after tree-path normalization (4 lines), all 54 objects identical (23 byte-identical, 31 by `objdump -d`). The command lines also equal the 83faea2 job's (that job's list also carried the JIT `[GCC]` summary lines; compared without them). Import: (12, 8), arch [(8, 0)], `is_hip_build()` False; pv and hd logs identical.
- **Kernel generation and nvcc** (`run_kgen.sh`, fresh build directories, rc 0, `BUILD OK`). GEMM sm_80: 253 steps, 243 nvcc. Conv sm_75 + sm_80: 73 kernel steps, 67 nvcc (plus 5 JIT core_cc lines, left out of the comparison).
  - Kernel command lines and compiler warnings (GEMM 1, conv 67) identical at d971d02, 5d42823 and ca18d65, and equal to the 83faea2 job's lists. The only difference in up's warning list is one `ninja: warning: premature end of file; recovering` line at the top of its log, from ninja, not a compiler.
  - Generated `src` + `include` text byte-identical at all three trees and to the 83faea2 job's tree (GEMM 9125 files, 656830 lines; conv 1394 files, 104310 lines). The one `.gch` per build differs, as in every earlier run (not reproducible between builds). `build.ninja` identical pv vs hd after path normalization.
  - One run's process crashed: the first ca18d65 conv build exited 139 (segfault) after printing `BUILD OK` with all 73 steps done, while the NVRTC script ran at the same time (that NVRTC run also left two output directories incomplete). Not reproduced in 6 fresh conv builds (3 at pv, 3 at hd, each `rm -rf build/kgen_conv` first) and 6 incremental runs, all rc 0; the NVRTC run was repeated alone (below). The conv comparison uses the third fresh pair; its command lines and warnings equal the first run's (JIT lines excluded). Treated as a host or interpreter-exit flake, not a cumm change: nothing in this round's diff is reached by a CUDA conv build.
- **Device code** (`python -I cubin_compare.py`), pv vs hd and up vs hd:
  - GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences.
  - Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences; the same 4 raw `.nv.*` differences before normalization (the `__FILE__` assert string in 4 sm_75 cubins). Whole cubins differ only through nvcc's path-hashed `_INTERNAL_<hash>_` prefix, as before.
- **Kernel host objects** (`objdump_compare.sh`, pv vs hd): GEMM 251/251 (3 byte-, 248 `objdump -d`-identical), conv 71/71 (2 + 69).
- **ae59204 never fires on CUDA** (`trace_check.py`):
  - `gen_lists.py` (87 lists, 371 kernels, every `gen_*params` of `cumm/gemm/main.py` and `cumm/conv/main.py` over Ampere, Turing, Volta and SIMT, 41 kernels over 64 KiB): 0 `_check_family` calls at pv and hd. Algo names, `skipped()` and `smem_size` byte-identical at d971d02, 5d42823, ca18d65 and the 83faea2 job's output.
  - pytest `--collect-only` and full runs of `test_gemm.py`, `test_conv.py`, `test_nvrtc_gemm.py`: 0 calls at pv and hd.
  - `amd_on_cuda.py` deliberately generates AMD kernels on the CUDA build: the tests' `_matrix_params` and `matrix_conv_params` lists for AmdMfma and AmdWmma (including the new tile-K-64 entries) plus GEMM and conv at tile K 16, 48 and 64. hd: 143 calls (pv 138; the 5 extra are the new tile-K-64 test entries), every one `NotImplementedError: Amd{Mfma,Wmma} kernels need a HIP build`, 0 tile K assertion failures, including tile K 16 and 48.
- **New tests under CUDA:**
  - Collection: 26 tests at pv, 30 at hd; the only difference is `test_nvrtc_matrix_instruction_gemm`, 4 -> 8 ids with a `-32`/`-64` suffix. Ids do not depend on the GPU.
  - `test_gemm.py::test_matrix_instruction_kernels`, `test_conv.py::test_matrix_instruction_conv`, `test_nvrtc_gemm.py::test_nvrtc_matrix_instruction_gemm` and both `test_hip_smem_limit`: pv 10 skipped, hd 14 skipped ("device has no AmdMfma/AmdWmma", "HIP build only"), rc 0, no module built (the test build directory was never created). `_device_algos()` returns `[]` on CUDA before touching the device, and the NVRTC test's `not CUMM_HIP_BUILD` short-circuits before `tv.get_device_arch()`.
  - Whole files, pv vs hd: `test_nvrtc_gemm.py` 6 failed / 5 skipped -> 6 failed / 9 skipped; `test_gemm.py` 3 failed / 3 skipped at both; `test_conv.py` 6 failed / 3 skipped at both. The failed sets are identical, and every failure is `cuda failed with error 35 CUDA driver version is insufficient` at the first device tensor (no driver); the SIMT modules build. Results: `cuda-not-validated`.
- **NVRTC** (`run_nvrtc_pvhd.sh`, the 21 cases in four configurations, run alone after the disturbed first run): 0 differences pv vs hd in options, code, headers, error text, PTX, cubin sections and lowered names. Results as before: default, c++17 and cccl fail 21/21; c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases.
- **CUDA wheel** (`run_wheels.sh`, cccl v2.8.0, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`) at pv and hd: both `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`; `setup.py --name` `cumm-cu128` / `cumm`. File list 968 files, identical pv vs hd and to the 83faea2 job's; no `libcublasLt*` (the one `cublasLt` entry is `hip/shim/cublasLt.h`). METADATA `Name`, `Version`, `Requires-Python`, `Requires-Dist` identical (no `rocm[libraries]`). Unpacked contents differ only in the three changed Python files (equal to the tree), `RECORD`, and `core_cc.so`, whose `objdump -d`, `.data` and `.nv_fatbin` are identical; its `.rodata` differs only in the tree path and nvcc's `tmpxft_<pid>` file name. NEEDs `libcudart.so.12`, `libnvrtc.so.12`, `libnvrtc-builtins.so.12.8`, no HIP library. From the unpacked wheel, `import cumm.gemm.algospec.all`, `cumm.conv.algospec.all` and `cumm.gemm.wmma.amd` work (`WarpWmmaAmd`, a pccm class with decorated members, defines at import on CUDA); the import check is identical pv vs hd.
- **Integrity:** `git status --porcelain --untracked-files=no` empty in all three worktrees.

### Known failure, unchanged: `test_half_to_int8_host_and_device` (awaits Jeff's ruling)

Still fails to compile on CUDA, identically at 5d42823 and ca18d65: nvcc's host pass (g++ 13.3) stops with the same two errors at `numeric_convert.h:74` (`conversion from 'const tv::half_t' to 'signed char' is ambiguous`, `round_to_nearest` and `round_toward_zero`). This round did not touch it; it predates the round (see "CUDA 12.8 compile check at 83faea2", which also has the options (a) and (b)).

Not checked: anything running on an NVIDIA GPU (all results above are `cuda-not-validated` for running), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, CUDA 13, clang as nvcc's host compiler. No preprocessed-header comparison this time: the round changes no header.
## Review 2026-12-09, round 10 (linux-gfx942, fleet job, headless): 5d42823..ca18d65

Reviewer role, ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=5`, `ulimit -c 0`, `timeout` around every GPU run. Lock taken from `ported`. Fork cloned fresh at ca18d65 (= `origin/moat-port`, push URL disabled, `protect-fork cumm` run). Environment: the ROCm 10.2.0 SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_bootstrap`, `rocm_sdk_device_gfx942` dist-info), pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied with one `cp -a` from the mi300c-20261208-060146-val1-spconv-gfx942-prompt job venv into `$FLEET_VENV` (its lark 0.12.0 and lark-stubs moved aside first, copied `__pycache__` removed), 16 ROCm console scripts copied and re-shebanged; `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 20.2 s). Comparison worktrees `agent_space/r10/wbase` (5d42823) and `agent_space/r10/whead` (ca18d65), paths of equal length; ninja through a job-local wrapper with `-j$MAX_JOBS` for the code-object builds. Reviewed with the pr-review skill; one independent child agent fact-checked every conclusion below.

**Verdict: changes requested: two findings in code (one a gap in ae59204's own guard, one in d6dd959).** The rest of the round holds: the 32-K step, its gate, the operand layout and the unchanged-paths claim are verified below; the 102 pre-existing kernels are identical on six targets. Earlier reviews stand (5d42823 is an ancestor of ca18d65; the delta is 6 files, +125/-29, and touches nothing they reviewed except `_check_family`'s assertion and the WMMA warp MMA).**

### Finding 1 (changes requested): tile K % 32 still admits silently wrong AMD tiles

`cumm/gemm/algospec/amd.py:61-64` (ae59204) refuses tile K not a multiple of 32 as the guard against silently wrong tiles, but `InputAmd._raked_shape` (`amd.py:121-123`) builds the global-load warp as `contig = min(K / vec, 32)` threads by `32 // contig` rows, which uses fewer than 32 threads, and so loads only part of the tile, whenever K / vec does not divide 32. For f16/bf16 (vec 8) that is tile K 96, 160 and 192 (and 48), all of which pass the new check. Measured on this gfx942 at **ca18d65** (child agent's `agent_space/r10/fc_tk96.py`, rerun by the reviewer): AmdMfma f16->f32 64x64x96 (warp 32x32x96, 6 steps, even) generates and is wrong at every K in {96, 192, 288, 384} (552-568 of 9792 elements mismatched), while 64x64x64 passes at the same K. The child agent's thread-map coverage count at ca18d65 (`tmap_a`/`tmap_b` iterations x warps x warp shape x vector against the tile, both families, six M/N tiles, all four transposes) is incomplete for every tile K 96/160/192 combination (e.g. 64x64x96: 5760 of 6144 elements) and for 48; complete for 32 and 64 everywhere. Pre-existing (5d42823 accepted these tiles too) and no table uses them, so nothing shipped is wrong, but the commit that exists to refuse silently wrong tiles leaves this class open. Fix: refuse a tile whose input thread map does not cover it (simplest: `assert constants.WARP_SIZE % contig == 0` per operand in `InputAmd`, or a coverage assert), keep `% 32` for the pipeline, and test both refusals at generation. It also changes ae59204's account of tile K 48: its 64x64x48 kernel fails on gfx942 even at K = 48, one tile, which the step-parity argument does not predict and the incomplete thread map (6 x 5 = 30 threads) does; the odd-step-count breakage is sound by reading `blockmma/mma.py` but was never measured on its own (tile K 16, 2 x 16 threads, isolates the one-step case and is measured). The fix commit should say so; the lesson "a two-stage CUTLASS-style mainloop needs an even number of warp K steps" should mark the odd case as reasoned and add that a K-contiguous raked load map has its own tile K constraint.

### Finding 2 (changes requested): `WarpWmmaAmd` loses its `TensorViewNVRTC` dependency

`cumm/gemm/wmma/amd.py:197-203` (d6dd959). pccm files each `add_dependency` under the Python class whose `__init__` body is running (`pccm/core/__init__.py` 977-987, 1249-1253, `get_class_deps` 1643), so the `self.add_dependency(TensorViewNVRTC)` in `WarpMmaAmd.__init__` is recorded for `WarpMmaAmd`, not for the subclass; the same mechanism as the porter's note that pccm does not inherit decorated functions. Every generated `mma_ns_wmma/WarpWmmaAmd.h` (51 at head) lacks the `#include <cumm/common/TensorViewNVRTC.h>` and `using TensorViewNVRTC` that all 51 base `WarpMmaAmd.h` have, while still using `tv::array`. It compiles only because its one includer, `Mma.h`, includes the `AmdWarpIterator` headers first (prebuilt), and because the hipRTC program lists `TensorViewNVRTC.h` as header 0 (child agent, `cumm/nvrtc/__init__.py` 288-292); a reorder or any other includer breaks the build. Fix: `self.add_dependency(TensorViewNVRTC)` in `WarpWmmaAmd.__init__` (restores the base text exactly: a pragma-once header already included plus an unused alias, so code objects should not change; check with the same per-kernel comparison). d6dd959's message and notes line 2350 ("differ only by the class name, ...") omit this difference.

### Records corrected in place (no verdict impact)

- Line 408 ("Install as a dependency" guidance for spconv) and line 329 (round-2 constraint list) said AMD tile K "a multiple of 16"; annotated: from ae59204 a multiple of 32, and gfx1250 takes 32-K steps only at tile K a multiple of 64.
- Porter round 10, "Tests (gfx1250)", hipRTC bullet: the parenthetical after "4 skipped" describes the 11 passed cases (on gfx1250 the four skips are AmdMfma); annotated.
- Porter round 10, "Open for Jeff after this round" points at "question 1/2/3 below", which were never written into notes.md; the three questions are answered under "Questions for Jeff" below.

### Checks run (evidence, not findings)

- **Full suite on gfx942** (editable install of the fork clone, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, empty `AMD_COMGR_CACHE_DIR`): `CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **67 passed, 6 skipped** (AmdWmma x6: the two prebuilt WMMA tests and the four hipRTC WMMA cases) in 168.74 s, 82 cache entries. Round 9 on gfx90a was 65/4; the difference is exactly the new `tile_k` parametrization: `test_nvrtc_matrix_instruction_gemm[f16...-AmdMfma-64]` and `[bf16...-AmdMfma-64]` PASSED (the first run of an MFMA tile-K-64 kernel anywhere) and two more WMMA skips. `test_cublaslt.py` 12/12 passed on gfx942. `git status --porcelain --untracked-files=no` empty afterwards.
- **ae59204 on MFMA, measured** (`agent_space/r10/mfma_tk.py`, 5d42823's tree, `CUMM_HIP_ARCH_LIST=gfx942`): AmdMfma f16->f32 64x64xT (warp 32x32xT), M 136, N 72, compared with the float64 reference: T = 16 and T = 48 fail at every K in {48, 96, 144, 192, 264} (100% of elements mismatched; T 48 gives NaNs at K 96 and 264), T = 32 and 64 pass at every K. So tile K 16 is wrong on CDNA too and the `% 32` pipeline rule is needed for both families; the tile K 48 result is confounded by the thread map (finding 1). Generation at ca18d65 (`agent_space/r10/stage3.py`): tile K 16 and 48 refused ("tile K must be a multiple of 32") for both families, 32, 64, 96, 128 generate; 3-stage AMD kernels fail at both commits with the pre-existing `AttributeError: 'AmdSmemIterator' object has no attribute 'can_multistage_load'`, so `MmaMultiStage` (Python arithmetic on `num_warp_mma_iters`) is unreachable for AMD.
- **No existing list is refused**: CUDA families never call `_check_family`; every AMD tile in cumm's tests is tile K 32 (64 in the new entries and in `test_hip_smem_limit`'s 128x128x64), and spconv `moat-port` 26c948f `spconv/core.py` 1349-1377 (`_AMD_SHUFFLE_TILES`, `_AMD_FWD_TILES`, `_AMD_BWD_WEIGHT_TILES`) are all tile K 32.
- **Code objects** (`agent_space/r10/build_mod1.py`, the AmdWmma and AmdMfma GEMM and conv test modules, `CUMM_HIP_ARCH_LIST="gfx1100;gfx1201;gfx1250;gfx90a;gfx942;gfx950"`, both trees; `agent_space/r10/co_cmp.py`: `.hip_fatbin` dumped with `llvm-objcopy`, unbundled per target, `llvm-objdump -d --no-show-raw-insn --no-leading-addr` per kernel, `llvm-readelf --notes` VGPR/SGPR/spill/private/LDS): on all six targets 102 kernels at 5d42823, 107 at ca18d65, **all 102 identical** in instructions and metadata, 5 new (the tile-K-64 test kernels), none removed. Generated sources: MFMA modules byte-identical and `build.ninja` identical (tree name normalized); WMMA tile-K-32 kernels differ only by `WarpMmaAmd` -> `WarpWmmaAmd`, the `k_steps()` function (returning 2) and `WarpMma::k_steps()` in place of the literal 2 in the mainloop. The porter's identity claim is reproduced on gfx1100 and gfx1250 as asked.
- **New kernels**: gfx1250 8 `v_wmma_f32_16x16x32_*` per tile-K-64 kernel (2 x 2 blocks x two 32-K steps), gfx1100 and gfx1201 16 (four 16-K steps); VGPRs 154-162 (gfx1250), 160-206 (gfx1100), 116-164 (gfx1201); SGPR spills 41 and 43 in the two dense-conv tile-K-64 kernels on gfx1250 only, 0 elsewhere. All as the porter recorded.
- **Operand layout in the ISA** (gfx1250, head GEMM f16 64x64x64 `ttt`): every WMMA operand register octet is written by two `ds_load_b128` from the same address register at offsets 32 bytes apart (e.g. `v[58:61]` at `v38`, `v[62:65]` at `v38 offset:32`; B `v[50:53]` at 17408, `v[54:57]` at 17440), i.e. elements 0-7 at K 32k + 8(l/16) and 8-15 at K + 16, the same for A and B, as `AmdWarpIterator.load` (k32 branch, `amd_iters.py` 199-211) and the ctor's 8(l/16) offset give. With the porter's probe (A and B pair by lane half and element for all 16 elements), any order shared by A and B is correct; this one is shared by construction (one iterator class for both).
- **Mainloop argument**: `blockmma/mma.py` stores the global fragment to shared memory at `warp_mma_k == N - 1` before the global load at `warp_mma_k == 0`, and multiplies `warp_frag[k % 2]` after loading `warp_frag[(k + 1) % 2]`; N = 1 re-stores the old tile, odd N leaves the next tile's step 0 reading the stale slot. N = tile K / step K must be even and >= 2: `% 32` for 16-K steps, `% 64` for the 32-K step, exactly `k32_step = family == "wmma" and tile_k % 64 == 0`. `k_index_` counts steps, the stage wrap is `tile_increment(-num_stage * partk * WarpMma::k_steps())`, and the largest K offset read at tile K 64, 2 stages is 3 * 32 + 16 + 8 + 7 = 127 < 128 = `amd_smem_ld` K extent. Tile K 32 on gfx1250 keeps the padded 16-K path (code objects identical to 5d42823's).
- **Tests would catch a wrong K-half pairing**: inputs are uniform(-1, 1) (`gpu_utils.gen_data`), the reference is float64, and the tolerance is about 4 eps_acc sqrt(K) times the output scale; a mispaired half (A and B disagreeing on which K an element holds) or a duplicated half moves every output by O(scale). The prebuilt tile-K-64 cases run K 96 and 264 (2 and 5 tiles, so the stage wrap runs), hipRTC K 96. Test ids (`tile_k` 32/64, fixed descriptor lists) do not depend on the GPU.
- **Commits**: titles 69, 58, 67 characters with `[ROCm]`, AI disclosure, no trailers, ASCII; `jargon.py --port cumm` clean. Statement check of the three messages: ca18d65's counts are right (6 SIMT + 4 AmdWmma + 1 refusal = 11, 4 MFMA skips). Additions to the squash list (message-only, no verdict impact): d6dd959's "no VGPR or SGPR spills" is scoped to a scratch benchmark module, while its own new dense-conv tile-K-64 test kernels spill 41 and 43 SGPRs on gfx1250; d6dd959's source-difference sentence omits the dropped include (moot once finding 2 is fixed); ae59204's "every AMD tile in cumm's tests ... has tile K 32" overlooks `test_hip_smem_limit`'s 128x128x64 (harmless); ae59204's tile-K-48 cause (finding 1).
- **Test strength, observations (not findings)**: the dense-conv tile-K-64 case with C = 16 has zeros in operand elements 8-15, so only the C = 32 case (15 K tiles) checks the pairing in conv; the hipRTC tile-K-64 case runs K 96, two tiles, so the stage wrap is exercised only by the prebuilt K 264 case. A hipRTC K of at least three tiles would cost nothing if the porter touches the test anyway.
- **Speed report**: the bf16 64x64x64 B-transposed slowdown (0.79x at 4096^3, 0.85x at the 262144-row shapes, VGPRs 127 -> 154) is stated plainly in the porter's notes and drives the recommendation to leave 64x64x64 out of spconv; it is missing only from d6dd959's message, whose same-tile sentence is already on the squash list.

### Questions for Jeff

1. **`test_cublaslt.py` fails 12/12 on gfx1250** (hipBLASLt heuristic status 3, also at 5d42823; 12/12 pass on gfx942 here and on gfx90a). The next gfx1250 validation runs the full suite, so it will fail there and `pr-ready` blocks until this is classified. Recommendation: the round-11 porter on gfx1250 runs hipBLASLt's own client from the same SDK (`hipblaslt-bench` with the test's types and layouts) to tell a library gap from a shim defect; a shim defect is fixed in cumm, a library gap gets a drafted ROCm/rocm-libraries issue for you and is recorded against the gfx1250 platform with that issue.
2. **spconv tile-K-64 entries.** Recommendation: yes, as the porter proposes: add `((128, 64, 64), (64, 32, 64))` and `((64, 128, 64), (32, 64, 64))` to spconv's AmdWmma shuffle and forward tables in spconv's next round, after cumm's round 11; not 64x64x64 (slower, and the bf16 B-transposed kernel regresses to 0.79x), no 128x128x64 (over 64 KiB), backward-weight unchanged until measured. spconv's kernels are `mask_sparse`/`increment_k_first`, which cumm's tile-K-64 tests do not run, so spconv's own tests on gfx1250, gfx1100 and gfx1201 are the evidence for them.
3. **Keep the padded 16-K path on gfx1250?** Recommendation: keep it. Tile K 32 cannot take a 32-K step (one step per tile breaks the two-stage pipeline), every kernel in spconv's tables today is tile K 32, and tile K 32 stays fastest at 64 channels; retiring the path would mean dropping all tile-K-32 kernels on gfx1250.

## Porter round 11 -- 2026-12-09, linux-gfx942 (fleet job, headless): review round 10's two findings

Ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=5`, `ulimit -c 0`. Stage `changes-requested` -> `porting` (lock taken by this job). Fork `moat-port` ca18d65 -> **3404f92**, 2 commits on top (no amend, rebase or force), pushed; `advance-head cumm 3404f92...` run. No review PR is recorded, so there were no threads to answer.

Environment: the ROCm 10.2.0 SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_bootstrap`, `rocm-10.2.0` and `rocm_sdk_device_gfx942` dist-info), pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied with one `cp -a` from the mi300c-20261209-022726-review10-cumm-prompt job venv into `$FLEET_VENV` (its lark 0.12.0 and lark-stubs moved to job-local `venv-aside` first, copied `__pycache__` removed); 16 ROCm console scripts copied and re-shebanged. `rocm-sdk version` 10.2.0, `rocm-sdk test` OK (27 tests, 20.1 s). Fork cloned fresh into `projects/cumm/src`, `protect-fork` run, `pip install --no-build-isolation --no-deps -e .` (cumm-rocm102 0.8.2). ninja through a job-local wrapper with `-j$MAX_JOBS` (192).

### Commits

| sha | title |
|---|---|
| 76f35c7 | [ROCm] Refuse AMD tiles whose load thread map misses part of the tile |
| 3404f92 | [ROCm] Give the WMMA warp MMA class its own tensorview dependency |

### 76f35c7: finding 1, the refusal follows from the thread map

`_check_input_coverage(input_spec)` in `cumm/gemm/algospec/amd.py`, called by both AMD algorithm classes (GEMM `AlgoSpecificAmd` after `InputAmd`, conv `AlgoSpecificAmd` after `InputTuring`) and nowhere else. For each of `tmap_a` and `tmap_b` (`PitchLinearWarpRaked`) it asserts `warp_count * iterations * warp_shape == tile_access_shape` and `warp_count.prod() * warp_size == num_threads` ("the A/B load thread map does not cover the tile [r, c]"). The first clause catches a partial tile (the floors in `PitchLinearWarpRaked` are silent because `seq` has no divisibility check); the second catches maps whose warp is not a whole number of threads of the block, whose leftover threads land outside the tile. `% 32` stays as the pipeline rule.

Derivation checked against a brute-force simulation (`agent_space/r11/tmap_sim.py`: enumerates every element each thread loads, from `initial_offset`, `iterations` and `delta` exactly as the generated C++ computes them): both families, M/N tiles 32..256, seven warp tiles, tile K 16..256 step 16, all four transposes, 14336 operand maps. The rule agrees with the simulation for every tile K multiple of 32; it is stricter in 268 cases, all at tile K 48 or 80 (already refused by `% 32`), where leftover threads happen to fill the last rows. Partial maps occur only at tile K 48, 80, 96, 112, 144, 160, 176, 192, 208, 224, 240 and only for a K-contiguous operand; 32, 64, 128 and 256 are complete everywhere. (Review 2026-12-09 round 11: true only for power-of-two block warp counts, which is all that grid had. With 3, 6, 9 or 12 warps (e.g. 96x64x32 with 32x64 warp tiles, or 32x96x64 with 32x32) the strided warp count does not divide the access rows and maps are incomplete at tile K 32, 64 and 128 too, on operands that are not K-contiguous; the rule refuses all of them, agreeing with the review's simulation in 1440 of 1440 such specs. Among multiples of 32, tile K 224 (28 vectors along K, e.g. 32x32x224, 59136 bytes of shared memory) is a fourth feasible refused value beside 96, 160 and 192.) 64x64x96: A row-major 6016/6144 elements (MFMA) or 5888/6144 (WMMA) loaded, with 128/256 accesses outside the tile.

Consequence: the rule refuses 64x64x96 when A is row-major or B is transposed (K contiguous) and accepts it with A transposed and B row-major (both maps complete). The accepted case is correct on this GPU (`agent_space/r11/tk96_accepted.py`): AmdMfma 64x64x96, 32x64x96, 64x32x96, warp 32x32x96, f16->f32 and bf16->bf16, A transposed, M 136, N 72, K in {96, 192, 288, 384, 264} -> **30/30 pass** against float64. So a K-list rule would refuse correct kernels; the thread-map rule refuses exactly the incomplete ones.

Generation evidence (`agent_space/r11/check_lists.py`, which wraps `_check_input_coverage` to count calls, log `check_lists.log`):
- cumm tests: `_matrix_params` AmdMfma 40 / AmdWmma 43 kernels, `matrix_conv_params` 11 / 13, the hipRTC test tiles 4 / 4, `test_hip_smem_limit`'s 128x128x64 MFMA 1: every one checked, 0 refused.
- spconv `moat-port` 26c948f (`spconv/core.py` loaded with a stub `spconv.constants`): `SHUFFLE_AMD_PARAMS` 24 and `IMPLGEMM_AMD_PARAMS` 128 kernels (12 distinct tile/warp-tile/family combinations, forward, backward input and backward weight, `access_per_vector` 0 and 1): all checked, 0 refused.
- CUDA and SIMT: every other list in that core.py (Ampere 276, Turing 210 + 24, Volta 38 + 15, Simt 100 + 45 + 45, SimtDP4A 48, the ALL/BUILD aggregates) generated on this HIP build: **0 calls** of the check.
- 64x64x96, all four transposes, both families: refused for (F,F), (F,T), (T,T) ("the A/B load thread map does not cover the tile [64, 96]"), generated for (T,F) (complete, see above).
- New tests `test_gemm.py::test_amd_tile_refused` (tile K 16, 48 refused as "multiple of 32"; 96, 160, 192 with (F,F) and (T,T) refused as "does not cover"; 32, 64, 128 generate) and `test_conv.py::test_amd_tile_refused` (forward and backward input 64x64x96 refused, 64x64x64 generates), both families, generation only, skip on non-HIP builds. With the `cumm/` change stashed: 4 failed (DID NOT RAISE); with it: 4 passed.

### 3404f92: finding 2

`WarpWmmaAmd.__init__` calls `self.add_dependency(TensorViewNVRTC)` itself. Code-object comparison as in the review (`agent_space/r11/build_mod1.py` and `co_cmp.py` copied from the review job; worktrees `agent_space/r11/wbase` = ca18d65 and `whead` = the round's tree, equal-length paths; the AmdWmma and AmdMfma GEMM and conv test modules, `CUMM_HIP_ARCH_LIST="gfx1100;gfx1201;gfx1250;gfx90a;gfx942;gfx950"`; disassembly with the llvm tools of the image's 10.1 SDK, since the job shell resolved `rocm-sdk path --root` there; the code objects themselves were built by the 10.2 SDK):
- Generated `WarpWmmaAmd.h`: 56 at both trees (GEMM 43, conv 13); with the tensorview include 0 at ca18d65, **56** now. The whole generated `include` and `src` trees differ by exactly the include and the `using TensorViewNVRTC` line in those 56 files; MFMA modules identical; `build.ninja` identical after path normalization.
- Code objects: **107 of 107 kernels identical** (instructions and VGPR/SGPR/spill/scratch/LDS/AGPR notes) on gfx1100, gfx1201, gfx1250, gfx90a, gfx942 and gfx950; 0 differ, 0 gone, 0 new. The 107 are the 102 pre-round-10 kernels plus round 10's 5 tile-K-64 kernels. Compile only for the five targets other than gfx942. The same comparison covers 76f35c7 (both commits are in `whead`), which emits no code.

### Tests (gfx942)

Full suite at 3404f92's tree, editable install, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, empty `AMD_COMGR_CACHE_DIR`: `CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **71 passed, 6 skipped** (AmdWmma x6) in 168.9 s, 82 cache entries. The review had 67/6; the difference is the 4 new refusal tests. `test_cublaslt.py` 12/12 passed. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at 3404f92. `jargon.py --port cumm` clean, `prose.py` clean on both messages, `audit-commits cumm` OK.

### What the review must check

- Only ca18d65..3404f92 (2 commits, 5 files).
- 76f35c7: that the two-clause coverage assertion is the right reading of `PitchLinearWarpRaked` (including the `is_sparse` case, where `num_threads` is below the block's threads and the rest are skipped) and that it is applied to every AMD input spec (GEMM `InputAmd`, conv `InputTuring`); that it accepting 64x64x96 with A transposed and B row-major is right (simulation plus the 30 GPU cases above); that nothing CUDA reaches it (the call sites, plus the 0-call count over spconv's CUDA lists); that cumm's test tiles and spconv's tables pass. The message's figure "about 5.7%" is the review's 552-568 of 9792.
- 3404f92: the 56 headers and the 107 identical code objects.
- Notes corrected in place: round 10's "ae59204" paragraph (tile K 48 was a partial load, the odd-step case is reasoned, not measured), the lesson (retitled; adds the load-map constraint), the "Install as a dependency" tile K line and the round-2 constraint line.

### What the CUDA nvcc check must cover (mi355 host)

No header, core_cc source or build file changed; the CUDA kernel generators are untouched. Python imported on CUDA builds: `cumm/gemm/algospec/amd.py` (new function, called only from the AMD class), `cumm/conv/algospec/amd.py` (one more import and call), `cumm/gemm/wmma/amd.py` (one `add_dependency` in `WarpWmmaAmd.__init__`, run only when an AMD kernel is generated, which raises `NotImplementedError` first on CUDA). Tests: the two new `test_amd_tile_refused` tests skip on CUDA ("HIP build only"). Suggested: the earlier compile check's kernel-text, nvcc command line and cubin comparison at ca18d65 vs 3404f92 (expect identical); `trace_check.py` extended to count `_check_input_coverage` calls (expect 0 over `gen_lists.py` and the three test files); `pytest --collect-only` of `test_gemm.py` and `test_conv.py` (4 new ids, all skip); the CUDA wheel file list.

### PR-body squash list (additions)

- ae59204's tile-K-48 sentence: the measured cause is the partial load (fixed in 76f35c7), not only the odd step count; and "every AMD tile in cumm's tests ... has tile K 32" overlooks `test_hip_smem_limit`'s 128x128x64 (as the review noted).
- d6dd959: the source-difference sentence omits the dropped include (fixed by 3404f92) and "no VGPR or SGPR spills" (review round 10).

### Questions for Jeff

1. The prompt asked to show 64x64x96 refused. The rule derived from the thread map refuses it for three of the four transposes and accepts it with A transposed and B row-major, where both load maps are complete and the kernels pass on gfx942 (30/30). Keep it that way? Recommendation: yes; refusing by K value would also refuse correct kernels, and no table uses tile K 96 either way.

## CUDA 12.8 compile check at 3404f92 (2026-12-09, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 11. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 3404f92990f9 with ca18d65 (round 10's head) and with upstream d971d02a0b29 (`git merge-base origin/moat-port d971d02` is still d971d02, upstream `HEAD` is still d971d02). Anything that needs an NVIDIA GPU to run is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-11 review holds the lock on linux-gfx942; head is still 3404f92 (`git ls-remote` at the end of the run).

**Result: no CUDA regression.** ca18d65..3404f92 touches no header, no core_cc source and no build file (five files: `cumm/conv/algospec/amd.py`, `cumm/gemm/algospec/amd.py`, `cumm/gemm/wmma/amd.py`, `test/test_conv.py`, `test/test_gemm.py`, +70/-1). The generated GEMM and conv kernel sources, nvcc command lines, compiler warnings and every cubin `.text` section are identical at ca18d65 and 3404f92, and to d971d02. Every kernel host object and core_cc object is identical ca18d65 vs 3404f92. 76f35c7's `_check_input_coverage` is never called for any CUDA kernel list or test: on a CUDA build an AMD algorithm raises `NotImplementedError` in `_check_family`, which runs before `InputAmd`/`InputTuring` and before the coverage check, and no CUDA or SIMT path calls either function. 3404f92's `WarpWmmaAmd.__init__` is likewise never run on CUDA. The four new `test_amd_tile_refused` tests are collected and skip cleanly ("HIP build only") without building anything. The known `test_half_to_int8_host_and_device` CUDA host-pass failure is unchanged and reported separately below.

### Evidence

- **Setup:** everything is in `<job>/w-cumm` (`<job>` = this fleet job's directory). Copied, not moved, from the ca18d65 job (`mi355-20261209-022729-nvcc10-cumm-prompt`) with `cp -a`: the scripts, the cccl v2.8.0 clone, its logs (into `w-cumm/prev/logs`) and its copy of the 83faea2 logs. The repository came over with `git clone --no-local`, remotes set to the fork and upstream, re-fetched (`origin/moat-port` = 3404f92), push URLs `DISABLED`. Three worktrees of equal path length: `up` = d971d02, `pv` = ca18d65, `hd` = 3404f92; `prep_tree.sh` wrote `cumm/__version__.py` (untracked) in each. Nothing was imported or run from the earlier job's directory; it was only read for comparison (its logs and its ca18d65 generated tree). Changed in the copies: the job paths in `env.sh` and the ninja wrapper; `kgen_compare.sh` compares against the ca18d65 job's tree; `rtct_compare.py`'s job regex gains this job; `amd_on_cuda.py` also generates tile K 96 (all transposes); `trace_check.py` now also wraps `_check_input_coverage` (in both `cumm.gemm.algospec.amd` and `cumm.conv.algospec.amd`, which imports it by name; reports `has_coverage` False at ca18d65) and counts `WarpWmmaAmd.__init__` calls.
  - Toolchain: nvcc 12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), libnvrtc 12.8, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV`, with only the ninja wrapper's directory before `$FLEET_VENV/bin` on PATH, then `/usr/local/cuda/bin`. pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2 pip-installed into that venv with `$FLEET_VENV/bin/python -m pip` (the same versions as before; the venv had lark 0.12.0); pybind11 3.0.1, numpy 1.26.4, ninja 1.13.0 (wrapped to `-j$MAX_JOBS` = 128, the exported value), cmake 3.31.6, pytest 7.3.2.
  - Environment: `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm is not installed; each tree goes on `PYTHONPATH`.
- **core_cc with nvcc** (`run_core.sh`): rc 0 at all three trees, 58 steps (after dropping the JIT `[GCC]`/`[NVCC]` summary lines), one nvcc TU (`CompileInfo_get_compiled_cuda_version.cu`). pv vs hd: command lines identical, warnings identical after tree-path normalization and sorting (the 3 `#pragma once in main file` lines twice, for the explicit and the JIT build, plus nvcc's pre-sm_75 deprecation note), all 54 objects identical (23 byte-identical, 31 by `objdump -d`). The 58 command lines equal the ca18d65 job's. Import: (12, 8), arch [(8, 0)], `is_hip_build()` False; pv and hd logs identical.
- **Kernel generation and nvcc** (`run_kgen.sh`, fresh build directories, all six builds rc 0 with `BUILD OK`). GEMM sm_80: 253 steps, 243 nvcc. Conv sm_75 + sm_80: 78 steps, 67 nvcc (73 kernel steps plus 5 JIT core_cc lines).
  - Kernel command lines and compiler warnings (GEMM 1, conv 67) identical at d971d02, ca18d65 and 3404f92, and equal to the ca18d65 job's lists. This time up's warning list has no ninja "premature end of file" line, so it is identical outright.
  - Generated `src` byte-identical at all three trees and to the ca18d65 job's tree; `include` identical except the one `.gch` per build (not reproducible between builds, as in every earlier run). GEMM 9125 files, 656830 lines; conv 1394 files, 104310 lines (without the `.gch`), the same counts as before. `build.ninja` identical pv vs hd after path normalization.
  - No crash this time: the kernel builds ran alone, before the Python checks and tests.
- **Device code** (`python -I cubin_compare.py`), pv vs hd and up vs hd:
  - GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences, 0 raw `.nv.*` differences.
  - Conv: 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences; the same 4 raw `.nv.*` differences before normalization (the `__FILE__` assert string in 4 sm_75 cubins). Whole cubins differ only through nvcc's path-hashed `_INTERNAL_<hash>_` prefix, as before.
- **Kernel host objects** (`objdump_compare.sh`, pv vs hd): GEMM 251/251 (3 byte-, 248 `objdump -d`-identical), conv 71/71 (2 + 69).
- **76f35c7 and 3404f92 never run on CUDA** (`trace_check.py`):
  - `gen_lists.py` (87 lists, 371 kernels, every `gen_*params` of `cumm/gemm/main.py` and `cumm/conv/main.py` over Ampere, Turing, Volta and SIMT, 41 kernels over 64 KiB): 0 `_check_family` calls, 0 `_check_input_coverage` calls, 0 `WarpWmmaAmd.__init__` at pv and hd. Algo names, `skipped()` and `smem_size` byte-identical at d971d02, ca18d65, 3404f92 and the ca18d65 job's output.
  - pytest `--collect-only` and full runs of `test_gemm.py`, `test_conv.py`, `test_nvrtc_gemm.py`, and the AMD-only test selection below: 0 calls of all three at pv and hd.
  - `amd_on_cuda.py` deliberately generates AMD kernels on the CUDA build: the tests' `_matrix_params` and `matrix_conv_params` lists for AmdMfma and AmdWmma plus GEMM and conv at tile K 16, 48, 64 and 96 (96 is the tile 76f35c7 refuses for three of four transposes). pv and hd: 155 `_check_family` calls each, every one `NotImplementedError: Amd{Mfma,Wmma} kernels need a HIP build` (gemm 56 + 59, conv 19 + 21), 0 tile K assertions, 0 coverage calls, 0 `WarpWmmaAmd` constructions.
- **New tests under CUDA:**
  - Collection (`test_gemm.py test_conv.py test_nvrtc_gemm.py`): 30 tests at pv, 34 at hd; the only difference is the four new ids `test_gemm.py::test_amd_tile_refused[AmdMfma|AmdWmma]` and `test_conv.py::test_amd_tile_refused[AmdMfma|AmdWmma]`. Ids do not depend on the GPU.
  - `test_matrix_instruction_kernels`, `test_matrix_instruction_conv`, `test_nvrtc_matrix_instruction_gemm`, both `test_hip_smem_limit`, and at hd both `test_amd_tile_refused`: pv 14 skipped, hd 18 skipped ("device has no AmdMfma/AmdWmma", "HIP build only"; the 4 new ones "HIP build only" at `test_gemm.py:328` and `test_conv.py:611`), rc 0, no module built (the test build directory was never created). The new tests' skip comes after only Python imports of `cumm.gemm`/`cumm.conv` modules, which load on CUDA.
  - Whole files, pv vs hd: `test_gemm.py` 3 failed / 3 skipped -> 3 failed / 5 skipped; `test_conv.py` 6 failed / 3 skipped -> 6 failed / 5 skipped; `test_nvrtc_gemm.py` 6 failed / 9 skipped at both. The failed sets are identical (and test_gemm's equals the ca18d65 job's), and every failure is `cuda failed with error 35 CUDA driver version is insufficient` at the first device tensor or device query (no driver); the SIMT modules build. Results: `cuda-not-validated`.
- **NVRTC** (`run_nvrtc_pvhd.sh`, the 21 cases in four configurations): 0 differences pv vs hd in options, code, headers, error text, PTX, cubin sections and lowered names. Results as before: default, c++17 and cccl fail 21/21; c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases.
- **CUDA wheel** (`run_wheels.sh`, cccl v2.8.0, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`) at pv and hd: both `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`; `setup.py --name` `cumm-cu128` / `cumm`. File list 968 files, identical pv vs hd and to the ca18d65 job's; no `libcublasLt*` (the one `cublasLt` entry is `hip/shim/cublasLt.h`). METADATA `Name`, `Version`, `Requires*` identical. Unpacked contents differ only in the three changed Python files (each equal to the tree), `RECORD`, and `core_cc.so`, whose `objdump -d`, `.data` and `.nv_fatbin` are identical. NEEDs `libcudart.so.12`, `libnvrtc.so.12`, `libnvrtc-builtins.so.12.8`, no HIP library. From the unpacked wheel, `import cumm.gemm.algospec.all`, `cumm.conv.algospec.all` and `cumm.gemm.wmma.amd` work on CUDA (hd has `_check_input_coverage`, pv does not); the tensorview import check is identical pv vs hd.
- **Integrity:** `git status --porcelain --untracked-files=no` empty in all three worktrees.

### Known failure, unchanged: `test_half_to_int8_host_and_device` (awaits Jeff's ruling)

Still fails to compile on CUDA, identically at ca18d65 and 3404f92 and to the ca18d65 job's log: nvcc's host pass (g++ 13.3) stops with the same two errors at `numeric_convert.h:74` (`conversion from 'const tv::half_t' to 'signed char' is ambiguous`, `round_to_nearest` and `round_toward_zero`; candidates `operator float`, `operator double`, `operator bool`). This round did not touch it; it predates the round (see "CUDA 12.8 compile check at 83faea2", which has the options (a) and (b)).

Not checked: anything running on an NVIDIA GPU (all results above are `cuda-not-validated` for running), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, CUDA 13, clang as nvcc's host compiler. No preprocessed-header comparison: the round changes no header.
## Review 2026-12-09, round 11 (linux-gfx942, fleet job, headless): ca18d65..3404f92

Reviewer role, ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=5`, `ulimit -c 0`. Lock taken from `ported`. Fork cloned fresh at 3404f92 (= `origin/moat-port`, push URL disabled, `protect-fork cumm` run), `pip install --no-build-isolation --no-deps -e .`. Environment: the ROCm 10.2.0 SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, `rocm_bootstrap`, `rocm-10.2.0` and `rocm_sdk_device_gfx942` dist-info), pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied with one `cp -a` from the mi300c-20261209-025438-port11-cumm-prompt job venv into `$FLEET_VENV` (its lark 0.12.0 and lark-stubs moved to job-local `venv-aside` first, copied `__pycache__` removed), 16 ROCm console scripts copied and re-shebanged; `rocm-sdk version` 10.2.0, `rocm-sdk test` 27 tests: one failure on the first run (output not kept), OK on the immediate rerun (20.6 s). Reviewed with the pr-review skill; one independent child agent fact-checked every conclusion with its own scripts (`agent_space/fc/`), and the reviewer reproduced the one new fact it raised. Round 10's other conclusions stand: the delta (5 files, +70/-1) touches only `_check_input_coverage` and its two call sites, the `WarpWmmaAmd` constructor and two new generation tests.

**Verdict: review passed. No finding in code, tests or docs.** Records were corrected in place (below). Message-only items go on the squash list.

### Records corrected in place (no verdict impact)

- Line 408 (spconv "Install as a dependency" constraints): the refused set now names tile K 224 and the non-power-of-two warp counts.
- Porter round 11, "Partial maps occur only at tile K 48 ... 32, 64, 128 and 256 are complete everywhere": annotated. The porter's grid had only power-of-two warp counts. With 3, 6, 9 or 12 warps in the block, `PitchLinearWarpRaked`'s strided warp count does not divide the access rows. Maps are then incomplete at tile K 32, 64 and 128 too, on operands that are not K-contiguous: for example, 32x96x64 with 32x32 warp tiles (3 warps) loads 1536 of A's 2048 elements in every layout, (T,F) included. The child agent found this; the reviewer reproduced it (`agent_space/r11rev/cov_sim.py` judge over M/N in {32,64,96,128,192,256}, warp tiles 16/32/64, tile K 32/64/128, all transposes, both families: 1440 specs with a non-power-of-two warp count, 1020 incomplete, and the rule agrees with the simulation in all 1440). The code refuses all of them. It is the porter's account that is narrower than the code.
- The lesson ("a two-stage CUTLASS-style mainloop needs ... a load map that covers the tile"): the K-vector condition is bounded ("at most 32", which every 2-stage f16 tile within 64 KiB satisfies; at K / vector > 32 that is not a multiple of 32, the warp has all 32 threads and the map is still incomplete). The example list adds 80, 112 and 224. A sentence on the warp-count mechanism was added, because it is the second reason to check coverage from the map rather than from a K list.

### Checks run (evidence, not findings)

- **Full suite on gfx942** (editable install, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, empty `AMD_COMGR_CACHE_DIR`): `CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **71 passed, 6 skipped** (AmdWmma x6), 167.1 s, 82 cache entries; the same as round 11. `git -C projects/cumm/src status --porcelain --untracked-files=no` is empty afterwards.
- **The rule against the reviewer's own element-coverage simulation** (`agent_space/r11rev/cov_sim.py`, written for this review). For each thread of the block, it enumerates every element loaded, from `warp_shape`, `warp_count`, `iterations`, `delta` and `element_per_acc` as the generated `initial_offset` and the s/c loops use them (skipped threads of an `is_sparse` map excluded). A spec is complete when every tile element is loaded and no access falls outside the tile. Grid: `InputAmd` for both families, M/N in {32,64,128,256}, warp tiles 16..128 with at most 16 warps, tile K 16..256 step 16, all four transposes, 16152 specs. The rule never accepts an incomplete spec (0). It refuses 95 complete specs, all at tile K 48 or 80, which `% 32` already refuses. At every multiple of 32 the rule and the simulation agree. In this power-of-two grid, incomplete maps occur at tile K 48, 80, 96, 112, 144, 160, 176, 192, 208, 224 and 240. For 64x64x96: (F,F), (F,T) and (T,T) are refused, and the map of the K-contiguous operand loads 6016/6144 elements (MFMA) or 5888/6144 (WMMA), with 128 or 256 accesses outside the tile. (T,F) is accepted, with both maps complete. The child agent's independent sweep (`agent_space/fc/`, 2308 InputAmd maps plus 24850 generic `PitchLinearWarpRaked` maps that also cover conv's `InputTuring` warps) found 0 accepted-but-incomplete maps. It also noted that skipped threads of a sparse map repeat thread 0's in-bounds loads and stores (benign, pre-existing).
- **Call sites**: `_check_input_coverage` is called only at `cumm/gemm/algospec/amd.py:429` and `cumm/conv/algospec/amd.py:45`, both inside `AlgoSpecificAmd`, which is reached only through `ALGO_TO_SPEC` for `AmdMfma`/`AmdWmma`. On a non-HIP build, `_check_family` raises before the check.
- **Lists**: the check, wrapped to judge each call against the simulation:
  - cumm `_matrix_params` (AmdMfma 40 params / 78 checks, AmdWmma 43 / 81) and `matrix_conv_params` (11 / 20, 13 / 24): 0 refused, 0 incomplete.
  - spconv `moat-port` 26c948f (`agent_space/spconv`, `core.py` loaded with a stub `spconv.constants`): `SHUFFLE_AMD_PARAMS` 24 params / 176 checks and `IMPLGEMM_AMD_PARAMS` 128 / 128: 0 refused, 0 incomplete.
  - Every CUDA and SIMT list in that file (Ampere 276, Turing 210 + 24, Volta 38 + 15, Simt 100 + 45, SimtDP4A int8 48): **0 calls**.
  - The child agent also generated the hipRTC tiles and `test_hip_smem_limit`'s 128x128x64: 0 refused.
- **The accepted 64x64x96 layout on this GPU** (`agent_space/r11rev/tk96_gpu.py`, the project's `build_gemm_module`/`run_gemm_case` with their float64 reference and tolerance):
  - Setup: AmdMfma, A transposed and B row-major, tiles 64x64x96 (warp tiles 32x32, 64x32, 64x64) and 32x64x96 (warp 32x32), each f16->f32, f16->f16 and bf16->bf16; a ShuffleAB (wgrad, split-K serial) 64x64x96 kernel; and a 64x64x64 control.
  - Shapes: (136, 72, K) for K in {40, 96, 104, 192, 200, 264, 288, 384, 1000}, plus (1000, 136, 264), (64, 64, 96) and (129, 67, 1000), seeds 0 and 1.
  - Result: **308 passed, 0 failed** (14 kernel/shape pairs unsupported by alignment). K 40 is less than one tile, and 104, 200, 264 and 1000 are not multiples of 96.
  - Negative control, the same harness with the check disabled: (F,F) and (T,T) 64x64x96 **fail 44 of 44** cases. (F,F) has 272/9792 elements wrong at every K, i.e. A rows 61 and 63 of each 64-row tile, which is what the map predicts. (T,T) has 4.6% to 6.7% wrong.
  - The fraction varies between runs, because missed elements read stale LDS: round 10 saw 552-568/9792 for the same (F,F) kernel. The "about 5.7%" in 76f35c7's message is that measured run.
  - The child agent separately ran 64x64x96 (T,F) f16->f16 and bf16->f32 at (136,72,200), (1000,136,264) and (64,64,40): 6/6 pass.
  - The porter's recommendation to keep accepting it is sound: both maps are complete, the kernels are correct, and a K-list rule would refuse correct kernels.
- **3404f92, generated sources and code objects**: worktrees `agent_space/r11rev/wa` (ca18d65) and `wb` (3404f92), paths of equal length. Both build the AmdMfma and AmdWmma GEMM and conv test modules with `CUMM_HIP_ARCH_LIST="gfx1100;gfx1201;gfx1250;gfx90a;gfx942;gfx950"` (`build_mods.py`, ninja wrapped with `-j$MAX_JOBS`).
  - Headers: 56 `WarpWmmaAmd.h` in each tree; with the tensorview include, 0 at ca18d65 and 56 at 3404f92.
  - Generated sources: same 3973 files. After path normalization, they differ by exactly 56 `#include <cumm/common/TensorViewNVRTC.h>` and 56 `using TensorViewNVRTC` lines.
  - Code objects (`co_compare.py`): each `.hip_fatbin` dumped and unbundled per target, `llvm-objdump -d --no-show-raw-insn --no-leading-addr` split per kernel, and the VGPR/SGPR/spill/AGPR/private/LDS metadata compared. Result: **107 kernels on each of the six targets, all identical** (2,455,075 instruction lines per tree), 0 new, 0 gone. pccm's per-class dependency recording (`pccm/core/__init__.py` 977-987, 1249-1253, 1643) was confirmed by the child agent.
- **New tests**: with ca18d65's `cumm/` and 3404f92's tests, 4 failed (DID NOT RAISE); at 3404f92, 4 passed (child agent).
  - Observations, not findings: the conv test's two refusals are both on operand A; operand B is covered by the GEMM test's (T,T), and the function is shared.
  - Neither test pins the accepted 64x64x96 (T,F).
  - The 16/48 cases test ae59204's existing rule.
- **Commits**: titles 69 and 65 characters, `[ROCm]` (both changes are AMD-only), AI disclosure, no trailers, ASCII; `jargon.py --port cumm` clean, `prose.py` clean on both bodies, `audit-commits cumm` OK. 3404f92's statements are all reproduced above.
- **Code comment, observation**: `_check_input_coverage`'s comment (`cumm/gemm/algospec/amd.py:68-70`) names only the contiguous-extent cause; the warp-count cause is also caught. The comment is not wrong, and the check is general.

### PR-body squash list (additions)

- 76f35c7's message gives the contiguous-extent mechanism and "tile K 96, 160 or 192" as if complete. 224 (28 threads along K, a feasible tile) is missing. Block warp counts of 3, 6, 9 or 12 make maps incomplete at any tile K; the check refuses these too. "min(contiguous extent / 8, 32) threads" describes the GEMM map for 16-bit types, while conv's `InputTuring` uses a 4x8 warp on its operand that is not K-contiguous. One sentence fixes it: the check refuses any map that does not tile the access shape, including these.

### Questions for Jeff

None new. Porter round 11's question (keep accepting 64x64x96 with A transposed and B row-major) is answered by this review's evidence: yes, keep it.

## Validation 2026-12-09 (linux-gfx942, fleet job, headless): revalidation at 3404f92 after rounds 8-11

Requested by Jeff Daily: validator for linux-gfx942 (wave64) at fork `moat-port` **3404f92** (`review-passed`, no upstream PR), the revalidation after porter rounds 8-11. Host MI300X (`gfx942:sramecc+:xnack-`), GPU pinned by the dispatcher with `HIP_VISIBLE_DEVICES=5`; every GPU run under `ulimit -c 0` and `timeout`. Fork cloned fresh into `projects/cumm/src` (HEAD 3404f92990f9, push URL `DISABLED`, local `main` from `origin/main`, `protect-fork cumm` run). Nothing pushed to the fork. **Result: pass, `completed` at 3404f92.**

Toolchain: the ROCm 10.2.0 SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`), `rocm_sdk*`, `rocm_bootstrap` and the `rocm`, `rocm_sdk_{core,devel,libraries}`, `rocm_sdk_device_gfx942` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied (not moved) with one `cp -a` from the finished mi300c-20261209-031530-review11-cumm-prompt job venv into `$FLEET_VENV`; the job's inherited ROCm 10.1 base links (symlinks only) moved to job-local `venv-base-links-aside` and its lark 0.12.0 / lark-stubs to `venv-aside`; copied `__pycache__` removed; 16 ROCm console scripts copied and re-shebanged. Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = `<venv>/lib/python3.11/site-packages/_rocm_sdk_devel` (`rocm_version.h` 10.2.0), `rocm-sdk test` OK (27 tests in 20.6 s). The image's `ROCM_VERSION=10.1` variable unset (cumm does not read it); `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_ROCM`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH`, `PYTHONPATH` unset; no nvcc on PATH. ninja through a job-local wrapper with `-j$MAX_JOBS` (192). Python 3.11.17, pytest 7.3.2, ninja 1.13.0, g++ 13.3.0.

Compiler the builds invoke (`compiler__cu` in the `build.ninja` of the editable core_cc and of the wheel build): `<venv>/.../_rocm_sdk_devel/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", with `--offload-arch=gfx942`; `.cc` through system g++. Editable install: `CUMM_HIP_ARCH_LIST=gfx942 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -e projects/cumm/src` -> `cumm-rocm102-0.8.2`; core_cc links `libamdhip64.so.7` and `libhiprtc.so.7` from that root; `tv.get_device_arch()` `gfx942:sramecc+:xnack-`, `CUMM_ROCM_BUILD_VERSION` (10, 2).

### Full suite (clean `test/build`, empty comgr cache)

    rm -rf cumm/build test/build cumm/core_cc*.so; find . -name __pycache__ -prune -exec rm -rf {} +   # new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 168.96s

82 comgr cache entries afterwards. Same counts as porter round 11 and the round-11 review on gfx942 (71/6). The 6 skips, all "device has no AmdWmma" (WMMA is the RDNA family; gfx942 has MFMA): `test_conv.py:383` `test_matrix_instruction_conv[AmdWmma]`, `test_gemm.py:266` `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_gemm.py:137` x4 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16 at tile K 32 and 64). No failure. Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast in `test_float_to_int8`'s own reference (passed).

AmdMfma ran and passed: `test_matrix_instruction_conv[AmdMfma]`, `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm` `[f16,f16,f16,f32,f32-AmdMfma-32]`, `[...-AmdMfma-64]`, `[bf16,bf16,f32,f32,f32-AmdMfma-32]`, `[...-AmdMfma-64]`. Round 8-11 tests that ran here: `test_gemm.py::test_hip_smem_limit` and `test_conv.py::test_hip_smem_limit` (62a777d; the GEMM one includes the 128x128x64 MFMA tile), `test_amd_tile_refused` x4 (76f35c7, both families, generation only), `test_tensorview_gpu.py::test_half_to_int8_host_and_device` (2bfa685), `test_int8_inference_conv[f16]`, `cutest_nvrtc_std.py::test_nvrtc_std` (887a68f), `test_cublaslt.py` 12/12 (bcc98fd, 6e71d50). Tile K 64 on this target's family: the hipRTC MFMA GEMM at tile K 64 (f16 and bf16) and the 128x128x64 MFMA shared-memory test passed; the tile-K-64 GEMM and conv descriptors in `_matrix_params` and `matrix_conv_params` are AmdWmma-only by design (ca18d65), so they are among the WMMA skips here.

### Wheel

    git clone --no-local projects/cumm/src agent_space/wheelsrc   # 3404f92, no stale cumm/rocm_prebuilt.txt
    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 python -m pip wheel . --no-build-isolation --no-deps -w agent_space/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 1724797 bytes, sha256 82444804de8b1657b72d3d04f6c73e989d1e405c66dea6210c99c0f5a55888ac, 253 files. METADATA `Name: cumm-rocm102`, `Requires-Dist` pccm>=0.4.15, pybind11>=2.6.0, fire, numpy, sympy, contextvars (py3.6), `rocm[libraries]==10.2.*`. `cumm/rocm_prebuilt.txt` = `gfx942` / `10.2`, matching `rocm_version.h` of the root the build used (10.2.0). core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7`, no RUNPATH; the only `cublasLt` file is `include/tensorview/hip/shim/cublasLt.h`. Stamp follows the root: in the same clean tree `python setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 pip devel root>` `cumm-rocm101`.

### Runtime-only venv (no devel)

`/usr/bin/python3.11 -m venv $FLEET_VENV/rtvenv` (job-local), then under `env -i` one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 pulled by the wheel's requirement (no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0. Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, (10, 2), `CUMM_ROCM_FROM_PIP_SDK` False, prebuilt archs ['gfx942'], device gfx942, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`. Tests from `git archive 3404f92 test`, run from that copy under `env -i` (PATH = the rtvenv's bin, /usr/bin, /bin), new empty `AMD_COMGR_CACHE_DIR`:

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py
    17 passed, 4 skipped, 1 warning in 77.14s

76 cache entries (3.9 MB) afterwards, so the compiles were real. Passed: 6 SIMT `test_nvrtc_gemm`, `test_nvrtc_matrix_instruction_gemm` AmdMfma f16 and bf16 at tile K 32 and 64, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`, both `test_hip_smem_limit`, `test_nvrtc_std`. Skipped: the four AmdWmma cases ("device has no AmdWmma").

### Content checks

`jargon.py --port cumm` clean. README documents the ROCm build ("Build for AMD GPUs (ROCm)") where the CUDA build is documented. CUDA gate not rerun: "CUDA 12.8 compile check at 3404f92" above records it at this head (no regression; the known `test_half_to_int8_host_and_device` CUDA host-pass failure awaits Jeff's ruling). Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3404f92990f9.
## Validation 2026-12-09 (linux-gfx1100, fleet job, headless): revalidation at 3404f92

Requested by Jeff Daily: validator for linux-gfx1100 (wave32 gate) after porter rounds 8-11, at fork `moat-port` **3404f92** (`review-passed`, no upstream PR). Host GPU: AMD Radeon Pro W7800 48GB (gfx1100), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=0`; amdgpu 7.1.9.31600000, kernel 6.8.0-149. Every GPU run under `ulimit -c 0` and `timeout`. Nothing pushed to the fork (clone's push URL `DISABLED`, `protect-fork cumm` run). Full run, no carry-forward. **Result: pass, `completed` at 3404f92.**

Environment: the job venv (`$FLEET_VENV`, Python 3.11.17, `$FLEET_VENV/bin` first on PATH). The ROCm 10.2.0 pip SDK (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, the `rocm-10.2.0`, `rocm_sdk_{core,devel,libraries}-10.2.0` and `rocm_sdk_device_gfx1100-10.2.0` dist-infos, i.e. `rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-gfx1100` from `https://stable.repo.amd.com/rocm/whl-next/`), with pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1 and portalocker 4.4.2, copied (not moved) in ONE `cp -a` from the 2026-12-08 gfx1100 validation job's venv on this host; copied `__pycache__` removed. Before that, the venv's inherited ROCm 10.1 symlinks (in the job-local `venv-base-links`, reached through a `.pth`) were moved aside to job-local `venv-base-links-aside` (symlinks only), and its lark 0.12.0 and lark-stubs to `venv-aside`. 26 ROCm console scripts copied with their shebang pointed at this venv; jsonschema pip-installed into the job venv for MOAT's tools; ninja through a job-local wrapper with `-j$MAX_JOBS` (32, the exported value). `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_ROCM`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH`, `PYTHONPATH` unset; no nvcc on PATH. Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h` 10.2.0), `rocm-sdk test` OK (27 tests in 14.4 s, run once). pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, g++ 13.3.0.

Compiler the builds invoke for `.cu` (`compiler__cu` in core_cc's `build.ninja` and in the wheel build's): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx1100`; `.cc` through system g++. The `compiler__hip = hipcc` slot is defined by ccimport but no rule uses it.

Build: fork cloned fresh into `projects/cumm/src` (HEAD 3404f92), `CUMM_HIP_ARCH_LIST=gfx1100 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -e .` (cumm-rocm102 0.8.2), `rm -rf cumm/build test/build cumm/core_cc*.so`, core_cc built on first import (55 ninja steps). core_cc links `libamdhip64.so.7`, `libhiprtc.so.7`, `libamd_comgr.so.3` from the 10.2 devel root (RUNPATH there). `CompileInfo`: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx1100'], `get_compiled_cuda_version()` (7, 17); `tv.get_device_arch()` gfx1100; `CUMM_ROCM_BUILD_VERSION` (10, 2), `CUMM_ROCM_FROM_PIP_SDK` True.

### Full suite (clean `test/build`, empty comgr cache)

All `__pycache__` removed, new empty job-local `AMD_COMGR_CACHE_DIR`:

    CUMM_HIP_ARCH_LIST=gfx1100 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 159.59s

The same file set as the round-9 and round-11 reviews, and the same counts as the gfx942 runs at 3404f92 (71/6); 82 cache entries afterwards.

- Passed, among them: `test_matrix_instruction_kernels[AmdWmma]` and `test_matrix_instruction_conv[AmdWmma]` (the gfx11 16x16x16 WMMA GEMM and conv families, including round 10's tile-K-64 descriptors: GEMM 64x64x64/32x32x64 f16 NN and TT and bf16->f32 B-transposed, dense conv fwd/dgrad f16 64x64x64), `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16 at tile K 32 and 64 (hipRTC, three launch modes each), `test_hip_smem_limit` (GEMM and conv), `test_amd_tile_refused[AmdMfma]` and `[AmdWmma]` (GEMM and conv, round 11's generation-time refusals), `test_int8_inference_conv[f32]` and `[f16]` (round 8's int8<-half host converter), `cutest_nvrtc_std::test_nvrtc_std` (887a68f), all 12 `test_cublaslt_matmul` cases (hipBLASLt name mapping; the gfx1250 A0 library gap of "Investigation 2026-12-09" does not apply on gfx1100), `test_dense_conv`, `test_sparse_conv`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`, the three SIMT GEMM tests, the six SIMT `test_nvrtc_gemm` cases, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_tensor_basic`, and all 28 `test_tensorview_gpu` cases.
- Skipped (6), each "device has no AmdMfma" (MFMA exists only on CDNA, gfx90a/942/950): `test_conv.py:383` `test_matrix_instruction_conv[AmdMfma]`, `test_gemm.py:266` `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_gemm.py:137` x4 `test_nvrtc_matrix_instruction_gemm[...-AmdMfma-{32,64}]` (f16 and bf16). Nothing failed.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast in `test_float_to_int8`'s own reference (passed).

Tile-K-64 code objects (each `k64` kernel `.cu.o` in `test/build`, `.hip_fatbin` unbundled for `hipv4-amdgcn-amd-amdhsa--gfx1100`, `llvm-objdump -d`, `llvm-readelf --notes`): all five (GEMM nnt, ttt, bf16 tnt; conv C211 and C201) carry 16 `v_wmma_f32_16x16x16_*` (four 16-K steps x 2 x 2), VGPRs 160, 160, 206, 196, 195, 0 VGPR and 0 SGPR spills; matches round 10's figures for gfx1100 (160-206).

Forced MFMA (trap ruling): round 3's `force_family.py` copied into job-local `agent_space/val/` and run from there (`python -I`) with its own build directory and empty comgr cache. It builds one AmdMfma kernel (f16 64x64x32 / 32x32x32) for gfx1100 and launches it. GEMM and sparse conv both abort with "HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016" naming the AmdMfma kernel, then `RuntimeError ... cuda failed with error 719 unspecified launch failure` (GEMM at `device_synchronize`, conv at the next dev2host copy). The forced GEMM kernel's gfx1100 code object starts with `s_trap 2`. No silent output.

### Wheel

From a clean `git clone --no-local` of the fork clone at 3404f92:

    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1100 python -m pip wheel . --no-build-isolation --no-deps -w <job>/whl/out

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1724803 bytes, sha256 c1906c28a1ad313241e7021695babb018f432e1e8232b384da6cc189391482c2, 253 files). METADATA `Name: cumm-rocm102`, `Version: 0.8.2`, `Requires-Dist` the six of a CUDA build plus `rocm[libraries]==10.2.*` (pip SDK root). `cumm/rocm_prebuilt.txt` = `gfx1100` / `10.2`, from the root the build used (`_rocm_sdk_devel`, `rocm_version.h` 10.2.0). core_cc NEEDs `libamdhip64.so.7` and `libhiprtc.so.7`, no RPATH/RUNPATH; the only `cublasLt` file is `include/tensorview/hip/shim/cublasLt.h` (no `libcublasLt.so`).

### Runtime-only venv (no devel)

`/usr/bin/python3.11 -m venv $FLEET_VENV/rtvenv` (job-local), then under `env -i` one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (pulled by the wheel's requirement; no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0. Tests from `git archive 3404f92 test`, run from that copy under `env -i` (PATH = the rtvenv's bin, /usr/bin, /bin; `HIP_VISIBLE_DEVICES` kept; `CUMM_HIP_ARCH_LIST`, `ROCM_PATH`, `PYTHONPATH` unset) with a new empty `AMD_COMGR_CACHE_DIR`. Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, (10, 2), prebuilt archs ['gfx1100'], device gfx1100, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`; `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't".

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py
    17 passed, 4 skipped in 81.20s

Passed: 6 SIMT `test_nvrtc_gemm`, `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16 at tile K 32 and 64, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`, both `test_hip_smem_limit`, `test_nvrtc_std`. Skipped: the four AmdMfma cases ("device has no AmdMfma"). The cache held 76 entries (5.0 MB) afterwards, so the kernels were compiled in this run. Same counts as the gfx1250 runtime-only run of round 10 (17/4).

### Content checks

CUDA gate not rerun: "CUDA 12.8 compile check at 3404f92" (linux-gfx950) already records it at this head. `jargon.py --port cumm` clean (local `main` created from `origin/main` in the fresh clone). README "Build for AMD GPUs (ROCm)" documents the ROCm build beside the CUDA one, gfx1100 in the AmdWmma list. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3404f92; `git ls-remote origin moat-port` = 3404f92. Logs job-local in `<job>/logs/` (`editable.log`, `corecc.log`, `suite.log`, `wheel.log`, `rtvenv-install.log`, `rt.log`) and `agent_space/val/trap/`.
## Validation 2026-12-09 (linux-gfx1201, fleet job, headless): revalidation at 3404f92

Requested by Jeff Daily: validator for linux-gfx1201 (wave32) at fork `moat-port` **3404f92** (`review-passed`, no upstream PR), a revalidation after porter rounds 8-11. Host GPU: AMD Radeon RX 9070 XT (gfx1201), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=0` and kept; amdgpu 6.12.12, kernel 6.11.0-21. Every GPU run under `ulimit -c 0` and `timeout`. Fork cloned fresh into `projects/cumm/src` (HEAD 3404f92990f9, local `main` from `origin/main`, push URL `DISABLED`), `protect-fork cumm` run. Nothing pushed to the fork. Scratch job-local in `<job>/scratch` (`df -h /`: 2.7 TB free at start). **Result: pass, `completed` at 3404f92.** Both AmdWmma families, including round 10's tile-K-64 kernels, run and pass on the gfx12 16x16x16 path, as does the hipRTC AmdWmma GEMM at tile K 32 and 64, also from a runtime-only install.

Toolchain: no earlier cumm job directory exists on this host, so nothing was copied. The job venv's inherited ROCm 10.1 links (symlinks only: `_rocm_sdk_*`, `rocm_sdk*`, the `rocm*` dist-infos, from `venv-base-links`) were moved to job-local `venv-base-links-aside`, and its lark 0.12.0 and lark-stubs to job-local `venv-aside`. `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]==10.2.*" "rocm-sdk-device-gfx1201==10.2.*" pccm==0.4.16 ccimport==0.4.4 lark fire portalocker jsonschema` -> rocm, rocm-sdk-core, rocm-sdk-devel, rocm-sdk-libraries, rocm-sdk-device-gfx1201 10.2.0, pccm 0.4.16, ccimport 0.4.4, lark 1.3.1, fire 0.7.1, portalocker 4.4.2, termcolor 3.4.0. `rocm-sdk version` 10.2.0; `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h` 10.2.0); `rocm-sdk test` run once: 27 tests OK in 11.8 s. No `/opt/rocm`; nvcc not on PATH; `ROCM_PATH`, `HIP_PATH`, `CXX`, `CC`, `CUMM_*`, `LD_LIBRARY_PATH` unset (the image's `ROCM_VERSION=10.1` is set and unused). PATH = a job-local ninja wrapper (`-j$MAX_JOBS`, 24), `$FLEET_VENV/bin`, system dirs. Python 3.11.17, pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0, g++ 13.3.0 for `.cc`.

Compiler the builds invoke for `.cu` (`compiler__cu` in the generated `build.ninja` of the editable core_cc and of the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx1201` only, 0 occurrences of `nvcc`. The editable core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7`, RUNPATH `<root>/lib`.

Build: `CUMM_HIP_ARCH_LIST=gfx1201 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -e projects/cumm/src` -> `cumm-rocm102-0.8.2`; core_cc JIT-built on first import (55 ninja steps). `CUMM_HIP_BUILD` True, `CUMM_ROCM_PATH` the 10.2 `_rocm_sdk_devel`, `CUMM_ROCM_BUILD_VERSION` (10, 2), `CUMM_ROCM_FROM_PIP_SDK` True; `CompileInfo` (`cumm.core_cc.common`): `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx1201'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434; `tv.get_device_arch()` gfx1201.

### Full suite (clean `test/build`, empty comgr cache)

    rm -rf test/build; find . -name __pycache__ -prune -exec rm -rf {} +   # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx1201 timeout 5400 $FLEET_VENV/bin/python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 121.92s

- The same file list as the round-9 and round-11 reviews; the same counts as the gfx942 review of round 11 (71 passed, 6 skipped), with the complementary family skipped.
- Skipped (6), each "device has no AmdMfma" (MFMA is CDNA-only; gfx942 passed these at 3404f92): `test_conv.py:383` `test_matrix_instruction_conv[AmdMfma]`, `test_gemm.py:266` `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_gemm.py:137` x4 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16, AmdMfma, tile K 32 and 64). No other skip, no failure.
- Passed, among them: `test_matrix_instruction_kernels[AmdWmma]` (43 descriptors of `_matrix_params`, including the three tile-K-64 ones: f16 NN, f16 TT, bf16 B-transposed to f32; the test asserts each descriptor runs at least one size), `test_matrix_instruction_conv[AmdWmma]` (13 descriptors of `matrix_conv_params`, dense 2D fwd/dgrad and sparse fwd/wgrad/dgrad, f16 and bf16), `test_nvrtc_matrix_instruction_gemm[...-AmdWmma-32]` and `[...-AmdWmma-64]` for f16 and bf16 (hipRTC), `test_amd_tile_refused[AmdMfma]`/`[AmdWmma]` in both files (76f35c7), `test_hip_smem_limit` in both files (62a777d), `test_int8_inference_conv[f32]`/`[f16]` (2bfa685), `test_half_to_int8_host_and_device`, `test_float_to_int8`, `cutest_nvrtc_std.py::test_nvrtc_std` (887a68f), `test_cublaslt.py` 12/12 (bcc98fd/6e71d50, hipBLASLt on gfx1201: the gfx1250 A0 library gap of "Investigation 2026-12-09" does not apply here), `test_dynamic_parallelism_refused_on_hip`, the SIMT GEMM/conv tests, all `test_tensorview_gpu` cases.
- The dense conv runner asserts only that some descriptor ran, so the two tile-K-64 dense conv kernels were checked on their own (`scratch/k64/conv_k64.py`, the test's own `build_conv_module`, case list and `run_dense_case`): 64x64x64 / 32x32x64 f16 Forward and BackwardInput each ran 2 of 2 cases and passed.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast in `test_float_to_int8`'s own reference computation (passed). Three lines of garbled device-printf text appear after pytest's summary at process exit (the known, pre-existing `tv::printf2` garbling on HIP); not a test result.
- The comgr cache held 82 entries afterwards (the round-11 count), so the hipRTC compiles were real.

Code objects (each AmdWmma `.cu.o` in `test/build`, `.hip_fatbin` dumped with `llvm-objcopy`, unbundled for `hipv4-amdgcn-amd-amdhsa--gfx1201`, `llvm-objdump -d`, `llvm-readelf --notes`; `scratch/co/co.sh`): `gemm_amdwmma` 43 kernel TUs, 392 `v_wmma_f32_16x16x16_f16` + 232 `v_wmma_f32_16x16x16_bf16`; `conv_amdwmma` 13 TUs, 80 f16 + 40 bf16; 744 in total, no other WMMA form, no `s_trap`, `.vgpr_spill_count` and `.sgpr_spill_count` 0 in all 56. Against the 3d37de3 run on this platform (40 + 11 TUs, 576 + 88), the additions are exactly the five tile-K-64 kernels, 16 WMMA each (2 x 2 blocks per 32x32 warp tile x four 16-K steps per tile): GEMM 116, 116 and 160 VGPRs, dense conv 163 and 164 VGPRs (round 10 reported 116-164 for gfx1201 at compile time). So the kernels that passed are the gfx12 16x16x16 path, not a fallback or a trap.
## Validation 2026-12-09 (linux-gfx1250, fleet job, headless): 3404f92, after porter rounds 8-11

Requested by Jeff Daily: validator for linux-gfx1250 (MI450, wave32) at fork `moat-port` 3404f92 (`review-passed`, no upstream PR), the first hardware run of the native 32-K tile-K-64 WMMA kernels (round 10) and a revalidation after rounds 8-11. Orient dispatched `validator` for this platform (`state=revalidate`). Shared host: `HIP_VISIBLE_DEVICES=0` as pinned (device `gfx1250`, not `-strict`), amdgpu 7.2.4.31300009, kernel 6.14.0-37. Every GPU run went through a job-local guard (`scratch/guarded.sh`: `ulimit -c 0`, `timeout`, its own session, refuse to start if `sudo -n fuser /dev/kfd /dev/dri/renderD*` shows any holder, stop if a process outside that session opens `/dev/kfd`); no holder or foreign opener appeared during any run. Nothing pushed to the fork (clone push URL `DISABLED`, `protect-fork cumm` run). The CUDA gate is already recorded at 3404f92 ("CUDA 12.8 compile check at 3404f92"), not rerun. `df -h /` at start: 2.2 TB free; scratch in `<job>/scratch`.

**Result: everything passes except `test_cublaslt.py`'s 12 cases, which fail exactly as the "Investigation 2026-12-09" predicted (hipBLASLt status 3, the ROCm 10.2 gfx1250v0 packaging defect, rocm-libraries#17176). By Jeff's instruction no platform state was recorded; gfx1250's state waits for his ruling on how to count that defect.** The AmdWmma GEMM and convolution tests, the hipRTC AmdWmma GEMM, and the new tile-K-64 GEMM, conv and hipRTC cases run and pass on gfx1250's `v_wmma_f32_16x16x32_{f16,bf16}` path; the tile-K-64 kernels fill both operand halves from LDS (no zero padding).

Toolchain: the ROCm 10.2.0 SDK trees and packages (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk`, `rocm_sdk_core`, `rocm_sdk_devel`, `rocm_sdk_libraries`, the `rocm-10.2.0`, `rocm_sdk_{core,devel,libraries}-10.2.0` and `rocm_sdk_device_gfx1250-10.2.0` dist-infos) plus pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0, copied with one `cp -a` from the mi450-20261209-005017-port10-cumm-gfx1250-prompt job venv into `$FLEET_VENV` (the venv's inherited 10.1 links moved aside to job-local `venv-base-links-aside`, its lark 0.12.0 and lark-stubs to `venv-aside`; copied `__pycache__` removed); 26 ROCm console scripts copied and re-shebanged. `rocm-sdk version` 10.2.0; `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (`rocm_version.h` 10.2.0); `rocm-sdk test` once: 27 tests OK in 11.6 s. Python 3.11.17 (`$FLEET_VENV/bin/python`, `$FLEET_VENV/bin` first on PATH), pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0 through a job-local wrapper with `-j$MAX_JOBS` (128). nvcc not on PATH; `CXX`, `ROCM_PATH`, `HIP_PATH` unset; no `/opt/rocm`.

Compiler the builds invoke for `.cu` (`compiler__cu` in the generated `build.ninja` of the editable core_cc, the test modules and the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx1250` only. ccimport defines a `compiler__hip = hipcc` slot that no rule uses.

Build: fork cloned fresh into `projects/cumm/src` (HEAD 3404f92, local `main` from `origin/main`); `CUMM_HIP_ARCH_LIST=gfx1250 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -e projects/cumm/src` -> `cumm-rocm102-0.8.2`; core_cc JIT-built on first import (55 ninja steps). Probe: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx1250'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434, `tv.get_device_arch()` gfx1250, `CUMM_ROCM_BUILD_VERSION` (10, 2), `CUMM_ROCM_FROM_PIP_SDK` True.

### Full suite (clean `test/build`, empty comgr cache)

    rm -rf test/build; find . -name __pycache__ -prune -exec rm -rf {} +    # new empty AMD_COMGR_CACHE_DIR
    CUMM_HIP_ARCH_LIST=gfx1250 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    12 failed, 59 passed, 6 skipped, 2 warnings in 144.94s

77 tests, the same set as gfx942's 71 passed / 6 skipped with the matrix family swapped. 76 comgr cache entries afterwards.

- Passed (59), among them: `test_matrix_instruction_kernels[AmdWmma]` (every descriptor of `_matrix_params` must run at least one size, `assert count > 0`; includes the three tile-K-64 descriptors 64x64x64/32x32x64 f16 NN, f16 TT, bf16 B-transposed to f32), `test_matrix_instruction_conv[AmdWmma]` (both tile-K-64 dense conv descriptors, fwd and dgrad f16, are `supported()` at both dense test sizes, checked separately with `scratch/conv_k64.py`, so they ran), `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16 at tile K 32 and 64 (hipRTC), `test_amd_tile_refused[AmdMfma|AmdWmma]` in both files (round 11), `test_hip_smem_limit` in both files, `cutest_nvrtc_std.py::test_nvrtc_std`, the SIMT GEMM/conv tests, `test_int8_inference_conv[f16|f32]`, all 28 `test_tensorview_gpu` cases (including `test_half_to_int8_host_and_device`), `test_tensor_basic`, the six SIMT `test_nvrtc_gemm` cases, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory|KernelAndCPU]`.
- Skipped (6), each "device has no AmdMfma": `test_conv.py:383` `test_matrix_instruction_conv[AmdMfma]`, `test_gemm.py:266` `test_matrix_instruction_kernels[AmdMfma]`, `test_nvrtc_gemm.py:137` x4 (`test_nvrtc_matrix_instruction_gemm` f16/bf16 x tile K 32/64, AmdMfma). MFMA is CDNA-only.
- Failed (12): `test_cublaslt.py::test_cublaslt_matmul[dtypes0..2-{False,True}-{False,True}]`, every one `stat == CUBLAS_STATUS_SUCCESS assert faild. heuristic 3`, with hipBLASLt's own log: `rocblaslt error: gfx1250 device with asicRevision 0 (A0) needs the gfx1250v0 GEMM library, but ".../_rocm_sdk_devel/lib/hipblaslt/library/gfx1250v0" holds no Tensile library ... Not falling back to ".../library/gfx1250": its kernels give wrong results on A0.` and `Cannot read ".../gfx1250v0/TensileLibrary_lazy_gfx1250.dat" (or .zlib variant)`. `ls <root>/lib/hipblaslt/library/gfx1250v0/*.dat.zlib | wc -l` prints 0. The same status-3 failure as round 10 and the investigation: the ROCm 10.2 wheel defect tracked in https://github.com/ROCm/rocm-libraries/issues/17176, not cumm (gfx942 and gfx90a pass these 12).
- Warnings: ccimport's `locale.getdefaultlocale` deprecation; numpy's overflow-in-cast inside `test_float_to_int8`'s own reference (passed).

### Code objects: native 32-K WMMA in the tile-K-64 kernels

Every AmdWmma `.cu.o` in `test/build`, `.hip_fatbin` dumped with `llvm-objcopy`, unbundled for gfx1250, `llvm-objdump -d`, `llvm-readelf --notes` (round 10's `co_extract.sh`, copied; `scratch/co_wmma.py` counts per TU and checks, for each WMMA A/B operand `v[r:r+7]`, whether `v[r+4]` (elements 8-15) is the destination of a `ds_load_b128`):

| kernels | TUs | `v_wmma_f32_16x16x32_f16` | `..._bf16` | operands with upper half loaded from LDS |
|---|---|---|---|---|
| GEMM tile K 32 | 40 | 360 | 216 | (padded 16-K path, by design) |
| conv tile K 32 | 11 | 48 | 40 | (padded 16-K path, by design) |
| GEMM tile K 64 | 3 | 16 | 8 | 24 / 24 |
| conv tile K 64 | 2 | 16 | 0 | 16 / 16 |

Each tile-K-64 kernel has 8 WMMA (64x64x64 with 32x32 warps: two 32-K steps x 2 x 2 blocks), half of the padded version's 16, and every operand's upper half comes from LDS, so there is no zero-padded half. Tile-K-32 totals are 408 f16 + 256 bf16, round 4's count. No `v_wmma_f32_16x16x16_*` and no `s_trap` in any of the 56 TUs. Tile-K-64 metadata: GEMM VGPRs 154, 0 spills; dense conv VGPRs 160 and 162, 0 VGPR spills, 41 and 43 SGPR spills (to VGPR lanes), the same as round 10 measured. (The upper-half check is a register heuristic; on the tile-K-32 kernels it reports some hits from register reuse, which is why the table claims it only for tile K 64. Round 10 showed the tile-K-32 code objects identical to the padded 5d42823 ones, and round 11's review showed 3404f92's identical to ca18d65's.)

### bf16 with `-flax-vector-conversions=none` (once)

Round 10's plugin (`laxnone.py`, copied to `scratch/laxplug`), fresh build directories and an empty comgr cache:

    CUMM_HIP_ARCH_LIST=gfx1250 CUMM_TEST_BUILD_DIR=<scratch>/laxbuild/gemm python -m pytest -v -p no:cacheprovider -p laxnone -k AmdWmma test/test_gemm.py   # 2 passed
    CUMM_HIP_ARCH_LIST=gfx1250 CUMM_TEST_BUILD_DIR=<scratch>/laxbuild/conv python -m pytest -v -p no:cacheprovider -p laxnone -k AmdWmma test/test_conv.py   # 2 passed

`test_matrix_instruction_kernels[AmdWmma]` and `test_matrix_instruction_conv[AmdWmma]` (f16 and bf16 descriptors, tile K 32 and 64) passed, plus `test_amd_tile_refused[AmdWmma]` in each file. The flag is on the `.cu` compile commands of both generated `build.ninja` files (GEMM 52 + rule, conv 17 + rule); 0 warnings or errors in the log.
## Validation 2026-12-09 (linux-gfx90a, fleet job, headless): revalidation at 3404f92 after rounds 8-11

Requested by Jeff Daily: validator for linux-gfx90a (wave64) at fork `moat-port` **3404f92** (`review-passed`, no upstream PR), the revalidation after porter rounds 8-11. orient on `port/cumm` dispatched `validator` for linux-gfx90a (`state=port-ready`). Host: MI200 fleet host, device `gfx90a:sramecc+:xnack-`, pinned by the dispatcher with `HIP_VISIBLE_DEVICES=2` (all GPUs idle at the start); amdgpu 6.16.6, kernel 6.8.0-101. `df -h /`: 148 GB free at the start; all scratch in the job directory (`<job>/scratch`). Every GPU run under `ulimit -c 0` and `timeout`. Fork cloned fresh into `projects/cumm/src` (HEAD 3404f92990f9, local `main` from `origin/main`, push URL `DISABLED`), `protect-fork cumm` run. Nothing pushed to the fork. **Result: pass**, `completed` at 3404f92.

Toolchain: copied, not moved, from the mi200-20261208-174148-review9-cumm-prompt job venv on this host (finished), in ONE `cp -a` for all trees: `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk`, `rocm_sdk_core`, `rocm_sdk_devel`, `rocm_sdk_libraries`, the `rocm`/`rocm_sdk_core`/`rocm_sdk_devel`/`rocm_sdk_libraries`/`rocm_sdk_device_gfx90a` 10.2.0 dist-infos (that venv installed `rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-gfx90a` from `https://stable.repo.amd.com/rocm/whl-next/`), pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0; copied `__pycache__` removed. Before that, the job venv's inherited ROCm 10.1 links (symlinks only, from `venv-base-links`: `_rocm_sdk_*`, `rocm_sdk*`, `rocm-10.1.0.dist-info`, `rocm_origami`) were moved to job-local `aside/base-links`, and its lark 0.12.0 and lark-stubs to `aside/venv`. The 15 ROCm console scripts copied and re-shebanged to `$FLEET_VENV/bin/python`. `rocm-sdk version` 10.2.0; `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h` 10.2.0). `rocm-sdk test`: the first run failed one subtest, `testConsoleScripts [Check console-script amd-smi]` ("Console script None does not exist"), because the `amd-smi` script had been left out of the copy (the rerun to read the output failed the same way); after copying it: **27 tests OK** in 23.2 s. The hard-link check (`testLibrariesMirroredIntoDevel`) passed on every run. ninja through a job-local wrapper with `-j$MAX_JOBS` (128). PATH = wrapper dir, `$FLEET_VENV/bin`, system dirs; `CUMM_ROCM=1`, `CUMM_HIP_ARCH_LIST=gfx90a`; `ROCM_PATH`, `HIP_PATH`, `CXX`, `CC`, `CUDA_HOME`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH` and the image's `ROCM_VERSION` unset; no nvcc on PATH, no `/opt/rocm`. Python 3.11.17, numpy 1.26.4, pybind11 3.0.1, pytest 7.3.2, ninja 1.13.0, g++ 13.3.0.

Compiler the builds invoke for `.cu` (`compiler__cu` in the generated `build.ninja` of the editable core_cc and of the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx90a` only; 0 occurrences of `nvcc`; `.cc` through g++. Editable install `pip install --no-build-isolation --no-deps -e .` -> `cumm-rocm102-0.8.2`, core_cc built on first import (55 ninja steps), links `libamdhip64.so.7` and `libhiprtc.so.7`, RUNPATH `<root>/lib`. `CompileInfo`: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx90a'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434; `tv.get_device_arch()` `gfx90a:sramecc+:xnack-`; `CUMM_ROCM_BUILD_VERSION` (10, 2), `CUMM_ROCM_FROM_PIP_SDK` True.

### Full suite as of round 11 (clean build, empty comgr cache)

    rm -rf cumm/build test/build cumm/core_cc*.so; find . -name __pycache__ -prune -exec rm -rf {} +   # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx90a timeout 5400 $FLEET_VENV/bin/python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 238.81s

(Run through `utils/timeit.sh` with absolute test paths and `--rootdir=<src>`.) The same files and the same counts as the round-11 porter and review runs on gfx942 (71/6). 82 comgr cache entries afterwards, so the hipRTC compiles were real.

- AmdMfma ran and passed: `test_matrix_instruction_kernels[AmdMfma]`, `test_matrix_instruction_conv[AmdMfma]`, and the hipRTC `test_nvrtc_matrix_instruction_gemm` AmdMfma cases at tile K 32 and **tile K 64** (f16 and bf16: `[f16,f16,f16,f32,f32-AmdMfma-32]`, `[...-AmdMfma-64]`, `[bf16,bf16,f32,f32,f32-AmdMfma-32]`, `[...-AmdMfma-64]`), the first CDNA run of the tile-K-64 hipRTC MFMA kernels on gfx90a.
- Round 8-11 tests, all passed: `test_hip_smem_limit` (GEMM and conv), `test_amd_tile_refused[AmdMfma]` and `[AmdWmma]` (GEMM and conv; generation-only, so they run on any HIP device), `test_int8_inference_conv[f16]` and `[f32]`, `test_half_to_int8_host_and_device`, `cutest_nvrtc_std.py::test_nvrtc_std`, and all 12 `test_cublaslt.py::test_cublaslt_matmul` cases (hipBLASLt; the gfx1250 A0 failure of "Investigation 2026-12-09" does not apply to gfx90a).
- Also passed: `test_dense_conv`, `test_sparse_conv`, `test_sparse_conv_nvrtc[ConstantMemory]`/`[KernelAndCPU]`, the three SIMT GEMM tests, all 28 `test_tensorview_gpu` cases (20 atomic aggregation cases at 1/2/3/7/64 lanes, warp ops at 64/96/256, block reduce, hash tables, float->int8, half->int8), `test_tensor_basic`, six SIMT `test_nvrtc_gemm`, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`.
- Skipped (6), each "device has no AmdWmma" (WMMA is the RDNA family; gfx90a has MFMA): `test_conv.py:383` `test_matrix_instruction_conv[AmdWmma]`, `test_gemm.py:266` `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_gemm.py:137` x4 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16 AmdWmma at tile K 32 and 64). No other skip, no failure.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation; numpy's overflow-in-cast inside `test_float_to_int8`'s own reference computation (passed).

The tile-K-64 GEMM and conv descriptors of `_matrix_params` and `matrix_conv_params` are added for AmdWmma only, so on CDNA the suite runs tile K 64 through hipRTC alone. Ad hoc, the same descriptors built as AmdMfma with the tests' own harness (`build_gemm_module`/`run_gemm_case`, `build_conv_module`/`run_dense_all`, float64 reference and the tests' tolerance; job-local `scratch/tk64/tk64_mfma.py`, `CUMM_TEST_BUILD_DIR` and comgr cache in scratch): GEMM 64x64x64 / 32x32x64 f16 NN, f16 TT and bf16->f32 B-transposed at (136,72,96), (1000,136,264), (136,72,192), (200,136,1024): **12 of 12 passed**; dense conv fwd/dgrad 64x64x64 f16 (2 kernels): **passed**.

Code objects (each `.cu.o`, `.hip_fatbin` dumped with `llvm-objcopy`, unbundled for `hip-amdgcn-amd-amdhsa--gfx90a`, `llvm-objdump -d`, `llvm-readelf --notes`): the suite's `gemm_amdmfma` 40 kernel TUs, 360 `v_mfma_f32_16x16x16f16` + 216 `v_mfma_f32_16x16x16bf16_1k`; `conv_amdmfma` 11 TUs, 48 + 40; totals 576 + 88 = 664, the same count as gfx950 at 3d37de3; no `s_trap`, `.vgpr_spill_count` and `.sgpr_spill_count` 0 in all 51. The ad hoc tile-K-64 MFMA GEMM kernels: 3 TUs, 32 + 16 MFMA, no spills; the two ad hoc tile-K-64 dense conv kernels spill 26 and 34 SGPRs (0 VGPR spills), like the gfx1250 dense-conv tile-K-64 test kernels of round 10 (41 and 43); these are in no kernel list.

### Wheel

From a clean `git clone --no-local` of the fork clone, checked out at 3404f92:

    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1201 timeout 3600 $FLEET_VENV/bin/python -m pip wheel <clone> --no-build-isolation --no-deps -w <job>/scratch/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1724830 bytes, sha256 0a94f6ecec5d61a80978b527495376cdde958b3643b461762bfac14616611806, 253 files). METADATA `Name: cumm-rocm102`, `Version: 0.8.2`, `Requires-Dist` the six of a CUDA build plus `rocm[libraries]==10.2.*`. `cumm/rocm_prebuilt.txt` = `gfx1201` / `10.2`, from the root the build used (the 10.2 `_rocm_sdk_devel`, `rocm_version.h` 10.2.0). The only `cublasLt` name in the wheel is `cumm/include/tensorview/hip/shim/cublasLt.h`. core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7`, no RPATH/RUNPATH. Stamp follows the root: in the same clone `setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 pip devel root>` it gives `cumm-rocm101`. Clone status clean afterwards.

### Runtime-only venv (no devel)

`$FLEET_VENV/bin/python -m venv $FLEET_VENV/rtvenv` (job-local), then under `env -i` (HOME, PATH = the rtvenv's `bin`, /usr/bin, /bin) one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 pulled by the wheel's requirement (no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module for the ROCm SDK development package is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, pytest 9.2.0. Tests from `git archive 3404f92 test`, run from that copy under `env -i` (only HOME, PATH, `HIP_VISIBLE_DEVICES`, `AMD_COMGR_CACHE_DIR`; no `PYTHONPATH`, `CUMM_*`, `ROCM_PATH`). Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), `CUMM_ROCM_FROM_PIP_SDK` False, prebuilt archs ['gfx1201'], runtime 71726434, device gfx1201, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't". The cache directory was emptied again after the probe:

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py
    17 passed, 4 skipped, 1 warning in 60.12s

Passed: 6 SIMT `test_nvrtc_gemm` (3 transposes x f32/f16), `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16 at tile K 32 and 64, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`, `test_hip_smem_limit` x2, `test_nvrtc_std`. Skipped (4): the AmdMfma cases ("device has no AmdMfma"). Warning: ccimport's locale deprecation. The cache held 76 entries (5.5 MB) afterwards (round 10's count), so every kernel was compiled by hipRTC in this run.

### Content checks

`jargon.py --port cumm` clean. README's "Build for AMD GPUs (ROCm)" documents the ROCm build beside the CUDA one, with gfx1200/gfx1201 in the AmdWmma list. CUDA gate not rerun: "CUDA 12.8 compile check at 3404f92" above records it at this head (no CUDA regression). Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3404f92990f9. Logs job-local in `scratch/` (`sdk-install.log`, `sdktest.log`, `editable.log`, `core.log`, `suite.log`, `co/`, `k64/conv_k64.log`, `wheel.log`, `rt-install.log`, `rt-probe.log`, `rt.log`).
    CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx1250 timeout 3600 $FLEET_VENV/bin/python -m pip wheel . --no-build-isolation --no-deps -w <scratch>/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1724826 bytes, sha256 b5ca8d766ab4fb3994312652102e146d248ae10e3445e845e423bc0672b1b6ff, 253 files). METADATA `Name: cumm-rocm102`, `Version: 0.8.2`, `Requires-Dist` the six of a CUDA build plus `rocm[libraries]==10.2.*`. `cumm/rocm_prebuilt.txt` = `gfx1250` / `10.2`, from the root the build used (10.2.0 `rocm_version.h`; the wheel build's `compiler__cu` is the same 10.2 amdclang++, `--offload-arch=gfx1250`). core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7`, no RPATH/RUNPATH; the only `cublasLt` name in the wheel is `include/tensorview/hip/shim/cublasLt.h`. Stamp follows the root: in the same clone `python setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 devel root>` it gives `cumm-rocm101`. Clone status clean afterwards.

### Runtime-only venv (no devel)

`/usr/bin/python3.11 -m venv $FLEET_VENV/rtvenv` (job-local), then under `env -i` one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries]==10.2.*" <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 (no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, pytest 9.2.0. Tests from `git archive 3404f92 test`, run from that copy under `env -i` (HOME, PATH = the rtvenv's bin, /usr/bin, /bin, `HIP_VISIBLE_DEVICES`, `AMD_COMGR_CACHE_DIR` only). Probe: `cumm.__file__` in the rtvenv, `CUMM_ROCM_PATH` None, build (10, 2), prebuilt ['gfx1250'], device gfx1250, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't". The probe left one cache entry, so the run used a new empty cache directory (0 entries before):

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py
    17 passed, 4 skipped, 1 warning in 78.37s

Passed: 6 SIMT `test_nvrtc_gemm`, `test_nvrtc_matrix_instruction_gemm` AmdWmma f16 and bf16 at tile K 32 and 64, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory|KernelAndCPU]`, `test_hip_smem_limit` x2, `test_nvrtc_std`. Skipped: the four AmdMfma cases ("device has no AmdMfma"). 76 cache entries afterwards, so every kernel was compiled by hipRTC in this run.

### Content checks

`jargon.py --port cumm` clean. README's "Build for AMD GPUs (ROCm)" documents the ROCm build beside the CUDA one. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3404f92990f9. Logs job-local in `scratch/` (`sdktest.log`, `core.log`, `probe.log`, `suite.log`, `co_wmma.txt`, `lax.log`, `wheel.log`, `rt-install.log`, `rt-probe.log`, `rt.log`).

### For Jeff

- gfx1250's state is left unrecorded: the only failures are the 12 `test_cublaslt.py` cases from the ROCm 10.2 hipBLASLt packaging defect (rocm-libraries#17176), the case the investigation's question 1 asks about. If he rules that defect does not count against the port, this run supports `completed` at 3404f92 (`set-state cumm linux-gfx1250 completed`, from a host with the clone at 3404f92); otherwise `set-blocked` with the defect as the reason.
- Fleet note: `utils/timeit.sh` needs `MOAT_PYTHON=/opt/python-3.11-venv/bin/python3` when `$FLEET_VENV/bin` (no jsonschema) is first on PATH and the image's Python is not on it.
    CUMM_ROCM=1 CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx90a timeout 3600 $FLEET_VENV/bin/python -m pip wheel . --no-build-isolation --no-deps -w <job>/scratch/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1724782 bytes, sha256 3f4cba6c951cdd7b693446881bf4cd40b0f42a65714c24d069fc47708859325d, 253 files). METADATA `Name: cumm-rocm102`, `Version: 0.8.2`, `Requires-Dist` the six usual plus `rocm[libraries]==10.2.*`. `cumm/rocm_prebuilt.txt` = `gfx90a` / `10.2`, from the root the build used (the 10.2 `_rocm_sdk_devel`, `rocm_version.h` 10.2.0). The wheel build's `build.ninja`: `amdclang++` from that root, `--offload-arch=gfx90a` only, no nvcc. core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7`, no RPATH/RUNPATH. The only `cublasLt` name in the wheel is `include/tensorview/hip/shim/cublasLt.h`. Stamp follows the root: in the same clone `setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 devel root>` it gives `cumm-rocm101`. Clone status clean afterwards, no `cumm/rocm_prebuilt.txt` left in its source tree.

### Runtime-only venv (no devel)

`$FLEET_VENV/bin/python -m venv $FLEET_VENV/rtvenv` (job-local, new), then under `env -i` one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 pulled by the wheel's requirement (no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, pytest 9.2.0. Tests from `git archive 3404f92 test`, run from that copy under `env -i` (HOME, PATH = the rtvenv's `bin`, /usr/bin, /bin, `HIP_VISIBLE_DEVICES`, `TMPDIR`, `AMD_COMGR_CACHE_DIR` only; no `PYTHONPATH`, `CUMM_*`, `ROCM_PATH`). Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), `CUMM_ROCM_FROM_PIP_SDK` False, prebuilt archs ['gfx90a'], runtime 71726434, device `gfx90a:sramecc+:xnack-`, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't". The probe left one cache entry, so the cache directory was deleted and recreated empty before the run:

    timeout 3600 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py
    17 passed, 4 skipped, 1 warning in 112.49s

Passed: 6 SIMT `test_nvrtc_gemm`, `test_nvrtc_matrix_instruction_gemm` AmdMfma f16 and bf16 at tile K 32 and 64, the DynamicParallism refusal, the inliner, `test_sparse_conv_nvrtc[ConstantMemory]`/`[KernelAndCPU]`, both `test_hip_smem_limit`, `test_nvrtc_std`. Skipped: the four AmdWmma cases ("device has no AmdWmma"). Warning: ccimport's locale deprecation. The cache held 76 entries (3.9 MB) afterwards, so every kernel was compiled by hipRTC in this run.

### Content checks

`jargon.py --port cumm` clean. README's "Build for AMD GPUs (ROCm)" documents the ROCm build beside the CUDA one. CUDA gate already recorded at this head ("CUDA 12.8 compile check at 3404f92", linux-gfx950), not rerun. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3404f92990f9. Logs job-local in `scratch/` (`sdktest.log`, `editable.log`, `core.log`, `suite.log`, `tk64/tk64.log`, `wheel.log`, `rt-install.log`, `rt-probe.log`, `rt.log`).

### For Jeff (not a gate)

- README line 92 still says AmdMfma is "Tested on gfx942; built, not run, for gfx90a and gfx950". gfx90a (round 8 onward and this run) and gfx950 (3d37de3) have both run and passed the AmdMfma tests, so the sentence is stale upstream-visible text. A wording-only fix is a docs delta that `carry-forward` can absorb. It goes to the next porter round or the PR-preparation squash.

## Validation 2026-12-09 (linux-gfx950, fleet job, headless): revalidation at 3404f92

Requested by Jeff Daily: validator for linux-gfx950 (wave64, extra evidence) at fork `moat-port` **3404f92** (`review-passed`, no upstream PR), the revalidation after porter rounds 8-11. Host GPU: AMD Instinct MI355X (device `gfx950:sramecc+:xnack-`), pinned by the dispatcher with `HIP_VISIBLE_DEVICES=0` (idle at the start; another job used GPU 3); amdgpu 6.19.14, kernel 6.8.0-101. Every GPU run under `ulimit -c 0` and `timeout`. Fork cloned fresh into `projects/cumm/src` (HEAD 3404f92, = `git ls-remote` `moat-port` at the end; local `main` from `origin/main`, push URL `DISABLED`), `protect-fork cumm` run. Nothing pushed to the fork. `df -h /`: 1.9 TB free at start; all scratch in `<job>/scratch`. **Result: pass**, `completed` at 3404f92.

Toolchain: the ROCm 10.2.0 pip SDK copied, not moved, from this host's earlier gfx950 validation job (mi355-20261208-010443-val1-cumm-gfx950-prompt, finished) in ONE `cp -a`: `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, the `rocm`/`rocm_sdk_core`/`_devel`/`_libraries`/`rocm_sdk_device_gfx950` 10.2.0 dist-infos (i.e. `rocm[libraries,devel]==10.2.*` plus `rocm-sdk-device-gfx950` from `https://stable.repo.amd.com/rocm/whl-next/`), with pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0; copied `__pycache__` removed; hard links survived (`stat` link count 2 on `_rocm_sdk_devel` files). Before that, the job venv's inherited ROCm 10.1 links (symlinks only, from job-local `venv-base-links`) were moved to job-local `venv-base-links-aside`, and its lark 0.12.0 and lark-stubs to `venv-aside`. 15 ROCm console scripts copied with their shebang pointed at this venv. Re-verified: `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel` (`include/rocm-core/rocm_version.h` 10.2.0), `rocm-sdk test` run once: 27 tests OK in 12.7 s. Python 3.11.17 (`$FLEET_VENV/bin/python`), pybind11 3.0.1, numpy 1.26.4, pytest 7.3.2, ninja 1.13.0 through a job-local wrapper passing `-j$MAX_JOBS` (128, the exported value), g++ 13.3.0 for `.cc`. No `/opt/rocm`.

HIP path on a host that also has CUDA 12.8 (`/usr/local/cuda/bin/nvcc`): every build and test ran with PATH = the ninja wrapper's directory, `$FLEET_VENV/bin`, then system dirs only (no `/usr/local/cuda/bin`, no image venv), so `which nvcc` was empty, and with `CUMM_ROCM=1` as well, which skips the nvcc probe in `cumm/constants.py`. The image's `ROCM_VERSION=10.1` and `PYTHONPATH`, and `ROCM_PATH`, `HIP_PATH`, `CXX`, `CC`, `CUDA_HOME`, `CUDA_PATH`, `CUMM_CUDA_VERSION`, `LD_LIBRARY_PATH` were unset. Result: `CUMM_HIP_BUILD` True, `CUMM_CPU_ONLY_BUILD` False, `CUMM_ROCM_PATH` = the 10.2 `_rocm_sdk_devel`, `CUMM_ROCM_BUILD_VERSION` (10, 2), `CUMM_ROCM_FROM_PIP_SDK` True. Compiler the builds invoke for `.cu` (`compiler__cu` in the generated `build.ninja` of the editable core_cc and of the wheel build): `<root>/lib/llvm/bin/amdclang++`, "AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)", `--offload-arch=gfx950` only; 0 occurrences of `nvcc` in either `build.ninja`. The editable core_cc links `libamdhip64.so.7` and `libhiprtc.so.7`, RUNPATH `<root>/lib`.

Build: `CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx950 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -e .` -> `cumm-rocm102-0.8.2`; core_cc JIT-built on first import (55 ninja steps). `CompileInfo`: `is_hip_build()` True, `get_compiled_hip_arch()` ['gfx950'], `get_compiled_cuda_version()` (7, 17), `get_hip_runtime_info()[0]` 71726434; `tv.get_device_arch()` `gfx950:sramecc+:xnack-`.

### Full suite as of round 11 (clean build, empty comgr cache)

    rm -rf cumm/build test/build cumm/core_cc*.so; find . -name __pycache__ -prune -exec rm -rf {} +   # and a new empty AMD_COMGR_CACHE_DIR
    CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx950 timeout 5400 $FLEET_VENV/bin/python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 113.27s

The same eight files as the round-9 and round-11 reviews, and the same counts as the gfx942 review (71/6). 82 comgr cache entries afterwards, so every hipRTC compile was real.
- AmdMfma ran and passed: `test_matrix_instruction_kernels[AmdMfma]`, `test_matrix_instruction_conv[AmdMfma]`, `test_nvrtc_matrix_instruction_gemm[f16,f16,f16,f32,f32-AmdMfma-32]`, `[...-AmdMfma-64]`, `[bf16,bf16,f32,f32,f32-AmdMfma-32]`, `[...-AmdMfma-64]`.
- Tile K 64 on this target: the tile-K-64 descriptors in `_matrix_params` and `matrix_conv_params` (round 10) are generated only for AmdWmma, so they skip here with the AmdWmma tests. What runs tile K 64 on MFMA: the hipRTC `test_nvrtc_matrix_instruction_gemm[...-AmdMfma-64]` f16 and bf16 (passed) and `test_gemm.py::test_hip_smem_limit` (128x128x64 MFMA, passed).
- Round 8-11 tests, all passed: `test_hip_smem_limit` (GEMM and conv), `test_amd_tile_refused[AmdMfma]` and `[AmdWmma]` (GEMM and conv, generation only), `test_int8_inference_conv[f32]` and `[f16]`, `test_half_to_int8_host_and_device`, `cutest_nvrtc_std.py::test_nvrtc_std` (887a68f), and `test_cublaslt.py::test_cublaslt_matmul` 12/12 (hipBLASLt 10.2 serves gfx950; the gfx1250 failure of "Investigation 2026-12-09" is specific to that A0 part's missing `gfx1250v0` library).
- Skipped (6), each "device has no AmdWmma" (WMMA is the RDNA family; gfx950 has MFMA): `test_conv.py:383` `test_matrix_instruction_conv[AmdWmma]`, `test_gemm.py:266` `test_matrix_instruction_kernels[AmdWmma]`, `test_nvrtc_gemm.py:137` x4 (`test_nvrtc_matrix_instruction_gemm` f16 and bf16, AmdWmma at tile K 32 and 64). No other skips, no failures.
- Warnings: ccimport's `locale.getdefaultlocale` deprecation, and numpy's overflow-in-cast in `test_float_to_int8`'s own reference computation (passed).

Code objects (every `.cu.o` under the AmdMfma test modules in `test/build`, `.hip_fatbin` dumped with `llvm-objcopy`, unbundled for `hipv4-amdgcn-amd-amdhsa--gfx950`, `llvm-objdump -d`, `llvm-readelf --notes`): 408 `v_mfma_f32_16x16x16_f16` + 256 `v_mfma_f32_16x16x16_bf16` = 664, the same as at 3d37de3 (the round-10 tile-K-64 kernels are AmdWmma only); no `s_trap`; `.vgpr_spill_count` 0 everywhere. So the kernels that passed are the gfx950 MFMA path.

### Wheel

From a clean `git clone --no-local` of the fork clone, checked out at 3404f92:

    CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx950 CUMM_DISABLE_JIT=1 timeout 3600 $FLEET_VENV/bin/python -m pip wheel . --no-build-isolation --no-deps -w <job>/scratch/wheel

-> `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl` (1724762 bytes, sha256 eabe8e9ddc7e1cc55fd10974917241ce0868b2f95abcf3775df50a1e6e476b23, 253 files). METADATA `Name: cumm-rocm102`, `Version: 0.8.2`, `Requires-Dist` the six usual plus `rocm[libraries]==10.2.*`. `cumm/rocm_prebuilt.txt` = `gfx950` / `10.2`, from the root the build used (the 10.2 `_rocm_sdk_devel`, `rocm_version.h` 10.2.0). The wheel's core_cc needs `libamdhip64.so.7` and `libhiprtc.so.7` and has no RPATH/RUNPATH; the only `cublasLt` entry is `include/tensorview/hip/shim/cublasLt.h` (no `libcublasLt*`); its `cumm/common.py` equals the tree's. Wheel-build `build.ninja`: `amdclang++` as above, `--offload-arch=gfx950`, 0 `nvcc`. Stamp follows the root: in the same clone `setup.py --name` gives `cumm-rocm102`, and with `ROCM_PATH=<the image's ROCm 10.1 devel root>` it gives `cumm-rocm101`. Clone status clean afterwards.

### Runtime-only venv (no devel)

`/usr/bin/python3.11 -m venv $FLEET_VENV/rtvenv` (job-local), then under `env -i` one `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple <wheel> pytest` -> rocm, rocm-sdk-core, rocm-sdk-libraries 10.2.0 pulled by the wheel's requirement (no devel, no device package; `rocm-sdk path --root` fails "rocm_sdk_devel module ... is not installed"), pccm 0.4.16, ccimport 0.4.4, numpy 2.4.6, pybind11 3.1.0, sympy 1.14.0, pytest 9.2.0. Tests from `git archive 3404f92 test`, run from that copy under `env -i` (HOME, PATH = the rtvenv's `bin`, /usr/bin, /bin, `HIP_VISIBLE_DEVICES`, `AMD_COMGR_CACHE_DIR` only). Probe: `cumm.__file__` in the rtvenv's site-packages, `CUMM_ROCM_PATH` None, build version (10, 2), `CUMM_ROCM_FROM_PIP_SDK` False, prebuilt archs ['gfx950'], device `gfx950:sramecc+:xnack-`, runtime 71726434, `get_hiprtc_hip_include()` = `<rtvenv>/.../_rocm_sdk_core/include`, `get_hip_build_kwargs()` raises "compiling HIP sources needs the ROCm development files (rocm[devel] or ROCM_PATH); compiling kernels at run time with hipRTC doesn't". The cache directory was emptied again after the probe:

    timeout 3000 python -m pytest -v -rs -p no:cacheprovider test_nvrtc_gemm.py test_nvrtc_inliner.py test_conv.py::test_sparse_conv_nvrtc test_gemm.py::test_hip_smem_limit test_conv.py::test_hip_smem_limit cutest_nvrtc_std.py
    17 passed, 4 skipped, 1 warning in 47.50s

Passed: 6 SIMT `test_nvrtc_gemm`, `test_nvrtc_matrix_instruction_gemm` AmdMfma f16 and bf16 at tile K 32 and 64, `test_dynamic_parallelism_refused_on_hip`, `test_inliner_kernel_1d`, `test_sparse_conv_nvrtc[ConstantMemory]` and `[KernelAndCPU]`, both `test_hip_smem_limit`, `test_nvrtc_std`. Skipped: the four AmdWmma cases ("device has no AmdWmma"). Warning: ccimport's locale deprecation. The cache held 76 entries (3.9 MB) afterwards, so every kernel was compiled by hipRTC in this run. Same counts as gfx1250's round-10 runtime-only run (17/4).

### Content checks

CUDA gate not rerun: "CUDA 12.8 compile check at 3404f92" (this host) already records it at this head. `jargon.py --port cumm` clean. README's "Build for AMD GPUs (ROCm)" documents the ROCm build beside the CUDA one (its stale AmdMfma "built, not run, for gfx950" sentence is already on record for Jeff in the gfx90a validation above; this run is more evidence that gfx950 runs). Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty, HEAD 3404f92990f9. Logs job-local in `scratch/logs/` (`core.log`, `suite.log`, `wheel.log`, `rt-install.log`, `rt-probe.log`, `rt.log`).

Fleet note: on this host the dispatcher puts MOAT's jsonschema in `<job>/pylib` through `PYTHONPATH`; an environment that clears `PYTHONPATH` (as the cumm runs must) leaves `utils/timeit.sh` with no usable Python. A job-local `MOAT_PYTHON` wrapper that sets `PYTHONPATH=<job>/pylib` only for MOAT's tools fixes it without touching the build environment. The fork's and this repository's pre-push hooks do not read `MOAT_PYTHON` the same way: `commit-project` run from that environment committed but its push failed ("no Python that can run the pre-push gates"), so run `moatlib.py` from the dispatcher's own environment.

## Records 2026-12-09: round 12 reopened for Jeff's rulings (no review held)

cumm was `review-passed` at 3404f92 with every platform completed there. Jeff Daily ruled three changes for one more porter round (12): (1) ruling (a) on the CUDA compile failure of `test_half_to_int8_host_and_device`, widening 2bfa685's host converter to every non-RTC host pass; (2) the stale `cumm/rocm_prebuilt.txt` marker must no longer override a later build; (3) the README's per-target wording (AmdMfma "built, not run" on gfx90a and gfx950). `review-passed -> reviewing -> changes-requested` was recorded on linux-gfx942 only to reach `porting`; no review was held. The single review of round 12 follows the round.

## Records 2026-12-09: linux-gfx1250 blocked by Jeff's ruling (hipBLASLt packaging defect)

Jeff Daily ruled 2026-12-09 to record linux-gfx1250 as blocked rather than completed: every gfx1250 failure goes through hipBLASLt, whose ROCm 10.2 `gfx1250v0/` directory lacks its `.dat` index files (this MI450 is an A0 part and loads that directory with no fallback; status 3 on every call). Tracked upstream at https://github.com/ROCm/rocm-libraries/issues/17176, fixed in ROCm 10.3 and nightlies after 2026-10-22. No test is skipped. When 10.3 is reachable: `set-blocked <name> linux-gfx1250 --clear`, revalidate, record the verdict. Release notes for this port should state the gfx1250 caveat, that ROCm 10.3 fixes it, and the workaround where one exists (`TORCH_BLAS_PREFER_HIPBLASLT=0` moves PyTorch's own GEMMs off hipBLASLt; it does not affect code that calls hipBLASLt directly).
## Porter round 12 -- 2026-12-09, linux-gfx942 (fleet job, headless): Jeff's three rulings

Ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=3` as pinned, `ulimit -c 0`. Stage `changes-requested` -> `porting` (lock taken by this job; see "Records 2026-12-09: round 12 reopened"). Fork `moat-port` 3404f92 -> **d2042b3**, 3 commits on top (no amend, rebase or force), plain push; `advance-head cumm d2042b3...` run. No review PR is recorded, so there were no threads to answer. 3404f92..d2042b3: 3 files, +24/-13.

Environment: the ROCm 10.2.0 SDK trees (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`), `rocm_sdk*`, `rocm_bootstrap` and the `rocm`, `rocm_sdk_{core,devel,libraries}`, `rocm_sdk_device_gfx942` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 copied with one `cp -a` from the mi300c-20261209-031530-review11-cumm-prompt job venv into `$FLEET_VENV` (the job's inherited ROCm 10.1 base links moved to job-local `venv-base-links-aside`, lark 0.12.0 / lark-stubs to `venv-aside`, copied `__pycache__` removed; 15 ROCm console scripts copied and re-shebanged). `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = this venv's `_rocm_sdk_devel`, `rocm-sdk test` OK (27 tests, 19.5 s). Fork cloned fresh into `projects/cumm/src`, `protect-fork` run, editable install `pip install --no-build-isolation --no-deps -e .` (cumm-rocm102 0.8.2, `CUMM_ROCM_FROM_PIP_SDK` True). ninja through a job-local wrapper with `-j$MAX_JOBS` (192 = physical cores). Python 3.11.17, g++ 13.3.0, AMD clang 24.0.0git (bdc35841c97f).

### Commits

| sha | title | ruling |
|---|---|---|
| 72ccd4a | Convert f16 to int8 in every host pass | 1, ruling (a) |
| 65a6d3c | [ROCm] Ignore a rocm_prebuilt.txt left by an earlier in-place build | 2 |
| d2042b3 | [ROCm] README: list the GPUs the matrix kernels were tested on | 3 |

### 72ccd4a: the host converter in every non-RTC host pass

`include/tensorview/gemm/math/numeric_convert.h`: the `#if defined(__HIPCC__)` around 2bfa685's host `NumericConverter<int8_t, half_t>` (round_to_nearest, round_toward_zero) is gone, so the specializations sit directly in the existing `#elif !defined(__CUDACC_RTC__)` host branch (reached by the CUDA host pass, the HIP host pass and a plain C++ compile; never by a device pass or runtime compilation, which take the `__HIP_DEVICE_COMPILE__` / `__CUDA_ARCH__` branches or are RTC). The helper is renamed `HipHostFloatToInt8Saturate` -> `HostFloatToInt8Saturate`, and its comment says "host pass" instead of "HIP host pass". No line of the device branches changed. No `[ROCm]` prefix: the added lines name no HIP (the commit gate agrees, `audit-commits` OK).

- **Header-alone host compile, system g++, no HIP and no nvcc** (`agent_space/hdr/build.sh`, `hdr.cc`): `g++ -std=c++17 -O2 -DTV_CUDA -include cuda_runtime.h -include prelude.h -I<tree>/include -I<CUDA 13.1 headers> -I<cccl v3.1.0>/libcudacxx/include hdr.cc`. `g++ -dM -E` defines none of `__HIPCC__`, `__CUDACC__`, `__CUDACC_RTC__`, `__CUDA_ARCH__` (the test also `#error`s if any is set). Why the extras: without `TV_CUDA` the header does not compile at all (upstream too: `float_e4m3_t` is used, and `float8.h` is included only under `TV_HARDWARE_ACC_CUDA`); with it `dtypes.h` includes `<cuda_fp16.h>`, taken from the NVIDIA CUDA 13.1 headers triton ships in the image (`/opt/python-3.11-venv/.../triton/backends/nvidia/include`, read only), which need `<nv/target>` (a shallow clone of NVIDIA/cccl v3.1.0 in `agent_space/cccl`); `prelude.h` declares `__byte_perm`, which nvcc's host pass declares itself and line 2538 uses (unrelated to this change). The test instantiates both converters and compares them with a reference (`cvt.{rni,rzi}.sat.s8.f32`: NaN 0, saturate to [-128, 127], `nearbyint` in double under round-to-nearest, or `trunc`) for all 65536 f16 bit patterns under each of FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO, and the float helper for all 2^32 float bit patterns under FE_UPWARD.
  - Before (3404f92 worktree): fails with nvcc's errors, `numeric_convert.h:74:12: error: conversion from 'const ... source_type' {aka 'const tv::half_t'} to '... result_type' {aka 'signed char'} is ambiguous`, once for round_to_nearest and once for round_toward_zero.
  - After: compiles; `half: 524288 checks, 0 mismatches; float: 2^32 x 2 checks, 0 mismatches` (107 s).
- **HIP side is a pure rename**: `amdclang++ -x hip --offload-arch=gfx942 -E -P -DTV_CUDA` of a TU including only `numeric_convert.h`, at 3404f92 and d2042b3 (equal-length worktree paths), `--cuda-host-only` (62256 lines) and `--cuda-device-only` (62295 lines): identical once `HipHostFloatToInt8Saturate` is renamed in the 3404f92 output.
- **Code objects (gfx942)**: round 11's `build_mod1.py`/`co_cmp.py` (copied from the port11 job; `co_cmp.py` restricted to gfx942), worktrees `agent_space/co/wbase` = 3404f92 and `whead` = d2042b3, GEMM and conv test modules of `_matrix_params` / `matrix_conv_params` for AmdMfma and AmdWmma, `CUMM_HIP_ARCH_LIST=gfx942`, llvm tools of this venv's 10.2 SDK: 133 `.cu.o` each side; **107 of 107 kernels identical** (instructions plus VGPR/SGPR/AGPR/spill/scratch/LDS notes), 0 differ, 0 gone, 0 new. The whole `.cu.o` files are not byte-identical (0 of 133) because each embeds its own tree path (`wbase` vs `whead`), as in round 11.

**CUDA host behavior changes only where upstream failed to compile.** The replaced code path is the generic `NumericConverter<T, S, Round>::convert`, `static_cast<int8_t>(half_t)`, which is ambiguous (`half_t::operator float`, `operator double`, `operator bool`) in any host pass. The ambiguity is inside a function body, not in a declaration or a SFINAE context, so it is a hard error, never an overload that silently loses: any translation unit whose CUDA host pass instantiated the converter failed to compile before, and every one that compiled does not instantiate the new specializations (an uninstantiated specialization emits no code). Where the instantiations are:
- Upstream cumm (d971d02, `= git merge-base origin/moat-port upstream/main`): `git grep` finds no `NumericConverter<int8_t...>` / `int8_t, half_t` use outside `numeric_convert.h`; the int8 epilogues reach the converter only from `__global__` kernels (device pass only). The CUDA compile checks at 83faea2 and 3404f92 (mi355 host) built every cumm kernel, core_cc and test module with nvcc; the only host-pass instantiation they hit was the new `test_half_to_int8_host_and_device` (its `TV_HOST_DEVICE_INLINE` helper is a non-template, compiled in the host pass, and its host loop calls it); upstream d971d02 fails the same way on that test's TU.
- spconv `moat-port` 26c948f: `git grep` finds no `NumericConverter` or `int8_t, half_t` in spconv's own sources; its `s8,s8,s8,s32,f16` descriptors (in `spconv/core.py`) generate kernels whose epilogue is reached only from device code. Upstream spconv master (merge base 263d6b4) already lists `s8,s8,s8,s32,f16` 29 times in `core.py` and ships CUDA wheels built with upstream cumm, which would not compile if any host pass instantiated the converter. The int8 `tv::dispatch` lists in `maxpool.py` do not use `NumericConverter`.
- So nothing that compiles on CUDA today changes; the CUDA nvcc check below must confirm it with real nvcc.

### 65a6d3c: a stale `cumm/rocm_prebuilt.txt` no longer drives the build

`setup.py` reads `cumm/constants.py` through `_load_constants()`; if that reports `TENSORVIEW_IS_ROCM_PREBUILT` (a marker in the source tree), it deletes `cumm/<ROCM_PREBUILT_MARKER>` and reloads the constants before anything else reads them. The marker is only ever a build output (`CopyHeaderCallback` writes it, into the source tree for an in-place build and into `build/lib` for a wheel), so after this, any marker present at the end of a `setup.py` run was written by that run. The cumm package itself (`cumm.common`, imported later by the callback and `HipPCCMBuild`) is first imported after the deletion, so it sees no stale marker either. Runtime behavior of an installed wheel is unchanged (setup.py does not run there). Side effect, intended: any `setup.py` run in a tree that held a `CUMM_DISABLE_JIT=1` editable install removes that install's marker; the next `import cumm` then treats the tree as a source build (JIT on import unless `CUMM_DISABLE_JIT=1`), and a `CUMM_DISABLE_JIT=1` re-install writes a new marker. Not changed: the CUDA analogue (`cumm/libcudacxx_include` left in the tree by a CUDA `CUMM_DISABLE_JIT=1` editable install makes `TENSORVIEW_IS_CUDA_PREBUILT` true in later runs) is upstream behavior and outside this port.

Reproduction (`agent_space/mk/run.sh`, each case a fresh `git clone --no-local` checked out at 3404f92; "after" = the same with 65a6d3c's `setup.py` copied in; `$FLEET_VENV/bin/python -m pip ... --no-build-isolation --no-deps`; logs `before.log`, `after.log`):

| case | before (3404f92) | after (65a6d3c) |
|---|---|---|
| 1. `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST="gfx90a;gfx942" pip install -e .` | marker `gfx90a gfx942` / `10.2`, `Requires-Dist: rocm[libraries]==10.2.*` | same |
| 1, then `CUMM_HIP_ARCH_LIST=gfx942 pip install -e .` (JIT) in the same tree | installed METADATA has **no** `rocm[libraries]`; marker stays; `import cumm` (JIT core_cc build, 55 steps): `TENSORVIEW_IS_ROCM_PREBUILT` True, `CUMM_ROCM_FROM_PIP_SDK` False | `Requires-Dist: rocm[libraries]==10.2.*`; marker gone; `import cumm`: prebuilt False, from pip SDK True, (10, 2), archs ['gfx942'] |
| 2. same stale marker, then `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel .` | `cumm-rocm102`, **no** `rocm[libraries]`; wheel marker `gfx942` / `10.2`; source-tree marker stays | `cumm-rocm102`, `Requires-Dist: rocm[libraries]==10.2.*`; wheel marker `gfx942` / `10.2`; source-tree marker gone |
| 3. clean clone, same wheel command | `cumm_rocm102-0.8.2-cp311-cp311-linux_x86_64.whl`, 253 files, marker `gfx942\n10.2\n`, `rocm[libraries]==10.2.*` | the same: 253 files with an identical file list, marker `gfx942\n10.2\n` (byte for byte), `rocm[libraries]==10.2.*`; no marker left in the tree |
| 4. hand-written stale marker `gfx90a` / `10.1` (a tree last built with another ROCm), `python setup.py --name`, and `pip install --dry-run --report -e .` | `cumm-rocm101`, no `rocm` requirement | `cumm-rocm102`, `rocm[libraries]==10.2.*` (from the ROCm installation) |

Wheel sizes in case 3 differ by a few bytes between runs (1724820 vs 1724815; core_cc is rebuilt each time), not in content listing.

### d2042b3: README per-target table

AmdMfma line: "Tested on gfx942; built, not run, for gfx90a and gfx950" -> "Tested on gfx90a, gfx942 and gfx950" (validations at 3404f92 on gfx90a and gfx950 ran and passed `test_matrix_instruction_kernels[AmdMfma]`, `test_matrix_instruction_conv[AmdMfma]` and the hipRTC AmdMfma GEMM at tile K 32 and 64). AmdWmma line gains "Tested on gfx1100, gfx1201 and gfx1250" (gfx1100 and gfx1201 at 3404f92; gfx1250's 3404f92 run passed every AmdWmma test, its only failures being the 12 hipBLASLt cases of rocm-libraries#17176, and it completed at 3d37de3). The rest of the table was checked against the notes and left alone: the target lists match `get_available_algo_str_from_gfx`'s families; gfx1101-1103, gfx1150-1153, gfx1200 and gfx1250-strict are listed as targets without a tested claim; the "Linux, wheel" arch example `gfx90a;gfx942;gfx950;gfx1100;gfx1201` and the GPU test command are still right.

### Tests (gfx942)

Full suite at d2042b3's tree, editable install, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, new empty `AMD_COMGR_CACHE_DIR`, wrapped in `utils/timeit.sh cumm test`:

    CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 150.47s

Same counts as round 11 and the 3404f92 validation (71/6). Skips: AmdWmma x6 (`test_conv.py:383`, `test_gemm.py:266`, `test_nvrtc_gemm.py:137` x4). `test_half_to_int8_host_and_device`, `test_int8_inference_conv[f32]` and `[f16]` passed. 82 comgr cache entries. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at d2042b3. `jargon.py --port cumm` clean, `prose.py` clean on all three messages, `audit-commits cumm` OK; titles 38, 67 and 62 characters.

### What the review must check

- Only 3404f92..d2042b3 (3 commits, 3 files).
- 72ccd4a: that every pass reaching the `#elif !defined(__CUDACC_RTC__)` branch is a host pass (nvcc host, HIP host, plain C++), and that no CUDA or HIP device pass or RTC compile sees the new specializations; that the hard-error argument holds (ambiguity in the generic body, not SFINAE), so no CUDA object that compiled before can change; the upstream cumm and spconv 26c948f instantiation survey above; the header-alone g++ evidence (and that its `-DTV_CUDA`, CUDA headers and `__byte_perm` prelude stand in fairly for nvcc's host pass); the commit carries no `[ROCm]` prefix because it is shared code.
- 65a6d3c: that deleting the marker at `setup.py` start is safe for every flow (wheel, editable JIT, editable `CUMM_DISABLE_JIT=1`, `setup.py --name`/`egg_info`, sdist), including the intended side effect on an existing in-tree `CUMM_DISABLE_JIT=1` install; that nothing imports the cumm package before the deletion; the reproduction table.
- d2042b3: the tested-GPU claims against the validation sections (gfx1250 cited from its 3404f92 run, where the AmdWmma tests passed and no state was recorded).
- Expected carry-forward: the delta is `mixed` (a header, `setup.py`, the README). The header changes only the name of a host helper on HIP (preprocessed HIP host and device output identical modulo the rename; 107/107 gfx942 kernels identical), `setup.py` changes only the stale-marker flows (clean wheel identical), and the README is docs. So I expect `carry-forward ... binary-equiv --host-checked` to hold for gfx90a, gfx950, gfx1100 and gfx1201 from their 3404f92 validations, and for gfx942 from this round's run, after review passes; nothing in the delta is arch-dependent. gfx1250 stays as it is (completed at 3d37de3; its state at 3404f92 awaits Jeff's hipBLASLt ruling).

### What the CUDA nvcc check must cover (mi355 host)

- `test_tensorview_gpu.py::test_half_to_int8_host_and_device` must now **compile** with nvcc (its TU `TvInt8HostDeviceTest_half_to_int8.cu`, and the standalone `h2i8.cu` of the 83faea2 check). No NVIDIA GPU is on that host, so run its host part on the CPU: build a host-only driver that calls `tvtest::half_to_int8` for the test's 32 values (or reuse this round's `agent_space/hdr/hdr.cc`, compiled with `nvcc -x cu -std=c++17 -DTV_ENABLE_HARDWARE_ACC` so the converter is compiled by nvcc's host pass) and compare with numpy's `clip(rint|trunc)` (NaN 0); the device half stays `cuda-not-validated`.
- Expect every other CUDA object unchanged: kernel text, nvcc command lines, cubin `.text` and core_cc identical to 3404f92 for the existing lists (the CUDA device pass is untouched; the host pass gains specializations nothing else instantiates). `test_int8_inference_conv[f16]` and `[f32]` and `test_cublaslt.py` still compile and link.
- `setup.py` on CUDA: `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 pip wheel .` name, file list (968) and `Requires-Dist` unchanged, and no `rocm_prebuilt.txt`; with a stale `cumm/rocm_prebuilt.txt` in the tree, the CUDA wheel no longer reads it (before, a stale marker made `constants.py` take the ROCm prebuilt branch even on a CUDA build host, `CUMM_HIP_BUILD` True; worth one check).

### PR-body squash list (additions)

- 2bfa685's message says the host specializations are HIP-only ("on HIP", "The CUDA path is unchanged"); 72ccd4a widens them to every host pass, so a squashed message must describe the final scope.

## Lesson for moat-porting: `utils/timeit.sh` needs the MOAT Python and runs from the repository root

With a job venv that lacks `jsonschema` first on PATH, `timeit.sh` refuses ("no Python that can run MOAT's tools"); set `MOAT_PYTHON` to the interpreter orient uses. It also runs the wrapped command from the MOAT repository root, so relative paths into `projects/<name>/src` fail (pytest: "file or directory not found"); wrap as `timeit.sh <name> test -- bash -c "cd <abs src> && ..."`.

### Questions for Jeff

1. 65a6d3c deletes a stale marker rather than only ignoring it. The side effect is that any `setup.py` run in a tree holding a `CUMM_DISABLE_JIT=1` editable install turns that install into a source build until it is reinstalled with `CUMM_DISABLE_JIT=1`. Keep deletion? Recommendation: yes; the marker is a build output, deleting it is what makes the next import and wheel agree with the build that ran, and ignoring it would need a new environment variable that `cumm.common` must also honor.
2. The CUDA analogue (a `cumm/libcudacxx_include` left by a CUDA `CUMM_DISABLE_JIT=1` editable install makes later runs think they are a CUDA prebuilt) is upstream behavior. Leave it out of this port? Recommendation: yes, leave it; it predates the port and does not affect ROCm builds.

## Review 2026-12-09, round 12 (linux-gfx942, fleet job, headless): 3404f92..d2042b3

Reviewer role, ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=3` as pinned, `ulimit -c 0`. Lock taken from `ported`. Fork cloned fresh at d2042b3 (= `origin/moat-port`, push URL disabled, `protect-fork cumm` run), `pip install --no-build-isolation --no-deps -e .`. Environment: the job's inherited ROCm 10.1 base links moved to job-local `venv-base-links-aside` and lark 0.12.0 / lark-stubs to `venv-aside`; then, with one `cp -a` from the mi300c-20261209-093659-port12-cumm-prompt job venv, `_rocm_sdk_{core,devel,libraries}`, `rocm_sdk*`, `rocm_bootstrap`, the `rocm`, `rocm_sdk_{core,devel,libraries}`, `rocm_sdk_device_gfx942` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 (copied `__pycache__` removed; 15 ROCm console scripts copied and re-shebanged). `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = this venv's `_rocm_sdk_devel`, `rocm-sdk test` OK (27 tests, 19.4 s). ninja through a job-local wrapper with `-j$MAX_JOBS` (192). Reviewed with the pr-review skill; one independent child agent fact-checked every porter claim and both findings with its own scripts (`agent_space/fc12/`). Round 11's conclusions stand: the delta (3 files, +24/-13) touches only the host int8 converter block, the top of `setup.py` and two README lines.

**Verdict: changes requested.** Two findings, one in build code and one in a code comment. The converter, the instantiation argument and the README are sound.

### Findings

1. **`setup.py:186-196` (`CopyHeaderCallback`): a non-ROCm `CUMM_DISABLE_JIT=1` wheel built after a ROCm wheel in the same tree ships the stale `rocm_prebuilt.txt`, and the installed package then imports as a ROCm prebuilt.** The callback's non-HIP path removes stale `lib/`, `nvrtc_include/`, `include/` and `libcudacxx_include/` from `package_dir`, but never the marker; only the HIP branch writes it. setuptools keeps earlier files in the in-tree `build/lib.linux-x86_64-cpython-311/`, so 65a6d3c's top-of-file deletion (source tree only) does not reach this one. Reproduced by the reviewer (`agent_space/r12/mk/c_d2042b3`) and independently by the child agent (`agent_space/fc12/wt`):
   - `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel . --no-build-isolation --no-deps` -> `cumm_rocm102-0.8.2`, leaving `build/lib.linux-x86_64-cpython-311/cumm/rocm_prebuilt.txt` (`gfx942` / `10.2`).
   - Then, in the same tree, `CUMM_ROCM=0 CUMM_DISABLE_JIT=1 pip wheel . --no-build-isolation --no-deps` -> `cumm-0.8.2-cp311-cp311-linux_x86_64.whl` whose `core_cc` is a fresh CPU build (no `libamdhip64` NEEDED) but which contains `cumm/rocm_prebuilt.txt` = `gfx942\n10.2\n`.
   - `pip install --no-deps --target tgt` of that wheel, then `import cumm.constants`: `TENSORVIEW_IS_ROCM_PREBUILT True`, `CUMM_HIP_BUILD True`, `CUMM_CPU_ONLY_BUILD False`, `CUMM_ROCM_PREBUILT_ARCHS ['gfx942']`.
   - A CUDA build on a host with both nvcc and ROCm (the `CUMM_ROCM` switch exists for that host) takes the same non-HIP branch (code read; no nvcc here). The pure JIT wheel is not affected (it uses `build/lib`, checked by both).
   - Pre-existing at 3404f92 (the callback is byte-identical), but it is a port addition (upstream has no marker), it is the same stale-marker class as Jeff's ruling 2, and it makes 65a6d3c's message false ("so the marker in an installed package always describes the build that produced it").
   - Fix (child agent tested): `(package_dir / "cumm" / ROCM_PREBUILT_MARKER).unlink(missing_ok=True)` right after `from cumm.constants import ROCM_PREBUILT_MARKER` (`setup.py:189`), before the HIP branch; the second wheel then has no marker. HIP builds rewrite the file right after, so their output is unchanged (to be confirmed by the porter with a clean ROCm wheel: 253 files, marker `gfx942\n10.2\n`). The commit message of the fix (or the squash) must then describe both deletions.
2. **`include/tensorview/gemm/math/numeric_convert.h:396-398`: the comment overstates the CUDA case now that the block is in every host pass.** It says the host pass of host and device callers, "the int8 epilogue with an f16 compute type", instantiates these. That holds for clang's HIP host pass and for host-and-device helpers such as the test's, but nvcc's host pass does not instantiate the device-only epilogue (`output_op/linear.py` members are `pccm.cuda.member_function(device=True)`, pccm default `host=False`; `test_int8_inference_conv[f16]` built with nvcc at 83faea2 with no CUDA host specialization, notes "CUDA 12.8 compile check at 83faea2"). Suggested: "A host pass that instantiates these (a host and device caller, or HIP's host pass of the int8 epilogue with an f16 compute type) gets the same results as ...". Comment only; no codegen change.

### Checks run (evidence, not findings)

- **Full suite on gfx942** (editable install at d2042b3, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, new empty `AMD_COMGR_CACHE_DIR`, wrapped in `utils/timeit.sh cumm test`): `CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **71 passed, 6 skipped** (AmdWmma x6: `test_conv.py:383`, `test_gemm.py:266`, `test_nvrtc_gemm.py:137` x4), 169.1 s, 82 cache entries; `test_half_to_int8_host_and_device`, `test_int8_inference_conv[f32]` and `[f16]` passed. Same counts as round 12. `git -C projects/cumm/src status --porcelain --untracked-files=no` empty.
- **The converter against an integer-only model of `cvt.{rni,rzi}.sat.s8.f32`** (`agent_space/r12/cvt/cvt_check.cc`, the reviewer's own; the reference decodes the float bit pattern and rounds with integer arithmetic only: NaN 0, |x| >= 128 saturates, ties to even, no FP operation). It runs `NumericConverter<int8_t, half_t, R>` for all 65536 f16 patterns and `HostFloatToInt8Saturate<R>` for all 2^32 float patterns, both roundings, under six floating-point environments per thread: FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO, and TONEAREST and UPWARD with MXCSR FTZ+DAZ set. It also asserts the rounding mode is unchanged after the calls.
  - g++ 13.3 plain host compile (the CUDA-host-pass stand-in, `-DTV_CUDA -include cuda_runtime.h`, CUDA 13.1 headers from triton, cccl v3.1.0 `libcudacxx/include` read from the port12 job, a one-line `__byte_perm` declaration): **0 mismatches** in all 12 f16 and f32 sweeps (2 x 2^32 x 6 float checks).
  - hipcc `-x hip --cuda-host-only` (AMD clang 24, the HIP host pass): **0 mismatches**, same sweeps.
  - Before: with 3404f92's and with upstream d971d02's header, a g++ TU calling `NumericConverter<int8_t, tv::half_t>::convert` fails at `numeric_convert.h:74:12` with the ambiguous-conversion error, the same as nvcc's.
  - Every operation in the helper is exact for |s| <= 128 (fmin/fmax, trunc, `s - t`, fabs, fmod, +-1), and `half_t::convert` on host is bit manipulation (or F16C), so the result cannot depend on the rounding mode or FTZ/DAZ. The child agent's own check (`agent_space/fc12/h2i.cc`, HIP host, numpy-style reference) agreed: 524288 checks, 0 bad.
- **HIP preprocessed output**: `hipcc -x hip --offload-arch=gfx942 -E -P -DTV_CUDA` of a TU including only `numeric_convert.h`, trees of 3404f92 and d2042b3 with paths normalized: `--cuda-device-only` byte-identical (62494 lines, no `HostFloatToInt8Saturate`); `--cuda-host-only` identical once `HipHostFloatToInt8Saturate` is renamed (62455 lines). `include/` differs between the trees only in `numeric_convert.h`.
- **Passes reaching the branch** (child agent): hipRTC (10.2 `libhiprtc`, gfx942) defines `__HIP_DEVICE_COMPILE__` and `__HIPCC_RTC__`, not `__CUDACC_RTC__`/`__CUDA_ARCH__`, so it takes the first branch; cumm's hipRTC path adds only `--offload-arch` and `-D` flags (`cumm/nvrtc/__init__.py:306-314`); NVRTC defines `__CUDA_ARCH__`. So only the nvcc host pass, the HIP host pass and plain C++ reach the new specializations.
- **Hard-error argument** (child agent, `agent_space/fc12/amb.cc`): `half_t`'s conversion operators are unchanged on CUDA since d971d02 (the port only widens two `__CUDACC__` guards); `convert` declares its return type, so no SFINAE or `decltype` probe sees the body; class-only uses (`round_style`, `result_type`) compile before and after with the same values; `NumericArrayConverter<int8_t, half_t, N>` has no specialization and loops over `NumericConverter`. No CUDA object that compiled before 72ccd4a can change.
- **Instantiation survey** (child agent): upstream d971d02 has no `NumericConverter`/`int8_t, half_t` use outside the header, and its int8 lists are `s8,s8,s8,s32,s32` / `s8,s8,s32,s32,s32` only. spconv `moat-port` 26c948f (clean tree, HEAD verified) has no `NumericConverter` use; `s8,s8,s8,s32,f16` occurs 30 times in `spconv/core.py` (29 at upstream 263d6b4); the epilogue that converts is `__device__`-only. The porter's claim holds.
- **65a6d3c flows** (reviewer, fresh `git clone --no-local` trees `agent_space/r12/mk/c_3404f92` and `c_d2042b3`):
  - Clean `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel .`: both `cumm_rocm102-0.8.2`, 253 files, identical file lists, marker `gfx942\n10.2\n`, `Requires-Dist: rocm[libraries]==10.2.*`; METADATA differs only in the README lines of d2042b3. No marker left in either source tree.
  - `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST="gfx90a;gfx942" pip install -e .` at d2042b3: marker `gfx90a gfx942` / `10.2`, `Requires-Dist: rocm[libraries]==10.2.*`, import reports prebuilt with `['gfx90a', 'gfx942']`. Then `python setup.py --name` -> `cumm-rocm102`, marker deleted, `import cumm.constants` reports prebuilt False, from pip SDK True.
  - Marker restored, `python setup.py sdist`: 173 entries, no `rocm_prebuilt.txt`, marker deleted. `egg_info` with a restored marker: `rocm[libraries]==10.2.*` in `requires.txt` (3404f92: absent). Hand-written `gfx90a` / `10.1` marker: `--name` -> `cumm-rocm102` (3404f92 `cumm-rocm102` only because its marker said 10.2 here; the porter's 10.1 case was reproduced by the child agent).
  - Child agent: the marker is untracked, not in `MANIFEST.in`, written only by `CopyHeaderCallback`; `constants.py:26` resolves `PACKAGE_ROOT` to the same directory setup.py unlinks in; nothing imports the `cumm` package before `setup.py:46` (first imports at 189, 192, 217, 239; pccm and ccimport import no cumm). Observation, not a finding: with a read-only `cumm/` holding a marker, every `setup.py` command now dies with `PermissionError` at `setup.py:46` (before, it ran with the stale data); a marker only gets there through a writable in-place build.
- **Side-effect wording, records**: the porter's account says that after the deletion "the next `import cumm` then treats the tree as a source build (JIT on import unless `CUMM_DISABLE_JIT=1`)". JIT on import was already the behavior of any editable install with the marker present (`cumm/__init__.py:56-66` builds core_cc whenever the project is editable and `CUMM_DISABLE_JIT` is unset; the reviewer's `import cumm.constants` from the in-tree `CUMM_DISABLE_JIT=1` editable install rebuilt core_cc, 55 steps, with the marker in place). What the deletion changes is only the constants (`TENSORVIEW_IS_ROCM_PREBUILT`, the marker's arch list and ROCm version, the pip-runtime preload).
- **README (d2042b3)**: AmdMfma ran and passed at 3404f92 on gfx942, gfx90a and gfx950 (`test_matrix_instruction_kernels`, `test_matrix_instruction_conv`, hipRTC tile K 32 and 64); AmdWmma on gfx1100 and gfx1201 at 3404f92, and on gfx1250 at 3404f92 (59 passed; the 12 failures are all `test_cublaslt.py`, hipBLASLt rocm-libraries#17176) and at 3d37de3. The gfx1250 block concerns hipBLASLt packaging, not the WMMA kernels, so the claim stands.
- **Commits**: titles 38, 67, 62 characters; `[ROCm]` absent on 72ccd4a (shared code) and present on the other two (AMD-only); AI disclosure, no trailers, ASCII; `jargon.py --port cumm` clean, `audit-commits cumm` OK.

### PR-body squash list (additions)

- 65a6d3c's title says "Ignore", but the code deletes the marker ("Remove a stale rocm_prebuilt.txt ..." is accurate). Its sentence "the marker in an installed package always describes the build that produced it" is true only once finding 1 is fixed.
- 72ccd4a's Test Plan says "the gfx942 code objects ... are identical"; what was measured is 107/107 kernels identical (instructions plus register/LDS metadata), while 0 of 133 `.cu.o` are byte-identical (embedded tree paths). "The gfx942 kernels ... are identical" is accurate.
- 72ccd4a has no after-evidence from real nvcc yet; its message does not claim it, and the pending CUDA nvcc check (mi355 host) must supply it before the round is presented.

### Carry-forward expectation (not recorded)

Agreed for this delta: it is `mixed`, HIP-side it changes only a host helper's name (preprocessed HIP host and device output identical modulo the rename; 107/107 gfx942 kernels identical per the porter), `setup.py` changes only stale-marker flows (clean wheel identical), and the README is docs; nothing is arch-dependent. `binary-equiv --host-checked` from the 3404f92 validations would hold for gfx90a, gfx950, gfx1100 and gfx1201. Finding 1's fix touches only `CopyHeaderCallback`'s marker handling (build-time, arch-independent) and finding 2 only a comment, so the same expectation should carry to the fixed head, after its review and a clean-wheel check.

### On the porter's questions

1. Delete versus ignore: delete. The marker is a port-introduced build output with no user content; ignoring it would need every reader (`constants.py` at import, the callback) to agree on an override. The side effect is narrower than described (see "Side-effect wording" above). Finding 1 extends the same rule to the wheel staging directory.
2. The CUDA `libcudacxx_include` analogue: leave it; it is upstream behavior.

### Questions for Jeff

None new beyond the porter's two, answered above with recommendations (keep deletion; leave the CUDA analogue).

## Porter round 13 -- 2026-12-09, linux-gfx942 (fleet job, headless): review round 12's two findings

Ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=3` as pinned, `ulimit -c 0`. Stage `changes-requested` -> `porting` (lock taken by this job). Fork `moat-port` d2042b3 -> **b16a5f9**, 2 commits on top (no amend, rebase or force of anything pushed), plain push; `advance-head cumm b16a5f9...` run. No review PR is recorded, so there were no threads to answer. d2042b3..b16a5f9: 2 files, +7/-3. The "CUDA 12.8 compile check at d2042b3" section had not landed when this round started or ended; nothing here depends on it.

Environment: the job's inherited ROCm 10.1 base links moved to job-local `venv-base-links-aside` and lark 0.12.0 / lark-stubs to `venv-aside`; then, with one `cp -a` from the mi300c-20261209-100309-review12-cumm-prompt job venv, `_rocm_sdk_{core,devel,libraries}`, `rocm_sdk*`, `rocm_bootstrap`, the `rocm`, `rocm_sdk_{core,devel,libraries}`, `rocm_sdk_device_gfx942` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 (copied `__pycache__` removed; 15 ROCm console scripts copied and re-shebanged). `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = this venv's `_rocm_sdk_devel`, `rocm-sdk test` OK (27 tests, 21.0 s). Fork cloned fresh into `projects/cumm/src`, `protect-fork` run, editable install `pip install --no-build-isolation --no-deps -e .`. Plain pip/ninja (no `-j` wrapper this round).

### Commits

| sha | title | finding |
|---|---|---|
| 3baf926 | [ROCm] Remove a rocm_prebuilt.txt staged by an earlier wheel build | 1 |
| b16a5f9 | [ROCm] Say which host passes use the host f16-to-int8 converters | 2 |

Both were committed locally once (191943a, 51704e5), then recreated before any push with `git reset --mixed d2042b3` because `prose.py` flagged `rocm[libraries]` in 191943a's body as miscased ROCm (now in backticks); the trees are identical, and nothing at or below d2042b3 was touched.

### 3baf926: `CopyHeaderCallback` removes a staged marker

`setup.py`, right after `from cumm.constants import ROCM_PREBUILT_MARKER`: `(package_dir / "cumm" / ROCM_PREBUILT_MARKER).unlink(missing_ok=True)` with a one-line comment, the review's suggested fix. It runs for every build before the HIP branch, which rewrites the file right after, so ROCm output is unchanged. 65a6d3c's source-tree deletion stays as it is (Jeff did not overrule delete over ignore). `missing_ok` needs Python 3.8, which is `REQUIRES_PYTHON`'s floor.

Reproduction (`agent_space/r13/run.sh <label> <0|1>`): a fresh `git clone --no-local` of the fork at d2042b3, "after" = the same with 3baf926's `setup.py` hunk applied; `$FLEET_VENV/bin/python -m pip wheel . --no-build-isolation --no-deps`; logs `agent_space/r13/{before,after}.out`, `w1.log`, `w2.log`.

| step | before (d2042b3) | after (3baf926) |
|---|---|---|
| 1. `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel .` | `cumm_rocm102-0.8.2`, 253 files, marker `gfx942\n10.2\n`, `Requires-Dist: rocm[libraries]==10.2.*`; marker left in `build/lib.linux-x86_64-cpython-311/cumm/` | identical file list (253), marker `gfx942\n10.2\n` byte for byte, same `Requires-Dist`; same staged marker |
| 2. same tree, `CUMM_ROCM=0 CUMM_DISABLE_JIT=1 pip wheel .` | `cumm-0.8.2`, 253 files **including `cumm/rocm_prebuilt.txt` = `gfx942\n10.2\n`** | `cumm-0.8.2`, 252 files, no marker; file list identical to a `CUMM_ROCM=0 CUMM_DISABLE_JIT=1` wheel built in a clean tree with the fix (`agent_space/r13/cpu`, 251 = 251 names excluding RECORD) |
| 3. `pip install --no-deps --target tgt` of wheel 2, `CUMM_ROCM=0 python -I -c "import cumm.constants ..."` | `TENSORVIEW_IS_ROCM_PREBUILT True`, `CUMM_HIP_BUILD True`, `CUMM_CPU_ONLY_BUILD False`, archs `['gfx942']` | `TENSORVIEW_IS_ROCM_PREBUILT False`, **`CUMM_HIP_BUILD False`**, `CUMM_CPU_ONLY_BUILD True`, archs `[]` |

No marker in either source tree afterwards. Note on step 3: without the marker, `constants.py` detects the build kind at import from the environment, so an import of the fixed wheel without `CUMM_ROCM=0` on this ROCm host reports `CUMM_HIP_BUILD True` (from the ROCm SDK in the venv, `TENSORVIEW_IS_ROCM_PREBUILT False`), which is the upstream-style runtime detection of a non-prebuilt package, not the marker. `CUMM_ROCM=0` stands in for a host without ROCm, the host such a wheel is built for.

### b16a5f9: comment at `numeric_convert.h:396-400`

Now: "HIP's host pass instantiates these through the int8 epilogue with an f16 compute type; on CUDA they serve host code such as the converter test (nvcc's host pass does not instantiate the device-only epilogue). Same results as the device pass and as CUDA's cvt.{rni,rzi}.sat.s8.f32: NaN gives 0, ties round to even." Preprocessed output unchanged: `hipcc -x hip --offload-arch=gfx942 -E -P -DTV_CUDA -Iinclude -Iinclude/tensorview/hip/shim` of a TU including only `numeric_convert.h`, trees of d2042b3 (`git archive`) and the fixed tree (`agent_space/r13/pp_{base,head}`), `--cuda-host-only` 62570 lines and `--cuda-device-only` 62609 lines, both **byte-identical** (`cmp`). (The shim include is needed for `cuda_fp16.h`; round 12's runs got it some other way and report slightly different line counts.) `include/` differs between the trees only in that comment.

### Tests (gfx942)

Full suite at the b16a5f9 tree (the commits were made from the tested working tree; `git status --porcelain --untracked-files=no` empty after), editable install, `cumm/build`, `test/build`, `cumm/core_cc*.so` and all `__pycache__` removed, new empty `AMD_COMGR_CACHE_DIR`, wrapped in `utils/timeit.sh cumm test` (`MOAT_PYTHON=/opt/python-3.11-venv/bin/python3`):

    CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
    71 passed, 6 skipped, 2 warnings in 169.13s

Same counts as rounds 11 and 12 and the 3404f92 validation. Skips: AmdWmma x6 (`test_conv.py:383`, `test_gemm.py:266`, `test_nvrtc_gemm.py:137` x4). `test_half_to_int8_host_and_device`, `test_int8_inference_conv[f32]` and `[f16]` passed. 82 comgr cache entries. `jargon.py --port cumm` clean, `prose.py` clean on both messages, `audit-commits cumm` OK; titles 66 and 64 characters, `[ROCm]` on both (3baf926 is the ROCm marker; b16a5f9's added lines name HIP).

### What the review must check

- Only d2042b3..b16a5f9 (2 commits, 2 files, +7/-3).
- 3baf926: that the unlink runs on every path through `CopyHeaderCallback` before either branch, that the HIP branch still writes the marker after it (clean ROCm wheel identical: 253 files, `gfx942\n10.2\n`, `rocm[libraries]==10.2.*`), and that the second wheel of the reproduction has no marker and imports with `CUMM_HIP_BUILD False` (with `CUMM_ROCM=0`; see the note on step 3 above). That the JIT wheel (`build/lib`, no callback marker) and editable installs are unaffected. That its message describes the staging-directory deletion and that, together with 65a6d3c, the squash message must describe both deletions.
- b16a5f9: the comment against the review's wording and the facts (`output_op/linear.py` device-only members; the converter test's host helper); preprocessed HIP output byte-identical.
- Expected carry-forward: the delta is `setup.py` (build-time, arch-independent, only the staged-marker flow; clean ROCm wheel identical) and a comment (preprocessed output identical). `binary-equiv --host-checked` from the 3404f92 validations should hold for gfx90a, gfx950, gfx1100 and gfx1201, and gfx942 from this run, after review passes. gfx1250 stays blocked by Jeff's ruling (rocm-libraries#17176).

### What the CUDA nvcc check must add for this delta (mi355 host)

On top of the round 12 list (d2042b3 job): (1) with 3baf926, in one tree, a `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 pip wheel .` built after a ROCm `CUMM_ROCM=1 CUMM_DISABLE_JIT=1` wheel (if that host has a ROCm SDK; else hand-place `build/lib.*/cumm/rocm_prebuilt.txt`) carries no `rocm_prebuilt.txt` and imports as a CUDA build (`CUMM_HIP_BUILD False`), and a clean CUDA wheel's name, 968-file list and `Requires-Dist` are unchanged from d2042b3; (2) b16a5f9 is a comment, so the CUDA kernel text, cubin `.text` and core_cc must be identical to the d2042b3 check's (a re-run of the d2042b3 compile at b16a5f9 suffices if the d2042b3 check passed).

### PR-body squash list (additions)

- 65a6d3c + 3baf926: the squashed message describes both deletions (source tree at setup start, wheel staging directory in the callback); 65a6d3c's title "Ignore" should read "Remove" (round 12 review item, still open).

### Questions for Jeff

None. Round 12's two questions (keep deletion over ignore; leave the CUDA `libcudacxx_include` analogue) were followed as recommended by both porter and reviewer and not overruled; this round did not reopen them.
## CUDA 12.8 compile check at d2042b3 (2026-12-09, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 12. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` d2042b33997a with 3404f92 (round 11's head) and with upstream d971d02a0b29 (`git merge-base origin/moat-port upstream/main` is still d971d02, upstream `HEAD` is still d971d02). Anything that needs an NVIDIA GPU to run is `cuda-not-validated`. No lock was taken and no state changed; nothing was pushed to the fork. The round-12 review (changes requested, 1014cdd4) landed while this ran, and linux-gfx942 has since taken the lock. Porter round 13 (fbbb9cec) moved `moat-port` to b16a5f9 while this section was being written; everything here describes d2042b3 only, and b16a5f9 needs its own CUDA check.

**Result: no CUDA regression; the known CUDA compile failure is fixed.** `test_half_to_int8_host_and_device` now compiles with nvcc (it failed at 3404f92 and upstream with the `numeric_convert.h:74` ambiguity), and its host part, built by nvcc and run on this CPU, matches numpy for the test's 32 values and for all 65536 f16 bit patterns under four rounding modes. The device half needs an NVIDIA GPU: `cuda-not-validated`. Everything else is unchanged at 3404f92 and d2042b3: generated GEMM and conv sources, nvcc command lines, compiler warnings, every cubin `.text` section, every kernel host object, all core_cc objects, every other test module's objects and cubins, the NVRTC results, and the CUDA wheel's name, file list (968) and `Requires-Dist`. nvcc's device pass of `numeric_convert.h` is byte-identical; its host pass gains exactly the 40 lines of the new specializations and helper. 65a6d3c changes the CUDA wheel only where a stale `cumm/rocm_prebuilt.txt` sits in the source tree: at 3404f92 that made the CUDA wheel refuse to build, at d2042b3 the marker is deleted and the wheel equals the clean one. The review's finding 1 (marker left in `build/lib`) also reaches a CUDA wheel; see below.

### Evidence

- **Setup:** everything is in `<job>/w-cumm` (`<job>` = this fleet job's directory, the same path length as the 3404f92 job's). Copied, not moved, from the 3404f92 job (`mi355-20261209-031532-nvcc11-cumm-prompt`) with `cp -a`: the scripts, the cccl v2.8.0 clone, and its logs (into `w-cumm/prev/logs`). The repository came over with `git clone --no-local`, remotes set to the fork and upstream, re-fetched (`origin/moat-port` = d2042b3), push URLs `DISABLED`. Three worktrees: `up` = d971d02, `pv` = 3404f92, `hd` = d2042b3; `prep_tree.sh` wrote `cumm/__version__.py` (untracked) in each. Nothing was imported or run from an earlier job's directory; it was only read for comparison (its logs, its 3404f92 generated tree and wheel list, and the 83faea2 job's `h2i8.cu`, copied in). Changed in the copies: the job paths in `env.sh` and the ninja wrapper; `kgen_compare.sh` compares against the 3404f92 job's tree; `rtct_compare.py`'s job regex gains this job. New scripts: `mk_h2i8_driver.py`, `h2i8_run.sh`, `h2i8_check.py`, `objdump_compare_tests.sh` and `cubin_compare_tests.py` (test-build variants that also normalize the `tests_<tree>` path and nvcc's path-hashed `_GLOBAL__N__<hash>_` anonymous-namespace prefix, in section names too), `stale_marker.sh`.
  - Toolchain: nvcc 12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV`, with only the ninja wrapper's directory before `$FLEET_VENV/bin` on PATH, then `/usr/local/cuda/bin`. pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2 pip-installed into that venv with `$FLEET_VENV/bin/python -m pip` (the venv had lark 0.12.0); pybind11 3.0.1, numpy 1.26.4, ninja 1.13.0 (wrapped to `-j$MAX_JOBS` = 128, the exported value), cmake 3.31.6, pytest 7.3.2.
  - Environment: `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm is not installed; each tree goes on `PYTHONPATH`.
- **`test_half_to_int8_host_and_device` under nvcc:**
  - pytest at each tree (`run_tests.sh <tree> test_tensorview_gpu.py::test_half_to_int8_host_and_device`): pv fails to build `TvInt8HostDeviceTest_half_to_int8.cu.o` with the same two errors as before (`numeric_convert.h:74:8: conversion from 'const tv::half_t' to 'signed char' is ambiguous`, round_to_nearest and round_toward_zero). hd builds the module (`tvtest_hd.cpython-311-x86_64-linux-gnu.so`, nvcc `--expt-relaxed-constexpr -std=c++17 -O3 -gencode=arch=compute_80,code=sm_80 -DTV_ENABLE_HARDWARE_ACC`) and then stops at `test_tensorview_gpu.py:438`, the first device tensor (`inp.cuda()`), with `cuda failed with error 35 CUDA driver version is insufficient` (no driver). Device result: `cuda-not-validated`.
  - Host driver (`h2i8_run.sh`): `mk_h2i8_driver.py` writes a TU with the test's includes (`tensorview/parallel/all.h`, `cuda/launch.h`, `gemm/math/numeric_convert.h`, via `tensorview.h`), the test's `_HD_INT8_KERNELS` text verbatim (parsed out of the tree's `test_tensorview_gpu.py`, so the `TV_HOST_DEVICE_INLINE half_to_int8` and the kernel are the test's own), and a `main()` that calls `tvtest::half_to_int8` on the host for floats read from a file, under a given `fesetround` mode. Built with nvcc and the test module's flags, so the converter is compiled by nvcc's host pass. up (with hd's test text, upstream has no such test) and pv: rc 1, the same 2 errors; hd: rc 0, one nvcc warning (`#177-D` the unused kernel, from the driver not launching it). With `-Xcompiler -Wall,-Wextra`, hd has one g++ warning more than pv: `half.h:328:42: 'f' is used uninitialized [-Wuninitialized]` in `half_t::convert`, upstream code that is now instantiated on the host (`unsigned f = 0;` is initialized; it is g++'s strict-aliasing diagnostic on `reinterpret_cast<float const &>(f)` at -O3; the values below are right). The test's own flags have no `-Wall`.
  - `h2i8_check.py` runs the hd driver and compares with the test's numpy reference (`clip(rint(half))`, `clip(trunc(half))`, NaN 0, infinities saturated): the test's 32 values and all 65536 f16 bit patterns, each under FE_TONEAREST, FE_UPWARD, FE_DOWNWARD and FE_TOWARDZERO: **0 mismatches** in all 8 runs. The 32 values give rint `[0, 0, 127, -128, 0, 0, 0, 2, 2, 4, 0, -2, -2, 1, -2, 0, -1, 126, 127, 127, 127, 127, 127, 127, -128, -128, -128, -128, -128, -128, 0, 0]`, trunc `[0, 0, 127, -128, 0, 0, 0, 1, 2, 3, 0, -1, -2, 1, -1, 0, 0, 126, 127, 127, 127, 127, 127, 127, -127, -128, -128, -128, -128, -128, 0, 0]`.
  - The 83faea2 check's standalone `h2i8.cu` (`nvcc -std=c++17 -arch=sm_80 --expt-relaxed-constexpr -DTV_ENABLE_HARDWARE_ACC`, with and without `-DHOST_CALL`): up and pv 2 errors each, hd compiles both ways; the host-call build prints `2 2` (2.5 -> rint 2, trunc 2).
- **Preprocessed CUDA output** (`preprocess_compare.sh`, `HEADERS` = `numeric_convert.h`, `gemm/dtypes/all.h`, `tensorview.h`, `core/all.h`): pv vs hd, the device pass (`.cpp1.ii`) of `numeric_convert.h` is identical (59884 lines, no `HostFloatToInt8Saturate`); the host pass (`.cpp4.ii`) gains exactly 40 lines, the `HostFloatToInt8Saturate` helper and the two `NumericConverter<int8_t, half_t, *>` specializations. The other three headers are identical in both passes. Against d971d02 additionally the 4 `float8.h` literal-operator lines, as before.
- **core_cc with nvcc** (`run_core.sh`): rc 0 at all three trees, one nvcc TU. pv vs hd: 116 command lines identical and equal to the 3404f92 job's, the 8 warning lines identical (and equal to the 3404f92 job's), all 54 objects identical (23 byte-identical, 31 by `objdump -d`). Import: (12, 8), arch [(8, 0)], `is_hip_build()` False; pv and hd logs differ only in the tree path.
- **Kernel generation and nvcc** (`run_kgen.sh`, fresh build directories, all six builds rc 0 with `BUILD OK`). GEMM sm_80: 253 steps, 243 nvcc. Conv sm_75 + sm_80: 78 steps, 67 nvcc. `ninja -t deps`: 242 of 252 GEMM and 36 of 72 conv objects include `numeric_convert.h`, so the change is in those TUs.
  - Kernel command lines and compiler warnings (GEMM 1, conv 67) identical at d971d02, 3404f92 and d2042b3, and equal to the 3404f92 job's lists.
  - Generated `src` byte-identical at all three trees and to the 3404f92 job's tree; `include` identical except the one `.gch` per build (not reproducible between builds, as in every earlier run). `build.ninja` identical pv vs hd after path normalization.
- **Device code** (`python -I cubin_compare.py`), pv vs hd and up vs hd: GEMM 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences, 0 raw `.nv.*` differences; conv 67 objects, 104 cubins, 60 `.text.*` sections, 0 differences, the same 4 raw `.nv.*` differences before normalization (the `__FILE__` assert string in 4 sm_75 cubins).
- **Kernel host objects** (`objdump_compare.sh`, pv vs hd): GEMM 251/251 (3 byte-, 248 `objdump -d`-identical), conv 71/71 (2 + 69). So nvcc's host pass instantiates the new specializations in none of them.
- **Test modules under CUDA** (`run_tests.sh <tree> test_tensorview_gpu.py test_conv.py test_gemm.py test_nvrtc_gemm.py test_cublaslt.py`, pv and hd):
  - Counts identical: `test_tensorview_gpu.py` 28 failed, `test_conv.py` 6 failed / 5 skipped, `test_gemm.py` 3 failed / 5 skipped, `test_nvrtc_gemm.py` 6 failed / 9 skipped, `test_cublaslt.py` 6 failed / 6 skipped. The only difference is the reason for `test_half_to_int8_host_and_device`: pv the compile error, hd error 35. At hd no log has a compiler error or `CalledProcessError`; every failure is error 35 or the bind's `get_compute_capability`/device query (no driver). Results: `cuda-not-validated`.
  - Built at hd: `conv_int8_f32`, `conv_int8_f16` (the int8 conv with the f16 epilogue), `conv_simt`, `gemm_simt`, `blaslt_test` (NEEDs `libcudart.so.12` and `libcublasLt.so.12`), `tvtest`, `tvtest_hd`.
  - Objects pv vs hd (`objdump_compare_tests.sh`): `test_conv` 47/47, `test_gemm` 49/49, `test_cublaslt` 3/3 identical; `test_tensorview_gpu` 5 identical of 5 common (4 only after normalizing the `_GLOBAL__N__<hash>_` prefix, which hashes the source path, `tests_pv` vs `tests_hd`); the sixth, `TvInt8HostDeviceTest_half_to_int8.cu.o`, exists only at hd. Cubins (`cubin_compare_tests.py`): `test_conv` 35 cubins / 14 `.text`, `test_gemm` 41 / 32, `test_tensorview_gpu` 5 / 22, 0 code or normalized-section differences.
- **NVRTC** (`run_nvrtc_pvhd.sh`, the 21 cases in four configurations): 0 differences pv vs hd in options, code, headers, error text, PTX, cubin sections and lowered names. Results as before: default, c++17 and cccl fail 21/21; c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases. The new code sits in the `!defined(__CUDACC_RTC__)` branch, which NVRTC never takes.
- **CUDA wheel** (`run_wheels.sh`, cccl v2.8.0, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`) at pv and hd: both `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`; `setup.py --name` `cumm-cu128` / `cumm`. File list 968 files, identical pv vs hd and to the 3404f92 job's; no `rocm_prebuilt.txt`, no `libcublasLt*`. METADATA `Name`, `Version`, `Requires*` identical (no `rocm[libraries]`); the whole METADATA differs only in the two README lines of d2042b3 (long description). Unpacked contents differ only in `numeric_convert.h` (equal to the tree's), METADATA, `RECORD`, and `core_cc.so`, whose `objdump -d`, `.data` and `.nv_fatbin` are identical and whose `.rodata` is identical after normalizing the tree path and nvcc's `tmpxft_<id>` name. NEEDs `libcudart.so.12`, `libnvrtc.so.12`, `libnvrtc-builtins.so.12.8`, no HIP library. Import check from the unpacked wheel identical pv vs hd.
- **Stale source-tree marker on CUDA** (`stale_marker.sh`, fresh worktrees `pm` = 3404f92 and `hm` = d2042b3, cccl copied in, `printf 'gfx942\n10.2\n' > cumm/rocm_prebuilt.txt`):
  - 3404f92: `CUMM_CUDA_VERSION=12.8 python setup.py --name` and the CUDA wheel both fail with `ValueError: CUMM_CUDA_VERSION is set, but this is a ROCm build` (the marker made `constants.py` take the ROCm prebuilt branch, `CUMM_HIP_BUILD` True); the marker stays.
  - d2042b3: `--name` gives `cumm-cu128` and deletes the marker; with the marker written again, the wheel builds (`cumm_cu128-0.8.2`, rc 0), the marker is gone from the tree, and the wheel's file list (968) is identical to the clean hd wheel's, with the same METADATA fields and no `rocm_prebuilt.txt`.
- **Review finding 1 on CUDA** (the marker left in setuptools' `build/lib`): in the `hm` tree after its wheel, `gfx942\n10.2\n` written to `build/lib.linux-x86_64-cpython-311/cumm/rocm_prebuilt.txt` by hand (standing in for a ROCm wheel built earlier in the same tree; no ROCm wheel was built here), then the same CUDA wheel command: rc 0, `cumm_cu128-0.8.2`, **969 files, the extra one `cumm/rocm_prebuilt.txt`** with that content. Imported from the unpacked wheel, `constants` gives `TENSORVIEW_IS_CUDA_PREBUILT` True, `TENSORVIEW_IS_ROCM_PREBUILT` True, `CUMM_HIP_BUILD` False, arch list `[]` (the CUDA prebuilt branch is checked first), and the import check reports CUDA (12, 8), `is_hip_build()` False. So on CUDA the stray marker does not make the package a HIP build, but it ships, and `cumm/__init__.py:53` then calls `_preload_pip_rocm_runtime()`, which preloads `amdhip64` and `hiprtc` whenever a `rocm_sdk` package is installed in that environment (none here, so not exercised). The reviewer's fix (unlink the marker in `package_dir` before the HIP branch) removes this case too; the next CUDA check should repeat this step.
- **Integrity:** `git status --porcelain --untracked-files=no` empty in `up`, `pv`, `hd`, `pm` and `hm`.

Not checked: anything running on an NVIDIA GPU (all results above are `cuda-not-validated` for running, including the device half of `test_half_to_int8_host_and_device`), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, CUDA 13, clang as nvcc's host compiler, a real ROCm wheel followed by a CUDA wheel in one tree (the `build/lib` marker was written by hand). The README change is text only; it reaches the CUDA wheel only as METADATA's long description.

## CUDA 12.8 compile check at b16a5f9 (2026-12-09, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 13. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` b16a5f98789f (round 13's head, still `head_sha` when this was written) with d2042b33997a (round 12's head, checked in the section above). Anything that needs an NVIDIA GPU to run is `cuda-not-validated`. No lock was taken and no state changed (linux-gfx942 holds the reviewing lock); nothing was pushed to the fork.

**Result: no CUDA regression.** b16a5f9's header change is a comment: nvcc's preprocessed output, generated GEMM and conv sources, nvcc command lines, compiler warnings, every cubin `.text` section, every kernel, core_cc and test-module object (code and `.rodata`/`.data`), the NVRTC results and the clean CUDA wheel (968 files) are identical at d2042b3 and b16a5f9. `test_half_to_int8_host_and_device` still compiles with nvcc, and its host converter still matches numpy for all 65536 f16 patterns; its device half is `cuda-not-validated`. 3baf926 fixes review finding 1 on CUDA: after a **real** ROCm wheel build (not hand-placed) in the same tree, the CUDA wheel at d2042b3 ships `cumm/rocm_prebuilt.txt` (969 files), and at b16a5f9 it does not, and equals the clean CUDA wheel (968 files, same METADATA, other files byte-identical, core_cc code identical).

### Evidence

- **Setup:** everything is in `<job>/w-cumm` (`<job>` = this fleet job's directory, the same path length as the d2042b3 job's). Copied, not moved, from the d2042b3 job (`mi355-20261209-100312-nvcc12-cumm-prompt`) with `cp -a`: the scripts, the cccl v2.8.0 clone, its logs (into `w-cumm/prev/logs`), its clean `hd` wheel file list and `h2i8.cu`. The repository came over with `git clone --no-local`, remotes reset to the fork and upstream, re-fetched (`origin/moat-port` = b16a5f9, `upstream/main` = d971d02), push URLs `DISABLED`. Worktrees `pv` = d2042b3, `hd` = b16a5f9 (`prep_tree.sh` wrote the untracked `cumm/__version__.py`). Nothing was imported or run from the earlier job's directory; its logs, generated tree and wheel list were only read for comparison. Changes in the copies: job paths in `env.sh`, the ninja wrapper, `kgen_compare.sh` (now compares against the d2042b3 job's `hd`) and `rtct_compare.py`'s job regex; `preprocess_compare.sh` takes `PAIRS`. New: `run_tests_pair.sh`, which runs `run_tests.sh` for both trees in the background and `wait`s on their PIDs (the d2042b3 job polled `pgrep -f "run_tests.sh pv"`, which matched its own shell's command line, so the loop never ended), `run_all.sh`, and `rocm_then_cuda.sh`.
  - Toolchain: nvcc 12.8.93, libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV` (`$FLEET_VENV/bin` first on PATH after the ninja wrapper's directory, then `/usr/local/cuda/bin`). pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2 pip-installed into that venv (it had lark 0.12.0); ninja 1.13.0 wrapped to `-j$MAX_JOBS` (128, the exported value). The venv's ROCm SDK is 10.1.0 (base links from the image), used only for the ROCm wheel below.
  - Environment: `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. cumm not installed; each tree on `PYTHONPATH`.
- **Preprocessed CUDA output** (`preprocess_compare.sh`, `numeric_convert.h`, `gemm/dtypes/all.h`, `tensorview.h`, `core/all.h`): after the script's normalization (line markers, blank lines), device pass `.cpp1.ii` and host pass `.cpp4.ii` identical for all four headers. Raw `numeric_convert.h`: device pass 96240 lines both, differing only in line markers; host pass 94118 vs 94120, differing only in line markers and two blank lines. Nothing in `numeric_convert.h` past the comment uses `__LINE__` or `__FILE__` (only `static_assert`s).
- **core_cc with nvcc** (`run_core.sh`): rc 0 both. 116 command lines identical pv vs hd and equal to the d2042b3 job's; 8 warning lines identical (same set as the d2042b3 job's, one line in a different order); 54 objects identical (23 byte-, 31 `objdump -d`-identical), `.rodata`+`.data` identical after path normalization. Import: (12, 8), arch [(8, 0)], `is_hip_build()` False, logs identical to each other and to the d2042b3 job's.
- **Kernel generation and nvcc** (`run_kgen.sh`, fresh build directories, 4 builds rc 0 with `BUILD OK`): GEMM sm_80 243 nvcc, conv sm_75+sm_80 67 nvcc. Command lines and warnings (GEMM 1, conv 67) identical pv vs hd. Against the d2042b3 job's `hd`: conv commands and warnings identical, GEMM warnings identical, GEMM commands identical except 5 extra lines here, a ccimport rebuild of core_cc's `CompileInfo` objects and link after the arch list changed from conv's to GEMM's (present at both pv and hd in this run; not kernel commands). Generated `src` byte-identical pv vs hd and to the d2042b3 job's; `build.ninja` identical after path normalization.
- **Device code** (`cubin_compare.py`, pv vs hd): GEMM 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences, 0 raw `.nv.*` differences; conv 67 objects, 104 cubins, 60 `.text.*`, 0 differences (the same 4 raw `.nv.*` differences before normalization, the tree path in the `__FILE__` assert string, as at d2042b3).
- **Kernel host objects** (pv vs hd): GEMM 251/251, conv 71/71 identical (`objdump_compare.sh`), and `.rodata`+`.data` identical for all 322.
- **Tests under CUDA** (`run_tests_pair.sh test_tensorview_gpu.py test_conv.py test_gemm.py test_nvrtc_gemm.py test_cublaslt.py`): counts identical pv vs hd and to the d2042b3 check's hd (28 failed; 6 failed / 5 skipped; 3 failed / 5 skipped; 6 failed / 9 skipped; 6 failed / 6 skipped). No compiler error or `CalledProcessError` in any log; every result line and `E` line identical after path normalization; every failure is error 35 (no driver) or the device query. `test_half_to_int8_host_and_device` builds `tvtest_hd` at both and stops at `test_tensorview_gpu.py:438` (`inp.cuda()`, error 35): `cuda-not-validated`. Objects: `test_conv` 47/47, `test_gemm` 49/49, `test_cublaslt` 3/3, `test_tensorview_gpu` 10/10 identical (5 of the latter, including `TvInt8HostDeviceTest_half_to_int8.cu.o`, only after normalizing nvcc's path-hashed `_GLOBAL__N__<hash>_`), `.rodata`+`.data` identical for all 109. Cubins (`cubin_compare_tests.py`): `test_conv` 35 / 14 `.text`, `test_gemm` 41 / 32, `test_tensorview_gpu` 6 / 23, 0 code or normalized-section differences.
- **h2i8 host driver** (`h2i8_run.sh`, `h2i8_check.py`): driver and the 83faea2 check's `h2i8.cu` (device and `-DHOST_CALL`) compile at pv and hd, rc 0; logs identical except the `-Wall,-Wextra` log, where the three `numeric_convert.h` strict-aliasing warnings move from lines 785/788 to 787/790 (the comment's two added lines); same 16 warning lines otherwise. Driver objects and executables `objdump -d`-identical after normalizing the anonymous-namespace name (which hashes the `drv_pv`/`drv_hd` file name). hd driver vs numpy: 0 mismatches for the test's 32 values and all 65536 f16 patterns under all four rounding modes; host-call `h2i8.cu` prints `2 2`.
- **NVRTC** (`run_nvrtc_pvhd.sh`, 21 cases in four configurations): 0 differences pv vs hd. Default, c++17 and cccl fail 21/21; c++17 plus cccl compiles the 9 conv cases and fails the 12 GEMM cases, as at d2042b3.
- **Clean CUDA wheel** (`run_wheels.sh`, cccl v2.8.0, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`): both `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`; `setup.py --name` `cumm-cu128` / `cumm`. File list 968, identical pv vs hd and to the d2042b3 job's hd list; no `rocm_prebuilt.txt`. METADATA identical (`Name: cumm-cu128`, no `rocm[libraries]`). Unpacked contents differ only in `numeric_convert.h` (equal to the tree's), `RECORD`, and `core_cc.so`, whose `objdump -d` is identical and whose `.data`, `.nv_fatbin` and `.rodata` are identical after normalizing the tree path and `tmpxft_<id>`. NEEDs `libcudart.so.12`, `libnvrtc.so.12`, `libnvrtc-builtins.so.12.8`.
- **ROCm wheel, then CUDA wheel, in one tree** (`rocm_then_cuda.sh`: fresh worktrees `mp` = d2042b3 and `mk` = b16a5f9, cccl copied in):
  - Step 1, `CUMM_ROCM=1 CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx950 pip wheel .` with the venv's pip ROCm SDK 10.1: rc 0 at both, `cumm_rocm101-0.8.2`, 253 files, marker in the wheel `gfx950\n10.1\n`, `Requires-Dist: rocm[libraries]==10.1.*`, core_cc NEEDs `libamdhip64.so.7` and `libhiprtc.so.7`; file list and METADATA identical mp vs mk (so 3baf926 leaves the ROCm wheel unchanged). Afterwards `build/lib.linux-x86_64-cpython-311/cumm/rocm_prebuilt.txt` = `gfx950\n10.1\n` in both trees; no source-tree marker.
  - Step 2, the CUDA wheel command above in the same tree: rc 0 at both, `cumm_cu128-0.8.2`, core_cc NEEDs `libcudart.so.12`/`libnvrtc.so.12` (rebuilt with nvcc, not the HIP object).
    - d2042b3: staged marker still there, **969 files, the extra one `cumm/rocm_prebuilt.txt`**; the list minus it equals the clean list. Imported from the unpacked wheel: `TENSORVIEW_IS_CUDA_PREBUILT` True, `TENSORVIEW_IS_ROCM_PREBUILT` True, `CUMM_HIP_BUILD` False; import check CUDA (12, 8), `is_hip_build()` False. This reproduces the round-12 review's finding 1 with a real ROCm build (the d2042b3 check hand-placed the marker).
    - b16a5f9: staged marker gone after the build, **968 files, no `rocm_prebuilt.txt`**, file list and METADATA identical to the clean hd wheel; every unpacked file other than `RECORD` and `core_cc.so` byte-identical to the clean wheel's, and `core_cc.so` `objdump -d`-identical with `.data`/`.nv_fatbin`/`.rodata` identical after normalization. Imported: `TENSORVIEW_IS_CUDA_PREBUILT` True, `TENSORVIEW_IS_ROCM_PREBUILT` False, `CUMM_HIP_BUILD` False, `CUMM_CPU_ONLY_BUILD` False; import check CUDA (12, 8), arch [(8, 0)], `is_hip_build()` False.
- **Integrity:** `git status --porcelain --untracked-files=no` empty in `pv`, `hd`, `mp` and `mk`.

Not checked: anything running on an NVIDIA GPU (`cuda-not-validated`, including the device half of `test_half_to_int8_host_and_device`), SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, CUDA 13, clang as nvcc's host compiler, a ROCm 10.2 marker (this venv's SDK is 10.1; the marker's content does not affect the unlink).

## Review 2026-12-09, round 13 (linux-gfx942, fleet job, headless): d2042b3..b16a5f9

Reviewer role, ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=3` as pinned, `ulimit -c 0`. Lock taken from `ported`. Fork cloned fresh at b16a5f9 (= `origin/moat-port`, push URL disabled, `protect-fork cumm` run), editable install `pip install --no-build-isolation --no-deps -e .`. Environment: the job's inherited ROCm 10.1 base links moved to job-local `venv-base-links-aside` and lark 0.12.0 / lark-stubs to `venv-aside`; then, with one `cp -a` from the mi300c-20261209-102143-port13-cumm-prompt job venv, `_rocm_sdk_{core,devel,libraries}`, `rocm_sdk*`, `rocm_bootstrap`, the `rocm`, `rocm_sdk_{core,devel,libraries}`, `rocm_sdk_device_gfx942` 10.2.0 dist-infos, pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, termcolor 3.4.0 (copied `__pycache__` removed; 15 ROCm console scripts re-shebanged into this venv). `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = this venv's `_rocm_sdk_devel`, `rocm-sdk test` OK (27 tests, 19.6 s). Plain pip/ninja with the exported `MAX_JOBS`. Reviewed with the pr-review skill; one independent child agent fact-checked every porter claim with its own clones and scripts (`agent_space/fc13/`). Review round 12's conclusions stand: the delta (2 files, +7/-3) is one `unlink` in `CopyHeaderCallback` and one comment.

**Verdict: review passed. No findings.** Both round 12 findings are fixed as asked.

### Checks run (evidence, not findings)

- **3baf926, placement** (reviewer and child): `setup.py:191` runs after the header copy and before `if CUMM_HIP_BUILD:`, so both branches pass through it, and the HIP branch writes the marker again right after (`setup.py:195`). `CopyHeaderCallback` is built only in the `CUMM_DISABLE_JIT=1` block. pccm passes `extdir` (`pccm/extension.py:64-103`) as `package_dir`: the wheel staging directory `build/lib.*` for a wheel, the source root for an in-place build. `rocm_prebuilt.txt` is not tracked, not in `MANIFEST.in`, and `build/` is ignored; its only reader is `cumm/constants.py:96-112`.
- **The deletion touches only build output** (reviewer, `agent_space/r13/run.sh`, fresh `git clone --no-local` per case, a `sitecustomize.py` on `PYTHONPATH` logging every `os.unlink` of a path containing "prebuilt", `git status --porcelain --ignored` and a file list before and after):
  - d2042b3: the only marker unlinks are setuptools' own of `build/bdist.linux-x86_64/wheel/cumm/rocm_prebuilt.txt`.
  - b16a5f9: in addition, `build/lib.linux-x86_64-cpython-311/cumm/rocm_prebuilt.txt`, once per wheel (absent on the first, present on the second). No other path. No tracked file changes in either tree; at b16a5f9 no `rocm_prebuilt.txt` remains anywhere in the tree after the second wheel (d2042b3 leaves the one in `build/lib.*`).
  - In-place `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 python setup.py build_ext --inplace` at b16a5f9 with a hand-written stale `gfx90a`/`10.1` marker (`agent_space/r13/inplace`): `setup.py:46` deletes it, the new unlink at `setup.py:191` targets the same `<src>/cumm/rocm_prebuilt.txt` (already gone), then the HIP branch writes `gfx942\n10.2\n`. (The build empties the tracked `cumm/core_cc/__init__.pyi`; that is pccm's stub copy, the same with or without this change.)
- **Reproduction** (reviewer, same script; child independently in `agent_space/fc13/aa`, `bb`, `cc`, same results):

| step | d2042b3 | b16a5f9 |
|---|---|---|
| 1. `CUMM_DISABLE_JIT=1 CUMM_HIP_ARCH_LIST=gfx942 pip wheel . --no-build-isolation --no-deps` | `cumm_rocm102-0.8.2`, 253 files, marker `gfx942\n10.2\n`, `Requires-Dist: rocm[libraries]==10.2.*` | same: identical file list, marker identical (md5 79600d7f...), same `Requires-Dist` |
| 2. same tree, `CUMM_ROCM=0 CUMM_DISABLE_JIT=1 pip wheel .` | `cumm-0.8.2`, 253 files including `cumm/rocm_prebuilt.txt` = `gfx942\n10.2\n` | `cumm-0.8.2`, 252 files, no marker (the only file-list difference); child: identical name list to a clean-tree `CUMM_ROCM=0 CUMM_DISABLE_JIT=1` wheel |
| 3. `pip install --no-deps --target tgt` of wheel 2, `CUMM_ROCM=0 python -I`, `cumm.constants.__file__` in `tgt` | `TENSORVIEW_IS_ROCM_PREBUILT True`, `CUMM_HIP_BUILD True`, `CUMM_CPU_ONLY_BUILD False` | `False`, `False`, `True` |

- **b16a5f9** (reviewer): `diff -r` of `include/` between `git archive` trees of d2042b3 and b16a5f9 shows only the comment at `numeric_convert.h:396-400`. `hipcc -x hip --offload-arch=gfx942 -E -P -DTV_CUDA -Iinclude -Iinclude/tensorview/hip/shim` of a TU including only `numeric_convert.h` (`agent_space/r13/pp`, equal-length tree paths): `--cuda-host-only` 62570 lines and `--cuda-device-only` 62609 lines, both **byte-identical** (`cmp`); `HostFloatToInt8Saturate` occurs 3 times in the host output, 0 in the device output. The child repeated this (`agent_space/fc13/pp.sh`, 2526636 / 2535467 bytes, identical). The comment matches the facts the round 12 review established: `output_op/linear.py` epilogue members are `pccm.cuda.member_function(device=True)` with pccm's default `host=False` (`pccm/targets/cuda.py:72-73`); the converter test's helper (`test/test_tensorview_gpu.py:368`) is `TV_HOST_DEVICE_INLINE` and runs in a host loop. The CUDA side of the comment is backed by the "CUDA 12.8 compile check at d2042b3" section (no kernel host object instantiates the specializations).
- **CUDA side of this delta**: the "CUDA 12.8 compile check at b16a5f9" section above (landed during this review) reports no CUDA regression, nvcc output identical to d2042b3, and the CUDA wheel after a real ROCm wheel in the same tree free of the marker at b16a5f9. Read, not repeated here.
- **Full suite on gfx942** (editable install at b16a5f9, `rm -rf cumm/build test/build cumm/core_cc*.so`, all `__pycache__` removed, new empty `AMD_COMGR_CACHE_DIR`, wrapped in `utils/timeit.sh cumm test`): `CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py` -> **71 passed, 6 skipped** (AmdWmma x6: `test_conv.py:383`, `test_gemm.py:266`, `test_nvrtc_gemm.py:137` x4), 168.9 s, 82 comgr cache entries; `test_half_to_int8_host_and_device`, `test_int8_inference_conv[f32]` and `[f16]` passed; core_cc NEEDs `libamdhip64.so.7` from this venv's 10.2 SDK. `git -C projects/cumm/src status --porcelain --untracked-files=no` empty.
  - Incident, not a port result: the first suite run segfaulted at `test_nvrtc_gemm[trans2-f16,...]` (`agent_space/r13/suite-collided.log`, 18:40:42 UTC). The fact-check agent's first import check had a path bug, fell through to the venv's editable install of `projects/cumm/src`, and with `CUMM_ROCM=0` JIT-rebuilt a CPU-only `core_cc.so` over the loaded one at 18:40:38. The tree was cleaned as above and the suite rerun alone; the counts above are from that rerun.
- **Commits**: titles 66 and 64 characters, `[ROCm]` on both (the added lines name ROCm and HIP); AI disclosure, no trailers, ASCII; `jargon.py --port cumm` clean, `prose.py` clean on both messages, `audit-commits cumm` OK. Every measured statement in both messages was reproduced (wheel 1 unchanged, 253 files, marker, `Requires-Dist`; wheel 2 marker before, none after, same list as a clean-tree non-ROCm wheel; "True True" before, "False False" after with `CUMM_ROCM=0`; preprocessed output byte-identical; 71 passed, 6 skipped).

### PR-body squash list (additions)

- 3baf926's body says the callback "already removes the stale lib, include and libcudacxx directories"; it also removes `nvrtc_include` (`setup.py:179-180`). Incomplete, not false; the squashed message for 65a6d3c + 3baf926 can list all four or say "the stale directories".

### Outside this delta (observation, not a finding)

- `test/test_tensorview_gpu.py:366-367` (from 2bfa685, reviewed in earlier rounds): the comment over the test's `half_to_int8` helper says it is "called from host and device code, as an int8 epilogue with an f16 compute type is". The epilogue is device-only (b16a5f9's header comment now says so), so the "as ... is" comparison is the same overstatement round 12 finding 2 fixed in the header. Test-only comment, no codegen effect. Raised as a question for Jeff below rather than as a finding, because it is outside the reviewed delta.

### Carry-forward (not recorded)

`binary-equiv --host-checked` from the 3404f92 validations still holds for linux-gfx90a, linux-gfx950, linux-gfx1100 and linux-gfx1201. Delta 3404f92..b16a5f9: round 12's three commits (the round 12 review agreed: HIP-side only a host helper rename, preprocessed HIP host and device output identical modulo the rename, 107/107 gfx942 kernels identical, clean wheel identical, README docs) plus this round's build-time `setup.py` change, which only touches the staged-marker flow and leaves a clean ROCm wheel identical, and a comment, whose preprocessed HIP output is byte-identical. Nothing is arch-dependent. For linux-gfx942, the same carry-forward holds, and this review's own run at b16a5f9 (71 passed, 6 skipped) is direct evidence on that head. linux-gfx1250 stays blocked by Jeff's ruling (rocm-libraries#17176).

### Questions for Jeff

1. `test/test_tensorview_gpu.py:366-367` comment ("called from host and device code, as an int8 epilogue with an f16 compute type is") repeats the overstatement fixed in the header. Fix it? Recommendation: fold a one-line wording fix ("called from host and device code") into any later code round, and do not open a round just for it; it is a comment inside a test's kernel string with no effect on code.

## Records 2026-12-09: validations carried forward to b16a5f9

After Review 2026-12-09 round 13 passed at b16a5f9 and the CUDA 12.8 check at b16a5f9 found no regression, `carry-forward --host-checked ... binary-equiv` from the 3404f92 validations for linux-gfx942, gfx90a, gfx950, gfx1100 and gfx1201 (both round 12 and round 13 reviewers agreed; 107/107 kernels identical, HIP preprocessed output identical apart from a rename, setup.py change only affects builds over a stale marker). linux-gfx1250 stays blocked (rocm-libraries#17176). Open for the next code round, if any: the `test/test_tensorview_gpu.py:366-367` comment overstates the int8 epilogue as host-and-device (review 13 question 1).

## Records 2026-12-09: 64 KiB filter cost ruled (Jeff Daily)

Jeff ruled option (a): keep the exact 64 KiB shared-memory filter as is and accept its cost (about 1.8-3.5 s per `import spconv` on ROCm builds; CUDA pays nothing). No prefilter, no compile-time-only check.

## Records 2026-12-09: two minor open items settled at the reviewers' recommendation

Taken at the recommendation both porter and reviewer gave, with no trade-off for Jeff to weigh (he may reopen either): (1) pip-SDK detection keeps the directory-name test (`_rocm_sdk_devel`, rocm_sdk's own formula) rather than comparing with `rocm_sdk path --root`, which would lose isolated builds and another environment's pip SDK; (2) the 64x64x96 tile stays accepted for the one layout whose load is complete (A transposed, B row-major; 308/308 correct in review 11).

## Records 2026-12-10: round 14 reopened (spconv quantization import defect)

Reopened by Jeff Daily's order with `set-state cumm linux-gfx942 reviewing` then `changes-requested` (records only, no review held). Cause: spconv's owed-surface run at 527d875 (`port/spconv` notes, "Owed surface at 527d875 (2026-12-10, linux-gfx942)") found that `import spconv.pytorch.quantization` fails on ROCm because 62a777d's `GemmAlgoParams.skipped()` builds every kernel on HIP to measure its shared memory, and spconv's unmodified `LinearPerChannelWeight` lists NVIDIA Turing int8 tensor-op descriptors whose `access_per_vector=0` member asserts in the Turing iterator (`cumm/conv/algospec/turing.py:132`). Upstream's `skipped()` returns False without building, so CUDA is unaffected. Porter round 14 fixes it.

## Porter round 14 -- 2026-12-10, linux-gfx942 (fleet job, headless): spconv quantization import defect

Ordered by Jeff Daily. Host MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=3` as pinned, `ulimit -c 0`. Stage `changes-requested` -> `porting` (lock taken by this job) -> `ported`. Fork `moat-port` b16a5f9 -> **088db6d**, one commit on top (no amend, rebase or force), plain push; `advance-head cumm 088db6d...` run. b16a5f9..088db6d: 2 files, +34.

Environment: job venv (`$FLEET_VENV`, Python 3.11.17). The inherited ROCm 10.1 base links (`zz-base-links.pth`) and lark 0.12.0 / lark-stubs moved to job-local `moved-aside/`; then from `https://stable.repo.amd.com/rocm/whl-next/` (PyPI extra): `rocm[libraries,devel]==10.2.*`, `rocm-sdk-device-gfx942` 10.2.0, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, triton 3.9.0, pccm 0.4.16, ccimport 0.4.4 (lark 1.3.1, fire 0.7.1, portalocker 4.4.2). `rocm-sdk version` 10.2.0, `rocm-sdk path --root` = this venv's `_rocm_sdk_devel`. torch's GPU code objects are a separate package: without `amd-torch-device-gfx942` (and `amd-torchvision-device-gfx942`), both 2.15.0/0.29.2+rocm10.2.0 `--no-deps`, the first MNIST run failed in torch's own `to_sparse` with `hipErrorInvalidKernelFile` (environment, not the port). Fork cloned fresh into `projects/cumm/src` (`protect-fork` run); spconv AMD-Ecosystem `moat-port` **527d875** cloned into `<job>/spconv` (push URL `DISABLED`, no file changed). Both editable (`python -m pip install --no-build-isolation --no-deps -e .`), `CUMM_ROCM=1 CUMM_HIP_ARCH_LIST=gfx942`, `CXX`/`ROCM_PATH`/`PYTHONPATH` unset, job-local `AMD_COMGR_CACHE_DIR`, plain ninja (`MAX_JOBS` 96 exported).

### Commit

| sha | title |
|---|---|
| 088db6d | [ROCm] Skip NVIDIA tensor-op params on HIP without building them |

`cumm/gemm/main.py`: module constant `_HIP_GEMM_ALGOS = (Simt, SimtDP4A, SimtDP2A, AmdMfma, AmdWmma)` (the families a HIP build generates, the same set `get_available_algo_str_from_gfx` offers); in `GemmAlgoParams.skipped()`, inside the existing `if CUMM_HIP_BUILD:` and before the 64 KiB measurement, `if self.algo not in _HIP_GEMM_ALGOS: return True`. An allow-list, so Volta, Turing, Ampere and any later non-AMD tensor-op family are skipped on HIP without `kernel_smem_size()` building them; SIMT and AMD kernels keep the exact measurement (Jeff's ruling). `ConvAlgoParams.skipped()` reaches it through `super()` after its own int8-backward rule, unchanged. Those kernels have no HIP form: their warp MMA is NVIDIA PTX (`mma.sync`, `ldmatrix`, `cumm/gemm/arch/tensorop.py:69,409`).

`test/test_conv.py::test_hip_skips_nvidia_tensor_op` (HIP only, pure Python): spconv's two `LinearPerChannelWeight` descriptors (Turing `TensorOp((16, 8, 16))`, `s8,s8,s8,s32,f32`, `is_nvrtc`, `int8_inference`, `access_per_vector` 0 then 1) through conv `gen_gemm_params` give `[]`, and directly built Volta (8,8,4), Turing (16,8,8) and Ampere (16,8,16) f16 `ConvAlgoParams` with `access_per_vector=0` report `skipped()`. With the `cumm/gemm/main.py` change stashed: fails at `cumm/conv/algospec/turing.py:132` `assert self.access_per_vector != 0` (the spconv failure); with it: passes.

### Evidence (gfx942)

- **The defect, at b16a5f9:** `python -c "import spconv.pytorch.quantization"` -> `AssertionError` at `turing.py:132` via `turing.py:258`, as spconv's owed-surface run recorded. **At 088db6d: imports.**
- **Kept kernels, before vs after** (`agent_space/r14/trace_skipped.py`, `compare.py`): wraps `GemmAlgoParams.skipped` and `ConvAlgoParams.skipped`, records every outer call's verdict keyed by kernel name, and every list's kept kernel names, while it runs: cumm's module lists (`cumm.gemm.main`, `cumm.conv.main`), `import spconv.core`, `import spconv.pytorch.quantization` (and `LinearPerChannelWeight.CUMM_CONV_PARAMS`), the cumm test list builders (`test_gemm._simt_params`, `_matrix_params(AmdMfma|AmdWmma)`, `test_conv.simt_conv_params`, `matrix_conv_params(AmdMfma|AmdWmma)`, `_rtc_sparse_fwd_params`), and the pure-Python filter tests (`test_hip_smem_limit` x2, `test_amd_tile_refused` x4; 6 passed both times). 1369 outer calls in both runs.
  - **Every list of a HIP family is identical by name** (17 lists): spconv `ALL_NATIVE_PARAMS` 75 (Simt 45, AmdMfma 12, AmdWmma 18), `ALL_IMPGEMM_PARAMS` 284 (Simt 100, SimtDP4A 48, AmdMfma 64, AmdWmma 72), `BUILD_NATIVE_PARAMS` 75, `BUILD_IMPGEMM_PARAMS` 284, `SHUFFLE_SIMT_PARAMS` 45, `SHUFFLE_AMD_PARAMS` 30, `IMPLGEMM_SIMT_PARAMS` 100, `IMPLGEMM_AMD_PARAMS` 136, `IMPLGEMM_SIMT_INT8_PARAMS` 48; cumm `SHUFFLE_SIMT_PARAMS` 108; tests: `_simt_params` 32, `_matrix_params` 40 / 43, `simt_conv_params` 12, `matrix_conv_params` 11 / 13, `_rtc_sparse_fwd_params` 2. All 504 distinct HIP-family call keys have identical verdicts.
  - **Changed: only NVIDIA-family lists, now empty on HIP** (were smem-measured and kept): cumm `SHUFFLE_TURING_PARAMS` 68 -> 0, `SHUFFLE_VOLTA_PARAMS` 36 -> 0; spconv `SHUFFLE_TURING_PARAMS` 24 -> 0, `SHUFFLE_VOLTA_PARAMS` 15 -> 0, `IMPLGEMM_TURING_PARAMS` 210 -> 0, `IMPLGEMM_VOLTA_PARAMS` 38 -> 0, `IMPLGEMM_AMPERE_PARAMS` 276 -> 0. None of these is built on HIP: spconv's HIP branch (`spconv/core.py:1342-1443`) builds and offers only SIMT + AMD, and no cumm test uses them. `LinearPerChannelWeight.CUMM_CONV_PARAMS`: before, the import raised; after, `[]` on HIP (both descriptors skipped).
- **Import cost:** `python -c "import spconv.core"` 9.43 / 9.42 / 9.40 s at 088db6d vs 10.56 / 10.14 / 10.10 s at b16a5f9 (the NVIDIA kernels are no longer built at import).
- **CUDA path never reaches the change** (`agent_space/r14/cuda_path.py`, this host, no CUDA toolkit): `cumm.constants.CUMM_HIP_BUILD` forced False before importing `cumm.gemm.main`/`cumm.conv.main`, `_HIP_GEMM_ALGOS` replaced by an object whose `__contains__` raises, `kernel_smem_size` counted, `spconv` package stubbed so only `spconv/core.py` runs (its `spconv.constants.CUMM_HIP_BUILD` False -> CUDA lists). Result: spconv CUDA branch `ALL_NATIVE` 84, `ALL_IMPGEMM` 644 (Ampere, Simt, Turing, Volta), 730 `skipped()` calls, **0 `kernel_smem_size` calls, family check reached 0 times**; `LinearPerChannelWeight`'s descriptors give 2 params (both `kForward`, `access_per_vector` 1 and 0), as upstream. Source: the new check is inside `if CUMM_HIP_BUILD:`; the module constant only names enum members the CUDA build also defines. (A first attempt that imported the real `spconv` package with the flag forced started a CUDA JIT build of spconv's extension, `ninja` rc 127; the next HIP import rebuilt 159 steps and works; nothing tracked changed.) Real nvcc evidence belongs to the mi355 check below.
- **cumm full suite at 088db6d** (`cumm/build`, `test/build`, `cumm/core_cc*.so`, every `__pycache__` removed, new empty `AMD_COMGR_CACHE_DIR`), wrapped in `utils/timeit.sh cumm test` (`MOAT_PYTHON=$FLEET_VENV/bin/python`):

      CUMM_HIP_ARCH_LIST=gfx942 timeout 5400 python -m pytest -v -rs -p no:cacheprovider test/test_conv.py test/test_gemm.py test/test_tensorview_gpu.py test/test_tensors.py test/test_nvrtc_gemm.py test/test_nvrtc_inliner.py test/cutest_nvrtc_std.py test/test_cublaslt.py
      72 passed, 6 skipped, 2 warnings in 178.40s

  The 71 of rounds 11-13 plus the new test. Skips: AmdWmma x6 (`test_conv.py:383`, `test_gemm.py:266`, `test_nvrtc_gemm.py:137` x4). `test_hip_smem_limit` x2, `test_int8_inference_conv[f32]`/`[f16]`, `test_half_to_int8_host_and_device` passed. 82 comgr cache entries. Integrity: `git -C projects/cumm/src status --porcelain --untracked-files=no` empty at 088db6d.
- Checks: `jargon.py --port cumm` clean (needed a local `main` branch at `origin/main` in the fresh clone), `prose.py` clean on the message, `audit-commits cumm` OK; title 64 characters, `[ROCm]`, AI disclosure, no trailer.

### spconv MNIST quantization examples (spconv 527d875, cumm 088db6d)

Run as `docs/INT8_GUIDE.md` points to them, upstream defaults (`--epochs` default 1 in both, batch 64, Adadelta, `--sparse` default True), from `<job>/w/run/mnist` (MNIST downloaded by torchvision into `../data`), `TMPDIR=/tmp/c14t`:

    timeout 3600 python -u <spconv>/example/mnist/mnist_qat.py     # rc 1, 44 s
    timeout 3600 python -u <spconv>/example/mnist/mnist_ptq.py     # rc 1, 32 s

The import now succeeds; FP32 sparse training and test run on the GPU: **QAT 98.04% (9804/10000), PTQ 98.23% (9823/10000)** after the one default epoch. **No int8 kernel ran.** Three blockers follow, in order; none is in cumm's port:

1. **torch 2.15's FX lowering refuses spconv's fused conv-add-ReLU.** Both stop in `qfx.convert_fx` -> `_lower_static_weighted_ref_module` (`torch/ao/quantization/fx/_lower_to_native_backend.py:758`) "Expected reference node to have exactly 1 arg", at `net.1.conv2_bn.conv`, a `SpconvAddReLUNd` with args `(dequantize_2, dequantize_1)` (found with `agent_space/r14/which_node.py`). spconv's `prepare_spconv_torch_inference` (`spconv/pytorch/quantization/backend_cfg.py:589-649`, upstream code) registers that two-input module in torch's single-input `STATIC_LOWER_FUSED_MODULE_MAP`; torch now has a separate `STATIC_LOWER_FUSED_MODULE_TWO_INPUTS_MAP` and checks the arg count on the single-input path. Pure graph rewriting before any kernel: device- and vendor-independent by reading, so CUDA with this torch should fail the same way (not run on NVIDIA). `--no-cuda` cannot show it on the CPU: the model's implicit GEMM is GPU-only ("implicit gemm only support cuda").
2. Diagnostic only, in memory (`agent_space/r14/relaxed_lower.py`: a copy of that torch function without the one-arg check, as a torch whose single-input path rerouted only `args[0]`): next, `tv.measure_and_print(f"...", get_current_stream(), enable=False)` (`spconv/pytorch/quantization/intrinsic/quantized/conv_relu.py:45`) -> `TypeError: measure_and_print() takes from 0 to 1 positional arguments`. cumm's `measure_and_print(name, *, stream, ...)` is upstream's signature (the port does not touch `cumm/tensorview/__init__.py`), so this is an upstream spconv-cumm API mismatch, CUDA included.
3. With a positional-stream shim added to the same diagnostic: **`ConvTunerSimple_tune_and_cache.cc(104)` "can't find suitable algorithm for 0"** (forward) in `ops.implicit_gemm`, the first int8 layer (`SubMConvBNReLU(1, 32, 3)`, C=1). spconv's HIP int8 list is `IMPLGEMM_SIMT_INT8_PARAMS` (SimtDP4A, `access_per_vector=1`, 48 kernels), which needs aligned channels; on CUDA an unaligned C=1 int8 layer is served by upstream's Turing int8 descriptors with `access_per_vector=0` (`spconv/core.py:850-864`), which have no HIP form. A spconv port gap, not cumm's. QAT reaches the same failure under the same diagnostic (QAT's training epoch ran, 98.37%).

Not measured: int8 accuracy and which int8 kernels run on ROCm (none were reached). Also for spconv: `LinearPerChannelWeight.CUMM_CONV_PARAMS` is Turing-only, so on HIP it is now `[]`; a quantized model with an `nn.Linear` (lowered to it by `prepare_spconv_torch_inference(True)`) would have no kernel on ROCm. The MNIST model does not use one (its `fc1`/`fc2` are commented out).

### What the review must check

- Only b16a5f9..088db6d (1 commit, 2 files, +34).
- That `_HIP_GEMM_ALGOS` names exactly the families HIP generates (compare `get_available_algo_str_from_gfx` and the families `cumm/gemm/algospec` and `cumm/conv/algospec` map for HIP), that the check sits inside `if CUMM_HIP_BUILD:` after the int8 rule and before `kernel_smem_size()`, and that conv reaches it through `super()`.
- The before/after comparison: every SIMT and AMD list identical by name, only the NVIDIA lists empty on HIP, and that nothing on HIP builds or offers those lists (spconv `core.py` HIP branch; cumm's `GemmMainUnitTest()`/`ConvMainUnitTest()` defaults, whose Volta/Turing lists are now empty on HIP: they are used only by upstream's dev scripts `main_real*.py`/`main_simu.py`/`main_profile.py`).
- The test: fails on b16a5f9 with the spconv assertion, passes on 088db6d, skips on CUDA.
- The message: describes the defect, the change and the unchanged lists; Test Plan commands literal.
- Expected carry-forward: Python-only kernel-list selection; the kernels kept and built for every HIP family are unchanged, so every platform's compiled kernels are unchanged (`source-class` or `binary-equiv` from the b16a5f9 validations is the reviewer's call; gfx942 ran the full suite here). gfx1250 stays blocked by Jeff's ruling (rocm-libraries#17176).

### What the CUDA nvcc check must cover (mi355 host)

On a CUDA 12.8 build at 088db6d, compile only: (1) generated GEMM/conv kernel text, nvcc command lines and cubin `.text` identical to the b16a5f9 check (the delta is Python under `if CUMM_HIP_BUILD:` and a test); (2) `skipped()` verdicts and `smem_size` for every `gen_*params` list of `cumm/gemm/main.py` and `cumm/conv/main.py` (the round-10 `gen_lists.py`) identical to b16a5f9 and d971d02, with `_HIP_GEMM_ALGOS` never consulted (a raising stand-in, as `agent_space/r14/cuda_path.py` does here); (3) `test_hip_skips_nvidia_tensor_op` skips without building anything; (4) with spconv 527d875 on that CUDA build, `import spconv.pytorch.quantization` works and `LinearPerChannelWeight.CUMM_CONV_PARAMS` holds the 2 Turing descriptors.

### PR-body squash list (additions)

- 62a777d + 088db6d: the squashed shared-memory message says that on HIP only SIMT and AMD kernels are measured and NVIDIA tensor-op parameter sets are skipped without being built.

### Questions for Jeff

1. `example:mnist-quant` (spconv's owed surface) is still blocked, now past cumm, by two upstream incompatibilities (torch 2.x FX lowering of spconv's fused conv-add-ReLU; spconv's positional `stream` to cumm's keyword-only `measure_and_print`) and one spconv port gap (no HIP int8 conv kernel for unaligned channels such as the C=1 first layer). How should it proceed? Recommendation: before anything is release-noted or scoped out, run upstream spconv's `mnist_ptq.py` with this torch on an NVIDIA fleet host (H100, CUDA build) to confirm blockers 1 and 2 fail there too (the NVIDIA-parity rule); then a spconv porter round for the ROCm side, either an unaligned int8 path on HIP for small C or a recorded limit, with `LinearPerChannelWeight`'s empty HIP list in the same round.

## CUDA 12.8 compile check at 088db6d (2026-12-10, linux-gfx950)

Requested by Jeff Daily as the CUDA no-regression check for porter round 14. Compile only, on the MI355 fleet host (no NVIDIA GPU or driver), with real nvcc and NVRTC from CUDA 12.8. It compares fork `moat-port` 088db6d83960 (round 14's head, `head_sha`) with b16a5f98789f (round 13's head, checked in "CUDA 12.8 compile check at b16a5f9"), and for the kernel lists also with upstream d971d02a0b29 (`git merge-base origin/moat-port upstream/main`, still upstream `HEAD`). spconv is AMD-Ecosystem `moat-port` 527d875a8421, unmodified. Anything that needs an NVIDIA GPU to run is `cuda-not-validated`. No lock was taken and no state changed (linux-gfx942 holds the reviewing lock); nothing was pushed to the fork or to spconv.

**Result: no CUDA regression.** On CUDA the round touches no generated code. Generated GEMM and conv sources, nvcc command lines, compiler warnings, every cubin `.text` section, every kernel, core_cc and test-module host object (code and `.rodata`/`.data`), and the clean CUDA wheel (968 files) are identical at b16a5f9 and 088db6d. The only wheel file that differs is `cumm/gemm/main.py`, which equals the tree's. Every CUDA kernel list (cumm's module lists and generator sweep, and spconv 527d875's lists including `LinearPerChannelWeight.CUMM_CONV_PARAMS`) is identical by name, `skipped()` verdict and `smem_size` at d971d02, b16a5f9 and 088db6d. A raising stand-in for `_HIP_GEMM_ALGOS` was consulted 0 times and `kernel_smem_size()` was called 0 times. spconv 527d875's CUDA extension builds identically against both cumm heads, and `import spconv.pytorch.quantization` works on the CUDA build with `LinearPerChannelWeight`'s 2 Turing descriptors. `test_hip_skips_nvidia_tensor_op` is skipped under CUDA ("HIP build only") and builds nothing. Running any of it on an NVIDIA GPU: `cuda-not-validated`.

### Evidence

- **Setup:** everything is in `<job>/w-cumm`, where `<job>` is this fleet job's directory (same path length as the b16a5f9 job's, `mi355-20261209-103551-nvcc13-cumm-prompt`). Copied, not moved, from that job with `cp -a`: the scripts, the cccl v2.8.0 clone, its logs (into `w-cumm/prev/logs`), its clean `hd` wheel file list and `h2i8.cu`. The repository came over with `git clone --no-local`, remotes reset to the fork and upstream, re-fetched (`origin/moat-port` = 088db6d, `upstream/main` = d971d02), push URLs `DISABLED`. Worktrees: `up` = d971d02, `pv` = b16a5f9, `hd` = 088db6d (`prep_tree.sh` wrote the untracked `cumm/__version__.py`). spconv was cloned fresh from AMD-Ecosystem (push URL `DISABLED`) at 527d875, with worktrees `sp-pv` and `sp-hd` (untracked `spconv/__version__.py` written as setup.py would). Nothing was imported or run from the earlier job's directory. Its logs, generated tree and wheel list were only read for comparison. Changes in the copies: job paths in `env.sh`, the ninja wrapper, `kgen_compare.sh` (now compares against the b16a5f9 job's `hd`) and `rtct_compare.py`'s job regex. New scripts:
  - `data_compare.py`: `.rodata*`/`.data*` of every object, with the tree name and nvcc's path-hashed `_INTERNAL_<hash>_`/`_GLOBAL__N__<hash>_` normalized.
  - `lists_r14.py`: the kernel lists, described below.
  - `spconv_cuda.sh` and `spconv_quant_import.py`: spconv JIT build and import.
  - `spconv_compare.sh`, `objdump_compare_sp.sh` and `cubin_compare_sp.py`: path variants of the existing compare scripts.
- **Toolchain:** nvcc 12.8.93, libnvrtc 12.8.93, g++ 13.3.0, Python 3.11.17 from `$FLEET_VENV`. PATH order is the ninja wrapper's directory, then `$FLEET_VENV/bin`, then `/usr/local/cuda/bin`. Installed with `$FLEET_VENV/bin/python -m pip`: pccm 0.4.16, ccimport 0.4.4, fire 0.7.1, lark 1.3.1, portalocker 4.4.2, and for the spconv import only, torch 2.9.1+cpu from the PyTorch CPU index. ninja 1.13.0 is wrapped to `-j$MAX_JOBS` (64, the exported value). Environment: `ulimit -c 0`, `CUMM_CUDA_ARCH_LIST=8.0` (conv 7.5;8.0), and `CUMM_ROCM`, `ROCM_PATH`, `HIP_PATH`, `CXX`, `CUMM_CUDA_VERSION` unset. Neither cumm nor spconv is installed; each tree is on `PYTHONPATH`.
- **The delta:** b16a5f9..088db6d is 2 files, +34. `cumm/gemm/main.py` gains the module tuple `_HIP_GEMM_ALGOS`, made only of enum members the CUDA build also defines, and a check inside the existing `if CUMM_HIP_BUILD:` of `GemmAlgoParams.skipped()`. `test/test_conv.py` gains `test_hip_skips_nvidia_tensor_op`.
- **core_cc with nvcc** (`run_core.sh`): rc 0 at both. 116 command lines are identical pv vs hd and equal to the b16a5f9 job's after job-name normalization. The 8 warning lines are identical as a set, pv vs hd and to the b16a5f9 job's (order follows ninja's scheduling). 54 objects are identical (23 byte-identical, 31 `objdump -d`-identical), and `.rodata`+`.data` are identical for all 54. Import log: (12, 8), arch [(8, 0)], `is_hip_build()` False, identical pv vs hd and to the b16a5f9 job's.
- **Kernel generation and nvcc** (`run_kgen.sh`, fresh build directories, 4 builds rc 0, each with `BUILD OK`): GEMM sm_80 has 258 steps with 243 nvcc, conv sm_75+sm_80 has 78 steps with 67 nvcc. Command lines and warnings (GEMM 1, conv 67) are identical pv vs hd and to the b16a5f9 job's `hd`. Generated `src` is byte-identical pv vs hd and to the b16a5f9 job's (GEMM 9126 files / 1016103 lines, conv 1395 / 251998). `build.ninja` is identical after path normalization.
- **Device code** (`cubin_compare.py`, pv vs hd):
  - GEMM: 243 objects, 243 cubins, 226 `.text.*` sections, 0 code or normalized-section differences, 0 raw `.nv.*` differences.
  - conv: 67 objects, 104 cubins, 60 `.text.*`, 0 differences. The 4 raw `.nv.*` differences before normalization are the tree path in the `__FILE__` assert string, as in the b16a5f9 check.
- **Kernel host objects** (pv vs hd): GEMM 251/251 (3 byte-identical, 248 `objdump -d`-identical) and conv 71/71 (2 + 69) are identical. `.rodata`+`.data` are identical for all 322 (`data_compare.py`).
- **Tests under CUDA** (`run_tests_pair.sh test_tensorview_gpu.py test_conv.py test_gemm.py test_nvrtc_gemm.py test_cublaslt.py`): pv counts match the b16a5f9 check's (28 failed; 6 failed / 5 skipped; 3 failed / 5 skipped; 6 failed / 9 skipped; 6 failed / 6 skipped). hd differs only in `test_conv.py`, which has 6 failed / **6** skipped: the added `test_hip_skips_nvidia_tensor_op SKIPPED (HIP build only)` (`test_conv.py:611`). After path normalization, every result and `E` line is identical pv vs hd apart from that test, its skip line and pytest's percentages. No compiler error or `CalledProcessError` appears. Every failure is error 35 (no driver) or the device query: `cuda-not-validated`.
  - Alone, `pytest test_conv.py::test_hip_skips_nvidia_tensor_op` at hd with a new empty `CUMM_TEST_BUILD_DIR` gives `1 skipped in 0.22s`, and the directory stays empty. The skip comes before any generator call, so nothing is built or compiled.
  - Test-module objects: `test_conv` 47/47, `test_gemm` 49/49, `test_cublaslt` 3/3 and `test_tensorview_gpu` 10/10 are identical. 5 of the last group (`TvGpuTest_*` and `TvInt8HostDeviceTest_half_to_int8.cu.o`) match only after normalizing `_GLOBAL__N__<hash>_`. `.rodata`+`.data` are identical for all 109.
  - Test cubins (`cubin_compare_tests.py`): `test_conv` 35 cubins / 14 `.text` sections, `test_gemm` 41 / 32, `test_tensorview_gpu` 6 / 23, with 0 code or normalized-section differences.
- **Kernel lists on the CUDA build** (`lists_r14.py <cumm tree> <spconv tree>`, one process per tree, at up, pv and hd):
  - The script replaces `cumm.gemm.main._HIP_GEMM_ALGOS` with an object whose `__contains__` raises, and counts `kernel_smem_size()` calls on `GemmAlgoParams`/`ConvAlgoParams` where the method exists (pv, hd).
  - It records every module-level params list of `cumm.gemm.main`, `cumm.conv.main` and spconv's `spconv/core.py`, each entry as [algo name, `skipped()`, `smem_size`]. The `spconv` package is stubbed so only `constants.py` and `core.py` run, and `spconv.constants.CUMM_HIP_BUILD` is False, so the CUDA lists are built.
  - It evaluates `LinearPerChannelWeight.CUMM_CONV_PARAMS` from its class body in `spconv/pytorch/quantization/quantized/conv.py` with cumm's real generator.
  - It then runs the round-10 `gen_lists.py` generator sweep (87 lists, 371 entries, 41 over 64 KiB, 0 skipped) in the same process.
  - Results: the module lists are cumm `SHUFFLE_SIMT_PARAMS` 108, `SHUFFLE_TURING_PARAMS` 68 and `SHUFFLE_VOLTA_PARAMS` 36; spconv `ALL_NATIVE_PARAMS` 84, `BUILD_NATIVE_PARAMS` 84, `ALL_IMPGEMM_PARAMS` 644, `BUILD_IMPGEMM_PARAMS` 644, `IMPLGEMM_AMPERE_PARAMS` 296, `IMPLGEMM_TURING_PARAMS` 210, `IMPLGEMM_VOLTA_PARAMS` 38, `IMPLGEMM_SIMT_PARAMS` 100, `SHUFFLE_SIMT_PARAMS` 45, `SHUFFLE_TURING_PARAMS` 24 and `SHUFFLE_VOLTA_PARAMS` 15; and `LinearPerChannelWeight` 2. That makes 2398 entries and 858 distinct names, with 0 skipped and 60 over 64 KiB.
  - **The JSON outputs are byte-identical pv vs hd, for both the module lists and the sweep.** Against up, the sweep is byte-identical (and equal to the round-10 job's `gen_lists_up.json`), and the module lists differ only in the line number of the one recorded assertion (`turing.py:131` upstream, `:132` in the port). The stand-in was consulted 0 times and `kernel_smem_size()` was called 0 times at every tree.
  - **Observation, upstream and not caused by the port:** of `LinearPerChannelWeight`'s two descriptors, `access_per_vector=1` builds (`Turing_s8s8s8s32f32tnt_m64n64k32m32n32k32A1T16816_200_C201LLL_S8`, smem 8192). The `access_per_vector=0` one, a dense, not mask-sparse, Turing int8 forward descriptor, cannot be built even on CUDA: `ConvKernel` hits `assert self.access_per_vector != 0` (`cumm/conv/algospec/turing.py:131` at upstream d971d02, `:132` in the port), the same assertion round 14 removed from the HIP import. On CUDA it is listed but not built at import (`skipped()` False, and it is not in spconv's prebuilt lists). By reading only, a CUDA `LinearPerChannelWeight` forward that picks it through NVRTC would fail the same way in Python before any GPU work. That use was not run (`cuda-not-validated`).
- **spconv 527d875 CUDA build and import** (`spconv_cuda.sh`: `PYTHONPATH=<sp-tree>:<cumm tree> python -c "import spconv"` JIT-builds spconv's `core_cc` with nvcc, sm_80):
  - The build gives rc 0 against both hd and pv: 818 steps, 606 nvcc, 275 warning lines, 0 errors. Then `spconv_quant_import.py` runs `import spconv.pytorch.quantization` with rc 0 at both. It prints cumm and spconv `CUMM_HIP_BUILD` False and `LinearPerChannelWeight.CUMM_CONV_PARAMS` count 2: both `Turing (16, 8, 16)`, `int8_t,int8_t,int8_t,int32_t,float`, `kForward`, `is_nvrtc` True, `int8_inference` True, with `access_per_vector` 1 and then 0, as upstream. The import logs are identical after path normalization.
  - Against cumm b16a5f9 vs 088db6d (`spconv_compare.sh`), these are identical: the command lines, the warnings, the generated `src` and `include` (786 files; 85 GEMM and 389 conv kernel directories with identical names), all 786 host objects (63 byte-identical, 723 `objdump -d`-identical), `.rodata`+`.data` for all 786, and the device code (606 objects, 606 cubins, 1018 `.text.*` sections, 0 code or normalized-section differences, 0 raw `.nv.*` differences).
- **Clean CUDA wheel** (`run_wheels.sh`, cccl v2.8.0, `CUMM_CUDA_VERSION=128 CUMM_DISABLE_JIT=1 python -m pip wheel . --no-build-isolation --no-deps`):
  - Both trees give `cumm_cu128-0.8.2-cp311-cp311-linux_x86_64.whl`, and `setup.py --name` gives `cumm-cu128` / `cumm`.
  - The file list (968) is identical pv vs hd and to the b16a5f9 job's list, with no `rocm_prebuilt.txt`. METADATA is identical (`Name: cumm-cu128`, no `rocm[libraries]`).
  - Unpacked, the wheels differ only in `cumm/gemm/main.py` (equal to the tree's), `RECORD` and `core_cc.so`. `core_cc.so` is `objdump -d`-identical, and its `.text`, `.rodata`, `.data` and `.nv_fatbin` are identical after normalizing the tree path and `tmpxft_<id>`. It NEEDs `libcudart.so.12`, `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8`.
- **Integrity:** `git status --porcelain --untracked-files=no` is empty in `up`, `pv`, `hd`, `sp-pv`, `sp-hd` and the spconv clone.

Not checked:
- Anything running on an NVIDIA GPU (`cuda-not-validated`), including `LinearPerChannelWeight` int8 inference and the device half of `test_half_to_int8_host_and_device`.
- SASS listings (no nvdisasm), sm_86/sm_90, Windows/MSVC, CUDA 13 and clang as nvcc's host compiler.
- The ROCm-then-CUDA wheel sequence and NVRTC cases. The round touches neither setup.py nor generated code, so these were not rerun.
- spconv's import with a CUDA torch (a CPU torch was used, and no GPU code runs at import).
