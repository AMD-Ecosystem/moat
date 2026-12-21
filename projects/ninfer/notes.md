# ninfer notes

## Intake screen (2026-12-21, linux-gfx1100 host, intake role)

Requested by a community member in port request https://github.com/AMD-Ecosystem/moat/issues/77 (filed 2026-12-12). `utils/port_request.py check Neroued/ninfer` reported only that request; no disposition, no opt-out, no existing `port/ninfer` branch. Upstream screened at master `06013e643f84b02ed73b3b01a21ff26dfb3aa224` (2026-12-16), shallow clone in `agent_space/ninfer-screen`.

### What it is

`Neroued/ninfer` (NInfer): native C++20/CUDA single-GPU LLM inference engine with CLI and OpenAI/Anthropic-compatible HTTP server, CUDA Graph decode, speculative decoding (MTP, DFlash/DFlash2, DSpark), shared-prefix caching, CPU expert offload, and optional two-node TP/EP over NCCL or a native ibverbs RDMA backend. Models: Qwen3.6/3.8-27B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, GLM-5.3-Flash, Inkling-2-Mini, loaded from its own `.ninfer` v3 artifacts. 3690 stars, 859 forks, pushed daily (last push 2026-12-21), not archived. Default branch `master` (scaffold recorded `fork_default_branch: main`; whoever creates a fork should set the right base branch).

### Licence

Apache-2.0, tier 1, cleared to contribute. `utils/licenses.py check Neroued/ninfer` -> `license=Apache-2.0 tier=1`, confirmed by reading `LICENSE` (full Apache 2.0 text). No submodules; vendored code under `third_party/` read file by file: cpp-httplib (MIT), llama-jinja (MIT, ggml authors, plus UNICODE-LICENSE data terms), nlohmann json (MIT), spdlog (MIT), tomlplusplus (MIT), utf8proc (MIT-style utf8proc licence), xgrammar (Apache-2.0 with NOTICE) and its `3rdparty/dlpack` (Apache-2.0). `tools/chat_templates/LICENSE` and every `model-cards/*/LICENSE` are Apache-2.0. `utils/licenses.py scan-nvidia agent_space/ninfer-screen`: no NVIDIA proprietary licence text. Nothing mixed or unresolved.

Model weights (for later validation, per the commercial-weights rule): the published `.ninfer` artifacts on huggingface.co/neroued carry Apache-2.0 model cards in-tree; each weight's licence should still be recorded from its Hugging Face card before anyone downloads one.

### Duplicate effort

- Upstream docs: `grep -rniE '\b(amd|rocm|hip|gfx[0-9]+)\b' README* docs/ AGENTS.md CONTRIBUTING.md` -> no hits, no notable-forks section.
- Upstream PRs (`gh pr list --state all --search "hip OR rocm OR amd"`): none about AMD. Upstream branches (7): none named hip/rocm/amd. Upstream issues: #336 "Use Zluda for AMD GPUs" (2026-09-30, a bare link, no reply, open); nothing else.
- AMD-Ecosystem and ROCm orgs: no ninfer repository or fork.
- Community AMD forks of upstream (not AMD-owned, neither proposed upstream):
  - `Copter64/ninfer-amd-r9700-copter64` -- "C++/HIP inference for Qwen3.8-27B on one AMD Radeon AI PRO R9700"; CMake `LANGUAGES HIP`, gfx1201 only (refuses any other arch), own LQ4 weight format and KV formats, Qwen3.8-27B only, published benchmarks (about 90-135 tok/s single request). Very active (pushed 2026-12-02) and deeply diverged: 1382 commits ahead and 1822 behind upstream master. It replaces the CUDA build rather than adding a HIP path beside it.
  - `bratnieks/ninfer-amd` (branch `gfx12-bringup`) -- "experimental AMD/HIP port for dual gfx1201", `NINFER_GPU_BACKEND=CUDA|HIP` switch, Qwen3.8-27B groupwise-int on 2x RX 9070 XT, ROCm 7.2.3; 62 ahead / 988 behind, last push 2026-08-23 (stale).
  - The requester also points at `iamwavecut/ninfer-all` (642 stars), an NVIDIA-only consolidation of older-GPU forks (GGUF formats, Volta to Ada); no AMD code. Dozens of other per-GPU NVIDIA forks exist (V100, 3060, 4090, Windows).
- Judgment (per `assess-existing-support.md`): both AMD forks are community, single-arch (gfx1201) and not authoritative; they prove the engine can run well on RDNA4 but are hints, not code to inherit, and not `ported-elsewhere` evidence. If the project is taken up, contacting Copter64 is a coordination question worth raising (they also contribute upstream, e.g. PR #451).

### Viability and CUDA surface

Genuinely CUDA and large: 676 `.cu` + 437 `.cuh` files, about 157k lines of CUDA (plus about 346k lines of C++ host code). Almost all of it is `src/ops/` (971 CUDA files, 122k lines). Build is pure CMake (`project(ninfer LANGUAGES C CXX CUDA)`, `find_package(CUDAToolkit)`), so the shape is Strategy A, but `cmake/NinferPlatform.cmake` hard-wires exactly two targets: `rtx5090` (`sm_120a`, x86-64) and `dgx_spark` (`sm_121a`, AArch64), and refuses anything else.

The kernels are Blackwell-consumer-specific, not generic CUDA:

- Inline PTX in 71 files, through wrappers in `src/ops/common/cuda/mma.cuh` (included by 75 files): `mma.sync.aligned.kind::mxf4nvf4.block_scale` and `kind::mxf8f6f4.block_scale` (NVFP4/MXFP8 block-scaled tensor-core MMA), m16n8k16 f16/bf16, m16n8k32 s8, m16n8k8 tf32; `ldmatrix` (251 hits in 94 files), `cp.async` (21 files), TMA (`cp.async.bulk.tensor`, `CUtensorMap`, 22 files), `mbarrier` (25 files), thread-block clusters (12 files), `setmaxnreg`, `griddepcontrol` / programmatic dependent launch (31 files), `createpolicy` cache hints, `cvt.rn.satfinite.e2m1x2.f32` FP4 conversion.
- NVFP4/MXFP8 is the native weight format of most published artifacts (380 files mention block-scale / e2m1 / nvfp4). No CUTLASS/CuTe, no cuBLASLt/cuDNN; cuBLAS in 2 files, CUB in 12, cooperative groups in 10, CUDA Graphs in 44, NCCL only behind `NINFER_ENABLE_DISTRIBUTED`.
- Code is organized as per-target, per-shape directories (`.../rtx5090/`, `.../dgx_spark/`, `shapes/h2560_i640_e512_k10/`): about 14k lines of CUDA under rtx5090 paths, 18k under dgx_spark, 91k shared. A HIP port therefore means adding a third target with its own tuned kernel set (WMMA on RDNA, MFMA on CDNA), not hipifying the existing one. Warp-32 assumptions are widespread (`0xffffffff` masks in 101 CUDA files, `kWarpSize = 32` constants, `__shfl*` in 108 files); wave32 RDNA is the natural first target, wave64 CDNA would need a second pass.
- Format gap: NVFP4 (e2m1 with an e4m3 scale per 16 values) has no direct AMD MMA. gfx950/gfx1250 scaled MFMA/WMMA takes MXFP4/MXFP8 (e8m0 scale per 32); RDNA4 has FP8 WMMA but no FP4. NVFP4 artifacts would need dequant paths or AMD-specific artifacts (Copter64 chose its own LQ4 format, which is exactly a divergence from upstream's artifact contract).
- Host side: Linux only, needs liburing, hwloc, libcurl, FFmpeg, libjpeg; uses io_uring and pinned host memory. No Windows build upstream (open community PR #233 "Windows: native MSVC build" since 2026-09-12, unmerged).
- MOAT dependencies: none (`depends_on` stays empty). Distributed mode would need RCCL, which is environment, not a MOAT project.

Hardware analogues if taken up: R9700 / RX 9070 (gfx1201, 32 GB) for the RTX 5090 role, Strix Halo (gfx1151, 128 GB unified) for the DGX Spark role, MI355 (gfx950) for MXFP4/MXFP8 MFMA.

### Upstream destination

Upstream's `CONTRIBUTING.md` is explicit: "NInfer is an intentionally focused inference engine ... Broader compatibility or generality is not a benefit by itself when it adds a product contract or maintenance surface that the project does not intend to own." Every change must start as an Issue and wait for the maintainer to confirm scope and design before a PR; "A pull request without a linked, confirmed Issue may be closed without detailed review." The README scopes the product to RTX 5090 and DGX Spark. No non-target hardware support has ever been merged (the many per-GPU NVIDIA lines all live in forks; the Windows PR has sat for three months). An AMD backend would add exactly the maintenance surface that policy declines. Taking it up would first need an upstream Issue asking whether the maintainer wants an AMD target at all, which is an upstream-visible write and jeff's call.

### Recommendation

Decline, reason `not-a-target`. It is technically viable (Apache-2.0 clean; the community gfx1201 forks show the engine can run well on RDNA4), but it is not a CUDA-to-HIP port in MOAT's sense: the hot paths are hand-written `sm_120a` PTX (block-scaled NVFP4/MXFP8 MMA, TMA, mbarrier, clusters) that need a new AMD-native kernel target of roughly the size of one of the two existing per-target trees (14k-18k CUDA lines plus the 91k shared lines reworked for WMMA and wave64), the native NVFP4 artifacts have no direct AMD MMA equivalent, and upstream's written scope policy makes an upstream PR improbable, so the likely end state is a third long-lived AMD fork beside two community ones. If jeff wants it anyway, the cheapest honest start is an upstream Issue asking the maintainer whether an AMD target is wanted, then a gfx1201 (and gfx1151) target scoped to one model and the groupwise-int format, with Copter64's fork as prior art to coordinate with.

`set-intake` row:

```
python3 utils/moatlib.py set-intake ninfer decline --reason not-a-target \
  --summary "..." --duplicate "..." --viable yes
```
(the exact summary and duplicate strings are in `status.json`.)
