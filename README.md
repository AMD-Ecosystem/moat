# MOAT: Migration Orchestration via Automated Translation

MOAT ports popular CUDA GitHub projects to ROCm/HIP, one repo at a time. Coverage is expressed as gates -- wave64, wave32, windows -- so a port is proven once each gate has an architecture that validated it on real hardware. It is driven by AI coding agents running through either Claude Code or Codex: intake screens a candidate, a planner analyses it, a porter applies the change on a fork in the AMD-Ecosystem org, a reviewer checks it, and a validator runs the real tests on AMD GPUs. Submitting the result upstream, and everything that follows with a maintainer, stays with a person. This repo is the control plane; it tracks progress and holds the porting knowledge in the `cuda-to-rocm` skill.

Prefer pictures? [VISUAL.md](VISUAL.md) walks through all of this in twelve diagrams.

- [If you maintain a project we might send a pull request to](#if-you-maintain-a-project-we-might-send-a-pull-request-to)
- [How it works](#how-it-works)
- [What a person decides, and what agents may never do](#what-a-person-decides-and-what-agents-may-never-do)
- [Suggest a project to port](#suggest-a-project-to-port)
- [Licence](#licence)
- [Scope and honesty](#scope-and-honesty)
- [Projects](#projects)
- [Layout](#layout)

## If you maintain a project we might send a pull request to

Read this section and skip the rest; it is what concerns you.

**Every pull request from this effort is written by an AI agent and read by a person
before it is opened.** It says so in its own body, along with a link back here. The
person who approves it is approving the diff, the title and the body together, on one
page, before any of it is visible on your repository.

**You get at most one open pull request per project at a time.** It is opened from a fork under the
[AMD-Ecosystem](https://github.com/AMD-Ecosystem) organisation against your default
branch. There is no bot that follows up on a schedule -- every reply to you is a
separate decision by a person, in a session they are sitting in front of.

**We do not open it until the port has been built and its real test suite has been run
on AMD hardware**, on both wavefront widths (see the table below) -- that is where a
CUDA port most often breaks. A compile is not evidence and does not count.

**You can tell us to stop, and that is the end of it.** No reason needed. Either:

- comment on any pull request of ours saying so, or
- [open an opt-out issue](https://github.com/AMD-Ecosystem/moat/issues/new?template=opt-out.yml)
  naming your username, your organisation, or one repository.

An owner-level opt-out covers everything you own, including repositories nobody here
has looked at yet. It is recorded in [`data/optout.json`](data/optout.json), and it is
not a promise to remember: the record is enforced in three places in the tooling --
your repositories drop out of the candidate list, no project can be adopted from them,
and nothing can be submitted to them even if the port is already finished and approved.
The last of those holds on every machine we work from as soon as the request is
recorded, before the record itself has been merged.
Closing anything of ours still open and deleting the fork are done by a person, because
anything that touches your repository always is. Withdrawing an opt-out needs a person
on our side and someone asking on yours; an agent may carry that decision into the
record but never make it.

If a pull request is not how you would like to receive this, say that instead. Filing
an issue with the findings and no code, or waiting for a release window, is a smaller
ask than stopping and we would rather do it.

## How it works

Five agents run in sequence, and each hands over through a state file rather than a
conversation, so either supported agent harness on any host can pick up where the last one stopped:
**intake** screens a candidate for licence and viability, **planner** analyses the
build system and the CUDA surface, **porter** writes the port on the fork, **reviewer**
reads the diff, and **validator** builds it and runs the project's own tests on a real
AMD GPU. The reviewer and the validator can both send it back to the porter. What
happens after approval -- submitting the pull request, maintainer rounds, merge -- is
not a pipeline stage, because every step of it ends at a person. The submission
itself runs only in an attended session; an agent may run that one command, since
what it publishes was already approved wholesale on the review PR.

Each project gets a folder under `projects/` holding its plan, notes, and a per-platform status file. A fresh Claude Code or Codex run in this repo detects its AMD architecture, finds the next actionable project, and continues the pipeline. No platform leads: whichever host picks the project up first does the porting, and the rest validate the same fork branch independently and in parallel, since the AMD targets share one unified ROCm port.

A platform is an architecture on an operating system, and it carries the gates implied by both -- its wavefront size, which is fixed by the architecture, and its OS. The same GPU on a different OS is a different platform covering different gates. A gate is satisfied once any one platform carrying that attribute has validated, so the gates can be covered by as few as two hosts.

## What a person decides, and what agents may never do

Four decisions are held by a person. Each is enforced by the tooling rather than by an
instruction an agent is asked to remember, and none of them is a checkbox an agent can
tick on its own.

| the decision | how it is made | what an agent may do |
|---|---|---|
| **Is this project's licence one we may contribute to?** | Two tiers are cleared in advance (`config/licenses.toml`): permissive licences, and the copyleft licences approved for contributing to third-party projects; anything else waits for a named person, one project at a time | Read the licence and record which one it is. That is a fact. The clearance is not, and a record without a name satisfies nothing |
| **Do we take this project up at all?** | Someone creates the fork in the AMD-Ecosystem org. Agents have no permission to create one, so its existence *is* the decision and nothing else has to record it | Write the case for and against, and recommend |
| **Do we decline it?** | Screens collect into one issue, a person answers in prose, and merging a small pull request recording the declines is the record -- approving is impossible on a self-authored pull request, and the merge carries the same actor and timestamp | Write the case. Never the verdict |
| **Does this port go upstream, exactly as written?** | A review pull request on our own fork carries the diff, the title and the body together. A person approves it there, and their approval is bound to that commit and that text | Open the review pull request and read the answer. It may never write the approval line |

The last one is the gate that matters to a maintainer receiving this. An approval
covers what was on screen when it was given: a commit pushed afterwards, or an edit to
the title or body, voids it and the submission step refuses. That check compares GitHub
against GitHub -- the commit the review was attached to against the branch tip now --
because the local record is a file agents can write and the approval is not.

Opening the upstream pull request is one command run in an attended session -- by the
person, or by the agent working with them, since what it publishes was already
approved -- and never by an unattended job.

## Suggest a project to port

Anyone can ask for a CUDA project to be ported:
[file a port request](https://github.com/AMD-Ecosystem/moat/issues/new?template=port-request.yml).
It lands in the same queue our own discovery feeds, and a person decides
whether to take it up before any work starts.

## Licence

MIT, matching the ROCm projects this work targets. See [LICENSE](LICENSE). The ports
themselves live on forks and stay under each upstream project's own licence; nothing in
this repository changes that.

## Scope and honesty

The project list below is a best-effort ranked union of targeted GitHub searches, not a census of every CUDA repo (GitHub search caps results per query and misses repos whose dominant language is not Cuda). Ports aim to be minimally invasive: for pure CMake projects we prefer `enable_language(HIP)` plus a single cuda-to-hip compat header; for pytorch extensions we rely on torch's build-time hipify. A CPU-only build smoketest proves compilation only; correctness is gated on real-GPU test runs. See the `cuda-to-rocm` skill.

Projects we will not port (already ported, already supported, can't be ported, or not a real target) are recorded with reasons in `data/dispositions.json` and kept out of the actionable list; `utils/triage.py` manages those decisions.

## Projects

Everything between the markers below is generated by `utils/gen_readme.py` from the project records; edit the records, not the table.

<!-- MOAT:TABLE:START -->
**Coverage is proven per gate, not per machine.** A gate is met once *any* AMD GPU
with that property has run the project's real test suite. Which specific card did it
is recorded in each project's status file.

| gate | what it covers |
|---|---|
| `wave64` | data-center cards -- Instinct MI200/MI300 class (CDNA), 64 threads per wavefront |
| `wave32` | desktop and workstation cards -- Radeon RX / PRO (RDNA), 32 threads per wavefront |
| `windows` | the port builds and runs on Windows, not only Linux |

A wavefront is AMD's analogue of an NVIDIA warp, which is always 32 threads. Code that
silently assumes 32 is the single most common way a CUDA port breaks on AMD, so the two
widths are proven separately rather than assumed to follow from each other.

| cell | meaning | | outcome | meaning |
|---|---|---|---|---|
| ✅ | proven on the current code | | 🟣 | contribution merged upstream |
| 🔄 | proven earlier; the code has moved since | | 🟢 | pull request open |
| 🔧 | in progress | | 🔴 | pull request closed |
| ⬜ | not started | | 🔵 | the fork is where AMD support lives: upstream points users at it instead of merging, is archived and takes no pull requests, or will never take the port and the fork ships tagged releases |
| 🚫 | blocked, with a reason recorded | | ⚖️ | licence bars contributing the port |
| 🎫 | waived for this project, with maintainer approval | | ⚪ | set aside, with the reason recorded |
| — | nothing recorded | | ⏸ | on hold, deliberately not being worked |
| | | | — | nothing recorded |

The project name links upstream.

| Project | `wave64` | `wave32` | `windows` | Outcome |
| --- | :---: | :---: | :---: | --- |
| [3DGS-LM](https://github.com/lukasHoel/3DGS-LM) ([fork](https://github.com/AMD-Ecosystem/3DGS-LM/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#15](https://github.com/lukasHoel/3DGS-LM/pull/15) |
| [3DUNDERWORLD-SLS-GPU_CPU](https://github.com/theICTlab/3DUNDERWORLD-SLS-GPU_CPU) ([fork](https://github.com/AMD-Ecosystem/3DUNDERWORLD-SLS-GPU_CPU/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#33](https://github.com/theICTlab/3DUNDERWORLD-SLS-GPU_CPU/pull/33) |
| [3P-ADMM-PC2](https://github.com/Samarvivian/3P-ADMM-PC2) ([fork](https://github.com/AMD-Ecosystem/3P-ADMM-PC2/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#10](https://github.com/Samarvivian/3P-ADMM-PC2/pull/10) |
| [accelerated-scan](https://github.com/proger/accelerated-scan) ([fork](https://github.com/AMD-Ecosystem/accelerated-scan/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#17](https://github.com/proger/accelerated-scan/pull/17) |
| [aihwkit](https://github.com/IBM/aihwkit) ([fork](https://github.com/AMD-Ecosystem/aihwkit/tree/moat-port)) | ✅ | ✅ | 🔄 | 🔵 [#770](https://github.com/IBM/aihwkit/pull/770) fork is upstream's AMD path |
| [aihwkit-1.2](https://github.com/IBM/aihwkit) ([fork](https://github.com/AMD-Ecosystem/aihwkit/tree/release/1.2.0.amd0)) | ✅ | ✅ | 🔄 | 🔵 released on the fork as `v1.2.0-amd0` ([branch](https://github.com/AMD-Ecosystem/aihwkit/tree/release/1.2.0.amd0)) |
| [alien](https://github.com/chrxh/alien) ([fork](https://github.com/AMD-Ecosystem/alien/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#710](https://github.com/chrxh/alien/pull/710) |
| [amgcl](https://github.com/ddemidov/amgcl) ([fork](https://github.com/AMD-Ecosystem/amgcl/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#315](https://github.com/ddemidov/amgcl/pull/315) |
| [anari-visionaray](https://github.com/szellmann/anari-visionaray) ([fork](https://github.com/AMD-Ecosystem/anari-visionaray/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#10](https://github.com/szellmann/anari-visionaray/pull/10) |
| [apollo](https://github.com/ApolloAuto/apollo) ([fork](https://github.com/AMD-Ecosystem/apollo/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [arbor](https://github.com/arbor-sim/arbor) ([fork](https://github.com/AMD-Ecosystem/arbor/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#2512](https://github.com/arbor-sim/arbor/pull/2512) |
| [arrayfire](https://github.com/arrayfire/arrayfire) ([fork](https://github.com/AMD-Ecosystem/arrayfire/tree/moat-port)) | ✅ | ✅ | ✅ | 🔵 [#3708](https://github.com/arrayfire/arrayfire/pull/3708) fork is upstream's AMD path |
| [AutoDock-GPU](https://github.com/ccsb-scripps/AutoDock-GPU) ([fork](https://github.com/AMD-Ecosystem/AutoDock-GPU/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#320](https://github.com/ccsb-scripps/AutoDock-GPU/pull/320) |
| [autoware_cuda](https://github.com/autowarefoundation/autoware_cuda) ([fork](https://github.com/AMD-Ecosystem/autoware_cuda/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#14](https://github.com/autowarefoundation/autoware_cuda/pull/14) |
| [autoware_universe](https://github.com/autowarefoundation/autoware_universe) ([fork](https://github.com/AMD-Ecosystem/autoware_universe/tree/moat-port)) | ✅ | ✅ | 🎫 | — |
| [axolotl](https://github.com/axolotl-ai-cloud/axolotl) ([fork](https://github.com/AMD-Ecosystem/axolotl/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [bam](https://github.com/ZaidQureshi/bam) ([fork](https://github.com/AMD-Ecosystem/bam/tree/moat-port)) | 🚫 | 🚫 | 🚫 | ⏸ on hold |
| [barney](https://github.com/NVIDIA/barney) ([fork](https://github.com/AMD-Ecosystem/barney/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#46](https://github.com/NVIDIA/barney/pull/46) |
| [baspacho](https://github.com/facebookresearch/baspacho) ([fork](https://github.com/AMD-Ecosystem/baspacho/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#10](https://github.com/facebookresearch/baspacho/pull/10) |
| [bellhopcuda](https://github.com/A-New-BellHope/bellhopcuda) ([fork](https://github.com/AMD-Ecosystem/bellhopcuda/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#65](https://github.com/A-New-BellHope/bellhopcuda/pull/65) |
| [bevdet_vendor](https://github.com/autowarefoundation/bevdet_vendor) ([fork](https://github.com/AMD-Ecosystem/bevdet_vendor/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [bionemo-recipes](https://github.com/NVIDIA-BioNeMo/bionemo-recipes) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [brian2cuda](https://github.com/brian-team/brian2cuda) ([fork](https://github.com/AMD-Ecosystem/brian2cuda/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#327](https://github.com/brian-team/brian2cuda/pull/327) |
| [candle](https://github.com/huggingface/candle) ([fork](https://github.com/AMD-Ecosystem/candle/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [cartgs](https://github.com/DapengFeng/cartgs) | ⬜ | ⬜ | ⬜ | — |
| [catboost](https://github.com/catboost/catboost) ([fork](https://github.com/AMD-Ecosystem/catboost-moat/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#3111](https://github.com/catboost/catboost/pull/3111) |
| [catboost-1.2](https://github.com/catboost/catboost) ([fork](https://github.com/AMD-Ecosystem/catboost/tree/release/1.2.10.amd0)) | ✅ | ✅ | ⬜ | — fork release line; no upstream pull request |
| [Clair3](https://github.com/HKU-BAL/Clair3) | ⬜ | ⬜ | 🎫 | — |
| [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) ([fork](https://github.com/AMD-Ecosystem/colabfold-cuda/tree/moat-port)) | ✅ | ✅ | 🎫 | — |
| [colmap](https://github.com/colmap/colmap) ([fork](https://github.com/AMD-Ecosystem/colmap/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟣 [#4635](https://github.com/colmap/colmap/pull/4635) via [#4795](https://github.com/colmap/colmap/pull/4795) |
| [ColossalAI](https://github.com/hpcaitech/ColossalAI) ([fork](https://github.com/AMD-Ecosystem/ColossalAI/tree/moat-port)) | 🔧 | ✅ | 🎫 | — |
| [ComfyUI-3D-Pack](https://github.com/MrForExample/ComfyUI-3D-Pack) | ⬜ | ⬜ | ⬜ | ⚖️ license-restricted -- gap-matrix intake 2026-11-10: licence issues in bundled components |
| [cosmos](https://github.com/NVIDIA/cosmos) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [CosyVoice](https://github.com/QwenAudio/CosyVoice) ([fork](https://github.com/AMD-Ecosystem/CosyVoice/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [CPM.cu](https://github.com/OpenBMB/CPM.cu) | 🚫 | — | — | ⚪ not-portable |
| [CubbyFlow](https://github.com/utilForever/CubbyFlow) ([fork](https://github.com/AMD-Ecosystem/CubbyFlow/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#145](https://github.com/utilForever/CubbyFlow/pull/145) |
| [cuBQL](https://github.com/NVIDIA/cuBQL) ([fork](https://github.com/AMD-Ecosystem/cuBQL/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#62](https://github.com/NVIDIA/cuBQL/pull/62) |
| [cubvh](https://github.com/ashawkey/cubvh) ([fork](https://github.com/AMD-Ecosystem/cubvh/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#34](https://github.com/ashawkey/cubvh/pull/34) |
| [cucim](https://github.com/rapidsai/cucim) ([fork](https://github.com/AMD-Ecosystem/hipCIM/tree/moat-port)) | 🔧 | 🔧 | 🎫 | — |
| [cuda-efficient-features](https://github.com/fixstars/cuda-efficient-features) ([fork](https://github.com/AMD-Ecosystem/cuda-efficient-features/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#3](https://github.com/fixstars/cuda-efficient-features/pull/3) |
| [CUDA-L2](https://github.com/deepreinforce-ai/CUDA-L2) | 🚫 | — | — | ⚪ not-portable |
| [CUDA-ScanMatcher-ICP](https://github.com/botforge/CUDA-ScanMatcher-ICP) ([fork](https://github.com/AMD-Ecosystem/CUDA-ScanMatcher-ICP/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#10](https://github.com/botforge/CUDA-ScanMatcher-ICP/pull/10) |
| [cuda_blackboard](https://github.com/autowarefoundation/cuda_blackboard) ([fork](https://github.com/AMD-Ecosystem/cuda_blackboard/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#39](https://github.com/autowarefoundation/cuda_blackboard/pull/39) |
| [cuda_voxelizer](https://github.com/Forceflow/cuda_voxelizer) ([fork](https://github.com/AMD-Ecosystem/cuda_voxelizer/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#84](https://github.com/Forceflow/cuda_voxelizer/pull/84) |
| [cudaKDTree](https://github.com/ingowald/cudaKDTree) ([fork](https://github.com/AMD-Ecosystem/cudaKDTree/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#40](https://github.com/ingowald/cudaKDTree/pull/40) |
| [CudaSift](https://github.com/Celebrandil/CudaSift) ([fork](https://github.com/AMD-Ecosystem/CudaSift/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#97](https://github.com/Celebrandil/CudaSift/pull/97) |
| [CuMesh](https://github.com/JeffreyXiang/CuMesh) ([fork](https://github.com/AMD-Ecosystem/CuMesh/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#36](https://github.com/JeffreyXiang/CuMesh/pull/36) |
| [cumm](https://github.com/FindDefinition/cumm) ([fork](https://github.com/AMD-Ecosystem/cumm/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#38](https://github.com/FindDefinition/cumm/pull/38) |
| [cumm-0.8](https://github.com/FindDefinition/cumm) ([fork](https://github.com/AMD-Ecosystem/cumm/tree/release/0.8.2.amd0)) | ⬜ | 🔧 | 🔧 | — fork release line; no upstream pull request |
| [cuopt](https://github.com/NVIDIA/cuopt) | ⬜ | ⬜ | ⬜ | ⚪ other |
| [cuPDLP-C](https://github.com/COPT-Public/cuPDLP-C) ([fork](https://github.com/AMD-Ecosystem/cuPDLP-C/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#41](https://github.com/COPT-Public/cuPDLP-C/pull/41) |
| [cuPDLPx](https://github.com/MIT-Lu-Lab/cuPDLPx) ([fork](https://github.com/AMD-Ecosystem/cuPDLPx/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#94](https://github.com/MIT-Lu-Lab/cuPDLPx/pull/94) |
| [cupoch](https://github.com/neka-nat/cupoch) ([fork](https://github.com/AMD-Ecosystem/cupoch/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#143](https://github.com/neka-nat/cupoch/pull/143) |
| [cupy](https://github.com/cupy/cupy) ([fork](https://github.com/ROCm/cupy/tree/moat-port)) | 🔄 | 🔄 | 🔄 | 🟢 [#10467](https://github.com/cupy/cupy/pull/10467) |
| [cupy-14.2](https://github.com/cupy/cupy) ([fork](https://github.com/ROCm/cupy/tree/release/14.2.0.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v14.2.0-amd0` ([branch](https://github.com/ROCm/cupy/tree/release/14.2.0.amd0)) |
| [CuRast](https://github.com/m-schuetz/CuRast) ([fork](https://github.com/AMD-Ecosystem/CuRast/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#2](https://github.com/m-schuetz/CuRast/pull/2) |
| [curobo](https://github.com/NVlabs/curobo) ([fork](https://github.com/AMD-Ecosystem/curobo/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [cuSZ](https://github.com/szcompressor/cuSZ) ([fork](https://github.com/AMD-Ecosystem/cuSZ/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#91](https://github.com/szcompressor/cuSZ/pull/91) |
| [cuSZ-0.19](https://github.com/szcompressor/cuSZ) ([fork](https://github.com/AMD-Ecosystem/cuSZ/tree/release/0.19.1.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v0.19.1-amd0` ([branch](https://github.com/AMD-Ecosystem/cuSZ/tree/release/0.19.1.amd0)) |
| [CV-CUDA](https://github.com/CVCUDA/CV-CUDA) ([fork](https://github.com/AMD-Ecosystem/CV-CUDA/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#293](https://github.com/CVCUDA/CV-CUDA/pull/293) |
| [CV-CUDA-0.19](https://github.com/CVCUDA/CV-CUDA) ([fork](https://github.com/AMD-Ecosystem/CV-CUDA/tree/release/0.19.0.amd0)) | ✅ | ✅ | 🎫 | 🔵 released on the fork as `v0.19.0-amd0` ([branch](https://github.com/AMD-Ecosystem/CV-CUDA/tree/release/0.19.0.amd0)) |
| [DEM-Engine](https://github.com/projectchrono/DEM-Engine) ([fork](https://github.com/AMD-Ecosystem/DEM-Engine/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#69](https://github.com/projectchrono/DEM-Engine/pull/69) |
| [dgSPARSE-Lib](https://github.com/dgSPARSE/dgSPARSE-Lib) ([fork](https://github.com/AMD-Ecosystem/dgSPARSE-Lib/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#39](https://github.com/dgSPARSE/dgSPARSE-Lib/pull/39) |
| [dietgpu](https://github.com/facebookresearch/dietgpu) ([fork](https://github.com/AMD-Ecosystem/dietgpu/tree/moat-port)) | ✅ | ✅ | ✅ | 🔵 fork is the AMD path; upstream takes no pull requests |
| [diff-surfel-rasterizations](https://github.com/xbillowy/diff-surfel-rasterizations) ([fork](https://github.com/AMD-Ecosystem/diff-surfel-rasterizations/tree/moat-port)) | ✅ | ✅ | ✅ | ⚪ not-a-target |
| [diff-surfel-tracing](https://github.com/xbillowy/diff-surfel-tracing) ([fork](https://github.com/AMD-Ecosystem/diff-surfel-tracing/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#7](https://github.com/xbillowy/diff-surfel-tracing/pull/7) |
| [DiffPhysDrone](https://github.com/HenryHuYu/DiffPhysDrone) ([fork](https://github.com/AMD-Ecosystem/DiffPhysDrone/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#45](https://github.com/HenryHuYu/DiffPhysDrone/pull/45) |
| [DynOSAM](https://github.com/ACFR-RPG/DynOSAM) ([fork](https://github.com/AMD-Ecosystem/DynOSAM/tree/moat-port)) | ⬜ | 🔧 | ⬜ | — |
| [earth2studio](https://github.com/NVIDIA/earth2studio) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [egg.c](https://github.com/d0rc/egg.c) ([fork](https://github.com/AMD-Ecosystem/egg.c/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#8](https://github.com/d0rc/egg.c/pull/8) |
| [ElasticFusion](https://github.com/mp3guy/ElasticFusion) ([fork](https://github.com/AMD-Ecosystem/ElasticFusion/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#251](https://github.com/mp3guy/ElasticFusion/pull/251) |
| [EnvGS](https://github.com/zju3dv/EnvGS) ([fork](https://github.com/AMD-Ecosystem/EnvGS/tree/moat-port)) | ✅ | ✅ | ✅ | ⏸ on hold |
| [espnet](https://github.com/espnet/espnet) ([fork](https://github.com/AMD-Ecosystem/espnet/tree/moat-port)) | ⬜ | 🔧 | 🔧 | — |
| [espresso](https://github.com/espressomd/espresso) ([fork](https://github.com/AMD-Ecosystem/espresso/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#5477](https://github.com/espressomd/espresso/pull/5477) |
| [evogp](https://github.com/EMI-Group/evogp) ([fork](https://github.com/AMD-Ecosystem/evogp/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#12](https://github.com/EMI-Group/evogp/pull/12) |
| [faiss](https://github.com/facebookresearch/faiss) ([fork](https://github.com/AMD-Ecosystem/faiss/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#5881](https://github.com/facebookresearch/faiss/pull/5881) |
| [FaithC](https://github.com/Luo-Yihao/FaithC) ([fork](https://github.com/AMD-Ecosystem/FaithC/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#12](https://github.com/Luo-Yihao/FaithC/pull/12) |
| [Falcor](https://github.com/NVIDIAGameWorks/Falcor) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [Fast-Poisson-Image-Editing](https://github.com/Trinkle23897/Fast-Poisson-Image-Editing) ([fork](https://github.com/AMD-Ecosystem/Fast-Poisson-Image-Editing/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#25](https://github.com/Trinkle23897/Fast-Poisson-Image-Editing/pull/25) |
| [faster-gaussian-splatting](https://github.com/nerficg-project/faster-gaussian-splatting) ([fork](https://github.com/AMD-Ecosystem/faster-gaussian-splatting/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#14](https://github.com/nerficg-project/faster-gaussian-splatting/pull/14) |
| [FastGeodis](https://github.com/masadcv/FastGeodis) ([fork](https://github.com/AMD-Ecosystem/FastGeodis/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#68](https://github.com/masadcv/FastGeodis/pull/68) |
| [FastVideo](https://github.com/hao-ai-lab/FastVideo) ([fork](https://github.com/AMD-Ecosystem/FastVideo/tree/moat-port)) | 🔧 | 🔧 | ⬜ | — |
| [fdtd3d](https://github.com/zer011b/fdtd3d) ([fork](https://github.com/AMD-Ecosystem/fdtd3d/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#205](https://github.com/zer011b/fdtd3d/pull/205) |
| [ffpa-attn](https://github.com/vipshop/ffpa-attn) ([fork](https://github.com/AMD-Ecosystem/ffpa-attn/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#268](https://github.com/vipshop/ffpa-attn/pull/268) |
| [FlashMoE](https://github.com/osayamenja/FlashMoE) | 🚫 | — | — | ⚪ not-portable |
| [FlashRT](https://github.com/flashrt-project/FlashRT) | 🚫 | — | — | ⚪ not-portable |
| [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) ([fork](https://github.com/AMD-Ecosystem/FlexGEMM/tree/moat-port)) | ✅ | ✅ | 🚫 | — |
| [flower](https://github.com/flwrlabs/flower) ([fork](https://github.com/AMD-Ecosystem/flower/tree/moat-port)) | 🔧 | 🔧 | ⬜ | — |
| [foldmason](https://github.com/steineggerlab/foldmason) ([fork](https://github.com/AMD-Ecosystem/foldmason/tree/moat-port)) | ✅ | ✅ | ✅ | ⏸ on hold |
| [foldseek](https://github.com/steineggerlab/foldseek) ([fork](https://github.com/AMD-Ecosystem/foldseek/tree/moat-port)) | ✅ | ✅ | ✅ | ⏸ on hold |
| [FunASR](https://github.com/modelscope/FunASR) ([fork](https://github.com/AMD-Ecosystem/FunASR/tree/moat-port)) | ⬜ | 🔧 | 🔧 | — |
| [gaussian_splatting](https://github.com/joeyan/gaussian_splatting) ([fork](https://github.com/AMD-Ecosystem/gaussian_splatting/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#37](https://github.com/joeyan/gaussian_splatting/pull/37) |
| [gdtk](https://github.com/gdtk-uq/gdtk) ([fork](https://github.com/AMD-Ecosystem/gdtk/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#184](https://github.com/gdtk-uq/gdtk/pull/184) |
| [GOMC](https://github.com/GOMC-WSU/GOMC) ([fork](https://github.com/AMD-Ecosystem/GOMC/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#562](https://github.com/GOMC-WSU/GOMC/pull/562) |
| [GooFit](https://github.com/GooFit/GooFit) ([fork](https://github.com/AMD-Ecosystem/GooFit/tree/moat-port)) | ✅ | ✅ | 🎫 | — |
| [gpu4pyscf](https://github.com/pyscf/gpu4pyscf) ([fork](https://github.com/AMD-Ecosystem/gpu4pyscf/tree/hip-ecp-gshell-pr)) | ✅ | ✅ | 🎫 | 🟢 [#1121](https://github.com/pyscf/gpu4pyscf/pull/1121) |
| [GPU_IPC](https://github.com/KemengHuang/GPU_IPC) ([fork](https://github.com/AMD-Ecosystem/GPU_IPC/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟣 [#4](https://github.com/KemengHuang/GPU_IPC/pull/4) |
| [Gpufit](https://github.com/gpufit/Gpufit) ([fork](https://github.com/AMD-Ecosystem/Gpufit/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#149](https://github.com/gpufit/Gpufit/pull/149) |
| [GPUMD](https://github.com/brucefan1983/GPUMD) ([fork](https://github.com/AMD-Ecosystem/GPUMD/tree/moat-port)) | ✅ | ✅ | ✅ | 🔵 [#1888](https://github.com/brucefan1983/GPUMD/pull/1888) fork is upstream's AMD path |
| [gpuRIR](https://github.com/DavidDiazGuerra/gpuRIR) ([fork](https://github.com/AMD-Ecosystem/gpuRIR/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#88](https://github.com/DavidDiazGuerra/gpuRIR/pull/88) |
| [gRASPA](https://github.com/snurr-group/gRASPA) ([fork](https://github.com/AMD-Ecosystem/gRASPA/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#96](https://github.com/snurr-group/gRASPA/pull/96) |
| [gtsam_points](https://github.com/koide3/gtsam_points) ([fork](https://github.com/AMD-Ecosystem/gtsam_points/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#99](https://github.com/koide3/gtsam_points/pull/99) |
| [h2o4gpu](https://github.com/h2oai/h2o4gpu) ([fork](https://github.com/AMD-Ecosystem/h2o4gpu/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#902](https://github.com/h2oai/h2o4gpu/pull/902) |
| [habitat-sim](https://github.com/facebookresearch/habitat-sim) ([fork](https://github.com/AMD-Ecosystem/habitat-sim/tree/moat-port)) | ⬜ | 🔧 | 🔧 | — |
| [HEonGPU](https://github.com/enCRYPTON-labs/HEonGPU) ([fork](https://github.com/AMD-Ecosystem/HEonGPU/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#41](https://github.com/enCRYPTON-labs/HEonGPU/pull/41) |
| [HierarchicalKV](https://github.com/NVIDIA-Merlin/HierarchicalKV) ([fork](https://github.com/AMD-Ecosystem/HierarchicalKV/tree/moat-port)) | ✅ | ✅ | ⬜ | — |
| [HugeCTR](https://github.com/NVIDIA-Merlin/HugeCTR) ([fork](https://github.com/AMD-Ecosystem/HugeCTR/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [icicle](https://github.com/ingonyama-zk/icicle) ([fork](https://github.com/AMD-Ecosystem/icicle/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#1048](https://github.com/ingonyama-zk/icicle/pull/1048) |
| [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) ([fork](https://github.com/AMD-Ecosystem/Isaac-GR00T/tree/moat-port)) | 🔧 | 🔧 | 🎫 | ⏸ on hold |
| [Isaac-GR00T-n1.7](https://github.com/NVIDIA/Isaac-GR00T) ([fork](https://github.com/AMD-Ecosystem/Isaac-GR00T/tree/release/n1.7.amd0)) | ✅ | ✅ | 🎫 | 🔵 released on the fork as `v1.7-amd0` ([branch](https://github.com/AMD-Ecosystem/Isaac-GR00T/tree/release/n1.7.amd0)) |
| [IsaacLab](https://github.com/isaac-sim/IsaacLab) ([fork](https://github.com/AMD-Ecosystem/IsaacLab/tree/moat-port)) | ✅ | ✅ | ⬜ | — |
| [jitCast](https://github.com/beestream-ai/jitCast) | ⬜ | ⬜ | ⬜ | — |
| [jitllm](https://github.com/beehive-lab/jitllm) ([fork](https://github.com/AMD-Ecosystem/jitllm/tree/moat-port)) | ✅ | ✅ | ⬜ | — |
| [jitnn](https://github.com/beestream-ai/jitNN) | ⬜ | ⬜ | ⬜ | — |
| [k2](https://github.com/k2-fsa/k2) ([fork](https://github.com/AMD-Ecosystem/k2/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#1353](https://github.com/k2-fsa/k2/pull/1353) |
| [kaldi](https://github.com/kaldi-asr/kaldi) ([fork](https://github.com/AMD-Ecosystem/kaldi/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#4986](https://github.com/kaldi-asr/kaldi/pull/4986) |
| [kaldifeat](https://github.com/csukuangfj/kaldifeat) ([fork](https://github.com/AMD-Ecosystem/kaldifeat/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#124](https://github.com/csukuangfj/kaldifeat/pull/124) |
| [kaolin](https://github.com/NVIDIAGameWorks/kaolin) ([fork](https://github.com/AMD-Ecosystem/kaolin/tree/moat-port)) | 🔧 | 🔧 | ⬜ | — |
| [keops](https://github.com/getkeops/keops) ([fork](https://github.com/AMD-Ecosystem/keops/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#454](https://github.com/getkeops/keops/pull/454) |
| [KittenGpuLBVH](https://github.com/jerry060599/KittenGpuLBVH) ([fork](https://github.com/AMD-Ecosystem/KittenGpuLBVH/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#5](https://github.com/jerry060599/KittenGpuLBVH/pull/5) |
| [knowhere](https://github.com/zilliztech/knowhere) ([fork](https://github.com/AMD-Ecosystem/knowhere/tree/moat-port)) | ⬜ | 🔧 | 🎫 | — |
| [koboldcpp](https://github.com/LostRuins/koboldcpp) ([fork](https://github.com/AMD-Ecosystem/koboldcpp/tree/moat-port)) | ✅ | ✅ | ⬜ | — |
| [LC-framework](https://github.com/burtscher/LC-framework) ([fork](https://github.com/AMD-Ecosystem/LC-framework/tree/hip-followup)) | ✅ | ✅ | ✅ | 🟣 [#3](https://github.com/burtscher/LC-framework/pull/3) |
| [lc0](https://github.com/LeelaChessZero/lc0) ([fork](https://github.com/AMD-Ecosystem/lc0/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#2420](https://github.com/LeelaChessZero/lc0/pull/2420) |
| [LEAP](https://github.com/llnl/LEAP) ([fork](https://github.com/AMD-Ecosystem/LEAP/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#216](https://github.com/llnl/LEAP/pull/216) |
| [libSGM](https://github.com/fixstars/libSGM) ([fork](https://github.com/AMD-Ecosystem/libSGM/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#89](https://github.com/fixstars/libSGM/pull/89) |
| [libuipc](https://github.com/spiriMirror/libuipc) ([fork](https://github.com/AMD-Ecosystem/libuipc/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [LichtFeld-Studio](https://github.com/MrNeRF/LichtFeld-Studio) ([fork](https://github.com/AMD-Ecosystem/LichtFeld-Studio/tree/moat-port)) | 🔄 | ✅ | 🔄 | ⏸ on hold |
| [LiteGS](https://github.com/MooreThreads/LiteGS) ([fork](https://github.com/AMD-Ecosystem/LiteGS/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#28](https://github.com/MooreThreads/LiteGS/pull/28) |
| [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) ([fork](https://github.com/AMD-Ecosystem/LivePortrait/tree/moat-port)) | ✅ | ✅ | ✅ | — |
| [llm-awq](https://github.com/mit-han-lab/llm-awq) ([fork](https://github.com/AMD-Ecosystem/llm-awq/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#354](https://github.com/mit-han-lab/llm-awq/pull/354) |
| [llm.c](https://github.com/karpathy/llm.c) ([fork](https://github.com/AMD-Ecosystem/llm.c/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#854](https://github.com/karpathy/llm.c/pull/854) |
| [llmq](https://github.com/IST-DASLab/llmq) | 🚫 | — | — | ⚪ not-portable |
| [lmdeploy](https://github.com/InternLM/lmdeploy) ([fork](https://github.com/AMD-Ecosystem/lmdeploy/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [LTX-2](https://github.com/Lightricks/LTX-2) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [mahout](https://github.com/apache/mahout) ([fork](https://github.com/AMD-Ecosystem/mahout/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#1399](https://github.com/apache/mahout/pull/1399) |
| [marian-dev](https://github.com/marian-nmt/marian-dev) ([fork](https://github.com/AMD-Ecosystem/marian-dev/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#1043](https://github.com/marian-nmt/marian-dev/pull/1043) |
| [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) ([fork](https://github.com/AMD-Ecosystem/MASt3R-SLAM/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#144](https://github.com/rmurai0610/MASt3R-SLAM/pull/144) |
| [Matrix-Game](https://github.com/SkyworkAI/Matrix-Game) ([fork](https://github.com/AMD-Ecosystem/Matrix-Game/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#100](https://github.com/SkyworkAI/Matrix-Game/pull/100) |
| [mcx](https://github.com/fangq/mcx) ([fork](https://github.com/AMD-Ecosystem/mcx/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#264](https://github.com/fangq/mcx/pull/264) |
| [metaeuk](https://github.com/soedinglab/metaeuk) ([fork](https://github.com/AMD-Ecosystem/metaeuk/tree/moat-port)) | ✅ | ✅ | ✅ | ⏸ on hold |
| [mHC.cu](https://github.com/AndreSlavescu/mHC.cu) ([fork](https://github.com/AMD-Ecosystem/mHC.cu/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#10](https://github.com/AndreSlavescu/mHC.cu/pull/10) |
| [minibwa](https://github.com/lh3/minibwa) | ⬜ | ⬜ | ⬜ | ⚪ declined |
| [minimap2](https://github.com/lh3/minimap2) | ⬜ | ⬜ | ⬜ | ⚪ declined |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) ([fork](https://github.com/AMD-Ecosystem/mistral.rs/tree/moat-port)) | ⬜ | 🔧 | 🔧 | — |
| [MMseqs2](https://github.com/soedinglab/MMseqs2) ([fork](https://github.com/AMD-Ecosystem/MMseqs2/tree/moat-gpu-coverage-v2)) | ✅ | ✅ | 🎫 | 🟣 [#1174](https://github.com/soedinglab/MMseqs2/pull/1174) via [21691c1f7](https://github.com/soedinglab/MMseqs2/commit/21691c1f7f7b5743feb80e237c20440a60075fcf) |
| [MONAI](https://github.com/Project-MONAI/MONAI) ([fork](https://github.com/AMD-Ecosystem/MONAI/tree/moat-port)) | ✅ | ✅ | ⬜ | — |
| [MONAILabel](https://github.com/Project-MONAI/MONAILabel) ([fork](https://github.com/AMD-Ecosystem/MONAILabel/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [MPPI-Generic](https://github.com/ACDSLab/MPPI-Generic) ([fork](https://github.com/AMD-Ecosystem/MPPI-Generic/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#37](https://github.com/ACDSLab/MPPI-Generic/pull/37) |
| [mumax3](https://github.com/mumax/3) ([fork](https://github.com/AMD-Ecosystem/mumax3/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#400](https://github.com/mumax/3/pull/400) |
| [mumax3-3.12](https://github.com/mumax/3) ([fork](https://github.com/AMD-Ecosystem/mumax3/tree/release/3.12.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v3.12-amd0` ([branch](https://github.com/AMD-Ecosystem/mumax3/tree/release/3.12.amd0)) |
| [ninfer](https://github.com/Neroued/ninfer) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [ntransformer](https://github.com/xaskasdf/ntransformer) ([fork](https://github.com/AMD-Ecosystem/ntransformer/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#15](https://github.com/xaskasdf/ntransformer/pull/15) |
| [nunchaku](https://github.com/nunchux-ai/nunchaku) ([fork](https://github.com/AMD-Ecosystem/nunchaku/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [nvblox](https://github.com/nvidia-isaac/nvblox) | ⬜ | ⬜ | ⬜ | ⚖️ license-restricted -- gap-matrix intake 2026-11-10: proprietary files |
| [nvdiffrec](https://github.com/NVlabs/nvdiffrec) | ⬜ | ⬜ | ⬜ | ⚖️ license-restricted -- Jeff Daily decided 2026-11-04: decline, license-blocked |
| [NVFlare](https://github.com/NVIDIA/NVFlare) ([fork](https://github.com/AMD-Ecosystem/NVFlare/tree/moat-port)) | ⬜ | ⬜ | 🎫 | — |
| [nvImageCodec](https://github.com/NVIDIA/nvImageCodec) | ⬜ | ⬜ | ⬜ | ⚪ not-a-target |
| [OCTproZ](https://github.com/spectralcode/OCTproZ) ([fork](https://github.com/AMD-Ecosystem/OCTproZ/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#31](https://github.com/spectralcode/OCTproZ/pull/31) |
| [ohm](https://github.com/csiro-robotics/ohm) ([fork](https://github.com/AMD-Ecosystem/ohm/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#10](https://github.com/csiro-robotics/ohm/pull/10) |
| [oidn](https://github.com/RenderKit/oidn) ([fork](https://github.com/AMD-Ecosystem/oidn/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#307](https://github.com/RenderKit/oidn/pull/307) |
| [oneflow](https://github.com/Oneflow-Inc/oneflow) ([fork](https://github.com/AMD-Ecosystem/oneflow/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#10697](https://github.com/Oneflow-Inc/oneflow/pull/10697) |
| [op43dgs](https://github.com/LetianHuang/op43dgs) ([fork](https://github.com/AMD-Ecosystem/op43dgs/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#15](https://github.com/LetianHuang/op43dgs/pull/15) |
| [Open3D](https://github.com/isl-org/Open3D) ([fork](https://github.com/AMD-Ecosystem/Open3D/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#7509](https://github.com/isl-org/Open3D/pull/7509) |
| [Open3D-0.20](https://github.com/isl-org/Open3D) ([fork](https://github.com/AMD-Ecosystem/Open3D/tree/release/0.20.0.amd0)) | 🔧 | 🔧 | 🔧 | — fork release line; no upstream pull request |
| [opencv](https://github.com/opencv/opencv) ([fork](https://github.com/AMD-Ecosystem/opencv/tree/moat-port)) | 🎫 | 🚫 | 🎫 | 🟢 [#29285](https://github.com/opencv/opencv/pull/29285) |
| [opencv_contrib](https://github.com/opencv/opencv_contrib) ([fork](https://github.com/AMD-Ecosystem/opencv_contrib/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#4147](https://github.com/opencv/opencv_contrib/pull/4147) |
| [openMVS](https://github.com/cdcseacave/openMVS) ([fork](https://github.com/AMD-Ecosystem/openMVS/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [openpi](https://github.com/Physical-Intelligence/openpi) ([fork](https://github.com/AMD-Ecosystem/openpi/tree/moat-port)) | 🔧 | 🔧 | 🎫 | — |
| [PhoenixOS](https://github.com/SJTU-IPADS/PhoenixOS) | 🚫 | ⬜ | ⬜ | ⏸ on hold |
| [physicsnemo](https://github.com/NVIDIA/physicsnemo) ([fork](https://github.com/AMD-Ecosystem/physicsnemo/tree/moat-port)) | ✅ | ✅ | 🎫 | — |
| [PhysX](https://github.com/NVIDIA-Omniverse/PhysX) ([fork](https://github.com/AMD-Ecosystem/PhysX/tree/moat-port)) | ✅ | ✅ | ⬜ | — |
| [plumed2](https://github.com/plumed/plumed2) ([fork](https://github.com/AMD-Ecosystem/plumed2/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟣 [#1648](https://github.com/plumed/plumed2/pull/1648) via [#1677](https://github.com/plumed/plumed2/pull/1677) |
| [plvs](https://github.com/luigifreda/plvs) ([fork](https://github.com/AMD-Ecosystem/plvs/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#60](https://github.com/luigifreda/plvs/pull/60) |
| [Pointcept](https://github.com/Pointcept/Pointcept) ([fork](https://github.com/AMD-Ecosystem/Pointcept/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#628](https://github.com/Pointcept/Pointcept/pull/628) |
| [popsift](https://github.com/alicevision/popsift) ([fork](https://github.com/AMD-Ecosystem/popsift/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#186](https://github.com/alicevision/popsift/pull/186) |
| [prismatic](https://github.com/prism-em/prismatic) ([fork](https://github.com/AMD-Ecosystem/prismatic/tree/moat-port)) | ✅ | ✅ | ✅ | 🔴 [#122](https://github.com/prism-em/prismatic/pull/122) |
| [ProtoMotions](https://github.com/NVlabs/ProtoMotions) ([fork](https://github.com/AMD-Ecosystem/ProtoMotions/tree/moat-port)) | 🔧 | 🔧 | 🔧 | — |
| [pyg-lib](https://github.com/pyg-team/pyg-lib) ([fork](https://github.com/AMD-Ecosystem/pyg-lib/tree/moat-port)) | ⬜ | 🔧 | 🔧 | — |
| [pytorch3d](https://github.com/facebookresearch/pytorch3d) | ✅ | ✅ | ✅ | 🟣 [#2039](https://github.com/facebookresearch/pytorch3d/pull/2039) |
| [pytorch_geometric](https://github.com/pyg-team/pytorch_geometric) | ⬜ | ⬜ | ⬜ | ⚪ other |
| [qrack](https://github.com/unitaryfoundation/qrack) ([fork](https://github.com/AMD-Ecosystem/qrack/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#1045](https://github.com/unitaryfoundation/qrack/pull/1045) |
| [Quest](https://github.com/mit-han-lab/Quest) ([fork](https://github.com/AMD-Ecosystem/Quest/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#34](https://github.com/mit-han-lab/Quest/pull/34) |
| [QUICK](https://github.com/merzlab/QUICK) ([fork](https://github.com/AMD-Ecosystem/QUICK/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟣 [#521](https://github.com/merzlab/QUICK/pull/521) |
| [rl](https://github.com/pytorch/rl) ([fork](https://github.com/AMD-Ecosystem/rl/tree/moat-port)) | ✅ | ✅ | ✅ | — |
| [rmagine](https://github.com/uos/rmagine) ([fork](https://github.com/AMD-Ecosystem/rmagine/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#25](https://github.com/uos/rmagine/pull/25) |
| [rmcl](https://github.com/uos/rmcl) ([fork](https://github.com/AMD-Ecosystem/rmcl/tree/moat-port)) | ✅ | ✅ | 🎫 | — |
| [RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC) | ⬜ | ⬜ | ⬜ | ⚖️ license-restricted -- gap-matrix intake 2026-11-10: NVIDIA proprietary licence |
| [RWKV-CUDA](https://github.com/BlinkDL/RWKV-CUDA) ([fork](https://github.com/AMD-Ecosystem/RWKV-CUDA/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#23](https://github.com/BlinkDL/RWKV-CUDA/pull/23) |
| [RXMesh](https://github.com/owensgroup/RXMesh) ([fork](https://github.com/AMD-Ecosystem/RXMesh/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#73](https://github.com/owensgroup/RXMesh/pull/73) |
| [SCAMP](https://github.com/zpzim/SCAMP) ([fork](https://github.com/AMD-Ecosystem/SCAMP/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#145](https://github.com/zpzim/SCAMP/pull/145) |
| [slime](https://github.com/THUDM/slime) ([fork](https://github.com/AMD-Ecosystem/slime/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [SpargeAttn](https://github.com/thu-ml/SpargeAttn) | 🚫 | — | — | ⚪ not-portable |
| [spconv](https://github.com/traveller59/spconv) ([fork](https://github.com/AMD-Ecosystem/spconv/tree/moat-port)) | ✅ | ✅ | ✅ | — |
| [spconv_cpp](https://github.com/autowarefoundation/spconv_cpp) ([fork](https://github.com/AMD-Ecosystem/spconv_cpp/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [splatad](https://github.com/carlinds/splatad) ([fork](https://github.com/AMD-Ecosystem/splatad/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#24](https://github.com/carlinds/splatad/pull/24) |
| [sppark](https://github.com/supranational/sppark) ([fork](https://github.com/AMD-Ecosystem/sppark/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#82](https://github.com/supranational/sppark/pull/82) |
| [stdgpu](https://github.com/stotko/stdgpu) ([fork](https://github.com/AMD-Ecosystem/stdgpu/tree/moat-port)) | ✅ | ✅ | 🔄 | 🟣 [#484](https://github.com/stotko/stdgpu/pull/484) |
| [Stiff-GIPC](https://github.com/KemengHuang/Stiff-GIPC) ([fork](https://github.com/AMD-Ecosystem/Stiff-GIPC/tree/moat-port)) | 🔧 | ⬜ | ⬜ | — |
| [symforce](https://github.com/symforce-org/symforce) ([fork](https://github.com/AMD-Ecosystem/symforce/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#465](https://github.com/symforce-org/symforce/pull/465) |
| [TIGRE](https://github.com/CERN/TIGRE) ([fork](https://github.com/AMD-Ecosystem/TIGRE/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#747](https://github.com/CERN/TIGRE/pull/747) via [#1001](https://github.com/CERN/TIGRE/pull/1001) |
| [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) | ⬜ | ⬜ | ⬜ | ⚖️ license-restricted -- gap-matrix intake 2026-11-10: for now: NVIDIA source licence restrictions |
| [tiny-vllm](https://github.com/jmaczan/tiny-vllm) ([fork](https://github.com/AMD-Ecosystem/tiny-vllm/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#2](https://github.com/jmaczan/tiny-vllm/pull/2) |
| [torch-linear-assignment](https://github.com/ivan-chai/torch-linear-assignment) ([fork](https://github.com/AMD-Ecosystem/torch-linear-assignment/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟢 [#31](https://github.com/ivan-chai/torch-linear-assignment/pull/31) |
| [torchcodec](https://github.com/meta-pytorch/torchcodec) | ⬜ | ⬜ | ⬜ | ⚪ duplicate |
| [TornadoVM](https://github.com/beehive-lab/TornadoVM) ([fork](https://github.com/AMD-Ecosystem/TornadoVM/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#1327](https://github.com/beehive-lab/TornadoVM/pull/1327) |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) ([fork](https://github.com/AMD-Ecosystem/TRELLIS.2/tree/moat-port)) | ⬜ | 🔧 | ⬜ | — |
| [tsne-cuda](https://github.com/CannyLab/tsne-cuda) ([fork](https://github.com/AMD-Ecosystem/tsne-cuda/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#145](https://github.com/CannyLab/tsne-cuda/pull/145) |
| [TTT3R](https://github.com/Inception3D/TTT3R) ([fork](https://github.com/AMD-Ecosystem/TTT3R/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#31](https://github.com/Inception3D/TTT3R/pull/31) |
| [TurboFNO](https://github.com/shixun404/TurboFNO) ([fork](https://github.com/AMD-Ecosystem/TurboFNO/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟣 [#4](https://github.com/shixun404/TurboFNO/pull/4) |
| [unified-cache-management](https://github.com/ModelEngine-Group/unified-cache-management) ([fork](https://github.com/AMD-Ecosystem/unified-cache-management/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#1021](https://github.com/ModelEngine-Group/unified-cache-management/pull/1021) |
| [Velvet](https://github.com/vitalight/Velvet) ([fork](https://github.com/AMD-Ecosystem/Velvet/tree/moat-port)) | 🎫 | ✅ | ✅ | 🟢 [#9](https://github.com/vitalight/Velvet/pull/9) |
| [visionaray](https://github.com/szellmann/visionaray) ([fork](https://github.com/AMD-Ecosystem/visionaray/tree/moat-port)) | ✅ | ✅ | ✅ | 🟣 [#51](https://github.com/szellmann/visionaray/pull/51) |
| [Wan2.2](https://github.com/Wan-Video/Wan2.2) ([fork](https://github.com/AMD-Ecosystem/Wan2.2/tree/moat-port)) | 🔧 | 🔧 | 🎫 | — |
| [warp](https://github.com/NVIDIA/warp) ([fork](https://github.com/AMD-Ecosystem/warp/tree/moat-port)) | ⬜ | ⬜ | ⬜ | — |
| [warp-1.14](https://github.com/NVIDIA/warp) ([fork](https://github.com/AMD-Ecosystem/warp/tree/release/1.14.0.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v1.14.0+rocm10.2.0` ([branch](https://github.com/AMD-Ecosystem/warp/tree/release/1.14.0.amd0)) |
| [warp-1.15](https://github.com/NVIDIA/warp) ([fork](https://github.com/AMD-Ecosystem/warp/tree/release/1.15.0.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v1.15.0+rocm10.2.0` ([branch](https://github.com/AMD-Ecosystem/warp/tree/release/1.15.0.amd0)) |
| [warp-1.16](https://github.com/NVIDIA/warp) ([fork](https://github.com/AMD-Ecosystem/warp/tree/release/1.16.1.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v1.16.1-amd0` ([branch](https://github.com/AMD-Ecosystem/warp/tree/release/1.16.1.amd0)) |
| [warp-1.17](https://github.com/NVIDIA/warp) ([fork](https://github.com/AMD-Ecosystem/warp/tree/release/1.17.0.amd0)) | ✅ | ✅ | ✅ | 🔵 released on the fork as `v1.17.0-amd0` ([branch](https://github.com/AMD-Ecosystem/warp/tree/release/1.17.0.amd0)) |
| [warp-1.18](https://github.com/NVIDIA/warp) ([fork](https://github.com/AMD-Ecosystem/warp/tree/release/1.18.0.amd0)) | 🔧 | 🔧 | 🔧 | — fork release line; no upstream pull request |
| [wenet](https://github.com/wenet-e2e/wenet) ([fork](https://github.com/AMD-Ecosystem/wenet/tree/rocm-support)) | ✅ | ✅ | 🎫 | 🟣 [#2831](https://github.com/wenet-e2e/wenet/pull/2831) |
| [world_engine](https://github.com/Overworldai/world_engine) | ⬜ | ⬜ | ⬜ | ⚖️ license-restricted -- gap-matrix intake follow-up 2026-11-12: GPL-3 |
| [yalm](https://github.com/andrewkchan/yalm) ([fork](https://github.com/AMD-Ecosystem/yalm/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#12](https://github.com/andrewkchan/yalm/pull/12) |
| [YarnBall](https://github.com/jerry060599/YarnBall) ([fork](https://github.com/AMD-Ecosystem/YarnBall/tree/moat-port)) | ✅ | ✅ | ✅ | 🟢 [#5](https://github.com/jerry060599/YarnBall/pull/5) |
| [ZhiLight](https://github.com/zhihu/ZhiLight) ([fork](https://github.com/AMD-Ecosystem/ZhiLight/tree/moat-port)) | ✅ | ✅ | 🎫 | 🟣 [#81](https://github.com/zhihu/ZhiLight/pull/81) |
<!-- MOAT:TABLE:END -->

## Layout

See [VISUAL.md](VISUAL.md) for a diagram walkthrough of everything above, `projects/README.md` for the per-project files, the `cuda-to-rocm` skill for porting strategy and fault classes, and `AGENTS.md` for how either supported agent harness drives the pipeline.
