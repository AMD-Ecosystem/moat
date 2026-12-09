# oidn notes

## Intake screen (2026-11-05)

Source of the lead: third-party "AMD AI Software Gap Matrix", entry "Intel Open Image Denoise", verdict partial, AMD path upstream. Screened against `RenderKit/oidn` default branch (shallow clone with submodules, latest release v2.5.1 of 2026-08-18, last push 2026-10-05; active, not archived, 2.1k stars).

### Licence

`python3 utils/licenses.py check RenderKit/oidn` -> Apache-2.0, tier 1 (LICENSE.txt). `scan-nvidia agent_space/oidn-screen` (with submodules): 15 hits, all under `external/cutlass/python/CuTeDSL/` (the NVIDIA CuTe DSL Python package inside the vendored NVIDIA/cutlass submodule). OIDN's CUDA device uses only CUTLASS C++ headers; the HIP device uses Composable Kernel (`external/composable_kernel`, MIT) and never touches cutlass. No hit in OIDN's own tree.

### Existing AMD support: upstream, maintained, with prebuilt binaries

- `devices/hip/` is a first-class upstream HIP backend (`OIDN_DEVICE_HIP`), maintained by the Intel OIDN team (atafra), using Composable Kernel convolutions: `ck_conv_dl.cpp` (RDNA2 dot path) and `ck_conv_wmma.cpp` (RDNA3/3.5/4 WMMA path).
- Supported archs (`hip_device.cpp` `getArch`): DL = gfx1030/1031/1032/1034/1035/1036; WMMA = gfx1100/1101/1102/1103/1150/1151/1152/1200/1201. README: "AMD GPUs with RDNA 2, RDNA 3, RDNA 3.5, and RDNA 4 architectures". gfx1033 is compiled but deliberately not enabled (CK lacks it, per atafra on #267).
- ROCm requirement: HIP SDK / ROCm 6.4.2 or newer; driver Adrenalin 25.30.02.01+ (Windows) or Radeon Software for Linux 25.30.1+.
- Prebuilt binaries: `scripts/build.py` full/package builds pass `-D OIDN_DEVICE_HIP=ON` for every non-macOS x86_64 package, so the release `oidn-<ver>.x86_64.linux.tar.gz` and `oidn-<ver>.x64.windows.zip` ship the HIP device for both Linux and Windows.
- AMD already works upstream directly: PR #267 (Richard Geslot, AMD) added gfx1031-1036 and gfx1150/1151; atafra merged it as 5a962dc (Aug 2025). The CHANGELOG then records RDNA 3.5 gfx1152 and RDNA4 support. PR #288 (external semaphore for HIP, merged May 2026) shows upstream takes HIP contributions.
- No AMD-Ecosystem, ROCm or GPUOpen fork or separately named project found (`gh search repos oidn --owner ...`). No open upstream PR or issue for CDNA / Instinct (searched cdna, mi300, mi250, gfx90a, gfx942, gfx908, instinct). Open HIP issues (#218, #262, #268) are build/user questions on unsupported or misconfigured GPUs, not missing ports.

### What "partial" means: CDNA (Instinct) only

The one AMD family not covered is CDNA (gfx908/gfx90a/gfx942/gfx950). That is not a missing port of CUDA code; it would be new feature work in an upstream-owned backend:
- The HIP backend is wave32-only by design: `devices/hip/CMakeLists.txt` compiles with `-mcumode -mno-wavefrontsize64`, and shared kernels in `devices/gpu/` (e.g. `gpu_input_process.h`) assume subgroup size relates to channel count. CDNA is wave64-only.
- CDNA has neither WMMA nor the RDNA2 dot path; it needs a new Composable Kernel XDL/MFMA convolution instantiation (a third `ck_conv_*.cpp`), plus tuning.
- OIDN's audience is rendering (Blender Cycles, renderers on workstation/consumer GPUs); the README targets "laptops to workstations and compute nodes". Instinct render-farm demand exists but no upstream user has asked for it.

### Recommendation

Decline, SKIP_REASON `already-supported`. OIDN ships a maintained upstream HIP backend covering every RDNA2/3/3.5/4 GPU, with prebuilt Linux and Windows binaries, and AMD contributes to it directly. There is no CUDA-to-HIP port to do. The CDNA gap is a feature addition (wave64 + MFMA conv path) to Intel's backend, not a narrow arch-list addition, and MOAT's wave64 gate could only be met by building that feature.

### Question for jeff

Should MOAT take up CDNA (gfx90a/gfx942/gfx950) support for OIDN's upstream HIP backend as a feature project? It needs a wave64 build of the HIP device, a Composable Kernel XDL/MFMA convolution path alongside the existing DL and WMMA ones, and fixes to the shared `devices/gpu` kernels' subgroup-size assumptions; upstream (Intel, atafra) accepts HIP PRs but has never been asked for Instinct support, and AMD's rendering team (Richard Geslot) already contributes RDNA support there. My default is decline `already-supported`.

## Ruling: validation project (Jeff Daily, 2026-11-10)

Jeff Daily overrode the intake decline: oidn becomes a validation project. Validate upstream's HIP device (devices/hip). Validate on every required gate (wave64, wave32, Windows) and fix what breaks; the fixes go on `moat-port` of a new AMD-Ecosystem fork. A person creates that fork, never an agent; the project waits in `awaiting-fork` until it exists, then `release-forks` moves it to `screened` for the planner.


## Planner (linux-gfx90a, 2026-11-20)

### Decisions needed from Jeff before a porter starts

**Q1 (blocking): scope and delivery, given upstream PR #302.** On 2026-11-06, the day after intake, `wensongc` (GitHub profile: AMD) opened https://github.com/RenderKit/oidn/pull/302, "HIP: add CDNA4 gfx950 (AMD Instinct MI350) support". It is open and mergeable, with no reviews. It has one commit, 75bc1d936d, on top of `master` 6602ee2 (= our fork's `master`). It adds a CK XDL/MFMA convolution TU for gfx950 only, which the author tested on MI350X; RDNA was only compiled, and Windows was not built. Plain HIP-on-master cannot meet the wave64 gate at all (no CDNA target is enabled). The `wave64` waiver criterion in `config/arches.toml` (GPU work inseparable from a graphics pipeline) does not fit OIDN, which is pure compute. Options:
- **A (recommended):** base `moat-port` on #302's head, generalise its gfx950-only CDNA path to gfx90a (MI200) and gfx942 (MI300) with a tile valid there, and validate on gfx90a, gfx942, gfx950, RDNA and Windows, fixing what breaks. Deliver by coordinating with wensongc (our commits onto his PR branch, or a follow-up PR after #302 merges), never a competing PR. You or someone at AMD would need to contact him; any comment on #302 is upstream-visible and is yours to approve.
- **B (smallest):** base `moat-port` on #302's head with no extension. wave64 is met on gfx950 (mi355 host), wave32 and Windows on RDNA. Fix only what breaks. gfx90a/gfx942 stay unsupported by design and get `set-blocked`. Delivery is the same coordination, limited to fixes.
- **C (not recommended):** an independent CDNA port from `master` that ignores #302. That would be a second, competing AMD PR.
- If you would rather wait for #302 to merge first, the project needs a `set-hold` until then.

**Q2: gfx908 (MI100).** The pinned CK supports XDL there, but there is no fleet hardware to validate it. Default: do not enable it.

**Q3: `fork_default_branch` is wrong.** The record says `main`. Both the fork and upstream use `master` (`main` does not exist on AMD-Ecosystem/oidn). Per `moatlib.set_base_branch` this is a person's ruling: `python3 utils/moatlib.py set-base-branch oidn master --by <you>`. Until then, `jargon.py --port`, review-PR base and `pr-ready` all resolve against a branch that does not exist.

**Q4: weights submodule.** `.gitmodules` has `url = ../oidn-weights.git`. On the fork that resolves to AMD-Ecosystem/oidn-weights, which does not exist, and the real repository stores `*.tza` in Git LFS. Default: validators override locally (`git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `git lfs install`) and `.gitmodules` stays untouched. The alternative is for you to create an AMD-Ecosystem/oidn-weights mirror.

**Q5: training scripts scoped out.** `training/` is PyTorch only (`'cuda'` device strings, `torch.distributed` NCCL backend), so a ROCm PyTorch runs it unchanged and there is nothing to port. Your 2026-11-10 ruling scopes the work to `devices/hip`. surface.json records `python:training` as scoped out on that basis. Say if you want a ROCm training smoke run as well.

### Findings

- Build: `cmake` (recorded). The HIP device is a native HIP backend (no hipify and no compat header), built as an ExternalProject with ROCm `clang++` (`devices/CMakeLists.txt:91-185`, `devices/hip/CMakeLists.txt`). `GPU_TARGETS` is a hard-coded `CACHE INTERNAL` list of 19 RDNA/GCN-APU targets. #302 adds `OIDN_HIP_TARGETS` to override it.
- Correction to the intake screen: only `ck_conv_wmma.cpp` is compiled `-mcumode -mno-wavefrontsize64`, not the whole backend. The shared `devices/gpu` kernels use the runtime `warpSize` and need only `warpSize % dstPaddedC == 0`, which holds for 64 with `tensorBlockC` 8 or 32. Reading the code, nothing in `devices/gpu`, `core/kernel.h` or `common/platform.h` is wave32-only, and #302's gfx950 `oidnTest` pass agrees.
- The CK submodule pin (3e6d21adeb33, 2025-04-09) already has `device_grouped_conv_fwd_multiple_abd_xdl_cshuffle{,_v3}.hpp` and defines `__gfx9__` for gfx908/90a/942/950, so CDNA needs no CK bump.
- #302 design points the reviewer should check (plan.md risks 2-4): `#define warpSize 64` in the MFMA TU is safe only while that TU builds solely for wave64 targets. `DL_KERNELS;CK_USE_WMMA` became per-source, so CK headers see different macros in different TUs. Its tile uses AK1=BK1=16 (gfx950 double-rate MFMA), and `newHIPConv` picks tiles by cost without calling `isSupported()`.
- Upstream `scripts/test.py` image regression needs Intel's private baseline repository (`OIDN_VALIDATION_REPO`). The plan substitutes a CPU-device differential through `oidnDenoise -r ref.pfm`.
- Upstream re-check 2026-11-20: no other CDNA/Instinct PR or issue. `devel` is 3 commits ahead of `master` and touches no HIP/GPU file.
- surface.json: generated floor (12 CUDA files, 27 components), plus 6 added components the scan cannot see: the three apps built through the `oidn_add_app` macro (oidnTest, oidnDenoise, oidnBenchmark), `python:training`, `feature:hip-cdna-conv`, and `platform:windows-hip`. The other vendors' backends (CUDA, curtn, SYCL, Metal, BNNS) and training are scoped out with reasons. The CUDA files in the census are the NVIDIA backend, not port surface.

## Rulings on the planner's questions (Jeff Daily, 2026-11-23)

- Q1 (scope and delivery, given RenderKit/oidn PR 302): **A**. Base `moat-port` on PR 302's head, generalise its gfx950-only CDNA path to gfx90a and gfx942, validate on gfx90a, gfx942, gfx950, RDNA and Windows, fix what breaks. Delivery is by coordinating with the PR's author, never a competing PR; Jeff contacts the author himself. Nothing is posted on PR 302 by an agent.
- Q2 (gfx908): not enabled. Jeff has no MI100 fleet host; he is asking for one but the port does not wait for it.
- Q3 (base branch): yes. `set-base-branch oidn master --by jeffdaily` was run on 2026-11-23.
- Q4 (weights submodule): no AMD-Ecosystem/oidn-weights mirror will be created. Validators override the submodule URL locally; `.gitmodules` stays untouched.
- Q5 (training): Jeff wants a ROCm training smoke run. `python:training` is therefore not scoped out: it needs no source port unless the smoke run finds a fault, but a short training run on ROCm PyTorch (and inference with the result) is part of the evidence on the Linux gates.
- Standing ruling of the same day: Windows laptop GPU runs go last across all ports. The Windows validation is queued, not started.

## Porter (linux-gfx950, 2026-11-23)

### Questions for a person (nothing below waits on them)

**P1: CMake option naming for the CDNA targets (coordination with the PR 302 author).** I kept the author's `OIDN_HIP_GFX950` option with its meaning unchanged, and gfx90a/gfx942 are probed and built whenever the compiler accepts them, with no option of their own (opt-out only by setting `OIDN_HIP_TARGETS`). Options: (a) keep as is (implemented; smallest delta on his commit); (b) one `OIDN_HIP_CDNA` option for all three, renaming his; (c) one option per target (`OIDN_HIP_GFX90A`, `OIDN_HIP_GFX942`). This is a naming choice for whoever talks to wensongc; a change is a small follow-up commit.

**P2: fork GitHub default branch.** Jeff's standing rule says every AMD-Ecosystem fork of a MOAT project has `moat-port` as its GitHub default branch. `moat-port` now exists on AMD-Ecosystem/oidn (pushed in this round); the GitHub default is still `master`. Changing it is a GitHub settings write that a fleet worker may not make. The recorded `fork_default_branch` stays `master`.

**P3: the commit-message gate flags PR 302's commit, which the ruling keeps verbatim.** A full `python3 utils/check.py` (and `moatlib.py audit-commits`) exits 1 with four findings on 75bc1d9 (wensongc): no `[ROCm]` prefix although the diff is ROCm-specific, no AI disclosure, no Test Plan, a Co-Authored-By trailer. Our commit 06bdc4c passes. The pre-push hook runs `check.py --fast`, which skips this gate, so nothing was blocked in this round, but every host with a fork clone will see the gate fail until a person rules. Options: (a) a trunk tooling change that exempts commits authored outside our team when a ruling keeps them (e.g. a per-project list of foreign shas in the record); (b) rewrite or squash his commit (contradicts the 2026-11-23 ruling and breaks coordination with the author); (c) leave the gate red for oidn, since delivery goes through his PR and not through our publish path. I did not change any tooling (trunk work, and the choice is a person's).

**P4 (information for the reviewer): PR 302's commit carries a `Co-authored-by: Cursor <cursoragent@cursor.com>` trailer.** Kept verbatim per the ruling (his commit stays as he wrote it). Our commit has no trailer and discloses the agent in prose.

### Toolchain and build (exact)

- ROCm 10.2.0 TheRock SDK and ROCm PyTorch installed into the job venv from the stable index: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" "torch[device-gfx950]==2.15.0+rocm10.2.0"`. `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. `ROCM_PATH=$(rocm-sdk path --root)` (`.../site-packages/_rocm_sdk_devel`), `PATH` and `LD_LIBRARY_PATH` prepended with its `bin`/`lib`. (The older indices stop early: `repo.amd.com/rocm/whl/gfx950-dcgpu` at 7.13, `repo.amd.com/rocm/whl-multi-arch` at 7.14.1, `nightly.repo.amd.com/rocm/whl-next` has 10.2/10.3 nightlies only; the 10.2.0 release is on `stable.repo.amd.com/rocm/whl-next/`.)
- ISPC: OIDN's CPU device needs ISPC >= 1.30 (1.28 is refused by `cmake/oidn_ispc.cmake`). Used the ispc v1.32.0 Linux release tarball under the job directory. oneTBB 2021.11 from the image.
- Fork clone: `git clone https://github.com/AMD-Ecosystem/oidn src`, `git fetch https://github.com/RenderKit/oidn pull/302/head:pr302`, `git checkout -b moat-port pr302`, `moatlib.py protect-fork oidn`. Weights (Q4 ruling): `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, then in `weights/`: `git lfs install --local --skip-repo && git lfs pull` (real `.tza`, e.g. rt_alb.tza 1830792 bytes). `.gitmodules` untouched. `git lfs install --local` in the fork root refuses because the fork's pre-push hook already exists; `--skip-repo` installs the filters without touching hooks.
- Configure and build (default target list, i.e. what ships):
  ```
  cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
        -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
  cmake --build build -j 16
  ```
  68 s wall on this host (132 steps), 0 warnings. PR 302 as written (75bc1d9) also builds clean with ROCm 10.2 (69 s); no CK-vs-new-clang breakage (plan risk 6 did not fire).

### What changed (fork `moat-port` 06bdc4c, one commit on top of PR 302's 75bc1d9)

`[ROCm] HIP: add CDNA2/CDNA3 gfx90a and gfx942 support`:
- `devices/hip/CMakeLists.txt`: `OIDN_HIP_CDNA_TARGETS gfx90a gfx942 gfx950`; each is probed (gfx950 only if `OIDN_HIP_GFX950`), accepted ones are appended to `OIDN_HIP_TARGETS`; `ck_conv_mfma.cpp` builds for exactly the enabled CDNA targets; every CDNA target gets `--no-offload-arch` on the DL and WMMA sources. Defines: `OIDN_HIP_MFMA` plus `OIDN_HIP_GFX90A`/`GFX942`/`GFX950` per enabled target.
- `hip_device.cpp` `getArch`: gfx90a, gfx942, gfx950 -> `HIPArch::MFMA`, each under its own define, so a GPU is only reported supported when its kernels were compiled. `hip_conv.cpp` dispatch under `OIDN_HIP_MFMA`. `tensorBlockC` stays 32.
- `ck_conv_mfma.cpp`: `#error` in the device pass for any target other than gfx90a/gfx942/gfx950 (guards the `#define warpSize 64`); comments generalised.
- No new tile. PR 302's tile (256 threads, 128x64x64, AK1=BK1=16, 32x32 XDL) is reused on all three targets; see risk 4.
- Docs: README.md and doc/overview.md list CDNA 2/3/4 (Instinct MI200/MI300/MI350 series); README.md and doc/compilation.md describe `OIDN_HIP_GFX950` and the gfx90a/gfx942 behaviour (PR 302 had added the option to README.md only, which is generated from doc/; doc/compilation.md now has it too); CHANGELOG entry. The HIP build itself was already documented upstream (README "HIP device for AMD GPUs"), so no new build block.
- CUDA, SYCL, Metal, CPU backends and `devices/gpu`, `core`, `common`: untouched (diff is confined to `devices/hip/`, README.md, doc/, CHANGELOG.md).

### PR 302 design risks (plan risks 1-4), checked

1. **Wavefront width across TUs** -- verified on the built objects (`objcopy --only-section=.hip_fatbin` + `clang-offload-bundler --list`): `ck_conv_mfma.cpp.o` = gfx90a gfx942 gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA target; the shared kernels (`hip_engine.cpp.o`) carry all 22. Same check on PR 302's own build: MFMA gfx950 only, DL/WMMA no gfx950.
2. **`#define warpSize 64`** -- `ck::get_warp_size()` at the CK pin returns HIP's `warpSize`, which ROCm 7+ no longer makes constexpr, so the define is needed and is correct for any wave64-only TU. All three MFMA targets report `.wavefront_size: 64` in their code-object notes. The new `#error` fires when the TU is compiled for gfx1100 (`error: "MFMA convolutions must be compiled only for wave64 CDNA targets"`) and gfx942 still compiles. No TU emits an out-of-line host copy of `get_warp_size` (`nm -C` on all four CK objects), so the define cannot leak across TUs at link time.
3. **CK macro split across TUs** -- no ODR hazard. In the CK pin, `DL_KERNELS`/`CK_USE_WMMA` are read only by the prebuilt-instance declaration headers under `library/include/ck/library/tensor_operation_instance/` and by `config.h.in`; no OIDN TU includes those instance headers (each includes only `ck/ck.hpp`, `ck/utility/data_type.hpp` and one `device/impl/*.hpp`), and the generated `config.h` leaves `CK_USE_WMMA`/`CK_ENABLE_DL_KERNELS` undefined. The RDNA (wave32) run is still owed by the wave32 validator as runtime evidence.
4. **Tile validity on gfx90a/gfx942** -- valid by construction at the CK pin: `xdlops_gemm.hpp` `GetMfma<half_t,32,32>` selects `mfma_f32_32x32x16f16` under `__gfx950__` and `mfma_f32_32x32x8f16` otherwise, KPack 16 satisfies `KPack % k_per_blk == 0`, and `IsSupportedArgument` checks nothing arch-specific beyond `is_xdl_supported()` (gfx908/90a/942/950) and C % 4 (C is padded to 32). Disassembly of the built code objects: gfx90a 96x `v_mfma_f32_32x32x8f16`, gfx942 96x `v_mfma_f32_32x32x8_f16`, gfx950 48x `v_mfma_f32_32x32x16_f16`. Resources on all three: LDS 24768 bytes (limit 64 KiB on gfx90a/gfx942), scratch 0, VGPR spills 0, VGPRs <= 126, AGPRs 0, max workgroup 256. So no K1=8 tile was added; the single-rate path may be slower than a K1=8 tile from CK's instance list, which only a gfx90a/gfx942 benchmark can tell.

### Evidence on gfx950 (AMD Instinct MI355X, HIP_VISIBLE_DEVICES=3, ROCm 10.2.0)

GPU 3 was shared during the whole round: another container's process (50 GB VRAM) held it at 100% GFX activity. Correctness runs are unaffected; timings are not reference numbers.
- `build/oidnDenoise --ld`: Device 0 "AMD Instinct MI355X", Type HIP.
- `timeout 900 build/oidnTest --device hip`: All tests passed, 20 of 20 test cases (assertion counts 2472 and 2496 in two runs; the count varies run to run, the PR 302 build gave 2379 and 2463).
- `timeout 1800 build/oidnTest --device cpu`: All tests passed (1820 assertions in 20 test cases).
- CPU-reference image differential (`oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror), deterministic synthetic PFM inputs at 1920x1080, 1023x577, 257x129: 19 option sets x 3 sizes = **57/57 with errors=0**. Sets: RT hdr / hdr+alb+nrm / ldr+srgb+alb+nrm at -q high, balanced, fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; and on HIP only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed. avgerror 1.75e-4 to 6.9e-4 (RT/RTLightmap hdr), 1.3e-3 (RTLightmap dir). Scripts were in agent_space (gen_inputs.py, diff_run.py); they write PFM with numpy and parse `values=..., errors=..., avgerror=...`.
- GPU dispatch proof: `rocprofv3 --kernel-trace --stats` on one 1023x577 RT hdr+alb+nrm run shows 20 `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle` dispatches (16 + 4) plus the OIDN input/output/pool/upsample/autoexposure kernels.
- `build/oidnBenchmark -d hip` (informational, shared GPU): RT hdr_alb_nrm 1920x1080 2.85 ms, 3840x2160 11.98 ms, 1280x720 1.41 ms; RTLightmap 2048x2048 5.48 ms.
- Extra configurations: `-DOIDN_HIP_TARGETS=gfx90a,gfx942,gfx950` builds and `oidnTest --device hip` passes (2352 assertions); the DL/WMMA TUs then get no target and clang falls back to its default gfx906 (dead code; PR 302 has the same behaviour with a gfx950-only list). `-DOIDN_HIP_GFX950=OFF`: MFMA TU gfx90a+gfx942 only, the MI355X is not listed by `--ld` and `oidnDenoise -d hip` fails cleanly with "unsupported device type: HIP" (the unsupported-arch contract, plan risk 11). `-DOIDN_WARN_AS_ERRORS=ON`: HIP device builds clean.
- Integrity: `git -C projects/oidn/src status --porcelain` clean at 06bdc4c (build trees are ignored; CK submodule clean because PR 302 generates `ck/config.h` in the build tree).

### What remains unproven for gfx90a and gfx942 (for their validators)

Built and statically inspected here only (code objects present, correct MFMA instructions, wave64, resources within limits). Never executed. Owed on each: `oidnTest --device hip` 20/20; the CPU-reference differential (same 57 cases, regenerate inputs with any deterministic generator); a kernel trace showing the XDL conv kernels dispatch; and the benchmark for information (no K1=8 tile exists, so a slow result is a tuning question, not a failure). Specific runtime risks only those GPUs can retire: CK `IsSupportedArgument` at run time on that device (`newHIPConv` never calls `isSupported()`, so a refusal would surface as a failed launch, not a fallback); `getArch` name matching on the real `gcnArchName` (gfx90a reports e.g. `gfx90a:sramecc+:xnack-`, stripped by `getArchName`); and the single-rate MFMA numerics against CPU. Build for the default list with the recipe above; `-DOIDN_HIP_TARGETS=<gfx>` is a fast inner loop only.

### Training smoke run (Q5 ruling)

ROCm PyTorch 2.15.0+rocm10.2.0 in the job venv, OpenImageIO 3.2.2.0 and tensorboard from PyPI. Synthetic dataset (16 train, 4 valid scenes, 384x384, `_0004spp`/`_0016spp`/`_ref` x hdr/alb/nrm EXR written with OpenImageIO). From the training dir, run with cwd at a scratch directory:
```
python preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
python train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results -r smoke --epochs 20 --valid_epochs 5 --save_epochs 10
python infer.py -D data -R results -r smoke -i valid -O infer --metric psnr ssim
python export.py -R results -r smoke -o smoke.tza
oidnDenoise -d hip --hdr ... --alb ... --nrm ... -w smoke.tza -r <cpu output with the same weights>
```
- Defaults on `cuda` are mixed precision and `torch.compile(mode='reduce-overhead')`. All five steps exit 0. Training loss 0.631 -> 0.466 over 20 epochs (unseeded); epoch 1 took 15m39s (Inductor/Triton compile and MIOpen first-use tuning on a shared GPU), later epochs about 400-500 images/s. Validation never ran: 8 validation images is less than one batch of 16, so the validation loader is empty (dataset size, not a ROCm issue).
- GPU vs CPU inference with the same checkpoint (`infer.py -d cpu`): PSNR 3.8178 vs 3.8175 dB, per-pixel max abs difference <= 7.2e-5 on outputs of mean magnitude about 4.5e-3. The low PSNR is the undertrained model (40 optimizer steps, LR still in warm-up), the same on CPU.
- The weights trained on ROCm load into the HIP device: `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza`, errors=0, avgerror 7.9e-5 (1023x577 and 257x129).
- Seeded isolation (`--seed 1`, same data, 20 epochs), final training loss:
  - CPU fp32 (`-d cpu`): 0.588277 -> 0.516252
  - GPU fp32 eager (`-p fp32 --compile disable`): 0.588277 -> 0.516252, identical to six decimals in every epoch except epoch 11 (0.523057 vs 0.523058)
  - GPU mixed eager (`-p mixed --compile disable`): 0.588382 -> 0.515506 (within 1e-3, fp16 autocast)
  - GPU defaults (mixed + `torch.compile` reduce-overhead, warm caches): 0.588264 -> 0.516244, exit 0
  An unseeded CPU run had started at 0.475, which is what made the first GPU-vs-CPU comparison look different: the initialization dominates these short runs. The eager GPU run's first epoch also took about 10 minutes (MIOpen first-use find and kernel compile on the shared GPU; the user find-db under `~/.config/miopen` was being written), so a slow first epoch is tuning, not a hang.
- Nothing in `training/` needed changing; no fork commit for training.
- Environment trap (not the port): `torch.cuda.device_count()` returned 0 with `HIP_VISIBLE_DEVICES=3` because the venv picked up the base image's ROCm 10.1 `amdsmi` Python package through the venv's base-env link file; matmuls still ran. `PYTHONPATH=$ROCM_PATH/share/amd_smi` (the 10.2 SDK's own amdsmi) gives 1. Keep it out of the environment of MOAT's own tools (`timeit.sh` then cannot find a usable Python).
- Harness trap: the training progress bar redraws one line with `\r`, so `tail` of the log shows the start of epoch 1 long after the run has moved on; read it with `tr '\r' '\n'`.

## Lesson for cuda-to-rocm: one Composable Kernel XDL tile can serve every CDNA generation

Promoted to cuda-to-rocm/references/libraries.md in 0bd85094.

Belongs in `references/libraries.md`, "Generic GEMM on CK device operations". Symptom: a CK XDL instance taken from a gfx950 (double-rate MFMA) example looks gfx950-only (K1=16), and porters reach for a second K1=8 tile for gfx90a/gfx942. Cause: CK picks the MFMA instruction per offload target at compile time (`xdlops_gemm.hpp` `GetMfma<half_t,32,32>`: `mfma_f32_32x32x16f16` under `__gfx950__`, `mfma_f32_32x32x8f16` otherwise; KPack only has to be a multiple of `k_per_blk`), and `IsSupportedArgument` checks only `is_xdl_supported()` plus layout/vector conditions. Fix: compile the same instance for all CDNA targets and prove it from the code objects (disassemble per target, check `.wavefront_size`, LDS, scratch) before adding tiles; a K1=8 tile is a tuning choice, not a correctness need. Seen on oidn, CK pin 3e6d21ad (2025-04), ROCm 10.2.

## Lesson for moat-porting: `git lfs install --local` in a fork clone collides with the fork pre-push hook

Promoted to moat-porting/SKILL.md in 0bd85094.

Belongs in "Fleet hosts" or "Traps in MOAT's own tools". After `protect-fork`, `git lfs install --local` stops with "Hook already exists: pre-push" (and a submodule update that needs LFS then leaves pointer files). Use `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init ...`, then inside the LFS submodule `git lfs install --local --skip-repo && git lfs pull`; never `git lfs update --force`, which would replace the freeze hook. (oidn)

## Review 2026-11-23 (linux-gfx90a, fork moat-port 06bdc4c vs master 6602ee2)

### Port Review: oidn (moat-port vs master)

#### Summary
Upstream PR 302 (75bc1d9, wensongc) adds a Composable Kernel XDL/MFMA convolution TU for gfx950; our commit 06bdc4c builds the same TU for gfx90a and gfx942, maps those archs to `HIPArch::MFMA` under per-target defines, and guards the TU's `#define warpSize 64` with an `#error` for any non-CDNA device pass. Verdict: **Approve** (review-passed). No defect found in 06bdc4c. The real-GPU runs on gfx90a are the validator's next step.

#### What was checked (by reading the code, not the porter's summary)
- Wavefront: the only host-side subgroup value is `subgroupSize = prop.warpSize` (`devices/hip/hip_device.cpp:179`); `gpu_input_process.h:148-165` and `:234-254` use it generically and need only `subgroupSize % dstPaddedC == 0` (64 % 32 holds). `suggestWorkGroupSize` 32x32 is width-independent. No hard-coded 32 in the diff or the code around it.
- `#define warpSize 64` (`ck_conv_mfma.cpp:16`) comes after `hip_runtime.h` and `hip_conv.h`, and the TU is fed only `--offload-arch` for gfx90a/gfx942/gfx950 (CMake `_oidn_mfma_flags`); the `#error` at `:12-15` makes any other device pass fail.
- CK at the pin 3e6d21ad: `xdlops_gemm.hpp:964-971` selects `mfma_f32_32x32x16f16` under `__gfx950__` and `mfma_f32_32x32x8f16` otherwise; `IsSupportedArgument` (`device_grouped_conv_fwd_multiple_abd_xdl_cshuffle.hpp:1193-1213`) has no gfx90a/gfx942-specific refusal beyond `is_xdl_supported()` (`device_prop.hpp:55-59`, lists gfx908/90a/942/950); the kernel body is compiled under `__gfx9__`, which `ck.hpp:54` defines for these targets, and `CK_BUFFER_RESOURCE_3RD_DWORD` is 0x00020000 for `__gfx9__` (`ck.hpp:79-80`). The lesson "one CK XDL tile can serve every CDNA generation" is accurate against these lines (the only other device check, a gfx908 fp64 refusal, does not apply to fp16/fp32-acc).
- `getArchName` strips `:sramecc+:xnack-` (`hip_device.cpp:85-94`), so the new `gfx90a`/`gfx942` comparisons match a real `gcnArchName`.
- `hip_conv.cpp` dispatch under `OIDN_HIP_MFMA`; `tensorBlockC` 32 is one of the two `newInputProcess` instantiations (`hip_engine.cpp:183`).
- CMake: default list = 19 RDNA/APU targets + probed CDNA targets; CDNA targets get `--no-offload-arch` on DL and WMMA, non-CDNA on MFMA. CUDA, SYCL, CPU and `devices/gpu`/`core`/`common` untouched; additive and opt-out via `OIDN_HIP_TARGETS`.
- Branch currency: `rev-list --count moat-port..origin/master` = 0; upstream `master` is still 6602ee2 and PR 302's head is still 75bc1d9 (`git ls-remote`, 2026-11-23). `jargon.py --port oidn` clean. Diff is ASCII. 06bdc4c: `[ROCm]` title (54 chars), AI disclosure in prose, Test Plan, no trailer.

#### Observations on PR 302's own commit (75bc1d9; kept as written per the ruling, not ours to fix)
- Commit hygiene against our gate: no `[ROCm]` prefix, no Test Plan, a `Co-authored-by: Cursor <cursoragent@cursor.com>` trailer (`audit-commits` reports these four). Already raised as P3/P4 for a person; nothing new.
- `OIDN_HIP_TARGETS` is a working user override (top-level pass-through in `devices/CMakeLists.txt`) but has no documentation entry of its own and no `option`/cache declaration at the top level; it is described only inside the `OIDN_HIP_GFX950` entry (README and, since 06bdc4c, `doc/compilation.md`). Worth mentioning to the author if upstream wants it documented; not a correctness issue.
- With an `OIDN_HIP_TARGETS` that names only CDNA targets, the DL/WMMA TUs get no offload arch and clang falls back to its default target (dead code). The porter recorded this; same behaviour in PR 302 alone.

## Validation 2026-11-23 (linux-gfx90a, AMD Instinct MI250X / MI250, fork moat-port 06bdc4c)

First run of the MFMA path on gfx90a hardware. One GCD, `HIP_VISIBLE_DEVICES=0` (dispatcher pin), idle at start (0% GFX, 0 GB VRAM). All GPU runs under `ulimit -c 0` and `timeout`.

### Toolchain (job directory only)
- ROCm 10.2.0 TheRock SDK pip-installed into the job venv over the base image's 10.1 links: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0"`. `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. `ROCM_PATH=$(rocm-sdk path --root)`, `PATH` += `$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin`, `LD_LIBRARY_PATH` += `$ROCM_PATH/lib`. No system ROCm used.
- ISPC v1.32.0 Linux release tarball extracted under the job directory (`deps/ispc`); oneTBB 2021.11 from the image. Torch was not installed (no training run, below).
- Weights (Q4 ruling): `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, then in `weights/` `git lfs install --local --skip-repo && git lfs pull` (rt_alb.tza 1830792 bytes). `.gitmodules` untouched.

### Build (default target list, all targets)
```
cmake -G Ninja -S src -B src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build src/build -j 32
```
168 s, 132 steps, 0 warnings. Code objects (`objcopy --only-section=.hip_fatbin` + `clang-offload-bundler --list`): `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA; `hip_engine.cpp.o` = all 22.

### Results
- `oidnDenoise --ld`: Device 0 "AMD Instinct MI250X / MI250", Type HIP (so `getArch` matched the real `gcnArchName` for gfx90a).
- `timeout 1800 oidnTest --device hip`: **All tests passed (2499 assertions in 20 test cases)**.
- `timeout 3600 oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**.
- CPU-reference image differential (`oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror), deterministic numpy-generated PFM inputs at 1920x1080, 1023x577, 257x129 (seeds 1234-1236), the same 19 option sets as the gfx950 run (RT hdr, hdr+alb+nrm, ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed): **57/57, errors=0 in every case**, avgerror 1.57e-4 to 6.30e-4.
- MFMA path really runs: `rocprofv3 --kernel-trace --stats` on one 1023x577 RT hdr+alb+nrm run shows 20 `ck::...::kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle` dispatches (16 + 4, 3.57 ms + 1.34 ms) on agent gfx90a "AMD Instinct MI250X / MI250", plus the OIDN input/output/pool/upsample/autoexposure kernels. Disassembly of the gfx90a code object from `ck_conv_mfma.cpp.o`: 96x `v_mfma_f32_32x32x8f16`, `.wavefront_size: 64`, LDS 24768 bytes, scratch 0, VGPR/SGPR spills 0, VGPRs 126/60, AGPRs 0, max workgroup 256. So CK's `IsSupportedArgument`-less launch works on gfx90a and the single-rate MFMA numerics agree with CPU.
- `oidnBenchmark -d hip` (information only, idle GCD): RT hdr_alb_nrm 1920x1080 17.16 ms, 3840x2160 70.70 ms, 1280x720 7.91 ms; RT hdr_calb_cnrm 1920x1080 30.41 ms; RTLightmap 2048x2048 33.86 ms. About 6x the shared-MI355X numbers; one MI250X GCD has far lower fp16 MFMA throughput, so this is not evidence of a problem. Whether a K1=8 tile is faster on gfx90a remains a tuning question (porter's note).
- Integrity: `git -C projects/oidn/src status --porcelain` empty at 06bdc4c; `jargon.py --port oidn` clean.

### Not run here, and why
- CUDA no-regression compile: this host has no CUDA toolkit (no nvcc, no conda). Not recorded at this head anywhere yet; it is owed by the mi355 host before the port is presented. The diff touches no CUDA source (one `option()` line inside `if(NOT APPLE)` and pass-through lines inside `if(OIDN_DEVICE_HIP)`).
- ROCm training smoke run (Q5 ruling): not repeated. The porter ran it on gfx950 (wave64 gate) and the porter's list of what gfx90a still owes does not include it; the request was to run it here only if the notes said it was still needed. Nothing in `training/` is arch-specific (it runs through ROCm PyTorch, not this library's kernels). If Jeff wants it on gfx90a as well, it is the porter's recipe above with `torch[device-gfx90a]==2.15.0+rocm10.2.0`.

## Validation 2026-11-23 (linux-gfx950, AMD Instinct MI355X, fork moat-port 06bdc4c)

Validator run on gfx950, additive to the wave64 gate that linux-gfx90a already satisfies (orient offered nothing for this platform; Jeff Daily asked for it). One GPU, `HIP_VISIBLE_DEVICES=4` (dispatcher pin), shared: another process held it at 100% GFX and 69 GB VRAM throughout, so the timings below are not reference numbers. All GPU runs under `ulimit -c 0` and `timeout`.

### Toolchain (job directory only)
- ROCm 10.2.0 TheRock SDK and ROCm PyTorch pip-installed into the job venv over the base image's 10.1 links: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" "torch[device-gfx950]==2.15.0+rocm10.2.0" OpenImageIO` (OpenImageIO 3.2.2.0). `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. `ROCM_PATH=$(rocm-sdk path --root)`, `PATH` += `$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin`, `LD_LIBRARY_PATH` += `$ROCM_PATH/lib`. No system ROCm used. (The fleet guard refuses a pip command that does not spell `$FLEET_VENV`; a relative path to the same venv is refused.)
- ISPC v1.32.0 Linux release tarball under the job directory; oneTBB 2021.11 from the image.
- Fork clone at 06bdc4c, `protect-fork` installed. Weights (Q4 ruling): `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, then in `weights/` `git lfs install --local --skip-repo && git lfs pull` (rt_alb.tza 1830792 bytes). `.gitmodules` untouched; `git status --porcelain` empty.

### Build (default target list, all targets)
```
cmake -G Ninja -S src -B src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build src/build -j 21
```
73 s, 132 steps, 0 warnings. Code objects (`objcopy --dump-section .hip_fatbin` + `clang-offload-bundler --list`): `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA; `hip_engine.cpp.o` = all 22.

### Results
- `oidnDenoise --ld`: Device 0 "AMD Instinct MI355X", Type HIP; Device 1 the EPYC 9575F CPU.
- `timeout 1800 oidnTest --device hip`: **All tests passed (2553 assertions in 20 test cases)**.
- `timeout 3600 oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**.
- CPU-reference image differential (`oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror), freshly written deterministic numpy PFM inputs at 1920x1080, 1023x577, 257x129 (seeds 1234-1236; not the same images as the earlier runs), the same 19 option sets (RT hdr, hdr+alb+nrm, ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed): **57/57, errors=0 in every case**. avgerror 1.74e-4 to 6.66e-4 for every set except RTLightmap dir, 1.0e-2 to 1.05e-2 (this run's directional input is unit-variance-scale Gaussian noise, a harder input than before; still errors=0).
- MFMA path really runs: `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run: 49 dispatches on the gfx950 agent (wavefront 64), of which **20 are `ck::...::kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`** (16 + 4, 4.15 ms + 1.41 ms), plus the OIDN input/output/pool/upsample/autoexposure kernels and 16 copyBuffer. The traced XDL kernel: VGPR 112, AGPR 0, SGPR 112, LDS 25088, scratch 0, workgroup 256. Disassembly of the gfx950 code object from `ck_conv_mfma.cpp.o`: 48x `v_mfma_f32_32x32x16_f16` (the double-rate instruction), `.wavefront_size: 64` on all four kernels, LDS 24768 bytes, private segment 0, VGPR spills 0, AGPRs 0, max workgroup 256, VGPRs 111/64. Two of the four kernels report `.sgpr_spill_count: 16` (spilled to VGPR lanes; private segment is 0, so no scratch traffic); the gfx90a validator reported 0 SGPR spills there. Performance note only.
- `oidnBenchmark -d hip` (information only, GPU at 100% from another job): RT hdr_alb_nrm 1920x1080 9.78 ms, 3840x2160 20.44 ms, 1280x720 11.69 ms; RT hdr_calb_cnrm 1920x1080 8.91 ms; RTLightmap 2048x2048 8.44 ms. Noisy (1280x720 slower than 1920x1080) because of the co-tenant; the porter's numbers on a less loaded GPU were 2.85 / 11.98 / 1.41 ms.
- Integrity: `git -C projects/oidn/src status --porcelain` empty at 06bdc4c; `jargon.py --port oidn` clean. ROCm build documentation is upstream's existing README "HIP device" section plus the port's `OIDN_HIP_GFX950`/CDNA text (checked by the review).

### Training smoke run (Q5 ruling), repeated by the validator on gfx950

ROCm PyTorch 2.15.0+rocm10.2.0, OpenImageIO 3.2.2.0, tensorboard 2.13.0 (already in the venv). Synthetic dataset written with OpenImageIO: 24 train and 8 valid scenes, 384x384, `<scene>_0004spp`/`_0016spp`/`_ref` x `.hdr`/`.alb`/`.nrm` `.exr` (half), smooth procedural albedo, normals and lighting with gamma-distributed per-spp noise. 8 validation scenes give 16 validation images, one full batch, so **validation ran this time** (the porter's 4 valid scenes left the validation loader empty). cwd a scratch directory under the job dir, `PYTHONPATH=$ROCM_PATH/share/amd_smi` for the torch processes only (same amdsmi trap as the porter recorded: without it `torch.cuda.device_count()` is 0; with it 1, `gfx950:sramecc+:xnack-`).

```
python training/preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
python training/train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results -r smoke --seed 1 --epochs 20 --valid_epochs 5 --save_epochs 10
python training/train.py ... -r cpu_fp32 -d cpu -p fp32 --seed 1 ...      # CPU reference, OMP_NUM_THREADS=21
python training/infer.py -D data -R results -r smoke -i valid -O infer_gpu --metric psnr ssim
python training/infer.py -D data -R results -r smoke -i valid -O infer_cpu --metric psnr ssim -d cpu
python training/export.py -R results -r smoke -o smoke.tza
oidnDenoise -d cpu --hdr .. --alb .. --nrm .. -w smoke.tza -o ref.pfm; oidnDenoise -d hip ... -w smoke.tza -r ref.pfm
```
- Every step exits 0. GPU run with the defaults (cuda, mixed precision, `torch.compile` reduce-overhead): finished in 1m 4s; epoch 1 56 s (Inductor/Triton compile; a gfx950 MIOpen user find-db from earlier work already existed under `~/.config/miopen`, which is likely why this first epoch took about a minute rather than the porter's 15), later epochs 290-485 images/s.
- Seeded GPU (mixed + compile) vs CPU fp32, same data, `--seed 1`: training loss 0.550259 -> 0.378758 (GPU) vs 0.550258 -> 0.378677 (CPU), every epoch within 1.3e-4; validation loss at epochs 5/10/15/20 0.531636/0.497990/0.409037/0.388879 (GPU) vs 0.531611/0.497995/0.408897/0.388785 (CPU).
- Inference on the 16 validation images with the GPU-trained checkpoint: GPU psnr_avg 3.1431, ssim_avg 0.3156; CPU 3.1428, 0.3156. Per-pixel max abs difference 4.5e-3 on outputs up to 0.81 (max relative 2.5%): `infer.py` runs the mixed-precision model in fp16 on the GPU and casts input to fp16 only off-CPU, so this is an fp16-vs-fp32 inference difference, not a GPU fault. Low PSNR is the 60-step undertrained model, identical on CPU.
- Weights trained on ROCm load into the HIP device: `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza`, errors=0 at 1920x1080, 1023x577, 257x129, avgerror 1.92e-4, 1.93e-4, 1.78e-4. smoke.tza 7698439 bytes.
- Nothing in `training/` needed changing.

### Not run here, and why
- CUDA no-regression compile: **cuda-not-validated: no CUDA toolkit on this host** (no `nvcc`, no `/usr/local/cuda`, no conda; `/opt/conda/envs/cuda-12.8` is absent). Fetching a package manager (micromamba) into the job directory to install `cuda-toolkit=12.8` was refused by this session's permission classifier, so the gate is still not recorded at 06bdc4c on any host. The diff touches no CUDA source (one `option()` line inside `if(NOT APPLE)` and pass-through lines inside `if(OIDN_DEVICE_HIP)`); a person or a session allowed to install the toolkit owes it before the port is presented.
## Validation 2026-11-23 (linux-gfx942, AMD Instinct MI300X, fork moat-port 06bdc4c)

First run of the MFMA path on gfx942 hardware. One GPU, `HIP_VISIBLE_DEVICES=3` (dispatcher pin), idle at start (0% GFX, 0.3 GB VRAM); other jobs were using other GPUs on the host. All GPU runs under `ulimit -c 0` and `timeout`. Additive evidence: the wave64 gate was already satisfied by linux-gfx90a at this head.

### Toolchain (job directory only)
- ROCm 10.2.0 TheRock SDK and ROCm PyTorch pip-installed into the job venv: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" "torch[device-gfx942]==2.15.0+rocm10.2.0" OpenImageIO` (pip prints resolver conflicts against the base image's 10.1 `rocm-sdk-device-*` links; harmless). `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434, OpenImageIO 3.2.2.0, tensorboard 2.13.0 from the image. `ROCM_PATH=$(rocm-sdk path --root)`, `PATH` += `$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin`, `LD_LIBRARY_PATH` += `$ROCM_PATH/lib`. No system ROCm used.
- ISPC v1.32.0 and git-lfs v3.6.1 Linux release tarballs extracted under the job directory (the image has no git-lfs); oneTBB 2021.11 from the image.
- Fork clone: `git clone https://github.com/AMD-Ecosystem/oidn projects/oidn/src`, `git checkout moat-port` (06bdc4c), `moatlib.py protect-fork oidn`. Weights (Q4 ruling): `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, then in `weights/` `git lfs install --local --skip-repo && git lfs pull` (rt_alb.tza 1830792 bytes). `.gitmodules` untouched.

### Build (default target list, all targets)
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j 64
```
114 s (configure + build), 132 steps, 0 warnings. Code objects (`objcopy --dump-section=.hip_fatbin` + `clang-offload-bundler --list`): `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA; `hip_engine.cpp.o` = all 22.

### Results
- `oidnDenoise --ld`: Device 0 "AMD Instinct MI300X", Type HIP (`getArch` matched the real `gcnArchName` for gfx942); Device 1 the EPYC 9654 CPU.
- `timeout 1800 oidnTest --device hip`: **All tests passed (2361 assertions in 20 test cases)**, 29 s.
- `timeout 3600 oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**, 11 s.
- CPU-reference image differential (`oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror), deterministic numpy-generated PFM inputs at 1920x1080, 1023x577, 257x129 (seeds 1234-1236; hdr = albedo x shading x exponential noise, ldr clipped, normals normalised, directional in [-1,1]), the same 19 option sets as the gfx950 and gfx90a runs (RT hdr, hdr+alb+nrm, ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed, compared with the CPU float output of the same inputs): **57/57, errors=0 in every case**, avgerror 1.86e-4 to 8.60e-4 (RTLightmap dir highest, as on gfx950).
- MFMA path really runs: `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run shows 20 `ck::...::kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle` dispatches (16 with AddRelu 0.99 ms total + 4 with Add 0.375 ms; tile 256 threads, 128x64x64, 32x32 XDL) on Agent 5 = gfx942 "AMD Instinct MI300X", wavefront 64, plus the OIDN input/output/pool/upsample/autoexposure kernels. Dispatch resources from the trace: LDS 25088 (allocation granule), scratch 0, workgroup 256. Disassembly of the gfx942 code object unbundled from `ck_conv_mfma.cpp.o`: 96x `v_mfma_f32_32x32x8_f16`, `.wavefront_size: 64`, `.group_segment_fixed_size` 24768, private segment 0, VGPR/SGPR spills 0, VGPRs max 124, SGPRs max 104, AGPRs 0, max workgroup 256. So CK's launch without `IsSupportedArgument` works on gfx942 and the single-rate MFMA numerics agree with CPU.
- `oidnBenchmark -d hip` (information only, idle GPU): RT hdr_alb_nrm 1920x1080 4.94 ms, 3840x2160 19.52 ms, 1280x720 2.23 ms; RT hdr_calb_cnrm 1920x1080 8.59 ms; RTLightmap 2048x2048 9.39 ms. Between the MI250X GCD (17.16 ms at 1080p) and the shared MI355X (2.85 ms); whether a K1=8 tile is faster on gfx942 remains a tuning question.
- Integrity: `git -C projects/oidn/src status --porcelain` empty at 06bdc4c; `jargon.py --port oidn` clean; `moatlib.py audit-clean` OK.

### Training smoke run (Q5 ruling) on gfx942
The porter's recipe (gfx950 section above) with `torch[device-gfx942]==2.15.0+rocm10.2.0`, `PYTHONPATH=$ROCM_PATH/share/amd_smi` on the training commands only (`torch.cuda.device_count()` 1, "AMD Instinct MI300X"). Synthetic dataset written with OpenImageIO (half EXR, 384x384): 16 train and 8 valid scenes, each `sceneNN_0004spp`/`_0016spp`/`_ref` x hdr/alb/nrm (procedural albedo/normals, ref = albedo x shading, noisy = ref x Gamma(spp, 1/spp) noise). Eight valid scenes give 16 validation images, one full batch, so validation ran this time (it never ran in the gfx950 smoke run). Run from a scratch directory with the training scripts by path:
```
python preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
python train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results --epochs 20 --valid_epochs 5 --save_epochs 10 --seed 1 -r gpu_default
python train.py ... --seed 1 -r gpu_fp32 -p fp32 --compile disable
python train.py ... --seed 1 -r cpu_fp32 -d cpu
python infer.py -D data -R results -r gpu_default -i valid -O infer_gpu --metric psnr ssim   (and -d cpu -O infer_cpu)
python export.py -R results -r gpu_default -o smoke.tza
oidnDenoise -d cpu --hdr ... --alb ... --nrm ... -w smoke.tza -o w.pfm; oidnDenoise -d hip ... -w smoke.tza -r w.pfm
```
- Every step exits 0. Nothing in `training/` needed changing; no fork commit.
- Seeded loss, 20 epochs (train / valid at epoch 20): CPU fp32 0.567769 -> 0.493250 / 0.502625; GPU fp32 eager 0.567769 -> 0.493250 / 0.502625, max per-epoch difference from CPU 1e-6 over all 24 train and valid values; GPU defaults (mixed precision + `torch.compile(mode='reduce-overhead')`) 0.567756 -> 0.493245 / 0.502624, max difference from CPU 1.5e-5.
- Epoch 1 took 22 min (defaults) and 21 min (fp32 eager) on the GPU: Inductor/Triton compile and MIOpen first-use find with a cold user find-db (`~/.config/miopen` was being written, GPU at 87-95% busy); later epochs 180-350 images/s. CPU epochs about 6 images/s. A slow first epoch is tuning, not a hang.
- GPU vs CPU inference with the same checkpoint: PSNR 3.5656 vs 3.5654 dB, SSIM 0.2251 both (16 images); per-pixel max abs difference 4.3e-4 on outputs of mean magnitude 2.6e-2. Low PSNR = 40-step undertrained model, identical on CPU.
- The weights trained on ROCm load into the HIP device: `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza`, errors=0, avgerror 7.98e-5 (1023x577) and 7.82e-5 (257x129). `smoke.tza` 7698439 bytes.

### Not run here, and why
- CUDA no-regression compile: no CUDA toolkit on this host; still owed by the mi355 host at this head (see the gfx90a section).

## CUDA no-regression compile at 06bdc4c (linux mi355 host, nvcc 12.8, 2026-11-23)

Compile and link only; no GPU used. Run-time behaviour of the CUDA device: **cuda-not-validated**.

Toolchain: nvcc 12.8 (V12.8.93, `/usr/local/cuda-12.8`), host gcc 13.3.0 (Ubuntu 24.04), CMake 3.31.6 and Ninja 1.13.0 from the job venv. Fresh clone of the fork; submodules `external/cutlass` d55f6be and `weights` 28883d1 (the `weights` URL pointed at `RenderKit/oidn-weights`, since the relative `../oidn-weights.git` does not exist under the fork's owner); same submodule SHAs at both commits. The CPU device was left off (needs ISPC; the diff does not touch it). Same source directory for both builds, so paths match.
```
git checkout 06bdc4c   # then again with: git checkout master  (6602ee2, merge-base of the port)
cmake -G Ninja -B ../oidn-build-head -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build ../oidn-build-head -j 25 -v
```
- Both configure and build exit 0 (head 116 build lines, 26 s). Outputs at both: `libOpenImageDenoise.so`, `libOpenImageDenoise_core.so`, `libOpenImageDenoise_device_cuda.so.2.5.1` (CUDA Driver API, links `libcuda.so.1`, absent on this host as expected), `libcurtn.a`, `oidnTest`, `oidnDenoise`, `oidnBenchmark`. 4 CUDA objects (`cuda_engine.cu`, `cuda_conv.cu`, `cutlass_conv_sm75.cu`, `cutlass_conv_sm80.cu`), gencode sm_75, sm_80, sm_90, sm_100, sm_120 (the CUDA device's own list; `CUDA_ARCHITECTURES OFF`).
- Warnings: 0 at head, 0 at master (`grep -ci warning` over the full verbose logs).
- CUDA sub-build command lines (`ninja -t commands` in `devices/cuda/build`, build-dir path normalised): **identical** at head and master, all 12 commands.
- CUDA sub-build CMake cache: identical. Top-level cache differs only by the new `OIDN_HIP_GFX950:BOOL=ON` entry (declared unconditionally inside `if(NOT APPLE)`, consumed only under `if(OIDN_DEVICE_HIP)`).
- Device code: the 15 cubins extracted with `cuobjdump -xelf all` from the 4 objects. `cuda_conv` and `cuda_engine` cubins are byte-identical (md5) for all five SMs. The two CUTLASS objects' cubins differ in bytes only through nvcc's per-invocation internal-linkage names (`_INTERNAL_<hash>_..._cu_<random>_<pid>`): recompiling the master object a second time with the identical command also changes the md5. With those names normalised, symbol tables (name, value, size) and section sizes are identical at head and master for all 15 cubins. (`nvdisasm` is not in this toolkit install, so no SASS diff.)

**Verdict: no CUDA regression at 06bdc4c.** The CUDA backend configures, compiles and links the same way as at master, with the same flags, no new warnings and equivalent device code. The port's diff reaches CUDA builds only as one unused cache option.

## Validation 2026-11-23 (linux-gfx1100, AMD Radeon Pro W7800 48GB, fork moat-port 06bdc4c): FAILED, pre-existing upstream

Wave32 gate, RDNA3 WMMA convolution path. One GPU, `HIP_VISIBLE_DEVICES=1` (dispatcher pin). All GPU runs under `ulimit -c 0` and `timeout`. Host note: GPU 1 showed 100% GFX activity, ~116 W and 95-97 C junction from before this job's first GPU command until the end, with 0 GB VRAM and no process visible from this container (another container's tenant, presumably). Correctness should not depend on that, but it is recorded because the failure below is nondeterministic.

### Toolchain (job directory only)
- ROCm 10.2.0 TheRock SDK and ROCm PyTorch pip-installed into the job venv: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100]==10.2.0" "torch[device-gfx1100]==2.15.0+rocm10.2.0" OpenImageIO`. `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. `ROCM_PATH=$(rocm-sdk path --root)`, `PATH` += `$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin`, `LD_LIBRARY_PATH` += `$ROCM_PATH/lib`. No system ROCm.
- ISPC v1.32.0 Linux release tarball under the job directory; oneTBB 2021.11 from the image.
- Fork clone at 06bdc4c, `protect-fork` installed; weights per the Q4 ruling (`git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, then in `weights/` `git lfs install --local --skip-repo && git lfs pull`; rt_alb.tza 1830792 bytes). `.gitmodules` untouched.

### Build (default target list, all targets)
```
cmake -G Ninja -S src -B src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build src/build -j 10
```
153 s, 132 steps, 0 warnings. Code objects: `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA; `hip_engine.cpp.o` = all 22. The gfx1100 WMMA code object: 192x `v_wmma_f32_16x16x16_f16`, 8 kernels, LDS 12384/18528 bytes, private segment 0, VGPR/SGPR spills 0, VGPRs 117-171.

### Results
- `oidnDenoise --ld`: Device 0 "AMD Radeon Pro W7800 48GB", Type HIP (`getArch` -> WMMA).
- `timeout 1800 oidnTest --device hip`: **FAILED, 6 of 20 test cases, 21 of 2475 assertions**. All failures are the output sanity check `isBetween(output, 0.1f, 1.0f)` or `compareImage(...)`: oidnTest.cpp:750 (single filter: 3 frames), :879 x2, :905 x4 (multiple filters), :974 (multiple devices), :1008/:1018 (lazy/eager release), :1126/:1144 (inplace filter: same buffer, aliased shared buffers), :1239 x9 (filter update). The first execute in "single filter" (:741) passes; repeated executes fail.
- `timeout 3600 oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**.
- CPU-reference image differential (same 19 option sets x 3 sizes as the gfx90a/gfx950 runs, fresh numpy PFM inputs at 1920x1080, 1023x577, 257x129, seeds 1234-1236): **57/57 FAIL, every value of every image wrong** (errors == values), avgerror 0.013 to 0.47 (RT hdr+alb+nrm balanced 1920x1080: 0.059).
- Nondeterministic: three runs of `oidnDenoise -d hip --hdr hdr_257x129.pfm` on identical input give three different images (md5 differ, max abs difference between two runs 6.17, avgerror vs CPU 0.066 / 0.008 / 0.056; output mean 1.52/1.51/1.48 vs CPU 1.43). `AMD_SERIALIZE_KERNEL=3 AMD_SERIALIZE_COPY=3` does not fix it (avgerror 0.063/0.062/0.061), so it is not a cross-kernel or copy ordering race; it is inside a kernel or deterministic-plus-intra-kernel race. `--buffer device` is the same. LDR inputs (no autoexposure) fail too.
- WMMA path really runs: `rocprofv3 --kernel-trace --stats` on one 1023x577 RT hdr+alb+nrm run shows 20 `ck::kernel_grouped_conv_multiple_d_wmma_cshuffle` dispatches (9 + 7 + 3 + 1 across four instantiations) plus the OIDN input/output/pool/upsample/autoexposure kernels and 18 copyBuffer. No DL or XDL kernel dispatches.
- The GPU itself computes correctly through other WMMA users: with ROCm PyTorch on the same pin, a 4096^2 fp16 matmul (hipBLASLt) has max relative error 3.5e-4 vs CPU and 20 runs are bit-identical; a 64->64 3x3 fp16 conv on 1x64x577x1023 (MIOpen) has max relative error 1.5e-3 and 20 runs are bit-identical.

### Bisection: not caused by the port
Same toolchain (ROCm 10.2.0), same GPU, same default target list, separate worktrees of the fork clone:
- upstream `master` 6602ee2: `oidnTest --device hip` **6 of 20 test cases, 21 of 2242 assertions failed** (same test cases); differential 1023x577 errors=1770813/1770813, avgerror 0.058.
- PR 302 head 75bc1d9: **6 of 20 test cases, 21 of 2463 assertions failed**; differential 257x129 errors=99459/99459, avgerror 0.060.
- port 06bdc4c: as above.
- upstream `master` 6602ee2 built with an older TheRock ROCm, 7.11.0 (`rocm-sdk-devel`/`rocm-sdk-core` 7.11.0 from `https://repo.amd.com/rocm/whl/gfx110X-all/`, `pip install --no-deps --target <jobdir>/deps/rocm711`, `_devel.tar` extracted by hand, AMD clang 22.0.0git, run against its own 7.11 `libamdhip64.so.7`; `HIP_PLATFORM=amd` is needed or `hip-config.cmake` stops with "Unexpected HIP_PLATFORM"): still wrong, 257x129 avgerror 0.034, 1023x577 avgerror 0.050, every value.
So the wrong output is in upstream's own RDNA3 WMMA path (or the shared kernels on wave32) as built by both current TheRock compilers, before PR 302 and our commit. Our commit and PR 302 add nothing that the gfx1100 build executes differently (the WMMA TU's flags only gained `--no-offload-arch` for CDNA targets).

### Not decided here: toolchain vs upstream code vs this host
Upstream validates with ROCm 6.4.2+ (README) and ships prebuilt Linux binaries built with the HIP device. Running the v2.5.1 release binaries (`oidn-2.5.1.x86_64.linux.tar.gz`, extracted under the job directory) on this GPU is the decisive check: if they pass, the fault is a compiler change between upstream's toolchain and ROCm 7.11/10.2 against the CK pin 3e6d21ad (a toolchain bug report plus a block); if they fail too, it is upstream code or this GPU. This session's permission classifier refused running downloaded prebuilt binaries, so it was not done. Also worth running on a second gfx1100/gfx1101 card (this job was confined to GPU 1, which ran hot and busy throughout).

### Training smoke run (Q5 ruling) on gfx1100: passes
ROCm PyTorch 2.15.0+rocm10.2.0, OpenImageIO 3.2.2.0, tensorboard 2.13.0. Synthetic dataset written with OpenImageIO: 24 train and 8 valid scenes, 384x384, `<scene>_0004spp`/`_0016spp`/`_ref` x `.hdr`/`.alb`/`.nrm` `.exr` (half), procedural albedo/normals/lighting with gamma-distributed per-spp noise (48 training, 16 validation images, so validation runs). cwd a scratch directory; `PYTHONPATH=$ROCM_PATH/share/amd_smi` only on the torch processes (`torch.cuda.device_count()` 1, `gfx1100`).
```
python training/preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
python training/train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results -r smoke --seed 1 --epochs 20 --valid_epochs 5 --save_epochs 10
python training/train.py ... -r cpu_fp32 -d cpu -p fp32 --seed 1 ...      # CPU reference, OMP_NUM_THREADS=16
python training/infer.py -D data -R results -r smoke -i valid -O infer_gpu --metric psnr ssim
python training/infer.py -D data -R results -r smoke -i valid -O infer_cpu --metric psnr ssim -d cpu
python training/export.py -R results -r smoke -o smoke.tza
oidnDenoise -d cpu --hdr .. --alb .. --nrm .. -w smoke.tza -o ref.pfm; oidnDenoise -d hip ... -w smoke.tza -r ref.pfm
```
- Every training step exits 0. GPU run with the defaults (cuda, mixed precision, `torch.compile` reduce-overhead): 38m48s total; epoch 1 took 35m49s (Inductor/Triton compile and MIOpen first-use tuning on a loaded host, load average ~50), later epochs 3-7 s (6-14 images/s). Training loss 0.529486 -> 0.446761, validation loss at epochs 5/10/15/20 0.504455/0.475821/0.459313/0.456841.
- Seeded CPU fp32 reference, same data, `--seed 1`: epoch 1/2/3 loss 0.529474/0.510556/0.510113 vs GPU 0.529486/0.510546/0.510114 (within 1.2e-5). Stopped after 3 epochs (about 5 min per epoch on this host; the full 20 would have taken 1.5 h more).
- Inference on the 16 validation images with the GPU-trained checkpoint: GPU psnr_avg 3.7943, ssim_avg 0.3099; CPU identical to four decimals. Per-pixel max abs difference 5.2e-3 on outputs up to 0.78 (fp16 inference on GPU vs fp32 on CPU, as on gfx950). Low PSNR is the 60-step undertrained model.
- Export: smoke.tza 7698439 bytes. Denoising with it: CPU device fine; the HIP device on gfx1100 is close but not within the default tolerance: 1920x1080 errors=17319/6220800 avgerror 1.63e-3, 1023x577 5738/1770813 avgerror 1.60e-3, 257x129 513/99459 avgerror 2.75e-3. That is the same WMMA-path defect as above, much smaller with these near-initial weights than with the shipped ones; gfx950 gave errors=0 with its smoke weights.
- Nothing in `training/` needed changing: ROCm PyTorch training, inference and export work on gfx1100.

### Other
- CUDA no-regression compile: cuda-not-validated: no CUDA toolkit on this host. Still owed at 06bdc4c (mi355 host).
- Integrity: `git -C projects/oidn/src status --porcelain` empty at 06bdc4c; `jargon.py --port oidn` clean. Bisect worktrees live outside the fork clone's tracked tree.

### Verdict
`validation-failed` on linux-gfx1100 at 06bdc4c: the HIP device produces wrong, nondeterministic output on RDNA3 with ROCm 10.2 (and 7.11). The fault predates the port (upstream master and PR 302 fail identically), so the porter's job is to find where it lives (start with the release-binary check above, then CK's WMMA grouped-conv kernel vs a newer CK pin), not to revert anything of ours. If the release binaries pass, this becomes a toolchain bug report and a `blocked` flag rather than a code fix.

## Validation follow-up 2026-11-24 (linux-gfx1100, second W7800 card, fork moat-port 06bdc4c): still FAILED; root cause is a Composable Kernel LDS-barrier bug, fixed in CK rocm-7.2.0

Requested by Jeff Daily: was the 2026-11-23 failure the card? Different physical GPU this time: `HIP_VISIBLE_DEVICES=2` (dispatcher pin) is the W7800 at PCI 0000:23:00.0 (UUID ...e10d0963767a506a); the 2026-11-23 run's `HIP_VISIBLE_DEVICES=1` maps to PCI 0000:46:00.0 (HIP order on this host follows rocminfo: 0x43, 0x46, 0x23, 0x26). The card was idle and cool at start (0% GFX, 34 C edge, 28 MB VRAM, ECC counters 0). All GPU runs under `ulimit -c 0` and `timeout`.

### Toolchain (job directory only)
Same recipe as the 2026-11-23 run: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100]==10.2.0" "torch[device-gfx1100]==2.15.0+rocm10.2.0"` (rocm-sdk 10.2.0, hipconfig 7.17.26434), `ROCM_PATH=$(rocm-sdk path --root)`, ISPC v1.32.0 tarball under the job directory, `$FLEET_VENV/bin` first on PATH. Weights per the Q4 ruling (`git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`). Build: the default-target-list command from the 2026-11-23 section, `-DHIP_CLANG_NUM_PARALLEL_JOBS=2`, `cmake --build -j $MAX_JOBS` (10); 0 warnings everywhere.

### (1) GPU health: the card is fine
ROCm PyTorch on the pinned GPU, 20 repetitions each against a CPU fp64 reference: 4096^2 fp16 matmul max error 4.9e-4 of max|ref|, 20/20 bit-identical; 64->64 3x3 fp16 conv on 1x64x577x1023 max error 1.5e-3 of max|ref|, 20/20 bit-identical.

### (2) Reproduces on this card, nondeterministic
| build | `oidnTest --device hip` x3 | CPU-reference differential x3 (19 option sets x 3 sizes, same sets as before) |
|---|---|---|
| port 06bdc4c | 6/20 cases failed each run (21, 22, 22 of ~2480 assertions) | 0/57, 0/57, 0/57 (every value wrong) |
| upstream master 6602ee2 | 6/20 cases failed each run (22, 22, 22 assertions) | 0/57, 0/57, 0/57 |

Same failing assertions as the 2026-11-23 run (oidnTest.cpp:741 (sometimes), 750, 879 x2, 905 x4, 974, 1008, 1018, 1126, 1144, 1239 x9). avgerror 0.012 to 0.33 across the 342 HIP runs; RT hdr+alb+nrm balanced 1920x1080 avgerror 0.057/0.058/0.060 (port), 0.064/0.066/0.059 (master). Three runs of `oidnDenoise -d hip --hdr --alb --nrm` on identical 257x129 and 1023x577 inputs give 3 distinct outputs each. `oidnTest --device cpu`: all passed (1820 assertions in 20 test cases). So it is not the card: two different W7800s, one idle and cool, fail identically.

### (3) Narrowing: Composable Kernel at the pin, `block_sync_lds()` on gfx11
- **Smallest reproducer, no OIDN code**: a 150-line HIP program that instantiates exactly OIDN's two WMMA instances (`DeviceGroupedConvFwdMultipleD_Wmma_CShuffle`, fp16 NHWC, 3x3, pad 1, fp32 accumulate, bias AddRelu, MNKPadding, 128 threads, 256x32x32 and 128x64x32 tiles, K1 8) against CK 3e6d21ad, compares to a CPU reference and repeats. Built with `clang++ -x hip --offload-arch=gfx1100 -mcumode -mno-wavefrontsize64 -O3` (OIDN's flags). At 129x257 with (C,K) in {16..160}x{16..112}: 20 of 22 cases wrong and nondeterministic (0.003% to 0.5% of elements wrong per run, rel. error up to 6.7); at 64x64 mostly right but 2 cases still fail. So it does not depend on image size in principle (a bigger grid only makes the race more likely), nor on OIDN.
- **Compiler flags**: device `-O0` gives 0/22 failures; `-O1` 15/22, `-O3` 20/22; `-mno-cumode` (WGP mode) 22/22; `NumGemmKPrefetchStage=2` 8/22. Timing-dependent, as expected of a race.
- **CK pin**: the same program against CK develop head (1a8b8b860) passes 22/22, deterministic. Bisecting ROCm/composable_kernel between 3e6d21ad and 1e6bbed1f (both ends tested) gives the first good commit as **331273b47 "Fix multiple test failures with staging compiler. (#3103)"** (Illia Silin, 2025-10-28). It changes only `include/ck/utility/synchronization.hpp`: `block_sync_lds()` used `__builtin_amdgcn_s_waitcnt(0xc07f)` on every non-gfx12 target. That immediate is the gfx9/gfx10 encoding of `s_waitcnt lgkmcnt(0)`. gfx11 moved the counter fields, so the same immediate decodes as `vmcnt(48) lgkmcnt(7)`: the barrier no longer waits for the wave's own LDS reads and writes. The fix adds a gfx11 branch with `0xfc07` (= `lgkmcnt(0)` on gfx11). First CK release tag containing it: `rocm-7.2.0`; OIDN pins `rocm-6.4.3-132-g3e6d21ade`.
- **ISA proof**: in the ROCm 10.2 build's gfx1100 code object for `ck_conv_wmma.cpp`, 139 of 144 `s_barrier` are preceded by `s_waitcnt vmcnt(48) lgkmcnt(7)`, several directly after in-flight `ds_store_b128`/`ds_load_b128`. The gfx1030 (DL) path is unaffected (gfx10 uses the gfx9 encoding), as are gfx12 (own branch) and CDNA. The upstream v2.5.1 release library (built with AMD clang roc-7.2.4, per its embedded version string), disassembled statically (not executed: the session's permission classifier refused running the downloaded binaries, as in the previous run), has the same `s_waitcnt vmcnt(48) lgkmcnt(7)` (plus `s_waitcnt_depctr 0xffe3`) before all 144 barriers of its gfx1100 WMMA kernels. So the released binaries carry the same race. Whether it shows on their schedule was not tested.
- **Fix verified in the full library**: (a) the one-line CK change applied to the pin in a scratch worktree (gfx11 branch `__builtin_amdgcn_s_waitcnt(0xfc07)`): reproducer 0/22 failures in 3 runs; OIDN 06bdc4c with it: `oidnTest --device hip` all passed 3/3 (2517, 2538, 2529 assertions), differential 57/57 x3 (avgerror 1.9e-4 to 2.4e-3), 3 identical outputs out of 3 at both sizes. (b) The CK submodule moved to tag `rocm-7.2.4` (a7ed94f71), no OIDN source change: builds clean (0 warnings, all 22 targets incl. MFMA), `oidnTest --device hip` all passed 3/3 (2514, 2535, 2532), differential 57/57 x3, deterministic. Neither was committed or pushed; the fork clone is clean at 06bdc4c.
- Not done: forcing the DL path on gfx1100 (not needed once the race was located), and an older-compiler build (the defect is in CK source, so every compiler emits it; the 2026-11-23 ROCm 7.11 build failed too).

**Component**: Composable Kernel at OIDN's pinned commit (fixed upstream in CK since rocm-7.2.0). Not OIDN's HIP backend code, not the compiler, not the runtime, not the card. It is OIDN upstream's bug (stale CK pin), present before PR 302 and our commit.

### State
Left `validation-failed` on linux-gfx1100 at 06bdc4c (already recorded by the 2026-11-23 run; the evidence does not support `completed`). Integrity: `git -C projects/oidn/src status --porcelain` empty.

### For Jeff: options (a fleet worker cannot decide these)
1. **Porter fix in the fork: bump `external/composable_kernel` to CK `rocm-7.2.0` or later** (tested `rocm-7.2.4` here: builds unchanged, gfx1100 passes). It is a one-line gitlink change, and the CK fix is in a tagged release, so no CK fork is needed. Cost: it changes the CK under every HIP path, so gfx90a/gfx942/gfx950 (MFMA), and gfx1030 if anyone has one, need revalidation at the new head, plus the nvcc compile (unaffected: CUDA uses cutlass). It also widens the diff on top of PR 302 into upstream's submodule pin, which is coordination with the PR 302 author and atafra. A ROCm 6.4.2 build (upstream's stated minimum) against CK 7.2.x was not checked.
2. **Block linux-gfx1100 with the reason and ship the port as is**: `set-blocked oidn linux-gfx1100` with "upstream bug: CK pin 3e6d21ad block_sync_lds uses gfx9 s_waitcnt encoding on gfx11 (fixed CK #3103, rocm-7.2.0); master fails identically". That leaves the wave32 gate unsatisfied unless gfx12 (RDNA4) or another wave32 platform validates it (gfx12 takes the separate, correct branch, so a gfx1200/gfx1201 run would probably pass), or a person waives the gate.
3. **Report it upstream to RenderKit/oidn** (works with either option above). No ROCm or CK bug report is needed: CK already fixed it. Read-only search found no existing oidn issue or PR on this. Draft, not posted:

====
Title: HIP: wrong, nondeterministic output on RDNA3 (stale Composable Kernel pin)

My agent came up with this analysis, but I've read and approved it.

On RDNA3 (gfx1100, Radeon Pro W7800, two different cards) the HIP device gives wrong and run-to-run different images: `oidnTest --device hip` fails 6 of 20 test cases, and every pixel differs from the CPU device beyond the default tolerance. Reproduced on master (6602ee2) built with ROCm 10.2 and 7.11.

Cause: the pinned composable_kernel (3e6d21ad, rocm-6.4.3-132) implements `block_sync_lds()` with `__builtin_amdgcn_s_waitcnt(0xc07f)`, which is the gfx9/gfx10 encoding of `lgkmcnt(0)`. On gfx11 the same immediate decodes to `vmcnt(48) lgkmcnt(7)`, so the WMMA convolution kernels hit `s_barrier` with LDS reads and writes still in flight. The gfx1100 code object has `s_waitcnt vmcnt(48) lgkmcnt(7)` before its barriers; the v2.5.1 release library's gfx1100 kernels contain the same sequence. CK fixed this in ROCm/composable_kernel#3103 (commit 331273b, in tag rocm-7.2.0 and later), adding a gfx11 branch with `0xfc07`.

Moving the submodule to CK `rocm-7.2.4` builds without source changes and fixes it on gfx1100: `oidnTest --device hip` passes 3/3, `oidnDenoise -d hip` matches the CPU device on 57/57 configurations, and the output is deterministic. A standalone CK grouped-conv WMMA test using the same two instances reproduces the bug at the old pin and passes with the fix. gfx10 (DL path) and gfx12 are not affected. gfx1150/1151/1152 are gfx11 too and use the same kernels.
====

## Lesson for cuda-to-rocm: Composable Kernel before rocm-7.2.0 races on gfx11 LDS barriers

Promoted to cuda-to-rocm/references/libraries.md in 0bd85094.
A project that vendors or pins Composable Kernel older than tag rocm-7.2.0 and runs its WMMA (or any LDS-staged) kernels on RDNA3/RDNA3.5 (gfx11xx) can get wrong, nondeterministic results, while the same code is correct on gfx10, gfx12 and CDNA. `ck::block_sync_lds()` there emits `__builtin_amdgcn_s_waitcnt(0xc07f)`: the gfx9/gfx10 encoding of `lgkmcnt(0)`, which on gfx11 decodes to `vmcnt(48) lgkmcnt(7)`, so `s_barrier` does not wait for LDS operations. Diagnose by disassembling the gfx11 code object and looking for `s_waitcnt vmcnt(48) lgkmcnt(7)` right before `s_barrier`. Symptoms also go away at device `-O0`. Fixed in CK #3103 (331273b, rocm-7.2.0); moving the pin to a 7.2.x tag is enough for OIDN (no source change). Hand-written `s_waitcnt` immediates are architecture-specific in general: gfx9/10, gfx11 and gfx12 each encode the counters differently.

## Correspondence 2026-11-25: PR 302 author agrees to our commits on their branch

Jeff contacted the author of RenderKit/oidn#302 (`wensongc`, AMD) on Teams. Their reply (2026-11-25, relayed by Jeff): we may push to their PR branch; nobody at Intel has responded to them and they do not know the timeline; the oidn owner does not seem very active. PR state checked read-only the same day: open, head `wensongc:hip-gfx950`, `maintainerCanModify` true, last updated 2026-11-06, no reviews. Delivery route per the Q1 ruling: our commits go onto their branch (a push Jeff approves and runs himself), not a competing PR. Nothing pushed yet; the port's gates (wave32 at gfx1100 failing on the stale Composable Kernel pin, Windows) are not met.

## Ruling (Jeff Daily, 2026-11-25): CK bump inside PR 302

Option 1 of "For Jeff: options": bump `external/composable_kernel` in the fork to CK tag `rocm-7.2.4`. No separate upstream issue (the draft above is not to be filed); the fix ships inside PR 302 as one more commit on top of `moat-port`, with PR 302's own commit left as its author wrote it.

## Porter (linux-gfx1100, 2026-11-25): CK submodule to rocm-7.2.4, fork moat-port 130cb6d

One new commit on `moat-port`, no amend, rebase or force-push: **130cb6d** `[ROCm] HIP: update Composable Kernel to rocm-7.2.4 to fix RDNA3 output` on top of 06bdc4c. It changes only the `external/composable_kernel` gitlink, 3e6d21ad -> **a7ed94f71cb412178ad034c98c05724c37083efa** (the commit the annotated tag `rocm-7.2.4`, tag object 3fdb9b30, names). `git merge-base --is-ancestor 331273b47 a7ed94f71` true (the `block_sync_lds` fix is in); `git merge-base --is-ancestor 3e6d21ad a7ed94f71` also true (the old pin is an ancestor, 799 commits; `include/` diff 677 files). No OIDN source change was needed: the build is clean as is. CK's `include/ck/config.h.in` gained only `CK_USE_WMMA_FP8` (left undefined by OIDN's `configure_file`, like `CK_USE_WMMA`). Message: gfx11 cause in three sentences with CK commit 331273b and ROCm/composable_kernel#3103, AI disclosure in prose, Test Plan with literal commands, no trailer; `prose.py` clean, ASCII; `jargon.py --port oidn` clean; `audit-commits` reports only the four known findings on 75bc1d9 (P3), none on 130cb6d. Pushed `06bdc4c..130cb6d moat-port`; `advance-head oidn 130cb6d`.

### Toolchain (job directory only, one GPU `HIP_VISIBLE_DEVICES=2` = W7800 PCI 0000:23:00.0, idle at start)
- ROCm 10.2.0 TheRock wheels into the job venv: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100,device-gfx1030,device-gfx1200,device-gfx1201,device-gfx90a,device-gfx942,device-gfx950]==10.2.0"`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; `rocm-sdk version` 10.2.0; `hipconfig --version` 7.17.26434. `$FLEET_VENV/bin` first on PATH, then `$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin`; `LD_LIBRARY_PATH=$ROCM_PATH/lib`.
- **Compiler the builds actually invoke** (from the caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++` (symlink to `lib/llvm/bin/clang++`), **AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)**. Host parts `/usr/bin/c++`.
- ISPC v1.32.0 Linux release tarball under the job directory; oneTBB from the image. Weights per the Q4 ruling (URL override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`; rt_alb.tza 1830792 bytes); `.gitmodules` untouched.

### Build with ROCm 10.2 (default target list, i.e. every RDNA/APU target plus gfx90a/gfx942/gfx950)
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j 16
```
112 s, 132 steps, **0 warnings**. Code objects (`objcopy --dump-section .hip_fatbin` + `clang-offload-bundler --list`): `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets (gfx1030-1036, gfx1100-1103, gfx1150-1152, gfx1200, gfx1201, gfx902/909/90c). So the **RDNA2 (gfx1030), RDNA4 (gfx1200/gfx1201) and CDNA (gfx90a/gfx942/gfx950) code paths all compile** against CK rocm-7.2.4 in this one build.
- ISA: gfx1100 WMMA code object, 144 `s_barrier`, every one preceded (after its last `ds_*` op) by `s_waitcnt lgkmcnt(0)`; **0** `s_waitcnt vmcnt(48) lgkmcnt(7)` (was 139/144 at the old pin). gfx1201: barriers preceded by `s_wait_dscnt 0x0` (gfx12 branch, unchanged). gfx1030 DL code object: 20 `s_barrier`, all after `s_waitcnt lgkmcnt(0)`.

### Results on gfx1100 (ROCm 10.2 build)
- `oidnDenoise --ld`: Device 0 "AMD Radeon Pro W7800 48GB", Type HIP, PCI 0000:23:00.0.
- `timeout 1800 oidnTest --device hip` x3: **All tests passed** each time (2517, 2532, 2535 assertions in 20 test cases; the count varies run to run on every platform, as recorded before).
- `timeout 3600 oidnTest --device cpu`: All tests passed (1820 assertions in 20 test cases).
- CPU-reference differential, the same 19 option sets x 3 sizes as every earlier validation (RT hdr, hdr+alb+nrm, ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed against the CPU float output of hdr+alb+nrm), fresh deterministic numpy PFM inputs (1920x1080, 1023x577, 257x129, seeds 1234-1236; hdr = albedo x shading x exponential noise, ldr clipped, normals normalized, directional N(0,0.5) clipped to [-1,1]), `oidnDenoise -d cpu -o ref.pfm` then `oidnDenoise -d hip -r ref.pfm`, default maxerror: **57/57 errors=0 in each of three runs**, avgerror 1.59e-4 to 7.8e-3 (RTLightmap dir highest, 6.9e-3 to 7.8e-3; RT hdr+alb+nrm balanced 1920x1080 6.58e-4). **The avgerror of every one of the 57 cases is identical across the three runs.**
- Determinism: three `oidnDenoise -d hip --hdr --alb --nrm` runs on identical input give bit-identical output (md5) at 257x129, 1023x577 and 1920x1080 (1 distinct of 3 at each size; the old pin gave 3 distinct of 3).

### ROCm 6.4.2 (upstream's stated minimum) against CK rocm-7.2.4: configures, compiles, and passes
- Packages: `comgr`, `hip-dev`, `hip-runtime-amd`, `hipcc`, `hsa-rocr`, `hsa-rocr-dev`, `rocm-core`, `rocm-device-libs`, `rocm-llvm`, `rocminfo`, `rocprofiler-register`, all `*.60402-120~24.04` from `https://repo.radeon.com/rocm/apt/6.4.2/` (noble), SHA256 of each checked against that repository's `Packages` index, unpacked with `dpkg -x` into `<jobdir>/deps/rocm642` (nothing installed into the image).
- Build in a clean environment (`env -i`, PATH = venv bin + `<rocm642>/opt/rocm-6.4.2/bin` + `/usr/bin:/bin`, no ROCm 10.2 on any path; `build.ninja` has no `_rocm_sdk` reference):
  ```
  cmake -G Ninja -S projects/oidn/src -B <jobdir>/build642 -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=OFF \
        -DROCM_PATH=<rocm642>/opt/rocm-6.4.2 -DHIP_CLANG_NUM_PARALLEL_JOBS=4
  cmake --build <jobdir>/build642 -j 16 -- -k 0
  ```
  Compiler `<rocm642>/opt/rocm-6.4.2/llvm/bin/clang++`, **AMD clang 19.0.0git (roc-6.4.2 25224)**. 103 steps, **0 errors, 0 warnings**; the CDNA probe accepted gfx90a, gfx942 and gfx950. Code objects: MFMA gfx90a/gfx942/gfx950, DL and WMMA the 19 RDNA/APU targets; gfx1100 WMMA 144 barriers, 0 `vmcnt(48) lgkmcnt(7)`.
- Beyond the compile check, the 6.4.2-built library was run against its own 6.4.2 runtime (`LD_LIBRARY_PATH=<rocm642>/lib`, `ldd` shows its `libamdhip64.so.6` and `libhsa-runtime64.so.1`) on the W7800: `oidnDenoise --ld` lists it, `oidnTest --device hip` **All tests passed (2475 assertions in 20 test cases)**, and the CPU-reference differential (references from the 10.2 build's CPU device; the 6.4.2 build has no CPU device) **57/57 errors=0**.
- So the bump implies **no new minimum**: ROCm 6.4.2 stays valid; the documented minimum is unchanged.

### Not changed, and why
- No CHANGELOG line for the CK update (the request was a gitlink-only commit). If upstream wants one, it is a one-line follow-up for whoever talks to the PR 302 author.

## Review 2026-11-25 (linux-gfx1100, delta 06bdc4c..130cb6d, CK gitlink 3e6d21ad -> a7ed94f7 rocm-7.2.4)

Independent child reviewer first (this job wrote the delta), then every finding re-checked here against the code. Negative control for the porter's scripts: the old head 06bdc4c rebuilt in a separate worktree with the same ROCm 10.2 toolchain gives `oidnTest --device hip` 22 of 2500 assertions failed and the differential 0/57 (RT hdr+alb+nrm balanced 1920x1080 errors=6220800/6220800, avgerror 0.0585). So the scripts detect the bug.

### Port Review: oidn (moat-port 130cb6d vs reviewed 06bdc4c)

#### Summary
130cb6d moves Composable Kernel to rocm-7.2.4 so that gfx11 LDS barriers wait for LDS (CK 331273b). Verdict: **Request Changes**. The gitlink change itself is correct, but it leaves a comment in the branch's own code false, and the branch's changelog does not mention the fix.

#### Port Correctness
1. **`devices/hip/ck_conv_mfma.cpp:6-10` and `:16`: the comment is false and the define is dead at the new CK.** The comment (written in 06bdc4c) says HIP's `warpSize` is not constexpr, "so Composable Kernel's ck::get_warp_size() cannot be used from constexpr code ... the macro then makes ck::get_warp_size() a constexpr 64". At a7ed94f7, `include/ck/utility/get_id.hpp:10-39` no longer reads `warpSize`: the device overload is `constexpr` and returns 64 under `__GFX9__` (32 otherwise), and the host overload calls `hipDeviceGetAttribute(hipDeviceAttributeWarpSize)` (changed by CK 6635d1bb8 "Remove usage of 'warpSize' variable as it has been deprecated (#2295)", then d6e49c5fd and f22740df8). No CK header in the MFMA TU's dependency set (`ninja -t deps`) uses `warpSize`, so `#define warpSize 64` (PR 302's line) has no effect. Both compilers define `__GFX9__` for gfx90a, gfx942 and gfx950 (ROCm 10.2 clang 24 and ROCm 6.4.2 clang 19, checked with `-dM -E`). Evidence that removing the define is safe: a scratch copy of the TU without it, compiled with the build's exact command, gives gfx90a/gfx942/gfx950 code objects with identical disassembly and identical code-object notes, and identical host `.text`. Only the path-derived `__hip_cuid_*` symbol differs. Fix (a new commit): drop `#define warpSize 64`, and reduce lines 6-10 to the wave64-only statement that the `#error` enforces, e.g. "This translation unit is compiled only for the CDNA targets (gfx90a, gfx942, gfx950), which are all wave64. The RDNA sources are wave32 and compiled separately." Keep the `#error`. Removing the define changes a line PR 302's author wrote (in a new commit; 75bc1d9 stays as written). The alternative that touches only our own lines is to reword the comment to say the define is kept for older Composable Kernel versions, but that leaves dead code; the orphan-cleanup rule favors dropping it. notes.md item 2 under "PR 302 design risks" has the same now-stale claim; it was true at the old pin.
2. **`CHANGELOG.md:4-14`: no entry for a user-visible correctness fix.** Both other branch commits add a bullet under "Changes since v2.5.1"; 130cb6d fixes wrong, nondeterministic output on every RDNA 3/3.5 GPU (gfx1100-1103, gfx1150-1152 share the kernels) and adds nothing. Fix: one bullet in upstream's style, e.g. "Fixed incorrect and nondeterministic output of the HIP device on AMD RDNA 3 and RDNA 3.5 GPUs, caused by a synchronization bug in the bundled Composable Kernel, which was updated to rocm-7.2.4." (The porter left it out because the request scoped a gitlink-only commit.)

#### Correction to earlier notes (not a defect in this delta)
- The earlier records (planner finding at line 63, porter "What remains unproven" at line 133, and the gfx90a and gfx942 validations) say `newHIPConv` never calls `isSupported()`, so a CK refusal would only show up as a failed launch. That is wrong. `core/unet_filter.cpp:589` calls `graph->isSupported()`, which loops over every op (`core/graph.cpp:429-431`), conv ops included (added by `addOp`, `graph.cpp:126`). `CKConvMFMA::isSupported()` (`ck_conv_mfma.cpp:168-171`) returns `conv.IsSupportedArgument(makeArgument())`, and the WMMA/DL TUs do the same (`ck_conv_wmma.cpp:149`, `ck_conv_dl.cpp:145`). So a CK refusal fails filter commit cleanly. At the new pin the XDL op's `IsSupportedArgument` also picks the wave64 or wave32 gridwise from the current device's warp size at run time; OIDN's tile has no wave32 variant, so a wave32 current device would be refused. OIDN's `DeviceGuard` sets the device on every API entry (`hip_device.cpp:152-163`), so that case does not arise. The child reviewer checked the new `IsSupportedArgument` against OIDN's layouts (G_NHW_C/G_K_YX_C/G_NHW_K, ConvSpec Default, f16) and found nothing that newly refuses them.

#### What else changed in CK that OIDN's TUs include (for the CDNA and gfx12 revalidations)
`ninja -t deps` over the nine HIP objects: 118 CK headers, of which 61 changed between the pins (+5928/-1485).
- `synchronization.hpp`: the gfx11 fix. gfx12 moves from one inline asm to the `s_wait_dscnt` intrinsic plus `s_barrier_signal`/`s_barrier_wait` asm (same semantics).
- `dynamic_buffer.hpp`: `__clang_major__ == 20` became `>= 20`, so with ROCm 10.2's clang 24 the buffer loads now go through `amd_buffer_addressing_builtins.hpp` (`__builtin_amdgcn_make_buffer_rsrc`) instead of the legacy path. Same range and dword3. This adds `s_and_b32 ..., 0xffff` address code to every kernel. ROCm 6.4.2's clang 19 keeps the legacy path.
- The XDL grouped-conv device op (882-line diff): a GridwiseGemm64/32 split, `IsValidCompilationParameter` gating of kernel bodies, CTranspose/NGCHW paths that OIDN's layouts do not use, and a 64-bit batch offset.
- Element-wise `Add`/`AddRelu<half,float,half>` now compute in f32. OIDN's CShuffle epilogue uses the `<half,half,half>` overloads, which are unchanged: 64 `v_pk_add_f16` before and after.
- `type_convert`: no f16 change. MFMA f16 32x32 and WMMA 16x16x16 instruction selection: unchanged.
- Per-target ISA, old vs new head, same compiler and flags, kernels paired by name:
  - **gfx90a/gfx942/gfx950 (MFMA):** identical counts of MFMA instructions (96/96/48), buffer and DS operations, 128 `v_cvt_f16_f32` and 64 `v_pk_add_f16`. Only the scalar address arithmetic and scheduling differ. LDS 24768, scratch 0, VGPR spills 0, AGPR 0; SGPR spills (to VGPR lanes) 0->2 on gfx90a/gfx942 and 16->18 on gfx950. All barriers are preceded by `lgkmcnt(0)`. The same math in a different schedule should give the same results, but it has not been run.
  - **gfx1200/gfx1201 (WMMA):** scheduling only, WMMA counts and LDS unchanged, 0 unsafe barriers.
  - **gfx1030 (DL):** same `v_dot2`/DS/buffer counts, address and waitcnt placement only, LDS 32768, all barriers safe in both.
  - **gfx1100/gfx1151:** old pin, all 144 barriers behind `vmcnt(48) lgkmcnt(7)` (86 with an LDS op still in flight); new pin, 0 unsafe.

#### Checked and correct
a7ed94f7 contains 331273b, is the commit tags rocm-7.2.0 through rocm-7.2.4 name, and is reachable from the `.gitmodules` URL (`git ls-remote ... 'refs/tags/rocm-7.2.4^{}'`). `__gfx11__` covers gfx1100-1103 and gfx1150-1152 (`ck.hpp:69-72`). `CK_EXPERIMENTAL_BLOCK_SYNC_LDS_WITHOUT_SYNC_VMEM` is 1. `llvm-mc` agrees with the commit message: 0xc07f = `lgkmcnt(0)` on gfx90a/gfx1030 and `vmcnt(48) lgkmcnt(7)` on gfx1100; 0xfc07 = `lgkmcnt(0)` on gfx1100. Commit hygiene: 70-character `[ROCm]` title (CK is HIP-only), AI disclosure in prose, Test Plan, no trailer, ASCII, `jargon.py --port oidn` clean. CK LICENSE unchanged. CUDA untouched. The ROCm 6.4.2 minimum still holds (porter section).

#### Recommendation
**Request Changes**: findings 1 and 2. Both remedies change oidn files beyond the gitlink-only commit Jeff asked for, so they wait for his word. Finding 1 also edits a line PR 302's author wrote. Per the request, this job stops here: no gfx1100 validation was recorded at 130cb6d. The porter-stage GPU evidence above (oidnTest 3/3, differential 57/57 x3, deterministic, ROCm 6.4.2 build and run) stands as evidence for 130cb6d. A follow-up that only rewords the comment, drops the define and adds a changelog line compiles to identical device code on every target. A gfx1100 validator could then take it with `codeobj_diff.py` and `carry-forward ... binary-equiv --host-checked` from a gfx1100 validation at 130cb6d, or with a full run at the new head.

### Owed after the fix round, at the final head (exact runs)
- **gfx90a, gfx942, gfx950 (each a full revalidation; carry-forward does not apply, because the CK update changes their device code, see the ISA comparison).** Use the ROCm 10.2 recipe from their 2026-11-23 sections (`rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0`, weights per Q4, default-target build `cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>`), after `git submodule update --init external/composable_kernel` so the CK checkout is a7ed94f7. Then:
  1. `timeout 1800 build/oidnTest --device hip` at least 3 times (all pass, 20/20 test cases each); `timeout 3600 build/oidnTest --device cpu` once.
  2. The CPU-reference differential, 19 option sets x 3 sizes (1920x1080, 1023x577, 257x129), 3 runs: 57/57 errors=0 each run, avgerror identical run to run, and 3 repeated `oidnDenoise -d hip --hdr --alb --nrm` outputs bit-identical at each size.
  3. `rocprofv3 --kernel-trace --stats` on one 1023x577 RT hdr+alb+nrm run: 20 `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle` dispatches (the kernel template signature changed at the new CK, so match on that name stem).
  4. Code objects: `ck_conv_mfma.cpp.o` = gfx90a/gfx942/gfx950 only. Disassemble that platform's object: MFMA count (96 `v_mfma_f32_32x32x8f16` / 96 `v_mfma_f32_32x32x8_f16` / 48 `v_mfma_f32_32x32x16_f16`), LDS 24768, scratch 0, every `s_barrier` preceded by `s_waitcnt lgkmcnt(0)`.
  5. `oidnBenchmark -d hip` for information. The new CK adds a few scalar instructions and SGPR spills (to VGPR lanes) per kernel, so compare with the 2026-11-23 numbers: RT hdr_alb_nrm 1080p was 17.16 ms on gfx90a, 4.94 ms on gfx942, and 2.85 ms on gfx950 (shared GPU).
  6. `git -C projects/oidn/src status --porcelain` empty and `jargon.py --port oidn` clean. The training smoke run is not owed again: it does not touch CK, and the gfx950/gfx942 runs stand.
- **nvcc check (mi355 host, nvcc 12.8), once at the final head.** Same procedure as the 2026-11-23 CUDA section (`cmake -G Ninja -B <build> -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8`, `cmake --build <build> -v`), compared against master 6602ee2: configure and build exit 0, 0 warnings, identical `ninja -t commands` in `devices/cuda/build`. The delta touches no CUDA file, and the CK submodule is not part of a CUDA build (it uses `external/cutlass`), so a no-op result is expected; the gate is per head.
- **gfx1201 / gfx1030 (optional, no fleet requirement):** the gfx12 WMMA and gfx10 DL kernels changed scheduling at the new CK. If an RDNA4 or RDNA2 host is available: oidnTest 3x plus the differential.
- **Windows (wave32/windows gate):** still queued last per the standing ruling, at the final head.

## Ruling 2026-11-25 (Jeff Daily): CK-bump review

(a) Drop `#define warpSize 64` (dead at CK rocm-7.2.4; identical code objects without it), reduce the comment to the wave64-only rule the `#error` enforces, and add a CHANGELOG bullet for the RDNA 3/3.5 fix, in a new commit on top (PR 302's commit stays untouched). gfx1100 then carries forward as binary-equiv; gfx90a, gfx942, gfx950 revalidate in full; nvcc follows. Queued until the token budget resets.

## Porter (linux-gfx942, 2026-11-30): ruling (a) of the CK-bump review, fork moat-port 30f70f2

One new commit on `moat-port`, no amend, rebase or force-push; 75bc1d9 (PR 302) untouched: **30f70f2** `[ROCm] HIP: drop warpSize macro from the MFMA convolutions` on top of 130cb6d.
- `devices/hip/ck_conv_mfma.cpp`: `#define warpSize 64` removed; the comment reduced to "This translation unit is compiled only for the CDNA targets (gfx90a, gfx942, gfx950), which are all wave64. The RDNA sources are wave32 and compiled separately." The `#error` is kept. The `#include <hip/hip_runtime.h>` (PR 302's line, originally there to declare `warpSize` before the macro) was left in: the ruling named only the define and the comment, and the include is harmless in a HIP TU.
- `CHANGELOG.md`, under "Changes since v2.5.1", after the two CDNA bullets, in upstream's style (no final period, like the v2.5.1 "Fixed ..." bullets): "Fixed incorrect and nondeterministic output of the HIP device on AMD RDNA 3 and RDNA 3.5 GPUs, caused by a synchronization bug in the bundled Composable Kernel, which was updated to rocm-7.2.4".
- Message: rationale, AI disclosure in prose, Test Plan with literal commands, no trailer. `jargon.py --port oidn` clean, `prose.py` clean on the body, `audit-commits oidn` reports only the four known P3 findings on 75bc1d9, none on 30f70f2. Pushed `130cb6d..30f70f2 moat-port` (the fleet guard refuses `git push origin` because it cannot resolve the remote name; `git push https://github.com/AMD-Ecosystem/oidn.git moat-port` is accepted). `advance-head oidn 30f70f2`. `classify 130cb6d 30f70f2`: `mixed`, not arch-independent (the `.cpp` token count changed).

### Toolchain (job directory only; GPU `HIP_VISIBLE_DEVICES=1` = MI300X PCI 0000:26:00.0, idle at start: 0% GFX, 284 MB VRAM)
- Host partition mode: **SPX / NPS1** on all eight GPUs (`amd-smi partition`), not CPX: the pinned device is a whole MI300X (304 CUs, 192 GB).
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950,device-gfx1100]==10.2.0" "torch[device-gfx942]==2.15.0+rocm10.2.0" OpenImageIO tensorboard` (OpenImageIO 3.2.3.0; resolver warnings against the image's 10.1 `rocm-sdk-device-*` links, harmless). `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; `rocm-sdk version` 10.2.0; `hipconfig --version` 7.17.26434. PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`. (The fleet guard refuses a pip command whose interpreter is spelled as a literal job path instead of `$FLEET_VENV/bin/python`.)
- **Compiler the builds actually invoke**: `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++`, **AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)**; host parts `/usr/bin/c++`.
- ISPC v1.32.0 and git-lfs v3.6.1 Linux release tarballs under `<jobdir>/deps`; weights per Q4 (`submodule.weights.url` override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`; rt_alb.tza 1830792 bytes). CK checkout a7ed94f71 (rocm-7.2.4). `.gitmodules` untouched.

### Build (default target list)
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j $MAX_JOBS     # MAX_JOBS=96
```
132 steps, exit 0, **0 warnings**. Porter sanity: `oidnTest --device hip` all passed (2424 assertions in 20 test cases).

### Code objects with and without the define (the review's check, repeated)
`ck_conv_mfma.cpp` compiled twice at the same source path with the exact command from `ninja -t commands CMakeFiles/OpenImageDenoise_device_hip.dir/ck_conv_mfma.cpp.o` (in `build/devices/hip/build`), once with the 130cb6d contents and once with 30f70f2's, to separate outputs. Bundles: gfx90a, gfx942, gfx950 and host, both. Unbundled per target (`objcopy --dump-section .hip_fatbin`, `clang-offload-bundler --unbundle`):
- `llvm-objdump -d --mcpu=<gfx>`: **identical** on gfx90a (4663 lines, 96 `v_mfma`), gfx942 (4706, 96), gfx950 (4741, 48).
- `llvm-readelf --notes`: **identical** on all three.
- Host `.text` of the object: identical (1698 bytes).
- Bytes: same length; the only differing bytes are the `__hip_cuid_<16 hex>` symbol name in `.dynstr` and `.strtab` (16 bytes each) and its entries in `.gnu.hash` (7) and `.hash` (2), on all three targets. The cuid hash depends on the output path too (a third compile of the new source to another `-o` gave a third cuid), so it is per compilation, not a content change.
So the commit cannot change device or host code for any CDNA target, and the file is not compiled for any RDNA target (`--no-offload-arch` on all 19).

## Review 2026-11-30 (linux-gfx942, delta 06bdc4c..30f70f2: CK rocm-7.2.4 gitlink 130cb6d plus 30f70f2)

An independent child reviewer went first, because this job wrote 30f70f2. This session then re-checked every finding against the code.

### Port Review: oidn (moat-port 30f70f2 vs reviewed 06bdc4c)

#### Summary
30f70f2 removes the dead `warpSize` macro from the MFMA translation unit, shortens its comment, and adds the RDNA 3/3.5 changelog bullet on top of the CK update. Verdict: **Request Changes**, for one orphaned include. 30f70f2 left it behind, and removing it edits another line of PR 302's commit, which ruling (a) did not cover.

#### Minimal Footprint
1. **`devices/hip/ck_conv_mfma.cpp:9`: `#include <hip/hip_runtime.h>` became an orphan in 30f70f2.**
   - PR 302 added it (75bc1d9) only to declare `warpSize` before `#define warpSize 64`. Its original comment said "The variable is declared by the HIP headers; the macro then makes ...".
   - With the macro gone, nothing needs it:
     - `hip_conv.h` (line 4) already brings in `hip_runtime.h`, at include depth 8 in the child's `-E -H` host preprocess. The clang HIP wrapper also includes it before line 1.
     - Line 9 produces no text in the preprocessed output.
     - The `#error` on lines 10-13 needs only compiler predefines.
   - The sibling TUs `ck_conv_wmma.cpp` and `ck_conv_dl.cpp` have no such include: lines 4-6 are `hip_conv.h`, `ck_conv.h` and the CK device op. That holds both on the branch and at upstream master 6602ee2.
   - The orphan-cleanup rule says an edit that leaves an include unused removes it in the same change.
   - Evidence that removing it is safe: a scratch copy of the TU without line 9, compiled at the same source path with the build's exact command, then the fork file restored (`git status --porcelain` empty). The gfx90a/gfx942/gfx950 code objects have identical disassembly and identical notes, and the host `.text` is identical. The only differing bytes are the per-compile `__hip_cuid` name in `.dynstr`/`.strtab` and its `.gnu.hash`/`.hash` entries.
   - **Fix:** a new commit that deletes line 9. 30f70f2 itself, 130cb6d and 75bc1d9 stay as they are.
   - **Alternative:** keep the include as a harmless redundancy. Nothing in the new comment claims anything about it.
   - Either way it is another change to a line PR 302's author wrote, beyond what ruling (a) named (the define and the comment). So it waits for Jeff's word.

#### Checked and correct (evidence, not findings)
- **The define is dead at CK a7ed94f71.**
  - `include/ck/utility/get_id.hpp:10-39`: the device `get_warp_size()` is constexpr, returning 64 under `__GFX9__`. The host overload uses `hipDeviceGetAttribute`.
  - Of the 550 `ninja -t deps` entries for the MFMA object, a word-grep for `warpSize` hits only HIP SDK headers and `core/kernel.h:242,276,293`, and no CK header. All of them are included through `hip_conv.h` before the old macro point.
  - Preprocessed host and gfx90a/gfx942/gfx950 device passes have 0 `warpSize` tokens after line 5.
  - The code objects are identical with and without the define (porter section, 2026-11-30).
- **The new comment matches the `#error` target list.** The RDNA targets get `--no-offload-arch` for this TU. `git grep -i -e warpsize -e 'warp size' -e get_warp_size -- . ':!external'` finds no remaining mention of the workaround in docs, the changelog or CMake.
- **The CHANGELOG bullet (CHANGELOG.md:15-17) is accurate.** `hip_device.cpp:102-103` enables gfx1100-1103 and gfx1150-1152, which is RDNA 3 and 3.5. It sits under "Changes since v2.5.1". Upstream's one-sentence bullets carry no final period, and this one carries none.
- **30f70f2 hygiene is clean.**
  - The title is 58 characters, with the `[ROCm]` prefix (the change is HIP-only).
  - The rationale is accurate, AI disclosure is in prose, and the Test Plan has fenced commands.
  - No trailer, ASCII only.
  - `jargon.py --port oidn` is clean. `audit-commits` reports only the four known P3 findings on 75bc1d9.
- **CK bump 130cb6d:** nothing beyond the 2026-11-25 review. CUDA builds use `external/cutlass` and no CUDA file changed. ROCm 6.4.2 is still the documented minimum (`doc/compilation.md:94`) and was built and run against CK 7.2.4 on 2026-11-25.

#### Recommendation
**Request Changes**: finding 1. As the request said, this job stops at a review that requests changes. **No gfx942 validation was run or recorded at 30f70f2**, and no gfx1100 carry-forward was attempted.

### For Jeff (one decision)
- **(a)** Delete `#include <hip/hip_runtime.h>` from `ck_conv_mfma.cpp` in a new commit. The code objects are shown identical above. The commit edits one more PR 302 line.
- **(b)** Keep it and rule the redundancy acceptable. The reviewer would then pass 30f70f2 as it stands.

Either way, the next round owes:
- the full gfx942 recipe at the final head;
- gfx90a and gfx950 full revalidation;
- the nvcc check;
- gfx1100: a `carry-forward ... binary-equiv --host-checked` needs a validation recorded at an earlier head (gfx1100 has `validated_sha` null and `failed_sha` 06bdc4c). Otherwise a gfx1100 rerun is owed.

### Prepared for the validator (not run on the GPU against this head except the porter's single sanity oidnTest)
- Scripts in this job's `agent_space/oidn/` (container-local): `gen_inputs.py` (numpy PFM inputs at 1920x1080/1023x577/257x129, seeds 1234-1236), `diff_run.py` (the 19 option sets x 3 sizes, CPU reference then `-d hip -r`), `gen_train.py` (16 train + 8 valid scenes, 384x384, half EXR via OpenImageIO 3.2.3.0).
- `training/preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid` ran (CPU-only, exit 0).

## Jeff Daily's ruling of 2026-11-30 on the 30f70f2 review

(a): remove the now-unused `#include <hip/hip_runtime.h>` from `devices/hip/ck_conv_mfma.cpp` in one more new commit (PR 302's commit stays untouched), then review and linux-gfx942 validation at the new head.

## Porter (linux-gfx942, 2026-11-30, second round): ruling (a) of the 30f70f2 review, fork moat-port de22f7c

One new commit on `moat-port`, no amend, rebase or force-push; 75bc1d9 (PR 302), 06bdc4c, 130cb6d and 30f70f2 untouched: **de22f7c** `[ROCm] HIP: drop unused hip_runtime.h include from MFMA convolutions` (68 chars) on top of 30f70f2. It deletes only line 9 of `devices/hip/ck_conv_mfma.cpp` (`#include <hip/hip_runtime.h>`); the wave64 comment now sits directly above the `#error` block. Message: rationale (the include declared `warpSize` for the removed macro; `hip_conv.h` already brings in the HIP runtime header; the `#error` needs only predefines; the RDNA TUs have no such include), AI disclosure in prose, Test Plan with literal commands, no trailer, ASCII. `jargon.py --port oidn` clean, `prose.py` clean on the body, `audit-commits oidn` reports only the four known P3 findings on 75bc1d9. Pushed `30f70f2..de22f7c moat-port` (by URL, as before); `git ls-remote` shows de22f7c. `advance-head oidn de22f7c`. `classify 30f70f2 de22f7c`: `mixed` (token count differs), not inert.

### Toolchain (job directory only)
- Pinned GPU `HIP_VISIBLE_DEVICES=4`, idle at start (no process on it, 490 MB VRAM used). **This host is partitioned: CPX compute mode, NPS1 memory** (`amd-smi partition`: accelerator type CPX on every physical GPU). The pinned device is one CPX partition of an MI300X: "AMD Instinct MI300X", `gfx942:sramecc+:xnack-`, **38 CUs, 24 GiB** (`torch.cuda.get_device_properties`: `multi_processor_count` 38, 23.998 GiB; amd-smi 24574 MB VRAM), HIP PCI 0000:05:00.0 (amd-smi GPU 4, BDF 0000:05:00.4). The earlier gfx942 runs used a whole SPX device (304 CUs, 192 GB) on another host.
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" "torch[device-gfx942]==2.15.0+rocm10.2.0" OpenImageIO tensorboard` (OpenImageIO 3.2.3.0, torch 2.15.0+rocm10.2.0; resolver warnings against the image's 10.1 `rocm-sdk-device-*` links, harmless). `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`, `ulimit -c 0`.
- **Compiler the builds actually invoke** (caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++`, **AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)**; host parts `/usr/bin/c++`.
- ISPC v1.32.0 and git-lfs v3.6.1 release tarballs under `<jobdir>/deps`. Weights per Q4 (URL override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`; rt_alb.tza 1830792 bytes). CK a7ed94f71 (rocm-7.2.4). `.gitmodules` untouched.

### Two clean builds, same source tree (default target list), MAX_JOBS=192
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/<builddir> -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/<builddir> -j $MAX_JOBS
```
- 30f70f2 into `build-30f70f2`: 105 s, 132 steps, exit 0, 0 warnings.
- de22f7c into `build` (fresh directory): 106 s, 132 steps, exit 0, **0 warnings** (configure and build logs).

### Code objects: de22f7c vs 30f70f2
- `ck_conv_mfma.cpp.o` bundles: gfx90a, gfx942, gfx950 and host, both builds.
- Unbundled per target (`objcopy --dump-section .hip_fatbin`, `clang-offload-bundler --unbundle --targets=hipv4-amdgcn-amd-amdhsa--<gfx>`): `llvm-objdump -d --mcpu=<gfx>` **identical** on gfx90a (4664 lines, 96 `v_mfma`), gfx942 (4707, 96), gfx950 (4742, 48); `llvm-readelf --notes` **identical** on all three; same code-object sizes (80976 / 81128 / 81568). The 41 differing bytes per target all fall in `.dynstr` (15), `.strtab` (15), `.gnu.hash` (8) and `.hash` (3): the `__hip_cuid_<16 hex>` name (59fa37b300477981 vs 7e6cf6b84ebbe1f8; it follows the output path) and its hash entries.
- Host `.text` of the object: identical (1698 bytes).
- `python3 utils/codeobj_diff.py projects/oidn/src/build-30f70f2 projects/oidn/src/build`: **verdict=identical** for all eight outputs (both `libOpenImageDenoise_device_hip.so.2.5.1` copies, core, cpu device, the main library, oidnTest, oidnDenoise, oidnBenchmark).

### Porter sanity on the pinned partition
`timeout 1800 build/oidnTest --device hip`: All tests passed (2529 assertions in 20 test cases). `oidnDenoise --ld`: Device 0 "AMD Instinct MI300X", Type HIP. `git -C projects/oidn/src status --porcelain` empty (build directories are ignored).

## Review 2026-11-30, second round (linux-gfx942, delta 06bdc4c..de22f7c: 130cb6d CK rocm-7.2.4, 30f70f2, de22f7c)

An independent child reviewer went first, because this job wrote de22f7c. This session then re-checked each item against the code.

### Port Review: oidn (moat-port de22f7c vs reviewed 06bdc4c)

#### Summary
The delta moves Composable Kernel to rocm-7.2.4 (the gfx11 LDS-barrier fix), drops the dead `warpSize` macro and then the orphaned `hip_runtime.h` include from the MFMA TU, and adds the RDNA 3/3.5 changelog bullet. Verdict: **Approve** (review-passed at de22f7c). No defect in the delta.

#### Correction to earlier notes (not a defect in this delta)
- "Review 2026-11-30", finding 1, says "The clang HIP wrapper also includes it before line 1." That is wrong for ROCm 10.2's clang. `__clang_hip_runtime_wrapper.h` includes only `hip/hip_version.h`, the math declarations and the cmath/stdlib wrappers. The only route by which `hip/hip_runtime.h` reaches `ck_conv_mfma.cpp` is `hip_conv.h` -> `core/conv.h` -> ... -> `common/platform.h:151-152`, under `OIDN_COMPILE_HIP`, which `platform.h:32-33` defines from `__HIPCC__`. The child found it first at preprocessed line 80160, inside the `hip_conv.h` include, before the main file resumes. That route is unconditional in every HIP compile, so the removal stands. de22f7c's message says only "hip_conv.h already brings in the HIP runtime header", which is correct.

#### Note for the validator (not a defect)
- The Test Plans of 30f70f2 and de22f7c list `build/oidnTest --device hip` and `build/oidnTest --device cpu` on an MI300X. The porter rounds recorded only the HIP run. The gfx942 validation at de22f7c runs and records both. The messages cannot be amended and need not be: they name commands, not results. Also, de22f7c's Test Plan says "separate build directories" but shows `-B build` once; that is acceptable.

#### Verified (by the child, re-checked here where marked)
- **de22f7c: the include is unused.**
  - Host and `--cuda-device-only` gfx90a/gfx942/gfx950 `-E -H` preprocesses succeed.
  - The `#error` block uses only `__HIP_DEVICE_COMPILE__`/`__gfx*__` predefines.
  - No HIP type or macro is used before `ck_conv.h`.
  - The comment now directly above the `#error` matches its target list.
  - Re-checked here: wrapper includes and the `platform.h` chain, as above.
- **Code objects (reproduced by the child from the two clean builds).**
  - `ck_conv_mfma.cpp.o`: gfx90a/gfx942/gfx950 disassembly and notes identical. MFMA counts 96/96/48, sizes 80976/81128/81568.
  - 41 differing bytes per target, all from the `__hip_cuid` name: `.dynstr` 15, `.strtab` 15, `.gnu.hash` 8, `.hash` 3.
  - Host `.text` identical.
  - Independently, scratch compiles of the TU as it stands at 30f70f2 and at 130cb6d, outside the fork with the same flags, give code identical to the de22f7c build. So every `.cpp` change in the delta is code-neutral on every CDNA target, and the TU is never compiled for the RDNA/APU targets (`--no-offload-arch` on all 19).
- **30f70f2.**
  - CK a7ed94f `include/ck/utility/get_id.hpp:10-21`: the device `get_warp_size()` is constexpr, 64 under `__GFX9__`.
  - `git grep -w warpSize` over CK `include`/`library/include` finds nothing.
  - The only `warpSize` left in the fork is `hip_device.cpp:179` `prop.warpSize`, a runtime query.
  - CHANGELOG.md:15-17 is accurate: `hip_device.cpp:102-104` enables gfx1100-1103 and gfx1150-1152; `ck.hpp:69-72` defines `__gfx11__` for all of them.
  - The de22f7c build's `ck_conv_wmma.cpp.o` has 144 `s_barrier` and 0 `vmcnt(48) lgkmcnt(7)` on each of gfx1100/1101/1102/1103/1150/1151/1152.
- **130cb6d.**
  - The gitlink a7ed94f71 is `rocm-7.2.4^{}` (`git ls-remote`). rocm-7.2.0 through 7.2.4 name the same commit.
  - 331273b is an ancestor, and no tag older than rocm-7.2.0 contains it.
  - The CK LICENSE is unchanged.
  - No CUDA file references CK.
  - Otherwise as in the 2026-11-25 review.
- **Hygiene.**
  - Titles are 70/58/68 characters, all `[ROCm]`; each commit is HIP-only.
  - Bodies are ASCII, disclose the AI agent in prose, carry a fenced Test Plan, and have no trailer.
  - `jargon.py --port oidn` is clean.
  - The remote `moat-port` is de22f7c, and 75bc1d9 is untouched.
  - The delta touches only `devices/hip/ck_conv_mfma.cpp`, `CHANGELOG.md` and the CK gitlink. No CUDA or CPU path is touched.
- **Lessons.** The two lessons in scope (one CK XDL tile for all of CDNA; CK before rocm-7.2.0 racing on gfx11) are already promoted and still accurate.

#### Recommendation
**Approve.**

## Validation 2026-11-30 (linux-gfx942, AMD Instinct MI300X CPX partition, fork moat-port de22f7c)

Full revalidation at de22f7c with the whole recipe of the 2026-11-23 gfx942 run. This is not a carry-forward: CK changed under the MFMA path between 06bdc4c and this head. Toolchain, build and compiler are those of this job's porter section above: ROCm 10.2.0 TheRock wheels in `$FLEET_VENV`, AMD clang 24.0.0git (bdc35841c97f), and the clean `projects/oidn/src/build` at de22f7c (0 warnings). All GPU runs were under `ulimit -c 0` and `timeout`.
- **Device:** `HIP_VISIBLE_DEVICES=4`, idle at start and end (`amd-smi process -g 4`: no processes).
- **The host is partitioned, CPX / NPS1.** The pinned device is one XCD of an MI300X: **38 CUs** (rocprofv3 agent info `Cu_Count` 38, `Num_Xcc` 1, `Simd_Count` 152) and **24 GiB** (24574 MB). The 2026-11-23 gfx942 run had a whole SPX MI300X (304 CUs, 192 GB). Correctness runs do not depend on this; timings do.

### Tests
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2535, 2532 and 2538 assertions in 20 test cases, 31 s each.
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**, 10 s. (This also covers the `--device cpu` command in the 30f70f2/de22f7c Test Plans.)

### CPU-reference differential
The same 19 option sets x 3 sizes as every earlier validation.
- **Option sets:** RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir. On HIP only: -t half, --maxmem 256, --inplace, --buffer device and --buffer managed, compared with the CPU output for balanced hdr+alb+nrm.
- **Inputs:** fresh deterministic numpy PFM inputs at 1920x1080, 1023x577 and 257x129, seeds 1234-1236. hdr = albedo x shading x exponential noise, ldr = hdr clipped, normals normalized, directional N(0, 0.5) clipped to [-1, 1].
- **Method:** `oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror.
- **Result:** **57/57 errors=0 in each of 3 runs.** The avgerror of every case is identical across the three runs. avgerror ranges from 1.60e-4 to 6.66e-4 on every set except RTLightmap dir, which gives 6.9e-3 to 7.8e-3 (the highest, as before). RT hdr+alb+nrm balanced 1920x1080 gives 6.62e-4.
- **Determinism:** 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs are bit-identical (md5) at each size: 1 distinct output of 3 at 1920x1080, 1023x577 and 257x129.

### MFMA path dispatch and code object
- **Kernel trace:** `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run.
  - 49 dispatches on the gfx942 agent.
  - **20 are `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`**: 16 AddRelu (5.17 ms total) and 4 Add (1.90 ms).
  - Dispatch resources: workgroup 256, LDS 25088 (allocation granule), scratch 0, VGPR 124, SGPR 112. The trace reports Accum_VGPR 52, which looks like the unified-register-file accum offset: the code object has `.agpr_count` 0.
- **Code object:** `ck_conv_mfma.cpp.o` = gfx90a/gfx942/gfx950 only. The gfx942 object:
  - **96 `v_mfma_f32_32x32x8_f16`**;
  - `.wavefront_size: 64`;
  - `.group_segment_fixed_size` 24768, private segment 0;
  - VGPR/SGPR spills 0, AGPR 0, VGPRs max 124, SGPRs max 106, max workgroup 256;
  - **24/24 `s_barrier` preceded by `s_waitcnt lgkmcnt(0)`**.

### Benchmark
`oidnBenchmark -d hip` is information only. It ran on an idle partition of 38 CUs, one eighth of the SPX device the 2026-11-23 numbers came from.
- RT hdr_alb_nrm: 1920x1080 26.21 ms, 3840x2160 109.45 ms, 1280x720 11.56 ms.
- RT hdr_calb_cnrm 1920x1080: 46.52 ms.
- RTLightmap: 2048x2048 52.62 ms.

The full device gave 4.94 / 19.52 / 2.23, 8.59 and 9.39 ms. The ratio, 5.3x to 5.6x, is within the 8x CU ratio, so this is no evidence of a slowdown from the CK update. A per-CU comparison would need an SPX host.

### Training smoke run (Q5 ruling)
- **Setup:** ROCm PyTorch 2.15.0+rocm10.2.0, OpenImageIO 3.2.3.0, tensorboard. `PYTHONPATH=$ROCM_PATH/share/amd_smi` on the torch processes only (device "AMD Instinct MI300X").
- **Data:** a synthetic dataset written with OpenImageIO, half EXR, 384x384, 16 train and 8 valid scenes. Each scene has `sceneNN_0004spp`/`_0016spp`/`_ref` x hdr/alb/nrm: procedural albedo and normals, ref = albedo x shading, noisy = ref x Gamma(spp, 1/spp). That gives 32 training and 16 validation images, so validation runs.
- **Commands,** run from a scratch directory with the training scripts by path:
  ```
  python preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
  python train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results --epochs 20 --valid_epochs 5 --save_epochs 10 --seed 1 -r gpu_default
  python train.py ... --seed 1 -r gpu_fp32 -p fp32 --compile disable
  python train.py ... --seed 1 -r cpu_fp32 -d cpu          # OMP_NUM_THREADS=32
  python infer.py -D data -R results -r gpu_default -i valid -O infer_gpu --metric psnr ssim   (and -d cpu -O infer_cpu)
  python export.py -R results -r gpu_default -o smoke.tza
  oidnDenoise -d cpu --hdr ... --alb ... --nrm ... -w smoke.tza -o w.pfm; oidnDenoise -d hip ... -w smoke.tza -r w.pfm
  ```
- **Exit status:** every step exits 0. Nothing in `training/` needed changing.
- **Seeded loss over 20 epochs** (train, then valid at epoch 20):
  - CPU fp32: 0.569467 -> 0.499476, valid 0.517327.
  - GPU fp32 eager: 0.569467 -> 0.499476, valid 0.517327. **Identical to CPU in all 24 train and valid values** at the printed precision.
  - GPU defaults (mixed precision + `torch.compile(mode='reduce-overhead')`): 0.569454 -> 0.499474, valid 0.517331. Max difference from CPU 1.4e-5.
- **Timing:** epoch 1 took 11m34s (defaults) and 11m37s (fp32 eager) on the GPU: Inductor/Triton compile and MIOpen first-use find. Later epochs ran at 137-179 images/s (defaults) and 70-78 images/s (fp32). CPU epochs ran at about 6 images/s; the CPU run finished in 1m52s.
- **Inference, GPU vs CPU, same checkpoint:** psnr_avg 4.7667 and ssim_avg 0.1943 on both, 16 images. Per-pixel max abs difference 2.5e-4 on outputs of mean magnitude 1.4e-2. The low PSNR comes from the undertrained 40-step model and is identical on CPU.
- **The ROCm-trained weights load into the HIP device:** `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza` gives errors=0 at 1920x1080, 1023x577 and 257x129, avgerror 8.03e-5, 8.05e-5 and 8.15e-5. smoke.tza is 7698439 bytes.

### Integrity and gates
- `git -C projects/oidn/src status --porcelain` is empty at de22f7c (= `head_sha`). `jargon.py --port oidn` is clean. `moatlib.py audit-clean` OK.
- **CUDA no-regression compile at de22f7c: cuda-not-validated on this host** (no nvcc, no `/usr/local/cuda*`, no `/opt/conda/envs/cuda-12.8`). It is owed by the mi355 host.

### Still owed at de22f7c (exact runs, per "Owed after the fix round" in the 2026-11-25 review)
- **linux-gfx90a and linux-gfx950: each a full revalidation.** Their `validated_sha` is 06bdc4c and CK changed their device code. Use the same ROCm 10.2 recipe and default-target build, then:
  - `oidnTest --device hip` x3 and `--device cpu` x1;
  - the 19x3 differential x3, with identical avgerror and 3 bit-identical outputs per size;
  - a rocprofv3 trace with 20 `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle` dispatches;
  - a code-object check: 96 `v_mfma_f32_32x32x8f16` on gfx90a, 48 `v_mfma_f32_32x32x16_f16` on gfx950, LDS 24768, scratch 0, every barrier behind `lgkmcnt(0)`;
  - the benchmark for information;
  - a clean tree and `jargon.py`.
  - The training smoke run is not owed again (it does not touch CK), but it is cheap if wanted.
- **linux-gfx1100: a rerun (full validation) at de22f7c.** It is still `validation-failed` at 06bdc4c with `validated_sha` null, so there is nothing to carry forward from. The porter evidence from 2026-11-25 at 130cb6d (oidnTest 3/3, differential 57/57 x3, deterministic) supports a pass, but it is not a validation record. Run oidnTest hip x3 + cpu, the differential x3 with determinism, a check that the gfx1100 WMMA ISA has 144 `s_barrier` and 0 `vmcnt(48) lgkmcnt(7)`, and a rocprofv3 trace of the `kernel_grouped_conv_multiple_d_wmma_cshuffle` dispatches. That satisfies the wave32 gate at this head.
- **nvcc check (mi355 host, nvcc 12.8), once at de22f7c:** the 2026-11-23 procedure (`-DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8`, compared with master 6602ee2). Expect configure and build exit 0, 0 warnings, and identical `ninja -t commands` in `devices/cuda/build`.
- **Windows:** still queued last per the standing ruling.

## CUDA no-regression compile at de22f7c (linux mi355 host, nvcc 12.8, 2026-12-01)

Compile and link only; no GPU used or pinned. Run-time behaviour of the CUDA device: **cuda-not-validated**. Not a porter round: no lock, no stage change, nothing pushed to the fork. Discharges the "nvcc check ... once at de22f7c" item above.

Toolchain: nvcc 12.8 (V12.8.93, `/usr/local/cuda-12.8`), host gcc 13.3.0 (Ubuntu 24.04), CMake 3.31.6 and Ninja 1.13.0 from the job venv (`$FLEET_VENV/bin` first on PATH). Fresh clone of the fork in the job's scratch space; only `weights` and `external/cutlass` initialised (`git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git` locally, since the relative URL does not resolve under the fork owner). Both commits pin the same `external/cutlass` d55f6be and `weights` 28883d1; `external/composable_kernel` (a7ed94f at de22f7c, 3e6d21a at master) is not part of a CUDA build and was not initialised. Same source directory for both builds; CPU device off (needs ISPC; untouched by the diff), as in the 2026-11-23 run.
```
git checkout de22f7c   # then again with: git checkout 6602ee2  (master, merge-base of moat-port)
git submodule init weights external/cutlass
git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git
git submodule update weights external/cutlass
cmake -G Ninja -B ../build-head -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build ../build-head -j 32 -v
```
- Configure and build exit 0 at both (144 verbose log lines each; head build 30 s wall). Outputs at both: `libOpenImageDenoise.so`, `libOpenImageDenoise_core.so`, `libOpenImageDenoise_device_cuda.so.2.5.1` (NEEDED `libcuda.so.1`), `libcurtn.a`, `libOpenImageDenoise_utils.a`, `oidnTest`, `oidnDenoise`, `oidnBenchmark`. 4 CUDA objects (`cuda_engine.cu`, `cuda_conv.cu`, `cutlass_conv_sm75.cu`, `cutlass_conv_sm80.cu`), gencode sm_75, sm_80, sm_90, sm_100, sm_120.
- Warnings: 0 at head, 0 at master (`grep -ci warning` over the full verbose logs); errors 0.
- Compile and link lines, build-dir path normalised: `ninja -t commands` in `devices/cuda/build` **identical** (12 commands), and at the top level **identical** (103 commands). The verbose build logs differ only in the "Configuring done (N s)" timing line.
- CMake caches: CUDA sub-build identical. Top-level differs only by the `OIDN_HIP_GFX950:BOOL=ON` entry, as at 06bdc4c.
- Objects: 86 build outputs compared. All 73 host objects and static libraries byte-identical. The 4 CUDA objects differ, and so do the libraries and apps built from them; for the host binaries (`libOpenImageDenoise.so.2.5.1`, `oidnTest`) `.text`, `.rodata` and `.data` are byte-identical and `strings` differs only in the build-tree RUNPATH (`build-head` vs `build-master`). `libOpenImageDenoise_device_cuda.so.2.5.1` is 3520760 bytes at both.
- Device code: 15 cubins extracted with `cuobjdump -xelf all`. `cuda_conv` and `cuda_engine` (10 cubins) byte-identical. The 5 CUTLASS cubins differ only through nvcc's per-invocation `_INTERNAL_<hash>_..._cu_<random>_<pid>` names (seen at 06bdc4c too); with those normalised, symbol tables (value, size, name) and section headers match, and every `.text.*` kernel section is byte-identical (8/8 sm_75, 8/8 sm_80, 16/16 sm_90, 32/32 sm_100, 32/32 sm_120).

**Verdict: no CUDA regression at de22f7c.** Same configuration, compile and link lines as master, no warnings, identical kernel code. No fix proposed.
## Validation 2026-12-01 (linux-gfx950, AMD Instinct MI355X, fork moat-port de22f7c)

Full revalidation at de22f7c, the whole recipe of the 2026-11-30 gfx942 run, so the platforms compare line by line. This is not a carry-forward: the Composable Kernel update (130cb6d, CK a7ed94f71 rocm-7.2.4) changed the gfx950 device code since this platform's `validated_sha` 06bdc4c. All GPU runs were under `ulimit -c 0` and `timeout`.
- **Device:** `HIP_VISIBLE_DEVICES=1` (dispatcher pin), idle at start (`amd-smi`: no process, 0% GFX) and through the runs. Host partition **SPX / NPS1** on all eight GPUs, so the pinned device is a whole MI355X: rocprofv3 agent info `Cu_Count` 256, `Num_Xcc` 8, wavefront 64. (The 2026-11-23 gfx950 runs were on a GPU another tenant held at 100%; these are the first gfx950 numbers on an idle device.)

### Toolchain (job directory only)
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" "torch[device-gfx950]==2.15.0+rocm10.2.0" OpenImageIO tensorboard` (torch 2.15.0+rocm10.2.0, OpenImageIO 3.2.3.0; resolver warnings against the image's 10.1 `rocm-sdk-device-*` links, harmless). `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; `rocm-sdk version` 10.2.0; `hipconfig --version` 7.17.26434. PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`. No system ROCm.
- **Compiler the builds actually invoke** (caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++`, **AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)**, the same as the gfx942 run; host parts `/usr/bin/c++` (gcc 13.3.0).
- ISPC v1.32.0 Linux release tarball under `<jobdir>/deps`; git-lfs and oneTBB from the image. Fork clone `projects/oidn/src` at de22f7c, `protect-fork` installed. Weights per Q4 (`submodule.weights.url` override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`; rt_alb.tza 1830792 bytes). CK checkout a7ed94f71. `.gitmodules` untouched.

### Build (default target list), MAX_JOBS=42
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j $MAX_JOBS
```
68 s configure + build, 132 steps, exit 0, **0 warnings** (configure and build logs). `oidnDenoise --ld`: Device 0 "AMD Instinct MI355X", Type HIP; Device 1 the EPYC 9575F CPU.

### Tests
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2457, 2421 and 2388 assertions in 20 test cases, about 2 s each. Run once more under `rocprofv3 --kernel-trace`, it passes and makes 7195 dispatches, 4106 of them `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`, so the short time is the whole MI355X, not a skipped device.
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**, 8 s.

### CPU-reference differential
The same 19 option sets x 3 sizes as every earlier validation.
- **Option sets:** RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir. On HIP only: -t half, --maxmem 256, --inplace, --buffer device and --buffer managed, compared with the CPU output for balanced hdr+alb+nrm.
- **Inputs:** freshly written deterministic numpy PFM inputs at 1920x1080, 1023x577 and 257x129, seeds 1234-1236 (not the same images as earlier runs). hdr = albedo x shading x exponential noise, ldr = hdr clipped, normals normalized, directional N(0, 0.5) clipped to [-1, 1].
- **Method:** `oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror.
- **Result:** **57/57 errors=0 in each of 3 runs.** The avgerror of every case is identical across the three runs. avgerror ranges from 1.18e-4 to 6.99e-4 on every set except RTLightmap dir, which gives 7.03e-3 to 7.11e-3 (the highest, as on every platform). RT hdr+alb+nrm balanced gives 6.15e-4 (1920x1080), 6.21e-4 (1023x577), 6.11e-4 (257x129).
- **Determinism:** 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs are bit-identical (md5) at each size: 1 distinct output of 3 at 1920x1080, 1023x577 and 257x129.

### MFMA path dispatch and code object
- **Kernel trace:** `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run.
  - 49 dispatches, all on the gfx950 agent.
  - **20 are `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`**: 16 AddRelu (0.70 ms total) and 4 Add (0.25 ms). The rest: 16 copyBuffer, 4 pool, 4 upsample, 3 autoexposure, 1 input process, 1 output process.
  - Dispatch resources of the XDL kernel: workgroup 256, LDS 25088 (allocation granule), scratch 0, VGPR 112, Accum_VGPR 0, SGPR 112.
- **Code object:** `ck_conv_mfma.cpp.o` bundles gfx90a, gfx942, gfx950 and host only (`objcopy --dump-section .hip_fatbin`, `clang-offload-bundler --list`). Unbundled per target, `llvm-objdump -d --mcpu=<gfx>`:
  - gfx90a 96x `v_mfma_f32_32x32x8f16`, gfx942 96x `v_mfma_f32_32x32x8_f16`, **gfx950 48x `v_mfma_f32_32x32x16_f16`** (the double-rate instruction); code-object sizes 80976 / 81128 / 81568, the same as the gfx942 validator's de22f7c build.
  - gfx950 `llvm-readelf --notes`, four kernels: `.wavefront_size: 64`, `.group_segment_fixed_size` 24768, `.private_segment_fixed_size` 0, `.vgpr_spill_count` 0, `.agpr_count` 0, max workgroup 256; VGPRs 111/64/111/72, SGPRs 106/69/106/69.
  - **SGPR spills: 18 on the two larger kernels** (0 on the other two), spilled to VGPR lanes; the private segment is 0, so there is no scratch traffic. At 06bdc4c (old CK) the same two kernels reported 16. Performance note only; gfx90a and gfx942 report 0.
  - **24/24 `s_barrier` are covered by `s_waitcnt lgkmcnt(0)`** with no LDS operation in between: 23 directly follow it; in the remaining one (the epilogue of the Add kernel) the wait is followed by `s_nop 1` and four `v_cvt_f16_f32` before the barrier.

### Benchmark
`oidnBenchmark -d hip` is information only. It ran on an idle whole MI355X.
- RT hdr_alb_nrm: 1920x1080 2.79 ms, 3840x2160 11.66 ms, 1280x720 1.37 ms.
- RT hdr_calb_cnrm 1920x1080: 4.90 ms.
- RTLightmap: 2048x2048 5.37 ms (4096x4096 23.94 ms).

The porter's 06bdc4c numbers (old CK, a GPU shared with another tenant) were 2.85 / 11.98 / 1.41 ms and RTLightmap 2048x2048 5.48 ms; the 2026-11-23 validator's (GPU at 100% from another job) were 9.78 / 20.44 / 11.69 ms, 8.91 ms and 8.44 ms. So no slowdown from the CK update.

### Training smoke run (Q5 ruling)
- **Setup:** ROCm PyTorch 2.15.0+rocm10.2.0, OpenImageIO 3.2.3.0, tensorboard. `PYTHONPATH=$ROCM_PATH/share/amd_smi` on the torch processes only (`torch.cuda.device_count()` 1, "AMD Instinct MI355X", `gfx950:sramecc+:xnack-`).
- **Data:** a synthetic dataset written with OpenImageIO, half EXR, 384x384, 16 train and 8 valid scenes. Each scene has `sceneNN_0004spp`/`_0016spp`/`_ref` x hdr/alb/nrm: procedural albedo and normals, ref = albedo x shading, noisy = ref x Gamma(spp, 1/spp). That gives 32 training and 16 validation images, so validation runs.
- **Commands,** run from a scratch directory with the training scripts by path:
  ```
  python preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
  python train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results --epochs 20 --valid_epochs 5 --save_epochs 10 --seed 1 -r gpu_default
  python train.py ... --seed 1 -r gpu_fp32 -p fp32 --compile disable
  python train.py ... --seed 1 -r cpu_fp32 -d cpu          # OMP_NUM_THREADS=32
  python infer.py -D data -R results -r gpu_default -i valid -O infer_gpu --metric psnr ssim   (and -d cpu -O infer_cpu)
  python export.py -R results -r gpu_default -o smoke.tza
  oidnDenoise -d cpu --hdr ... --alb ... --nrm ... -w smoke.tza -o w.pfm; oidnDenoise -d hip ... -w smoke.tza -r w.pfm
  ```
- **Exit status:** every step exits 0. Nothing in `training/` needed changing.
- **Seeded loss over 20 epochs** (train, then valid at epoch 20):
  - CPU fp32: 0.555050 -> 0.491664, valid 0.511851.
  - GPU fp32 eager: 0.555050 -> 0.491664, valid 0.511851. **Identical to CPU in all 24 train and valid values** at the printed precision.
  - GPU defaults (mixed precision + `torch.compile(mode='reduce-overhead')`): 0.555038 -> 0.491670, valid 0.511860. Max difference from CPU 1.9e-5.
- **Timing:** epoch 1 took 11 s (defaults) and 16 s (fp32 eager): a gfx950 MIOpen user find-db from earlier work on this host already existed under `~/.config/miopen`. Later epochs ran at 316-507 images/s (defaults) and 260-284 images/s (fp32); CPU at about 7 images/s.
- **Inference, GPU vs CPU, same checkpoint:** psnr_avg 5.5567 vs 5.5568 and ssim_avg 0.1969 on both, 16 images. Per-pixel max abs difference 1.4e-4 on outputs of mean magnitude 1.1e-2. The low PSNR comes from the undertrained 40-step model and is the same on CPU.
- **The ROCm-trained weights load into the HIP device:** `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza` gives errors=0 at 1920x1080, 1023x577 and 257x129, avgerror 7.13e-5, 7.13e-5 and 7.28e-5. smoke.tza is 7698439 bytes.

### CUDA no-regression compile at de22f7c (this host, nvcc 12.8)
Compile and link only; no NVIDIA GPU. Run-time behavior of the CUDA device: **cuda-not-validated**.
- Toolchain: nvcc 12.8 (V12.8.93, `/usr/local/cuda-12.8`), host gcc 13.3.0, CMake 3.31.6 and Ninja 1.13.0 from the job venv. A separate fresh clone of the fork (so the validated `projects/oidn/src` stayed at de22f7c), submodules `external/cutlass` d55f6be (v4.3.3) and `weights` 28883d1 (URL override), the same submodule SHAs at both commits. CPU device off (needs ISPC; the diff does not touch it). Same source directory for both builds, so paths match.
  ```
  git checkout de22f7c   # then again with: git checkout master  (6602ee2, merge-base of the port)
  cmake -G Ninja -B <build-dir> -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
  cmake --build <build-dir> -j $MAX_JOBS -v
  ```
- Configure and build exit 0 at both commits; **0 warnings** at de22f7c and 0 at master (`grep -ci warning` over the configure and verbose build logs). Outputs at both: `libOpenImageDenoise.so`, `libOpenImageDenoise_core.so`, `libOpenImageDenoise_device_cuda.so.2.5.1`, `oidnTest`, `oidnDenoise`, `oidnBenchmark`.
- CUDA sub-build command lines (`ninja -t commands` in `devices/cuda/build`, build-dir path normalized): **identical** at de22f7c and master, all 12 commands (4 nvcc compiles, gencode sm_75, sm_80, sm_90, sm_100, sm_120).
- **Verdict: no CUDA regression at de22f7c.** The delta since the 2026-11-23 check (CK gitlink, `ck_conv_mfma.cpp`, CHANGELOG) reaches no CUDA build.

### Integrity and gates
- `git -C projects/oidn/src status --porcelain` is empty at de22f7c (= `head_sha`). `jargon.py --port oidn` is clean (after creating the local `moat-port` branch in the clone, which a detached checkout of `head_sha` lacks; jargon needs `master..moat-port`). `moatlib.py audit-clean` OK.
- ROCm build documentation: upstream's README "HIP device" section plus the port's CDNA and `OIDN_HIP_GFX950` text, checked by the reviews; the delta changed only the CHANGELOG.

### Still owed at de22f7c (per the gfx942 validation's list)
- linux-gfx90a: a full revalidation (`validated_sha` 06bdc4c; CK changed its device code).
- linux-gfx1100: a full validation (still `validation-failed` at 06bdc4c), which satisfies the wave32 gate.
- Windows: still queued last.
- The nvcc check owed at this head is now done (above).

## Validation 2026-12-01 (linux-gfx1100, AMD Radeon Pro W7800 48GB, fork moat-port de22f7c)

Full validation at de22f7c, the whole recipe of the 2026-11-30 gfx942 and 2026-12-01 gfx950 runs, so the platforms compare line by line. Not a carry-forward: this platform was `validation-failed` at 06bdc4c with no `validated_sha`, and the Composable Kernel update (130cb6d, CK a7ed94f71 rocm-7.2.4) changed the gfx1100 WMMA device code. All GPU runs were under `ulimit -c 0` and `timeout`.

**The 06bdc4c failure does not reproduce at de22f7c.** `oidnTest --device hip` 3/3 all passed (0 failed assertions; was 6 of 20 test cases and 21-22 assertions failed every run), the differential 57/57 errors=0 in each of 3 runs (was 0/57, every value wrong), and 1 distinct output of 3 at every size (was 3 of 3). A negative control on the same card (below) shows the instruments still catch the old bug.

- **Device:** `HIP_VISIBLE_DEVICES=0` (dispatcher pin) is the W7800 at PCI 0000:43:00.0 (`oidnDenoise --ld`; amd-smi GPU 2), a third physical card: the 2026-11-23 run used 0000:46:00.0 and the 2026-11-24/25 runs 0000:23:00.0. Idle at start (no process on any GPU, 0% GFX, 32 C edge).

### Toolchain (job directory only)
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100]==10.2.0" "torch[device-gfx1100]==2.15.0+rocm10.2.0" OpenImageIO tensorboard` (torch 2.15.0+rocm10.2.0; resolver warnings against the image's 10.1 `rocm-sdk-device-*` links, harmless). `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`.
- **Compiler the builds actually invoke** (caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++` (-> `lib/llvm/bin/clang++`), **AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)**, the same as the gfx942 and gfx950 runs; host parts `/usr/bin/c++`.
- ISPC v1.32.0 Linux release tarball under `<jobdir>/deps`; git-lfs and oneTBB from the image. Fork clone `projects/oidn/src` at de22f7c (local `moat-port` branch), `protect-fork` installed. Weights per Q4 (`submodule.weights.url` override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`; rt_alb.tza 1830792 bytes). CK a7ed94f71 (rocm-7.2.4). `.gitmodules` untouched.

### Build (default target list), MAX_JOBS=16
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j $MAX_JOBS
```
113 s configure + build, 132 steps, exit 0, **0 warnings** (configure and build logs). `oidnDenoise --ld`: Device 0 "AMD Radeon Pro W7800 48GB", Type HIP; Device 1 the Threadripper PRO 5975WX CPU.

### Tests
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2523, 2562 and 2541 assertions in 20 test cases.
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**.

### CPU-reference differential
The same 19 option sets x 3 sizes as every earlier validation.
- **Option sets:** RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir. On HIP only: -t half, --maxmem 256, --inplace, --buffer device and --buffer managed, compared with the CPU output for balanced hdr+alb+nrm.
- **Inputs:** freshly written deterministic numpy PFM inputs at 1920x1080, 1023x577 and 257x129, seeds 1234-1236 (not the same images as earlier runs). hdr = albedo x shading x exponential noise, ldr = hdr clipped, normals normalized, directional N(0, 0.5) clipped to [-1, 1].
- **Method:** `oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror.
- **Result:** **57/57 errors=0 in each of 3 runs.** The avgerror of every case is identical across the three runs (the three per-case lists compare equal). avgerror ranges from 1.28e-4 to 6.79e-4 on every set except RTLightmap dir, which gives 7.22e-3 to 7.27e-3 (the highest, as on every platform). RT hdr+alb+nrm balanced gives 6.78e-4 (1920x1080), 6.75e-4 (1023x577), 6.34e-4 (257x129).
- **Determinism:** 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs are bit-identical (md5) at each size: 1 distinct output of 3 at 1920x1080, 1023x577 and 257x129.

### Negative control: the old head on the same card
06bdc4c (CK pin 3e6d21ad) in a separate scratch clone outside the moat tree, same toolchain, `-DOIDN_HIP_TARGETS=gfx1100 -DOIDN_DEVICE_CPU=OFF` (103 steps, exit 0), with the same scripts and the CPU references above:
- `oidnTest --device hip`: **6 of 20 test cases, 21 of 2551 assertions failed** (oidnTest.cpp:744, 750, 879 x2, 905 x4, 974, 1008, 1018, 1126, 1144, 1239 x9 and their companions), as on 2026-11-23/24.
- Differential: **0/57**, every value wrong (RT hdr+alb+nrm balanced: 1920x1080 errors=6220800/6220800 avgerror 0.0581; 1023x577 0.0599; 257x129 0.103).
- 3 repeated runs at 257x129: 3 distinct outputs.
So the bug is still present at the old pin on this third card, the rewritten scripts detect it, and the de22f7c pass is the CK update's effect. The scratch clone was deleted afterwards.

### WMMA path dispatch and code object
- **Kernel trace:** `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run (exit 0).
  - 51 dispatches, all on the gfx1100 agent.
  - **20 are `ck::kernel_grouped_conv_multiple_d_wmma_cshuffle`** across four instantiations, **9 + 7 + 3 + 1**, the same split as 2026-11-23: 16 AddRelu (2.38 ms total) and 4 Add (1.15 ms). No DL or XDL kernel. The rest: 18 copyBuffer, 4 pool, 4 upsample, 3 autoexposure, 1 input process, 1 output process.
  - Dispatch resources: workgroup 128, LDS 18944 / 12800 (allocation granule), scratch 0, VGPR 168-176, SGPR 128.
- **Code objects:** `ck_conv_mfma.cpp.o` = gfx90a/gfx942/gfx950 only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA. The gfx1100 WMMA object (`llvm-objdump -d --mcpu=gfx1100`, `llvm-readelf --notes`):
  - 8 kernels, **192 `v_wmma_f32_16x16x16_f16`**, `.wavefront_size: 32`;
  - `.group_segment_fixed_size` 12384 (4 kernels) / 18528 (4), `.private_segment_fixed_size` 0;
  - **VGPR and SGPR spills 0**, VGPRs 117-171, SGPRs 54-81, max workgroup 256 -- the same LDS, VGPR range and instruction count as the 2026-11-23 record at the old pin;
  - **144 `s_barrier`, 0 `s_waitcnt vmcnt(48) lgkmcnt(7)`** (was 139/144 at the old pin). A pass over the disassembly that tracks pending `ds_*` operations finds all 144 barriers covered by `s_waitcnt lgkmcnt(0)` with no LDS operation in between (141 directly follow it; 3 have one scalar or VALU address instruction between the wait and the barrier).

### Benchmark
`oidnBenchmark -d hip` is information only; idle W7800, no earlier gfx1100 benchmark is recorded to compare with.
- RT hdr_alb_nrm: 1920x1080 14.58 ms, 3840x2160 62.55 ms, 1280x720 6.48 ms.
- RT hdr_calb_cnrm 1920x1080: 31.64 ms.
- RTLightmap: 2048x2048 28.53 ms (4096x4096 129.02 ms).

### Training smoke run (Q5 ruling)
- **Setup:** ROCm PyTorch 2.15.0+rocm10.2.0, OpenImageIO, tensorboard. `PYTHONPATH=$ROCM_PATH/share/amd_smi` on the torch processes only (`torch.cuda.device_count()` 1, "AMD Radeon Pro W7800 48GB", `gfx1100`).
- **Data:** a synthetic dataset written with OpenImageIO, half EXR, 384x384, 24 train and 8 valid scenes (as in the 2026-11-23 gfx1100 run). Each scene has `sceneNN_0004spp`/`_0016spp`/`_ref` x hdr/alb/nrm: procedural albedo and normals, ref = albedo x shading, noisy = ref x Gamma(spp, 1/spp). That gives 48 training and 16 validation images, so validation runs.
- **Commands,** run from a scratch directory with the training scripts by path:
  ```
  python preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
  python train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results --epochs 20 --valid_epochs 5 --save_epochs 10 --seed 1 -r gpu_default
  python train.py ... --seed 1 -r gpu_fp32 -p fp32 --compile disable
  python train.py ... --seed 1 -r cpu_fp32 -d cpu          # OMP_NUM_THREADS=32, concurrently with the GPU runs
  python infer.py -D data -R results -r gpu_default -i valid -O infer_gpu --metric psnr ssim   (and -d cpu -O infer_cpu)
  python export.py -R results -r gpu_default -o smoke.tza
  oidnDenoise -d cpu --hdr ... --alb ... --nrm ... -w smoke.tza -o w.pfm; oidnDenoise -d hip ... -w smoke.tza -r w.pfm
  ```
- **Exit status:** every step exits 0. Nothing in `training/` needed changing.
- **Seeded loss over 20 epochs** (train, then valid at epoch 20):
  - CPU fp32: 0.566478 -> 0.474295, valid 0.489461.
  - GPU fp32 eager: 0.566478 -> 0.474295, valid 0.489461. **Identical to CPU in all 24 train and valid values** at the printed precision.
  - GPU defaults (mixed precision + `torch.compile(mode='reduce-overhead')`): 0.566489 -> 0.474282, valid 0.489458. Max difference from CPU 1.7e-5.
- **Timing:** epoch 1 took 17 s (defaults; warm Inductor/MIOpen caches on this host) and 3m36s (fp32 eager, MIOpen first-use find). Later epochs ran at 60-116 images/s (defaults) and 70-75 images/s (fp32); CPU at about 4 images/s (4m10s for the run).
- **Inference, GPU vs CPU, same checkpoint:** psnr_avg 4.4533 vs 4.4534 and ssim_avg 0.2878 on both, 16 images. Per-pixel max abs difference 4.3e-3 on outputs of mean magnitude 8.9e-2 (fp16 inference on GPU vs fp32 on CPU; 5.2e-3 on 2026-11-23). The low PSNR is the undertrained 60-step model and is the same on CPU.
- **The ROCm-trained weights load into the HIP device:** `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza` gives **errors=0** at 1920x1080, 1023x577 and 257x129, avgerror 1.00e-4, 9.98e-5 and 1.01e-4. smoke.tza is 7698439 bytes. (On 2026-11-23 at the old pin this step failed: 17319/6220800, 5738/1770813 and 513/99459 values outside tolerance.)

### Integrity and gates
- `git -C projects/oidn/src status --porcelain` is empty at de22f7c (= `head_sha`). `jargon.py --port oidn` is clean. `moatlib.py audit-clean` OK.
- CUDA no-regression compile at de22f7c: no CUDA toolkit on this host; already done at this head on the mi355 host (section above, no regression).
- ROCm build documentation: unchanged by the delta beyond the CHANGELOG bullet; checked by the reviews.
- Housekeeping: the negative-control `oidnTest` run, started from the moat checkout, dropped its failure dumps `denoise_in/out/ref.pfm` in the checkout root; they were deleted, not committed.

### Verdict
`completed` on linux-gfx1100 at de22f7c. This satisfies the wave32 gate at this head.

### Still owed at de22f7c
- linux-gfx90a: a full revalidation (`validated_sha` 06bdc4c; CK changed its device code).
- Windows: still queued last.

## Validation 2026-12-01 (linux-gfx90a, AMD Instinct MI250X / MI250, fork moat-port de22f7c)

Full revalidation at de22f7c, the whole recipe of the 2026-11-30 gfx942 and 2026-12-01 gfx950/gfx1100 runs, so the platforms compare line by line. Not a carry-forward: the Composable Kernel update (130cb6d, CK a7ed94f71 rocm-7.2.4) changed the gfx90a device code since this platform's `validated_sha` 06bdc4c. All GPU runs were under `ulimit -c 0` and `timeout`.
- **Device:** `HIP_VISIBLE_DEVICES=0` (dispatcher pin), one MI250X GCD: rocprofv3 agent info `Cu_Count` 104, `Num_Xcc` 1, wavefront 64, KFD id 13025 = amd-smi GPU 0, PCI 0000:29:00.0. Idle at start (no process, 0% GFX, 10 MB VRAM) and through the runs. The same kind of device as the 2026-11-23 gfx90a run, so the timings compare directly.

### Toolchain (job directory only)
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" "torch[device-gfx90a]==2.15.0+rocm10.2.0" OpenImageIO tensorboard` (torch 2.15.0+rocm10.2.0, triton 3.9.0, OpenImageIO 3.2.3.0; resolver warnings against the image's 10.1 `rocm-sdk-device-*` links, harmless). `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; `rocm-sdk version` 10.2.0; `hipconfig --version` 7.17.26434. PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`. No system ROCm.
- **Compiler the builds actually invoke** (caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++` (-> `lib/llvm/bin/clang++`), **AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)**, the same as the gfx942, gfx950 and gfx1100 runs; host parts `/usr/bin/c++`.
- ISPC v1.32.0 Linux release tarball under `<jobdir>/deps`; git-lfs and oneTBB from the image. Fork clone `projects/oidn/src` at de22f7c (`moat-port`), `protect-fork` installed. Weights per Q4 (`submodule.weights.url` override; `git lfs install --local --skip-repo && git lfs pull` in `weights/`, `git lfs fsck` OK, rt_alb.tza 1830792 bytes). CK checkout a7ed94f71 (rocm-7.2.4). `.gitmodules` untouched.
- Host trap: GitHub ran at about 140 KB/s from this host, and a plain `git submodule update --init external/composable_kernel` (full CK history) did not finish in 10 minutes, nor did a `--depth 1` one. Initializing from a local CK clone that already held a7ed94f71 worked in seconds and leaves no alternates behind: `git submodule update --init --reference <other clone>/.git/modules/external/composable_kernel --dissociate external/composable_kernel` (the same for `weights`, plus copying that clone's `lfs/objects` before `git lfs pull`, which then only verifies).

### Build (default target list), MAX_JOBS=128
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j $MAX_JOBS
```
163 s configure + build, 132 steps, exit 0, **0 warnings** (configure and build logs). `oidnDenoise --ld`: Device 0 "AMD Instinct MI250X / MI250", Type HIP, PCI 0000:29:00.0; Device 1 the EPYC 7702 CPU.

### Tests
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2508, 2511 and 2511 assertions in 20 test cases, 35 s each.
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**, 16 s.

### CPU-reference differential
The same 19 option sets x 3 sizes as every earlier validation.
- **Option sets:** RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir. On HIP only: -t half, --maxmem 256, --inplace, --buffer device and --buffer managed, compared with the CPU output for balanced hdr+alb+nrm.
- **Inputs:** freshly written deterministic numpy PFM inputs at 1920x1080, 1023x577 and 257x129, seeds 1234-1236 (not the same images as earlier runs). hdr = albedo x shading x exponential noise, ldr = hdr clipped, normals normalized, directional N(0, 0.5) clipped to [-1, 1].
- **Method:** `oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror.
- **Result:** **57/57 errors=0 in each of 3 runs.** The 57 result lines (values, errors, avgerror) of runs 2 and 3 are identical to run 1. avgerror ranges from 1.71e-4 to 6.32e-4 on every set except RTLightmap dir, which gives 6.92e-3 to 7.50e-3 (the highest, as on every platform). RT hdr+alb+nrm balanced gives 6.30e-4 (1920x1080), 6.25e-4 (1023x577), 6.13e-4 (257x129).
- **Determinism:** 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs are bit-identical (md5) at each size: 1 distinct output of 3 at 1920x1080, 1023x577 and 257x129.

### MFMA path dispatch and code object
- **Kernel trace:** `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run (exit 0).
  - 49 dispatches, all on the pinned gfx90a agent.
  - **20 are `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`**: 16 AddRelu (3.46 ms total) and 4 Add (1.31 ms); at 06bdc4c on this platform 3.57 ms + 1.34 ms. The rest: 16 copyBuffer, 4 pool, 4 upsample, 3 autoexposure, 1 input process, 1 output process.
  - Dispatch resources of the XDL kernel: workgroup 256, LDS 25088 (allocation granule), scratch 0, VGPR 128, Accum_VGPR 48, SGPR 112. The code object has `.agpr_count` 0, so the Accum_VGPR value is the unified-register-file accum offset, as on gfx942.
- **Code objects:** `ck_conv_mfma.cpp.o` bundles gfx90a, gfx942, gfx950 and host only; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` the 19 RDNA/APU targets, no CDNA; `hip_engine.cpp.o` all 22. Unbundled per target, `llvm-objdump -d --mcpu=<gfx>`:
  - **gfx90a 96x `v_mfma_f32_32x32x8f16`**, gfx942 96x `v_mfma_f32_32x32x8_f16`, gfx950 48x `v_mfma_f32_32x32x16_f16`; code-object sizes 80976 / 81128 / 81568, the same as the gfx942 and gfx950 validators' de22f7c builds.
  - gfx90a `llvm-readelf --notes`, four kernels: `.wavefront_size: 64`, `.group_segment_fixed_size` 24768, `.private_segment_fixed_size` 0, `.vgpr_spill_count` 0, `.agpr_count` 0, max workgroup 256; VGPRs 126/56/127/56, SGPRs 100/75.
  - **SGPR spills: 2 on the two larger kernels** (the main-K-loop variants of Add and AddRelu), 0 on the other two; spilled to VGPR lanes, private segment 0, so no scratch traffic. At 06bdc4c (old CK) all four reported 0; the 2026-11-25 review predicted exactly this 0 -> 2. Performance note only. (gfx942 reports 0 on all four, gfx950 18 on two.)
  - **24/24 `s_barrier` directly preceded by `s_waitcnt lgkmcnt(0)`**, no LDS operation in between; 0 `vmcnt(48) lgkmcnt(7)`.

### Benchmark
`oidnBenchmark -d hip` is information only. It ran on the same idle MI250X GCD type as the 2026-11-23 numbers.
- RT hdr_alb_nrm: 1920x1080 16.73 ms, 3840x2160 68.78 ms, 1280x720 7.70 ms.
- RT hdr_calb_cnrm 1920x1080: 29.62 ms.
- RTLightmap: 2048x2048 33.00 ms (4096x4096 144.39 ms).

At 06bdc4c (old CK): 17.16 / 70.70 / 7.91 ms, 30.41 ms and 33.86 ms. So the CK update is 2-3% faster here, despite the extra scalar instructions and the 2 SGPR spills.

### Training smoke run (Q5 ruling)
- **Setup:** ROCm PyTorch 2.15.0+rocm10.2.0 (`torch[device-gfx90a]`), OpenImageIO 3.2.3.0, tensorboard. `PYTHONPATH=$ROCM_PATH/share/amd_smi` on the torch processes only (`torch.cuda.device_count()` 1, "AMD Instinct MI250X / MI250", `gfx90a:sramecc+:xnack-`).
- **Data:** a synthetic dataset written with OpenImageIO, half EXR, 384x384, 16 train and 8 valid scenes, as in the gfx942/gfx950 runs. Each scene has `sceneNN_0004spp`/`_0016spp`/`_ref` x hdr/alb/nrm: procedural albedo and normals, ref = albedo x shading, noisy = ref x Gamma(spp, 1/spp). That gives 32 training and 16 validation images, so validation runs.
- **Commands,** run from a scratch directory with the training scripts by path:
  ```
  python preprocess.py hdr alb nrm --filter RT -D data -P preproc -t train -v valid
  python train.py hdr alb nrm --filter RT -P preproc -t train -v valid -R results --epochs 20 --valid_epochs 5 --save_epochs 10 --seed 1 -r gpu_default
  python train.py ... --seed 1 -r gpu_fp32 -p fp32 --compile disable --deterministic
  python train.py ... --seed 1 -r cpu_fp32 -d cpu          # OMP_NUM_THREADS=32
  python infer.py -D data -R results -r gpu_default -i valid -O infer_gpu --metric psnr ssim   (and -d cpu -O infer_cpu)
  python export.py -R results -r gpu_default -o smoke.tza
  oidnDenoise -d cpu --hdr ... --alb ... --nrm ... -w smoke.tza -o w.pfm; oidnDenoise -d hip ... -w smoke.tza -r w.pfm
  ```
- **Exit status:** every step exits 0. Nothing in `training/` needed changing.
- **Deviation from the other platforms: `--deterministic` on the GPU fp32 eager run.** `training/util.py:140` sets `torch.backends.cudnn.benchmark = True` unless `--deterministic` is given. That makes MIOpen run an exhaustive search for every new convolution problem the first time it sees it. With a cold user find-db for MIOpen 3.6.2 on gfx90a, the search costs far more on one MI250X GCD than it did on the other platforms (gfx942 epoch 1 took 11-22 min, gfx1100 36 min):
  - The defaults run spent **1h37m in epoch 1**: 40 "Searching the best solution" tunings for the fp16 problems, after a first attempt of 90 min (9 tunings) had stopped at its own `timeout`. The finished tunings persist in `~/.config/miopen`, so the second attempt resumed from them.
  - The fp32 problems would have needed a second search of the same size. `MIOPEN_FIND_MODE=FAST` does not prevent it: PyTorch asks MIOpen for an exhaustive find, and MIOpen still tuned, with 51 SearchImpl lines in 8 min before I stopped it.
  - So the fp32 eager run used the script's own `--deterministic` switch (benchmark off, deterministic algorithms). That changes only which convolution algorithm is picked, not what the comparison with CPU measures. The run took 60 s in total, at 63-65 images/s.
  - `infer.py` and `export.py` default to `--deterministic` and ran as written.
- **Seeded loss over 20 epochs** (train, then valid at epoch 20):
  - CPU fp32: 0.565177 -> 0.493839, valid 0.501494.
  - GPU fp32 eager (deterministic): 0.565176 -> 0.493839, valid 0.501494. Max difference from CPU **1e-6** over all 24 train and valid values (only epoch 1 differs, in the last digit).
  - GPU defaults (mixed precision + `torch.compile(mode='reduce-overhead')`): 0.565169 -> 0.493848, valid 0.501505. Max difference from CPU 1.5e-5.
- **Timing:** GPU defaults, epoch 1 1h37m17s (MIOpen exhaustive search, above, plus Inductor/Triton compile), then 133-182 images/s. CPU about 4 images/s, 7 s per epoch.
- **Inference, GPU vs CPU, same checkpoint:** psnr_avg 4.6170 vs 4.6171 and ssim_avg 0.2049 on both, 16 images. Per-pixel max abs difference 3.6e-4 on outputs of mean magnitude 1.9e-2. The low PSNR comes from the undertrained 40-step model and is the same on CPU.
- **The ROCm-trained weights load into the HIP device:** `oidnDenoise -d hip -w smoke.tza` vs `-d cpu -w smoke.tza` gives **errors=0** at 1920x1080, 1023x577 and 257x129, avgerror 7.73e-5, 7.72e-5 and 7.77e-5. smoke.tza is 7698439 bytes.

### Integrity and gates
- `git -C projects/oidn/src status --porcelain` is empty at de22f7c (= `head_sha`). `jargon.py --port oidn` is clean. `moatlib.py audit-clean` OK. Test runs were started from a scratch directory, so no failure dumps reached any checkout.
- CUDA no-regression compile at de22f7c: no CUDA toolkit on this host; already done at this head on the mi355 host (no regression).
- ROCm build documentation: unchanged by the delta beyond the CHANGELOG bullet; checked by the reviews.

### Verdict
`completed` on linux-gfx90a at de22f7c. With linux-gfx942, linux-gfx950 and linux-gfx1100 already completed at this head, every Linux platform validated at de22f7c.

### Still owed at de22f7c
- Windows: still queued last per the standing ruling.

## Lesson for cuda-to-rocm: a PyTorch training script with `cudnn.benchmark = True` can spend hours in MIOpen tuning on first use

A PyTorch script that sets `torch.backends.cudnn.benchmark = True` (common in training code, "higher performance") asks MIOpen for an exhaustive find for every new convolution problem. Each problem is then auto-tuned (log lines `MIOpen: Warning [SearchImpl] Searching the best solution in the N dim space` and `Runs left: ...`), and the result goes to the user find-db and perf-db (`~/.config/miopen/<arch>.HIP.<version>.ufdb.txt`/`.udb.txt`) and the kernel cache (`~/.cache/miopen/<version>/`). The cost is per architecture and per MIOpen version, and it varies a lot: one UNet training run (oidn, 20 epochs on 384x384 crops, fp16 autocast) spent 11-22 min in epoch 1 on an MI300X, 36 min on a W7800, and 1h37m on one MI250X GCD (gfx90a, ROCm 10.2, MIOpen 3.6.2), mostly in this tuning (the epoch-1 times also include the script's torch.compile/Triton compile); epochs 2-20 took seconds each. So a first epoch that sits at 0% for an hour is tuning, not a hang: the log keeps adding SearchImpl lines, and `lld` processes and a growing `ukdb` show the kernel compiles.
- Tuning persists as it goes, so a run stopped mid-search loses only the problem it was on; rerunning resumes from the saved entries.
- An fp32 run tunes its own problems again; the fp16 entries do not cover it.
- `MIOPEN_FIND_MODE=FAST` did not stop it (51 SearchImpl lines in 8 min of an fp32 run on gfx90a, ROCm 10.2). The working switch is the application's own: run with `benchmark` off (oidn's `--deterministic`, which also turns on deterministic algorithms), which made the same fp32 run take 60 s in total. When a smoke test only needs correctness against CPU, that is the cheap choice; algorithm choice does not change what the comparison measures. When benchmarking, budget the tuning once per host and keep the user db.

## Validation 2026-12-02 (windows-gfx1151, AMD Radeon 8060S / Ryzen AI MAX+ PRO 395, fork moat-port de22f7c)

First Windows run of oidn, a full run at de22f7c with no fork change (fork clone `git status --porcelain` empty, `jargon.py --port oidn` clean, `audit-clean` OK, `pr-state` none). This host satisfies the `wave32` and `windows` gates in one run. Run under the laptop GPU safety rules: one GPU process at a time, `timeout` on every run, `ulimit -c 0`, no stress or repeat loops, no training run, no oidnBenchmark loop.

### Toolchain
- ROCm: TheRock pip SDK `rocm-sdk-devel` 7.14.0a20260612 at `D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel` (`ROCM_PATH`, from `agent_space/win_rocm_env.sh`; `HIP_DEVICE_LIB_PATH` set, runtime DLLs staged next to the exes with `rocm_stage_runtime`, plus vcpkg `tbb12.dll`).
- **HIP compiler actually invoked** (HIP sub-build `CMAKE_CXX_COMPILER` and `OIDN_DEVICE_HIP_COMPILER` in the caches): `lib/llvm/bin/clang++.exe`, **AMD clang version 23.0.0git (ROCm/llvm-project 52226beb248f)**, target x86_64-pc-windows-msvc. Host parts of the main build: MSVC cl 19.44.35223 (Ninja). The HIP library is built with the GNU-driver clang++ by upstream's design; clang-cl is not used.
- ISPC v1.32.0 Windows release zip (under `agent_space/oidn_deps`), oneTBB 2023.1 from `D:/Develop/vcpkg/installed/x64-windows` (found through `-DTBB_DIR=.../share/tbb`; with the vcpkg toolchain file the bundled FindTBB.cmake fallback fails), git-lfs from MSYS2. Fork cloned fresh to `projects/oidn/src` (de22f7c), weights per Q4 (`submodule.weights.url` override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs pull` in `weights/`; rt_alb.tza 1830792 bytes), CK a7ed94f71 (rocm-7.2.4). `.gitmodules` untouched.

### Build (default target list: 19 RDNA/APU targets plus gfx90a, gfx942, gfx950; gfx1151 is in the list)
```
source agent_space/win_rocm_env.sh; unset CC CXX
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
  -DROCM_PATH=$ROCM_ROOT -DOIDN_DEVICE_HIP_COMPILER=$ROCM_ROOT/lib/llvm/bin/clang++.exe -DHIP_CLANG_NUM_PARALLEL_JOBS=2 \
  -DISPC_EXECUTABLE=<ispc.exe> -DCMAKE_PREFIX_PATH=D:/Develop/vcpkg/installed/x64-windows -DTBB_DIR=D:/Develop/vcpkg/installed/x64-windows/share/tbb \
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl
utils/timeit.sh oidn compile -- cmake --build projects/oidn/src/build -j 12
```
135 steps, exit 0, **0 warnings** (build log). `oidnDenoise --ld`: Device 0 "AMD Radeon(TM) 8060S Graphics", Type HIP, PCI 0000:c3:00.0; Device 1 the Ryzen CPU.

**Windows finding (no fork change made):** configure with only `-DROCM_PATH` fails: `Could not find OIDN_DEVICE_HIP_COMPILER using the following names: clang++`. `devices/CMakeLists.txt` searches `bin` and `llvm/bin` under `ROCM_PATH`, and the TheRock SDK keeps the compiler in `lib/llvm/bin` (bin/ has hipconfig.exe but no clang++.exe; on Linux the pip SDK has an `llvm` symlink, Windows does not). The cache variable `OIDN_DEVICE_HIP_COMPILER` is the workaround used here. The AMD HIP SDK installer layout has `bin/clang++.exe`, so only TheRock-style SDKs hit it. A one-line `lib/llvm/bin` addition to the `PATH_SUFFIXES` (a CMake-only change that cannot alter Linux output) would make the documented command work with the TheRock layout; it was not committed because it moves head_sha. Question for Jeff below.

### Tests (all under the laptop rules)
- **Read of apps/oidnTest.cpp for stress or large allocations:** no repeat loops of consequence (the loops are 128K-element host vector fills and 1000-element copies). Large allocations found and **excluded**: (1) the "multiple filters" sections with a 3001x3001 / 3000x3000 half image (single filter, and three filters held live at once); (2) section "image size: 8192x4320" (a commit of an 8192x4320 RT filter; the default maxMemoryMB 6000 permits up to about 6 GB of scratch on this APU, where GPU memory is system RAM). Everything else is small (1920x1080 tiled at maxMemoryMB 0, 1283-wide, 257-1100 px).
- `oidnTest.exe --device hip "~[multi_filter]~[size]"`: **All tests passed (2638 assertions in 18 test cases)**.
- The runnable sections of the two excluded cases, `[size]` with `-c` "image size: 0x0" (6 assertions), "[0,1]x[0,1]" (9), "[1,2]x[1,2]" (15), and `[multi_filter]` "3 filters / device: small" (21): all passed. Total HIP: 2689 assertions in 20 test cases, with 5 sections of those 2 test cases not run (the 3001/3000 multi-filter sections and 8192x4320).
- `oidnTest.exe --device cpu` (full, no exclusions, 20 s): **All tests passed (1820 assertions in 20 test cases)**, the same count as every Linux platform. Non-GPU path: no regression.
- One run each (not the Linux 3x repetition).
- **GPU dispatch is real:** `--device hip` has no CPU fallback; `AMD_LOG_LEVEL=3` on one 257x129 denoise logs 20 `kernel_grouped_conv_multiple_d_wmma_cshuffle` launches, the same count as the Linux gfx1100 kernel trace (WMMA path on wave32). There is no rocprofv3 here.

### CPU-reference differential (oidnDenoise, the same 19 option sets x 3 sizes as the Linux runs)
Option sets: RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and hdr+dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed against the CPU balanced hdr+alb+nrm reference. Inputs: fresh deterministic numpy PFMs at 1920x1080 (seed 1234), 1023x577 (1235), 257x129 (1236). `oidnDenoise -d cpu ... -o ref` then `oidnDenoise -d hip ... -r ref`, default maxerror, one run per case.
- **Result: 57/57 errors=0** (19 of 19 at each size). avgerror 1.6e-4 to 7.6e-4 on every set except RTLightmap hdr+dir (7.8e-3 at 257x129, 6.9e-3 at 1023x577, 7.0e-3 at 1920x1080, the highest as on every platform). RT hdr+alb+nrm balanced: 6.82e-4 (1920x1080), 6.78e-4 (1023x577), 6.63e-4 (257x129).
- **Determinism:** 3 HIP outputs of hdr+alb+nrm balanced are bit-identical (md5) at each size, 1 distinct of 3.
- 1920x1080 RT runs as a single tile (1x1) under the default memory cap, so each run stays under the 6 GB cap and is in practice about a GB.

### Benchmark (information only, one short run)
`oidnBenchmark -d hip -r "RT.hdr_alb_nrm.*(1920x1080|1280x720)$"`: 1920x1080 37.18 ms/image, 1280x720 16.42 ms/image (3840x2160 not run).

### Not run, by rule
Training smoke run (no training on this laptop); 3x test repetition; 3840x2160 and larger benchmark sizes; the 3001x3001 multi-filter sections and the 8192x4320 commit (memory).

### Gates
- CUDA no-regression compile: no CUDA toolkit on this host; already recorded at de22f7c on the mi355 host (section 2026-12-01, no regression). Not repeated.
- Docs: the CMake option and build documentation are in README.md, doc/compilation.md and CHANGELOG.md on moat-port (reviewed); unchanged by this run.
- Integrity: `git -C projects/oidn/src status --porcelain` empty at de22f7c.

### Verdict
`completed` on windows-gfx1151 at de22f7c. This satisfies the `windows` gate (and `wave32`) at this head.

### Question for Jeff
Add `lib/llvm/bin` to the `PATH_SUFFIXES` of the `OIDN_DEVICE_HIP_COMPILER` search in `devices/CMakeLists.txt`, so the documented configure works with a TheRock SDK on Windows? It would be a new commit on moat-port (head moves; the Linux platforms would then need a carry-forward after `classify`, since no compiled output changes there; Windows needs a rebuild and rerun). Without it the Windows build needs `-DOIDN_DEVICE_HIP_COMPILER=...`.

## Ruling (Jeff Daily, 2026-12-02): Windows HIP compiler search
Option (a) of the windows-gfx1151 question above: add `lib/llvm/bin` to the `PATH_SUFFIXES` of the `OIDN_DEVICE_HIP_COMPILER` search. Implemented as fork moat-port e52151a.

## Review 2026-12-02 (e52151a)
Reviewer on windows-gfx1151, delta de22f7c..e52151a (one commit, one added line in `devices/CMakeLists.txt:139`, `lib/llvm/bin` as the third `PATH_SUFFIXES` entry of `find_program(OIDN_DEVICE_HIP_COMPILER ...)`). Verdict: **review-passed**. No code or commit-message finding.

Fact-check of the commit message:
1. *Linux TheRock wheel SDK has a root `llvm` link that makes `llvm/bin/clang++` resolve*: confirmed from source and from recorded runs. TheRock `base/aux-overlay/CMakeLists.txt` creates `llvm -> lib/llvm` (and installs it with `file(CREATE_LINK ... SYMBOLIC)`) inside `if(NOT WIN32)`; the artifact (`base/artifact.toml`, `base/aux-overlay/stage`, `**/*`) feeds the devel package, and `build_tools/_therock_utils/py_packaging.py` `_populate_devel_file` transcribes an unmaterialized symlink verbatim into the `_devel.tar` (runtime packages drop directory symlinks, so it is never "already materialized"). Empirically, every Linux validation in this file with pip-installed ROCm 10.2.0 (gfx942, gfx950, gfx1100, gfx90a sections) recorded `OIDN_DEVICE_HIP_COMPILER = $ROCM_PATH/llvm/bin/clang++ (-> lib/llvm/bin/clang++)`. Not done: downloading a Linux `rocm-sdk-devel` wheel and listing its tarball (not needed given the four recorded caches).
2. *Windows SDK layout*: `D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel` has no `bin/clang++*` and no root `llvm`; `lib/llvm/bin/clang++.exe` exists. Matches the `if(NOT WIN32)` guard above.
3. *CUDA and CPU builds unaffected*: the `find_program` is at lines 131-144, inside `if(OIDN_DEVICE_HIP)` (91-194); `OIDN_DEVICE_HIP_COMPILER` is referenced nowhere else in the tree. On Linux `llvm/bin` still matches first, so the resolved compiler there is unchanged (no Linux output change).
4. *Error string*: a `cmake -P` script with the exact pre-change `find_program` call against the Windows SDK (CMake 3.31.0) prints `Could not find OIDN_DEVICE_HIP_COMPILER using the following names: clang++`, verbatim as quoted; with `lib/llvm/bin` added it resolves to `.../_rocm_sdk_devel/lib/llvm/bin/clang++.exe`.

Independent configure at e52151a (no GPU work): fresh build dir under `agent_space/oidn-rev`, `-DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON -DROCM_PATH=<sdk>` plus only the host's TBB/ISPC locations, no `OIDN_DEVICE_HIP_COMPILER`: exit 0, cache `OIDN_DEVICE_HIP_COMPILER:FILEPATH=<sdk>/lib/llvm/bin/clang++.exe`. (The earlier `agent_space/oidn-cfgcheck.log` cited as evidence does not print the compiler, and its build dir is gone; this rerun replaces it.)

Commit hygiene: title 56 chars, `[ROCm]` correct (the change is inside the HIP-only block, ROCm-specific), prose AI disclosure, no `Co-Authored-By` trailer, Test Plan with literal commands in a fenced block, ASCII only; `jargon.py --port oidn` clean, `prose.py` on the message clean; fork clone has no modified tracked files; e52151a is on `origin/moat-port`.

Windows build and test evidence at e52151a, as reported by the porting session (to be recorded by the validator, not re-run here): rebuild exit 0; `oidnTest --device hip "~[multi_filter]~[size]"` all 18 test cases pass (assertion count varies per run with the progress-monitor callback); `oidnTest --device cpu` 1820 assertions in 20 test cases. Linux platforms: the delta changes no compiled output there (point 3), so a carry-forward after classification applies.

Records fixed in place:
- The `## Lesson for cuda-to-rocm: ... cudnn.benchmark ...` section attributed the whole epoch-1 times (11-22 min, 36 min, 1h37m) to MIOpen tuning; the gfx90a evidence (commit 1361811e) says epoch 1 was "MIOpen exhaustive search ... plus Inductor/Triton compile". Reworded to "mostly in this tuning (the epoch-1 times also include the script's torch.compile/Triton compile)". It also presented `--deterministic` as benchmark-off only; the evidence says it is benchmark off plus deterministic algorithms, now stated. The lesson is otherwise supported by its evidence and is fit to promote.
- Jeff's 2026-12-02 ruling (a) on the Windows question was not recorded; added above.

## Validation 2026-12-02 (windows-gfx1151, e52151a, under Jeff Daily's ruling (a))

Same laptop, SDK and build tree as the de22f7c Windows validation above (TheRock SDK at D:/Develop/TheRock/.venv/.../_rocm_sdk_devel, AMD clang 23.0.0git for the HIP library, MSVC 19.44 host). Fork clone at e52151a, no modified tracked files.

- Configure without the override: `cmake -U OIDN_DEVICE_HIP_COMPILER -S projects/oidn/src -B projects/oidn/src/build` resolved `OIDN_DEVICE_HIP_COMPILER` to `<sdk>/lib/llvm/bin/clang++.exe`. A fresh configure in an empty directory with only `-DROCM_PATH` (plus TBB and ISPC locations) also exited 0 with the same cache value; the reviewer repeated it independently (`agent_space/oidn-rev/b`).
- `cmake --build projects/oidn/src/build -j 12`: exit 0, 0 warnings; the HIP sub-build reported its library up to date (the resolved compiler path is the one the de22f7c build used through the cache variable, so no object changed).
- `oidnTest.exe --device hip "~[multi_filter]~[size]"` (same exclusions as the de22f7c run: the 3001/3000 multi-filter sections and 8192x4320 allocate several GB of this APU's system RAM): all 18 test cases passed in two runs, 2581 and 2566 assertions. The count varies run to run because `progressCallback` (apps/oidnTest.cpp:1422-1428) makes three REQUIREs per progress callback and the number of callbacks depends on timing (de22f7c's runs: 2638); the per-case XML of the second run shows the variation only in "progress monitor" (330).
- `oidnTest.exe --device cpu`: All tests passed (1820 assertions in 20 test cases).
- Not repeated: the 57-case CPU-vs-HIP differential; no compiled object changed from the de22f7c build it ran on.

Linux platforms: the delta adds a third `PATH_SUFFIXES` entry after `llvm/bin`, which every Linux validation resolved (`$ROCM_PATH/llvm/bin/clang++`), so Linux selects the same compiler and builds the same objects; carried forward as binary-equiv with host check. CUDA no-regression (nvcc on mi355): the change is inside `if(OIDN_DEVICE_HIP)`, so a CUDA build does not evaluate it; de22f7c's nvcc result stands.

## CUDA compile check 2026-12-08 (nvcc 12.8): moat-port head e52151ae175a3fe839bf1df391c66caad941b003

Fleet job on the mi355 host (CUDA toolkit, no NVIDIA GPU), requested by Jeff before the first upstream review PR. Compile and link only; nothing ran on any GPU. Evidence only: no lock, no stage or platform record changed, nothing pushed to the fork. Run-time behaviour of the CUDA device: **cuda-not-validated**. This is the first nvcc check at e52151a (the last was de22f7c; e52151a adds only `lib/llvm/bin` to the HIP compiler search inside `if(OIDN_DEVICE_HIP)`).

**Verdict: no CUDA regression at e52151a.** The CUDA device configures, compiles and links exactly as at the upstream base: identical sorted verbose build logs, identical `ninja -t commands` (top level and CUDA sub-build), 0 warnings and 0 errors at both, the same 4 `.cu` files built, identical CUDA sub-build cache, and identical device code (every kernel section byte-identical).

Toolchain: nvcc 12.8 (V12.8.93, `/usr/local/cuda-12.8`), host gcc 13.3.0 (Ubuntu 24.04), CMake 3.31.6 and Ninja from the job venv (`$FLEET_VENV/bin` first on PATH). Fresh clone of AMD-Ecosystem/oidn with `upstream` = RenderKit/oidn; upstream master = **6602ee2ca38a1a2a02135beed8f6e68eed630180** = `git merge-base origin/moat-port upstream/master` (base). Two worktrees, `oidn-head` (e52151a) and `oidn-base` (6602ee2), with separate build directories `oidn-build-head` and `oidn-build-base`. In each: `git submodule init weights external/cutlass`, `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git` (the relative URL does not resolve under the fork owner), `git submodule update weights external/cutlass`; both pin `external/cutlass` d55f6be and `weights` 28883d1. `external/composable_kernel` (a7ed94f at head, 3e6d21a at base) is not part of a CUDA build and was not initialised. CPU device off (needs ISPC; untouched by the diff), as in the earlier nvcc checks. Both worktrees `git status --porcelain --untracked-files=no` empty afterwards.
```
export PATH=$FLEET_VENV/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin
cd oidn-<tree>     # <tree> = head (e52151a) or base (6602ee2)
cmake -G Ninja -S . -B ../oidn-build-<tree> -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build ../oidn-build-<tree> -j 16 -v
```
- Configure and build rc 0 at both (base 30 s, head 27 s); 103 top-level steps, 144 verbose log lines each. Outputs at both: `libOpenImageDenoise.so.2.5.1`, `libOpenImageDenoise_core.so.2.5.1`, `libOpenImageDenoise_device_cuda.so.2.5.1` (NEEDED `libOpenImageDenoise_core.so.2.5.1 libcuda.so.1 libstdc++ libgcc_s libc`, 3520760 bytes at both), `libOpenImageDenoise_utils.a`, and the apps `oidnTest` (the test binary), `oidnDenoise`, `oidnBenchmark`. CUDA objects: `cuda_engine.cu`, `cuda_conv.cu`, `cutlass_conv_sm75.cu`, `cutlass_conv_sm80.cu`; gencode sm_75, sm_80, sm_90, sm_100, sm_120.
- Warnings and errors: 0 and 0 at both (`grep -ci warning` and `grep -ci error` over the configure and verbose build logs).
- Commands, worktree and build paths normalised: the verbose build logs, sorted with step numbers stripped, are **identical** (they differ only in ninja's scheduling order); `ninja -t commands` **identical** at the top level (103) and in `devices/cuda/build` (12).
- CMake caches: CUDA sub-build **identical**. Top level differs only by the port's `OIDN_HIP_GFX950:BOOL=ON` option and its help line, as at 06bdc4c and de22f7c.
- Objects (81 build outputs): 73 host objects and archives byte-identical. `oidnTest.cpp.o` differs only by the embedded source paths (`oidn-head` vs `oidn-base`, catch.hpp `__FILE__`); its `.text` is byte-identical and its strings match with the worktree name normalised. `libOpenImageDenoise.so.2.5.1`: `.text`, `.rodata`, `.data` byte-identical. The 4 CUDA objects and the libraries built from them differ through nvcc's per-path and per-invocation names.
- Device code: 15 cubins extracted with `cuobjdump -xelf all` from the 4 objects of each tree, compared section by section (`agent_space`-style script: parse each cubin's ELF section table, normalise nvcc's `_INTERNAL_<hash>_<n>_<file>_cu_<hash>[_<pid>]` and `_GLOBAL__N__<hash>_<n>_<file>_cu_<hash>` names in section names and contents): **15/15 cubins equal** (same sections, types, sizes and contents), and all **85/85 `.text.*` kernel sections byte-identical without normalisation**. No cubin is byte-identical as a whole here, unlike the single-source-directory runs, because the anonymous-namespace hash depends on the source path and the two worktrees have different paths.
- Not run: `oidnTest --device cuda` and any CUDA run (no NVIDIA GPU here).

## Porter (linux-gfx1100, 2026-12-09): merge upstream devel d7afecf, fork moat-port eaa4c3d

Under Jeff Daily's 2026-12-08 ruling (own upstream PR against `devel`, crediting wensongc, instead of pushing onto RenderKit/oidn#302). `moatlib.py pr-state oidn` = `None` before the push, so `moat-port` was not frozen; `protect-fork` installed in the fresh clone.

- Fork clone `projects/oidn/src` with remote `upstream` = RenderKit/oidn; `upstream/devel` = `origin/devel` = d7afecfd6208f386022c0939b79a44bf5509d361 (3 commits on master 6602ee2: 88036f4 SYCL 2D block surface restrictions, 9e1da64 v2.5.2 bump, d7afecf `OIDN_DEVICE_CPU_AMX`).
- `git merge --no-ff upstream/devel` on `moat-port` (e52151a): one conflict, `CHANGELOG.md` (our "Changes since v2.5.1" against upstream's "Changes in v2.5.2"). Resolved by putting our three bullets under "Changes in v2.5.2" after upstream's AMX bullet, trailing periods dropped (upstream bullets end without one). README.md, doc and core auto-merged; nothing under `devices/hip` or the HIP CMake blocks was touched by upstream. No rebase, amend or force; 75bc1d9 (author wensongc) stays in the history unchanged. 06bdc4c's body still says gfx90a/gfx942 runs "have not yet been run"; left as is per the ruling (the PR body carries the current facts).
- Merge commit eaa4c3def20b77ba4a69357f68ad8da32418963c (parents e52151a, d7afecf), title "Merge devel (v2.5.2) into the HIP CDNA support branch" (no `[ROCm]`: a merge of upstream content). `jargon.py --port oidn` clean, `prose.py` on the message clean. Plain `git push origin moat-port` (e52151a..eaa4c3d). `advance-head oidn eaa4c3d`.
- Upstream behavior change that reaches the HIP device: `core/unet_filter.{h,cpp}` now pads tile width to at least 32 pixels (`minPaddedTileW`, for Xe 2D block loads). Covered by the oidnTest and differential runs below (smallest differential image is 257 wide; oidnTest covers small sizes).

### Toolchain (job directory only)
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100]==10.2.0"` (resolver warnings against the image's 10.1 device links, harmless). `rocm-sdk version` 10.2.0, ROCM_PATH = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`. PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`.
- HIP compiler (caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++`, AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f), same as every 10.2.0 Linux run; host `/usr/bin/c++`.
- ISPC v1.32.0 Linux release tarball in `<jobdir>/deps/ispc`; git-lfs and oneTBB from the image. Weights per Q4: `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --recursive external/composable_kernel weights`, then `git lfs install --local --skip-repo && git lfs pull` in `weights/` (rt_alb.tza 1830792 bytes). CK a7ed94f71 (rocm-7.2.4). `.gitmodules` untouched.

### Build (default target list)
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j 16
```
132 steps, exit 0, **0 warnings** in the configure and build logs. Library is now `libOpenImageDenoise_device_hip.so.2.5.2`. Code objects (`.hip_fatbin` dumped with `llvm-objcopy`, listed with `clang-offload-bundler --list`): `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets (gfx902/909/90c, gfx1030-1036, gfx1100-1103, gfx1150-1152, gfx1200/1201), no CDNA. Unchanged from e52151a.

### Tests (porter build check, W7800; `HIP_VISIBLE_DEVICES=0` = PCI 0000:43:00.0, all four cards idle, `ulimit -c 0`)
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed**, 2514, 2544, 2538 assertions in 20 test cases (count varies with the progress callback).
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1865 assertions in 20 test cases)** (1820 at e52151a; the CPU count also includes progress-callback REQUIREs).
- CPU-reference differential, the same 19 option sets x 3 sizes as the 2026-12-01 gfx1100 run (fresh numpy PFM inputs at 1920x1080, 1023x577, 257x129, seeds 1234-1236; `oidnDenoise -d cpu ... -o ref.pfm` then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror): **57/57 errors=0 in each of 3 runs**; the per-case avgerror lists of the three runs compare equal. avgerror 5.13e-5 to 6.83e-4 on every set except RTLightmap dir (7.22e-3 to 7.27e-3, highest on every platform). RT hdr+alb+nrm balanced: 6.44e-4 (1920x1080), 6.46e-4 (1023x577), 6.17e-4 (257x129).
- Determinism: 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs bit-identical (md5) at each size, 1 distinct of 3.
- `rocprofv3 --kernel-trace --stats` on one 1023x577 RT hdr+alb+nrm run: 51 dispatches, **20 `ck::kernel_grouped_conv_multiple_d_wmma_cshuffle`** in four instantiations 9+7+3+1 (the same split as 2026-11-23 and 2026-12-01), no DL or XDL kernel; rest 18 copyBuffer plus the pool/upsample/autoexposure/input/output kernels. (Exit 1 only because `-o /dev/null` is not a writable image format; the denoise and trace completed.)
- `oidnBenchmark -d hip` (information): RT hdr_alb_nrm 1920x1080 14.64 ms, 3840x2160 61.90 ms, 1280x720 6.50 ms; RT hdr_calb_cnrm 1920x1080 31.78 ms; RTLightmap 2048x2048 28.58 ms, 4096x4096 129.13 ms (2026-12-01 at de22f7c: 14.58, 62.55, 6.48, 31.64, 28.53, 129.02).
- Not repeated this round: the training smoke run (the merge changes only `training/infer.py` upstream; the HIP library is what the PR changes).

## Review 2026-12-09 (linux-gfx1100, delta e52151a..eaa4c3d: merge of upstream devel d7afecf)
Reviewer on linux-gfx1100 with the pr-review skill, local branch `moat-port` at eaa4c3d against base `devel` (d7afecf). Verdict: **review-passed**. No finding.

What was checked (inline; the review is of a merge with no new HIP code):
- **The merge contains no hidden edits.** `git merge-tree --write-tree e52151a d7afecf` (git's automatic result) vs eaa4c3d differs only in `CHANGELOG.md` (+6/-11, the conflict resolution); 0 diff lines elsewhere.
- **The port is unchanged by retargeting.** `git diff 6602ee2 e52151a -- . ':!CHANGELOG.md'` and `git diff devel moat-port -- . ':!CHANGELOG.md'` are identical except the README blob hashes in one `index` line, so the content reviewed and validated against master is exactly what the PR shows against `devel`. `git diff --stat devel...moat-port`: the same 12 files as before (CHANGELOG 12 lines now).
- **CUDA path matches upstream devel.** `git diff devel moat-port -- devices/cuda devices/cpu devices/sycl devices/metal core common api include training apps` is empty.
- **CMake.** In `devices/CMakeLists.txt` every added line (the `lib/llvm/bin` suffix at 139, `_oidn_hip_jobs_arg` at 152-155, the three ExternalProject cache args at 179-181) is inside `if(OIDN_DEVICE_HIP)` (91-194); `devices/hip/CMakeLists.txt` is built only from that block. The one added line outside it is `option(OIDN_HIP_GFX950 ...)` at top-level `CMakeLists.txt:34`, beside `option(OIDN_DEVICE_HIP ...)` under `if(NOT APPLE)`, from wensongc's 75bc1d9 (unchanged, already reviewed 2026-11-23). It defines a cache entry only; its sole effect on a CUDA build is that cache line, which every nvcc check recorded (most recently 2026-12-08). Not a finding; noted so the PR author can answer if the maintainer asks why it is not a `cmake_dependent_option`.
- **CHANGELOG.** Our three bullets sit under upstream's "Changes in v2.5.2" after the AMX bullet, 80-column wrapped like upstream, no trailing periods (internal sentence periods kept, as in upstream's multi-sentence entries).
- **Upstream changes that reach the HIP device.** `core/unet_filter.{h,cpp}` pads tile width to at least `minPaddedTileW` = 32 pixels on every device; `core/tensor_layout.h` adds `static_assert(memoryAlignment % 64 == 0)` (`memoryAlignment` = 256 in `common/platform.h:285`, holds). Neither touches HIP code; the narrow-image path is exercised by `oidnTest` on gfx1100 (porter run above). The MFMA (CDNA) path sees the same padding and is covered when the CDNA platforms revalidate.
- **Fault-class sweep.** The delta adds no device code, no HIP API use and no build flag, so the cuda-to-rocm reference files (wavefront, memory/streams, textures, numerics, headers/macros, CMake/link, Windows, libraries, platform limits) have nothing new to match. The `.hip_fatbin` target split is unchanged (porter section).
- **Authorship and hygiene.** 75bc1d9 still has author `wensongc <wensongc@amd.com>` and its original 10-file diff. Merge commit title 55 chars, no `[ROCm]` (upstream content; the commit gate skips merges), prose AI disclosure, Test Plan with literal commands in a fenced block, no `Co-Authored-By`, ASCII. `jargon.py --port oidn` clean. Fork clone: no modified tracked files; eaa4c3d = `origin/moat-port`.

## Validation 2026-12-09 (linux-gfx1100, AMD Radeon Pro W7800 48GB, fork moat-port eaa4c3d)

Full run at the new head (no carry-forward: the merge brings upstream `core/` changes into every device). Same toolchain, build tree and recipe as the porter section above (ROCm 10.2.0 TheRock wheels in `$FLEET_VENV`, AMD clang 24.0.0git bdc35841c97f, default target list, 0 warnings). `HIP_VISIBLE_DEVICES` was not set by the dispatcher; all four cards were idle (`amd-smi process`: no processes, 0% GFX), so the job pinned `HIP_VISIBLE_DEVICES=0` = PCI 0000:43:00.0. One GPU process at a time, `ulimit -c 0`.

- `projects/oidn/src` at eaa4c3def20b77ba4a69357f68ad8da32418963c (= `head_sha`), `git status --porcelain --untracked-files=no` empty; `cmake --build` reports the HIP library up to date (the porter build was of this exact tree, staged and then committed unchanged).
- `oidnTest --device hip`: 4 runs at this tree (3 porter, 1 validator), all passed: 2514, 2544, 2538, 2538 assertions in 20 test cases.
- `oidnTest --device cpu`: All tests passed (1865 assertions in 20 test cases).
- CPU-reference differential (19 option sets x 3 sizes): **57/57 errors=0 in 4 runs** (3 porter, 1 validator), per-case avgerror identical across runs; determinism 1 distinct output of 3 at each size in every run.
- WMMA dispatch (rocprofv3), code-object target split and benchmark: porter section above; unchanged from de22f7c/e52151a.
- Content gates: `jargon.py --port oidn` clean. ROCm build documentation (README `OIDN_HIP_GFX950` entry, `doc/compilation.md`, `doc/overview.md`) is unchanged by the merge and was checked by the earlier reviews.
- CUDA no-regression compile: no CUDA toolkit on this host; owed at eaa4c3d (below).

### Verdict
`completed` on linux-gfx1100 at eaa4c3d. Satisfies the wave32 gate at this head.

### Still owed at eaa4c3d (Jeff dispatches these separately)
- linux-gfx90a, linux-gfx942, linux-gfx950: revalidation at eaa4c3d (`validated_sha` e52151a). The merge changes `core/unet_filter` tiling (minimum padded tile width 32) for every device, so this is a real delta, not a binary-equivalence carry-forward candidate.
- windows-gfx1151: revalidation at eaa4c3d, after the Linux platforms (laptop runs last).
- CUDA no-regression compile with nvcc 12.8 on the mi355 host at eaa4c3d, against upstream `devel` d7afecf as the base (the last check, 2026-12-08, was e52151a against master 6602ee2). The PR draft's CUDA sentence rests on it.

## Validation 2026-12-08 (linux-gfx90a, validator): devel merge eaa4c3d

AMD Instinct MI250X / MI250, one GCD. Full revalidation at eaa4c3d (not a carry-forward: the merge brings upstream's `core/unet_filter` minimum padded tile width of 32 into every device). Compared with this platform's 2026-12-01 entry at de22f7c. All GPU runs under `ulimit -c 0` and `timeout`, one GPU process at a time.
- **Device:** `HIP_VISIBLE_DEVICES` was not set by the dispatcher; `fuser` is not installed on this host, so `amd-smi process` (no process on any of the 4 GCDs) and `amd-smi metric` (0% GFX, 10 MB VRAM) were used, and the job pinned `HIP_VISIBLE_DEVICES=0` = PCI 0000:29:00.0, the same GCD as the de22f7c run. rocprofv3 shows every dispatch on that one agent.

### Toolchain and clone (job directory only)
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0"` (resolver warnings against the image's 10.1 device links, harmless). `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. ROCM_PATH = `rocm-sdk path --root`, PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`. No torch this round (no training run).
- HIP compiler (caches): `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++`, AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f), same as de22f7c; host `/usr/bin/c++`. ISPC v1.32.0 Linux release tarball in `<jobdir>/deps`.
- Fresh clone: `git clone -b moat-port https://github.com/AMD-Ecosystem/oidn.git projects/oidn/src`, `git rev-parse HEAD` = eaa4c3def20b77ba4a69357f68ad8da32418963c (= `head_sha`), `moatlib.py protect-fork oidn` installed. Weights per Q4 (`submodule.weights.url` override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`, `git lfs fsck` OK, rt_alb.tza 1830792 bytes). CK a7ed94f71 (rocm-7.2.4). GitHub was fast from this host this time (clone and plain submodule init finished within minutes; no `--reference` trick needed). The single-branch clone has no `devel`, which `jargon.py --port oidn` needs: `git fetch origin devel:refs/remotes/origin/devel && git branch devel origin/devel`.

### Build (fresh build directory, default target list)
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j 32
```
163 s configure + build (163 s at de22f7c with -j 128), 132 steps, exit 0, **0 warnings** in the configure and build logs. `libOpenImageDenoise_device_hip.so.2.5.2`. `oidnDenoise --ld`: Device 0 "AMD Instinct MI250X / MI250", Type HIP, PCI 0000:29:00.0; Device 1 the EPYC 7702 CPU.

### Tests
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2520, 2508 and 2517 assertions in 20 test cases, 34 s each (de22f7c: 2508, 2511, 2511; the count varies with the progress callback).
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**, 16 s (de22f7c: 1820).

### CPU-reference differential
The same 19 option sets x 3 sizes as de22f7c (RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed against the CPU balanced hdr+alb+nrm output). Fresh deterministic numpy PFM inputs at 1920x1080, 1023x577 and 257x129, seeds 1234-1236 (hdr = procedural albedo x shading x exponential noise, ldr = hdr clipped, normals normalized, directional N(0, 0.5) clipped to [-1, 1]; not byte-identical to earlier rounds' images). Method: `oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror. The 257-wide image is the narrow case the new tile-width padding affects.
- **Result: 57/57 errors=0 in each of 3 runs (171/171).** The 57 result lines of the three runs are identical (same md5).
- avgerror 1.03e-4 to 6.81e-4 on every set except RTLightmap dir, which gives 6.83e-3 to 7.64e-3 (highest, as on every platform). RT hdr+alb+nrm balanced: 6.47e-4 (1920x1080), 6.46e-4 (1023x577), 6.08e-4 (257x129). de22f7c: 1.71e-4 to 6.32e-4, RTLightmap dir 6.92e-3 to 7.50e-3, balanced 6.30e-4 / 6.25e-4 / 6.13e-4 (different input images, so only the magnitudes compare).
- **Determinism:** 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs bit-identical (md5) at each size, 1 distinct of 3 at 1920x1080, 1023x577 and 257x129.

### MFMA path dispatch and code object
- `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run, exit 0: 49 dispatches (49 at de22f7c), all on the pinned gfx90a agent. **20 `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`**: 16 AddRelu 3.45 ms, 4 Add 1.31 ms (de22f7c 3.46 + 1.31). Rest 16 copyBuffer, 4 pool, 4 upsample, 3 autoexposure, 1 input process, 1 output process. XDL dispatch resources unchanged: workgroup 256, LDS 25088, scratch 0, VGPR 128, Accum_VGPR 48, SGPR 112.
- `ck_conv_mfma.cpp.o` bundles gfx90a, gfx942, gfx950 and host. Unbundled, `llvm-objdump -d --mcpu=<gfx>`: gfx90a 96x `v_mfma_f32_32x32x8f16`, gfx942 96x `v_mfma_f32_32x32x8_f16`, gfx950 48x `v_mfma_f32_32x32x16_f16`; sizes 80976 / 81128 / 81568, identical to de22f7c. gfx90a notes: four kernels, wavefront 64, LDS 24768, private segment 0, VGPR spills 0, AGPR 0, VGPRs 126/56/127/56, SGPRs 100/75/100/75, SGPR spills 2/0/2/0 (as at de22f7c). 24/24 `s_barrier` preceded by `s_waitcnt lgkmcnt(0)`, 0 `vmcnt(48) lgkmcnt(7)`.

### Benchmark (information only, idle GCD)
`oidnBenchmark -d hip`: RT hdr_alb_nrm 1920x1080 16.72 ms, 3840x2160 68.79 ms, 1280x720 7.69 ms; RT hdr_calb_cnrm 1920x1080 29.62 ms; RTLightmap 2048x2048 32.99 ms, 4096x4096 144.42 ms. de22f7c: 16.73, 68.78, 7.70, 29.62, 33.00, 144.39. Unchanged within 0.1%.

### Integrity and gates
- `git -C projects/oidn/src status --porcelain` empty at eaa4c3d (= `head_sha`). `jargon.py --port oidn` clean. `moatlib.py audit-clean` OK. GPU runs started from a scratch directory in the job directory.
- CUDA no-regression compile: no CUDA toolkit on this host; still owed at eaa4c3d on the mi355 host (see the gfx1100 entry's owed list).
- Training smoke run: not repeated (the merge changes only `training/infer.py` upstream, as the gfx1100 entry says).

### Verdict
`completed` on linux-gfx90a at eaa4c3d. Satisfies the wave64 gate at this head.

## Review PR draft (against devel)

Our own new upstream PR, `AMD-Ecosystem/oidn:moat-port` -> `RenderKit/oidn:devel`. Not a body for #302; nothing posted anywhere. Checked with `python3 utils/prose.py` (clean), `python3 utils/jargon.py -` (clean), ASCII only. Update the testing lines as the owed platforms revalidate at the new head, and confirm the CUDA sentence with the nvcc check at eaa4c3d before opening.

Title:

```
HIP: add CDNA 2/3/4 (Instinct MI200, MI300, MI350) support
```

Body:

````
This builds on @wensongc's work in #302, which started CDNA support in the HIP device by adding gfx950 (Instinct MI350). Their commit 75bc1d9 is included here unchanged, with their authorship. This PR carries it forward with the rest of the HIP changes and targets `devel`, as the contribution guidelines ask.

What it adds on top of #302:

- gfx90a (MI200) and gfx942 (MI300) use the same MFMA convolution kernels as gfx950. The XDL tile was chosen so one tile works on all three CDNA generations, and the CDNA targets build into their own translation unit so wave64 kernels never share a fat binary with the wave32 RDNA kernels.
- The bundled Composable Kernel moves to rocm-7.2.4. The previous pin had an LDS barrier race on RDNA 3 that gave wrong and nondeterministic output on gfx1100 (oidnTest failures and every CPU-comparison value wrong); rocm-7.2.4 fixes it.
- The HIP compiler search also looks in `lib/llvm/bin`, which is where the ROCm Python wheel SDK puts clang on Windows.
- README, compilation docs and CHANGELOG entries for the new targets and the `OIDN_HIP_GFX950` option.

Testing, with ROCm 10.2.0 and the default HIP target list. On each GPU: `oidnTest --device hip` and `--device cpu` pass, and `oidnDenoise -r` against the CPU device over 19 filter, quality, precision and buffer configurations at three image sizes gives 0 errors in all 57 cases. On the Linux GPUs repeated runs give bit-identical output.

- Radeon Pro W7800 (gfx1100, Linux): at this PR's head.
- Instinct MI250X (gfx90a), MI300X (gfx942), MI355X (gfx950) on Linux, and Radeon 8060S (gfx1151) on Windows: the same HIP changes before the merge of `devel`. On the gfx1151 APU, oidnTest skips the two sections that allocate several GB of shared system memory.

The CUDA device is unchanged: nothing under `devices/cuda` is touched, and an nvcc 12.8 build of this branch compiles the same CUDA sources with the same commands and byte-identical kernel code as upstream.
````

## CUDA compile check 2026-12-08 (nvcc 12.8): devel merge eaa4c3d vs devel d7afecf

Fleet job on the mi355 host (CUDA toolkit, no NVIDIA GPU), requested by Jeff for the devel-based PR (the job ran 2026-12-09 UTC). Compile and link only; nothing ran on any GPU. Evidence only: no lock, no stage or platform record changed, nothing pushed to the fork. Run-time behaviour of the CUDA device: **cuda-not-validated**. Closes the "CUDA no-regression compile ... at eaa4c3d, against upstream `devel` d7afecf" item owed above; the PR draft's CUDA sentence holds as written.

**Verdict: no CUDA regression at eaa4c3d.** Against upstream `devel` d7afecf the CUDA device configures, compiles and links exactly as upstream: identical sorted verbose build logs, identical `ninja -t commands` (top level and CUDA sub-build), 0 warnings and 0 errors at both, the same 4 `.cu` files built, identical CUDA sub-build cache, and identical device code (15/15 cubins equal section by section, 85/85 `.text.*` kernel sections byte-identical without normalisation). No port-caused difference.

Toolchain: nvcc 12.8 (V12.8.93, `/usr/local/cuda-12.8`), host gcc 13.3.0 (Ubuntu 24.04), CMake 3.31.6 and Ninja from the job venv. Fresh clone of AMD-Ecosystem/oidn with `upstream` = RenderKit/oidn: `origin/moat-port` = eaa4c3def20b77ba4a69357f68ad8da32418963c, `upstream/devel` = `origin/devel` = `git merge-base origin/moat-port upstream/devel` = d7afecfd6208f386022c0939b79a44bf5509d361. Two worktrees, `oidn-head` (eaa4c3d) and `oidn-base` (d7afecf), build directories `oidn-build-head` and `oidn-build-base`. In each: `git submodule init weights external/cutlass`, `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update weights external/cutlass`, then in `weights/` `git lfs install --local --skip-repo && git lfs pull` (rt_alb.tza 1830792 bytes at both); both pin `external/cutlass` d55f6be (v4.3.3) and `weights` 28883d1. `external/composable_kernel` (a7ed94f at head, 3e6d21a at base) not initialised (not part of a CUDA build). CPU device off, as in the earlier nvcc checks. Both worktrees `git status --porcelain --untracked-files=no` empty afterwards.
```
export PATH=$FLEET_VENV/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin
cd oidn-<tree>     # <tree> = head (eaa4c3d) or base (d7afecf)
cmake -G Ninja -S . -B ../oidn-build-<tree> -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_CUDA=ON -DOIDN_DEVICE_CPU=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build ../oidn-build-<tree> -j 16 -v
```
- Configure and build rc 0 at both (27 s each); 103 top-level steps, 144 verbose log lines each. Outputs at both: `libOpenImageDenoise.so.2.5.2`, `libOpenImageDenoise_core.so.2.5.2`, `libOpenImageDenoise_device_cuda.so.2.5.2` (3520760 bytes at both; NEEDED `libOpenImageDenoise_core.so.2.5.2 libcuda.so.1 libstdc++.so.6 libgcc_s.so.1 libc.so.6 ld-linux-x86-64.so.2`), `libOpenImageDenoise_utils.a`, `oidnTest`, `oidnDenoise`, `oidnBenchmark`. CUDA objects: `cuda_engine.cu`, `cuda_conv.cu`, `cutlass_conv_sm75.cu`, `cutlass_conv_sm80.cu`; gencode sm_75, sm_80, sm_90, sm_100, sm_120.
- Warnings and errors: 0 and 0 at both (`grep -ci warning` / `grep -ci error` over configure plus verbose build log).
- Commands, worktree and build paths normalised (`oidn-<tree>`, `oidn-build-<tree>` -> placeholders): verbose build logs with `[n/N]` prefixes stripped and sorted **identical**; `ninja -t commands` **identical** at the top level (103) and in `devices/cuda/build` (12).
- CMake caches (comments stripped, paths normalised, sorted): CUDA sub-build **identical**. Top level differs only by the port's `OIDN_HIP_GFX950:BOOL=ON`, its help line and the blank separator line, as at every earlier nvcc check.
- Build outputs (82 objects, archives, libraries and executables): 71 byte-identical. The rest: `oidnTest.cpp.o` (`.text`, `.rodata`, `.data`, `.data.rel.ro` byte-identical; the only differing section is `.rodata.str1.8`, holding the `__FILE__` paths of `apps/oidnTest.cpp` and `external/catch.hpp` with the worktree name); `libOpenImageDenoise.so.2.5.2`, `oidnDenoise`, `oidnBenchmark` (`.text`, `.rodata`, `.data`, `.data.rel.ro` byte-identical; differ only in `.note.gnu.build-id` and the build-directory RUNPATH string); `oidnTest` (`.text`, `.data`, `.data.rel.ro` identical; `.rodata` carries the two catch.hpp `__FILE__` paths with the worktree name); the 4 CUDA objects and the two copies of `libOpenImageDenoise_device_cuda.so.2.5.2` built from them (nvcc's path-derived names, below).
- Device code: 15 cubins extracted with `cuobjdump -xelf all` from the 4 CUDA objects of each tree (cuda_conv and cuda_engine x 5 archs, cutlass_conv_sm75 x 1, cutlass_conv_sm80 x 4), compared with a small script (`agent_space/cubcmp.py`: parse each cubin's ELF section table, compare section names, types, sizes and contents after replacing nvcc's `_INTERNAL_<hash>_<n>_<file>_cu_<hash>[_<n>]` and `_GLOBAL__N__<hash>_<n>_<file>_cu_<hash>` names with a same-length placeholder): **15/15 cubins equal**, **85/85 `.text.*` sections byte-identical raw**. Raw cubins differ only by those names (e.g. `_INTERNAL_885675a7_12_cuda_conv_cu_2320c2ac` at head vs `_INTERNAL_e937ffcc_12_cuda_conv_cu_2320c2ac` at base; 80 to 1120 differing bytes per cubin), which hash the source path and so differ between the two worktrees.
- Source: `git diff --stat d7afecf eaa4c3d -- devices/cuda devices/cpu core common api include` is empty; the whole-tree diff is the port's 12 files (392+/16-).
- Not run: `oidnTest --device cuda` and any CUDA run (no NVIDIA GPU here).

## Validation 2026-12-08 (linux-gfx950, validator): devel merge eaa4c3d

Fleet job on the mi355 host (job ran 2026-12-09 UTC), AMD Instinct MI355X. Full revalidation at eaa4c3def20b77ba4a69357f68ad8da32418963c (= `head_sha`), with the same recipe as this platform's 2026-12-01 entry at de22f7c so the numbers compare line by line. No carry-forward: the merge brings upstream's `core/unet_filter` tile padding (minimum padded tile width 32) into every device. All GPU runs were under `ulimit -c 0` and `timeout`, one GPU process at a time.
- **Device:** the dispatcher set no `HIP_VISIBLE_DEVICES`. `fuser` is not installed in this image, so `amd-smi process` and `amd-smi metric -u` were checked instead: GPU 1 had no process and 0% GFX (GPU 2 was held by other tenants). Pinned `HIP_VISIBLE_DEVICES=1`, the same index as the 2026-12-01 run. `oidnDenoise --ld`: Device 0 "AMD Instinct MI355X" (PCI 0000:05:00.0), Type HIP; Device 1 EPYC 9575F CPU.

### Toolchain (job directory only)
- `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0" numpy`. pip warned about the image's 10.1 `rocm-sdk-device-*` links (harmless, as before). `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. ROCM_PATH = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, PATH = `$FLEET_VENV/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`.
- Compiler from the caches: `OIDN_DEVICE_HIP_COMPILER` = HIP sub-build `CMAKE_CXX_COMPILER` = `$ROCM_PATH/llvm/bin/clang++`, AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f), as at de22f7c. Host compiler `/usr/bin/c++`.
- ISPC v1.32.0 Linux release tarball in `<jobdir>/deps`.
- Fresh fork clone `projects/oidn/src`: `git clone https://github.com/AMD-Ecosystem/oidn.git`, `git checkout -b moat-port origin/moat-port`, `git rev-parse HEAD` = eaa4c3d, then `moatlib.py protect-fork oidn`.
- Weights per Q4: `git config submodule.weights.url https://github.com/RenderKit/oidn-weights.git`, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --recursive external/composable_kernel weights`, then `git lfs install --local --skip-repo && git lfs pull` in `weights/` (rt_alb.tza 1830792 bytes). CK a7ed94f71 (rocm-7.2.4), weights 28883d1. `.gitmodules` untouched.

### Build (default target list, fresh build directory, -j 32)
## Validation 2026-12-09 (linux-gfx942, validator): devel merge eaa4c3d

Full revalidation of linux-gfx942 at eaa4c3def20b77ba4a69357f68ad8da32418963c (`validated_sha` was e52151a, carried forward from the de22f7c run). No carry-forward: the merge of upstream `devel` d7afecf changes `core/unet_filter` tiling (minimum padded tile width 32) on every device. Compared below with this platform's last full run, "Validation 2026-11-30 (linux-gfx942, ... de22f7c)", which ran on the same kind of partition.

- **Device:** AMD Instinct MI300X, **CPX / NPS1 partition** (one XCD, **38 CUs**, 24574 MB), as on 2026-11-30. The dispatcher set no `HIP_VISIBLE_DEVICES`; `amd-smi process` showed processes only on GPUs 3 and 5, so the job pinned `HIP_VISIBLE_DEVICES=12` (amd-smi GPU 12: no processes, 490 MB VRAM used at start). `oidnDenoise --ld`: Device 0 "AMD Instinct MI300X", Type HIP. One GPU process at a time, `ulimit -c 0`, `timeout` on every run.
- **Toolchain (job directory only):** `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx90a,device-gfx942,device-gfx950]==10.2.0"` (resolver warnings against the image's 10.1 device links, harmless). `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. `ROCM_PATH=$(rocm-sdk path --root)`, PATH += `$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`. HIP compiler (both caches): `$ROCM_PATH/llvm/bin/clang++`, AMD clang 24.0.0git (ROCm/llvm-project bdc35841c97f), same as every 10.2.0 run; host `/usr/bin/c++`. ISPC v1.32.0 and git-lfs v3.6.1 release tarballs under `<jobdir>/deps`.
- **Fresh clone:** `git clone https://github.com/AMD-Ecosystem/oidn projects/oidn/src`, `git checkout moat-port`, `git rev-parse HEAD` = eaa4c3d (= `head_sha`), `moatlib.py protect-fork oidn` (hook installed). Weights per Q4 (`submodule.weights.url` override, `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive external/composable_kernel weights`, `git lfs install --local --skip-repo && git lfs pull` in `weights/`, rt_alb.tza 1830792 bytes). CK a7ed94f71 (rocm-7.2.4), weights 28883d1. A local `devel` branch at `origin/devel` (d7afecf) was created so `jargon.py` can resolve its range.

### Build (fresh `build/`, default target list)
```
cmake -G Ninja -S projects/oidn/src -B projects/oidn/src/build -DCMAKE_BUILD_TYPE=Release -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON \
      -DROCM_PATH=$ROCM_PATH -DHIP_CLANG_NUM_PARALLEL_JOBS=4 -DISPC_EXECUTABLE=<ispc>
cmake --build projects/oidn/src/build -j 32
```
Exit 0 after 132 steps, with **0 warnings** in the configure and build logs (same as de22f7c). The output library is `libOpenImageDenoise_device_hip.so.2.5.2`.

### Tests (compared with de22f7c on this platform)
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2457, 2514 and 2475 assertions in 20 test cases. The de22f7c runs gave 2457, 2421 and 2388; the count varies with the progress callback.
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)**, the same count as at de22f7c.

### CPU-reference differential
- **Option sets:** the same 19 option sets x 3 sizes as 2026-12-01: RT hdr, hdr+alb+nrm and ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir. On HIP only, compared with the CPU output for balanced hdr+alb+nrm: -t half, --maxmem 256, --inplace, --buffer device and --buffer managed.
- **Inputs:** freshly generated deterministic numpy PFM inputs at 1920x1080, 1023x577 and 257x129, seeds 1234-1236.
- **Method:** `oidnDenoise -d cpu ... -o ref.pfm`, then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror.
- **Result:** **57/57 errors=0 in each of 3 runs**, and the per-case avgerror lists of the three runs are identical.
  - avgerror is 1.56e-4 to 6.95e-4 on every set except RTLightmap dir, which gives 7.03e-3 to 7.11e-3 (de22f7c: 1.18e-4 to 6.99e-4 and 7.03e-3 to 7.11e-3).
  - RT hdr+alb+nrm balanced gives 6.88e-4 (1920x1080), 6.89e-4 (1023x577) and 6.84e-4 (257x129).
  - The inputs are newly generated, so individual values are not comparable with de22f7c; the ranges are.
- **Narrow images, for the new minimum padded tile width of 32:** widths 1, 7, 17, 31, 32 and 33 (1x1, 7x5, 17x300, 31x64, 32x32, 33x200). Each ran RT hdr+alb+nrm, RT ldr+srgb and RTLightmap hdr, HIP against CPU: **18/18 errors=0**, avgerror 1.9e-5 to 8.9e-4.
- **Determinism:** 3 `oidnDenoise -d hip -f RT --hdr --alb --nrm` outputs are bit-identical (md5) at each size: 1 distinct output of 3 at 1920x1080, 1023x577 and 257x129.

### MFMA path dispatch and code object
- **Kernel trace:** `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run.
  - 49 dispatches, all on the gfx950 agent. **20 are `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`** (16 and 4 in two instantiations); the rest are 16 copyBuffer and 13 oidn kernels.
  - Resources of the XDL kernel: LDS 25088, scratch 0, VGPR 112, Accum_VGPR 0, SGPR 112.
  - All of this is identical to de22f7c.
- **Code object:** `ck_conv_mfma.cpp.o` bundles gfx90a, gfx942, gfx950 and host only.
  - gfx90a has 96x `v_mfma_f32_32x32x8f16`, gfx942 96x `v_mfma_f32_32x32x8_f16` and gfx950 48x `v_mfma_f32_32x32x16_f16`.
  - Code-object sizes are 80976, 81128 and 81568 bytes, the same as at de22f7c.
  - gfx950 notes: 4 kernels, wavefront 64, private segment 0, VGPR spills 0, SGPR spills 18 on two kernels and 0 on the other two (unchanged).

### Benchmark (information only; the host had a load average of about 20-30 from other jobs)
- **Steady values:** `oidnBenchmark -d hip` gave RT hdr_alb_nrm 1920x1080 2.78 ms, 3840x2160 11.34-12.14 ms and 1280x720 1.37-1.39 ms, and RT hdr_calb_cnrm 1920x1080 4.92-4.98 ms.
- **RTLightmap repeats:** `-r 'RTLightmap.*2048' -n 64` x5 gave 5.38-5.41 ms at 2048x2048. `-n 32` x3 gave 23.99 and 24.08 ms at 4096x4096, plus one outlier of 36.6 ms.
- **Comparison with de22f7c:** 2.79, 11.66, 1.37 and 4.90 ms; RTLightmap 5.37 and 23.94 ms. So there is no slowdown.
- **Outliers:** some full benchmark runs had transient slow entries: in the first, 1280x720 at 6.03 ms, RTLightmap 2048x2048 at 27.1 ms and 4096x4096 at 505 ms; in the next two, RTLightmap 2048x2048 at 9.25 and 5.78 ms. GPU 1 had no other process each time it was checked. The cause is host or shared-node contention, not the code: the same entries are steady on repeat, and they match de22f7c.
- Not repeated: the training smoke run. Upstream changed only `training/infer.py`, and the same was skipped on gfx1100 at this head.

### Gates
- **Integrity:** `git -C projects/oidn/src status --porcelain` is empty at eaa4c3d; `moatlib.py audit-clean` OK.
- **Jargon:** `jargon.py --port oidn` is clean, after `git branch devel origin/devel` in the clone, because the range is now `devel..moat-port`.
- **CUDA no-regression:** already recorded at this head by the separate nvcc job ("CUDA compile check 2026-12-08 ... devel merge eaa4c3d vs devel d7afecf": no CUDA regression), so it was not repeated.
- **ROCm build documentation:** unchanged by the merge.

### Verdict
`completed` on linux-gfx950 at eaa4c3d.
126 s (configure + build), 132 steps, exit 0, **0 warnings** in the configure and build logs. `libOpenImageDenoise_device_hip.so.2.5.2`. `.hip_fatbin` targets: `ck_conv_mfma.cpp.o` = gfx90a, gfx942, gfx950; `ck_conv_wmma.cpp.o` and `ck_conv_dl.cpp.o` = the 19 RDNA/APU targets, no CDNA. Unchanged.

### Tests (compared with de22f7c on 2026-11-30)
- `timeout 1800 build/oidnTest --device hip`, 3 runs: **All tests passed** each time, 2517, 2517 and 2493 assertions in 20 test cases (de22f7c: 2535, 2532, 2538; the count varies with the progress callback).
- `timeout 3600 build/oidnTest --device cpu`: **All tests passed (1820 assertions in 20 test cases)** (de22f7c: 1820).
- **CPU-reference differential**, the same 19 option sets x 3 sizes (RT hdr, hdr+alb+nrm, ldr+srgb+alb+nrm at -q high/balanced/fast; hdr+alb; hdr+alb+nrm --clean_aux; ldr+alb; RTLightmap hdr and dir; HIP-only -t half, --maxmem 256, --inplace, --buffer device, --buffer managed against the CPU balanced hdr+alb+nrm output), fresh deterministic numpy PFM inputs at 1920x1080, 1023x577, 257x129 (seeds 1234-1236), `oidnDenoise -d cpu ... -o ref.pfm` then `oidnDenoise -d hip ... -r ref.pfm`, default maxerror: **57/57 errors=0 and exit 0 in each of 3 runs** (de22f7c: 57/57 x3). The per-case avgerror lists of the three runs are identical. avgerror 1.03e-4 to 6.81e-4 on every set except RTLightmap dir (7.20e-3, 7.30e-3, 7.55e-3; highest, as before). RT hdr+alb+nrm balanced: 6.71e-4 (1920x1080), 6.69e-4 (1023x577), 6.75e-4 (257x129) (de22f7c 1920x1080: 6.62e-4; the inputs are regenerated per validation, so the values are comparable in range only).
- **Narrow images (the new minimum padded tile width):** RT hdr+alb+nrm on crops of the 257x129 inputs at 1x1, 7x5, 17x9, 31x64, 32x33, 33x129 and 65x3, HIP vs CPU: **7/7 errors=0**, avgerror 4.8e-4 to 6.2e-4. Not run at earlier heads; added because the merge changes the tiling of images narrower than 32 pixels.
- **Determinism:** 3 `oidnDenoise -d hip --hdr --alb --nrm` outputs bit-identical (md5) at each size: 1 distinct of 3 at 1920x1080, 1023x577 and 257x129.

### MFMA path dispatch and code object (identical to de22f7c)
- `rocprofv3 --kernel-trace --stats --output-format csv` on one 1023x577 RT hdr+alb+nrm run: 49 dispatches; **20 `kernel_grouped_conv_fwd_multiple_abd_xdl_cshuffle`**, 16 AddRelu (5.16 ms total) and 4 Add (1.90 ms) (de22f7c: 49, 20, 5.17 and 1.90 ms). LDS 25088, scratch 0, VGPR 124, Accum_VGPR 52, SGPR 112.
- gfx942 code object unbundled from `ck_conv_mfma.cpp.o`: **96 `v_mfma_f32_32x32x8_f16`**, `.wavefront_size` 64, `.group_segment_fixed_size` 24768, private segment 0, VGPR/SGPR spills 0, AGPR 0, VGPRs max 124, SGPRs max 106, max workgroup 256, **24/24 `s_barrier` preceded by `s_waitcnt lgkmcnt(0)`**.

### Benchmark (information only, same 38-CU CPX partition)
`oidnBenchmark -d hip`: RT hdr_alb_nrm 1920x1080 26.27 ms, 3840x2160 109.53 ms, 1280x720 11.57 ms; RT hdr_calb_cnrm 1920x1080 46.57 ms; RTLightmap 2048x2048 52.73 ms, 4096x4096 230.97 ms. de22f7c on 2026-11-30: 26.21, 109.45, 11.56, 46.52, 52.62 ms. Within 0.2%: no performance change from the merge.

### Integrity and gates
- `git -C projects/oidn/src status --porcelain --untracked-files=no` empty at eaa4c3d. `jargon.py --port oidn`: clean. `moatlib.py audit-clean`: OK. Documentation: the ROCm build entries (README `OIDN_HIP_GFX950`, `doc/compilation.md`, `doc/overview.md`) are present; the merge adds only upstream's two AMX lines to README/doc.
- **CUDA no-regression compile: cuda-not-validated on this host** (no nvcc, no `/opt/conda/envs/cuda-12.8`). Still owed once at eaa4c3d on the mi355 host, against `devel` d7afecf.
- Training smoke run not repeated (the merge changes only upstream's `training/infer.py`; nothing in the HIP library path).

### Verdict
`completed` on linux-gfx942 at eaa4c3d. Satisfies the wave64 gate at this head. Still owed at eaa4c3d: linux-gfx90a and linux-gfx950 revalidation (additive), windows-gfx1151 (last), and the nvcc check.

## Validation 2026-12-09 (windows-gfx1151, validator): devel merge eaa4c3d

Full revalidation of windows-gfx1151 (AMD Radeon 8060S, wave32, `oidnDenoise --ld`: Device 0 HIP "AMD Radeon(TM) 8060S Graphics", PCI 0000:c3:00.0) at eaa4c3def20b77ba4a69357f68ad8da32418963c (= `head_sha`; `validated_sha` was e52151a). No carry-forward: the merge of upstream `devel` d7afecf changes `core/unet_filter` tile padding (minimum padded tile width 32) and Windows has no `binary-equiv` route. Compared below with "Validation 2026-12-02 (windows-gfx1151, e52151a)" and the de22f7c entry. Laptop rules kept: `ulimit -c 0`, `HIP_VISIBLE_DEVICES=0`, one GPU process at a time, `timeout` on every run, no repeat or stress loops, no training, no 4K-and-up benchmark, no 3001/3000 multi-filter sections and no 8192x4320 commit (same exclusions as before; they allocate several GB of this APU's system RAM).

### Toolchain and build
- Same as 2026-12-02: TheRock pip SDK `_rocm_sdk_devel` (rocm-sdk-devel 7.14.0a20260612) from `agent_space/win_rocm_env.sh`, HIP compiler `lib/llvm/bin/clang++.exe` (found by the search with no `OIDN_DEVICE_HIP_COMPILER` override needed after e52151a; here the cached value from the earlier build was reused), host MSVC cl 19.44 (Ninja), ISPC 1.32.0, vcpkg oneTBB. Runtime DLLs staged next to the exes (`rocm_stage_runtime`, `tbb12.dll`). No DLL-load or 719 problem.
- Fork clone `projects/oidn/src`: `git fetch origin && git checkout -B moat-port origin/moat-port`, `git rev-parse HEAD` = eaa4c3d, `moatlib.py protect-fork oidn` (hook installed). The existing clone and build tree were reused instead of a fresh clone, so the build was incremental over e52151a; the merge's source change was rebuilt (HIP sub-build re-ran `ck_conv_*` objects and relinked `OpenImageDenoise_device_hip.dll`). CK a7ed94f71 (rocm-7.2.4), weights 28883d1, `.gitmodules` untouched.
- `bash agent_space/oidn_build.sh` (configure: `cmake -G Ninja ... -DOIDN_DEVICE_HIP=ON -DOIDN_DEVICE_CPU=ON -DROCM_PATH=$ROCM_ROOT -DHIP_CLANG_NUM_PARALLEL_JOBS=2 -DISPC_EXECUTABLE=... -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl`; build `utils/timeit.sh oidn compile -- cmake --build projects/oidn/src/build -j 12`): **exit 0, 70 steps, 0 warnings** in the log, 10m00s wall.

### Tests (compared with e52151a / de22f7c)
- `timeout 1500 oidnTest.exe --device hip "~[multi_filter]~[size]"`: **All tests passed**, 18 test cases, 2521 and 2410 assertions in two runs (e52151a: 2581, 2566; de22f7c: 2638; the count varies with the progress callback). The small sections of the two excluded cases, run with `-c`: "image size: 0x0" 6, "[0,1]x[0,1]" 9, "[1,2]x[1,2]" 15, "3 filters / device: small" 21 assertions, all passed. Total HIP: 2521 + 51 = 2572 assertions in 20 test cases (de22f7c: 2689), with the same 5 sections not run.
- `timeout 1500 oidnTest.exe --device cpu` (full, 44 s): **All tests passed (1820 assertions in 20 test cases)**, identical to every previous platform and run.

### CPU-reference differential (`agent_space/oidn_diff.py`, the same 19 option sets x 3 sizes as de22f7c)
- Inputs: the same deterministic numpy PFMs, 1920x1080 / 1023x577 / 257x129 (seeds 1234-1236). `oidnDenoise -d cpu ... -o ref`, then `oidnDenoise -d hip ... -r ref`, default maxerror, one run per case.
- **57/57 errors=0** (de22f7c: 57/57). avgerror 1.57e-4 to 7.52e-4 on every set except RTLightmap hdr+dir (6.9e-3 to 7.8e-3; de22f7c 6.9e-3 to 7.8e-3). RT hdr+alb+nrm balanced: 6.82e-4 (1920x1080), 6.78e-4 (1023x577), 6.63e-4 (257x129), the same as at de22f7c.
- **Determinism:** 3 HIP outputs bit-identical (md5) at each size, 1 distinct of 3.
- **Narrow crops (new minimum padded tile width of 32), `agent_space/narrow.py`:** RT hdr+alb+nrm on crops of the 257x129 inputs, CPU reference vs HIP, widths 1, 7, 17, 31, 32, 33, 65, 3, and 257x1: 1x1, 7x5, 17x9, 31x64, 32x33, 33x129, 65x3, 1x129, 257x1, 3x129: **10/10 errors=0**, avgerror 4.4e-4 to 7.0e-4. Not run at earlier Windows heads.

### Benchmark (information only)
`oidnBenchmark -d hip -r "RT.hdr_alb_nrm.*(1920x1080|1280x720)$"`, two runs: 1920x1080 60.87 and 60.90 ms/image, 1280x720 32.85 and 30.42 ms/image. The de22f7c Windows run gave 37.18 and 16.42 ms. This is about 1.65-1.85x slower, which is **not** seen on Linux (gfx950, gfx942 and gfx1100 show no change at this head), and the correctness differential is exact. Not diagnosed: the laptop is a shared-power APU with a session of other load and clocks that vary, and one short run per head is not a benchmark. If it matters, it needs a rerun on an idle laptop with the e52151a build side by side; no gate depends on it.

### Gates
- **Integrity:** `git -C projects/oidn/src status --porcelain --untracked-files=no` empty at eaa4c3d. `audit-clean` cannot judge here (it needs the clone recorded for the host); the manual status check stands.
- **Jargon:** `python utils/jargon.py --port oidn` clean (a local `devel` tracking `origin/devel` was created for its range).
- **CUDA no-regression:** not run on this host (no nvcc); recorded at eaa4c3d by the mi355 job ("CUDA compile check 2026-12-08 ... devel merge eaa4c3d"), no regression.
- **ROCm build documentation:** unchanged by the merge beyond upstream's AMX lines.
- Not run, by rule: training smoke, 3x repetition, 4K and larger benchmarks, the 3001/3000 multi-filter and 8192x4320 sections.

### Verdict
`completed` on windows-gfx1151 at eaa4c3d. Satisfies the `windows` and `wave32` gates at this head.

## Benchmark A/B 2026-12-09 (windows-gfx1151): e52151a vs eaa4c3d

Follow-up to the 1.65-1.85x slowdown noted in the eaa4c3d Windows validation. Evidence only; no state change.

- A = eaa4c3d, the existing build in `projects/oidn/src/build`. B = e52151a, a separate local clone (`agent_space/oidn-ab/src`, CK a7ed94f71 and weights 28883d1, the same pins as A) built with the identical `agent_space/oidn_build.sh` recipe (TheRock SDK clang++ for HIP, MSVC cl host, ISPC 1.32.0, vcpkg oneTBB, `-j 12`) in its own build directory: exit 0, 0 warnings. Same runtime DLLs staged next to both exes.
- Power plan: `powercfg /getactivescheme` = Balanced (381b4222-f694-41f0-9685-ff5bb260df2e), unchanged. On AC power (battery 88%, charging).
- The laptop was **not** idle: another session was building cuSZ wheels (two `ninja -j16` HIP builds), CPU load 89-100% throughout. The A/B alternation controls for that, since both builds saw the same load.
- Command (one GPU process at a time, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=0`, `timeout 300`): `oidnBenchmark.exe -d hip -r "RT.*" -s 1280 720` and `-s 1920 1080` (RT x4 input sets plus RTLightmap at that size), in the order A, B, A, B, A, B, A, B, 17:40-17:43.

ms/image, rounds 1-4:

| benchmark | A eaa4c3d | B e52151a |
|---|---|---|
| RT.hdr_alb_nrm 1280x720 | 31.73, 31.29, 31.94, 41.48 | 33.70, 31.81, 32.24, 39.59 |
| RT.hdr_alb_nrm 1920x1080 | 60.94, 59.75, 60.37, 72.30 | 60.49, 61.59, 76.51, 72.36 |
| RT.hdr_calb_cnrm 1920x1080 | 126.21, 125.24, 126.36, 154.06 | 128.50, 126.17, 148.08, 151.65 |
| RTLightmap.hdr 1280x720 | 30.12, 30.48, 30.58, 38.19 | 30.40, 31.63, 31.33, 44.13 |
| RTLightmap.hdr 1920x1080 | 58.24, 58.00, 61.92, 68.74 | 59.77, 61.58, 67.69, 74.87 |

The other RT input sets (ldr_alb_nrm, ldr_calb_cnrm) track hdr_alb_nrm within a few percent in every run. Both builds rose together in rounds 3-4 as the background build's load changed.

**Conclusion: laptop state, not the merge.** e52151a is as slow now (about 60 ms at 1080p, 31-33 ms at 720p) as eaa4c3d, and both match tonight's validation numbers; neither is consistently faster. The 37.2 / 16.4 ms from the de22f7c run (de22f7c and e52151a differ only by a CMake search path) reflect a less loaded laptop. The source diff agrees: `git diff e52151a eaa4c3d -- core` changes only `unet_filter` tile padding (`tileW = max(round_up(W, 16), minPaddedTileW = 32)`) plus a static_assert and comment in `tensor_layout.h`; for W = 1280 or 1920 the padded width is already >= 32, so the change is a no-op at these sizes, and the rest of the merge touches only the CPU and SYCL devices, docs and training. An idle-laptop rerun was not possible in this session; it would only re-establish the absolute numbers, not change the A/B result.
