# LivePortrait notes

## Intake screen (2026-11-05, windows-gfx1151 host, intake role)

Source: third-party "AMD AI Software Gap Matrix" seed, entry "LivePortrait and talking-head / lip-sync stacks" (verdict unknown, AMD path "upstream"). Upstream screened at its default branch `main`, shallow clone, last commit 2026-06-01.

### Licence

- Top level: MIT (`LICENSE`, "Copyright (c) 2024 Kuaishou Visual Generation and Interaction Center"). GitHub reports NOASSERTION because the file appends a note after the MIT text: "The code of InsightFace is released under the MIT License. The models of InsightFace are for non-commercial research purposes only." Recorded `license_spdx = MIT`.
- Model weights (HF `KwaiVGI/LivePortrait`): card licence `mit`. The InsightFace `buffalo_l` detection models it downloads are non-commercial research only (stated in the LICENSE note). This restricts USE, not contribution; no weights would be modified or redistributed by a port.
- Vendored `src/utils/dependencies/XPose/` (animals mode only): the vendored files carry Apache-2.0 headers from Deformable DETR / DETR / ED-Pose (SenseTime, Facebook, IDEA), and the `.cu` op is Deformable DETR's MultiScaleDeformableAttention (Apache-2.0, SenseTime 2020). However the X-Pose upstream repository (IDEA-Research/X-Pose, `LICENSE.txt`) is "License for Non-commercial Scientific Research Purposes" covering its codes, datasets and models. Mixed per-part: see question below.
- Vendored `src/utils/dependencies/insightface/`: MIT code (per LICENSE note).
- `python3 utils/licenses.py scan-nvidia agent_space/LivePortrait-screen`: no NVIDIA proprietary licence text.

### Where the CUDA is, and whether it is required

- The only compiled CUDA: `src/utils/dependencies/XPose/models/UniPose/ops/src/cuda/{ms_deform_attn_cuda.cu, ms_deform_im2col_cuda.cuh}` (~63 KB) plus `vision.cpp` and a CPU stub. This is the standard Deformable-DETR MSDeformAttn op, built by hand (`python setup.py build` in that directory) and used ONLY by animals mode (X-Pose animal keypoints, `src/utils/animal_landmark_runner.py`).
- `ops/setup.py` gates on `torch.cuda.is_available() and CUDA_HOME is not None`, else `raise NotImplementedError`. On ROCm PyTorch `CUDA_HOME` is normally None, so the op cannot even be attempted today; the gate needs a `ROCM_HOME` / `torch.version.hip` branch, after which `CUDAExtension` hipifies it. The op is widely HIP-ported elsewhere (mmcv, Deformable-DETR forks); expected faults are mild (atomicAdd on half in the backward pass, which inference does not use).
- `ops/functions/ms_deform_attn_func.py` does `import MultiScaleDeformableAttention as MSDA` unconditionally, though a pure-PyTorch `ms_deform_attn_core_pytorch` exists in the same file. A fallback to it would make animals mode run with no extension at all (slower).
- Humans mode (the default, `inference.py`, `app.py`) is pure PyTorch: `F.grid_sample` warping, SPADE generator, optional `torch.compile`. Device selection is `'cuda:' + device_id` with an mps branch, which works unchanged on ROCm PyTorch. `torch.backends.cudnn.benchmark = True` is harmless on ROCm (MIOpen). FP16 autocast is on by default (`flag_use_half_precision`), worth validating on RDNA for the "black boxes" artefact the config comment warns about.

### Other GPU dependencies

- `onnxruntime-gpu==1.18.0` (requirements.txt) for InsightFace face detection (`buffalo_l`, RetinaFace) and the human landmark model. Providers hard-coded to `["CUDAExecutionProvider"]` in `src/utils/cropper.py` and `src/utils/human_landmark_runner.py`; on AMD ORT falls back to CPU with a warning. The ROCm EP is gone and is not an AMD path. Two routes: CPU `onnxruntime` (works, per-frame detection/landmarks on CPU; cropping only, the heavy generator stays on GPU), or AMD's MIGraphX EP (`onnxruntime-migraphx` wheels, Linux only) to be measured. Windows has only CPU (or DirectML, not ROCm).
- No other compiled GPU deps; `transformers` (CLIP text encoder for X-Pose) is pure PyTorch.
- No MOAT project dependencies (`depends_on` stays empty).

### Duplicate effort

- Upstream docs: no AMD/ROCm/HIP mention. Upstream PRs (all states, "hip OR rocm OR amd"): none. Branches: only `main`. Open issues #110 "AMD GPU support?" (maintainer tagged it, no work) and #314 "DirectML/amd gpu support". HF discussion KwaiVGI/LivePortrait/discussions/1: maintainers said they might test on AMD, low priority.
- AMD-Ecosystem / ROCm orgs: no fork or same-named project found. `amd` and `AMD-AGI` orgs are behind SAML SSO for this token, so that part of the check is open.
- Community fork `thebestryan/LivePortrait-AMD` (1 star, pushed 2026-06-18, 3 commits ahead): humans mode only, adds `requirements_amd.txt` (torch 2.3.1 + ROCm 5.7, CPU onnxruntime) and an `onnx_provider.py` that prefers the removed `ROCMExecutionProvider`; states animals mode unsupported. Non-authoritative: hint only, not a base. It does confirm humans mode runs on ROCm PyTorch without code changes beyond ORT provider selection.

### Maintenance

- Not archived, ~19.4k stars. Last commits 2026-06-01, 2026-03-02, 2025-11-16; the last merged PRs are doc/link fixes (latest 2025-11-16), the last code PR merged 2025-02-02 ("fix: cuda 12.8 error"). 11 open PRs. Low-activity but alive; an upstream PR is possible but may sit.

### Assessment

Validate-lane-style job with a small compiled tail. Work:
1. Humans mode: run `inference.py` on ROCm PyTorch (fp16 and fp32) on wave64 / wave32 / Windows; provider selection that picks `MIGraphXExecutionProvider` when present, else CPU, without the CUDA-EP warning; a `requirements_rocm.txt` (no `onnxruntime-gpu`); README install section for AMD.
2. Animals mode: `ops/setup.py` ROCm branch so the MSDeformAttn op builds via hipify; validate forward against `ms_deform_attn_core_pytorch` on GPU; optionally a pure-PyTorch fallback when the extension is absent.
3. No test suite upstream: validation is the inference scripts on the bundled examples plus an op-level parity check against the PyTorch reference.

### Question for jeff

Animals mode vendors X-Pose. The vendored files carry Apache-2.0 headers (the `.cu` is Deformable DETR's, SenseTime, Apache-2.0), but the X-Pose upstream repo is under IDEA's "License for Non-commercial Scientific Research Purposes" for its codes, datasets and models. Is it acceptable to recommend contributing the HIP build fix to the vendored MSDeformAttn op (Apache-2.0 origin) inside that directory, or should the port be scoped to humans mode only (MIT code, no compiled extension) and leave animals mode deferred?

## Planning (2026-11-20, linux-gfx950 host, planner role; no GPU used, nothing built)

### Question 1 for Jeff (must be ruled before a porter starts): is Animals mode in scope?

This is the intake question, still open. Animals mode is the only part of LivePortrait with compiled CUDA: the vendored X-Pose `MultiScaleDeformableAttention` extension (`src/utils/dependencies/XPose/models/UniPose/ops/`). Its files carry Deformable DETR's Apache-2.0 headers (SenseTime 2020), but X-Pose's own repository (IDEA-Research/X-Pose) is under IDEA's "License for Non-commercial Scientific Research Purposes". LivePortrait already ships the subtree under its MIT top-level licence; a port would not add or redistribute anything new, only touch the vendored build.

Options:

- **A. Full port (planner's recommendation).** Humans mode + ONNX provider selection + ROCm requirements/README, AND Animals mode: a ROCm branch in the vendored `ops/setup.py` gate (the only source edit expected in X-Pose; the `.cu` hipifies as is), validated with the op's own `ops/test.py` (forward parity + gradcheck) and `inference_animals.py`. Reason: the edited file and the kernel are Deformable DETR code under Apache-2.0, the change is a build gate, and without it Animals mode cannot run on AMD at all; upstream documents Animals mode as a supported feature.
- **B. Humans mode only; Animals mode deferred** (`deferred.py add` against LivePortrait, README says Animals mode is NVIDIA-only for now). Zero edits under `XPose/`. The surface.json `owed` entries for the four Animals components become `scoped_out` with Jeff's ruling as the reason.
- **C. Humans mode, plus a pure-PyTorch fallback for Animals mode** (`ms_deform_attn_func.py` uses the existing `ms_deform_attn_core_pytorch` when the extension is missing) instead of building the extension. Still edits a vendored X-Pose file, changes behaviour for CUDA users without the extension (today a NameError), and is slower; listed for completeness, not recommended.

Until ruled, `surface.json` lists the four Animals components (`extension:MultiScaleDeformableAttention`, `test:msdeformattn-op`, `mode:animals-inference`, `app:gradio-animals`) under `owed` with this question as the reason, so `pr_ready` refuses; nothing was cut.

No other decision is needed: the ONNX Runtime route follows the standing rule (ROCm library over CPU fallback): MIGraphX EP on Linux, CPU EP on Windows named as a CPU fallback because no ROCm EP ships for Windows (`onnxruntime-migraphx` 1.27.1 on PyPI is manylinux x86_64 only; `pip download --platform win_amd64` finds nothing, 2026-11-20).

### Findings

- Upstream analysed at `9b294b3d0536` (main, 2026-06-02). `ext_type` set to `torch-extension`. Plan: `plan.md`; surface: `surface.json` (floor: 2 CUDA files, 7 kernels, 16 launches, no CUDA libraries; components added by hand since the scan finds none in a setup.py-less Python app).
- Humans mode is pure PyTorch; device strings `'cuda:N'` work on ROCm torch. The only AMD gap is ONNX Runtime: `CUDAExecutionProvider` hard-coded in `src/utils/cropper.py:59,62` and `src/utils/human_landmark_runner.py:36-40` (ORT silently falls back to CPU with a warning), and `requirements.txt` pins `onnxruntime-gpu==1.18.0`.
- MSDeformAttn kernels: no warp intrinsics, `warpSize`, lane masks or textures; backward reductions are `__syncthreads`-separated tree reductions (wavefront-width agnostic); blocks of `channels` threads; max static LDS 24 KB (double, 1024). `#include <THC/THCAtomics.cuh>` maps under torch hipify to `THH/THHAtomics.cuh`, which the ROCm torch install carries (checked in this host's torch 2.16 ROCm build, `include/THH/THHAtomics.cuh`); fallback is `<ATen/cuda/Atomic.cuh>`. `Tensor::data<T>()` / `type()` are deprecated but still present in torch 2.16 headers.
- `ops/setup.py:38` builds only with `torch.cuda.is_available() and CUDA_HOME is not None`; ROCm torch has `CUDA_HOME=None`, so the extension cannot be built on AMD today without the gate change.
- `ops/test.py` is the only real test in the repository: forward double/float vs `ms_deform_attn_core_pytorch`, and gradcheck for channels 30..3096 (covers all six backward kernels). Humans mode has no tests; validation is the inference scripts (plan.md, Test plan).
- `deformable_transformer.py:1052` turns autocast off only around the FFN; the attention op (float/double dispatch only) runs inside the runner's fp16 autocast. Same on CUDA; flagged as risk 7 in plan.md, not a port change.

## Ruling on Question 1 (Jeff Daily, 2026-11-23)

**A, full port.** Humans mode, ONNX provider selection, ROCm requirements and README, and Animals mode: a ROCm branch in the vendored X-Pose `ops/setup.py` gate, validated with the op's own `ops/test.py` (forward parity and gradcheck) and `inference_animals.py`. Standing ruling of the same day: Windows laptop GPU runs go last across all ports; they are queued, not started.

## Porting (2026-11-23, linux-gfx1100, porter role)

Fork `moat-port` at `00f208cdf0e7` (4 commits on `main` 9b294b3): provider helper + `requirements_rocm.txt` (60652fc), X-Pose `setup.py` ROCm gate (7436007), README/readme_zh_cn ROCm sections (e9e604e), README workaround wording (00f208c). Pushed; `advance-head` recorded. Dispatched by Jeff as a fleet job; nobody could answer questions during it, so the decisions below are recorded, not taken.

### Question 1 for Jeff: should the code work around the Animals-mode FP16 black boxes on ROCm?

Animals mode in its default half precision produces black boxes on this GPU (Radeon PRO W7800, gfx1100). The cause is a MIOpen defect, not the port: MIOpen's FP16 Winograd forward convolution overflows when inputs are large, although the exact output is far inside the FP16 range (evidence below; registered as `miopen-fp16-winograd-overflow`). Humans mode is not affected (no non-finite values in 32 generator outputs, video diffs below).

- **A. Documentation only (what the branch does now).** README (both languages) says: on some AMD GPUs, Animals mode in half precision shows black boxes; run with `--no_flag_use_half_precision` or set `MIOPEN_DEBUG_CONV_WINOGRAD=0`. No code change; the documented command `python inference_animals.py ...` still gives black boxes on gfx1100 until MIOpen is fixed.
- **B. Guarded code workaround.** On ROCm PyTorch only (`torch.version.hip`), `os.environ.setdefault("MIOPEN_DEBUG_CONV_WINOGRAD", "0")` before the first convolution in the Animals path (e.g. at the top of `inference_animals.py` and `app_animals.py`). Only the process-level variable was tested here; setting it after torch has run a convolution was not. Documented command just works; the cost is that every conv in the process loses Winograd (speed not measured; output within 1.35/255 of FP32). Upstream sees an env-var workaround for a vendor library bug.
- **C. Default Animals mode to FP32 on ROCm.** Change the default of `flag_use_half_precision` for the Animals path when `torch.version.hip` is set. Exact FP32 output, slower, and a behaviour difference users may not expect.

Recommendation: B is the "documented command works" option the standing rule leans towards, but it puts a vendor-bug workaround in upstream code, which is Jeff's call. A is what is pushed. Nothing else in the port depends on this answer.

### Other items needing a person

- **Fork default branch.** The standing rule makes `moat-port` the GitHub default branch of every AMD-Ecosystem fork; `AMD-Ecosystem/LivePortrait`'s default is still `main`. Changing it is a `gh` write a fleet worker may not make. Command for a person: `gh repo edit AMD-Ecosystem/LivePortrait --default-branch moat-port`.
- **CUDA no-regression compile** was not run: this host has no nvcc. The CUDA-side changes are the `setup.py` condition (CUDA clause unchanged, inside an `or`) and the provider helper (returns `CUDAExecutionProvider` whenever `torch.version.hip is None`, as before). Owed on the nvcc host (mi355) before presenting: `cd src/utils/dependencies/XPose/models/UniPose/ops && python setup.py build` against a CUDA torch. Record `cuda-not-validated` if the host's torch is ROCm-only.
- **Windows**: queued last per the 2026-11-23 ruling; not started.
- **`benchmark:speed` is `owed`** in surface.json (speed.py aborts in inductor, below). Scoping it out or accepting a rerun elsewhere is a person's call.
- **Draft MIOpen issue** (for Jeff; not posted). Target ROCm/rocm-libraries with labels `bug` and `project: miopen` (look up exact label names with `gh label list` first). Title: `[MIOpen] FP16 Winograd conv returns inf for in-range output`. Body:

====
MIOpen's FP16 Winograd forward convolution returns inf/NaN for inputs whose exact convolution result is well inside the FP16 range. Seen on a Radeon PRO W7800 (gfx1100) with TheRock ROCm 10.2.0a20261022 (HIP 7.17) and PyTorch 2.16.0a0+rocm10.2.0a20261022.

Reproducer (PyTorch):

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
x = torch.zeros(1, 512, 64, 64)
sign = (torch.arange(64)[:, None] + torch.arange(64)[None, :]) % 2 * 2 - 1
x[:, 0] = 30000.0 * sign
w = torch.randn(512, 512, 3, 3) * 0.01
xh, wh = x.half().cuda(), w.half().cuda()
ref = F.conv2d(xh.float(), wh.float(), padding=1)
out = F.conv2d(xh, wh, padding=1).float()
print(ref.abs().max().item(), torch.isinf(out).sum().item(), torch.isnan(out).sum().item())
```

| input magnitude | exact output max | default (`ConvWinoFuryRxS<2-3>`) | `MIOPEN_DEBUG_AMD_WINOGRAD_FURY_RXS_F2X3=0` (`ConvBinWinogradRxSf2x3g1`) | `MIOPEN_DEBUG_CONV_WINOGRAD=0` |
|---|---|---|---|---|
| 16000 | 1792 | finite, max abs err 1.75 | finite, 1.58 | finite, 0.48 |
| 30000 | 3360 | 2097152 of 2097152 outputs inf | finite, 2.89 | finite, 0.97 |
| 40000 | 4480 | 2097152 NaN | 2097152 inf | finite, 0.99 |

The failures start where the Winograd input transform (sums and differences of up to four inputs) exceeds 65504, so the transformed tiles appear to be held in FP16. Real-world impact: LivePortrait's animal generator has a 3x3 conv with input magnitude 38304 and exact output max 12689; with the default solver 2048 outputs become inf and the rendered video shows black boxes. Expected: an in-range result, as the direct and implicit-GEMM solvers give.
====

### Environment (reproducible recipe)

- Host: AMD Radeon Pro W7800 48GB, gfx1100, `HIP_VISIBLE_DEVICES=0` (job pin). Every GPU run under `ulimit -c 0` and `timeout`.
- ROCm 10.2 exists only as nightlies: `repo.amd.com/rocm/whl/<family>/` stops at 7.13 (whl-multi-arch at 7.14.1); `https://nightly.repo.amd.com/rocm/whl-next/` (redirects to `/rocm/pytorch/whl-next/`) carries 10.1, 10.2 and 10.3. Installed into the job venv (`$FLEET_VENV`, Python 3.11):
  `pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1100]==2.16.0a0+rocm10.2.0a20261022" "torchvision==0.30.0a0+rocm10.2.0a20261022" "rocm[libraries,devel,device-gfx1100]==10.2.0a20261022"` (HIP 7.17.26422). pip warns about the base image's 10.1 device wheels reached through the venv's base-links `.pth`; harmless, the venv's 10.2 copies shadow them (`/proc/self/maps` shows the venv `_rocm_sdk_core/lib/libamdhip64.so.7`).
- `pip install -r requirements_base.txt` (pins resolve with torch 2.16 nightly; numpy 1.26.4, onnx 1.16.1), then `onnxruntime-migraphx==1.27.1`.
- **MIGraphX runtime**: TheRock's SDK has none and the host has no `/opt/rocm`. Built AMDMIGraphX develop `f0239c9` (2.19.0, `libmigraphx_c.so.3`) from source against the venv SDK, about 90 s at -j32: deps nlohmann/json v3.8.0, msgpack-c cpp-3.3.0, rocm-cmake 6a7c5b73 (the SDK's ROCmCMakeBuildTools 0.14.0 lacks `rocm_add_version_resource`) into `$J/deps/prefix`; system protobuf 3.21 and sqlite3. Configure: `CXX=$R/llvm/bin/clang++ CC=$R/llvm/bin/clang cmake .. -G Ninja -DCMAKE_PREFIX_PATH="$J/deps/prefix;$R" -DROCM_PATH=$R -DHIP_PATH=$R -DCMAKE_INSTALL_PREFIX=$J/deps/migraphx-install -DGPU_TARGETS=gfx1100 -DMIGRAPHX_ENABLE_MLIR=OFF -DMIGRAPHX_USE_COMPOSABLEKERNEL=OFF -DMIGRAPHX_ENABLE_PYTHON=OFF -DMIGRAPHX_ENABLE_TENSORFLOW=OFF -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH=<venv _rocm_sdk_core/lib;_rocm_sdk_libraries/lib;install lib>` with `R=$(rocm-sdk path --root)`. MIOpen, rocBLAS, hipBLASLt, hipRTC stayed on. Run time: `LD_LIBRARY_PATH=$J/deps/migraphx-install/lib` (the EP's RUNPATH is `/opt/rocm-7.2.4/lib:/opt/rocm/lib`); when torch is not imported first, the venv `_rocm_sdk_core/lib` and `_rocm_sdk_libraries/lib` must be on it too, else the EP fails to load and ORT silently retries on CPU.
- Extension: `ROCM_HOME=$(rocm-sdk path --root) PATH=$ROCM_HOME/bin:$PATH PYTORCH_ROCM_ARCH=gfx1100 python setup.py build install` in `ops/`. Set `ROCM_HOME` explicitly: `hipcc` first on PATH is the base image's 10.1 SDK. Builds with deprecation warnings only (`Tensor.data<T>()`, `type()`, `atomicAddNoRet`); `THC/THCAtomics.cuh` hipifies to `THH/THHAtomics.cuh`, present. Offload arch gfx1100.
- Weights: `snapshot_download('KwaiVGI/LivePortrait', local_dir='pretrained_weights', ignore_patterns=['*.git*','README.md','docs/*'])`. With huggingface_hub 2.x the README's `huggingface-cli download ... --exclude "*.git*" "README.md" "docs"` downloads only README.md (the CLI reads the trailing arguments as filenames and ignores `--exclude`). Upstream doc drift, not ROCm.
- Gradio needed environment pins that upstream does not make (upstream drift, affects CUDA users equally; not changed in the port): `huggingface_hub<1` (gradio 5.1.0 imports `HfFolder`), `fastapi==0.115.2`, `pydantic==2.10.6` (gradio_client 1.4.0 fails with `TypeError: argument of type 'bool' is not iterable` on pydantic 2.14, HEAD / returns 500), and `no_proxy=127.0.0.1,localhost`.

### Evidence

All on gfx1100 at the code of `e9e604e` (00f208c changes only README wording).

**X-Pose op (`ops/test.py`)**: `check_forward_equal_with_pytorch_double` True (max abs 8.67e-19, rel 2.35e-16); `..._float` True (max abs 4.66e-10, rel 1.13e-07); `check_gradient_numerical` True for D=30, 32, 64, 71, 1025. D=2048 OOMs in the test's slow-mode gradcheck (dense double Jacobians, 7.5 GiB each; 37.5 GiB in use of 45 GiB) in a fresh process too, and D=3096 likewise; a test-size limit, not a port fault. With `gradcheck(fast_mode=True)`: D=30 and 2048 True; D=1025 and 3096 failed only the reentrancy check ("Backward is not reentrant ... although analytical gradient matches numerical"), True with `nondet_tol=1e-12`. Measured run-to-run spread over 20 backward passes: 0 for D<=1024 in double; D=1025: 2.2e-16 (value), 9.9e-16 (loc), 4.2e-16 (attn); D=3096: up to 3.0e-15; float D=3096 up to 1.9e-6. The backward kernels accumulate with atomicAdd (and the >1024 multi-block path adds global atomics), so ordering nondeterminism is inherent on any GPU. Scripts: `agent_space/lp_gradcheck_one.py`, `lp_reentrant.py` (container-local).

**Humans mode** (`inference.py`, MIGraphX EP active, no provider fallback message, model cache warm): default s0/d0 fp16 19 s; s9/d0 19 s; s13.mp4 (video source)/d0 22 s; s9/d12.jpg 11 s; s9/d0.pkl 17 s; `--no_flag_use_half_precision` 34 s; `--flag_do_torch_compile` 548 s cold (one autotune candidate rejected by inductor: "permute(sparse_coo) ... input.dim() = 5 is not equal to len(dims) = 4. Ignoring this choice"), output within mean 0.548/255 (max 29) of eager fp16. `talking.pkl` and `laugh.pkl` fail on every platform with `KeyError: 'c_d_eyes_lst'` (animal templates without the human eye/lip keys); upstream data, not ROCm.

**FP16 vs FP32 vs CPU, Humans mode** (ONNX on CPU EP for all three so the crops are identical):
- Decoded output video (s0/d0, 78 frames, 704x600, values 0..255): GPU FP32 vs CPU FP32 mean 0.062, p99 2, max 22, 0 dark 16x16 blocks; GPU FP16 vs CPU FP32 mean 0.544, p99 3, max 29, 0 dark blocks; GPU FP16 vs GPU FP32 mean 0.544, max 26. ("dark block": 16x16 block mean < 8 in the candidate but > 40 in the reference.)
- Generator output before encoding (4 sources x 8 d0 frames, 32 x 3x512x512; `agent_space/lp_tensorcmp.py`), x255: no NaN/Inf in any mode; GPU FP32 vs CPU mean 0.0003, max 0.040; GPU FP16 vs CPU mean 0.378, p99.9 8.6, max 66.5, 2.73% of values off by >2, 0.12% by >8, 0 dark blocks. The large FP16 differences are thin edge lines: per image at most 42 pixels exceed 32/255, the largest connected region 20 px.
- CPU wall clock for the same video: 364 s vs 61 s (GPU FP32) and 106 s (GPU FP16, cold MIOpen find).
- MIGraphX vs CPU cropping changes the output by mean 0.53-0.54/255 (max 25), the same size as the FP16 effect, 0 dark blocks.

**Animals mode** (`inference_animals.py -s s39.jpg -d wink.pkl --driving_multiplier 1.75 --no_flag_stitching`, 57 frames): FP32 finishes, no non-finite values. FP16 (default) finishes but `parse_output` warns "invalid value encountered in cast"; vs FP32: mean 96.0/255, 69.7% of pixels off by >16, 36307 dark blocks (black boxes). Forward hooks: first non-finite output at `spade_generator.G_middle_5.conv_1` (Conv2d), inputs finite with absmax 38304, output 2048 inf; NaN downstream in the decoder. Per-layer absmax over the run (FP32 / FP16): `G_middle_5.norm_1` 50304 / 50240, `G_middle_5.conv_1` 14540 / 14528 (finite part), so the model stays in FP16 range. Replaying the captured conv (x 1x512x64x64 fp16, w 512x512x3x3): exact output max 12689; default MIOpen (chooses `ConvWinoFuryRxS<2-3>`, also with `cudnn.benchmark`) 2048 inf; `MIOPEN_DEBUG_CONV_WINOGRAD=0` 0 inf, max abs err 3.77 (rel 6e-3); `MIOPEN_DEBUG_AMD_WINOGRAD_FURY_RXS_F2X3=0` 0 inf, max abs err 9.07. End to end with either variable: mean 1.35/255 vs FP32, max 25-33, 0 dark blocks. Synthetic reproducer and solver table in the draft issue above (`agent_space/lp_wino_synth.py`). Not checked on wave64; Fury is the RDNA Winograd kernel, so the wave64 validator should still run the FP16 Animals command and the dark-block comparison.

**ONNX provider parity** (`agent_space/lp_ortparity.py`, 26 bundled .jpg sources, 24 with faces; s39 and s41 are animals, no face in either provider): same face counts, boxes and scores equal to 3 decimals, 106-point landmarks within 0.026 px, 203-point landmarks within 0.049 px. Steady per image: CPU EP 86-92 ms, MIGraphX 12.2-12.5 ms. MIGraphX session build + first image: 517 s on the very first run on the host (cold), 57-58 s warm, 2.9 s with `ORT_MIGRAPHX_MODEL_CACHE_PATH` set and populated (132 MB cache). Per model, warm: det_10g compile 10.6 s then 2.2 ms, 2d106det 16.7 s then 0.7 ms, landmark 29.8 s then 6.4 ms. Provider helper branches checked by monkeypatching: ROCm+MIGraphX -> MIGraphX, ROCm without it -> CPU (landmark CPU session keeps 4 intra-op threads), CUDA torch -> CUDA, `flag_force_cpu` -> CPU. With `onnxruntime-migraphx` installed but no MIGraphX runtime, ORT prints "Failed to load library ... libmigraphx_c.so.3" and retries on CPU; the run still completes.

**Gradio**: `app.py` and `app_animals.py` serve `/` with HTTP 200 (after the environment pins above). No request driven through the UI.

**speed.py**: aborts (SIGABRT) while inductor max-autotunes the motion extractor: a Triton conv candidate for `convolution(1x192x32x32, 384x192x2x2)` stride 2 raises `hipErrorLaunchFailure`, then "Error in codegen for ComputedBuffer(name='buf235' ...)". The GPU is healthy afterwards. `inference.py --flag_do_torch_compile` compiles only the warping module and the generator and passes. Not a port change (speed.py is untouched); torch 2.16.0a0+rocm10.2.0a20261022 nightly. Not retried with a different hypothesis.

### Lesson for cuda-to-rocm: MIOpen FP16 Winograd overflows on large in-range inputs

For `faults-numerics.md` (half precision). Symptom: FP16 (autocast) inference gives black or NaN regions on an RDNA3 card, FP32 is clean, and the per-layer FP32 magnitudes are all well under 65504. Cause: MIOpen's FP16 Winograd forward solvers (`ConvWinoFuryRxS<2-3>`, then `ConvBinWinogradRxSf2x3g1`) overflow when inputs reach about 30000 (Fury) or 40000 (the other), apparently holding the input-transform tiles in FP16; the exact convolution output can be under 5000. Diagnose with forward hooks that report the first module whose inputs are finite and output is not, then replay that conv alone with `MIOPEN_LOG_LEVEL=5` (prints "FW Chosen Algorithm") and with `MIOPEN_DEBUG_CONV_WINOGRAD=0`. Workaround: `MIOPEN_DEBUG_CONV_WINOGRAD=0`, or FP32 for that model. Seen on gfx1100, ROCm 10.2.0a20261022 (LivePortrait Animals mode).

### Lesson for cuda-to-rocm: ONNX Runtime's MIGraphX EP from PyPI needs a MIGraphX runtime and a cache

For `libraries.md` (ONNX Runtime). `onnxruntime-migraphx` (PyPI 1.27.1, Linux x86_64 only) bundles only the provider library; it NEEDs `libmigraphx_c.so.3` and `libamdhip64.so.7` with RUNPATH `/opt/rocm-7.2.4/lib:/opt/rocm/lib`, so it needs ROCm's `migraphx` package (or a MIGraphX built against the same ROCm as the PyTorch in the process; the pip-installed TheRock SDK ships none). If the runtime is missing, ORT prints "Failed to load library" and silently retries on CPU, so check `session.get_providers()`. MIGraphX compiles each model on first use (tens of seconds per model, minutes cold); `ORT_MIGRAPHX_MODEL_CACHE_PATH=<dir>` saves the compiled programs and cut the session build from 58 s to 3 s. Select the provider only when `torch.version.hip` is set and `MIGraphXExecutionProvider` is in `get_available_providers()`, so a CUDA build keeps its provider unchanged. Building MIGraphX against a pip SDK takes about two minutes with MLIR and CK off; the SDK's `rocm-cmake` may be too old (`rocm_add_version_resource`), so use the commit MIGraphX's requirements.txt pins. (LivePortrait)

### Lesson for moat-porting: fleet guard reads command text, not intent

For the "Fleet hosts" section. The fleet guard refuses any shell command whose text contains `pip install`, including prose inside a heredoc (a README edit with an install line was refused); write such text with the Write tool and run the script. It judges `git push` by the repository the command starts in, so `cd <moat checkout> && ... && cd projects/<name>/src && git push` is refused as a push to the MOAT origin; run the push as its own command from inside the fork clone. (LivePortrait)

## Review 2026-11-23 (linux-gfx950, reviewer role, fleet job)

Reviewed `moat-port` at `00f208cdf0e7` (4 commits on `main` 9b294b3) with the pr-review skill; every point below was re-checked against the code. Porter Question 1 (FP16 Animals-mode workaround: docs only vs code) is Jeff's and still open; reviewed as the branch stands (option A, documentation only) and not treated as a finding.

Verdict: **no findings; review passed.**

Checked and clean: provider helper `src/utils/human_landmark_runner.py:26-32` returns `CUDAExecutionProvider` whenever `torch.version.hip is None`, so CUDA and CPU-only torch behave as before in both `cropper.py:59,62` and `LandmarkRunner`; ROCm without MIGraphX reaches the existing CPU branch with its 4 intra-op threads; mps and `flag_force_cpu` untouched; InsightFace never passed `device_id` to the detector on CUDA either, so the MIGraphX path matches it. `ops/setup.py:39` CUDA clause byte-identical inside an `or`; the ROCm clause needs no visible GPU (plan risk 6). `requirements_rocm.txt`: `onnxruntime-migraphx` 1.27.1 has cp310-cp314 manylinux_2_34 wheels; `onnxruntime` 1.27.0 has `win_amd64` and requires Python >= 3.11, which the README states. `https://download.pytorch.org/whl/rocm7.2` serves cp311 torch 2.11-2.14.1 and torchvision; torchaudio exists there only as 2.11.0, so the README's three-package command resolves to torch 2.11.0 (consistent, same pattern as upstream's CUDA command; torchaudio is unused by the code). Branch is 0 commits behind `origin/main` (fetched). `utils/jargon.py --port LivePortrait`: clean. Titles <= 72, `[ROCm]` earned on all four, "Authored with Claude.", Test Plans present, no trailer, ASCII. Strategy B (torch hipify) is right for the setup.py extension; kernels have no warp intrinsics or width assumptions (re-read, matches plan).

### CUDA no-regression compile (owed by the porter): done

Real nvcc 12.8 (V12.8.93, `/usr/local/cuda-12.8`) against `torch 2.11.0+cu128` in a job-local venv (`venv-cuda`), on a `git archive 00f208c` export of `ops/`:

```
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST="8.0;9.0" python setup.py build
```

As-is this raises `NotImplementedError('Cuda is not availabel')` because the host has no NVIDIA GPU and the unchanged upstream CUDA clause requires `torch.cuda.is_available()`; same on upstream `main`. Rerun with `torch.cuda.is_available` patched to `True` in a wrapper that runs `setup.py` (so the unchanged CUDA branch is taken): build rc=0 in 15 s, 59 warnings (unused `q_col`, deprecated `Tensor::type()` / `data<T>()`; no errors), `.so` carries `sm_80` and `sm_90` cubins (`cuobjdump --list-elf`), and `import MultiScaleDeformableAttention` in the CUDA torch exports `ms_deform_attn_forward/backward`. Not checked: running it (no NVIDIA GPU); the Python provider helper on a CUDA host (by code reading only). `ROCM_HOME` imports cleanly from a CUDA torch's `cpp_extension`.

### Porter's MIOpen FP16 Winograd claim, checked on gfx950 (AMD Instinct MI355X, wave64)

TheRock ROCm 10.2.0a20261022 (HIP 7.17.26422), torch 2.16.0a0+rocm10.2.0a20261022 in `$FLEET_VENV`. The porter's synthetic reproducer (512x512x3x3 FP16, one input channel at +-mag, `padding=1`; reference in float64):

| mag | exact max | default (`ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC`, also with `cudnn.benchmark`) | Winograd forced: `ConvWinoRageRxS<2-3>` | `..._RAGE_RXS_F2X3=0` -> `ConvBinWinogradRxSf2x3g1` | also `RXS_F2X3=0 RXS_F2X3_G1=0` -> `ConvBinWinogradRxSf3x2` |
|---|---|---|---|---|---|
| 16000 | 1792 | finite, err 0.95 | finite, 1.41 | finite, 1.58 | finite, 0.76 |
| 30000 | 3360 | finite, 2.00 | 1048576 inf + 1048576 NaN | finite, 2.89 | finite, 1.42 |
| 40000 | 4480 | finite, 3.86 | 2097152 NaN | 2097152 inf | 273861 inf + 1758267 NaN |
| 60000 | 6720 | finite, 3.99 | 2097152 NaN | 2097152 inf | same as 40000 |

"Winograd forced" = `MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0 MIOPEN_DEBUG_CONV_DIRECT=0 MIOPEN_DEBUG_CONV_GEMM=0 MIOPEN_DEBUG_CONV_FFT=0`; solver names from `MIOPEN_LOG_LEVEL=5` "FW Chosen Algorithm". Conclusions: the root cause holds and is not RDNA-only: every FP16 Winograd solver MIOpen has for this shape on gfx950 overflows at the same thresholds as on gfx1100 (the f2x3 kernels at 30000-40000, consistent with an FP16 input transform of up to four summed inputs: 4 x 16000 < 65504 < 4 x 30000). On gfx950 MIOpen does not pick Winograd for this shape (it is the same shape as `G_middle_5.conv_1`), so the default FP16 path does not overflow here; the end-to-end Animals FP16 run in validation below is the evidence for the real layer. For the draft MIOpen issue and the `miopen-fp16-winograd-overflow` deferral this adds: reproduced on gfx950 with the solvers forced (`ConvWinoRageRxS<2-3>`, `ConvBinWinogradRxSf2x3g1`, `ConvBinWinogradRxSf3x2`). For the lesson's promotion: the overflow is a property of MIOpen's FP16 Winograd solvers on both RDNA and CDNA; which GPUs hit it by default depends on solver selection. Script: `agent_space/wino_synth.py` (container-local; the code is the draft issue's reproducer looped over magnitudes).

Lesson checks: the MIGraphX EP lesson's NEEDED libraries are right; its RUNPATH is `/opt/rocm-7.2.4/lib:/opt/rocm-7.2.4/lib/migraphx/lib:/opt/rocm/lib` (`readelf -d`), one entry more than quoted, immaterial. The guard lesson matches this job's experience (a `grep` whose text contained the install phrase was refused).

## Ruling on the porter's Question 1 (Jeff Daily, 2026-11-23)

**B, guarded code workaround.** On ROCm PyTorch only (`torch.version.hip`), the Animals entry points default `MIOPEN_DEBUG_CONV_WINOGRAD=0` (`os.environ.setdefault`, so a user's own setting wins) before the first convolution, so the documented Animals command works in half precision. Jeff also asked for the MIOpen issue draft to be prepared (not posted without his approval) and set `moat-port` as the fork's GitHub default branch (done 2026-11-23).
## Validation 2026-11-23 (linux-gfx950, validator role, fleet job)

AMD Instinct MI355X (gfx950:sramecc+:xnack-, wave64), job GPU pin `HIP_VISIBLE_DEVICES=7`, every GPU run under `ulimit -c 0` and `timeout`. Fork `moat-port` at `00f208cdf0e7` (= `head_sha`), built in `projects/LivePortrait/src`. Verdict: **pass**.

### Environment (job-local; nothing in the image's shared paths)

- `$FLEET_VENV` (Python 3.11.17): `torch[device-gfx950]==2.16.0a0+rocm10.2.0a20261022`, `torchvision==0.30.0a0+rocm10.2.0a20261022`, `rocm[libraries,devel,device-gfx950]==10.2.0a20261022` from `https://nightly.repo.amd.com/rocm/whl-next/` (HIP 7.17.26422); then `requirements_rocm.txt` (resolved `onnxruntime-migraphx` 1.27.1, `onnx` 1.16.1, numpy 1.26.4) plus the gradio pins the porter recorded (`huggingface_hub<1`, `fastapi==0.115.2`, `pydantic==2.10.6`).
- MIGraphX runtime: AMDMIGraphX `f0239c9` built per the porter's recipe with `-DGPU_TARGETS=gfx950` (93 s at -j18). This host has no system protobuf headers, so protobuf v3.21.12 was built first into the same deps prefix (`cmake -S protobuf/cmake ... -Dprotobuf_BUILD_TESTS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON`, its `bin/` first on PATH for `protoc`). Run time: `LD_LIBRARY_PATH=<migraphx-install>/lib:<venv>/_rocm_sdk_core/lib:<venv>/_rocm_sdk_libraries/lib`, `ORT_MIGRAPHX_MODEL_CACHE_PATH=<job dir>`.
- FFmpeg: the host has none. `ffmpeg` = the binary shipped in the `imageio-ffmpeg` wheel (4.2.2) on PATH; `ffprobe` built from FFmpeg `n7.1` source (`./configure --disable-x86asm --disable-doc --disable-ffplay --disable-ffmpeg --enable-ffprobe`). Without `ffprobe` the inference scripts still run (audio detection logs an error and turns audio off) but the Gradio apps die at start (`FFExecutableNotFoundError: Executable 'ffprobe' not found` in gradio's `video_is_playable`); upstream's own install note asks for both.
- Weights: `snapshot_download('KwaiVGI/LivePortrait', ignore_patterns=['*.git*','README.md','docs/*'])` into the job dir, symlinked into `pretrained_weights/` for the runs and removed afterwards.
- ORT prints about 56 `device_discovery.cc ... Failed to open file "/sys/class/drm/cardN/device/vendor"` warnings per process on this container; harmless noise, providers load.

### X-Pose op

`cd src/utils/dependencies/XPose/models/UniPose/ops && ROCM_HOME=$(rocm-sdk path --root) PATH=$ROCM_HOME/bin:$PATH PYTORCH_ROCM_ARCH=gfx950 python setup.py build install`: rc 0, deprecation warnings only, `hipcc` from the venv SDK, `--offload-arch=gfx950`; `llvm-objdump --offloading` shows `hip-amdgcn-amd-amdhsa--gfx950`. Untracked hipify output (`src/hip/`, `*_hip.cpp/h`) is the only tree change.

`python test.py` (unmodified, default slow-mode gradcheck): **9/9 True**. Forward double True (max abs 8.67e-19, rel 2.35e-16), float True (max abs 4.66e-10, rel 1.13e-07); `check_gradient_numerical` True for D = 30, 32, 64, 71, 1025, 2048 and 3096. The 288 GB card fits the dense double Jacobians that ran out of memory on the 48 GB gfx1100, so the multi-block (>1024) backward path passes the test as written here.

### Humans mode (MIGraphX EP active; 0 provider-fallback messages in every log)

| run | rc | wall |
|---|---|---|
| `python inference.py` (s0/d0, fp16), first run, MIGraphX compile cold | 0 | 161 s |
| same, warm cache | 0 | 15.5 s |
| `-s s9.jpg -d d0.mp4` | 0 | 14.9 s |
| `-s s13.mp4 -d d0.mp4` (video source) | 0 | 19.1 s |
| `-s s9.jpg -d d12.jpg` (image driving) | 0 | 13.2 s |
| `-s s9.jpg -d d0.pkl` | 0 | 14.4 s |
| `-s s9.jpg -d talking.pkl` | 1 | `KeyError: 'c_d_eyes_lst'`, upstream data (porter saw the same) |
| `--no_flag_use_half_precision` | 0 | 64.7 s (cold FP32 MIOpen find) |
| `--flag_do_torch_compile` | 0 | 133 s; one autotune candidate rejected (`permute(sparse_coo) ... input.dim() = 5 is not equal to len(dims) = 4. Ignoring this choice`), as on gfx1100 |
| `python speed.py` | 0 | 151 s; no autotune error, no hipError. Appearance 0.68 ms, Motion 1.34 ms, Warping 4.26 ms, SPADE 3.42 ms, Stitching+Retargeting 0.17 ms (100-run means) |

`speed.py` passes on gfx950 where it aborted on gfx1100; `benchmark:speed` stays `owed` in surface.json because changing that record is not the validator's call; this run is the evidence for whoever rules it.

### FP16 vs FP32 vs CPU (Humans)

ONNX forced to the CPU EP for all three modes (identical crops); 4 sources (s0, s5, s7, s9) x `d0.mp4`; generator output captured for the first 8 frames per run (32 tensors of 3x512x512), x255; decoded output video 78 frames. "dark block" = 16x16 block mean < 8 in the candidate and > 40 in the reference.

| source | GPU FP32 vs CPU FP32, generator max / mean | GPU FP16 vs CPU FP32, generator max / mean / p99.9 | video GPU FP32 vs CPU mean / max | video GPU FP16 vs CPU mean / max |
|---|---|---|---|---|
| s0 | 0.004 / 0.0001 | 1.57 / 0.056 / 0.55 | 0.066 / 27 | 0.540 / 27 |
| s5 | 0.004 / 0.0001 | 2.56 / 0.070 / 0.75 | 0.444 / 22 | 0.514 / 20 |
| s7 | 0.023 / 0.0001 | 14.75 / 0.097 / 2.98 | 0.791 / 29 | 0.925 / 34 |
| s9 | 0.020 / 0.0002 | 9.83 / 0.108 / 1.70 | 0.484 / 27 | 0.678 / 31 |

No NaN/Inf and 0 dark blocks in any tensor or video. CPU FP32 wall 70-373 s per video vs 15-20 s on the GPU.

ONNX provider parity (26 bundled `.jpg` sources, 24 with faces; MIGraphX vs CPU EP, `get_providers()` confirmed): same face counts, boxes within 7.6e-5 px, scores within 6.9e-7, 106-point within 0.0088 px, 203-point within 0.067 px; 15.3 ms vs 109 ms per image steady (MIGraphX session build + 26 images 14.2 s with the cache populated).

### Animals mode

`python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` (57 frames), with forward hooks on all four networks reporting the first module whose inputs are finite and output is not:

| run | rc | wall | non-finite | vs FP32: generator max / mean (16 frames) | vs FP32: video mean / max / dark blocks |
|---|---|---|---|---|---|
| default FP16 | 0 | 58 s | none, no `invalid value encountered in cast` | 13.2 / 0.35 | 1.35 / 29 / 0 |
| `--no_flag_use_half_precision` | 0 | 65 s | none | -- | -- |
| FP16 + `MIOPEN_DEBUG_CONV_WINOGRAD=0` (README workaround) | 0 | 31 s | none | 13.4 / 0.44 | 1.38 / 23 / 0 |

**No black boxes on gfx950 with the default command.** `MIOPEN_LOG_LEVEL=5` over the FP16 run: MIOpen chose `ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC` (11), `ConvHipImplicitGemm3DGroupFwdXdlops` (11), `ConvWinoRageRxS<2-3>` (16), `GemmFwd1x1_0_1` (7), `GemmFwdRest` (5), `ConvDirectNaiveConvFwd` (3), `ConvHipImplicitGemmGroupFwdXdlops` (2). Winograd is used for some layers but not for the overflowing `G_middle_5.conv_1` shape, whose FP16 find-db record (`512-64-64-3x3-512-64-64-...-FP16`) lists only ConvHipConv, GemmFwdRest, ConvHipImplicitGemmGroupFwdXdlops and ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC (no FP16 Winograd records exist in the user find-db at all, so the reviewer's forced-solver experiment left nothing behind). The README text ("on some AMD GPUs (seen on a Radeon PRO W7800)") is accurate for this card too. CPU FP32 for Animals is not possible: the extension's CPU path is `AT_ERROR("Not implement on cpu")` upstream.

### Gradio

`app.py` and `app_animals.py` each serve `/` with HTTP 200 (18 s and 16 s after start) once `ffprobe` is on PATH. No request driven through the UI.

### Gates

- CUDA no-regression compile at `00f208c`: done in the review above (nvcc 12.8, torch 2.11.0+cu128, sm_80/sm_90, imports).
- `python3 utils/jargon.py --port LivePortrait`: clean. Documentation: ROCm install and op build documented beside the CUDA ones in both READMEs.
- Integrity: `git status --porcelain --untracked-files=no` empty; untracked files are hipify build output only.

### Still for a person (unchanged by this run)

Porter Question 1 (FP16 Animals workaround in code or docs; gfx950 needs none), the fork default branch (`moat-port`), `benchmark:speed` owed in surface.json (passes here), the draft MIOpen issue (add the gfx950 forced-solver rows from the review above), and Windows last.

### Addendum: Jeff's ruling B arrived during this job (linux-gfx950, 2026-11-23)

The ruling above (option B, guarded `MIOPEN_DEBUG_CONV_WINOGRAD=0` default in the Animals entry points) merged into `port/LivePortrait` while this job was validating. The review and the gfx950 validation describe `00f208c` (documentation only), as dispatched; this job did not port. Implementing B moves the head, so the change goes back through a porter, a delta review, and revalidation on each platform (a code delta in `inference_animals.py` / `app_animals.py`, not inert).

Evidence for B from this card: what the workaround costs where it is not needed. Warm caches, 3 alternating reps each of `python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` (FP16): default 15.5 / 15.9 / 16.4 s, with `MIOPEN_DEBUG_CONV_WINOGRAD=0` 15.6 / 15.5 / 15.3 s. No measurable cost end to end, though MIOpen picks `ConvWinoRageRxS<2-3>` for 16 conv configurations here by default; output vs FP32 is the same size either way (table above). For the porter: the FP16 `G_middle_5.conv_1` shape does not use Winograd on gfx950, so a gfx950 revalidation of B cannot show the fix working, only that it costs nothing; the wave32 gfx1100 run is the one that proves it.

## Porting 2026-11-23 (linux-gfx942, porter role, fleet job): Jeff's ruling B

New commit `874215c` on `moat-port` (on top of the reviewed and gfx950-validated `00f208c`; no amend, plain push), `advance-head` recorded. Code: `inference_animals.py` and `app_animals.py` import `torch` and, after their imports and before any module-level code (so before anything can run a convolution; none of the imported `src` modules runs one at import time), do `if torch.version.hip is not None: os.environ.setdefault("MIOPEN_DEBUG_CONV_WINOGRAD", "0")` with the comment "Avoids an FP16 overflow in MIOpen's Winograd convolution; remove once MIOpen fixes it." The `torch.version.hip is not None` spelling matches the provider helper in `human_landmark_runner.py`. CUDA and CPU torch (`torch.version.hip` is None) never touch the environment; Humans entry points (`inference.py`, `app.py`) unchanged. README (both languages): the black-box paragraph now says that with ROCm PyTorch the two Animals entry points default the variable to `0` and that a user's own value takes precedence, instead of telling users to set it. `jargon.py --port LivePortrait`: clean (branch and commit message).

Porter check on AMD Instinct MI300X (gfx942, `HIP_VISIBLE_DEVICES=1`), TheRock 10.2.0a20261022 torch in `$FLEET_VENV`, X-Pose op built with `PYTORCH_ROCM_ARCH=gfx942` (rc 0, deprecation warnings only), ONNX on the CPU EP (MIGraphX was still building): `MIOPEN_LOG_LEVEL=5 python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` rc 0; "FW Chosen Algorithm" lines: ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC 16, ConvHipImplicitGemm3DGroupFwdXdlops 14, ConvHipImplicitGemmGroupFwdXdlops 13, GemmFwd1x1_0_1 7, ConvDirectNaiveConvFwd 4, GemmFwdRest 1 -- no Winograd, no "invalid value encountered in cast". Same command with the user setting `MIOPEN_DEBUG_CONV_WINOGRAD=1`: `ConvWinoRageRxS<2-3>` chosen 19 times and `parse_output` warns "invalid value encountered in cast" once, so the user's value wins, and gfx942 appears to hit the overflow with Winograd allowed (measured in validation below).

## Review 2026-11-23 (linux-gfx942, reviewer role, fleet job): delta 00f208c...874215c

Reviewed the one-commit delta (`git diff 00f208c...874215c`, `reviewed_sha` was `00f208c`) with the pr-review skill, inline (12 lines; each check re-read against the code). Verdict: **no findings; review passed.**

Checked: the `setdefault` runs at module level right after the imports in both Animals entry points, before `main()` / the module-level Gradio setup, and no imported `src` module runs a convolution at import time, so MIOpen has not read the variable yet (runtime confirmation in the porter note above: no Winograd solver with the default, Winograd back with a user `=1`). Guard is `torch.version.hip is not None`, the same test the provider helper uses, so CUDA and CPU-only torch never touch the environment. The only other Animals-pipeline users (`src/gradio_pipeline.py`, `src/live_portrait_pipeline_animal.py`) are reached only through these two entry points; Humans entry points and `speed.py` untouched, as ruled. The variable is process-wide, which is the ruled trade-off (the gfx950 addendum measured no end-to-end cost). README paragraphs in both languages describe the default and the precedence of a user value, and no longer tell users to set it; the Chinese text says the same as the English. Commit: title 57 chars, `[ROCm]` earned (ROCm-only behaviour), "Authored with Claude.", Test Plan with literal command, no trailer, ASCII in code; `jargon.py --port LivePortrait` clean. Left to validation: whether a MIOpen find-db that already holds Winograd records for these shapes (from a run with Winograd allowed) is still overridden by the default, and the black-box comparison on this GPU.

## Validation 2026-11-23 (linux-gfx942, validator role, fleet job): head 874215c

AMD Instinct MI300X (gfx942:sramecc+:xnack-, wave64) in a CPX compute partition: 24 GiB, 38 CUs visible. Job GPU pin `HIP_VISIBLE_DEVICES=1`; every GPU run under `ulimit -c 0` and `timeout`. Fork `moat-port` at `874215c` (= `head_sha`, = `reviewed_sha`), built in `projects/LivePortrait/src`. Verdict: **pass**. **This platform demonstrates the fix**: without the change, the default Animals FP16 command overflows here (black boxes); with it, it does not.

### Environment (job-local; nothing in the image's shared paths)

- `$FLEET_VENV` (Python 3.11.17): `torch[device-gfx942]==2.16.0a0+rocm10.2.0a20261022`, `torchvision==0.30.0a0+rocm10.2.0a20261022`, `rocm[libraries,devel,device-gfx942]==10.2.0a20261022` from `https://nightly.repo.amd.com/rocm/whl-next/` (HIP 7.17.26422); then `requirements_rocm.txt` (onnxruntime-migraphx 1.27.1, onnx 1.16.1, numpy 1.26.4) and the gradio pins (`huggingface_hub<1` -> 0.36.2, `fastapi==0.115.2`, `pydantic==2.10.6`). The venv still sees the image's 10.1 device wheels for other gfx targets through its base-links `.pth`; the gfx942 core, libraries and device wheels are 10.2.
- MIGraphX `f0239c9` built per the gfx1100 recipe with `-DGPU_TARGETS=gfx942`; nlohmann/json v3.8.0, msgpack-c cpp-3.3.0, rocm-cmake 6a7c5b73 and protobuf v3.21.12 (no system protobuf headers here, as on gfx950) built first into a job-local prefix; MAX_JOBS=64. Run time `LD_LIBRARY_PATH=<migraphx-install>/lib:<venv>/_rocm_sdk_core/lib:<venv>/_rocm_sdk_libraries/lib`, `ORT_MIGRAPHX_MODEL_CACHE_PATH=<job dir>`.
- `ffmpeg` from the `imageio-ffmpeg` wheel, `ffprobe` built from FFmpeg `n7.1` (same configure line as gfx950). Weights: `snapshot_download('KwaiVGI/LivePortrait', ignore_patterns=['*.git*','README.md','docs/*'])` into the job dir, symlinked into `pretrained_weights/` for the runs and removed afterwards.
- MIOpen user db: job-local `MIOPEN_USER_DB_PATH` for the Animals and comparison runs (the container's shared `~/.config/miopen` holds other jobs' records), emptied before the first Animals run.
- Instrumentation (container-local scripts, not committed): a wrapper that runs an entry point with `runpy`, forward hooks on every loaded network reporting the first module whose inputs are finite and output is not, saves the first N `SPADEDecoder` outputs, logs each ORT session's providers, prints `os.environ['MIOPEN_DEBUG_CONV_WINOGRAD']` as seen inside the process when the wrapper is constructed, and sets no MIOpen variable itself; and a comparer (x255 generator tensors and decoded video; "dark block" = 16x16 block mean < 8 in the candidate and > 40 in the reference, as before).

### X-Pose op

`ROCM_HOME=$(rocm-sdk path --root) PATH=$ROCM_HOME/bin:$PATH PYTORCH_ROCM_ARCH=gfx942 python setup.py build install` in `ops/`: rc 0, deprecation warnings only, `llvm-objdump --offloading` shows `hip-amdgcn-amd-amdhsa--gfx942`. `python test.py` (unmodified): forward double True (max abs 8.67e-19, rel 2.35e-16), float True (4.66e-10, 1.13e-07), `check_gradient_numerical` True for D = 30, 32, 64, 71, 1025; D = 2048 runs out of memory in the test's slow-mode dense double Jacobians on the 24 GiB partition (as on the 48 GB gfx1100; passed on the 288 GB gfx950). `gradcheck(fast_mode=True)`: D = 30 and 2048 True; D = 1025 and 3096 fail only the reentrancy check ("analytical gradient matches numerical") and are True with `nondet_tol=1e-12`, exactly the gfx1100 pattern (atomicAdd ordering).

### Humans mode (MIGraphX EP active; 0 provider-fallback messages)

| run | rc | wall |
|---|---|---|
| `python inference.py` (s0/d0, fp16), MIGraphX compile cold | 0 | 204 s |
| same, warm | 0 | 22.1 s |
| `-s s9.jpg -d d0.mp4` | 0 | 22.0 s |
| `-s s13.mp4 -d d0.mp4` | 0 | 33.3 s |
| `-s s9.jpg -d d12.jpg` | 0 | 16.5 s |
| `-s s9.jpg -d d0.pkl` | 0 | 20.7 s |
| `--no_flag_use_half_precision` | 0 | 78.1 s (cold FP32 find) |
| `--flag_do_torch_compile` | 0 | 177 s; one inductor autotune candidate rejected ("Runtime error during autotuning ... Ignoring this choice"), as on the other platforms |

Humans mode is unchanged by the delta: with `MIOPEN_LOG_LEVEL=5` the default Humans run still chooses `ConvWinoRageRxS<2-3>` 19 times (the variable is not set in that process).

FP16 vs FP32 vs CPU (ONNX forced to the CPU EP in all three so the crops are identical; 4 sources x `d0.mp4`; generator: first 8 frames, 3x512x512, x255; video: 78 frames):

| source | GPU FP32 vs CPU FP32, generator max / mean | GPU FP16 vs CPU FP32, generator max / mean / p99.9 | video GPU FP32 vs CPU mean / max | video GPU FP16 vs CPU mean / max |
|---|---|---|---|---|
| s0 | 0.003 / 0.0001 | 1.39 / 0.064 / 0.58 | 0.353 / 27 | 0.530 / 27 |
| s5 | 0.003 / 0.0001 | 3.00 / 0.080 / 0.91 | 0.439 / 20 | 0.534 / 28 |
| s7 | 0.030 / 0.0001 | 14.87 / 0.100 / 2.83 | 0.794 / 27 | 0.929 / 34 |
| s9 | 0.021 / 0.0002 | 15.93 / 0.113 / 1.97 | 0.523 / 28 | 0.699 / 25 |

No NaN/Inf (78 of 78 generator calls finite in all 12 runs) and 0 dark blocks anywhere. Wall: GPU FP16 28-40 s, GPU FP32 36-87 s, CPU FP32 101-108 s per video.

ONNX provider parity (26 bundled `.jpg`, 24 with faces; MIGraphX vs CPU EP, sessions report `['MIGraphXExecutionProvider', 'CPUExecutionProvider']` vs `['CPUExecutionProvider']`): same face counts, boxes within 1.2e-4 px, scores within 6.6e-7, 106-point within 0.094 px, 203-point (crop) within 0.051 px; 20.8 ms vs 199 ms per image (median, steady).

### Animals mode: the change

`python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` (57 frames), MIOpen user db emptied before A0. "Previous code" is `git show 00f208c:inference_animals.py` saved as an untracked copy in the checkout (removed afterwards), run from the same tree.

| run | in-process value | Winograd chosen (`MIOPEN_LOG_LEVEL=5` "FW Chosen Algorithm") | non-finite generator outputs | first non-finite module | vs FP32: generator max / mean (16 frames) | vs FP32: video mean / max / dark blocks |
|---|---|---|---|---|---|---|
| A0 previous code (00f208c), FP16 default | unset | `ConvWinoRageRxS<2-3>` x19 | 40 of 57; "invalid value encountered in cast" | `spade_generator.G_middle_5.conv_1` (Conv2d, input absmax 38336) | 9.49 / 0.30 (finite part; 1572864 non-finite values) | **96.0 / 252 / 36301** (black boxes) |
| A1 head, FP16 default (db holds A0's Winograd records) | `'0'` | none | 0 of 57 | none | 9.69 / 0.28 | 1.33 / 27 / 0 |
| A2 head, `--no_flag_use_half_precision` (reference) | `'0'` | none | 0 | none | -- | -- |
| A3 head, FP16, user sets `MIOPEN_DEBUG_CONV_WINOGRAD=1` | `'1'` | `ConvWinoRageRxS<2-3>` x19 | 40 of 57 | `G_middle_5.conv_1` (input absmax 38304) | 9.94 / 0.33 (finite part) | 96.1 / 252 / 36301 |
| A4 head, FP16 default, empty db | `'0'` | none | 0 | none | 8.55 / 0.33 | 1.35 / 31 / 0 |

So: the default is really in effect in the Animals process (in-process value `'0'`, no Winograd solver chosen); a user value wins (A3 restores the previous behaviour exactly); a MIOpen find-db that already holds Winograd records for these shapes does not defeat it (A1); and the previous default overflowed on this GPU, with the same first layer, magnitude and dark-block count as the gfx1100 report (36307 there). gfx950 differs only because MIOpen does not pick Winograd for that shape there. Timing, warm, plain runs: default 22.2 / 22.2 s, with `MIOPEN_DEBUG_CONV_WINOGRAD=1` 22.4 / 22.1 s: no measurable cost.

Synthetic reproducer (the draft issue's code, at MIOpen defaults on gfx942): mag 16000 finite (err 1.41); 30000 (exact max 3360) 1048576 inf + 1048576 NaN; 40000 2097152 NaN; MIOpen chose `ConvWinoRageRxS<2-3>`. With `MIOPEN_DEBUG_CONV_WINOGRAD=0` (`ConvHipImplicitGemmGroupFwdXdlops`): all finite, err 0.48 / 0.97 / 0.99. For the draft MIOpen issue: on MI300X (gfx942) the overflowing solver is chosen by default, not only when forced, so the issue can say it is hit by default on RDNA3 (W7800) and CDNA3 (MI300X).

### Gradio

`app.py` HTTP 200 after 11 s; `app_animals.py` HTTP 200 after 14 s, in-process value `'0'`. One Animals request driven through `gradio_client` (`/gpu_wrapped_execute_video`, s39.jpg + wink.pkl, Pickle tab, multiplier 1.75, crop on, stitching off): ORT sessions on MIGraphX, no Winograd solver chosen, no "invalid value" warning, 0 non-finite generator outputs; video vs the CLI FP32 run mean 1.36/255, max 38, 0 dark blocks.

### Gates

- CUDA no-regression compile: not re-run (no nvcc on this host). The delta `00f208c..874215c` changes only `inference_animals.py`, `app_animals.py` and the two READMEs; no compiled source changed, so the nvcc 12.8 build recorded at `00f208c` in the gfx950 review still describes every compiled file. The new Python lines are inside `if torch.version.hip is not None`, which a CUDA torch never enters (code reading).
- `python3 utils/jargon.py --port LivePortrait`: clean. Docs: both READMEs describe the default.
- Integrity: `git status --porcelain --untracked-files=no` empty; untracked files are hipify build output only.

### Still for a person / other platforms

- `moatlib.py classify LivePortrait 00f208c 874215c`: `mixed`, not inert, so linux-gfx950 now reads `revalidate` and needs a real run (a host-side Python behaviour change; a binary-equivalence carry-forward would not see it). The wave32 gate needs a gfx1100 (or other RDNA) run at `874215c`; that run is also the second platform where the fix is visible. Windows stays last per the standing ruling.
- Unchanged: `benchmark:speed` owed in surface.json, and the draft MIOpen issue (now with gfx950 forced-solver rows and the gfx942 default-choice evidence above) awaiting Jeff's approval to post.

## Validation 2026-11-24 (linux-gfx1100, validator role, fleet job): head 874215c, wave32 gate

AMD Radeon Pro W7800 48GB (gfx1100, wave32), job GPU pin `HIP_VISIBLE_DEVICES=0`; every GPU run under `ulimit -c 0` and `timeout`. Fork `moat-port` at `874215c` (= `head_sha` = `reviewed_sha`), built in `projects/LivePortrait/src`. Verdict: **pass**. **The fix is visible on this card:** the previous default Animals FP16 command overflows here (black boxes); at the head the documented command, with no MIOpen variable set by the user, gives no non-finite value and no dark block, and MIOpen chooses no Winograd solver in that process.

### Environment (job-local; nothing in the image's shared paths)

- `$FLEET_VENV` (Python 3.11.17), `$FLEET_VENV/bin` first on PATH: `torch[device-gfx1100]==2.16.0a0+rocm10.2.0a20261022`, `torchvision==0.30.0a0+rocm10.2.0a20261022`, `rocm[libraries,devel,device-gfx1100]==10.2.0a20261022` from `https://nightly.repo.amd.com/rocm/whl-next/` (HIP 7.17.26422); then `requirements_rocm.txt` (onnxruntime-migraphx 1.27.1, onnx 1.16.1, numpy 1.26.4) and the gradio pins (`huggingface_hub<1`, `fastapi==0.115.2`, `pydantic==2.10.6`). pip warns about the image's 10.1 device wheels reached through the base-links `.pth`; harmless.
- MIGraphX `f0239c9` built per the recipe above with `-DGPU_TARGETS=gfx1100` (nlohmann/json v3.8.0, msgpack-c cpp-3.3.0, rocm-cmake 6a7c5b73 into a job prefix; system protobuf 3.21 and sqlite3 used), MAX_JOBS=16. Run time `LD_LIBRARY_PATH=<migraphx-install>/lib:<venv>/_rocm_sdk_core/lib:<venv>/_rocm_sdk_libraries/lib`, `ORT_MIGRAPHX_MODEL_CACHE_PATH=<job dir>`. System `ffmpeg`/`ffprobe` present on this host.
- Weights: `snapshot_download('KwaiVGI/LivePortrait', ignore_patterns=['*.git*','README.md','docs/*'])` into the job dir (48 s), symlinked into `pretrained_weights/` for the runs and removed afterwards.
- Instrumentation (container-local, not committed): the same kind of `runpy` wrapper as the gfx942 run (forward hooks on every network `load_model` builds, reporting the first module whose inputs are finite and output is not; counts generator calls with non-finite output; saves the first N `SPADEDecoder` outputs; logs ORT providers; prints `MIOPEN_DEBUG_CONV_WINOGRAD` as seen in the process after the entry point's imports ran; sets no MIOpen variable). A parser maps each MIOpen `Find Ended: <problem>` line to the following "FW Chosen Algorithm" line, so the solver for the overflowing layer's exact problem key is named, not inferred from counts. Comparer: x255 generator tensors and decoded video; "dark block" = 16x16 block mean < 8 in the candidate and > 40 in the reference.

### X-Pose op

`ROCM_HOME=$(rocm-sdk path --root) PATH=$ROCM_HOME/bin:$PATH PYTORCH_ROCM_ARCH=gfx1100 python setup.py build install` in `ops/`: rc 0, 162 warnings, all deprecations (`Tensor.data<T>()`, `type()`, `atomicAddNoRet`) plus 8 strict-aliasing and 2 unused-variable; venv `hipcc`, `--offload-arch=gfx1100`. `python test.py` (unmodified): forward double True (max abs 8.67e-19, rel 2.35e-16), float True (4.66e-10, 1.13e-07), `check_gradient_numerical` True for D = 30, 32, 64, 71, 1025; D = 2048 runs out of memory in slow-mode dense double Jacobians (tried 7.50 GiB with 37.5 GiB allocated of 45 GiB), as on the porter's gfx1100 run and the gfx942 partition. `gradcheck(fast_mode=True)`: D = 30 and 2048 True; D = 1025 and 3096 fail only "Backward is not reentrant" and are True with `nondet_tol=1e-12` (atomicAdd ordering), the same pattern as before.

### Humans mode (MIGraphX EP active; 0 "Failed to load library" messages)

| run | rc | wall |
|---|---|---|
| `python inference.py` (s0/d0, fp16), MIGraphX compile cold | 0 | 592 s |
| same, warm ORT cache, cold MIOpen db (instrumented: 3 ORT sessions on `MIGraphXExecutionProvider`, 78 of 78 generator outputs finite) | 0 | 110 s |
| `-s s9.jpg -d d0.mp4` | 0 | 21.1 s |
| `-s s13.mp4 -d d0.mp4` | 0 | 31.4 s |
| `-s s9.jpg -d d12.jpg` | 0 | 15.7 s |
| `-s s9.jpg -d d0.pkl` | 0 | 19.5 s |
| `-s s9.jpg -d talking.pkl` | 1 | `KeyError: 'c_d_eyes_lst'`, upstream data (every platform) |
| `--no_flag_use_half_precision` | 0 | 34.7 s |
| `--flag_do_torch_compile` | 0 | 550 s; one inductor autotune candidate ignored, as on the other platforms |

Humans mode is unchanged by the delta: the variable is unset in that process and MIOpen still chooses `ConvWinoFuryRxS<2-3>` (17) and `ConvBinWinogradRxSf2x3g1` (1) there, with no non-finite output.

FP16 vs FP32 vs CPU (ONNX forced to the CPU EP in all three so the crops are identical; 4 sources x `d0.mp4`; generator: first 8 frames, 3x512x512, x255; video 78 frames):

| source | GPU FP32 vs CPU FP32, generator max / mean | GPU FP16 vs CPU FP32, generator max / mean / p99.9 | video GPU FP32 vs CPU mean / max | video GPU FP16 vs CPU mean / max |
|---|---|---|---|---|
| s0 | <0.005 / <0.0005 | 1.80 / 0.058 / 0.73 | 0.062 / 22 | 0.577 / 31 |
| s5 | <0.005 / <0.0005 | 3.07 / 0.072 / 0.94 | 0.428 / 19 | 0.527 / 22 |
| s7 | 0.02 / <0.0005 | 18.33 / 0.094 / 3.34 | 0.803 / 34 | 0.927 / 39 |
| s9 | 0.03 / <0.0005 | 20.87 / 0.130 / 2.52 | 0.573 / 27 | 0.685 / 25 |

No NaN/Inf (78 of 78 generator calls finite in all 12 runs), 0 dark blocks anywhere. Wall per video: GPU FP16 27-31 s, GPU FP32 42-43 s, CPU FP32 523-542 s.

### Animals mode: the change

`python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` (57 frames). A runs: job-local `MIOPEN_USER_DB_PATH`, `MIOPEN_LOG_LEVEL=5`, the instrumentation wrapper, `MIOPEN_DEBUG_CONV_WINOGRAD` removed from the environment (`env -u`) unless stated. "Previous code" is `git show 00f208c:inference_animals.py` as an untracked copy in the checkout, removed afterwards. Reference A2 is head FP32. Overflowing layer's problem key: `512-64-64-3x3-512-64-64-1-1x1-1x1-1x1-0-NCHW-FP16-F`.

| run | in-process value | solver chosen for that key | problems with a Winograd solver chosen (of 55) | non-finite generator outputs | first non-finite module | vs FP32: generator max / mean (16 frames) | vs FP32: video mean / max / dark blocks |
|---|---|---|---|---|---|---|---|
| A0 previous code, FP16 default, empty db | unset | `ConvWinoFuryRxS<2-3>` | 18 | 40 of 57 (31457280 values); 1 "invalid value encountered in cast" | `spade_generator.G_middle_5.conv_1` (Conv2d, input absmax 38272, 2048 non-finite outputs) | 11.06 / 0.33 (finite part; 1572864 non-finite values) | **96.05 / 251 / 36315** (black boxes) |
| A1 head, FP16 default, db holding A0's Winograd records | `'0'` | `ConvHipImplicitGemmGroupFwdXdlops` | 0 | 0 of 57 | none | 11.84 / 0.33 | 1.35 / 27 / 0 |
| A2 head, `--no_flag_use_half_precision` (reference) | `'0'` | -- | 0 | 0 | none | -- | -- |
| A3 head, FP16, user sets `MIOPEN_DEBUG_CONV_WINOGRAD=1` | `'1'` | `ConvWinoFuryRxS<2-3>` | 18 | 40 of 57 (31457280 values); 1 cast warning | `G_middle_5.conv_1` (input absmax 38272, 2048 non-finite) | 11.06 / 0.33 (finite part) | 96.05 / 251 / 36315 |
| A4 head, FP16 default, empty db | `'0'` | `ConvHipImplicitGemmGroupFwdXdlops` | 0 | 0 of 57 | none | 11.84 / 0.33 | 1.35 / 30 / 0 |
| P0, P1 head, plain documented command: no wrapper, no MIOpen variable in the environment at all (checked), default user db | (not printed) | -- | -- | -- | -- | -- | 1.35 / 29 and 1.35 / 26 / **0** each; no cast warning |

So, on wave32: the default really is in effect in the Animals process (in-process value `'0'`, no Winograd solver chosen for any of the 55 problems); a value the user sets wins (A3 reproduces A0 bit for bit in every number above); a find-db that already holds Winograd records for these shapes does not defeat it (A1); and the plain documented command with nothing set gives clean output (P0/P1). With Winograd allowed, MIOpen on this card picks **`ConvWinoFuryRxS<2-3>`** for the overflowing layer (its find-db record ranks Fury 0.247 ms, `ConvBinWinogradRxSf2x3g1` 0.300, `ConvHipImplicitGemmGroupFwdXdlops` 0.351, `GemmFwdRest` 0.391, `ConvBinWinogradRxSf3x2` 0.486), the same solver the porter saw. The first bad layer, its input magnitude and the dark-block count match the porter's gfx1100 report (36307) and the gfx942 run (36301). Video metric noise floor: two head FP16 runs whose generator outputs agree to mean 0.010 / max 0.37 differ by mean 1.27 / max 29 after mp4 encoding, so the ~1.35/255 video difference vs FP32 is mostly encoder noise; the generator numbers are the precision measure.

Timing, warm, plain command, alternating: default 20.3 / 20.0 / 19.9 s; with the user setting `MIOPEN_DEBUG_CONV_WINOGRAD=1` (broken output) 19.6 / 19.7 / 19.2 s. The default costs about 0.5 s (2-3%) end to end on this card.

Synthetic reproducer (the issue's code at magnitudes 16000 / 30000 / 40000, empty job db): MIOpen default chose `ConvBinWinogradRxSf3x2` for the synthetic problem here (different from the real layer, whose input is not the synthetic one but has the same shape: the find ranking depends on timing); 16000 and 30000 finite (err 0.76 / 1.42), 40000 gives 273861 inf + 1758267 NaN. With `MIOPEN_DEBUG_CONV_WINOGRAD=0` (`GemmFwdRest`): all finite, err 0.48 / 0.97 / 0.99. Issue already filed (ROCm/rocm-libraries#16595).

### Gradio

`app.py` HTTP 200 after 12 s. `app_animals.py` HTTP 200 after 28 s, in-process value `'0'`. One Animals request through `gradio_client` (`/gpu_wrapped_execute_video`, s39.jpg + wink.pkl, Pickle tab, multiplier 1.75, crop on, stitching off): 3 ORT sessions on MIGraphX, no Winograd solver chosen (0 of 55 problems), no cast warning, no non-finite module reported by the hooks; video vs the CLI FP32 run mean 1.35/255, max 30, 0 dark blocks.

### Gates

- CUDA no-regression compile: not re-run (no nvcc on this host). The delta `00f208c..874215c` changes no compiled file; the nvcc 12.8 build at `00f208c` (gfx950 review) still covers every compiled source.
- `python3 utils/jargon.py --port LivePortrait`: clean. Docs: both READMEs describe the default (readme.md line 142).
- Integrity: `git status --porcelain --untracked-files=no` empty at `874215c`; untracked files are hipify build output only (weight symlinks removed).
- `benchmark:speed` stays `owed` in surface.json (not re-run here; the validator does not rule it).

## Validation 2026-11-25 (windows-gfx1151, validator role): head 874215c, windows gate

AMD Radeon 8060S (gfx1151, RDNA3.5, wave32, 40 CUs, shared system memory), Windows 11 laptop, MSVC 14.44 BuildTools. Fork `moat-port` at `874215c` (= `head_sha` = `reviewed_sha`), built in `projects/LivePortrait/src`. Verdict: **pass**. **The fix is visible on this card:** the previous default Animals FP16 command overflows here (black boxes); at the head the documented command, with no MIOpen variable set by the user, gives no non-finite value and no dark block, and MIOpen chooses no Winograd solver in that process. One GPU process at a time, every run under `timeout`, no hang and no wedge; the host did not crash.

### Environment (everything under `agent_space/lp-win`, nothing on C:)

- Python 3.12 (python.org, no spaces in path), fresh venv. Same torch build as the Linux validations, which the nightly index also publishes for Windows: `pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1151]==2.16.0a0+rocm10.2.0a20261022" "torchvision==0.30.0a0+rocm10.2.0a20261022" "rocm[libraries,devel,device-gfx1151]==10.2.0a20261022"` (HIP 7.17.26422, AMD clang 24.0.0git; `python -m rocm_sdk test`: 27 tests OK, 1 skipped). torch sees `AMD Radeon(TM) 8060S Graphics`; a fp16 matmul and fp16 Conv2d were finite before anything else ran. Every process prints a MIOpen "LGBM metadata load failed ... picker will abstain" warning (the wheel lacks `lgbm_model_meta.json`); harmless.
- Dependencies: `requirements_rocm.txt` (onnxruntime 1.27.0 on win32, onnx 1.16.1, numpy 1.26.4, opencv 4.10.0.84) plus the gradio pins the Linux runs needed (`huggingface_hub<1`, `fastapi==0.115.2`, `pydantic==2.10.6`, `no_proxy=127.0.0.1,localhost`).
- ONNX Runtime has no GPU provider on Windows (the helper falls back as documented): every run logs `['CPUExecutionProvider']` for all 3 sessions. So face detection and landmarks are on CPU here; the portrait networks (appearance extractor, motion extractor, warping, SPADE generator, stitching) run on the GPU.
- ffmpeg/ffprobe 9.1 (Gyan full build via `winget install Gyan.FFmpeg --location <dir>`; the README's Windows link points to unvetted binaries on a third-party Hugging Face repo, which this job did not download). Weights: `snapshot_download('KwaiVGI/LivePortrait', ...)` (2.0 GB), copied into `pretrained_weights/` and removed afterwards.
- Instrumentation (host-local, not committed): the same kind of wrapper as the Linux runs (global forward hooks; per run: count of `SPADEDecoder` outputs that are non-finite, first Conv2d whose inputs are finite and output is not, in-process value of `MIOPEN_DEBUG_CONV_WINOGRAD`, ORT providers; saves the first N generator outputs; sets no MIOpen variable), `MIOPEN_LOG_LEVEL=5` for "FW Chosen Algorithm", and comparers for generator tensors (x255) and decoded video ("dark block" = 16x16 block mean < 8 in the candidate and > 40 in the reference). Job-local `MIOPEN_USER_DB_PATH`.

### Does the README's Windows route work as written?

Mostly, with two findings (neither is a ROCm defect, neither changes the port):
1. `pip install -r requirements_rocm.txt` fails on Windows with Python 3.12: `requirements_base.txt` pins `lmdb==1.4.1`, which has no cp312 Windows wheel; the sdist build needs `patch-ng` and then fails with "Applying patch failed". The README says Python 3.11 or newer, so 3.12 is within it. `lmdb` is not imported anywhere in the source (`grep -rn lmdb --include=*.py` finds nothing). Worked around here by installing everything else plus `lmdb 1.7.5` (wheel); nothing changed in the fork. Proposed change if a person wants it: loosen the pin to `lmdb>=1.4.1` (CUDA users on Windows with 3.12 hit the same failure, so it is upstream drift, not ROCm).
2. "install the ROCm PyTorch wheels for your GPU as described in the ROCm documentation" names no index; this job used the same nightly index and version as the Linux validations (needed to compare line by line). A user reading the sentence cold does not learn that gfx1151 needs the `[device-gfx1151]` extra.
Also: behind a corporate TLS proxy `huggingface_hub` needed `pip-system-certs`.

### X-Pose op (Animals mode, `ops/`)

`MAX_JOBS=4 python setup.py build install` with `DISTUTILS_USE_SDK=1`, `CC=CXX=clang-cl`, `ROCM_HOME` = venv `_rocm_sdk_devel`, `PYTORCH_ROCM_ARCH=gfx1151`, MSVC `link.exe` first on PATH: rc 0 in 22 s, 176 warnings (deprecations), `MultiScaleDeformableAttention.cp312-win_amd64.pyd` carrying a `hip-amdgcn-amd-amdhsa--gfx1151` offload bundle. The README's `python setup.py build install` works unchanged on Windows.

`ops/test.py`, reduced (its own functions called from a driver): forward double True (max abs 8.67e-19, rel 2.35e-16) and float True (4.66e-10, 1.13e-07), identical to gfx942/gfx1100; `check_gradient_numerical` True for D = 30, 32, 64, 71 (peak GPU memory 0.06 GiB) and D = 1025 (peak 13.2 GiB, 11 s). `gradcheck(fast_mode=True)`: D = 1025 and 3096 fail only the reentrancy check ("Backward is not reentrant") and are True with `nondet_tol=1e-12`; D = 2048 True both ways: the same pattern as every Linux platform (atomicAdd ordering). **Reduced:** slow-mode gradcheck for D = 2048 and 3096 was not run: its dense double Jacobians are 7.5 GiB each (37.5 GiB in use) on the Linux hosts, which is the tens-of-GiB allocation this laptop must not run (shared system memory); it also ran out of memory on the 24-48 GB Linux cards. The fast-mode checks cover the same shapes.

### Humans mode (`inference.py`, README commands, MIOpen variable unset in the process)

| run | rc | wall |
|---|---|---|
| `python inference.py` (s0/d0, fp16), cold MIOpen db | 0 | 203 s |
| `-s s9.jpg -d d0.mp4`, cold | 0 | 227 s |
| same, warm db | 0 | 59 s / 48 s |
| `-s s13.mp4 -d d0.mp4` | 0 | 74 s |
| `-s s9.jpg -d d12.jpg` | 0 | 27 s |
| `-s s9.jpg -d d0.pkl` | 0 | 49 s |
| `-s s9.jpg -d talking.pkl` | 1 | `KeyError: 'c_d_eyes_lst'`, upstream data (every platform) |
| `--no_flag_use_half_precision` (cold FP32 find) | 0 | 201 s |
| `--flag_force_cpu --no_flag_use_half_precision` (torch on CPU, ONNX CPU) | 0 | 184 s |
| `--flag_do_torch_compile` | 0 | 55 s: inductor logs `ModuleNotFoundError: No module named 'triton'` (no Triton in the Windows venv) and the run falls back to eager; output finite. The option has no effect on this platform; the Linux runs compile (177-550 s). Not a port change. |

Humans mode is unchanged by the delta: the variable is unset in those processes and MIOpen picks `ConvWinoFuryRxS<2-3>` x18 and `ConvBinWinogradRxSf2x3g1` x1 (Winograd allowed), with no non-finite output. 78 of 78 generator calls finite in every Humans run.

FP16 vs FP32 vs CPU, source s9, `d0.mp4` (generator: first 8 frames, 3x512x512, x255; video 78 frames): GPU FP32 vs CPU FP32 generator max 0.125 / mean 0.0002; GPU FP16 vs CPU FP32 generator max 20.7 / mean 0.128 (Linux s9: max 15.9-20.9, mean 0.11-0.13); video GPU FP32 vs CPU mean 0.471 / p99 4 / max 28, GPU FP16 vs CPU mean 0.725 / p99 5 / max 22, GPU FP16 vs FP32 mean 0.720 / max 26; 0 dark blocks in all three. Only one source was compared here (the Linux runs used four); the other sources were not run to keep GPU time on the laptop down.

### Animals mode: the change

`python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` (57 frames), wrapper + `MIOPEN_LOG_LEVEL=5`, `MIOPEN_DEBUG_CONV_WINOGRAD` removed from the environment unless stated. "Previous code" is `git show 00f208c:inference_animals.py` as an untracked copy (removed afterwards). Reference A2 is head FP32. A0, A1, A3 share one fresh MIOpen db; A4 and A2 another.

| run | in-process value | Winograd solvers chosen (of 55 problems) | non-finite generator outputs | first non-finite module | vs FP32: generator max / mean (16 frames) | vs FP32: video mean / max / dark blocks | wall |
|---|---|---|---|---|---|---|---|
| A0 previous code, FP16 default, empty db | unset | `ConvWinoFuryRxS<2-3>` x18, `ConvBinWinogradRxSf2x3g1` x1, `ConvBinWinogradRxSf3x2` x1 | 40 of 57 (31457280 values); 1 "invalid value encountered in cast" | `spade_generator.G_middle_5.conv_1` (Conv2d, input absmax 38336, 2048 non-finite outputs) | 9.1 / 0.29 (finite part; 1572864 non-finite) | **96.05 / 252 / 36333** (black boxes) | 238 s |
| A1 head, FP16 default, db holding A0's Winograd records | `'0'` | none | 0 of 57 | none | 10.4 / 0.34 | 1.35 / 29 / 0 | 38 s |
| A2 head, `--no_flag_use_half_precision` (reference) | `'0'` | none | 0 | none | -- | -- | 92 s |
| A3 head, FP16, user sets `MIOPEN_DEBUG_CONV_WINOGRAD=1` | `'1'` | `ConvWinoFuryRxS<2-3>` x18, `ConvBinWinogradRxSf3x2` x3 | 40 of 57 (31457280 values); 1 cast warning | `G_middle_5.conv_1` (input absmax 38336, 2048 non-finite) | 9.0 / 0.29 (finite part) | 96.05 / 252 / 36333 | 36 s |
| A4 head, FP16 default, empty db | `'0'` | none | 0 | none | 11.3 / 0.38 | 1.37 / 43 / 0 | 215 s |
| P0, P1 head, plain documented command: no wrapper, no MIOpen variable in the environment (checked), db with A4's records | (not printed) | -- | -- | -- | -- | 1.35 / 26 and 1.37 / 30 / **0** each; no cast warning | 34 s, 34 s |

So, on this card: the default really is in effect in the Animals process (in-process value `'0'`, no Winograd solver for any of the 55 problems); a value the user sets wins (A3 reproduces A0: same 36333 dark blocks, same first layer and magnitude); a db holding Winograd records does not defeat it (A1); and the plain documented command gives clean output (P0/P1). The first bad layer, its input magnitude (38336) and the dark-block count match the porter's gfx1100 report (36307), the gfx942 run (36301) and the gfx1100 validator (36315). With Winograd allowed MIOpen picks the Fury solver for this layer on gfx1151 as on gfx1100, so gfx1151 is another platform where the fix is visible. Wall times: default 38 s vs `=1` 36 s in single, non-alternated runs (not a cost measurement).

### Gradio (`app.py`, `app_animals.py`)

`app.py` HTTP 200 after ~6 s; `app_animals.py` HTTP 200 after ~8 s (after the gradio pins, which are upstream drift). One Animals request through `gradio_client` (`/gpu_wrapped_execute_video`, s39.jpg + wink.pkl, Pickle tab, multiplier 1.75, crop on, stitching off): returned the three outputs, no Winograd solver chosen, no cast warning; video vs the CLI FP32 run mean 1.37/255, max 27, 0 dark blocks. Servers stopped by `timeout` and `kill`; no leftover process.

### Not run

- `speed.py` (aborts under inductor on Linux; no Triton here). `benchmark:speed` stays `owed` in surface.json.
- Slow-mode gradcheck at D = 2048 and 3096 (memory; see above). Humans comparisons for sources s0, s5, s7 (time).
- CUDA no-regression compile: not re-run on this host. The delta `00f208c..874215c` changes no compiled file; the nvcc 12.8 build at `00f208c` (gfx950 review) still covers every compiled source.

### Gates

- `python utils/jargon.py --port LivePortrait`: clean. Docs: both READMEs describe the ROCm build and the default (readme.md lines 131-142, 203).
- Integrity: `git status --porcelain --untracked-files=no` empty at `874215c`; untracked files are hipify build output only (`src/hip/` and `*_hip.*` generated by the extension build).
- Nothing pushed to the fork.

### Lesson for cuda-to-rocm: no ONNX Runtime GPU provider and no Triton on Windows ROCm, so those paths degrade silently

For `windows.md`. On Windows ROCm PyTorch: (1) PyPI `onnxruntime` has only the CPU provider and `onnxruntime-migraphx` is Linux-only, so a project that selects a provider by `torch.version.hip` must fall back to CPU there and say so; check `session.get_providers()`. (2) The nightly Windows torch wheel carries no Triton, so `torch.compile` with the inductor backend logs `No module named 'triton'` and falls back to eager (rc 0, correct output, no speedup); a clean exit does not mean compile worked. (3) A pinned old `lmdb` (or any sdist-only pin) has no cp312 Windows wheel and its sdist needs a patch tool; check pins against the Windows Python before blaming ROCm. (LivePortrait)

## Validation 2026-12-23 (linux-gfx950, validator role, fleet job): head 874215c

AMD Instinct MI355X (gfx950:sramecc+:xnack-, wave64), job GPU pin `HIP_VISIBLE_DEVICES=2`; every GPU run under `ulimit -c 0` and `timeout`. Fork `moat-port` at `874215c` (= `head_sha` = `reviewed_sha`), built in `projects/LivePortrait/src`. Verdict: **pass**, with one failure in an optional flag that the delta does not touch (`--flag_do_torch_compile` on a second run; section below).

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process.** This host's amdgpu driver has a KFD SVM copy race that can leave part of a pageable device-to-host copy unwritten (plan `rocm-mi300x-host-copy-partial-write.md`); the variable sends every copy through the runtime's staging buffer. No run here was made without it.

### Why this was a full run and not a carry-forward

`moatlib.py classify LivePortrait 00f208c 874215c`: `mixed`, not arch-independent, not inert (`app_animals.py`, `inference_animals.py`: token count differs). Reading the delta: both Animals entry points now default `MIOPEN_DEBUG_CONV_WINOGRAD=0`, and the run at `00f208c` had MIOpen choosing `ConvWinoRageRxS<2-3>` for 16 convolutions in Animals mode here, so the delta changes which kernels run on this platform. That is not behavior-preserving, so `binary-equiv --host-checked` does not apply.

### Environment (job-local; nothing in the image's shared paths)

- Same pins as the `00f208c` run: `$FLEET_VENV` (Python 3.11.18), `torch[device-gfx950]==2.16.0a0+rocm10.2.0a20261022`, `torchvision==0.30.0a0+rocm10.2.0a20261022`, `rocm[libraries,devel,device-gfx950]==10.2.0a20261022` (HIP 7.17.26422), `requirements_rocm.txt` (onnxruntime-migraphx 1.27.1, onnx 1.16.1, numpy 1.26.4), gradio pins `huggingface_hub<1` (0.36.2), `fastapi==0.115.2`, `pydantic==2.10.6`.
- `torch.cuda.device_count()` first read 0 (the base image's `amdsmi` 10.2.0 reached through the base links); fixed with a `.pth` putting the venv SDK's `share/amd_smi` first, as the moat-porting skill says.
- MIGraphX `f0239c9`, protobuf v3.21.12, nlohmann/json v3.8.0, msgpack-c cpp-3.3.0, rocm-cmake 6a7c5b73 and `ffprobe` from FFmpeg n7.1, built per the earlier recipes with `-DGPU_TARGETS=gfx950` into a job prefix; `ffmpeg` from the `imageio-ffmpeg` wheel. The dependencies need `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` with the venv's CMake.
- Job-local `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR` and `ORT_MIGRAPHX_MODEL_CACHE_PATH`. Weights by `snapshot_download` as before, symlinked for the runs and removed afterwards.
- Several runs shared the one pinned GPU to save time; wall times marked "shared" are not comparable with earlier tables. Cold solver-selection runs A0 and A4, `h_warm` and `speed.py` had the GPU to themselves.

### X-Pose op

`PYTORCH_ROCM_ARCH=gfx950 python setup.py build install` in `ops/` with `ROCM_HOME` at the venv SDK: rc 0, 160 warnings, venv `hipcc`; `llvm-objdump --offloading` shows `hip-amdgcn-amd-amdhsa--gfx950`. `python test.py` (unmodified): **9/9 True** (forward double max abs 8.67e-19, float 4.66e-10; `check_gradient_numerical` True for D = 30, 32, 64, 71, 1025, 2048, 3096).

### Humans mode (MIGraphX EP active; 0 "Failed to load library" messages)

| run | rc | wall |
|---|---|---|
| `python inference.py` (s0/d0, fp16), MIGraphX compile cold | 0 | 168 s (CPU reference runs alongside) |
| same, warm, GPU to itself | 0 | 14.3 s |
| `-s s9.jpg -d d0.mp4` | 0 | 26.2 s (shared) |
| `-s s13.mp4 -d d0.mp4` | 0 | 26.2 s (shared) |
| `-s s9.jpg -d d12.jpg` | 0 | 16.4 s (shared) |
| `-s s9.jpg -d d0.pkl` | 0 | 24.7 s (shared) |
| `-s s9.jpg -d talking.pkl` | 1 | `KeyError: 'c_d_eyes_lst'`, upstream data (every platform) |
| `--no_flag_use_half_precision` | 0 | 73.8 s (shared, cold find) |
| `--flag_do_torch_compile`, cold inductor cache, GPU to itself | 0 | 131 s; output vs eager fp16: video mean 0.563 / max 25 / 0 dark blocks |
| `--flag_do_torch_compile`, warm inductor cache | **1** | `hipErrorStreamCaptureInvalidated`, see below |
| `python speed.py` | 0 | 181 s; one autotune candidate ignored (the known `permute(sparse_coo)`). Appearance 0.60 ms, Motion 1.15 ms, Warping 4.23 ms, SPADE 3.43 ms, Stitching+Retargeting 0.15 ms |

Humans mode does not get the new default: the variable is unset in that process and MIOpen still chooses `ConvWinoRageRxS<2-3>` (12 of 45 convolutions); 78 of 78 generator outputs finite.

FP16 vs FP32 vs CPU (ONNX forced to the CPU EP in all three; 4 sources x `d0.mp4`; generator: first 8 frames, 3x512x512, x255; video 78 frames):

| source (MI355X) | GPU FP32 vs CPU FP32, generator max / mean | GPU FP16 vs CPU FP32, generator max / mean / p99.9 | video GPU FP32 vs CPU mean / max | video GPU FP16 vs CPU mean / max |
|---|---|---|---|---|
| s0 | 0.003 / 0.0001 | 1.59 / 0.070 / 0.66 | 0.065 / 27 | 0.567 / 26 |
| s5 | 0.004 / 0.0001 | 2.70 / 0.065 / 0.83 | 0.432 / 21 | 0.534 / 26 |
| s7 | 0.014 / 0.0001 | 15.50 / 0.094 / 2.89 | 0.778 / 31 | 0.923 / 34 |
| s9 | 0.018 / 0.0002 | 19.79 / 0.124 / 2.17 | 0.621 / 22 | 0.706 / 27 |

No NaN/Inf (78 of 78 generator calls finite in all 12 runs), 0 dark blocks. Same size as the `00f208c` run.

ONNX provider parity (26 bundled `.jpg`, 24 with faces; MIGraphX vs CPU EP): same face counts, boxes within 1.2e-4 px, scores within 8.3e-7, 106-point within 0.033 px. The 203-point landmarks differ by up to 1.02 px in full-image coordinates when each provider is fed its own 106-point result, all from one image (`s38.jpg`; the next largest is 0.044 px). It is not the provider: on identical input the two providers agree within 0.0003 px on every image, and the CPU model alone moves 1.02 px on `s38.jpg` when given MIGraphX's 106 points (0.033 px away).

### Animals mode: the change

`python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching` (57 frames), with a `runpy` wrapper (forward hooks reporting the first module with finite inputs and non-finite output, in-process variable value, ORT providers; sets no MIOpen variable) and `MIOPEN_LOG_LEVEL=5`. "Previous code" is `git show 00f208c:inference_animals.py` as an untracked copy, removed afterwards. Critical layer key: `512-64-64-3x3-512-64-64-1-1x1-1x1-1x1-0-NCHW-FP16-F`.

| run (MI355X) | in-process value | solver for that key | Winograd choices (of 55) | non-finite generator outputs | vs FP32: generator max / mean (16 frames) | vs FP32: video mean / max / dark blocks |
|---|---|---|---|---|---|---|
| A0 previous code, FP16, empty db | unset | `ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC` | 14 | 0 of 57 | 10.73 / 0.29 | 1.34 / 38 / 0 |
| A1 head, FP16, db from A0 | `'0'` | same | 0 | 0 | 12.48 / 0.40 | 1.37 / 27 / 0 |
| A2 head, `--no_flag_use_half_precision` (reference) | `'0'` | -- | 0 | 0 | -- | -- |
| A3 head, FP16, user sets `MIOPEN_DEBUG_CONV_WINOGRAD=1` | `'1'` | same | 16 | 0 | 15.03 / 0.34 | 1.35 / 26 / 0 |
| A4 head, FP16, empty db | `'0'` | same | 0 | 0 | 10.69 / 0.29 | 1.34 / 29 / 0 |
| P0 head, plain documented command, no wrapper | -- | -- | -- | no cast warning | -- | 1.35 / 28 / 0 |
| F0 previous code, FP16, GPU shared with one process | unset | **`ConvWinoRageRxS<2-3>`** | -- | **40 of 57** (31457280 values), 1 cast warning; first `spade_generator.G_middle_5.conv_1`, input absmax 38304, 2048 non-finite | 1572864 non-finite values | **96.05 / 253 / 36310** (black boxes) |
| F1 head, FP16, alongside F0 | `'0'` | `ConvAsmImplicitGemmGTC...` | 0 | 0 | 10.61 / 0.30 | 1.34 / 30 / 0 |

**Correction to the 2026-11-23 gfx950 sections: this card does need the fix.** They say the default command never overflows on gfx950, that no FP16 Winograd find-db record exists for this shape, and that a gfx950 run could not show the fix working. MIOpen here times `ConvWinoRageRxS<2-3>` for this key in every process and picks the fastest solver of that moment; alone on the GPU, Winograd loses by only 6-16% (0.068-0.074 ms vs 0.063-0.065 ms). Repeats with an unedited copy of A0's db:

| code | GPU use | runs | Winograd picked for the key = black boxes |
|---|---|---|---|
| previous (`00f208c`) | alone (A0 + 4 repeats) | 5 | 0 |
| previous (`00f208c`) | shared (F0; then 4 at a time, twice) | 9 | 2 (F0 and one repeat) |
| head (`874215c`) | alone or shared (A1, A4, F1, 4 at a time) | 7 | 0; Winograd is never timed |

So at `00f208c` the documented command could produce black boxes on an MI355X depending on timing noise, and at the head it cannot. (F0's db had its Winograd record edited to rank first, but MIOpen re-measured and overwrote it, so the edit had no effect; the repeats used no edit.) The README's "on some AMD GPUs (seen on a Radeon PRO W7800)" remains true.

### `--flag_do_torch_compile` fails when the inductor cache is warm (not the delta; new observation)

The first run with an empty `TORCHINDUCTOR_CACHE_DIR` passes; every later run that finds the cache populated fails at the first animated frame with `MIOpen Error: ... hipoc_kernel.cpp:125: Failed to launch kernel: operation failed due to a previous error during capture`, then `torch.AcceleratorError ... hipErrorStreamCaptureInvalidated`.

| `python inference.py --flag_do_torch_compile` at `874215c` (MI355X) | inductor cache | GPU use | passed |
|---|---|---|---|
| torch 2.16.0a0+rocm10.2.0a20261022 | empty | alone 1, three at a time 3 | 4 of 4 |
| same | populated by an earlier run | alone 2, shared 9 | **0 of 11** |
| released torch 2.16.0+rocm10.2 (ROCm 10.2.0, HIP 7.17.26434; ONNX on the CPU EP) | empty, then its own warm cache | alone | first run passes, second fails with the same error |

The first failure seen here was an ordinary run whose cache `/tmp/torchinductor_<user>` had just been filled by `speed.py`. A newer ROCm (10.3, 10.4) was not tried.

- Cause as far as traced (`AMD_LOG_LEVEL=3`): while PyTorch records the HIP graph (`cudagraphs`, part of `mode='max-autotune'`), an extern convolution goes through MIOpen, two `hipStreamQuery` calls on streams other than the capturing one return `hipErrorStreamCaptureUnsupported`, and the capture is invalidated; `hipStreamEndCapture` then returns `hipErrorStreamCaptureInvalidated`. `libMIOpen` and `librocblas` both import `hipStreamQuery`; which of them makes the call was not determined, nor why a cold cache avoids it.
- Not the port: `inference.py`, `live_portrait_wrapper.py` and everything else on this path are byte-identical between `00f208c` and `874215c`, and the port changes only the ONNX provider there. Earlier validations on every platform recorded a single run each, so a warm rerun was never tried; whether other GPUs fail is unknown.
- A small standalone model (convolutions, instance norm, upsample; `max-autotune` with 64 and 256 channels and `reduce-overhead`) passes both cold and warm, so there is no reduced reproducer yet.
- The flag is optional and off by default. Workaround verified here: an empty `TORCHINDUCTOR_CACHE_DIR`.

### Gradio

`app.py` HTTP 200 after 9 s; `app_animals.py` HTTP 200 after 14 s, in-process value `'0'`. One Animals request through `gradio_client` (`/gpu_wrapped_execute_video`, s39.jpg + wink.pkl, Pickle tab, multiplier 1.75): no Winograd solver among 55 choices, no cast warning, 57 of 57 generator outputs finite; video vs the CLI FP32 run mean 1.39 / max 29 / 0 dark blocks.

### Gates

- CUDA no-regression compile: not re-run (no CUDA toolkit on this host now). `00f208c..874215c` changes no compiled file, so the nvcc 12.8 build recorded at `00f208c` still covers every compiled source; the new Python lines are inside `if torch.version.hip is not None`.
- `python3 utils/jargon.py --port LivePortrait`: clean. Docs: both READMEs describe the default.
- Integrity: `git status --porcelain --untracked-files=no` empty at `874215c`; untracked files are hipify build output only. Nothing was pushed to the fork.
- `benchmark:speed` stays `owed` in surface.json (it passes here again; ruling it is not the validator's call).

## Lesson for cuda-to-rocm: a solver that loses the timing race on one GPU can still win on the next run

For `faults-numerics.md`, beside the MIOpen FP16 Winograd entry. "This GPU does not hit the bug because MIOpen picks another solver" is not a property of the GPU: MIOpen times the candidates in each process and takes the fastest, so when the faulty solver is within some 15% of the winner a busy GPU flips the choice. On an MI355X the overflowing `ConvWinoRageRxS<2-3>` lost all 5 runs that had the GPU to themselves and won 2 of 9 that shared it, with the same black boxes as on the cards that always pick it. Read the losing solver's time in the `MIOPEN_LOG_LEVEL=5` output ("EvaluateInvokers") before calling a GPU unaffected, and repeat the run with other processes on the GPU. (LivePortrait)

## Lesson for cuda-to-rocm: run a torch.compile path twice, the second time from a warm cache

For the validation methods. A `torch.compile(mode='max-autotune')` path that passed from an empty `TORCHINDUCTOR_CACHE_DIR` failed on every later run with `hipErrorStreamCaptureInvalidated`: the cached code takes a different route through graph capture. One cold run is what validators record and is the case a user meets only once. Set `TORCHINDUCTOR_CACHE_DIR` to a private directory, run twice, and record both; the default `/tmp/torchinductor_<user>` is shared between jobs, so whether a run is warm otherwise depends on what ran before it. (LivePortrait)
