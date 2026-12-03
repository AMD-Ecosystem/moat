# MONAI notes

## Intake screen (2026-11-05, gap-matrix seed)

Source: third-party "AMD AI Software Gap Matrix" seed (verdict: partial, AMD fork).

### Licence
- `python3 utils/licenses.py check Project-MONAI/MONAI` -> Apache-2.0, tier 1 (cleared to contribute).

### Existing AMD support (decisive)
- AMD maintains MONAI on ROCm: org fork https://github.com/AMD-Ecosystem/MONAI (forked from Project-MONAI/MONAI, default branch `amd-develop`, tip f9f65c9 dated 2026-09-28, repo pushed 2026-11-05). AMD-official and actively maintained.
- Shipped as `amd-monai` on AMD's PyPI index as part of ROCm-LS (ROCm Toolkit for Life Sciences): https://rocm.docs.amd.com/projects/monai/en/latest/index.html and https://rocm.blogs.amd.com/artificial-intelligence/monai-rocm/README.html. Supported: MI300X / MI325X / MI355X, ROCm 7.0.2 / 7.2.0, Ubuntu 24.04. Labelled early access.
- Upstream is absorbing it too: Project-MONAI/MONAI#9153 "Add ROCm support for AMD Instinct GPUs" MERGED 2026-10-06 (setup.py accepts ROCM_HOME, JIT cache key falls back to torch.version.hip, Dockerfile.rocm). #9161 "Resolve accelerator-vendor dependency variants from pyproject.toml" OPEN since 2026-10-09 (makes `monai[all]` / `monai[cucim]` installable on ROCm). Earlier, #6161 "Add supports for AMD GPU" merged.

### Remaining gap
- The matrix's "partial" is coverage: ROCm-LS documents only Instinct (gfx94x/gfx950) on Linux. Radeon (RDNA, wave32) and Windows are not listed as supported.
- That gap belongs to the ROCm-LS team that owns the fork and the upstream PRs, not to a parallel MOAT port. If wider coverage is wanted, the useful contribution is Radeon/Windows validation evidence handed to that team, coordinated with them.

### Viability
- MONAI is mostly pure PyTorch with a small optional C++/CUDA extension set (monai/csrc), which the merged upstream PR already builds through CUDAExtension hipification. Viable, but already done.

### Recommendation
Decline, SKIP_REASON `ported-elsewhere`: AMD's own team maintains the ROCm port (AMD-Ecosystem/MONAI `amd-develop`, `amd-monai` in ROCm-LS) and is upstreaming it. Note the Radeon/Windows coverage gap for the ROCm-LS team rather than as MOAT work.

## Take-up ruling (2026-11-09)

Jeff Daily ruled on 2026-11-09 that MOAT takes MONAI up as a validation project against the AMD team's existing fork, overriding intake's decline (ported-elsewhere) recommendation:

- The fork is https://github.com/AMD-Ecosystem/MONAI, which the AMD team maintains; its GitHub default branch `amd-develop` is what ships as `amd-monai` in ROCm-LS (Instinct/Linux only).
- Validate it like any port: Linux wave64 and wave32 hosts first, then Windows gfx1151.
- Any fixes Radeon/Windows need go on our `moat-port` branch of that fork, for coordination with the AMD team. The port base is the tip of `amd-develop`, not upstream `dev`: the AMD team's ROCm work lives there and we build on it rather than redo it.
- Delivery is to the AMD team's fork (`amd-develop`), not a new upstream PR to Project-MONAI; the delivery vehicle is Jeff's call later.

How the ruling was recorded (2026-11-10, planner job on linux-gfx942):

- `set-intake MONAI fork` (summary: validation take-up of AMD-Ecosystem/MONAI amd-develop, ruled by Jeff Daily).
- `set-fork-url MONAI https://github.com/AMD-Ecosystem/MONAI --by "Jeff Daily" ...` REFUSED: `no branch 'moat-port' on https://github.com/AMD-Ecosystem/MONAI`. It checks that the port branch already exists on the fork, and this job was not allowed to push anything to the fork, so the branch could not be created.
- The fork URL is the default organization fork (`AMD-Ecosystem/<name>`), so the state machine's existing-fork path records the same fact: `set-state MONAI linux-gfx942 awaiting-fork`, then `release-forks`, which saw that the fork exists and moved the project to `screened` with `fork_url = https://github.com/AMD-Ecosystem/MONAI`. That path does not write a `fork_url_ruling` block. Once `moat-port` exists on the fork, `set-fork-url` can be re-run with the same arguments to attach Jeff's ruling to status.json.
- `fork_default_branch` was the scaffold default `main`, which does not exist on the fork. The fork's upstream mirror is `dev` (fork `dev` 6e358ab is an ancestor of Project-MONAI `dev` c5bddb2; it is stale, 2026-11-10). Recorded with `set-base-branch MONAI dev --by "Jeff Daily"`.
- `moat-port` does not exist on the fork yet. The porter creates it from the `amd-develop` tip (f9f65c9437e131565f75d7a11266540ba51293fe) and not from `dev`. Pushing `moat-port` to the fork is a normal porter action.

## Planner (2026-11-10, linux-gfx942): questions for Jeff before `planned`

The plan (plan.md) is written for the whole project as amd-develop ships it. The stage is still `planning`, with the lock held by linux-gfx942. It was deliberately not moved to `planned`, because the items below touch scope, and under the scope-cut rule only Jeff may decide them. Once they are answered, a planner on linux-gfx942 (the lock holder) records the answers in plan.md and runs `set-state MONAI linux-gfx942 planned`. A planner on a different arch would need `port-lock --take`, which is a person's decision.

1. **TensorRT path (`monai/networks/trt_compiler.py`, `monai/networks/utils.py` `convert_to_trt`/`trt_compile`).** This is NVIDIA-only (tensorrt, torch_tensorrt, polygraphy, cuda-python). amd-develop ships it untouched and it is inert on ROCm, where its tests skip on the missing module. The ROCm equivalent would be MIGraphX (torch_migraphx). By the NVIDIA-library rule, an NVIDIA-only GPU library gets its ROCm equivalent, but here that would be a new backend that neither upstream nor amd-develop has. That is a feature port, not a HIP port. Recommendation: defer it, and leave the path inert and skipped, as amd-develop ships it. Registered as `monai-tensorrt-to-migraphx` (`utils/deferred.py`, feature-port) for Jeff's defer/now ruling.
2. **hipCIM on Windows.** `amd-hipcim` (the cuCIM replacement in the `cucim`/`all` extras) is Linux-only, and setup.cfg already gates it with `platform_system=="Linux"`. No ROCm GPU image-I/O option exists on Windows, so whole-slide-image reading on Windows falls back to the CPU readers (openslide/tifffile), named as such. Does that stand as the Windows scope, or should the Windows gate wait on a hipCIM Windows build?
3. **CuPy-backed transform paths.** MONAI uses CuPy in about 11 modules alongside cucim, as an optional import. CuPy has ROCm wheels on Linux. The plan has the validator install them on Linux, so these paths run instead of skip. Windows has no CuPy ROCm wheel, so those paths skip there. Confirm that this is acceptable and not a cut.
4. **Delivery vehicle.** Recorded as Jeff's call later (a PR into `amd-develop` from `moat-port`, or a handoff to the AMD team). Nothing in the pipeline depends on it before validation.

## Ruling: independent port on upstream dev (Jeff Daily, 2026-11-10)

This supersedes the 2026-11-09 validation take-up against `amd-develop`. Jeff Daily ruled that MOAT ports MONAI as a normal port of upstream Project-MONAI/MONAI `dev`, as if AMD-Ecosystem/MONAI `amd-develop` did not exist. The purpose is an independent port that jeff will compare against amd-develop with the AMD team afterwards, so the port must not be derived from theirs.

For the planner (resume: the stage is `planning`, linux-gfx942 holds the lock) and every later role:
- Do not read amd-develop, its commits or its diff. Rewrite plan.md for the upstream `dev` tip (record the sha). Treat the amd-develop-specific parts of the earlier plan and notes as superseded: the f9f65c94 base, FORCE_CUDA on amd-develop, the MIOpen fresh-process rerun.
- Upstream `dev` already contains the merged upstream ROCm build support (#9153); that is upstream code and in scope as such.
- `moat-port` is cut from the upstream `dev` tip and pushed to AMD-Ecosystem/MONAI as a new branch. The fork's GitHub default branch stays `amd-develop`, because the AMD team owns that fork: the one exception to the moat-port-default rule. `fork_default_branch` stays `dev`.
- Scope is the whole project: monai._C, the runtime-built GMM extension, optional GPU dependencies with their ROCm equivalents where they exist (cuCIM -> hipCIM, CuPy ROCm wheels on Linux), and the GPU, unit and integration suites.
- The three scope questions above (TensorRT/MIGraphX, hipCIM on Windows, CuPy on Windows) still await jeff; carry them forward, revised for the new base if their facts change, and do not mark the project planned until he answers.
- Validation order as usual: Linux wave64 and wave32 first, Windows gfx1151 last.

## Scope rulings (Jeff Daily, 2026-11-18): the three planner questions are answered

These answer the questions under "Planner (2026-11-10, linux-gfx942): questions for Jeff before `planned`", carried forward by the 2026-11-10 independent-port ruling. Nothing else holds the project in `planning`: the planner on linux-gfx942 (the lock holder) writes them into plan.md, revised for the upstream `dev` base, and marks the project planned.

1. **TensorRT path: deferred.** `monai/networks/trt_compiler.py` and `convert_to_trt`/`trt_compile` stay as upstream ships them, inert on ROCm with their tests skipping on the missing module. A MIGraphX (`torch_migraphx`) backend is a feature port, not part of this HIP port; deferral `monai-tensorrt-to-migraphx` is ruled `defer`. The port's documentation names the gap.
2. **Whole-slide image reading on Windows: the CPU readers stand as the Windows scope.** hipCIM is Linux-only and no ROCm GPU image-I/O option exists on Windows (the same fact behind the approved `windows` waiver on MOAT's cucim project), so Windows uses openslide/tifffile, named as a CPU fallback in the documentation. The `windows` gate does not wait on a hipCIM Windows build.
3. **CuPy-backed transform paths on Windows: they run, they do not skip.** There is no Windows CuPy ROCm wheel, but MOAT's cupy project is the Windows ROCm build of CuPy, validated on windows-gfx1151 at a6e01258f (upstream PR cupy/cupy#10467 open). The Windows validator builds CuPy from that port following `projects/cupy/notes.md`, "Install as a dependency", into the venv MONAI runs in, and runs the CuPy-backed paths. `cupy` is recorded as a hard dependency of this project. On Linux the plan is unchanged (upstream CuPy ROCm wheels). If the CuPy source build proves too heavy for the gfx1151 host, record the measured reason and bring it back to jeff; do not skip silently.

## Planner (2026-11-20, linux-gfx942): questions for Jeff before `planned`

**Three questions block the porter.** The project stays in `planning` (lock re-stamped to linux-gfx942 by this job, which has now ended), and nobody may mark it `planned` until Jeff rules on 1-3. Once he has, a planner on linux-gfx942 writes the answers into plan.md (Open questions, the surface table and the change list) and runs `set-state MONAI linux-gfx942 planned`. Questions 1 and 2 are scope cuts under the scope-cut rule; question 3 bears on the independent-port ruling. Everything else in plan.md is settled by the 2026-11-10 and 2026-11-18 rulings.

1. **nvImageCodec GPU DICOM decoding (new upstream since the last plan).** `NvImgCodecPydicomReader` and `monai/data/nvimgcodec_pydicom_plugin.py` (`monai[nvimgcodec]`) decode compressed DICOM on the GPU via NVIDIA's `nvidia.nvimgcodec` pydicom plugin plus CuPy. On ROCm the reader reports itself unavailable and MONAI decodes on the CPU (pydicom/ITK). The ROCm counterpart covers part of it: rocJPEG decodes baseline JPEG only, and its Python binding is rocPyDecode's `rocPyJpegDecode`, a Linux system package. Nothing on ROCm decodes JPEG Lossless, JPEG 2000 or HTJ2K on the GPU.
   - (a) Defer. The reader stays inert and the CPU decoding is named as a CPU fallback in the docs. This is consistent with the TensorRT ruling, because a ROCm reader is a new backend in MONAI that neither upstream nor any AMD branch has.
   - (b) Now. Write a rocJPEG-backed pydicom decoder plugin in MONAI for the baseline-JPEG transfer syntax, keeping CPU for the rest, Linux only.
   Registered as `monai-nvimgcodec-dicom-to-rocjpeg` (feature-port). **Recommendation: (a).** The standing "NVIDIA library -> ROCm equivalent" rule points toward (b). But here MONAI only delegates to NVIDIA's plugin, so (b) would be new feature code covering one transfer syntax of four.
2. **kvikio GPUDirect Storage.** `GDSDataset` (`monai/data/dataset.py`) and the image readers' `to_gpu` option (`monai/data/image_reader.py`) use RAPIDS kvikio. kvikio has no ROCm build, so these paths are inert and their tests skip. ROCm's GDS library is hipFile, which PyTorch exposes on ROCm as `torch.cuda.gds`.
   - (a) Defer.
   - (b) Request an intake of rapidsai/kvikio as its own project, so MONAI picks it up later as an environment dependency.
   - (c) Give MONAI a `torch.cuda.gds` backend (feature work).
   Registered as `monai-kvikio-gds-to-hipfile` (feature-port). **Recommendation: (a)**, with (b) as a separate intake if GDS matters to you.
3. **Overlap with the AMD team's open upstream work.** Two AMD engineers have open work upstream: issue #9285, PR #9161 ("Resolve accelerator-vendor dependency variants", which makes `monai[all]`/`monai[cucim]` resolve to `amd-hipcim`, a ROCm CuPy and so on), and PR #9290 ("Report the HIP version"). Both PRs were updated 2026-11-19. Today `pip install 'monai[cucim]'` on ROCm tries to install `cucim-cu13`, and `print_config` says `CUDA version: None`.
   - (a) Stay clear of both. The port does not touch `pyproject.toml` extras, `print_dependencies.py`, `check_env`/`deviceconfig` reporting, or `Dockerfile.rocm`. The documented route installs the ROCm equivalents by name, as `Dockerfile.rocm` already does. This avoids a competing AMD PR, the gsplat lesson.
   - (b) Cover the same ground independently in the port, as the "as if amd-develop did not exist" ruling could be read.
   **Recommendation: (a).** plan.md is written that way and lists the extras and version reporting under "Not in scope unless Jeff rules otherwise".
4. **(Not blocking.) Delivery.** Should the port go upstream to Project-MONAI as its own PR, given #9161/#9290, or only into your comparison with amd-develop? Your call after validation.

What this round did (2026-11-20):
- Cloned upstream `dev` read-only at a85d75e11cdd9c6d6d13500dc7f3960dd07dd7d3 into `projects/MONAI/src`. amd-develop was not read.
- Rewrote plan.md for that base and regenerated surface.json: the floor is unchanged at 13 files, 24 kernels, 30 launches and 4 warp-intrinsic sites; 14 components; TensorRT scoped out under the 2026-11-18 ruling; `surface.py check MONAI` passes.
- Registered the two deferrals above.

Findings the porter needs (details in plan.md):
- **Real ROCm defect (gfx12): `_compiled_unsupported()`** (`monai/transforms/spatial/functional.py:58`) applies the CUDA rule "compute capability major >= 12 means `_C` lacks this arch". On ROCm the device properties hold the gfx version, and `TORCH_CUDA_ARCH_LIST` is unset, so `max_compute_capability()` is 0. gfx1201 and gfx1250 are therefore declared unsupported, and `Resample`/`SpatialResample`/`Warp` fall back silently to `grid_sample`. Fix: return False on `torch.version.hip`, and adjust `tests/transforms/test_spatial_gpu_support.py` for ROCm. gfx1201 validation proves it.
- Validation traps:
  - `USE_COMPILED` needs `BUILD_MONAI=1` at test time. Without it every `_C` test skips.
  - `test_gmm.py` turns a JIT build failure into `skipTest` and is skipped under `QUICKTEST`.
  - The GMM JIT has a 300 s build timeout.
- GMM shuffle code re-read at the new base: correct on wave64 and wave32. The xor/down offsets never cross a 32-lane half, and only lane 0 of each half is consumed.
- The permutohedral `ranks`/`zeros` un-memset allocations from the old plan's risk 4 are under `LINEAR_D_MEMORY`, which is commented out. They are dead code, so that risk is retired.
- `THC/THCAtomics.cuh` hipifies to `THH/THHAtomics.cuh`, which the ROCm torch wheel ships (checked on torch 2.16 dev, read-only).
- nvsubquadratic (Hyena blocks) needs no port: the base wheel is pure PyTorch. Install it with `--no-deps`, because it pins `torch<2.15`.

## Rulings 2026-12-02 (jeffdaily): planner questions 1 and 2

- Question 1, nvImageCodec GPU DICOM decoding: **now**, option (b). Write a rocJPEG-backed pydicom decoder plugin for the baseline-JPEG transfer syntax; the other syntaxes stay on the CPU, named as a CPU fallback. Linux only. Deferral `monai-nvimgcodec-dicom-to-rocjpeg` ruled now.
- Question 2, kvikio GPUDirect Storage: **now**, option (c). Give MONAI a `torch.cuda.gds` (hipFile) backend for `GDSDataset` and the readers' `to_gpu` option. Deferral `monai-kvikio-gds-to-hipfile` ruled now.
- Question 3 (overlap with the AMD team's #9161/#9290) is still open; the project stays in `planning` until it is answered.

## Ruling 2026-12-03 (jeffdaily): planner question 3

- Question 3, overlap with the AMD team's upstream work: **option (a), stay clear.** Both PRs have since merged upstream: #9290 (HIP version in `print_config`/`check_env`, 2026-11-23) and #9161 (`hipcim`, `amd_cupy`, `all_amd` extras, `Dockerfile.rocm` from `print_dependencies.py all_amd`, a ROCm section in `docs/source/installation.md`, 2026-12-02; closes #9285). The port does not touch the extras, version reporting or `Dockerfile.rocm`. Move the port base to an upstream `dev` tip that contains both merges. The only permitted overlap is adding install notes for the two new GPU paths (rocJPEG DICOM decoding, `torch.cuda.gds`) to the ROCm installation section, if they need any.
- With questions 1-3 answered, nothing else holds the project in `planning`.

## Planner (2026-12-03, linux-gfx942): rulings written into plan.md, feasibility checked

Lock re-stamped to this job (`set-state MONAI linux-gfx942 planning`, warning as expected; the 2026-11-20 holder had ended).

Base: upstream `dev` tip f300d3def29bfd2de1717b3a46881ba92d5cda17 ("Add AMD ROCm optional dependencies: hipcim, amd_cupy and all_amd (#9161)", 2026-12-01). It contains #9290 (4bcb9aef) and #9161. Cloned read-only into `projects/MONAI/src` (`git clone --branch dev --single-branch`), 28 commits past a85d75e1. `setup.py`, `monai/_extensions/`, every `.cu`/`.cuh` file, `transforms/spatial/functional.py` and `test_spatial_gpu_support.py` are unchanged since a85d75e1, so risk 1 (`_compiled_unsupported` on gfx12) stands. plan.md has a section listing what #9161/#9290 changed for the port:
- `all_amd` extra and `amd-cupy`;
- Python >= 3.11;
- `torch>=2.12.1`;
- `_C.compiled_with_cuda()`;
- the ROCm docs section;
- `test_perceptual_loss` back in `--unittests`.

surface.json regenerated at f300d3de. The floor is unchanged (13 files, 24 kernels, 30 launches, 131 device markers, 4 warp-intrinsic sites). There are 15 components: optional:nvimgcodec and optional:kvikio were rewritten for the rulings, and tests:new-gpu-paths was added. `python3 utils/surface.py check MONAI` passes.

### Feasibility: rocJPEG through rocPyDecode (question 1, F1) -- works on gfx942

Host stack: TheRock pip SDK `rocm` 10.1.0 (`rocm-sdk-core/devel/libraries` 10.1.0, no `/opt/rocm`), torch 2.16.0a0+git6c3af02 (HIP 7.16.26385), Python 3.11.17, AMD Instinct MI300X HF, `HIP_VISIBLE_DEVICES=1` (dispatcher pin kept), Ubuntu 24.04.
- The SDK ships `librocjpeg.so.1.10.0`, `librocdecode.so.1.10.0`, headers and CMake packages (`_rocm_sdk_devel`).
- rocPyDecode has **no wheel**. `rocpydecode`, `rocPyDecode` and `amd-rocpydecode` are absent from pypi.org and from `pypi.amd.com/rocm-{7.2.0,10.0.0,10.1.0}/simple` (checked by HTTP status). The AMD 10.0.0 index lists amd-cupy, amd-hipcim, amd-monai, hip-python, rocm-bindings-* and so on, but no rocPyDecode. Its docs name only distro packages (`amdrocm-jpeg-dev`, older `rocjpeg-dev`) for the C SDK.
- Built from source, `ROCm/rocPyDecode` develop 8f3f715f6ecf (2026-11-24), JPEG component standalone:
  ```
  R=$(rocm-sdk path --root)
  cmake -S jpegDecode -B jpegDecode/build -G Ninja -DCMAKE_PREFIX_PATH=$R -DROCM_PATH=$R \
    -DCMAKE_INSTALL_PREFIX=$PWD/jpegDecode/install -DPython3_EXECUTABLE=/opt/python-3.11-venv/bin/python3 -DPYTHON_VERSION_SUGGESTED=3.11
  cmake --build jpegDecode/build --parallel 16 && cmake --install jpegDecode/build
  ```
  Configure found rocjpeg 1.10.0 and AMD Clang 24.0.0. Target `rocpyjpegdecode_3_11`, host code only, built in about a minute. It installs `lib/rocpyjpegdecode.cpython-311-x86_64-linux-gnu.so` plus the `pyRocJpegDecode` package. The Python import names are `rocpyjpegdecode` (with `rocpyjpegdecode.jpegTypes`) and `pyRocJpegDecode.decoder`.
- Import needs the SDK library preloaded. Without it: `ImportError: librocjpeg.so.1: cannot open shared object file` (no rpath). `rocm_sdk.preload_libraries("rocjpeg")` fixes it.
- First decoder creation failed with `InitVAAPI(drm_node) returned ROCJPEG_STATUS_NOT_INITIALIZED` / `rocJpegCreate(...) returned ROCJPEG_STATUS_NOT_INITIALIZED`.
  - strace: the bundled libva opens `_rocm_sdk_core/lib/rocm_sysdeps/lib/radeonsi_drv_video.so` -> ENOENT. Core has only `librocm_sysdeps_gallium_drv_video.so`.
  - The `radeonsi_drv_video.so -> librocm_sysdeps_gallium_drv_video.so` symlink exists only in `_rocm_sdk_devel/lib/rocm_sysdeps/lib/` (same md5 8ce17c79...).
  - `LIBVA_DRIVERS_PATH=$(rocm-sdk path --root)/lib/rocm_sysdeps/lib` alone fixes it; `LIBVA_DRIVER_NAME` is not needed.

  This is a TheRock packaging issue to draft for Jeff (plan F1 b).
- The binding offers output formats `ROCJPEG_OUTPUT_RGB` and `RGB_PLANAR` only. `ROCJPEG_OUTPUT_Y` and `NATIVE` print `ERROR: Unsupported output format, defaulting to ROCJPEG_OUTPUT_RGB.` For 4:0:0, R=G=B was measured.
- Decode results with the hardware backend (`decoder(0, backend=0)`), from bytes / NumPy uint8 input. The probe was `agent_space/probe/rocjpeg_probe2.py` (scratch); JPEGs were written by Pillow 12.3.0 at quality 90, 640x512, and compared with Pillow's (libjpeg-turbo) decode:

  | stream | max abs diff | mean | decode ms |
  |---|---|---|---|
  | RGB 4:4:4 | 3 | 0.035 | 2.5 |
  | RGB 4:2:2 | 6 | 0.80 | 1.7-1.9 |
  | RGB 4:2:0 | 9 | 1.15 (11% of values > 2) | 5.3-5.6 |
  | gray 4:0:0 smooth | 1 | 0.016 | 1.0 |
  | gray 4:0:0 sharp | 1 | 0.005 | 0.7 |

  The output is a cuda:0 uint8 tensor via `torch.from_dlpack`, with row pitch (strides (2048, 3, 1) for a 640-wide RGB row). The subsampled differences are chroma upsampling. A synthetic image with mod-256 wrap edges gave max 105 on 4:2:0, at the discontinuities only.
- Not checked here: DICOM framing through pydicom. pydicom is not installed in the shared environment, and the fleet guard blocks `pip install`, even into a job venv. The plugin's pydicom side is plain Python on pydicom >= 3's decoder-plugin API, and the porter tests it.

### Feasibility: torch.cuda.gds / hipFile (question 2, F2) -- works on gfx942

- The SDK ships `libhipfile.so.0.5.0` and `hipfile.h`. `torch.cuda.gds.is_available()` is True on this torch, which was built with `USE_CUFILE` (PyTorch: `cmake_dependent_option(USE_CUFILE ... "USE_CUDA OR USE_ROCM;NOT WIN32")`, CMakeLists.txt:404; hipFile required from ROCm 7.14, cmake/Dependencies.cmake:1184). `GdsFile.__init__` raises `RuntimeError("GdsFile is not supported on this platform.")` on win32 and opens with `O_DIRECT`.
- Probe (`agent_space/probe/gds_probe.py`, `gds_align.py`; `ulimit -c 0`, `timeout 120`). All results matched on both overlayfs (job directory) and tmpfs (`/dev/shm`):
  - `GdsFile(path, os.O_RDONLY).load_storage(t.untyped_storage(), offset)` of a 4 MiB float32 file into a cuda tensor;
  - an offset read of the second half;
  - `save_storage` of an int16 tensor read back by NumPy;
  - a read into a `gds_register_buffer`-registered storage;
  - unaligned offset/size pairs (0/100003, 352/4096, 352/1000, 4096/8192, 1234/77777).

  The 4 MiB read took 0.050 s on overlayfs and 0.0025 s on tmpfs. Neither filesystem supports direct GPU I/O, so hipFile ran its POSIX compatibility path (`hipFileAllowCompatMode` exists in `hipfile.h`). This proves the API, not DMA.
- Not checked here: the `cp.from_dlpack` hand-off of a ROCm torch tensor to `amd-cupy` (pip blocked, see above). The porter checks it first (plan risk 17).
- Side finding (upstream, not port scope): `monai/data/dataset.py:1684`, in the `GDSDataset` list-of-dicts cache-hit branch, reshapes `item[i]` instead of `item_k`. No test covers that branch.

### Package facts for the validator
- `amd-cupy` 14.1.1: cp310-cp313 wheels on `pypi.amd.com/rocm-10.0.0/simple`; 13.5.1 cp312 on rocm-7.2.0.
- `amd-hipcim` 26.6.0: cp312 only on rocm-10.0.0; 25.10.0 cp312 on rocm-7.2.0.
- pypi.org has an unrelated `amd-cupy` 0.0.2 `py3-none-any` and an `amd-hipcim` project. Install only with the AMD `--extra-index-url` and check `cupy.__version__`.
- pypi.org also has `hipfile` 0.4.0.dev0 (hipFile Python bindings from ROCm/rocm-systems), noted only. The ruling uses `torch.cuda.gds`.

### Decisions written into plan.md
- The rocJPEG reader is a sibling class, `RocJpegPydicomReader`, with `MONAI_DICOM_READER=rocjpeg`. `NvImgCodecPydicomReader` is untouched.
- The GDS backend falls back after kvikio: kvikio first, unchanged, then `torch.cuda.gds`. It is vendor-neutral. The reader `to_gpu` path still needs CuPy; `GDSDataset` does not.
- The F1 safeguards come from the cuda-to-rocm skill's rocJPEG lessons:
  - host-side JPEG marker/frame gating before rocJPEG (no-scan streams hang VCN);
  - a per-process reference-decode check;
  - no catch-all CPU fallback.
- `LIBVA_DRIVERS_PATH` is set only to the same SDK's devel directory, and only when the core symlink is missing, so it is not a driver switch.
- Windows expectations for both: Linux-only, CPU fallback with named skips (plan F1/F2).

## Lesson for cuda-to-rocm: rocJPEG from TheRock's pip SDK needs the VA driver path and an explicit library preload

On TheRock's pip-installed SDK (10.1.0, core and devel as separate site-packages trees), rocJPEG's hardware decoder fails to initialize with `ROCJPEG_STATUS_NOT_INITIALIZED`. The bundled libva looks for `<core>/lib/rocm_sysdeps/lib/radeonsi_drv_video.so`, but only the expanded devel tree carries that symlink to the bundled Mesa driver. `LIBVA_DRIVERS_PATH=$(rocm-sdk path --root)/lib/rocm_sysdeps/lib` loads the same bundled driver, and decoding then works. Python bindings built against the SDK (rocPyDecode's `rocpyjpegdecode`) carry no rpath to it, so call `rocm_sdk.preload_libraries("rocjpeg")` before import. rocPyDecode publishes no wheel; its JPEG component builds standalone with CMake against the SDK in about a minute. Its Python decoder accepts only RGB and planar-RGB output (grayscale comes back as R=G=B). On gfx942 the VCN decode matches libjpeg-turbo within 1 for grayscale and within 3 for 4:4:4. 4:2:2 and 4:2:0 differ by up to 6 and 9 from chroma upsampling, so a bit-tight comparison against a CPU decoder fails for subsampled colour. (MONAI planner, gfx942)
