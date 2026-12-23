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

## Porter (2026-12-18, linux-gfx942): base, build, F1, F2, docs

### Fork and branch
- `moat-port` cut from upstream `dev` f300d3def29bfd2de1717b3a46881ba92d5cda17 exactly (plan). Upstream `dev` was at b4dce70e on 2026-12-18, 5 commits later (HEDJitter transforms, ContrastiveLoss fixes, test-suite cleanups, losses.rst). One file overlaps with the port (corrected by the 2026-12-21 review): 30d3b8b9 changes `tests/test_utils.py` (`functools.cache` on `has_cupy`, `HAS_CUPY` removed), which the port also changes (`skip_if_no_gds_backend`); `git merge-tree` merges it cleanly. Pushed to AMD-Ecosystem/MONAI as a new branch; `protect-fork MONAI` installed the pre-push hook; `set-fork-url` re-run with Jeff's ruling now that `moat-port` exists.
- Commits (each `git commit -s`: MONAI enforces DCO, CONTRIBUTING.md "Signing your work"; identity Jeff Daily):
  - bc666e12 `[ROCm] Keep the compiled resample path on gfx12 devices` (risk 1)
  - 01a1f438 `[ROCm] Add a rocJPEG GPU decoder for JPEG Baseline DICOM frames` (F1)
  - 818eb737 `[ROCm] Add a torch.cuda.gds backend for GPU loading and GDSDataset` (F2)
  - c96d2b15 `[ROCm] Document rocJPEG DICOM decoding and GPUDirect Storage` (docs)
- **Question for Jeff (fork mirror, not blocking):** the fork's `dev` mirror is at 6e358ab (an ancestor of f300d3de, 58 upstream commits behind). `commit_message_problems` and any `dev..moat-port` diff judge against `origin/dev` first and then see 58 upstream commits as ours. The porter has no standing to push the AMD team's mirror branch. Recommendation: fast-forward the fork's `dev` to upstream `dev` (a plain fast-forward; only adds upstream commits). Until then, a reviewer or validator should run `git update-ref refs/remotes/origin/dev f300d3def29bfd2de1717b3a46881ba92d5cda17` in their local clone (local ref only) before the commit gate, as this round did. (2026-12-21 review: resolved. The fork's `dev` now sits at b4dce70e, the upstream `dev` tip, so `moat-port` is 5 commits behind it; see the review below.)

### Environment (job venv, reproducible)
- Host: AMD Instinct MI300X (gfx942), `HIP_VISIBLE_DEVICES` pinned by the dispatcher, Ubuntu 24.04, Python 3.11.17 (job venv; the dispatcher's venv is 3.11, see the hipCIM gap below).
- TheRock ROCm 10.2.0 into the job venv from `https://stable.repo.amd.com/rocm/whl-next/`: `rocm[libraries,devel,device-gfx942]==10.2.0`, `torch[device-gfx942]==2.15.0+rocm10.2.0`, `torchvision[device-gfx942]` (0.29.2+rocm10.2.0), triton 3.9.0+git0a6e13e6.rocm10.2.0. HIP 7.17.26434. `torch.cuda.gds.is_available()` True.
- Venv fixes (moat-porting "Fleet hosts"): a `.pth` putting `$(rocm-sdk path --root)/share/amd_smi` first (else `device_count()` 0), and PATH with the venv and SDK `bin` first plus `ROCM_HOME=ROCM_PATH=$(rocm-sdk path --root)` (else `cpp_extension.ROCM_HOME` is the base env's 10.1 SDK).
- MONAI deps: `print_dependencies.py all_amd testing` minus `amd-hipcim` (cp312 only), installed with `--extra-index-url https://pypi.amd.com/rocm-10.0.0/simple/` and a constraints file pinning torch/torchvision/triton; then the `build-system` list. amd-cupy 14.1.1 (ROCm 10.0 build) runs on the 10.2 SDK. Then `nvsubquadratic --no-deps` (0.2.0, pins torch<2.15; installed anyway as the plan says), omegaconf, einops.
- Venv repairs needed for the unit suite to load (environment, not port): the job venv is seeded with the base env's NumPy-1 builds, and the dependency install moved NumPy to 2.4.6 under them. scikit-image 0.22.0 then fails to import (`numpy.dtype size changed`); upgraded scikit-image 0.26.0, pandas 3.1.2, PyWavelets 1.9.0. parameterized 0.8.1 (seeded) rejects `parameterized.expand(TEST_NDARRAYS)` (bare callables) in `tests/transforms/test_marching_cubes.py`; upgraded to 0.9.0. After that, all 804 unit modules (18234 cases) load.
- **CuPy JIT on the pip SDK (registered defect `therock-hiprtc-headers-core-runtime`, CV-CUDA-0.19):** every amd-cupy kernel compile failed (`std::initializer_list` / missing headers, `20 errors generated when compiling for gfx942`) because hiprtc resolves headers relative to `_rocm_sdk_core/lib`. Workaround used for all test runs: `LD_PRELOAD=$(rocm-sdk path --root)/lib/libamdhip64.so` (load the runtime from the devel tree first). With it, CuPy works and `cp.from_dlpack(torch_cuda_tensor)` / `torch.from_dlpack(cupy_array)` both work (plan risk 17 checked). Not a MONAI port issue; validators on the pip SDK need the same preload.
- Scratch env script: `agent_space/env.sh` (container-local; its content is the bullets above).
- **Unit runner trap:** with the amdsmi `.pth` fix, `sys.path` holds `$(rocm-sdk path --root)/share/amd_smi`, which contains a `tests/` directory. `python ./tests/runner.py` then resolves `tests.*` to that namespace package and every module fails with `ModuleNotFoundError: No module named 'tests.visualize'` (782 "cases", all `_FailedTest`, and the runner aborts on its duplicate-name assertion). Fix: put the MONAI source root first on `PYTHONPATH`. With it the runner discovers 17483 cases (weight modules excluded).

### Build (gfx942)
- `BUILD_MONAI=1 pip install --no-build-isolation --no-deps -v -e .` (wrapped in `utils/timeit.sh MONAI compile`): `BUILD_MONAI_CPP=True, BUILD_MONAI_CUDA=True, TORCH_VERSION=21500`, 103 s, `monai/_C.so` built. Only warnings: `ignoring return value of type 'hipError_t' declared with 'nodiscard'` on the unchecked `cudaMalloc`/`cudaMemcpy*` calls in the permutohedral code (upstream's CUDA code does not check them either; not changed).
- `print_config`: `HAS_EXT=True, USE_COMPILED=True`, `monai._C.compiled_with_cuda: 1` (expected on ROCm, plan).
- GMM JIT (`load_module('gmm', {CHANNEL_COUNT:1, MIXTURE_COUNT:2, MIXTURE_SIZE:3})`): 17.4 s cold, far below the 300 s timeout (risk 2). `TORCH_EXTENSIONS_DIR` pointed into the job directory.
- Hipified siblings (`*_hip.hip`, `ext_hip.cpp`, `hash_table_hip.cuh`, `gmm_hip.hip`) are untracked build output, not committed.

### Compiled-path GPU tests (plan test list 1)
`BUILD_MONAI=1 pytest -v -rs tests/networks/layers/filtering tests/networks/layers/test_gmm.py tests/networks/layers/test_grid_pull.py tests/networks/layers/test_lltm.py tests/utils/test_enum_bound_interp.py tests/transforms/test_spatial_gpu_support.py tests/networks/blocks/warp tests/transforms/test_resampler.py tests/transforms/test_resample_backends.py tests/transforms/functional/test_resample.py`: **691 passed, 0 skipped, 0 failed** (119.6 s), with the risk-1 fix in the tree. `test_gmm.py` 5 cases ran (risk 3/5: no skip); `test_bilateral_approx_cuda.py` and `test_phl_cuda.py` ran (risk 4).

### Risk 1 fix
`_compiled_unsupported()` returns False when `torch.version.hip` is set; tests gain a ROCm branch with CUDA expectations unchanged. gfx942 cannot show the defect (major 9); gfx1201 proves it (validator: `_compiled_unsupported(torch.device('cuda'))` must be False there, and `test_spatial_gpu_support.py` must pass).

### F1 rocJPEG (`monai/data/rocjpeg_pydicom_plugin.py`, `RocJpegPydicomReader`)
- rocPyDecode develop 8f3f715f6ecf built against the 10.2 SDK (rocJPEG 1.13.0) into the job directory, ~1 min. The CMake project defaults its compiler to `/opt/rocm/lib/llvm/bin/amdclang++`, so `-DROCM_PATH=$(rocm-sdk path --root)` is required on the pip SDK (verified; the documented command carries it).
- TheRock 10.2 libva looks for its driver as `<ROCM_PATH or core root>/lib/rocm_sysdeps/lib/radeonsi_drv_video.so` (string `%s/lib/rocm_sysdeps/lib` in `librocm_sysdeps_va.so.2`). With `ROCM_PATH` pointing at the devel root it finds the driver by itself; with `ROCM_PATH` unset (or the core root) `rocJpegCreate` returns `ROCJPEG_STATUS_NOT_INITIALIZED`, as on 10.1. So the plugin's guarded `LIBVA_DRIVERS_PATH` fix (plan F1 b) is still needed; it was exercised with `ROCM_PATH` unset in every F1 test run here. Guard: only when unset, the rocjpeg library the SDK provides sits in a core tree without `radeonsi_drv_video.so`, `rocm-sdk-devel` and `rocm-sdk-core` versions are equal, and the devel tree has the name. It locates the trees with `rocm_sdk.find_libraries("rocjpeg")` and `importlib.util.find_spec("_rocm_sdk_devel")`, never `get_devel_root()` (which may expand the devel tarball).
- Design decisions for the reviewer:
  - While registered the plugin is the ONLY `JPEGBaseline8BitDecoder` plugin; the displaced plugins (here `pillow`) are kept and called by the plugin for frames it routes to the CPU, with one warning per reason. Reason: pydicom tries plugins in order and silently moves to the next on an exception, which would turn a GPU failure into a silent CPU retry (plan: GPU errors raise). NVIDIA's nvimgcodec plugin instead sorts itself first and leaves the others behind it. `unregister_as_decoder_plugin()` restores the displaced plugins in their original order.
  - Host-side gating (`_baseline_frame_problem`): SOI; SOF0 only (SOF1-15 named), 8-bit, 1 or 3 components; arithmetic (DAC) refused; 8-bit DQT only; DHT parsed; one interleaved scan with Ss=0 Se=63 Ah=Al=0, referencing defined Q and Huffman tables, with non-empty entropy data; EOI required; Adobe APP14 transform 0 (RGB-encoded) refused; >= 64x64; 3-component sampling luma 1x1/1x2/2x1/2x2 with chroma 1x1. Plus runner checks: BitsStored 8; colour only when the dataset's first-frame photometric interpretation is YBR_FULL or YBR_FULL_422 and `as_rgb` is True.
  - Colour: rocJPEG returns RGB, so each colour frame sets `photometric_interpretation=RGB` (as nvimgcodec does), and a colour frame that went to the CPU is converted YBR_FULL->RGB by the plugin so the whole array is RGB. The original interpretation is cached in a runner option because pydicom re-conforms the interpretation per frame. Cosmetic side effect on multi-frame JFIF files: pydicom's own "Photometric Interpretation 'RGB' however ... JFIF" warning is emitted for frames 2..N (shown once under the default warning filter); output is correct. NVIDIA's plugin has the same behaviour.
  - Reference check: two embedded base64 JPEGs (64x64 grayscale ramp, 64x64 4:2:0 colour ramp, q90, 556 and 776 chars) decoded on first availability check and compared with the closed-form images they encode; refuse the GPU if max > 16 or mean > 3.0. Measured on gfx942: see table.
- Measurements (gfx942, ROCm 10.2), rocJPEG vs pydicom CPU decode (Pillow/libjpeg-turbo) through the readers:

  | sample | sampling | max abs | mean |
  |---|---|---|---|
  | SC_rgb_dcmtk_+eb+cy+n2 / +s2 / +s4, SC_rgb_jpeg_dcmtk | 4:2:2 | 1 | 0.007 |
  | SC_rgb_dcmtk_+eb+cy+n1 / +np | 4:2:0 | 75 | 2.51 |
  | SC_rgb_jpeg_lossy_gdcm | 4:2:0 | 74 | 2.36 (6.8% of values > 10) |
  | examples_ybr_color (30 frames) | 4:2:0 | 15 | 0.036 |
  | grayscale built in test (2 frames, 128x96) | 4:0:0 | <= 1 | |
  | RGB-PI samples (SC_jpeg_no_color_transform*, SC_rgb_jpeg*, app14) | | 0 (CPU path, named reason) | |

  The 4:2:0 maxima sit on the colour-bar edges (row 9); against a nearest-neighbour chroma approximation of the same stream the max drops to 37 with the same mean, consistent with VCN's chroma upsampling differing from libjpeg's fancy upsampling. (2026-12-21 review, exact measurement: with the native chroma planes taken from libjpeg's half-size decode and replicated 2x2, the GPU output equals that reconstruction within 0 to 1 on SC_rgb_jpeg_lossy_gdcm and +n1, so rocJPEG replicates chroma and the 74/75 is entirely libjpeg's fancy upsampling. The same holds for 4:2:2: the bundled `color3d_jpeg_baseline.dcm` (YBR_FULL_422, 120 frames, 4:2:2) differs by up to 18, mean 0.059, which this table omitted.) Test bounds: 4:4:4/4:2:2 max 3; 4:2:0 max 80 and mean 3.0; grayscale max 1. Decode times from the probe: 1-5 ms per 640x512 frame.
- Tests: `tests/data/test_rocjpeg_pydicom_reader.py` 18 cases (mocked reader tests, frame-check tests incl. SOF1/progressive/4:1:1/32x32/no-scan/empty-scan/truncated/12-bit, a mocked "rejected frames never reach the GPU" test, GPU-error-raises, reference check with wrong pixels, and 3 GPU integration tests). The no-scan stream is only ever passed to the host parser and a mocked GPU function; no deliberately malformed stream was sent to the hardware. Result: 18 passed (also with `MONAI_DICOM_READER=rocjpeg`).

### F2 torch.cuda.gds
- `monai/data/utils.py` `_has_torch_gds()` (not win32, `torch.cuda.gds.is_available()`, CUDA available) and `_torch_gds_read()`; readers use Kvikio when importable, else the torch path, handing the uint8 tensor to CuPy with `cp.from_dlpack` on CuPy's current device; `GDSDataset` reads cache hits with the torch path (no CuPy) and writes with `ndarray.tofile` when Kvikio is absent; construction raises `RuntimeError` naming both backends when neither exists. The Kvikio branches are unchanged, including the upstream slip below.
- Test temp directory: `/tmp` on overlayfs, so hipFile ran its POSIX compatibility path (API and results, not DMA).
- Tests: shared `skip_if_no_gds_backend` in `tests/test_utils.py`; `test_load_image.py` (3) and `test_init_reader.py` (2) gates widened; `test_gdsdataset.py` gate widened plus `TestDatasetTorchGDS` (forced torch backend, all 10 dtypes; dict items; cross-backend cache, which needs Kvikio and skips on ROCm) and `TestDatasetNoBackend`. Every upstream GDS / to_gpu case now RUNS on gfx942.
- Feature run (plan test list 2): `pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py tests/data/test_nvimgcodec_pydicom_reader.py tests/data/test_gdsdataset.py tests/transforms/test_load_image.py tests/data/test_init_reader.py`: **98 passed, 8 skipped, 0 failed**. Skips: 5 nvimgcodec (NVIDIA module absent), 2 nvimgcodec-import tests (absent), 1 cross-backend GDS (Kvikio absent). All expected.

### Upstream slips found (separate upstream fixes for Jeff, not port scope)
1. `monai/data/dataset.py` `GDSDataset._cachecheck`, list-of-dicts cache-hit branch: `convert_to_tensor(item[i].reshape(...))` should be `item_k.reshape(...)` (planner finding).
2. Same class, list-of-dicts cache-WRITE branch: `self._create_new_cache(_item, ...)` passes the whole dict instead of `_item[k]`, so that branch raises `AttributeError` on `.shape` before any cache is written; the read-branch slip can never be reached. No test covers either. The torch-backend read path written here handles the list case correctly but is untestable until (2) is fixed upstream.

### Weight licences and the unit suite
Unit modules that load third-party pretrained weights were excluded from the main unit run, because their licences are not recorded and Jeff's rule forbids loading unverified weights: test_ahnet, test_autoencoderkl, test_bundle_download, test_bundle_push_to_hf_hub, test_mmar_download, test_controlnet, test_densenet, test_diffusion_model_unet, test_efficientnet, test_flexible_unet, test_hovernet, test_milmodel, test_perceptual, test_perceptual_loss, test_perceptual_lpips, test_resnet, test_senet, test_swin_unetr, test_text_encoding, test_torchvision_fc_model, test_transchex, test_transformer. Sources include torchvision (BSD-3), lukemelas EfficientNet (Apache-2.0), TencentMedicalNet on HF, Cadene SENet, LPIPS, RadImageNet, `bert-base-uncased` (Apache-2.0), MONAI testing_data generative weights, CLIP text embeddings, HoVerNet weights (trained on PanNuke, CC BY-NC-SA: non-commercial), MONAI model-zoo bundles (licences per bundle) and NGC MMARs. **Question for Jeff:** approve running these modules after a per-weight licence table (recommendation: allow torchvision, EfficientNet, bert-base-uncased and MONAI-authored testing_data weights once each licence is recorded; keep HoVerNet, bundles/MMARs and anything unverified excluded).

### Unit suite (gfx942, head 818eb737 + docs c96d2b15; the Grad-CAM test fix came after)
Command: `PYTHONPATH=<src>:<rocpyjpeg>/lib BUILD_MONAI=1 LD_PRELOAD=<devel>/lib/libamdhip64.so python ./tests/runner.py -p '^(?!test_integration|test_auto3dseg_ensemble|(?:<weight modules>)$).*(?<!_dist)$' --timeout 1200` (upstream's `runtests.sh --unittests` pattern plus the weight exclusion). First pass: **Ran 17483 tests in 2174.5 s, failures=8, errors=24, skipped=428.** Classification:
- 22 errors `tests/handlers/test_handler_mlflow.py`: environment. MLflow 3.18.2 needs `typing_extensions.Sentinel`; the venv held the seeded 4.13.2 (the job's `pylib` on the default PYTHONPATH carries 4.16.0, so pip reported it satisfied and never installed it into the venv). After `--force-reinstall --no-deps typing_extensions==4.16.0` into the venv: 24 passed.
- 2 errors `tests/bundle/test_bundle_verify_metadata.py`: environment, same cause (`jsonschema` only in `pylib`, so `ValidationError` was optional_import's placeholder). Installed jsonschema into the venv with `PYTHONPATH=` cleared: both pass (with mlflow: 26 passed).
- 8 failures `tests/visualize/test_vis_gradcam.py::test_shape_*` (9 of 20 in a fresh process, twice): ROCm numerics. The test compares two Grad-CAM passes exactly; MIOpen's default convolution backward is non-deterministic (max diff 3.6e-7 on DenseNet121 2D, up to 8.2e-4 on near-zero values in other cases; with `cudnn.deterministic=True` the two passes are identical, measured). Fixed in 588f5527 `[ROCm] Make the GradCAM shape test deterministic on ROCm` (setUp/tearDown set and restore `cudnn.deterministic` on ROCm only; exact comparison kept). After it: 20 passed twice.
- The runner prints no skip reasons; the 428 skips include the expected ones (nvImageCodec, Kvikio cross-backend, TensorRT/polygraphy, hipCIM/cuCIM on this 3.11 venv, multi-GPU, `skip_if_quick` none since QUICKTEST unset). A validator wanting the list runs the same set under `pytest -rs`.
- Unit-suite net after fixes: 0 port failures on gfx942.
- Environment trap for the record: OpenBLAS in this venv supports 160 threads and the host has 384 CPUs; the weight-module run (below) segfaulted in `test_swin_unetr` until `OPENBLAS_NUM_THREADS=32` was set.

### Weight modules with downloads blocked (gfx942)
The excluded weight modules were run on their own with every download blocked (`http(s)_proxy=http://127.0.0.1:9`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and empty `TORCH_HOME`/`HF_HOME`/`MONAI_DATA_DIRECTORY`, so no pretrained weight was loaded and their non-pretrained cases still ran on the GPU: `runner.py -p '^(?:<weight modules>)$' --timeout 600` with `OPENBLAS_NUM_THREADS=32`: **Ran 751, errors 78, skipped 186, 487 passed.** All 78 errors are the block: 67 `URLError Connection refused`, 7 `ProxyError` (raw.githubusercontent.com, api.ngc.nvidia.com), 3 Hugging Face offline, 1 MLflow filesystem-backend refusal inside a bundle subprocess (see below). No GPU failure. (First attempt without `OPENBLAS_NUM_THREADS` segfaulted, exit 139, in `test_swin_unetr`: OpenBLAS 160-thread limit vs 384 CPUs.)

### Integration (`tests/integration/*.py` one by one, as `runtests.sh --net`), gfx942
29 of 35 files pass first time. The other six:
- `test_auto3dseg_ensemble`: upstream excludes it from `--unittests` (TODO #8737). First run failed on the typing_extensions environment issue; rerun fails in the generated `dints_0/scripts/train.py` subprocess with `mlflow.exceptions.MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode` -> upstream/dependency (MLflow 3.18.2 vs the auto3dseg templates' file-store default; `mlflow>=3.15.2` admits it). Not port.
- `test_integration_gpu_customization`: same MLflow filesystem-backend exception in the auto3dseg subprocess. Upstream/dependency, not port.
- `test_integration_lazy_samples`: `KeyError: 'filename_or_obj'` at `item.meta["filename_or_obj"]` (line 143). Identical failure on the unmodified upstream base f300d3de on this host (src checked out at f300d3de, same `_C.so`, then back to the port). Upstream (or a dependency-version interaction), not port.
- `test_integration_unet_2d`: `TimedCall(seconds=20)` timed out on the first run and on two fresh-process reruns; after an in-process run filled the MIOpen kernel cache (`~/.cache/miopen`), the unmodified test passed in 10.3 s. Environment (cold MIOpen kernel compile in the spawned child), rerun passes.
- `test_integration_segmentation_3d` and `test_integration_workflows`: every stored reference value matched (`matched ... losses/best_metric/infer_metric/output_sums`); the failure is the exact `assert_allclose(repeated[0], repeated[i])` across repeated trainings (max abs 1.4e-4 / rel 1.8e-3, and 2.4e-7). Root cause measured: MIOpen Conv3d backward-weights is not bit-reproducible even with `torch.use_deterministic_algorithms(True)` and `cudnn.deterministic=True` (MONAI's `set_determinism` sets the latter). Single UNet step: 1 of 63 gradients differs, `model.2.1.conv.unit0.conv` = `Conv3d(1, 1, 3, padding=1)` at 96^3. Pure-PyTorch repro (`MIOPEN_LOG_LEVEL=5` shows `BWrW Chosen Algorithm: ConvDirectNaiveConvWrw`):

  ```python
  import torch
  torch.use_deterministic_algorithms(True); torch.manual_seed(0)
  x = torch.rand(4, 1, 96, 96, 96, device="cuda"); c = torch.nn.Conv3d(1, 1, 3, padding=1).cuda(); g = torch.rand_like(x)
  r = []
  for _ in range(5):
      c.weight.grad = None; c(x).backward(g); r.append(c.weight.grad.clone())
  print(max((r[0] - q).abs().max().item() for q in r[1:]), r[0].abs().max().item())
  ```

  gives 0.19 on values of 8.8e5 (2e-7 relative); `Conv3d(16,1)` at 96^3 also differs, `(1,1)` at 32^3 and `(16,16)` at 48^3 are exact. ROCm platform defect (registered `miopen-conv3d-wrw-nondeterministic`, rocm-bug-report; not yet searched upstream or rerun on a newer ROCm, which the bug-report rule requires before a draft). Not port; no test change made, since loosening an exact-repeatability assertion is a decision for after the MIOpen question is settled.

Port failures in integration: none.

### What the later validators must run

Common to every Linux platform (gfx1100 wave32 next; gfx90a/gfx1201 if available), in a job venv, at the recorded `head_sha`:
1. Python 3.12 venv if the host allows (needed for `amd-hipcim`, cp312 only; this gfx942 round had a 3.11 venv and could not run the cuCIM/hipCIM paths). TheRock 10.2: `rocm[libraries,devel,device-<gfx>]==10.2.0`, `torch[device-<gfx>]==2.15.0+rocm10.2.0`, `torchvision[device-<gfx>]` from `https://stable.repo.amd.com/rocm/whl-next/`. Apply the amdsmi `.pth` and PATH/ROCM_HOME fixes; pin torch/torchvision/triton in a constraints file.
2. Dependencies: `print_dependencies.py build-system`, then `print_dependencies.py all_amd testing` with `--extra-index-url https://pypi.amd.com/rocm-10.0.0/simple/` (keep `amd-hipcim` on 3.12), then upgrade any NumPy-1 builds the venv was seeded with (scikit-image, pandas, PyWavelets) and parameterized to 0.9.0; install typing_extensions (>= 4.16) and jsonschema into the venv itself with `PYTHONPATH=` cleared (a fleet job's default PYTHONPATH carries them in `pylib`, which hides them from pip); check `torch.version.hip` afterwards. Set `OPENBLAS_NUM_THREADS=32` on hosts with more than 160 CPUs. `nvsubquadratic --no-deps`, omegaconf, einops.
3. Test-time environment: `LD_PRELOAD=$(rocm-sdk path --root)/lib/libamdhip64.so` (CuPy JIT, defect `therock-hiprtc-headers-core-runtime`), `BUILD_MONAI=1`, `PYTHONPATH=<MONAI src>:<rocpyjpeg install>/lib`, `TORCH_EXTENSIONS_DIR` in the job directory, no `QUICKTEST`. Leave `ROCM_PATH` unset for the F1 runs so the libva guard is exercised.
4. Build: `BUILD_MONAI=1 pip install --no-build-isolation --no-deps -v -e .` with `PYTORCH_ROCM_ARCH=<gfx>`; the log must print `BUILD_MONAI_CUDA=True`. Record the GMM JIT time (`load_module('gmm', {'CHANNEL_COUNT':1,'MIXTURE_COUNT':2,'MIXTURE_SIZE':3})`).
5. rocPyDecode: clone develop, `cmake -S jpegDecode -B jpegDecode/build -G Ninja -DROCM_PATH=$(rocm-sdk path --root) -DCMAKE_PREFIX_PATH=$(rocm-sdk path --root) -DPython3_EXECUTABLE=$(which python) -DCMAKE_INSTALL_PREFIX=<job>/rocpyjpeg`, build and install.
6. Plan test list 1 (compiled path) must be 0 failed / 0 skipped; gfx942 got 691 passed. On gfx1201 also `_compiled_unsupported(torch.device('cuda'))` must be False.
7. Plan test list 2 (F1/F2) plus `MONAI_DICOM_READER=rocjpeg pytest tests/data/test_rocjpeg_pydicom_reader.py`. Record whether `TestRocJpegPydicomReaderIntegration` RAN (rocJPEG initialized: VCN JPEG engine present on that GPU), the reference-check result, and the measured differences per sample; on gfx90a specifically compare pixels with the CPU decode (bundled VA driver mis-decodes rocDecode video there). Record `torch.cuda.gds.is_available()` and the temp filesystem type. Every GDS / `to_gpu` case must run, not skip.
8. `tests/runner.py` with the weight-module exclusion pattern of this round (`^(?!test_integration|test_auto3dseg_ensemble|(?:<weight modules>)$).*(?<!_dist)$`, `--timeout 1200`), unless Jeff has ruled on the weight list; then `tests/integration/*.py` one by one as `runtests.sh --net` does. Classify every failure (port / upstream / environment) and rerun MIOpen-looking failures in a fresh process, recording first pass and rerun separately.

windows-gfx1151 (last, only after both Linux gates pass at the same head):
- TheRock Windows torch venv (`torch[device-gfx1151]`), CuPy built from the MOAT `cupy` port per `projects/cupy/notes.md` "Install as a dependency". Build `monai._C` with `BUILD_MONAI=1` (record the compiler `CUDAExtension` picks for `.cpp` and `.hip`, plan risk 8; Windows build guards are not written yet: this round had no Windows host, so expect `setup.py`/`loader.py` work there, which goes back to a porter).
- Expected F1 outcome: `rocpyjpegdecode` not importable, `RocJpegPydicomReader.verify_suffix` False with one warning ("rocJPEG decoding is supported on Linux only"), DICOM loads on the CPU, mocked tests pass, `TestRocJpegPydicomReaderIntegration` skips with the Linux-only reason.
- Expected F2 outcome: `torch.cuda.gds.is_available()` False, `to_gpu=True` warns once and loads on the CPU, `GDSDataset(...)` raises the RuntimeError naming both backends, GDS/`to_gpu` tests skip with "Requires Kvikio or torch.cuda.gds support" / "Requires CuPy and kvikio, or torch.cuda.gds.". Anything else (an import error at `import monai`, an exception out of `LoadImage`) is a failure.
- Run plan test list 1, list 2 and the unit runner as above (no LD_PRELOAD on Windows; classify DLL-load / exit 127 / first-launch 719 as environment first).

### CUDA no-regression (plan risk 14): not run this round
The diff touches no `.cu`, `setup.py` or `loader.py` file, so no nvcc compile is owed by the plan's rule; the Python changes (`functional.py`, `image_reader.py`, `dataset.py`, `utils.py`, `array.py`, new plugin) need their CUDA unit tests on a CUDA GPU with Kvikio. `cuda-not-validated: no CUDA GPU in this job (gfx942 fleet host); the mi355 host's nvcc run and a CUDA GPU run of test_spatial_gpu_support.py, test_gdsdataset.py, test_load_image.py, test_nvimgcodec_pydicom_reader.py remain to be done before the port goes to Jeff.`

### Round outcome (2026-12-18, linux-gfx942)
- Done: every plan item that runs on Linux: risk-1 fix, F1, F2, docs, the gfx942 build, plan test lists 1 and 2, the unit suite and the integration suite with every failure classified. One test fix found by the suite (Grad-CAM determinism, 588f5527). Head 588f5527e0c929ded32a91a67cb9413062b5fc12; stage set to `ported` for review.
- Not done here and why: hipCIM/cuCIM paths (needs a cp312 venv; this job's venv is 3.11 and the job guard allows installs only into it); weight-loading tests (licence ruling); CUDA no-regression (no CUDA GPU in this job); Windows build guards (no Windows host; plan risk 8 work happens when the windows-gfx1151 validator reports).
- Questions for Jeff, each with a recommendation above: (1) fast-forward the fork's `dev` mirror; (2) the weight-licence list for the excluded unit modules; (3) the TheRock libva driver-path issue draft and the two GDSDataset upstream slips (plan open question 5); (4) delivery (plan open question 4).

## Lesson for cuda-to-rocm: TheRock 10.2's bundled libva finds its VA driver through ROCM_PATH
Extends the 2026-12-03 rocJPEG lesson above (`libraries.md`, image and video codecs). On the ROCm 10.2.0 pip SDK the bundled `librocm_sysdeps_va.so.2` builds its driver search path as `<root>/lib/rocm_sysdeps/lib`, where the root is `ROCM_PATH` when that is set and the core package otherwise. With `ROCM_PATH` pointing at the expanded devel tree (as many build setups do) rocJPEG initializes; with it unset, or pointing at the core tree, `rocJpegCreate` fails with `ROCJPEG_STATUS_NOT_INITIALIZED`, because only the devel tree carries `radeonsi_drv_video.so`. So a decoder that works in a build shell can fail in a clean runtime shell: test the decoder with `ROCM_PATH` unset. Also: rocPyDecode's CMake defaults its compiler to `/opt/rocm/lib/llvm/bin/amdclang++`, so on the pip SDK pass `-DROCM_PATH=$(rocm-sdk path --root)` as well as `CMAKE_PREFIX_PATH`. (MONAI porter, gfx942, ROCm 10.2.0)

## Lesson for cuda-to-rocm: MIOpen Conv3d backward-weights is not bit-reproducible even in deterministic mode
For `faults-numerics.md`. On ROCm 10.2.0 (MI300X), `torch.use_deterministic_algorithms(True)` plus `cudnn.deterministic=True` still leave the weight gradient of a large 3-D convolution varying run to run: MIOpen selects `ConvDirectNaiveConvWrw` for `Conv3d(1, 1, 3, padding=1)` on a (4,1,96,96,96) input and the gradient differs by about 2e-7 relative between identical backward calls (small inputs are exact). Symptom: a training-repeatability test that compares several seeded runs exactly fails, while every comparison against stored reference values passes. Find the layer by comparing per-parameter gradients of two identical steps; confirm with `MIOPEN_LOG_LEVEL=5`, which prints the chosen `BWrW` solver. Not something the port can fix; it is a platform defect to report (with the reproducer) rather than a reason to loosen the CUDA tolerance. Separately, MIOpen's default (non-deterministic) backward also makes two passes of a Grad-CAM-style computation differ by up to 1e-3 on near-zero values; a test that compares such passes exactly should set deterministic mode on ROCm. (MONAI porter, gfx942)

## Lesson for moat-porting: two traps in a fleet job venv
For the "Fleet hosts" section. (1) The amdsmi `.pth` fix puts `$(rocm-sdk path --root)/share/amd_smi` on `sys.path`, and that directory holds a `tests/` folder; a project whose test runner imports `tests.<module>` (MONAI's `tests/runner.py`) then resolves to it and every module fails with `No module named 'tests.<x>'`. Put the project source root first on `PYTHONPATH`. (2) A fleet job's default `PYTHONPATH` carries the dispatcher's `pylib` (jsonschema, typing_extensions 4.16 for MOAT's tools); pip in the job venv counts those as installed and never installs them into the venv, so a test run that replaces `PYTHONPATH` loses them (MLflow then fails on `typing_extensions.Sentinel`, `jsonschema.ValidationError` becomes a placeholder). Install such packages into the venv with `PYTHONPATH=` cleared. The venv is also seeded with the base env's NumPy-1 builds (scikit-image, pandas, PyWavelets); upgrade them after anything moves NumPy to 2.x. (MONAI)

## Ruling 2026-12-21 (jeffdaily): fast-forward the fork's dev mirror

Porter question 1: yes. `moatlib.py mirror-branch MONAI` fast-forwarded AMD-Ecosystem/MONAI `dev` 6e358ab0 -> b4dce70e (upstream Project-MONAI `dev`), so `dev..moat-port` and the commit-message gate show only our commits. `amd-develop` and `moat-port` are untouched.

## Ruling 2026-12-21 (jeffdaily): pretrained weights in the unit suite

Porter question 2: yes, as recommended. Before loading, record a per-weight licence table in notes.md (source URL, licence, commercial use permitted). Allowed once recorded: torchvision (BSD-3), lukemelas EfficientNet (Apache-2.0), `bert-base-uncased` (Apache-2.0) and MONAI-authored `testing_data` weights (licence confirmed per file). Excluded: HoVerNet (PanNuke, CC BY-NC-SA, non-commercial), MONAI model-zoo bundles, NGC MMARs, and anything unverified (TencentMedicalNet, Cadene SENet, LPIPS, RadImageNet, CLIP text embeddings until a validator verifies each and Jeff allows it). Validators re-enable the modules whose weights are all allowed and list the rest as untested.
## Review 2026-12-21 (reviewer, linux-gfx942): changes requested at 588f5527

Scope: `git diff f300d3de..588f5527` on `moat-port` (bc666e12, 01a1f438, 818eb737, c96d2b15, 588f5527), with the pr-review skill. Every finding below was fact-checked by a separate child agent that re-read the code and re-ran the probes (all confirmed; finding 4 reworded from "miscase" to "needs code formatting"). Findings are in code, a test, a docstring and commit messages, so the verdict is changes requested.

Environment: the porter job's venv copied with `cp -al` into this job's own venv. Every path pointing at the porter job was rewritten (`sed -i`, which writes a new inode, so the porter's files are untouched) and the pyc caches were dropped; a grep for the porter job id over the venv, binaries included, then came back empty. `monai._C` was rebuilt in this job's clone (`BUILD_MONAI=1 pip install --no-build-isolation --no-deps -v -e .`, `BUILD_MONAI_CUDA=True`), and rocPyDecode 8f3f715 was rebuilt with the installation-doc commands. Torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), MI300X, `HIP_VISIBLE_DEVICES` as pinned. The test-time env matched the porter's (`LD_PRELOAD` libamdhip64 from the devel tree, `ROCM_PATH`/`LIBVA_DRIVERS_PATH` unset, private `MIOPEN_USER_DB_PATH`), run under `ulimit -c 0` with a timeout on every GPU run.

### Reproduced
- Plan test list 1 (compiled path): 691 passed, 0 skipped. Plan test list 2 (F1/F2): 98 passed, 8 skipped (5+2 nvImageCodec absent, 1 Kvikio cross-backend); `MONAI_DICOM_READER=rocjpeg` on the rocJPEG tests: 18 passed. The rocJPEG tests also pass without `LD_PRELOAD` (18 passed): only CuPy needs it.
- bc666e12 behaviour: forcing gfx12 device properties (`major=12`) on this ROCm torch, `_compiled_unsupported` is False and `Resample(mode="bilinear")` calls `monai._C.grid_pull` (1 call, 0 `grid_sample`). With `torch.version.hip` patched to None (the CUDA logic) it is True and falls back to `grid_sample`. At base f300d3de it is True on ROCm (the defect). The CUDA and CPU paths are unchanged: the guard only adds `torch.version.hip is not None`.
- 588f5527: using a copy of the shared MIOpen find-db as it stood after the porter's round, the base test fails 10/20 and 7/20 in two fresh processes, and the head test passes 20/20 twice (a fresh private db passes both). The exact comparison is kept, and `cudnn.deterministic` is set on ROCm only and restored in tearDown. The test is not weakened.
- F1: pydicom's bundled JPEG Baseline samples, rocJPEG vs the CPU decode: 4:4:4 (+s4, SC_rgb_jpeg_dcmtk) max 1; 4:2:2 +n2/+s2 max 1; `color3d_jpeg_baseline.dcm` (4:2:2, 120 frames) max 18, mean 0.059; 4:2:0 +n1/+np max 75, mean 2.51; gdcm max 74; examples_ybr_color max 15. RGB-PI and Adobe-transform samples go to the CPU with the reason named; 3x3 goes to the CPU. On a synthetic image whose chroma is constant over each subsampling block, rocJPEG stays within 1 of the source for 4:2:2 and 4:2:0, while libjpeg is off by 50 and 81. rocJPEG replicates chroma, so the 4:2:0 difference of up to 75 is upsampling, not a decode bug (also see the correction in the porter's table above). Mixed datasets (a baseline frame plus a progressive frame in either order, YBR_FULL): the CPU-decoded frame equals `PydicomReader` exactly and the GPU frame is within 2, so nothing is converted twice. The reference streams: Pillow vs the source images max 1 (gray) and 4 (4:2:0), as the module comment says; GPU max 1 and 6, under the bound of 16.
- F1 libva guard: with the variable unset, it sets `LIBVA_DRIVERS_PATH` to `_rocm_sdk_devel/lib/rocm_sysdeps/lib` (core 10.2.0 = devel 10.2.0; core lacks `radeonsi_drv_video.so`). A preset value (`/nonexistent`, or the core directory) is left alone, and then `is_rocjpeg_available()` is False with `ROCJPEG_STATUS_NOT_INITIALIZED` named; nothing raises. The porter's 10.2 libva lesson holds: the bare binding initializes with `ROCM_PATH` set to the devel root and fails when it is unset or set to the core root.
- F2 Kvikio first: with a Kvikio test double on `PYTHONPATH` (host reads copied into CuPy), NibabelReader `to_gpu` and GDSDataset write and read go through Kvikio (CuFile.read 2, fromfile 1, tofile 1) with 0 `torch.cuda.gds` reads. Without it, the torch path is used. With the double present, `test_gdsdataset.py test_load_image.py test_init_reader.py`: 63 passed, 2 skipped, and the cross-backend cache test now runs and passes. The fact-check found that the torch cache-hit path round-trips f32, f16, u16, u32, i8, bool, c64, 0-d, empty and Fortran-order arrays exactly, and returns plain CUDA tensors as the Kvikio branch does.
- c96d2b15: the installation-doc rocPyDecode commands, run verbatim in a clean shell (`ROCM_PATH` unset), configure, build and install, and the module works. The `BUILD_MONAI=1` runtime note is accurate (`deviceconfig.py:30`), and the `#from-github` anchor exists.
- Porter's six integration classifications, spot-checked: `test_integration_lazy_samples` fails with `KeyError: 'filename_or_obj'` at head and at base f300d3de alike (upstream; a first base run hit a transient hipBLASLt `getKernel failed` that a rerun did not repeat). `test_integration_unet_2d` times out at 20 s on a cold MIOpen db and passes after one in-process warm run (environment). The MLflow ones were not rerun (auto3dseg subprocess, long). `test_integration_segmentation_3d` was rerun under pytest with `timeout 3500` and hit the limit (exit 124) after printing one error and one failure, with no traceback captured, so this review adds no evidence on it beyond the reproducer below; its classification rests on the porter's record (every stored reference value matched) and on that reproducer. `test_integration_workflows` was not rerun.
- The 24 unit errors called environment: with the venv repaired, `test_handler_mlflow.py` (all but `test_dataset_tracking`) gives 22 passed and `test_bundle_verify_metadata.py` 3 passed. `test_dataset_tracking` hangs under pytest in DataLoader worker queues at head and at base alike (not port; the porter ran it under `tests/runner.py`). An earlier 19-failure run here was ENOSPC on the shared overlay, not the code.
- Deferral `miopen-conv3d-wrw-nondeterministic`: the reproducer (plus `cudnn.deterministic=True`) differs by 0.19 to 0.25 on values of 8.8e5 in three fresh processes, and `MIOPEN_LOG_LEVEL=5` shows `BWrW Chosen Algorithm: ConvDirectNaiveConvWrw`. A read-only GitHub search (`ConvDirectNaiveConvWrw nondeterministic`, `MIOpen conv3d backward weights nondeterministic`, `deterministic conv3d wrw MIOpen`) found no public issue. A rerun on a newer ROCm has not been done; the bug-report rule needs it before any draft.
- Hygiene: every commit carries `Signed-off-by: Jeff Daily <jeff.daily@amd.com>` and "Authored with Claude.", with no Co-Authored-By. Titles are 56 to 67 characters, and each `[ROCm]` prefix is earned. `jargon.py --port MONAI` is clean (with a local `dev` at f300d3de). No ASCII violations in added lines. Nothing touches `pyproject.toml`, `setup.cfg`, requirements, `monai/config/` (print_dependencies, deviceconfig) or `Dockerfile.rocm`; the docs change is additive to the ROCm section.

### Port Correctness
1. `monai/transforms/spatial/functional.py:82-85` (bc666e12, also its commit message): the rationale is false. It says a ROCm build without code for the device "fails loudly with 'no kernel image is available' rather than producing incorrect results". Measured with `monai._C` built for gfx90a only (`PYTORCH_ROCM_ARCH=gfx90a`, code objects `amdgcn-amd-amdhsa--gfx90a` only) on this gfx942: `grid_pull` returns, `torch.cuda.synchronize()` returns, and `y.cpu()` returns all zeros (expected sum 29.36, got 0.0; max diff 0.95 against the `_C` CPU result) without any error. Only the next kernel launch raises `torch.AcceleratorError: CUDA error: device kernel image is invalid` (hipErrorInvalidImage). So a missing gfx target gives silently wrong values on ROCm too, as on CUDA. Returning False on ROCm is still right for the gfx12 heuristic (the gfx major is not a compute capability). But the docstring must state the real behaviour: a `_C` without the device's gfx target gives wrong results, and the error surfaces later, so build with the device in `PYTORCH_ROCM_ARCH`. Drop the CUDA error string. A real ROCm-side check (compare the device's `gcnArchName` with the targets `_C` was built for, like `max_compute_capability` on CUDA) would need `setup.py`/csrc work and is a question for Jeff below.

### Testing
2. `tests/data/test_rocjpeg_pydicom_reader.py:224-226`: the comment "rocJPEG matches libjpeg within 1 for grayscale and within 3 for 4:4:4 and 4:2:2. Its chroma upsampling for 4:2:0 differs" is wrong for 4:2:2. rocJPEG replicates chroma for 4:2:2 as for 4:2:0 (synthetic block-constant chroma: GPU within 1 of the source, libjpeg off by 50), and the bundled 4:2:2 `color3d_jpeg_baseline.dcm` differs by up to 18. The +s2 sample passes the bound of 3 only because it is smooth. Fix: describe both subsampled modes as chroma replication against libjpeg's fancy upsampling, and add `color3d_jpeg_baseline.dcm` (multi-frame 4:2:2, YBR_FULL_422) to `SAMPLES` with the subsampled bounds (80, 3.0), so a multi-frame 4:2:2 file is covered. The 01a1f438 message has the same "4:2:2 within 1" claim; correct it there too.

### Port Correctness (wording)
3. `monai/data/rocjpeg_pydicom_plugin.py:178-180` (and the 01a1f438 message, "one complete scan"): the check requires a scan header, at least one byte of entropy-coded data and an end-of-image marker, not a complete scan. A stream whose scan is cut to 1 byte or to half, then given `FFD9`, returns `""` (fact-check `factcheck/trunc.py`). rocJPEG decodes the half-truncated one into a full-size image of garbage without an error or a hang, as Pillow also does without raising, so this is not a hang risk. Reword to what is checked ("a scan with entropy-coded data"); no code change is asked.

### Commit Hygiene
4. 01a1f438 Test Plan: `cmake -S jpegDecode -B jpegDecode/build -G Ninja -DCMAKE_PREFIX_PATH=$(rocm-sdk path --root) -DCMAKE_INSTALL_PREFIX=$PWD/install` fails as written on the pip SDK with no `/opt/rocm` (`CMAKE_CXX_COMPILER /opt/rocm/lib/llvm/bin/amdclang++` not found; rocPyDecode `jpegDecode/CMakeLists.txt:3-10` defaults `ROCM_PATH` to `/opt/rocm`). Add `-DROCM_PATH=$(rocm-sdk path --root)` (and `-DPython3_EXECUTABLE=$(which python)`), as the installation doc in c96d2b15 does, where the command works.
5. 01a1f438 message, line 10: `prose.py` flags `rocm[libraries,devel]` (a pip spec, not a miscase). Put it in backticks; `prose.py` is then clean (checked).
6. Branch currency: `git -C src fetch origin && git rev-list --count moat-port..origin/dev` = 5. The fork's `dev` is now b4dce70e, the upstream `dev` tip. Merge (do not rebase) `origin/dev` into `moat-port`. The merge is textually clean; the only shared file is `tests/test_utils.py` (30d3b8b9). Rerun plan test lists 1 and 2 on the merged head.

Findings 1 to 3 change files; 2 to 5 also correct commit messages that are already pushed. New commits on top fix the files. The message corrections (1, 2, 3, 4, 5) go on the PR-preparation squash list, because pushed messages are only rewritten by that squash.

### Porter's questions (reviewer's view)
- (1) Fast-forwarding the fork's `dev` mirror is moot: it now sits at upstream `dev` b4dce70e. What remains is finding 6.
- (2) Weight-licence list: answered by Jeff's ruling of 2026-12-21 above, which matches this view. Agree with the porter. Run torchvision (BSD-3), lukemelas EfficientNet (Apache-2.0), `bert-base-uncased` (Apache-2.0) and MONAI-authored testing_data weights once each licence is recorded in a table here. Keep HoVerNet (PanNuke CC BY-NC-SA), bundles/MMARs, TencentMedicalNet, RadImageNet and anything unverified excluded. The blocked-download run already covers their non-pretrained GPU cases.
- (3) Leave the TheRock libva issue draft and the two GDSDataset upstream slips with Jeff for when the port is presented, as the plan says. Both facts were re-confirmed in this review (the libva lookup by measurement; the slips by the fact-check's reading of `dataset.py`).

## Ruling 2026-12-21 (jeffdaily): a ROCm build missing the GPU's target must not fail silently

On "Review 2026-12-21" question 2: option (b). Silent wrong results are not acceptable. `monai._C` records the GPU targets it was compiled for (on ROCm, the offload arch list), and MONAI's compiled-resample check uses it, so a ROCm device whose target is absent falls back to `grid_sample` with the same behavior as the CUDA check, instead of returning zeros. Keep CUDA and CPU behavior unchanged. Also on question 3: the standing rule holds, so a finding only in an already-pushed commit message goes on the PR-preparation squash list and does not block review (the review prompt's wording was wrong). Question 1: yes, merge the fork's `dev` (upstream b4dce70e) into `moat-port` in the same round.

## Porter round 2 (2026-12-21, linux-gfx942): merge, ROCm target check, review findings

Answers "Review 2026-12-21" and Jeff's three rulings of 2026-12-21. Base 588f5527; nothing amended, rebased or force-pushed. New head 91bd2d0c65a2fac0ebb6c446386c4c111c35e149.

### Environment
- The reviewer job's venv (mi300c-20261221-110141) copied with `cp -al` into this job's `$FLEET_VENV` (the dispatcher's venv set aside); every text file naming the reviewer or round-1 porter job rewritten with `sed -i` (new inode, the other jobs' files untouched), `__pycache__` dropped, then `grep -rl` for both job ids over the venv (binaries included) came back empty. Same torch 2.15.0+rocm10.2.0, HIP 7.17.26434, TheRock 10.2.0 SDK; MI300X `gfx942:sramecc+:xnack-`, `HIP_VISIBLE_DEVICES` as pinned.
- Fresh fork clone in this job (`git clone --reference <reviewer clone> --dissociate`), `protect-fork MONAI` run. A local `dev` branch at `origin/dev` (b4dce70e) is needed for `jargon.py --port MONAI` ("cannot resolve dev..moat-port" otherwise).
- rocPyDecode 8f3f715 rebuilt in this job with the installation-doc commands (`-DROCM_PATH=$(rocm-sdk path --root)`), `monai._C` rebuilt in this job. Test env as round 1: `LD_PRELOAD=<devel>/lib/libamdhip64.so`, `PYTHONPATH=<src>:<rocpyjpeg>/lib`, `ROCM_PATH`/`LIBVA_DRIVERS_PATH` unset, private MIOpen db, `OPENBLAS_NUM_THREADS=32`, `ulimit -c 0`, a timeout on every GPU run, `TMPDIR` in the job (overlayfs).
- Trap: the fleet guard refuses `python -m pip` unless the interpreter is spelled `$FLEET_VENV/bin/python`. `utils/timeit.sh` changes to the MOAT root, so wrap the build as `timeit.sh MONAI compile -- bash -c "cd <src> && ..."`.

### Commits (all `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, "Authored with Claude.", Test Plan, no Co-Authored-By; `prose.py` clean on each message; `jargon.py --port MONAI` clean)
- 0cf7b517 `Merge upstream dev (b4dce70e)` (finding 6, Jeff's question-1 ruling). Clean merge; the only shared file is `tests/test_utils.py` (upstream caches `has_cupy()` and drops `HAS_CUPY`, which nothing on the port uses). No upstream change dropped.
- eb139503 `[ROCm] Fall back to grid_sample when _C lacks the device's GPU target` (Jeff's ruling option (b); also finding 1, the docstring).
- a6493995 `[ROCm] Cover multi-frame 4:2:2 in the rocJPEG decode comparison` (finding 2).
- 476a0936 `[ROCm] State what the rocJPEG frame check requires of the scan` (finding 3).
- be44a64a `[ROCm] Use MONAI's spelling of "color" in the rocJPEG decoder` (upstream MONAI uses "color" in 36 files and "colour" in none; round 1 added it in 8 lines).
- 91bd2d0c `[ROCm] Document the GPU targets the ROCm extensions are built for` (installation.md, ROCm notes).

### The ROCm target check (eb139503)
- `setup.py`, inside the existing `BUILD_CUDA` branch: when `torch.utils.cpp_extension.IS_HIP_EXTENSION` is true and torch has `_get_rocm_arch_flags`, it calls that function with the same `extra_compile_args["nvcc"]` the build passes, takes the `--offload-arch=` values and defines `MONAI_ROCM_ARCH_LIST=<comma-separated>`. So the list is the build's own (PYTORCH_ROCM_ARCH, or the visible GPUs when unset), not a copy of its logic. Comma-separated because `;` would need shell quoting on every platform; the macro is stringified with a variadic `#__VA_ARGS__` so commas survive (checked with g++ and the SDK clang on `gfx90a,gfx942:sramecc+:xnack-,gfx9-4-generic,gfx1250-strict,gfx12-5-generic:xnack+`).
- `monai/csrc/ext.cpp`: `rocm_arch_list()` returns that string, or `""` when the macro is undefined.
- `monai/transforms/spatial/functional.py` `_compiled_unsupported()`: CPU unchanged (False). On ROCm (`torch.version.hip`): no `_C` or an older `_C` without `rocm_arch_list` -> False; empty list -> False (no information, the compiled path as before); otherwise True unless `_rocm_target_supported(gcnArchName, list)`. Match rule: processor equal, or the compiled target is a generic whose members include the device's processor; every feature the compiled target names (`xnack`, `sramecc`) must equal the device's setting; an unnamed feature matches either. Generic membership table from LLVM AMDGPUUsage "Generic Processors" (fetched 2026-12-21): gfx9-generic, gfx9-4-generic (gfx942, gfx950), gfx10-1-generic, gfx10-3-generic, gfx11-generic (incl. gfx1150-1154), gfx11-7-generic, gfx12-generic, gfx12-5-generic (gfx1250, gfx1251, gfx1260), gfx13-generic. A generic not in the table counts as not covering the device (fallback, correct results). The callers (`spatial_resample`, `Resample.__call__`, `Warp.forward`) were already written to use `grid_sample` when it returns True; they are unchanged.
- Hardware evidence on gfx942 (`agent_space/probe/fallback.py`: Resample bilinear/zeros on a 32x40 image vs a CPU `grid_sample` reference, counting `grid_pull`/`grid_sample` calls; `direct_pull.py` = the reviewer's direct `grid_pull` probe), each build `BUILD_MONAI=1 pip install --no-build-isolation --no-deps -v -e .` with the code object checked by `strings _C.so | grep amdgcn-amd-amdhsa--`:

  | PYTORCH_ROCM_ARCH | rocm_arch_list() | direct grid_pull (old decision) | `_compiled_unsupported` | Resample path | Resample vs reference |
  |---|---|---|---|---|---|
  | gfx90a | `gfx90a` | sum 0.0 vs 29.36, no error (twice) | True | grid_sample 1, grid_pull 0 | max diff 0 |
  | gfx942:xnack+ (device xnack-) | `gfx942:xnack+` | sum 0.0 vs 29.36, no error | True | grid_sample 1, grid_pull 0 | max diff 0 |
  | gfx9-4-generic | `gfx9-4-generic` | correct (max diff 6e-8) | False | grid_pull 1, grid_sample 0 | max diff 1.6e-6 |
  | gfx942 | `gfx942` | correct (max diff 6e-8) | False | grid_pull 1, grid_sample 0 | max diff 1.6e-6 |

  Before (the old ROCm decision, False, forced on the gfx90a build): Resample called `grid_pull` once and then raised `AcceleratorError: device kernel image is invalid` at the next tensor op inside Resample; the reviewer's direct `grid_pull` probe returns all zeros silently. So the missing-target failure is silent at the op and surfaces at whatever launches next. The xnack+ row confirms on hardware that a feature mismatch is a missing target (the runtime does not load it), and the generic row that gfx9-4-generic code runs on gfx942.
- Tests (`tests/transforms/test_spatial_gpu_support.py`, 5 -> 24 cases): `TestRocmCompiledTargets` patches `torch.version.hip`, `get_device_properties` and `sys.modules["monai._C"]`, so it runs on any host, GPU or not: 15 parameterized target cases (same target, other target, one of several, no prefix match gfx1200 vs gfx1201/gfx120, feature match, unnamed feature, feature mismatch, feature on a device without it, gfx9-4-generic on gfx942 and gfx950, generic feature mismatch, generic other family, gfx11-generic on gfx1151, gfx12-generic on gfx1201, unknown generic), empty list and missing function (False), CPU, a CUDA test asserting the ROCm list is never read when `torch.version.hip` is None, and a ROCm GPU test where a mocked list without the device makes Resample call `grid_sample` once (grid_pull patched to raise) and equal the native result, plus, when the real build covers the device, the compiled path runs once and agrees within 1e-4. The existing ROCm branches now expect the target comparison. With the gfx90a build: 24 passed (the compiled branch correctly not taken); with the gfx942 build: 24 passed.

### What changes in a CUDA build (setup.py and csrc are shared)
- `setup.py`: the new block runs only when `IS_HIP_EXTENSION` is true, which is `ROCM_HOME is not None and torch.version.hip is not None`; on a CUDA torch it is False, so no macro is defined and the compile flags are byte-identical to before. `MONAI_MAX_COMPUTE_CAPABILITY` handling untouched.
- `ext.cpp`: two preprocessor macros (`MONAI_STRINGIFY_IMPL`, `MONAI_STRINGIFY`) and one new binding, `monai._C.rocm_arch_list()`, which returns `""` on CUDA. Nothing else in csrc changes; no `.cu` file is touched.
- `functional.py`: the CUDA branch (`max_compute_capability` and the major >= 12 heuristic) is the upstream code unchanged; the ROCm branch is reached only when `torch.version.hip` is not None. Test `test_cuda_ignores_rocm_targets` pins that.
- Evidence here (no nvcc in this job, gfx942 fleet host): `ext.cpp` compiled with g++ `-std=c++20 -DWITH_CUDA` and no ROCm macro against the venv's torch headers, as a CUDA build's host compile does: clean. `cuda-not-validated: the real nvcc build (plan risk 14 and the CUDA-compile-before-presenting rule, since setup.py and csrc changed) and a CUDA GPU run of test_spatial_gpu_support.py, test_grid_pull.py and the plan's GDS/nvImageCodec list remain owed on the mi355 host before the port goes to Jeff.`

### Findings 2 and 3 (a6493995, 476a0936)
- color3d_jpeg_baseline.dcm is not in pydicom's bundled set (`get_testdata_file(..., download=False)` returns None); it is in pydicom's downloadable test data (the host cache `~/.pydicom/data` already had it). The sample loop now calls `get_testdata_file(filename)` (bundled files are still found locally) inside MONAI's `skip_if_downloading_fails()`, and color3d is the last sample so a failed download cannot hide the others. Measured: 120 frames, all on the GPU, max 18, mean 0.0589 (bounds 80 / 3.0), matching the review.
- Frame-check docstring now says: a single scan; a scan header, at least one byte of entropy-coded data and an end-of-image marker; the entropy-coded length is not checked, so a truncated scan decodes without an error into a wrong image, as with libjpeg.

### Tests at head 91bd2d0c (gfx942, `_C` built for gfx942 from eb139503; later commits touch no build input)
- Plan test list 1 (compiled path): **686 passed, 0 skipped, 0 failed** (141 s). Round 1 had 691: upstream 30d3b8b9 (#9361, in the merge) cut `test_resample_backends.py` from 72 to 48 cases and this round adds 19 to `test_spatial_gpu_support.py` (per-file `--collect-only` diff against 588f5527 shows only those two files).
- Plan test list 2 (F1/F2): **98 passed, 8 skipped, 0 failed**; skips as round 1 (5 + 2 nvImageCodec absent, 1 Kvikio cross-backend). `MONAI_DICOM_READER=rocjpeg` on the rocJPEG tests: 18 passed. `torch.cuda.gds.is_available()` True, temp filesystem overlayfs (hipFile compatibility path).
- Unit modules the merge touched (`git diff --name-only 588f5527 0cf7b517` test modules outside `tests/integration`, plus the tests of the changed library modules, `test_pathology_he_stain*.py` and `test_unified_focal_loss.py`; 39 files incl. the HEDJitter, ContrastiveLoss, cast/to_*, resample_to_match, orientation, rotate, inverse, ITK bridge, MLflow, Decathlon/MedNIST dataset and cuCIM modules): `python -m pytest -v -rs -p no:cacheprovider <files>`, stdin from `/dev/null` (`test_config_parser.py::test_pdb` otherwise stops at a Pdb prompt). In total **1040 passed, 180 skipped, 0 failed** over three runs: 373 passed + 3 skipped before `test_inverse.py` (first run, stopped there, see the trap below), 430 passed + 176 skipped after it, and `test_inverse.py` plus MLflow `test_dataset_tracking` on their own, 237 passed + 1 skipped. Skips: cuCIM/hipCIM absent on this 3.11 venv (most of the 176, `test_wsireader.py`, `test_*cucim*`), 2 `_dist` cases (one GPU), DAF3D script, `test_fail` (requires spawn). The 10 ERRORs are not tests: pytest collects helpers that the modules import (`tests/test_utils.py` `test_script_save`/`test_pretrained_networks`/`test_onnx_save`/`test_local_inversion`, `test_resampler_lazy`), which fail with `fixture 'resampler'/'invertible_xform' not found`; upstream runs these modules through `tests/runner.py` (unittest), where they are not collected.
- **Environment trap (DataLoader hang):** with `TMPDIR` set to the job's `agent_space/tmp` (a long path), `test_inverse_inferred_seg_0` hung for over 20 minutes under pytest and under `unittest`. A faulthandler dump showed the DataLoader workers failing to send a tensor with `OSError: AF_UNIX path too long` (`multiprocessing.resource_sharer` binds a socket under `TMPDIR`) and the main process waiting forever. With `TMPDIR=/tmp/p2monai` the module passes in 77 s, and MLflow `test_dataset_tracking`, which the 2026-12-21 review saw hang "at head and at base alike", passes too, so that hang was very likely the same trap, not upstream.

### PR-preparation squash list (commit messages only; the files are fixed by the commits above)
- 01a1f438, Test Plan (finding 4): the rocPyDecode `cmake` line needs `-DROCM_PATH=$(rocm-sdk path --root)` and `-DPython3_EXECUTABLE=$(which python)`, as installation.md has it; as written it fails on the pip SDK without `/opt/rocm`.
- 01a1f438, line 10 (finding 5): put `rocm[libraries,devel]` in backticks (`prose.py` flags it).
- bc666e12 (finding 1): drop the "fails loudly with 'no kernel image is available'" rationale; a missing target returns wrong values, and eb139503 replaces the decision.
- 01a1f438 (findings 2 and 3): "4:2:2 within 1" is wrong (replicated chroma, color3d up to 18); "one complete scan" should say a scan with entropy-coded data and an end-of-image marker.
- 01a1f438 and a6493995: "colour" -> "color" (MONAI's spelling).
- The squash must keep the DCO sign-off on every resulting commit.

### What the review must check
1. eb139503 against Jeff's ruling: the list comes from the build (`_get_rocm_arch_flags` with the build's own nvcc args), not hard-coded; feature-suffixed and generic targets; the conservative choice for an unknown generic; that an empty list or an older `_C` keeps the compiled path (no information, the prior behavior) and whether that is acceptable.
2. The CUDA-side scope above: no new flag or macro on CUDA, one new binding returning `""`, CUDA branch of `_compiled_unsupported` byte-identical to upstream. The real nvcc compile and a CUDA GPU run are still owed (cuda-not-validated line above).
3. `setup.py` calls torch's private `_get_rocm_arch_flags`; it is looked up with `getattr`, so a torch without it records nothing rather than failing. Judge whether a private helper is acceptable upstream or whether the arch list should be passed explicitly in `extra_compile_args` instead.
4. The direct `_C` ops outside the resample check (`monai.networks.layers` `grid_pull`/`grid_push`/`grid_count`/`grid_grad` called directly, `BilateralFilter`, `PHLFilter`, `TrainableBilateralFilter`, `LLTM`) still run on a build without the device's target and return wrong values silently, as on CUDA upstream. Not in the ruling's scope; see question 1 below.
5. The test changes: `TestRocmCompiledTargets` runs on CPU-only hosts; the GPU fallback test; the updated ROCm branches; the color3d sample download path.
6. Merge 0cf7b517: textually clean, no upstream change dropped; merge-touched unit modules above.
7. Plan test lists 1 and 2 at the new head, the numbers above.

### Questions for Jeff (one per item, each with a recommendation)
1. Direct `_C` ops on a ROCm build without the device's target (grid_pull and the filters called directly, outside Resample/Warp) still return wrong values silently, exactly as upstream does on CUDA for an sm missing from the build. Recommendation: leave them as upstream has them in this port (the ruling scoped the resample check, and an equivalent CUDA fix would be a separate upstream change); record it in the PR body as a known limitation and offer a follow-up that makes the extension raise when `rocm_arch_list()` lacks the device.
2. The real nvcc compile and CUDA GPU run (setup.py and ext.cpp changed). Recommendation: dispatch it to the mi355 host before the port is presented, with `BUILD_MONAI=1 pip install --no-build-isolation -e .` against a CUDA torch, then `pytest tests/transforms/test_spatial_gpu_support.py tests/networks/layers/test_grid_pull.py` and the plan's GDS/nvImageCodec list; this job could only run the host-compiler proxy.

## Lesson for moat-porting: keep TMPDIR short in a fleet job, or DataLoader workers hang
For the "Fleet hosts" section. A fleet job directory path is long (`/var/lib/jenkins/fleet/jobs/<host>-<date>-<time>-<name>-prompt/...`). Pointing `TMPDIR` into it makes Python's `multiprocessing` resource sharer exceed the 108-byte AF_UNIX socket path limit when a torch DataLoader worker (fork, `num_workers>0`) sends a tensor: the worker's feeder thread logs `OSError: AF_UNIX path too long` to stderr and the main process waits on the queue forever, with no test failure and no timeout. Symptom: a test with `num_workers=2` stops at 0% progress while the main process shows CPU and the workers sit in `do_poll`. Use a short private directory such as `/tmp/<job-tag>` for `TMPDIR` (and delete it at the end). (MONAI porter round 2, gfx942; explains the MLflow `test_dataset_tracking` hang of the 2026-12-21 review)

## Review 2026-12-21 round 2 (reviewer, linux-gfx942): review-passed at 91bd2d0c

Scope: `588f5527..91bd2d0c` on `moat-port`, with the pr-review skill. The merge is reviewed separately from our commits:
- Upstream part, merge 0cf7b517 of upstream `dev` b4dce70e: https://github.com/AMD-Ecosystem/MONAI/compare/f300d3def29b...b4dce70e165d (the 5 upstream commits), and the merge as applied: https://github.com/AMD-Ecosystem/MONAI/compare/588f5527e0c9...0cf7b5178da2
- Our commits eb139503, a6493995, 476a0936, be44a64a, 91bd2d0c: https://github.com/AMD-Ecosystem/MONAI/compare/0cf7b5178da2...91bd2d0c65a2

A child agent fact-checked the one finding and tried to break the claims below. It confirmed the finding and found no new defect. There is no finding in code, tests or docs. The one finding is in an already-pushed commit message, so it goes on the squash list and does not block. Verdict: review-passed at 91bd2d0c.

### Environment
- The porter job's venv (mi300c-20261221-133037) was copied with `cp -al` into this job's `$FLEET_VENV`; the dispatcher's venv was set aside.
- The 158 text files naming the porter job were rewritten with `sed -i` (new inode, so the porter's files are untouched) and `__pycache__` was dropped. Afterwards, `grep -rl` for the porter and round-1 reviewer job ids over the venv (binaries included) found 0 files, and the editable `.pth`/finder points at this job's clone.
- Fresh fork clone in this job (`--reference ... --dissociate`), `protect-fork MONAI`, and a local `dev` branch at b4dce70e.
- rocPyDecode 8f3f715 was rebuilt in this job with the installation-doc commands.
- Torch 2.15.0+rocm10.2.0, HIP 7.17.26434, MI300X `gfx942:sramecc+:xnack-`, `HIP_VISIBLE_DEVICES` as pinned.
- Test env as the porter's: `LD_PRELOAD=<devel>/lib/libamdhip64.so`, `PYTHONPATH=<src>:<rocpyjpeg>/lib`, `ROCM_PATH`/`LIBVA_DRIVERS_PATH` unset, private MIOpen db, `OPENBLAS_NUM_THREADS=32`, `TMPDIR=/tmp/r2monai` (short, per the porter's lesson), `ulimit -c 0`, and a timeout on every GPU run.

### Missing-target detection (eb139503), run on hardware
`monai._C` was built four times in this job with `PYTORCH_ROCM_ARCH=<x> BUILD_MONAI=1 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -v -e .`. Each build has one code object (`strings _C.so | grep amdgcn-amd-amdhsa--`), and its build log carries `-DMONAI_ROCM_ARCH_LIST=<x>`.

The probe (`r2_fallback.py`) runs Resample, SpatialResample (affine) and Warp (3-D DDF) on the GPU, counts `grid_pull`/`grid_sample` calls, and compares against the native GPU path (`USE_COMPILED` patched False) exactly and against the CPU.

| build | `rocm_arch_list()` | `_compiled_unsupported` | Resample / SpatialResample / Warp calls | vs native GPU | direct `grid_pull` (old decision) |
|---|---|---|---|---|---|
| gfx90a | `gfx90a` | True | grid_sample 1, grid_pull 0 (each) | exact (`torch.equal`) for all three | sum 0.0 vs 29.36, no error |
| gfx942:xnack+ | `gfx942:xnack+` | True | grid_sample 1, grid_pull 0 (each) | exact for all three | sum 0.0 vs 29.36, no error |
| gfx9-4-generic | `gfx9-4-generic` | False | grid_pull 1, grid_sample 0 (each) | max 1.6e-6 / 0 / 9e-7 | correct (6e-8) |
| gfx942 | `gfx942` | False | grid_pull 1, grid_sample 0 (each) | max 1.6e-6 / 0 / 9e-7 | correct (6e-8) |

- After the fallback runs, the next kernel launch is fine: no invalid code object was ever launched.
- `test_spatial_gpu_support.py`: 24 passed with each of the gfx90a, gfx942:xnack+ and gfx942 builds.
- With `HIP_VISIBLE_DEVICES=-1`: 22 passed and 2 GPU tests skipped, with and without `BUILD_MONAI`. So `TestRocmCompiledTargets` runs on a host with no GPU.

### setup.py and the arch list, run
`get_extensions()` was run from setup.py with `setup()` stubbed (`setup_macros.py`):
- `PYTORCH_ROCM_ARCH="gfx942;gfx90a"`: `MONAI_ROCM_ARCH_LIST=gfx942,gfx90a`, and the nvcc args stay `[]`.
- `PYTORCH_ROCM_ARCH` unset: `gfx942`, the visible GPU with its features stripped, as torch does.
- No visible GPU, with and without `FORCE_CUDA=1`: no macro. This is the empty-list case, which keeps the compiled path.
- `_get_rocm_arch_flags` deleted from torch: no macro, and the build is otherwise unchanged.
- A faked CUDA torch (`IS_HIP_EXTENSION=False`): macros `AT_PARALLEL_OPENMP, MONAI_TORCH_VERSION, WITH_CUDA`, the same as upstream.

Torch's helper reads the same `extra_compile_args["nvcc"]` list in both build paths (`cpp_extension.py` :966 and :1041). It exists in pytorch since 616beb14 (2020-02, v1.5.0), and MONAI requires `torch>=2.12.1`, so the `getattr` fallback is never reached on a supported torch.

### CUDA side, run
- The CUDA branch of `_compiled_unsupported` is unchanged from upstream b4dce70e: the diff only inserts the `torch.version.hip` block after the CPU return.
- `ext.cpp` at 91bd2d0c and at b4dce70e was compiled as a CUDA build's host compile does (g++ `-std=c++20 -c -DWITH_CUDA -DMONAI_TORCH_VERSION=21500 -DTORCH_EXTENSION_NAME=_C`, torch and Python includes, no ROCm macro): 0 errors for both.
- With `-E`, the new binding preprocesses to `return std::string();` without the macro, and to `"gfx90a,gfx942:sramecc+:xnack-,gfx9-4-generic"` with it.
- The real nvcc build and a CUDA GPU run are still owed on the mi355 host (porter's cuda-not-validated line).

### Findings 1-3 and the new 4:2:2 sample
- 1: the functional.py docstring now states the real behavior: zeros, an error only at a later launch, and the target comparison.
- 2: the test comment describes chroma replication for both subsampled modes. `color3d_jpeg_baseline.dcm` (pydicom download set, not bundled) is in `SAMPLES` with (80, 3.0), the bounds of the other subsampled streams; measured max 18, mean 0.059 in round 1 and in the porter's round.
- 3: the frame-check docstring says what is checked; the child agent matched it to the code.
- Downloads blocked (proxy to 127.0.0.1:9, empty `HOME`): the integration test skips color3d only ("not available from pydicom"); pydicom returns None rather than raising. Under pytest 7.3.2, a failing subtest is still reported when a later subtest skips (checked with a toy test), so putting color3d last hides nothing.

### Merge 0cf7b517
- `git merge-tree --write-tree 588f5527 b4dce70e` gives tree f9e3f3da, which is exactly the merge commit's tree. No hand resolution, and nothing dropped.
- `b4dce70e..0cf7b517` touches the same files as `f300d3de..588f5527`, and `588f5527..0cf7b517` the same 47 files as `f300d3de..b4dce70e`. For each of the 47, the added and removed lines are identical.
- Spot check of merged modules (HEDJitter, ContrastiveLoss, to_cupy): 118 passed; the 4 errors are `tests/test_utils.py` helpers collected as tests when the file is named directly.

### be44a64a and 91bd2d0c
- be44a64a changes only comments, a docstring, one test comment and the label string `"4:2:0 colour"`, which is used only in a reason message. Normalizing the spelling leaves the diff empty, and `git grep -i colour` is empty at head.
- The installation note matches setup.py and torch: `PYTORCH_ROCM_ARCH`, otherwise the GPUs visible at build time, and the grid_sample fallback for Resample/spatial_resample/Warp.
- Considered and not raised: a device covered by a compiled generic target is literally "not among" the named targets yet uses the compiled kernels, which reads naturally as covered.
- The note does not mention the direct `_C` ops; see question 1 below.

### Plan test lists at 91bd2d0c (gfx942 build)
- List 1: **686 passed, 0 skipped, 0 failed** (119.6 s).
- List 2: **98 passed, 8 skipped, 0 failed**. The skips are 5 + 2 nvImageCodec absent and 1 Kvikio cross-backend.
- `MONAI_DICOM_READER=rocjpeg` rocJPEG tests: **18 passed**.
- `torch.cuda.gds.is_available()` is True, and the temp filesystem is overlayfs.
- These match the porter.

### Hygiene
- Titles are 29 to 69 characters, and each `[ROCm]` prefix is earned.
- Every commit has `Signed-off-by: Jeff Daily <jeff.daily@amd.com>` and "Authored with Claude.", with no Co-Authored-By.
- `jargon.py --port MONAI` is clean, and `prose.py` is clean on all six messages.

### Commit Hygiene (squash list only, not blocking)
1. eb139503, Test Plan: "with the reviewer's direct grid_pull probe and a Resample comparison against a CPU grid_sample reference" gives no command or code for either probe, so the check cannot be reproduced from the message. Replace it with a short fenced `python -c` probe, or name `tests/transforms/test_spatial_gpu_support.py::TestRocmCompiledTargets::test_resample_falls_back_on_missing_target` as the reproducible form. Added to the PR-preparation squash list beside the porter's items, which stand: 01a1f438 Test Plan cmake flags, `rocm[libraries,devel]` backticks, the bc666e12 rationale, the 01a1f438 4:2:2 and "complete scan" claims, "colour" in 01a1f438 and a6493995, and the DCO sign-off on every squashed commit.

### Porter's questions (reviewer's view)
- (1) Empty list or an older `_C` keeps the compiled path: acceptable.
  - On a supported torch the list is empty only when no GPU is visible and `PYTORCH_ROCM_ARCH` is unset (measured: no macro), or when someone passes their own `--offload-arch` flags.
  - Falling back in that case would slow every such build for no evidence of a mismatch.
- (2) Torch's private `_get_rocm_arch_flags`: keep it.
  - It is what the build itself calls on the same arguments, so the list cannot drift from the compiled code objects.
  - It has existed unchanged in name since torch 1.5, and the `getattr` guard degrades to the prior behavior.
  - Passing `--offload-arch` explicitly would mean re-implementing torch's `PYTORCH_ROCM_ARCH`/visible-GPU logic in setup.py, and that copy can diverge.
  - Say this in one line of the PR body so the upstream reviewer sees it was a choice.
- (3) Direct `_C` ops on a missing target (and the nvcc question): see the questions for Jeff below.

### Questions for Jeff (one per item, each with a recommendation)
1. The direct `_C` ops still give silent wrong results on a ROCm build without the device's target. These are `grid_pull`/`grid_push`/`grid_count`/`grid_grad` called directly, plus the bilateral, PHL and trainable filters. Upstream has the same behavior on CUDA for a missing sm.
   - Recommendation: agree with the porter. Ship as the ruling scoped it (resample/Warp check only), and name the limitation in the PR body.
   - Then offer the upstream maintainers a follow-up that raises in those ops when `rocm_arch_list()` lacks the device. That one check would cover all of them, and it is a separate behavior change they should choose.
2. The nvcc compile and CUDA GPU run are owed because setup.py and `ext.cpp` changed.
   - Recommendation: dispatch it to the mi355 host before the port is presented, as the porter wrote: `BUILD_MONAI=1 pip install --no-build-isolation -e .` against a CUDA torch, then `test_spatial_gpu_support.py`, `test_grid_pull.py` and the plan's GDS/nvImageCodec list.
   - This review could only run the host-compiler proxy.

## CUDA 12.8 compile check at 91bd2d0c (2026-12-21, linux-gfx950)

CUDA no-regression check (plan risk 14; porter round 2 question 2) on the mi355 fleet host: real nvcc, no NVIDIA GPU. Fork `moat-port` head 91bd2d0c65a2fac0ebb6c446386c4c111c35e149 against upstream `dev` b4dce70e165dc33e060ce2cda02e16c9c87b2249 (an ancestor of the head). No work lock taken, no state changed, nothing pushed to the fork. Result: the CUDA build compiles at both commits, and its only difference is the new `rocm_arch_list` binding. `_compiled_unsupported()` takes upstream's CUDA branch unchanged.

### Environment
- nvcc 12.8 V12.8.93 (`/usr/local/cuda-12.8`, `CUDA_HOME` set to it), host compiler g++ 13.3.0 (Ubuntu 24.04), Python 3.11.17 job venv, `MAX_JOBS=128` (physical cores), `ulimit -c 0`, `PYTHONPATH` unset for builds.
- Torch choice: no CUDA 12.8 wheel satisfies MONAI's `torch>=2.12.1` (`pyproject.toml` dependencies and build-system), because the cu128 index stops at 2.11.0+cu128 (cu129 stops at 2.13.0; cu126 and cu130 have 2.14.1; cu132 has 2.16.0). So two configurations were run, with identical conclusions:
  - A: `torch==2.11.0+cu128` (exact toolkit match; below MONAI's floor, so the build used `--no-deps`, otherwise pip would replace torch from PyPI).
  - B: `torch==2.14.1+cu126` (newest CUDA-12 wheel meeting the floor). Here the requested command ran exactly as written, `BUILD_MONAI=1 pip install --no-build-isolation -v -e .` (pip: "Requirement already satisfied: torch>=2.12.1 ... (2.14.1)"). torch warns "detected CUDA version (12.8) has a minor version mismatch with the version that was used to compile PyTorch (12.6)".
- `FORCE_CUDA=1` is needed on a host without an NVIDIA GPU (setup.py builds CUDA when `FORCE_CUDA` or `torch.cuda.is_available()`; unchanged upstream logic). `torch.version.hip` None, `cpp_extension.IS_HIP_EXTENSION` False in both configurations.
- Test deps added to the venv: parameterized 0.9.0, nibabel, einops, pydicom, pytest-timeout; NumPy moved to 2.4.6, so scipy 1.17.1, scikit-image 0.26.0, pandas 3.1.2 and PyWavelets 1.9.0 were upgraded (the venv's seeded NumPy-1 builds fail to import).

### Builds (`TORCH_CUDA_ARCH_LIST="8.0;9.0;10.0;12.0+PTX"`)
- `BUILD_MONAI=1 FORCE_CUDA=1 pip install --no-build-isolation -v -e .` at both commits in both configurations: rc 0, `BUILD_MONAI_CPP=True, BUILD_MONAI_CUDA=True`, 23 ninja steps (14 host `.cpp` through g++, 9 `.cu` through `/usr/local/cuda-12.8/bin/nvcc`), about 3 minutes each.
- nvcc flags (A): `-DAT_PARALLEL_OPENMP=1 -DMONAI_TORCH_VERSION=21100 -DWITH_CUDA -DMONAI_MAX_COMPUTE_CAPABILITY=1200 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_100,code=sm_100 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_120,code=compute_120 -std=c++17`. No `MONAI_ROCM_ARCH_LIST` anywhere in the build.
- Command lines: the 23 compile and link commands from the pip logs, with temp and worktree paths normalized, are identical between b4dce70e and 91bd2d0c in A and in B. Both commits were also built with `python setup.py build_ext --inplace --build-temp <fixed dir>` from the same checkout path, to keep the objects: `build.ninja` is byte-identical between the commits (A and B).
- Warnings: identical multisets between the commits. A: 2 `-Wstringop-overflow` (`__builtin_memset`, glibc `string_fortified.h`) and 4 pybind11 `-Wattributes` visibility warnings, plus setuptools' editable-install notice. B adds 280 nvcc `warning #3189-D: "module" is parsed as an identifier` from the torch 2.14.1 headers, at both commits. None names a line the port changed.
- Objects: all 14 host objects except `ext.o` are byte-identical between the commits. The 9 `.cu` objects differ as files, and so do they between two builds of the unchanged base (b4dce70e built twice: 9 of 9 differ), because nvcc embeds per-run ids in internal and anonymous-namespace names. With those ids normalized, `cuobjdump -ptx` is identical for all 9 objects in A and B. Kernel machine code (`.text.*` section bytes of every embedded cubin, extracted with `cuobjdump -xelf all`, names normalized; `nvdisasm` is not in this toolkit install): B 36 of 36 cubins identical; A 34 of 36, the two others `permutohedral_cuda` sm_80 (15 of 1900 kernels) and sm_90 (17 of 1900), where the base rebuilt against itself also differs (sm_90: 190 of 1900 kernels), so that is ptxas run-to-run variation over identical PTX, not the port.
- `ext.o` (A): 10 defined symbols added and 6 removed, all pybind11 `cpp_function::initialize<pybind11_init__C(...)::{lambda()#N}...>` instantiations plus `.LC` string-literal labels: the new lambda #2 returns `std::string`, and the existing `max_compute_capability` and `compiled_with_cuda` lambdas are renumbered #3 and #4.
- Exported dynamic symbols of `monai/_C.so` (`nm -D --defined-only`): identical between the commits, A 5343, B 5463.
- Module contents (each `_C.so` loaded directly): b4dce70e 43 names, 91bd2d0c 44; the only addition is `rocm_arch_list`. At 91bd2d0c: `compiled_with_cuda()` 1, `max_compute_capability()` 1200, `rocm_arch_list()` `''`.

### TORCH_CUDA_ARCH_LIST handling
- The `MONAI_MAX_COMPUTE_CAPABILITY` block in setup.py is unchanged by the port: the list above gives `-DMONAI_MAX_COMPUTE_CAPABILITY=1200` at both commits, and the new ROCm block is skipped because `IS_HIP_EXTENSION` is False.
- With `TORCH_CUDA_ARCH_LIST` unset on this GPU-less host, the build fails identically at both commits inside torch's `_get_cuda_arch_flags` (`arch_list[-1] += '+PTX'`, `IndexError: list index out of range`, no visible devices). That is torch behavior, not MONAI's; a CUDA build without a GPU must set the list.

### GMM JIT extension (`monai/_extensions`, unchanged between the commits)
- `load_module('gmm', {'CHANNEL_COUNT': 1, 'MIXTURE_COUNT': 2, 'MIXTURE_SIZE': 3})` with `TORCH_EXTENSIONS_DIR` inside the job directory and `torch.cuda.is_available` mocked True, so `gmm_cuda.cu` goes through nvcc: builds and imports (`apply`, `init`, `learn`), 7.3 s (A), 8.9 s (B), no nvcc warning.
- Unmocked (as on a real CPU-only host), the CPU build compiles but fails to import with `undefined symbol: _Z10apply_cudaPKfS0_Pfjj`: upstream `gmm.cpp` always references the CUDA entry. Pre-existing upstream behavior; `test_gmm.py` skips without CUDA.

### `_compiled_unsupported()` on CUDA
- Read: at 91bd2d0c the function returns False for a non-CUDA device, then enters the new block only when `torch.version.hip is not None`; the remaining text (the `max_compute_capability` lookup, the `major >= 12` heuristic and the `except (ImportError, AttributeError)` fallback) is character-identical to the whole upstream body after the CPU check (checked with `ast` source extraction).
- Run: both versions of the function were executed on the CUDA torch (`torch.version.hip` None) with `torch.cuda.get_device_properties` mocked as sm_75, sm_80, sm_86, sm_90, sm_100, sm_120 and sm_121, against five `monai._C` variants: the real built extension (max 1200), a stub with max 900, a stub with max 0, a stub without `max_compute_capability`, and no `_C` (ImportError). The stubs' `rocm_arch_list` raises if called. 35 of 35 decisions are equal at both commits (for example max 1200: True only on sm_121; max 900: True on sm_100 and later; max 0, no function or no `_C`: True on sm_120 and sm_121), and `rocm_arch_list` was never called. A CPU device returns False at both. Same result in A and B.

### CPU-only tests that import the extension
`BUILD_MONAI=1 PYTHONPATH=<worktree> python -m pytest -v -rs -p no:cacheprovider --timeout 900 tests/transforms/test_spatial_gpu_support.py tests/networks/layers/test_grid_pull.py tests/networks/layers/filtering tests/networks/layers/test_gmm.py tests/networks/layers/test_lltm.py tests/utils/test_enum_bound_interp.py tests/networks/blocks/warp tests/transforms/test_resampler.py tests/transforms/test_resample_backends.py tests/transforms/functional/test_resample.py tests/transforms/test_crop_foreground.py tests/transforms/test_rand_rotate.py tests/transforms/test_rand_rotated.py tests/transforms/test_rand_zoom.py tests/transforms/test_rand_zoomd.py tests/transforms/test_rotate.py tests/transforms/test_rotated.py tests/transforms/test_spacing.py tests/transforms/test_zoomd.py` (every test module that names `monai._C`, `USE_COMPILED`, `grid_pull`, the filters, LLTM or `load_module`, plus plan test list 1), each commit against its own built `_C.so`:

| commit | A (2.11.0+cu128) | B (2.14.1+cu126) |
|---|---|---|
| b4dce70e | 632 passed, 149 skipped, 0 failed | 632 passed, 149 skipped, 0 failed |
| 91bd2d0c | 650 passed, 150 skipped, 0 failed | 650 passed, 150 skipped, 0 failed |

- Per-file difference: only `test_spatial_gpu_support.py` (4 passed + 1 skipped -> 22 passed + 2 skipped): the 15 `TestRocmCompiledTargets` target cases, `test_cpu_device`, `test_no_recorded_targets` and `test_cuda_ignores_rocm_targets` pass; `test_resample_falls_back_on_missing_target` skips ("requires ROCm and monai._C"); `test_cuda_device_detection` skips at both ("CUDA not available").
- 15 ERRORs at both commits are not tests: pytest collects helpers that `test_resample_backends.py`-style modules import (`fixture 'resampler' not found`, 8; `fixture 'invertible_xform' not found`, 7), as recorded in porter round 2.
- Skips (identical at both apart from the one above): CUDA-only filter cases (bilateral approx/precise, PHL, trainable bilateral and joint bilateral, GMM), the compiled-mode skips in the rotate tests, and `test_warp.py` without ITK.

### cuda-not-validated
`cuda-not-validated: GPU execution on CUDA was not run (no NVIDIA GPU on the mi355 host); this check covers the nvcc build, object and symbol comparison, the mocked decision and the CPU-only tests.` A later NVIDIA run must cover, at the then-current head, with this build and kvikio installed:
- `tests/transforms/test_spatial_gpu_support.py`
- `tests/networks/layers/test_grid_pull.py`
- `tests/data/test_gdsdataset.py`
- `tests/transforms/test_load_image.py`
- `tests/data/test_nvimgcodec_pydicom_reader.py` (with `nvidia-nvimgcodec` installed)
- `tests/data/test_init_reader.py` (its `to_gpu` gate changed with F2, plan F2 tests)
## Validation 2026-12-22 (validator, linux-gfx942): head 91bd2d0c

### Pretrained-weight licence table (Jeff's ruling of 2026-12-21), written before any weight was loaded
Sources were read from the test modules and the model code at 91bd2d0c; licences from the GitHub repository licence field (`gh api repos/<r> --jq .license.spdx_id`, read-only) and the Hugging Face dataset/model cards (anonymous API, no token). "Commercial use" means the licence of the weight file as published permits it; a weight is allowed only if the ruling names its source and the licence is recorded here.

| module | weights it loads | source URL | licence | commercial use | verdict |
|---|---|---|---|---|---|
| test_ahnet | torchvision ResNet50 IMAGENET1K_V1 (AHNet `pretrained=True` -> FCN) | https://download.pytorch.org/models/ (pytorch/vision) | BSD-3-Clause | yes | allowed (torchvision) |
| test_densenet | torchvision densenet121 (`weights="DEFAULT"`) and MONAI DenseNet `pretrained=True` from the same torchvision URL | https://download.pytorch.org/models/densenet121-a639ec97.pth | BSD-3-Clause | yes | allowed (torchvision) |
| test_milmodel | torchvision ResNet50 IMAGENET1K_V1 (MILModel default `pretrained=True`) | download.pytorch.org (pytorch/vision) | BSD-3-Clause | yes | allowed (torchvision) |
| test_torchvision_fc_model | torchvision resnet18, inception_v3 IMAGENET1K_V1 | download.pytorch.org (pytorch/vision) | BSD-3-Clause | yes | allowed (torchvision) |
| test_efficientnet | EfficientNet b0-b7 and adv-prop weights | https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/ | Apache-2.0 | yes | allowed (lukemelas) |
| test_transchex | `bert-base-uncased` (`transformers.utils.cached_file`) | https://huggingface.co/google-bert/bert-base-uncased | Apache-2.0 (model card) | yes | allowed |
| test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer | `autoencoderkl.pth` (68 KB), `controlnet.pth` (1.6 MB), `diffusion_model_unet.pth` (215 KB), `decoder_only_transformer.pth` (29 KB): small state-dict fixtures for MONAI's old-checkpoint loading tests (GenerativeModels, Apache-2.0) | https://huggingface.co/datasets/MONAI/testing_data (uploaded from MONAI-extra-test-data) | Apache-2.0 (dataset card) | yes | allowed (MONAI-authored testing_data) |
| test_hovernet | none: every case builds HoVerNet with `pretrained_url=None` | - | - | - | no weights; re-enabled |
| test_perceptual, test_perceptual_lpips | none: `download_url` and the torchvision factories are patched (`weights=None`), checkpoints are written by the test | - | - | - | no weights; re-enabled |
| test_bundle_push_to_hf_hub | none: `HfApi.create_repo/upload_folder/create_tag` are mocked | - | - | - | no weights; re-enabled |
| test_mmar_download | none: `_get_all_ngc_models` and `download_and_extract` are patched in every download test | - | - | - | no weights; re-enabled |
| test_flexible_unet | lukemelas EfficientNet (allowed) and MedicalNet ResNet10 for the ResNet backbone (`ResNetFeatures(pretrained=True)`) | huggingface.co/TencentMedicalNet/MedicalNet-Resnet10 | Tencent/MedicalNet: NOASSERTION | unverified | excluded (TencentMedicalNet) |
| test_resnet | MedicalNet ResNet10/18/... | huggingface.co/TencentMedicalNet | NOASSERTION | unverified | excluded |
| test_perceptual_loss | RadImageNet ResNet50 and MedicalNet ResNet10/50 via torch.hub `Warvito/radimagenet-models`, `Warvito/MedicalNet-models`; LPIPS calibration | github.com/Warvito (code Apache-2.0; weights from RadImageNet and Tencent) | weight terms not recorded | unverified | excluded (RadImageNet, MedicalNet) |
| test_senet | Cadene SENet154 / SE-ResNet / SE-ResNeXt ImageNet weights, re-hosted in MONAI/testing_data | huggingface.co/datasets/MONAI/testing_data (`senet154-c7b49a05.pth` ...) | code BSD-3-Clause (Cadene/pretrained-models.pytorch); not MONAI-authored, weight terms not recorded | unverified | excluded (Cadene SENet) |
| test_swin_unetr | `ssl_pretrained_weights.pth` (754 MB), Swin UNETR self-supervised weights | huggingface.co/datasets/MONAI/testing_data (from Project-MONAI/research-contributions, Apache-2.0) | Apache-2.0 card, but trained on public CT collections whose terms are not verified here | unverified | excluded (not confirmed per file) |
| test_text_encoding | CLIP text embedding `clip_encoding_universal_model_32` | CLIP-Driven-Universal-Model release | not recorded | unverified | excluded (CLIP, by ruling) |
| test_bundle_download | MONAI bundles (`test_bundle` from MONAI-extra-test-data and `monai-test/test_bundle` on HF) and the NGC `brats_mri_segmentation` bundle | GitHub releases, Hugging Face, api.ngc.nvidia.com | per bundle | excluded by ruling | excluded (bundles, NGC) |

Re-enabled (run with network): test_ahnet, test_densenet, test_milmodel, test_torchvision_fc_model, test_efficientnet, test_transchex, test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer. Re-enabled with no weights (run with downloads blocked, so a missed download fails instead of fetching): test_hovernet, test_perceptual, test_perceptual_lpips, test_bundle_push_to_hf_hub, test_mmar_download. Untested with their pretrained weights (run with downloads blocked, non-pretrained cases only): test_flexible_unet, test_resnet, test_perceptual_loss, test_senet, test_swin_unetr, test_text_encoding, test_bundle_download. For Jeff: ssl_pretrained_weights and the SENet files sit in MONAI's own Apache-2.0 testing_data dataset, so if he rules that the card covers them, test_senet and test_swin_unetr can join the allowed set.

### Verdict: validation-failed at 91bd2d0c (one port test defect: the Grad-CAM determinism fix, 588f5527)
Everything else on gfx942 passes or is classified as upstream or environment with evidence below. The one port failure is in a test the port changed, and it shows up only in the full unit run.

### Environment (this job, mi300b, built fresh: no venv copied from an earlier job)
- New job venv on **Python 3.12.3** (`uv venv --python /usr/bin/python3.12 --seed $FLEET_VENV`; the dispatcher's 3.11 venv set aside as `venv.dispatcher-py311`; `python3.12 -m venv` fails here because ensurepip is missing). Python 3.12 makes `amd-hipcim` installable, so this is the first gfx942 run of the cuCIM/hipCIM paths.
- TheRock ROCm 10.2.0 from `https://stable.repo.amd.com/rocm/whl-next/`: `rocm[libraries,devel,device-gfx942]==10.2.0`, `torch[device-gfx942]==2.15.0+rocm10.2.0`, `torchvision[device-gfx942]` 0.29.2+rocm10.2.0, triton 3.9.0+git0a6e13e6.rocm10.2.0; HIP 7.17.26434; `torch.cuda.gds.is_available()` True. MI300X `gfx942:sramecc+:xnack-`, `HIP_VISIBLE_DEVICES` as pinned.
- Deps: `print_dependencies.py build-system` + `all_amd testing` (amd-hipcim kept) with `--extra-index-url https://pypi.amd.com/rocm-10.0.0/simple/` and a constraints file pinning torch/torchvision/triton/rocm; then `nvsubquadratic --no-deps` (0.2.0), omegaconf, einops. Installed with `PYTHONPATH=` cleared. Versions: amd-cupy 14.1.1, amd-hipcim 26.6.0 (cucim 26.06.00), NumPy 2.5.5, pydicom 3.0.2, Pillow 13.0.0, MLflow 3.19.0, pytest 9.2.0, parameterized 0.9.0. None of round 1's venv repairs were needed on a fresh venv (no NumPy-1 builds were seeded).
- rocPyDecode 8f3f715f6ecf (still the develop tip) built in the job dir with the installation-doc commands (`-DROCM_PATH=$(rocm-sdk path --root)`); rocJPEG 1.13.0, AMD Clang 24.0.0.
- Test env: `LD_PRELOAD=<devel>/lib/libamdhip64.so`, `PYTHONPATH=<src>:<rocpyjpeg>/lib`, `ROCM_PATH`/`LIBVA_DRIVERS_PATH` unset, `BUILD_MONAI=1`, private `MIOPEN_USER_DB_PATH`/`MIOPEN_CUSTOM_CACHE_DIR` and `TORCH_EXTENSIONS_DIR` in the job dir, `OPENBLAS_NUM_THREADS=32`, `TMPDIR=/tmp/v942monai` (short, per the porter's lesson), `ulimit -c 0`, a timeout on every GPU run, no `QUICKTEST`. The temp filesystem is overlayfs, so hipFile takes its compatibility path.
- Trap: `import torch` loads `libhipfile.so.0`, and then hipCIM multi-threaded reads segfault (see below). For the unit, optional-dependency, weight and integration runs, the runner process imports `cucim` before torch: `$PY -c "from cucim import CuImage; import runpy, sys; ...run_path('tests/runner.py')"`. Plan test lists 1 and 2 ran without it.

### Build (empty tree, fresh clone at 91bd2d0c)
- `BUILD_MONAI=1 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -v -e .` (`PYTORCH_ROCM_ARCH=gfx942`, `MAX_JOBS=32`): 117 s, `BUILD_MONAI_CPP=True, BUILD_MONAI_CUDA=True, TORCH_VERSION=21500`, compile lines carry `-DMONAI_ROCM_ARCH_LIST=gfx942`, and `_C.so` has one code object, `amdgcn-amd-amdhsa--gfx942`. The only warnings are the known ones: unchecked `hipError_t` nodiscard (35884 lines), 4 `atomicAddNoRet` deprecations, 2 g++ memset-size warnings and 2 pybind11 visibility warnings.
- `print_config`: `HAS_EXT=True, USE_COMPILED=True`, `monai._C.compiled_with_cuda: 1`, rev 91bd2d0c. `monai._C.rocm_arch_list()` = `'gfx942'`, so the recorded target list names this GPU's target; `_compiled_unsupported(cuda)` False.
- GMM JIT (`load_module('gmm', {CHANNEL_COUNT:1, MIXTURE_COUNT:2, MIXTURE_SIZE:3})`) cold: 20.0 s (porter 17.4 s; timeout 300 s).

### Plan test list 1 (compiled path): **686 passed, 0 skipped, 0 failed** (163 s)
Same as the porter and the round-2 review. `test_gmm.py` 5 ran, the bilateral approx / PHL CUDA tests 19 ran, and `test_spatial_gpu_support.py` 24 ran.

### Missing-target fallback, on hardware
Two extra `_C` builds in throwaway worktrees of 91bd2d0c inside the job dir (`PYTORCH_ROCM_ARCH=<x> $PY setup.py build_ext --inplace`, one code object each, `MONAI_ROCM_ARCH_LIST=<x>` in the log), run with that worktree first on `PYTHONPATH`. Probe `agent_space/fallback_probe.py` (container-local): Resample, SpatialResample (affine) and Warp (3-D DDF) on the GPU, counting `grid_pull`/`grid_sample` calls and comparing with the native GPU path (`USE_COMPILED` patched False), then one direct `monai.networks.layers.grid_pull`:

| build | `rocm_arch_list()` | `_compiled_unsupported` | Resample / SpatialResample / Warp | vs native | next launch | direct grid_pull (unprotected) |
|---|---|---|---|---|---|---|
| gfx90a | `gfx90a` | True | grid_sample 1, grid_pull 0 (each) | `torch.equal` for all three | fine | sum 313.34 vs CPU 626.11, no error; next launch raises `device kernel image is invalid` |
| gfx942:xnack+ | `gfx942:xnack+` | True | grid_sample 1, grid_pull 0 (each) | exact | fine | same as gfx90a |
| gfx942 (the real build) | `gfx942` | False | grid_pull 1, grid_sample 0 (each) | max 1.8e-6 / 3.6e-15 / 1.7e-6 | fine | equals CPU (626.1055) |

`test_spatial_gpu_support.py`: 24 passed with each of the three builds; with `HIP_VISIBLE_DEVICES=-1`, 22 passed and 2 skipped (CUDA not available; requires ROCm and `monai._C`). This matches the round-2 review, except that the direct `grid_pull` on a missing target here returned half the CPU sum rather than zeros: wrong silently either way, the known limitation of the direct `_C` ops (round-2 question 1 for Jeff).

### Plan test list 2 (F1 rocJPEG, F2 torch.cuda.gds), `ROCM_PATH` unset
- `pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py tests/data/test_nvimgcodec_pydicom_reader.py tests/data/test_gdsdataset.py tests/transforms/test_load_image.py tests/data/test_init_reader.py`: **98 passed, 8 skipped, 0 failed** (25 subtests passed). Skips: 5 + 2 nvImageCodec absent, 1 cross-backend GDS (Kvikio absent). Every GDS / `to_gpu` case ran.
- `MONAI_DICOM_READER=rocjpeg pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py`: **18 passed** (18 subtests). **`TestRocJpegPydicomReaderIntegration` RAN**: `test_grayscale`, `test_other_transfer_syntax_stays_on_cpu` and `test_pydicom_samples` passed. color3d came from the host's pydicom cache.
- libva guard: with `ROCM_PATH` and `LIBVA_DRIVERS_PATH` unset, `is_rocjpeg_available()` is True (0.77 s including the reference check) and sets `LIBVA_DRIVERS_PATH=<venv>/_rocm_sdk_devel/lib/rocm_sysdeps/lib`. With `LIBVA_DRIVERS_PATH=/nonexistent` preset, the guard leaves it alone, `is_rocjpeg_available()` is False with `rocJpegCreate(...) returned ROCJPEG_STATUS_NOT_INITIALIZED` named, and `LoadImage` with `MONAI_DICOM_READER=rocjpeg` decodes `SC_rgb_jpeg_lossy_gdcm.dcm` on the CPU without raising.
- Reference check, GPU vs the closed-form images: gray max 1, mean 0.051; 4:2:0 max 6, mean 1.128 (bounds 16 / 3.0).
- Measured differences per sample, `RocJpegPydicomReader` vs `PydicomReader` (probe `agent_space/rocjpeg_measure.py`), with `_decode_on_gpu` call counts:

  | sample | GPU frames | max abs | mean | % > 10 | read+decode |
  |---|---|---|---|---|---|
  | SC_rgb_dcmtk_+eb+cy+s4, SC_rgb_jpeg_dcmtk, +s2, +n2 | 1 | 1 | 0.0067 | 0 | 2 ms |
  | SC_rgb_dcmtk_+eb+cy+n1, +np (4:2:0) | 1 | 75 | 2.508 | 6.50 | 2 ms |
  | SC_rgb_jpeg_lossy_gdcm (4:2:0) | 1 | 74 | 2.355 | 6.83 | 2 ms |
  | examples_ybr_color (30 frames) | 30 | 15 | 0.0363 | 0 | 35 ms |
  | color3d_jpeg_baseline (120 frames, 4:2:2) | 120 | 18 | 0.0589 | 0.01 | 311 ms |
  | SC_jpeg_no_color_transform, SC_rgb_jpeg, SC_rgb_jpeg_app14_dcmd (RGB PI / Adobe) | 0 (CPU, reason named) | 0 | 0 | 0 | 2-3 ms |
  | JPEG2000 (other transfer syntax) | 0 | 0 | 0 | 0 | 4 ms |
  | grayscale built in the test (2 frames) | GPU | <= 1 (test bound) | | | |

  Identical to the porter's and the reviewer's gfx942 numbers.

### Optional-dependency set (cuCIM/hipCIM and CuPy test files, plus Hyena): first gfx942 run with hipCIM
`pytest -v -rs --timeout 1200 $(grep -rlE "cucim|cupy" tests --include='test_*.py' | grep -v ^tests/integration) tests/networks/blocks/test_hyena_block.py tests/networks/nets/test_hyena_nd_unetr.py` (30 files + 2):
- First pass: **segfault (exit 139)** in `tests/utils/enums/test_wsireader.py::TestCuCIM::test_read_region_multi_thread_0`. Environment/ROCm library, not MONAI: `python -c "import torch; from cucim import CuImage; CuImage(<tiff>).read_region(location=(w//2,h//2), size=(1,2), level=0, num_workers=1)"` segfaults with no MONAI import. Without `import torch`, or with cucim imported first, or with `num_workers=0`, it works, with and without `LD_PRELOAD`. gdb: the crashing thread is a hipCIM worker (`libhipcim.so.26`) running `tf::Executor::_wait_for_task`, resolved from `_rocm_sdk_core/lib/libhipfile.so.0`. Torch's `_rocm_init.py` preloads `hipfile`. Both libraries export Taskflow's inline template symbols (`nm -DC --defined-only`: 72 `tf::` in libhipfile, 56 in libhipcim, `_wait_for_task` W in both), so whichever loads first wins. amd-hipcim 26.6.0 is built for ROCm 10.0 (the only series it ships for; none on the rocm-10.1.0/10.2.0 indexes), and upstream's docs pin the SDK to 10.0, so 10.2 + amd-hipcim is off upstream's documented combination; the 10.0 combination was not checked here (the fleet guard allows installs only into `$FLEET_VENV`). A read-only GitHub search found no existing report. Same defect the linux-gfx1100 validator registered as `hipfile-exports-taskflow-symbols` (rocm-bug-report, hipFile) the same day; my duplicate registration was dropped at the merge. gfx942 evidence: 72 `tf::` symbols in libhipfile here (gfx1100 counted 49 with a narrower filter), and it crashes already with `num_workers=1`.
- With cucim imported first: **889 passed, 2 failed, 14 skipped, 6 errors** (298 s).
  - 6 errors: pytest collecting `tests/test_utils.py` helpers (`test_pretrained_networks`, `test_script_save`, `test_onnx_save`, `test_local_inversion`) and `test_rotate.py` imports (`test_resampler_lazy`, `test_local_inversion`) as tests (`fixture not found`). Not tests, as the porter recorded; `tests/runner.py` does not collect them.
  - 2 failures `TestCuCIM::test_read_malformats_2/_3` (TIFF 16x16x2 "two color channels" and 16x16x16x3 "3D + color"): the test expects the reader to raise, but hipCIM 26.6.0 loads both with the slow path ("pixel format ... RGBA") and returns (16, 2, 4) and (16, 16, 4) arrays. Plain `CuImage(p).read_region()` shows the same without MONAI. `monai/data/wsi_reader.py` is not touched by the port. Classified environment/ROCm library (hipCIM behavior differs from what upstream's test expects of cuCIM); whether CUDA cuCIM raises was not checked here (no NVIDIA host in this job).
  - Skips: 5 + 2 nvImageCodec absent, 1 Kvikio, 1 "TiffFileWSIReader cannot extract MPP from SVS files", 1 "Only runs when nvsubquadratic is absent", plus TensorRT-type skips. The cuCIM cases of `test_wsireader.py` and the `*cucim*` transform tests now RUN (round 1 skipped them on 3.11).
  - Hyena tests ran and passed (nvsubquadratic 0.2.0 with `--no-deps`).

### Unit suite (upstream `runtests.sh --unittests` pattern, minus the excluded weight modules)
`tests/runner.py -p '^(?!test_integration|test_auto3dseg_ensemble|(?:<22 weight modules>)$).*(?<!_dist)$' --timeout 1200` (cucim imported first): **Ran 17553 tests in 2547.7 s, failures=2, errors=20, skipped=203.** (Round 1: 17483 ran, 428 skipped on 3.11 without hipCIM.)
- **20 errors `tests/visualize/test_vis_gradcam.py` (`test_shape_00..17`, `test_ill_0/1`): PORT, the 588f5527 test fix.** Each errors in `setUp` at `torch.backends.cudnn.deterministic = True` with `RuntimeError: not allowed to set torch.backends.cudnn flags after disable_global_flags; please use flags() context manager instead`. Upstream `tests/utils/test_set_determinism.py:47` calls `torch.backends.disable_global_flags()` and never re-enables them, and the runner runs `tests.utils` before `tests.visualize`. Reproduced: `python -m unittest tests.visualize.test_vis_gradcam` gives OK, while `python -m unittest tests.utils.test_set_determinism tests.visualize.test_vis_gradcam` gives `FAILED (errors=20)`. The upstream test (b4dce70e copy) in the same order gives `FAILED (failures=10)` and then `failures=8`: the original MIOpen non-determinism the fix was meant for. So 588f5527 fixes the test only when it runs alone; round 1 checked it only in a fresh process. Candidate fix, checked here in an untracked copy and then deleted (fork source untouched): replace the plain assignment with the cuDNN flags context manager, entered in `setUp` and exited in `tearDown`:
  ```python
  def setUp(self):
      # ...same comment...
      self._flags = torch.backends.cudnn.flags(
          enabled=torch.backends.cudnn.enabled,
          benchmark=torch.backends.cudnn.benchmark,
          deterministic=torch.version.hip is not None or torch.backends.cudnn.deterministic,
      )
      self._flags.__enter__()

  def tearDown(self):
      self._flags.__exit__(None, None, None)
  ```
  Result: `test_set_determinism` + the copy: OK twice; the copy alone: OK; `cudnn.deterministic` restored afterwards (False) with global flags disabled. (`monai/utils/misc.py:383` `set_determinism` uses `torch.backends.__allow_nonbracketed_mutation()` for the same reason; the public `flags()` manager avoids the private member.) The porter's fix commit must also run the whole unit runner, not the module alone.
- 2 failures `TestCuCIM::test_read_malformats_2/_3`: hipCIM, as above (environment/ROCm library).
- No MLflow / jsonschema errors this time (fresh venv, so round 1's environment errors are gone).
- The runner prints no skip reasons. The 203 skips are fewer than round 1's 428, because the hipCIM cases now run.

### Weight modules (licence table above)
`tests/runner.py -p '^(?:<group>)$' --timeout 1200`, with `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` unset, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and private `HF_HOME`/`TORCH_HOME` in the job dir:
- Allowed weights, network on (test_ahnet, test_densenet, test_milmodel, test_torchvision_fc_model, test_efficientnet, test_transchex, test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer): **Ran 290, OK (skipped=1)** in 314 s.
- No weights, downloads blocked (proxy 127.0.0.1:9, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) (test_hovernet, test_perceptual, test_perceptual_lpips, test_bundle_push_to_hf_hub, test_mmar_download): **Ran 86, OK**. So none of them tried a download.
- Excluded, downloads blocked, non-pretrained cases only (test_flexible_unet, test_resnet, test_perceptual_loss, test_senet, test_swin_unetr, test_text_encoding, test_bundle_download): **Ran 375, errors 40, skipped 185**. Every one of the 40 tracebacks is the block (Connection refused / ProxyError / offline): 23 test_perceptual_loss, 14 test_bundle_download, 1 each test_text_encoding, test_senet, test_swin_unetr. No GPU failure. **Untested with their pretrained weights:** test_flexible_unet (MedicalNet ResNet backbone), test_resnet, test_perceptual_loss, test_senet, test_swin_unetr, test_text_encoding, test_bundle_download.

### Integration suite (`tests/integration/*.py` one process each, as `runtests.sh --net`)
28 of 35 files pass the first time (`__init__` included). The seven failures, each rerun in a fresh process at head and also run on the unmodified upstream base **b4dce70e** built on this host (`build_ext --inplace` in a worktree, gfx942 code object, run with the worktree first on `PYTHONPATH`):

| test | head first pass | head rerun | base b4dce70e | class |
|---|---|---|---|---|
| test_auto3dseg_ensemble | error: MLflow `filesystem tracking backend ... maintenance mode` in the dints `train.py` subprocess | - | - | upstream/dependency (MLflow 3.19.0; porter's classification) |
| test_integration_gpu_customization | same MLflow error | - | - | upstream/dependency |
| test_integration_lazy_samples | `KeyError: 'filename_or_obj'` | same | same | upstream |
| test_integration_unet_2d | `TimedCall` 20 s timeout | same (29 s) | same | environment (cold MIOpen compile in the spawned child; the porter saw it pass only after a warm in-process run) |
| test_integration_segmentation_3d | stored values all matched; repeatability rel 5.9e-5 | rel 1.4e-3 | rel 3.1e-3 | ROCm platform (`miopen-conv3d-wrw-nondeterministic`) |
| test_integration_classification_2d | stored values all matched (best_metric, infer_prop); repeatability `assert_allclose(repeated[0], repeated[1])`, rel 6.2e-3 (7/8 elements, e.g. 0.7805827 vs 0.7805823) | rel 1.9e-2 | rel 6.3e-3 | ROCm platform: MIOpen's default 2-D convolution backward is non-deterministic (the Grad-CAM lesson); passed in round 1, so it is intermittent |
| test_integration_workflows | `no matched results for integration_workflows, output_sums_2` (test_training and test_timing) | same | same, with identical values | environment: deterministic across runs and identical at base (first values 0.1422429, 0.1516595 vs stored 0.1423349, 0.1517277); round 1 matched them on Python 3.11 / older dependency versions, so the stored answers do not cover this stack (Python 3.12, NumPy 2.5.5, Pillow 13, nibabel 5.5). Not port |

Port failures in integration: none.

### Comparison with the earlier gfx942 results
Build, list 1 (686), list 2 (98/8), the rocJPEG run (18), the per-sample decode differences and the missing-target table all match the porter round 2 and the round-2 review. New in this round: the Grad-CAM test fix fails in the full runner (port), hipCIM ran for the first time (Taskflow clash, malformed-TIFF behavior), the allowed-weight modules ran with weights (290 OK), and the classification_2d / workflows integration differences (base-identical, not port).

### CUDA gate
`cuda-not-validated: no CUDA toolkit on this host (no /usr/local/cuda, no conda); a pip-installed nvcc / CUDA torch in a second job venv is refused by the fleet guard (pip only into $FLEET_VENV). The nvcc build of setup.py/ext.cpp and a CUDA GPU run remain owed on the mi355 host (porter round 2 question 2).`

### Content checks
`python3 utils/jargon.py --port MONAI`: clean (local `dev` at b4dce70e). The ROCm build is documented in `docs/source/installation.md` (ROCm section: extras, `BUILD_MONAI=1`, `PYTORCH_ROCM_ARCH` targets, rocJPEG, GPUDirect Storage). The `src` tree is clean of tracked modifications (only untracked hipify and build output).

### For the porter (next round)
1. Fix `tests/visualize/test_vis_gradcam.py` setUp/tearDown so they work after `torch.backends.disable_global_flags()` (candidate above, which keeps the exact comparison), and verify it with the full `tests/runner.py` unit pattern or at least `python -m unittest tests.utils.test_set_determinism tests.visualize.test_vis_gradcam`. New commit on top, no amend.

### For Jeff (with the port, not blocking this record)
- Whether `ssl_pretrained_weights.pth` and the SENet files in MONAI's Apache-2.0 `testing_data` dataset count as allowed (then test_swin_unetr and test_senet join the weight run).
- The hipCIM/hipFile Taskflow clash (`hipfile-exports-taskflow-symbols`): it needs a check on the ROCm 10.0 series that upstream documents before any draft. On 10.2 any MONAI user with `num_workers>0` on the cuCIM WSI reader crashes unless cucim is imported before torch.

## Lesson for cuda-to-rocm: two ROCm libraries exporting Taskflow symbols crash each other's thread pools
For `libraries.md` / `diagnosis.md`. On the ROCm 10.2 pip SDK, PyTorch preloads `libhipfile.so.0`, which exports Taskflow's inline template functions (`tf::Executor::_wait_for_task` and others) with default visibility. hipCIM (`libhipcim.so.26`, amd-hipcim 26.6.0) exports its own Taskflow copy. Whichever library is loaded first supplies the symbols for both, and a hipCIM multi-threaded `read_region(num_workers>=1)` then segfaults inside `_wait_for_task` in a worker thread. Symptom: a crash that depends on import order (`import torch` first crashes, `import cucim` first works) and on worker count. Diagnose with `gdb -batch -ex run -ex bt` (the frame names a different library than the one that started the thread) and `nm -DC --defined-only <lib> | grep ' tf::'` on both libraries. Workaround: load the other library first, or `num_workers=0`. The real fix is hidden visibility for the bundled header-only library in one of them. (MONAI validator, gfx942, ROCm 10.2.0)

## Lesson for moat-porting: verify a test fix with the whole runner, not the module alone
A test fix that sets `torch.backends.cudnn.deterministic` in `setUp` passed alone in a fresh process but errored in all 20 cases under `tests/runner.py`, because an earlier upstream module (`test_set_determinism`) calls `torch.backends.disable_global_flags()` and leaves it so. Process-global state that other modules change (cuDNN flags, deterministic mode, default dtype, warning filters) makes a test fix order-dependent. Check it in the same process order the project's runner uses, or at least after the modules that touch the same global, before handing it to review. (MONAI validator, gfx942)
## Validation 2026-12-22 (validator, linux-gfx1100): validation-failed at 91bd2d0c

Verdict: **validation-failed** at 91bd2d0c65a2fac0ebb6c446386c4c111c35e149, for one port defect: the Grad-CAM determinism fix (588f5527) errors in upstream's unit runner (below). Everything else the port adds passed on gfx1100: the build, plan test list 1, list 2 (rocJPEG and torch.cuda.gds), the missing-target fallback, and the rest of the unit and integration suites. Every other failure is classified as environment, dependency or upstream, with evidence. Nothing was pushed to the fork.

### Environment (job venv, reproducible)
- Host: AMD Radeon RX 7900 XTX (gfx1100, wave32), `HIP_VISIBLE_DEVICES` as pinned by the dispatcher, Threadripper PRO 5975WX (32 cores, `MAX_JOBS=8`), Ubuntu 24.04, overlayfs root.
- The job venv was recreated fresh with `/usr/bin/python3.12 -m venv $FLEET_VENV` (the dispatcher's 3.11 venv was set aside and later deleted). 3.12 is needed for `amd-hipcim` (cp312 only). A fresh venv needs neither the amdsmi `.pth` fix (`device_count()` is 1 without it) nor the NumPy-1 repairs, and it does not hit the `tests/` namespace trap.
- TheRock ROCm 10.2.0: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100]==10.2.0" "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]"` gave torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), torchvision 0.29.2+rocm10.2.0 and triton 3.9.0+git0a6e13e6.rocm10.2.0. `torch.cuda.gds.is_available()` is True.
- MONAI deps: the `build-system` list plus `print_dependencies.py all_amd testing`, pytest and `parameterized>=0.9`, with `--extra-index-url https://pypi.amd.com/rocm-10.0.0/simple/` and a constraints file pinning torch/torchvision/triton. Resulting versions: amd-cupy 14.1.1, amd-hipcim 26.6.0 (`cucim` 26.06.00), pydicom 3.0.2, Pillow 13.0.0, NumPy 2.5.5, MLflow 3.19.0, transformers 5.27.1, ITK 5.4.8, pytest 9.2.0. Also `nvsubquadratic --no-deps` (0.2.0), omegaconf and einops. All installs ran with `PYTHONPATH=` cleared.
- Test env (`agent_space/env.sh`, `pt.sh`, `unit.sh`, container-local):
  - `PATH` has the venv and `$(rocm-sdk path --root)/bin` first;
  - `PYTHONPATH=<src>:<rocpyjpeg>/lib`, `BUILD_MONAI=1`, `PYTORCH_ROCM_ARCH=gfx1100`;
  - `TORCH_EXTENSIONS_DIR`, `MIOPEN_USER_DB_PATH`, `TORCH_HOME` and `HF_HOME` in the job;
  - `OPENBLAS_NUM_THREADS=32`, `OMP_NUM_THREADS=1`, a short `TMPDIR=/tmp/v11monai` (porter's lesson), `MLFLOW_DISABLE_AGENT_HINT=1`;
  - `ROCM_PATH`, `ROCM_HOME` and `LIBVA_DRIVERS_PATH` unset, no `QUICKTEST`, `ulimit -c 0`, and a `timeout` on every GPU run;
  - `LD_PRELOAD=$(rocm-sdk path --root)/lib/libamdhip64.so` for CuPy (defect `therock-hiprtc-headers-core-runtime`). Without it the CuPy `to_gpu` cases fail with `HIPRTC_ERROR_COMPILATION` (list 2 first attempt: 7 failed, 91 passed).
  - Plus `libhipcim.so.26` first in `LD_PRELOAD` for every run that loads hipCIM (new defect, below).
- No CUDA toolkit or conda on this host, so the CUDA compile gate could not run here: `cuda-not-validated: no nvcc or conda on the gfx1100 host; the real nvcc build of setup.py/ext.cpp and a CUDA GPU run remain owed on the mi355 host, as both reviews say.`

### Build from an empty tree (91bd2d0c)
- Fresh clone of AMD-Ecosystem/MONAI `moat-port` checked out at 91bd2d0c, local `dev` at `origin/dev`, `protect-fork MONAI` installed.
- `ROCM_HOME=$(rocm-sdk path --root) PYTHONPATH= $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -v -e .` with `PYTORCH_ROCM_ARCH=gfx1100` and `BUILD_MONAI=1`, wrapped in `timeit.sh MONAI compile`: 153 s. The log has `BUILD_MONAI_CPP=True`, `BUILD_MONAI_CUDA=True`, `TORCH_VERSION=21500` and `-DMONAI_ROCM_ARCH_LIST=gfx1100`. The only code object is `amdgcn-amd-amdhsa--gfx1100`. The warnings are 35884 `-Wunused-value` (`hipError_t` nodiscard on the unchecked upstream `cudaMemcpyToSymbol`/`cudaMalloc` calls, multiplied by template instantiation), 4 `-Wdeprecated-declarations` and 4 `-Wattributes`, as on gfx942.
- **Recorded target list:** `monai._C.rocm_arch_list()` = `'gfx1100'`, which names this GPU (`gcnArchName` gfx1100). `_compiled_unsupported(torch.device('cuda'))` = False.
- `print_config`: `HAS_EXT=True, USE_COMPILED=True`, `monai._C.compiled_with_cuda: 1`.
- GMM JIT (`load_module('gmm', {CHANNEL_COUNT:1, MIXTURE_COUNT:2, MIXTURE_SIZE:3})`, cold): 27.5 s wall including the MONAI import, far under the 300 s timeout.
- rocPyDecode develop 8f3f715 (same commit as gfx942), `jpegDecode` built with the installation-doc command (`-DROCM_PATH=$(rocm-sdk path --root) -DCMAKE_PREFIX_PATH=... -DPython3_EXECUTABLE=$FLEET_VENV/bin/python`). It found rocJPEG 1.13.0 and installed `rocpyjpegdecode.cpython-312`.

### Plan test list 1 (compiled path)
`pytest -v -rs tests/networks/layers/filtering tests/networks/layers/test_gmm.py tests/networks/layers/test_grid_pull.py tests/networks/layers/test_lltm.py tests/utils/test_enum_bound_interp.py tests/transforms/test_spatial_gpu_support.py tests/networks/blocks/warp tests/transforms/test_resampler.py tests/transforms/test_resample_backends.py tests/transforms/functional/test_resample.py`: **686 passed, 0 skipped, 0 failed** (156 s), the same count as gfx942. `test_gmm.py` ran 5 cases (wave32 GMM, risk 6), the bilateral/PHL CUDA tests ran 19 cases, and `test_spatial_gpu_support.py` ran 24 cases.

### Missing-target fallback on hardware (eb139503, Jeff's ruling)
`monai._C` was rebuilt in place for three targets, each with exactly one code object (`strings _C.so | grep amdgcn-amd-amdhsa--`). The probe `agent_space/fallback_probe.py` runs Resample (2-D grid), SpatialResample (affine) and Warp (3-D DDF) on the GPU. It counts `grid_pull`/`grid_sample` calls, compares with the native GPU path (`USE_COMPILED` patched False), then calls `monai.networks.layers.grid_pull` directly (the old decision) against the `_C` CPU result, and finally launches one more kernel.

| build | `rocm_arch_list()` | `_compiled_unsupported` | Resample / SpatialResample / Warp | vs native GPU | direct `grid_pull` | next launch | `test_spatial_gpu_support.py` |
|---|---|---|---|---|---|---|---|
| gfx1100 | `gfx1100` | False | grid_pull 1, grid_sample 0 (each) | max 1.8e-6 / 3.6e-15 / 1.7e-6 | sum 603.3 = CPU, max diff 1.2e-7 | ok | 24 passed |
| gfx1101 | `gfx1101` | True | grid_sample 1, grid_pull 0 (each) | exact (`torch.equal`) for all three | sum 1.076e4 vs 603.3, max diff 10, no error | `AcceleratorError: device kernel image is invalid` | 24 passed |
| gfx11-generic | `gfx11-generic` | False | grid_pull 1, grid_sample 0 (each) | same as gfx1100 | correct (1.2e-7) | ok | 24 passed |

So on wave32 too, a `_C` without the device's target gives silently wrong values at the op. Here it was garbage from the uninitialized output, not the zeros gfx942 showed, and the error surfaces only at the next launch. The new check routes Resample/SpatialResample/Warp to `grid_sample` and gives exactly the native result. gfx11-generic code runs on gfx1100 and is correctly treated as covering it. The final build used for every later run is gfx1100 again (rebuilt, code object checked).

### Plan test list 2 (F1 rocJPEG, F2 torch.cuda.gds)
- `pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py tests/data/test_nvimgcodec_pydicom_reader.py tests/data/test_gdsdataset.py tests/transforms/test_load_image.py tests/data/test_init_reader.py`: **98 passed, 8 skipped, 0 failed**. The skips are the expected ones: 5 + 2 nvImageCodec absent, and 1 Kvikio cross-backend. That is the same as gfx942, and it repeats with the gfx1100 source-built CuPy and with the hipCIM preload. `MONAI_DICOM_READER=rocjpeg pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py`: **18 passed**.
- **`TestRocJpegPydicomReaderIntegration` RAN** (test_grayscale, test_pydicom_samples with all 6 subtests including the downloaded color3d, test_other_transfer_syntax_stays_on_cpu). rocJPEG's hardware backend initializes on the gfx1100 VCN, and the reference check passed (`is_rocjpeg_available()` True).
- libva guard: with `ROCM_PATH` and `LIBVA_DRIVERS_PATH` unset, the plugin set `LIBVA_DRIVERS_PATH` to `$FLEET_VENV/.../_rocm_sdk_devel/lib/rocm_sysdeps/lib` itself.
- Measured differences, rocJPEG (`RocJpegPydicomReader`) vs `PydicomReader`, with `_decode_on_gpu` wrapped to count GPU frames (`agent_space/rocjpeg_measure.py`):

  | sample | PI | frames (on GPU) | max abs | mean | read time |
  |---|---|---|---|---|---|
  | SC_rgb_dcmtk_+eb+cy+s4 | YBR_FULL | 1 (1) | 1 | 0.0067 | 2.4 ms |
  | SC_rgb_jpeg_dcmtk | YBR_FULL | 1 (1) | 1 | 0.0067 | 2.2 ms |
  | SC_rgb_dcmtk_+eb+cy+n2 | YBR_FULL | 1 (1) | 1 | 0.0067 | 2.5 ms |
  | SC_rgb_dcmtk_+eb+cy+s2 | YBR_FULL_422 | 1 (1) | 1 | 0.0067 | 2.4 ms |
  | SC_rgb_dcmtk_+eb+cy+n1 | YBR_FULL | 1 (1) | 75 | 2.508 (6.5% > 10) | 2.1 ms |
  | SC_rgb_dcmtk_+eb+cy+np | YBR_FULL_422 | 1 (1) | 75 | 2.508 | 2.4 ms |
  | SC_rgb_jpeg_lossy_gdcm | YBR_FULL | 1 (1) | 74 | 2.355 (6.8% > 10) | 2.9 ms |
  | examples_ybr_color | YBR_FULL_422 | 30 (30) | 15 | 0.0363 | 28 ms |
  | color3d_jpeg_baseline | YBR_FULL_422 | 120 (120) | 18 | 0.0589 | 269 ms |
  | SC_jpeg_no_color_transform, SC_rgb_jpeg | RGB | 1 (0, CPU path, named reason) | 0 | 0 | |
  | JPEG2000 | MONOCHROME2 | 1 (0, CPU) | 0 | 0 | |
  | grayscale 4:0:0 built in the test | MONOCHROME2 | 2 (2) | <= 1 (test bound) | | |

  These are identical to the gfx942 numbers per sample: chroma replication against libjpeg's fancy upsampling, as the reviews established.
- F2: `torch.cuda.gds.is_available()` True. The test temp directory (`/tmp/v11monai`) is on overlayfs, so hipFile ran its POSIX compatibility path (API and results, not DMA). Every GDS and `to_gpu` case ran; none skipped except the Kvikio cross-backend test.

### Unit suite (upstream `runtests.sh --unittests` pattern)
Command: `python ./tests/runner.py -p '^(?!test_integration|test_auto3dseg_ensemble|(?:<22 weight modules>)$).*(?<!_dist)$' --timeout 1200`, stdin `/dev/null`, with the env above.
- First attempt (CuPy preload only): **segfault (exit 139) after 9597 tests**, in `tests.utils.enums.test_wsireader.TestCuCIM.test_read_region_multi_thread_0`. The cause is a new environment defect, not in MONAI: see "hipFile exports Taskflow symbols" below.
- Second pass, with `libhipcim.so.26` added to `LD_PRELOAD`: **Ran 17553 tests in 1819.8 s, failures=2, errors=91, skipped=203.** Classification:
  - **20 errors `tests/visualize/test_vis_gradcam.py`: PORT.** `RuntimeError: not allowed to set torch.backends.cudnn flags after disable_global_flags; please use flags() context manager instead`, raised from the port's new `setUp` (588f5527, `test_vis_gradcam.py:157`). `tests/utils/test_set_determinism.py:47` calls `torch.backends.disable_global_flags()` and never re-enables it. upstream's runner runs every module in one process, so any later direct assignment to `torch.backends.cudnn.deterministic` raises. Measured: `runner.py -p '^test_vis_gradcam$'` gives Ran 20, OK; `runner.py -p '^(test_set_determinism|test_vis_gradcam)$'` gives Ran 23, errors=20. The gfx942 rounds ran the full runner only before 588f5527, and ran 588f5527 only in isolation or under pytest, so they could not see it. It is platform-independent. Suggested fix for the porter: set determinism through the context manager, e.g. in setUp `self._flags = contextlib.ExitStack(); self._flags.enter_context(torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=torch.backends.cudnn.benchmark, deterministic=True))` on ROCm, and `self._flags.close()` in tearDown. Checked here (CPU, torch 2.15): after `disable_global_flags()` direct assignment raises, `cudnn.flags(..., deterministic=True)` sets it, and closing restores False. MONAI's own `set_determinism` uses `torch.backends.__allow_nonbracketed_mutation()` for the same reason.
  - **71 errors, CuPy sort/unique: DEPENDENCY (amd-cupy packaging).** These are `RuntimeError: radix_sort: failed on 2nd step: hipErrorInvalidKernelFile` (70; 1 says `hipErrorInvalidImage`) from `cupy/cuda/thrust.pyx` sort, reached through `cupy.unique` in cuCIM's `distance_transform_edt` and in MONAI's CuPy paths. Affected modules: test_keep_largest_connected_component (40) and its `d` variant (15), test_hausdorff_distance (6), test_auto3dseg (3), test_surface_dice (2), test_compute_meandice (2), vista3d test_point_based_window_inferer (2), test_surface_distance (1). amd-cupy 14.1.1's precompiled `cupy/cuda/thrust`, `cub` and `cuda/_generator_api` modules carry code objects for gfx90a, gfx942 and gfx950 only (`strings | grep amdgcn-amd-amdhsa--`). CuPy's JIT kernels work on gfx1100; its precompiled modules do not. amd-hipcim 26.6.0 is likewise Instinct-only on the GPU side (`hipcim.kit.hipslide@26.06.00.so`: gfx942, gfx950). **Rerun with upstream CuPy v14.1.1 built from source for gfx1100** in the job venv (the same version as amd-cupy; `git clone --depth 1 --branch v14.1.1 --recurse-submodules https://github.com/cupy/cupy`, then with `CUPY_INSTALL_USE_HIP=1 ROCM_HOME=$(rocm-sdk path --root) HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=8` run `pip install -v --no-build-isolation --no-deps ./cupy-src`, after uninstalling amd-cupy; 228 s build; `thrust` then carries gfx1100). With it, all 37 CuPy/cuCIM modules (the plan's `grep -rlE "cucim|cupy" tests` list plus the affected modules above, minus weight modules and MLflow): **Ran 1284 tests in 244 s, failures=2, skipped=13**, and every CuPy error is gone. The 2 failures are the hipCIM item below. For Jeff: on Radeon (wave32), the documented Linux route `monai[all_amd]` installs CuPy and hipCIM wheels with no code for the GPU. That is not MONAI's to fix; it is an AMD wheel-coverage gap to report to the amd-cupy/hipCIM owners.
  - **2 failures `tests/utils/enums/test_wsireader.py::TestCuCIM::test_read_malformats_2/_3`: DEPENDENCY (hipCIM behavior).** These are `AssertionError: (RuntimeError, ValueError, OpenSlideError) not raised`. hipCIM's TIFF slow path opens the 2-channel and 3-D+color malformed TIFFs (loading as RGBA) where the test expects cuCIM to refuse them. The test already exempts the 0C/1C cases for cuCIM with "Until cuCIM addresses rapidsai/cucim#230", which is the same class. The port does not touch `monai/data/wsi_reader.py` or this test (`git diff --name-only origin/dev...HEAD`). Measured with bare hipCIM (no MONAI): malformed 16x16 TIFFs written with tifffile open and read as (16,16,4) RGBA. gfx942 never ran these (no hipCIM on its 3.11 venv), so this is new evidence, not a gfx1100 difference.
  - Skips (203, against gfx942's 428): hipCIM present here removes most of the gfx942 skips. The runner prints no reasons.
- **Incident for Jeff (pretrained weights): `tests/handlers/test_handler_mlflow.py::test_dataset_tracking` downloads a MONAI model-zoo bundle.** It calls `monai.bundle.download("endoscopic_tool_segmentation", bundle_dir=tempdir)` (test lines 573-584) and runs the bundle's inference workflow, which loads the bundle's model weights. Model-zoo bundles are excluded by the 2026-12-21 ruling, but this module is not in the 22-module exclusion list. It ran in both of this round's unit passes (passed, 12.2 s) and, by the same list, in the gfx942 porter and reviewer rounds. Nothing persisted: it was in a deleted temp directory, and `HF_HOME` holds only a 40-byte revision ref for it, no snapshot or blob. Its result is not counted as evidence here. Recommendation: add `test_handler_mlflow`'s `test_dataset_tracking` to the exclusion (the other MLflow cases need no download), so later validators do not load it again. A grep of `tests/` outside `tests/integration` for bundle and weight downloads (`bundle download`, `hf_hub_download`, `snapshot_download`, `from_pretrained`, `load_state_dict_from_url`, `torch.hub.load`) finds only this module beyond the 22.

### Pretrained-weight licence table (Jeff's ruling of 2026-12-21)
A read-only audit (child agent, sources and model cards; nothing downloaded) traced each module's executed code paths. Two caveats for Jeff:
- **torchvision weights are not BSD-3.** BSD-3 covers torchvision's code. The torchvision README, section "Pre-trained Model License", says the weights "may have their own licenses or terms and conditions derived from the dataset used for training". lukemelas EfficientNet-PyTorch is Apache-2.0 as a repository, and its README states no separate licence for the released weights (AdvProp included). Both were run as the ruling allows them by name.
- **MONAI testing_data has no per-file licence.** `huggingface.co/datasets/MONAI/testing_data` declares `license: apache-2.0` for the whole dataset only (bulk-copied from MONAI-extra-test-data). "Licence confirmed per file" cannot be met, so the four MONAI Generative fixture modules were **not** run with their weights. That is waiting on Jeff: accept the dataset-level card, or not.

| module(s) | weight | source | licence evidence | commercial use | status |
|---|---|---|---|---|---|
| ahnet | resnet50-0676ba61.pth (IMAGENET1K_V1) | download.pytorch.org/models | torchvision code BSD-3; README disclaims weight terms | not stated | ran (ruling: torchvision allowed) |
| densenet | densenet121-a639ec97.pth | download.pytorch.org/models | same | not stated | ran |
| milmodel, torchvision_fc_model | resnet18-f37072fd.pth | download.pytorch.org/models | same | not stated | ran |
| torchvision_fc_model | inception_v3_google-0cc3c7bd.pth | download.pytorch.org/models | same | not stated | ran |
| efficientnet (flexible_unet also) | efficientnet-b0-355c32eb, -b3-5fb5a3c3, -b7-dcc49843, adv-efficientnet-b8-22a8fe65 | github.com/lukemelas/EfficientNet-PyTorch releases 1.0 | repo Apache-2.0; weights not separately licensed | yes if the repo licence covers them | ran (efficientnet) |
| transchex | bert-base-uncased `pytorch_model.bin` | huggingface.co/google-bert/bert-base-uncased | model card apache-2.0 | yes | ran |
| autoencoderkl, controlnet, diffusion_model_unet, transformer | autoencoderkl.pth, controlnet.pth, diffusion_model_unet.pth, decoder_only_transformer.pth (28 KB to 1.6 MB fixtures) | hf datasets/MONAI/testing_data | dataset-level apache-2.0 only | dataset level | **not loaded** (per-file licence not available) |
| senet | se_resnet50-ce0d4300.pth (Cadene re-host) | hf datasets/MONAI/testing_data | no weight licence found | unverified | excluded |
| swin_unetr | ssl_pretrained_weights.pth (754 MB) | hf datasets/MONAI/testing_data | provenance undocumented; trained on TCIA/LUNA16/LIDC/HNSCC, no licence stated | unverified | excluded |
| text_encoding | clip_encoding_universal_model.pth | MONAI-extra-test-data release 0.8.1 | none found | unverified | excluded |
| resnet, flexible_unet, perceptual_loss | TencentMedicalNet resnet_* (10..200) | huggingface.co/TencentMedicalNet | card MIT; trained on 23 third-party datasets, terms unstated | unverified | excluded |
| perceptual_loss | LPIPS squeeze.pth, RadImageNet-ResNet50_notop.pth, MedicalNet via torch.hub `Project-MONAI/perceptual-models` (also runs third-party hub code) | huggingface.co/MONAI/checkpoints | LPIPS BSD-2 per card (on the unverified list); RadImageNet weight terms unstated | unverified | excluded |
| bundle_download, handler_mlflow (test_dataset_tracking) | MONAI model-zoo bundles (brats_mri_segmentation, renalStructures_CECT, mednist_ddpm, spleen_ct, endoscopic_tool_segmentation) | NGC monaihosting, HF MONAI | per bundle | per bundle | excluded (mlflow: see incident) |
| hovernet, perceptual, perceptual_lpips, mmar_download, bundle_push_to_hf_hub | none: no `pretrained_url` (hovernet); downloads and torchvision factories mocked (`test_perceptual.py:84-86,109-110`, `test_perceptual_lpips.py:44-52`, `test_mmar_download.py:60-61,87-88`, `test_bundle_push_to_hf_hub.py:34-36`) | | | | ran with downloads blocked |

Runs:
- Allowed weights, network on: `runner.py -p '^(?:test_ahnet|test_densenet|test_efficientnet|test_milmodel|test_torchvision_fc_model|test_transchex)$' --timeout 1200`: **Ran 151, OK (skipped=1)**, 178 s. Downloaded into the job's `TORCH_HOME`/`HF_HOME`, and nothing else: resnet50-0676ba61, densenet121-a639ec97, resnet18-f37072fd, inception_v3_google-0cc3c7bd, efficientnet-b0/b3/b7, adv-efficientnet-b8, bert-base-uncased.
- No-weight modules, downloads blocked (`http(s)_proxy=http://127.0.0.1:9`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`): `runner.py -p '^(?:test_hovernet|test_perceptual|test_perceptual_lpips|test_mmar_download|test_bundle_push_to_hf_hub)$'`: **Ran 86, OK**.
- **Untested with weights** (listed per the ruling): test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer (dataset-level licence only), test_senet, test_swin_unetr, test_text_encoding, test_resnet, test_flexible_unet, test_perceptual_loss, test_bundle_download, and test_handler_mlflow::test_dataset_tracking. Their non-pretrained GPU cases ran with every download blocked (as above, plus an empty `HOME` and `MONAI_DATA_DIRECTORY`): **Ran 514, errors 44, skipped 185, 285 passed.** Every error is the block itself (Connection refused, ProxyError to raw.githubusercontent.com and api.ngc.nvidia.com, HF offline, bundle-download subprocesses). No GPU failure. Afterwards the job caches gained only torch.hub's `trusted_list`, and no weight.

### Integration (`python tests/integration/<file>.py` one by one, as `runtests.sh --net`)
29 of 35 files pass first time. The six failures are the same six as gfx942, with the same classifications:
- `test_auto3dseg_ensemble`, `test_integration_gpu_customization`: `MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode` inside the generated `dints_0/scripts/train.py` subprocess (MLflow 3.19.0 here). Upstream/dependency.
- `test_integration_lazy_samples`: `KeyError: 'filename_or_obj'`, as gfx942 measured identically on base f300d3de. Upstream.
- `test_integration_unet_2d`: `TimeoutError: 'test_unet_training' ... did not finish in 20s` on the first run and the first rerun. The second rerun passed in 26 s (warm MIOpen db). Environment (cold MIOpen kernel compile).
- `test_integration_segmentation_3d`: every stored reference value matched (`matched ... losses, output_sums, best_metric, infer_metric`). It fails only on the exact repeat-run comparison (45/48 elements, max abs 3.6e-5, rel 4.5e-4).
- `test_integration_workflows`: likewise all references matched; the repeat comparison differs by 7.4e-6 abs / 8.0e-6 rel.

  Both are the ROCm platform defect `miopen-conv3d-wrw-nondeterministic`. The registered reproducer on gfx1100, with `cudnn.deterministic=True` and `use_deterministic_algorithms(True)`, differs by 0.1875 and 0.25 on values of 8.84e5 in two fresh processes, with `BWrW Chosen Algorithm: ConvDirectNaiveConvWrw`. So it affects wave32 too.
- Downloads in the integration suite are images and algorithm-template code only (screened before running); the `torch.load` calls read models the tests train themselves.

Port failures in integration: none.

### New defect: hipFile exports Taskflow symbols (registered `hipfile-exports-taskflow-symbols`, rocm-bug-report)
- `_rocm_sdk_core/lib/libhipfile.so.0` (TheRock 10.2.0) exports 49 Taskflow `tf::` symbols dynamically, 24 of them `tf::Executor`. torch 2.15 (built with hipFile for `torch.cuda.gds`) loads it at import. amd-hipcim's `libhipcim.so.26` carries its own Taskflow, exporting 16 `tf::Executor` symbols. Its worker threads then bind to hipFile's copy and segfault.
- gdb: `SIGSEGV in tf::Executor::_wait_for_task(tf::Worker&, tf::Node*&) () from .../_rocm_sdk_core/lib/libhipfile.so.0`, called from `tf::Executor::_spawn` in hipCIM's thread.
- Minimal reproducer, no MONAI:

  ```python
  import torch
  from cucim import CuImage
  CuImage("tests/testing_data/temp_wsi_generic_tiff.tiff").read_region(location=(23000, 16457), size=(1, 2), level=0, num_workers=2)
  ```

  This segfaults with and without the CuPy preload. Without `import torch`, or with `num_workers=0`, it works; `import cupy` alone is fine.
- Workaround used for every hipCIM run: put `libhipcim.so.26` first in `LD_PRELOAD`, so its Taskflow wins. GDS and rocJPEG tests still pass with it (list 2: 98 passed, 8 skipped).
- Not a MONAI defect. Still owed before any issue draft: an issue search and a rerun on a newer ROCm.

### Content checks
`python3 utils/jargon.py --port MONAI`: clean. ROCm build documentation: present in `docs/source/installation.md` (ROCm section: `PYTORCH_ROCM_ARCH`, rocJPEG, `torch.cuda.gds`) and `docs/source/data.rst`. Integrity: `git -C projects/MONAI/src status --porcelain` shows no modified tracked files at 91bd2d0c.

### What the porter's next round needs
1. Fix `tests/visualize/test_vis_gradcam.py` setUp/tearDown so it works after `torch.backends.disable_global_flags()` (the `cudnn.flags()` context manager, above). Verify with `python ./tests/runner.py -p '^(test_set_determinism|test_vis_gradcam)$'` and the full unit runner. It is test-only and arch-independent, so it changes no compiled output.
2. Recommended for Jeff, not port code: add `test_handler_mlflow`'s `test_dataset_tracking` to the weight exclusion.

Then this platform can be revalidated. The compiled-path, F1, F2 and integration evidence above stands for an unchanged build (`carry-forward` decides).

## Lesson for moat-porting: an exclusion list by module name misses weight loads in unrelated modules
For the validator's pretrained-weight practice. MONAI's 22-module weight exclusion was drawn from network and bundle test modules. But `tests/handlers/test_handler_mlflow.py` downloads a model-zoo bundle and runs its inference, so its weights loaded in every round that used the list. Before a unit run under a weight ruling, grep the whole test tree for the download entry points (`bundle download`/`monai.bundle.download`, `hf_hub_download`, `snapshot_download`, `from_pretrained`, `load_state_dict_from_url`, `torch.hub.load`, `download_url` of `.pt`/`.pth`), not only for `pretrained=True`. Point `TORCH_HOME` and `HF_HOME` into the job, and list what they hold after the run as a check. (MONAI validator, gfx1100)

## Lesson for moat-porting: a test-only fix must pass in the project's own single-process runner
For the validator section. A ROCm test fix (MONAI 588f5527, setting `torch.backends.cudnn.deterministic` in `setUp`) passed every isolated and pytest run, then errored 20/20 under upstream's `tests/runner.py`. That runner imports all modules into one process, and an earlier module had called `torch.backends.disable_global_flags()`. Run a changed test module after the full runner's preceding modules, or simply in the full runner, before calling it validated. (MONAI validator, gfx1100)

## Lesson for cuda-to-rocm: TheRock's libhipfile exports Taskflow and crashes another library's Taskflow threads
For `libraries.md` or `diagnosis.md`. On the ROCm 10.2.0 pip SDK, `libhipfile.so.0` exports its Taskflow (`tf::Executor`, ...) symbols. A ROCm PyTorch built with hipFile loads it at `import torch`. Any later library that brings its own Taskflow with default visibility (hipCIM's `libhipcim.so.26`) has its worker threads bound to hipFile's copy, and with a different Taskflow version they segfault in `tf::Executor::_wait_for_task`. Symptom: a multi-threaded call (`read_region(num_workers=2)`) crashes only after `import torch`. gdb's frame 0 names `libhipfile.so.0`. Check with `nm -D --defined-only <lib> | grep _ZN2tf`. Workaround: `LD_PRELOAD` the other library first. Also: AMD's prebuilt `amd-cupy` 14.1.1 and `amd-hipcim` 26.6.0 wheels carry precompiled GPU code only for Instinct targets (gfx90a/gfx942/gfx950). On Radeon, CuPy's JIT kernels run but its precompiled thrust/cub sort fails with `hipErrorInvalidKernelFile`. Check `strings <module>.so | grep amdgcn-amd-amdhsa--`, and build CuPy from source with `HCC_AMDGPU_TARGET=<gfx>` (about 4 minutes on 8 cores). (MONAI validator, gfx1100, ROCm 10.2.0)

## Porter round 3 (2026-12-22, linux-gfx1100): Grad-CAM test determinism through cudnn.flags()

Answers "Validation 2026-12-22 (validator, linux-gfx1100)": its one port defect, and its recommendation on `test_handler_mlflow`. Base 91bd2d0c; one new commit, nothing amended, rebased or force-pushed. New head 380cc9e12c5e2c1caef712124100b3c0ae6e2e3c.

### Environment
- The gfx1100 validator job's venv (rx7900-20261221-160608) copied with `cp -al` into this job's `$FLEET_VENV` (the dispatcher's 3.11 venv set aside); the 132 text files naming the validator job rewritten with `sed -i` (new inodes, the validator's files untouched), `__pycache__` dropped, then `grep -rl` for the validator job id over the venv (binaries included) came back empty. Python 3.12.3, torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), TheRock 10.2.0, the gfx1100 source-built CuPy v14.1.1, amd-hipcim 26.6.0; editable MONAI now points at this job's clone.
- Fork clone: a plain `cp -a` copy of the validator's clone at 91bd2d0c (not hard-linked, so editing it cannot touch the validator's files), with its gfx1100 `monai._C` (one code object, `amdgcn-amd-amdhsa--gfx1100`); `protect-fork MONAI` run. No rebuild: the delta is one Python test file.
- Test env as the validator's: `PYTHONPATH=<src>`, `LD_PRELOAD="<venv>/.../cucim/clara/libhipcim.so.26 $(rocm-sdk path --root)/lib/libamdhip64.so"` (hipFile Taskflow defect and the CuPy hiprtc defect), `ROCM_PATH`/`ROCM_HOME`/`LIBVA_DRIVERS_PATH` unset, `TMPDIR=/tmp/p3monai`, `TORCH_HOME`/`HF_HOME`/MIOpen db in the job (MIOpen db copied from the validator), `OPENBLAS_NUM_THREADS=32`, `OMP_NUM_THREADS=1`, `ulimit -c 0`, a `timeout` on every GPU run, `HIP_VISIBLE_DEVICES` as pinned. rocPyDecode was not rebuilt (`rocpyjpegdecode` is not importable in this venv; the validator's build is gone), so its GPU rocJPEG cases skip in the unit runs here; this delta does not touch them.

### The commit
- 380cc9e1 `[ROCm] Set GradCAM test determinism through cudnn.flags()` (`tests/visualize/test_vis_gradcam.py` only). `setUp` now enters `torch.backends.cudnn.flags(enabled=<current>, benchmark=<current>, deterministic=True, allow_tf32=<current>)` with `self.enterContext` (Python 3.11+, MONAI requires >=3.11), only when `torch.version.hip` is not None; `tearDown` is gone because the context manager restores the flags at cleanup. The exact comparison in `test_shape` is unchanged. `flags()` is the API the error message names, and it is allowed after `disable_global_flags()` (it wraps `__allow_nonbracketed_mutation` itself). The other `flags()` arguments (`benchmark_limit` 10, `fp32_precision` "none", `depthwise_kernel` "auto") are set to torch's defaults during the test and restored afterwards; passing them would tie the test to one torch version, because the keyword set of `flags()` has grown over releases (`fp32_precision`, `depthwise_kernel`).
- Found while fixing: 588f5527 was broken on CUDA and CPU builds too, not only on ROCm. Its `tearDown` restored `cudnn.deterministic` by direct assignment unconditionally, so after `test_set_determinism` it raised on every build. Measured with 91bd2d0c's file on CPU with `torch.version.hip` patched to None after `disable_global_flags()`: 20 run, 20 errors (same RuntimeError); with the new file: 20 run, 0 errors. So with this commit a non-ROCm build runs exactly upstream's test again.
- Message: `[ROCm]`, 56-character title, rationale, "Authored with Claude.", Test Plan with literal commands, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, no Co-Authored-By. `prose.py` clean on the message; `jargon.py --port MONAI` clean. `black --check` clean on the file (MONAI's line length 120).

### Evidence (gfx1100, RX 7900 XTX)
- `python ./tests/runner.py -p '^(test_set_determinism|test_vis_gradcam)$' --timeout 600`: at 91bd2d0c **Ran 23, FAILED (errors=20)**, all 20 `RuntimeError: not allowed to set torch.backends.cudnn flags after disable_global_flags`; with the fix **Ran 23, OK**.
- `python ./tests/runner.py -p '^test_vis_gradcam$' --timeout 600`: **Ran 20, OK**. `python -m pytest -q tests/visualize/test_vis_gradcam.py`: **20 passed**.
- Flag probe (`agent_space/probe/flags_probe.py`: wraps each test to read `cudnn.deterministic` inside it, runs the class with unittest, compares `(enabled, benchmark, deterministic, allow_tf32)` before and after), with and without a prior `disable_global_flags()`: 20 run, 0 errors, `deterministic` True inside every test, flags `(True, False, False, True)` before and after in both modes.
- Full unit runner, twice, in upstream's order: `python ./tests/runner.py -p '^(?!test_integration|test_auto3dseg_ensemble|(?:<22 weight modules>|test_handler_mlflow)$).*(?<!_dist)$' --timeout 1200` (the validator's pattern plus the whole `test_handler_mlflow` module, because the runner selects by module and `test_dataset_tracking` loads a model-zoo bundle). Both passes: **Ran 17719 tests, FAILED (failures=2, skipped=225), errors 0** (1725 s and 1517 s). `test_set_determinism` runs before `test_vis_gradcam` in the same process (log order), and all 20 Grad-CAM tests pass in both passes. The 2 failures are `test_wsireader.TestCuCIM.test_read_malformats_2/_3`, the hipCIM behavior the validator classified as dependency (the port touches neither `wsi_reader.py` nor that test). No CuPy errors, because this venv carries the validator's gfx1100 source-built CuPy. Against the validator's pass at 91bd2d0c (Ran 17553, failures 2, errors 91): the 20 Grad-CAM errors and the 71 amd-cupy errors are gone, and the test count differs by the excluded MLflow module and the rocJPEG tests that skip here.

### Excluded-weights list (Jeff's 2026-12-21 ruling: model-zoo bundles excluded)

For validators running the unit suite under the pretrained-weight ruling, the exclusion is now the 22 modules `test_ahnet|test_autoencoderkl|test_bundle_download|test_bundle_push_to_hf_hub|test_mmar_download|test_controlnet|test_densenet|test_diffusion_model_unet|test_efficientnet|test_flexible_unet|test_hovernet|test_milmodel|test_perceptual|test_perceptual_loss|test_perceptual_lpips|test_resnet|test_senet|test_swin_unetr|test_text_encoding|test_torchvision_fc_model|test_transchex|test_transformer` (each re-enabled only as the licence tables allow) **plus `tests/handlers/test_handler_mlflow.py::test_dataset_tracking`**, which calls `monai.bundle.download("endoscopic_tool_segmentation", ...)` and runs the bundle's inference with its weights. `tests/runner.py` selects by module, so exclude `test_handler_mlflow` from the runner pattern and run its other cases separately: `python -m pytest -v tests/handlers/test_handler_mlflow.py -k "not test_dataset_tracking"`. Not run in this round.

### Carry-forward for linux-gfx942
Superseded while this round ran: the gfx942 validator finished and recorded `validation-failed` at 91bd2d0c (61f1dce5, "Validation 2026-12-22 (validator, linux-gfx942)"). Its only port failure is the same 20 Grad-CAM errors in the full unit runner. Everything else is classified there as upstream, environment or ROCm library, and matches gfx1100. A failed platform has no pass to carry forward, so `carry-forward` does not apply; gfx942 needs a validator again at 380cc9e1. The delta is one arch-independent Python test file with no build input, so that validator does not need to repeat the build, lists 1 and 2, the fallback table or the integration suite (all unaffected). Recommendation: on gfx942, run `python ./tests/runner.py -p '^(test_set_determinism|test_vis_gradcam)$'` and the full unit runner pattern once, with `test_handler_mlflow` excluded as below, then record `completed` at 380cc9e1 if only the known hipCIM `test_read_malformats_2/_3` fail. The gfx942 validator also showed why the ROCm determinism is still needed: upstream's own test (b4dce70e copy) in that order gives failures=10, then 8, from MIOpen non-determinism. This fix keeps it in force. Its suggested candidate (`deterministic=torch.version.hip is not None or <current>`, `__enter__`/`__exit__` by hand) is equivalent; this commit uses `enterContext` and leaves non-ROCm builds untouched.

### What the review must check
1. The diff is `tests/visualize/test_vis_gradcam.py` only (`git diff --stat 91bd2d0c..380cc9e1`): `flags()` with the current enabled/benchmark/allow_tf32 and `deterministic=True`, under `torch.version.hip`, through `enterContext`; that no CUDA/CPU behavior remains from 588f5527 (setUp is a no-op there, no tearDown), and that the exact comparison is kept.
2. Whether setting `benchmark_limit`/`fp32_precision`/`depthwise_kernel` to torch defaults for the duration of the test (restored after) is acceptable, against passing them explicitly (version-dependent keywords).
3. The commit message: title, rationale (including that the old tearDown failed on CUDA too), Test Plan, sign-off; jargon and prose clean.
4. The evidence above: the paired runner command 20 errors -> OK, alone, pytest, and the two full-runner passes.
5. The new exclusion entry for `test_handler_mlflow::test_dataset_tracking`.
6. The gfx942 note above: no carry-forward, because gfx942 failed at 91bd2d0c for the same 20 errors, so it is revalidated, and that revalidation is narrow.

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. Radeon CuPy and hipCIM wheels: the documented Linux route (`monai[all_amd]`) installs amd-cupy 14.1.1 and amd-hipcim 26.6.0 wheels whose precompiled GPU code covers gfx90a/gfx942/gfx950 only, so on a Radeon (gfx1100) CuPy's thrust/cub sort fails with `hipErrorInvalidKernelFile` (71 unit errors) and hipCIM's GPU paths have no code. Recommendation: no change to MONAI's install docs in this port (it is a wheel-coverage gap, not MONAI's); report it to the amd-cupy and hipCIM owners with the validator's evidence (`strings <module>.so | grep amdgcn-amd-amdhsa--`, the 228 s source build that fixes it), and add one sentence to the docs only if those owners will not cover Radeon targets.
2. Licence caveat, torchvision and lukemelas weights: torchvision's README says its pretrained weights "may have their own licenses" (BSD-3 covers the code), and lukemelas EfficientNet-PyTorch states no separate weight licence. Both were run because the 2026-12-21 ruling allows them by name. Recommendation: keep the ruling as is (a test that loads them only checks shapes and numerics, and nothing ships the weights), and record in the ruling that it rests on the source being named, not on a weight licence.
3. Licence caveat, MONAI `testing_data` fixtures: the dataset card declares apache-2.0 for the whole dataset only, so "licence confirmed per file" cannot be met; the gfx942 validator read the card as sufficient and ran the four MONAI Generative fixture modules, the gfx1100 validator did not. Recommendation: accept the dataset-level card for the MONAI-authored Generative fixtures (test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer: small state dicts MONAI made for its own checkpoint-loading tests) so both platforms run the same set, and keep the re-hosted third-party files in that dataset (SENet, Swin UNETR SSL) excluded until checked one by one.

## Review 2026-12-22 (reviewer, linux-gfx1100): porter round 3, 91bd2d0c..380cc9e1

Verdict: **review-passed at 380cc9e12c5e2c1caef712124100b3c0ae6e2e3c.** Scope: the one commit of porter round 3, `[ROCm] Set GradCAM test determinism through cudnn.flags()` (`tests/visualize/test_vis_gradcam.py` only, +10 -6). The round 2 review of everything up to 91bd2d0c stands. No findings, so the squash list gains nothing. Nothing was pushed to the fork.

### Environment
The port3 job's venv copied with `cp -al` into this job's `$FLEET_VENV` (the dispatcher's 3.11 venv set aside). The 132 text files that named the port3 job were rewritten with `sed -i` (new inodes, so the other job's files are untouched). A `grep -rl` over the whole venv, binaries included, then finds only this job's id. Fork clone: a plain `cp -a` of the gfx1100 validator's clone, fetched, detached at each commit under test, with `protect-fork MONAI` run. Python 3.12.3, torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), RX 7900 XTX gfx1100, `HIP_VISIBLE_DEVICES` as pinned. Test env as porter round 3 (`PYTHONPATH=<src>`, `LD_PRELOAD` of hipCIM and libamdhip64, `ROCM_PATH`/`ROCM_HOME` unset, `TMPDIR=/tmp/r3monai`, MIOpen db and torch/HF caches in the job, `ulimit -c 0`, a `timeout` on every GPU run). Nothing was rebuilt; the delta is one Python test file.

### Evidence (gfx1100)
- `python ./tests/runner.py -p '^(test_set_determinism|test_vis_gradcam)$' --timeout 600`: at 91bd2d0c **Ran 23, FAILED (errors=20)**, all 20 `RuntimeError: not allowed to set torch.backends.cudnn flags after disable_global_flags; please use flags() context manager instead`; at 380cc9e1 **Ran 23, OK**. The log shows `TestSetDeterminism` running before `TestGradientClassActivationMap` in the same process.
- Module alone: `python ./tests/runner.py -p '^test_vis_gradcam$'` **Ran 20, OK**. `python -m unittest tests.utils.test_set_determinism tests.visualize.test_vis_gradcam` **Ran 23, OK** (three times). `python -m pytest -q tests/visualize/test_vis_gradcam.py` **20 passed**.
- Flags set and restored per test (a probe that records `(enabled, benchmark, benchmark_limit, deterministic, allow_tf32, fp32_precision, depthwise_kernel)` at `startTest`, inside each test and at `stopTest`, after the cleanups). The process starts from a non-default `benchmark=True, allow_tf32=False`, so a restore to torch's defaults would show. With global flags enabled and with `disable_global_flags()`: 20 run, 0 errors, `deterministic` True inside every test, the other flags unchanged inside (benchmark and allow_tf32 kept), and **0 tests whose flags differ after the test from before it**.
- Exact comparison kept: `assert_allclose(result, result2)` in `test_shape` has no tolerance arguments, as in upstream b4dce70e, so `np.testing.assert_allclose` defaults apply (rtol 1e-7, atol 0). The diff touches only `setUp`.
- Non-ROCm builds (CPU, CUDA hidden, `torch.version.hip = None` set after `disable_global_flags()`): 91bd2d0c's file gives 20 run, **20 errors** (the same RuntimeError, from its unconditional `tearDown`); 380cc9e1's file gives 20 run, 0 errors; upstream b4dce70e's file gives 20 run, 0 errors. The probe with `hip=None` shows `deterministic` False inside every test, so setUp does nothing. `git diff b4dce70e 380cc9e1 -- tests/visualize/test_vis_gradcam.py` is one hunk, a `setUp` whose whole body is under `if torch.version.hip is not None:`. A non-ROCm build therefore runs upstream's test unchanged.
- For the record: upstream's file (b4dce70e copy, deleted afterwards) passes on this gfx1100 both alone (3 of 3) and after `test_set_determinism` (3 of 3). The MIOpen non-determinism that makes the ROCm branch necessary was measured on gfx942 (upstream copy: failures=10, then 8). The fix is correct on both.
- Content checks: `python3 utils/jargon.py --port MONAI` clean; `utils/prose.py` clean on the commit message; `black --check -l 120`, `flake8 --max-line-length 120` and `isort --check` clean on the file. Message: `[ROCm]` title of 56 characters (the change is ROCm-only), rationale, "Authored with Claude.", Test Plan with literal commands, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, no Co-Authored-By, ASCII only. A child agent independently confirmed the commit-message claims: the old tearDown raised on every build, `flags()` is allowed after `disable_global_flags()`, and the comparison is unchanged.
- Notes record: `pytest tests/handlers/test_handler_mlflow.py --collect-only -k "not test_dataset_tracking"` collects 22 of 23 and drops only `test_dataset_tracking`, the one test that calls `monai.bundle.download`. The porter's exclusion entry is correct.

### Checked and not a finding
- `flags()` sets `benchmark_limit=10`, `fp32_precision="none"` and `depthwise_kernel="auto"` for the test and restores them afterwards. That covers the porter's question 2. On ROCm, `benchmark_limit` only produces MIOpen's "not supported" UserWarning. Passing them through would tie the test to a torch version.
- If a process has set cuDNN TF32 precision through the new API (`torch.backends.cudnn.conv.fp32_precision = ...`), reading `torch.backends.cudnn.allow_tf32` raises ("cuDNN conv and cuDNN RNN have different TF32 flags ... mix of the legacy and new APIs"). `flags()` itself raises then even without the `allow_tf32` argument, because `set_flags()` reads it when it saves the old values (`torch/backends/cudnn/__init__.py:168`). So it is torch behavior that any `flags()` user shares. No code in `monai/` or `tests/` sets `fp32_precision` or cuDNN `allow_tf32` (`git grep`), so MONAI's suite cannot reach it.
- gfx942: the porter's note is correct that `carry-forward` does not apply, because gfx942 failed at 91bd2d0c. Its revalidation at 380cc9e1 can be narrow (the paired command and the full unit runner), because the delta has no build input.

## Validation 2026-12-22 (validator, linux-gfx1100): completed at 380cc9e1

Verdict: **completed** at 380cc9e12c5e2c1caef712124100b3c0ae6e2e3c (porter round 3, one test-only commit on 91bd2d0c, `tests/visualize/test_vis_gradcam.py` +10 -6). The one port failure at 91bd2d0c (20 Grad-CAM errors in upstream's single-process runner) is gone; every other result matches the 91bd2d0c run on this GPU, and the only failures left are the known, classified hipCIM `test_read_malformats_2/_3`. Nothing was pushed to the fork.

### Environment
- RX 7900 XTX (gfx1100, wave32), `HIP_VISIBLE_DEVICES` as pinned by the dispatcher, kept. `MAX_JOBS=16`.
- Venv: the porter round 3 job's (rx7900-20261221-183322) copied with `cp -al` into this job's `$FLEET_VENV` (the dispatcher's 3.11 venv set aside). The 132 text files naming the port3 job rewritten with `sed -i` (new inodes; the port3 files untouched), `__pycache__` dropped; `grep -rl` over the whole venv (binaries included) for the port3, gfx1100-validator and review3 job ids then found nothing, and no symlink points at another job. Python 3.12.3, torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), TheRock 10.2.0, the gfx1100 source-built CuPy v14.1.1, amd-hipcim 26.6.0. rocPyDecode is not in this venv (as in porter round 3), so the GPU rocJPEG cases skip in the unit runner; plan list 2 was not part of this delta's revalidation.
- Test env as the 91bd2d0c run: `PATH` venv and `$(rocm-sdk path --root)/bin` first, `PYTHONPATH=<src>`, `BUILD_MONAI=1`, `PYTORCH_ROCM_ARCH=gfx1100`, `LD_PRELOAD="<venv>/.../cucim/clara/libhipcim.so.26 $(rocm-sdk path --root)/lib/libamdhip64.so"` (defects `hipfile-exports-taskflow-symbols` and `therock-hiprtc-headers-core-runtime`), `ROCM_PATH`/`ROCM_HOME`/`LIBVA_DRIVERS_PATH`/`QUICKTEST` unset, `TMPDIR=/tmp/v2monai`, `OPENBLAS_NUM_THREADS=32`, `OMP_NUM_THREADS=1`, `TORCH_HOME`/`HF_HOME`/`TORCH_EXTENSIONS_DIR`/MIOpen db fresh and in the job, `ulimit -c 0`, a `timeout` on every GPU run, stdin `/dev/null`.

### Build from a clean tree (380cc9e1)
- Fresh `git clone https://github.com/AMD-Ecosystem/MONAI` into `projects/MONAI/src`, detached at 380cc9e1 (= `origin/moat-port`), local `dev`/`moat-port` at origin, `protect-fork MONAI` installed.
- `ROCM_HOME=$(rocm-sdk path --root) PYTHONPATH= $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -v -e <src>` under `timeit.sh MONAI compile`: **122 s, exit 0**. Log: `BUILD_MONAI_CPP=True`, `BUILD_MONAI_CUDA=True`, `TORCH_VERSION=21500`, `-DMONAI_ROCM_ARCH_LIST=gfx1100`, 0 `error:`, 35884 `-Wunused-value` (same count as 91bd2d0c).
- `strings monai/_C.so | grep amdgcn-amd-amdhsa--`: gfx1100 only. **Recorded target list:** `monai._C.rocm_arch_list()` = `'gfx1100'` (device `gcnArchName` gfx1100); `monai.transforms.spatial.functional._compiled_unsupported(cuda)` = False; `print_config`: `HAS_EXT=True, USE_COMPILED=True`, `monai._C.compiled_with_cuda: 1`.
- Integrity: `git -C projects/MONAI/src status --porcelain` lists only untracked hipify output (`*_hip.*`); no modified tracked files.

### Tests (all from the clone, `$FLEET_VENV/bin/python`)
- Paired: `python ./tests/runner.py -p '^(test_set_determinism|test_vis_gradcam)$' --timeout 600`: **Ran 23, OK** (91bd2d0c: Ran 23, errors=20). `TestSetDeterminism` runs before `TestGradientClassActivationMap` in the log, same process.
- Module alone: `python ./tests/runner.py -p '^test_vis_gradcam$' --timeout 600`: **Ran 20, OK**. `python -m pytest -q tests/visualize/test_vis_gradcam.py`: **20 passed**.
- Full unit runner, upstream order: `python ./tests/runner.py -p '^(?!test_integration|test_auto3dseg_ensemble|(?:test_ahnet|test_autoencoderkl|test_bundle_download|test_bundle_push_to_hf_hub|test_mmar_download|test_controlnet|test_densenet|test_diffusion_model_unet|test_efficientnet|test_flexible_unet|test_hovernet|test_milmodel|test_perceptual|test_perceptual_loss|test_perceptual_lpips|test_resnet|test_senet|test_swin_unetr|test_text_encoding|test_torchvision_fc_model|test_transchex|test_transformer|test_handler_mlflow)$).*(?<!_dist)$' --timeout 1200` (the 22 weight modules plus `test_handler_mlflow`, per "Excluded-weights list"): discovered 17530, **Ran 17527 tests in 1979 s, FAILED (failures=2, skipped=204), errors 0**. `test_set_determinism` (log line 380) precedes the Grad-CAM module, and all 20 Grad-CAM tests finished without error.
  - The 2 failures are `tests.utils.enums.test_wsireader.TestCuCIM.test_read_malformats_2/_3`: the known hipCIM behavior (dependency), identical to 91bd2d0c.
  - Against 91bd2d0c on this GPU (Ran 17553, failures 2, errors 91, skipped 203): the 20 Grad-CAM errors are gone; the 71 amd-cupy `radix_sort ... hipErrorInvalidKernelFile` errors are gone because this venv carries the gfx1100 source-built CuPy (as in porter round 3 and its review); the case count is exactly 91bd2d0c's minus the 23 `test_handler_mlflow` cases now excluded; one more skip. (Porter round 3 reported Ran 17719 for the same pattern; that log is gone and the difference is not explained here, but this run matches the 91bd2d0c discovery count exactly.)
- MLflow without the bundle download: `python -m pytest -v -rs tests/handlers/test_handler_mlflow.py -k "not test_dataset_tracking"`: **22 passed, 1 deselected**.
- Plan test list 1 (the 91bd2d0c command): **686 passed, 0 skipped, 0 failed** (163 s), the same as 91bd2d0c; `test_gmm.py` 5 cases, `test_spatial_gpu_support.py` 24 cases.
- `python -m pytest -v -rs tests/transforms/test_spatial_gpu_support.py`: **24 passed**.
- Weights: only the excluded-list pattern above ran; afterwards the job's `TORCH_HOME` and `HF_HOME` are empty, and no `.pt/.pth/.bin/.safetensors/.ckpt` was written under `~/.cache` or `TMPDIR` during the run.
- Telemetry note: the first two `timeit.sh MONAI compile/test` entries (exit 1, 2 and 4) are from running pip/runner from the MOAT root by mistake (timeit runs from there); they built or ran nothing.

### Not rerun (delta has no build input; 91bd2d0c evidence on this GPU stands)
Plan list 2 (F1 rocJPEG, F2 torch.cuda.gds), the missing-target fallback table, the allowed-weight and download-blocked module runs, and the integration suite. CUDA gate: `cuda-not-validated: no nvcc or conda on the gfx1100 host`; the delta is one Python test file, so the CUDA 12.8 compile check at 91bd2d0c (linux-gfx950) covers the compiled code at 380cc9e1.

### Content checks
`python3 utils/jargon.py --port MONAI`: clean. ROCm build documentation present (`docs/source/installation.md`, "GPU-enabled installation (AMD ROCm)").

## Validation 2026-12-22 (validator, linux-gfx942): completed at 380cc9e1

Verdict: **completed at 380cc9e12c5e2c1caef712124100b3c0ae6e2e3c** on MI300X (`gfx942:sramecc+:xnack-`, one GPU pinned through `HIP_VISIBLE_DEVICES`). This answers this platform's `validation-failed` at 91bd2d0c: the 20 Grad-CAM errors in the full unit runner are gone, and the only failures left are the two hipCIM `test_read_malformats_2/_3`, which that run classified as dependency (hipCIM behavior). Nothing was pushed to the fork.

### Environment
- The 91bd2d0c gfx942 validator job's venv copied with `cp -al` into this job's `$FLEET_VENV` (the dispatcher's 3.11 venv set aside as `venv.dispatcher-py311`). The 130 text files naming that job were rewritten with `sed -i` (new inodes; checked that the other job's copy still names itself), `__pycache__` dropped, and `grep -r` over the whole venv, binaries included, then finds no reference to the other job. The editable MONAI install was replaced by this job's build (finder maps `monai` to this job's clone). Same stack as that run: Python 3.12.3, torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), TheRock ROCm 10.2.0, amd-cupy 14.1.1, amd-hipcim 26.6.0, NumPy 2.5.5, MLflow 3.19.0, pytest 9.2.0.
- Fork: fresh `git clone` of AMD-Ecosystem/MONAI, detached at 380cc9e1, `protect-fork MONAI` run. rocPyDecode 8f3f715f6ecf rebuilt in the job dir with the same commands as the 91bd2d0c run, so the unit run has the same rocJPEG coverage.
- Test env as the 91bd2d0c run: `PYTHONPATH=<src>:<rocpyjpeg>/lib`, `LD_PRELOAD=<devel>/lib/libamdhip64.so`, `ROCM_PATH`/`LIBVA_DRIVERS_PATH` unset, `BUILD_MONAI=1`, MIOpen db, `TORCH_EXTENSIONS_DIR`, `HF_HOME` and `TORCH_HOME` private to the job (MIOpen db started empty), `HF_TOKEN` unset, `OPENBLAS_NUM_THREADS=32`, `OMP_NUM_THREADS=1`, `TMPDIR=/tmp/v2942m`, `ulimit -c 0`, a `timeout` on every GPU run, no `QUICKTEST`. Runner processes import `cucim` before torch (the `hipfile-exports-taskflow-symbols` workaround): `$PY -c "from cucim import CuImage; import runpy, sys; sys.argv=['tests/runner.py']+sys.argv[1:]; runpy.run_path('tests/runner.py', run_name='__main__')" <args>`.

### Build (clean clone at 380cc9e1)
`BUILD_MONAI=1 PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=48 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -v -e <src>`: 211 s, `BUILD_MONAI_CPP=True, BUILD_MONAI_CUDA=True, TORCH_VERSION=21500`, every compile line carries `-DMONAI_ROCM_ARCH_LIST=gfx942`, and `_C.so` carries only `amdgcn-amd-amdhsa--gfx942`. Warnings identical to the 91bd2d0c build (35894 `warning:` lines: 35884 unchecked `hipError_t` `-Wunused-value`, 4 deprecations, 4 attributes). `print_config`: rev 380cc9e1, `HAS_EXT=True, USE_COMPILED=True`, `monai._C.compiled_with_cuda: 1`. Recorded target list `monai._C.rocm_arch_list()` = `'gfx942'`; `_compiled_unsupported(cuda:0)` False. (One earlier attempt exited 1 in 1 s because the wrapper ran pip from the MOAT checkout instead of the clone; the telemetry row with exit 1 is that.)

### Results
| run | command | result | at 91bd2d0c on this GPU |
|---|---|---|---|
| paired runner | `tests/runner.py -p '^(test_set_determinism\|test_vis_gradcam)$' --timeout 600` | **Ran 23, OK** (`TestSetDeterminism` runs before `TestGradientClassActivationMap` in the same process) | errors=20 (`python -m unittest` pairing) |
| module alone | `tests/runner.py -p '^test_vis_gradcam$' --timeout 600` | **Ran 20, OK** | OK |
| unittest pairing | `python -m unittest tests.utils.test_set_determinism tests.visualize.test_vis_gradcam` | **Ran 23, OK** | FAILED (errors=20) |
| full unit runner, upstream order | `tests/runner.py -p '^(?!test_integration\|test_auto3dseg_ensemble\|(?:<22 weight modules>\|test_handler_mlflow)$).*(?<!_dist)$' --timeout 1200` | **Ran 17530 in 2727 s, failures=2, errors=0, skipped=203** | Ran 17553, failures=2, errors=20, skipped=203 |
| MLflow minus the bundle download | `pytest -v -rs tests/handlers/test_handler_mlflow.py -k "not test_dataset_tracking"` | **22 passed, 1 deselected** | (ran inside the unit runner, `test_dataset_tracking` included) |
| plan test list 1 | the list-1 `pytest` command of the 91bd2d0c run | **686 passed, 0 skipped, 0 failed** (162 s); test_gmm 5, bilateral/PHL CUDA 19, test_spatial_gpu_support 24 | 686 passed |
| spatial GPU support | `pytest -v tests/transforms/test_spatial_gpu_support.py` | **24 passed** | 24 passed |

- Unit runner: `test_set_determinism` (log line 28086) runs before the Grad-CAM module (line 28935), and all 20 Grad-CAM tests finish without error. The 23 fewer tests than at 91bd2d0c are exactly `test_handler_mlflow` (23 tests, excluded from the runner per porter round 3 and run above without `test_dataset_tracking`). The 2 failures are `tests.utils.enums.test_wsireader.TestCuCIM.test_read_malformats_2/_3`, the same `(RuntimeError, ValueError, OpenSlideError) not raised` the 91bd2d0c run classified as hipCIM behavior (dependency, untouched by the port). No other failure or error. 18 rocJPEG test cases ran in the runner.
- Weights: the 22-module exclusion plus `test_handler_mlflow::test_dataset_tracking`, per the 2026-12-21 ruling. After all runs `HF_HOME` and `TORCH_HOME` in the job are empty, so nothing was downloaded.
- Delta check: `git diff --stat 91bd2d0c 380cc9e1` is `tests/visualize/test_vis_gradcam.py` only (+10 -6); no build input changed. The plan test list 2, the missing-target fallback table, the optional-dependency set, the allowed-weight modules and the integration suite at 91bd2d0c are unaffected by this delta and were not rerun.

### CUDA gate
Not rerun: the CUDA 12.8 compile check at 91bd2d0c (linux-gfx950 section above) still describes this head, because the delta is one Python test file with no compile input. No CUDA toolkit on this host.

### Content checks
`python3 utils/jargon.py --port MONAI`: clean (local `dev` at b4dce70e, `moat-port` at 380cc9e1). ROCm build documentation as recorded at 91bd2d0c (`docs/source/installation.md`), unchanged by the delta. `git -C projects/MONAI/src status --porcelain` shows no modified tracked files (only untracked build output).

## Ruling 2026-12-22 (jeffdaily): CuPy for Radeon validation

The gfx1100 revalidation after porter round 4 installs MOAT's CuPy release in place of `amd-cupy`: `cupy-rocm-10-2` 14.2.0 from https://github.com/ROCm/cupy/releases/tag/v14.2.0-amd0 (installed by URL with `rocm[libraries]` 10.2; uninstall any other `cupy`/`amd-cupy` first). Its wheels carry code for every ROCm 10.2 target, gfx1100 included; `amd-cupy` 14.1.1 (only on `https://pypi.amd.com/rocm-10.0.0/simple/`) carries gfx90a/gfx942/gfx950 only, which caused the 71 CuPy sort errors on gfx1100. Rerun those modules. hipCIM stays excluded on gfx1100: `amd-hipcim` 26.6.0 (rocm-10.0 index only, cp312) has GPU code for gfx942/gfx950 only, and the Radeon coverage comes from MOAT's `cucim` project, whose planner started 2026-12-22. gfx942 keeps `amd-cupy` and `amd-hipcim`. MONAI's `all_amd` extra is upstream's (#9161) and is not changed by this port.
## Ruling 2026-12-22 (jeffdaily): direct `_C` entry points must raise on a missing ROCm target

Answers round-2 question 1 (porter and reviewer recommended leaving it). On ROCm, a direct call into a `monai._C` GPU kernel must raise a clear error when the extension has no code for the device, instead of silently returning wrong values. ROCm only; CUDA builds stay as upstream. Resample, SpatialResample and Warp keep their `grid_sample` fallback.

## Porter round 4 (2026-12-22, linux-gfx942): direct `_C` calls raise on a missing ROCm target

Base 380cc9e1; one new commit, nothing amended, rebased or force-pushed. New head 5c0c6d9b1ff20ad21a76187a0c02dff6793510d4, `[ROCm] Raise when _C has no code for the GPU a layer runs on`.

### The change
- New `monai/utils/rocm.py`. Round 2's target table and match rule moved there from `transforms/spatial/functional.py` unchanged (`rocm_target_supported`). `missing_rocm_target(device)` returns the device's target and the compiled targets when none covers it, otherwise None. It returns None at once for a non-GPU device or when `torch.version.hip` is None; the lookup behind it is cached per device index (`functools.cache` on `_missing_target`). `check_rocm_target(tensor)` raises.
- `_compiled_unsupported()` now uses `missing_rocm_target` on ROCm, so the fallback and the error share one decision. Its CUDA branch is untouched.
- The error (gfx90a build on this GPU): `monai._C has no code for cuda:0 (gfx942:sramecc+:xnack-), it was compiled for: gfx90a. Rebuild the MONAI extensions from source with this GPU's target in PYTORCH_ROCM_ARCH, for example: PYTORCH_ROCM_ARCH=gfx942 BUILD_MONAI=1 pip install --no-build-isolation -e .`
- `docs/source/installation.md`: the ROCm note on build targets now also says that these layers raise.
- No information still means no error: a `_C` with an empty `rocm_arch_list()`, or without that function, behaves as before (accepted in the round-2 review).

### Every Python entry into a `_C` GPU kernel
The 14 kernel bindings of `ext.cpp`, compared with every `_C.<name>(` call under `monai/`: each binding is called from the places below and nowhere else, and each call has the check in front of it. The other bindings (`compiled_with_cuda`, `max_compute_capability`, `monai_torch_version`, `rocm_arch_list`) launch nothing.

| Python entry | kernels | file |
|---|---|---|
| `grid_pull` (`_GridPull`) | `grid_pull`, `grid_pull_backward` | `networks/layers/spatial_transforms.py` |
| `grid_push` (`_GridPush`) | `grid_push`, `grid_push_backward` | same |
| `grid_count` (`_GridCount`) | `grid_count`, `grid_count_backward` | same |
| `grid_grad` (`_GridGrad`) | `grid_grad`, `grid_grad_backward` | same |
| `BilateralFilter` (approximate and exact) | `bilateral_filter`, forward and backward | `networks/layers/filtering.py` |
| `PHLFilter` (no backward upstream) | `phl_filter` | same |
| `CRF` block | `phl_filter` through `PHLFilter` | `networks/blocks/crf.py` (unchanged) |
| `TrainableBilateralFilter`, `TrainableBilateralFilterFunction` | `tbf_forward`, `tbf_backward` | `networks/layers/filtering.py` |
| `TrainableJointBilateralFilter`, `TrainableJointBilateralFilterFunction` | `tjbf_forward`, `tjbf_backward` | same |
| `LLTM`, `LLTMFunction` | `lltm_forward`, `lltm_backward` | `networks/layers/simplelayers.py` |
| `Resample`, `SpatialResample` and what builds on them, `Warp`, `DVF2DDF` | `grid_pull` | unchanged: `grid_sample` when the target is missing |

`PHLFilter` checks before it scales the caller's `features` in place, so a refused call leaves them unchanged. Not covered: user code that calls `monai._C.<kernel>` itself, and `GaussianMixtureModel`, which is not in `_C` (questions 1 and 2).

### Hardware evidence (MI300X, `gfx942:sramecc+:xnack-`)
Two `_C` builds of the same C++ sources: gfx942 in the clone, and gfx90a only in a separate worktree (`PYTORCH_ROCM_ARCH=gfx90a python setup.py build_ext --inplace`), one GPU target each (`strings`). The clone's gfx942 build was never replaced, so nothing needed restoring. One process per entry point: fixed inputs, forward, backward where there is one, then one more kernel launch. "Off by" is the maximum absolute difference from the gfx942 result at 380cc9e1.

| entry | gfx90a build at 380cc9e1: forward / backward off by, no error raised | gfx90a build, new | gfx942 build, new: forward / backward off by |
|---|---|---|---|
| grid_pull | 0.95 / 4.0 | raises | 0 / 4.8e-7 |
| grid_push | 2.3 / 1 | raises | 1.2e-7 / 0 |
| grid_count | 3.6 / 1 | raises | 4.8e-7 / 0 |
| grid_grad | 0.92 / 7.6 | raises | 0 / 9.5e-7 |
| BilateralFilter, approximate | 0.72 / 1 | raises | 1.2e-7 / 0 |
| BilateralFilter, exact | 0.76 / 1 | raises | 0 / 0 |
| PHLFilter | 0.54 / - | raises | 6e-8 / - |
| CRF | `CUDA error: invalid argument` from a later operation | raises | 1.2e-7 / - |
| TrainableBilateralFilter | 0.92 / 2 | raises | 0 / 0 |
| TrainableJointBilateralFilter | 0.88 / 1.2 | raises | 0 / 0 |
| LLTM | 1.9 / 3.8 | raises | 0 / 0 |

- At 380cc9e1 on the gfx90a build, the next launch then failed (`device kernel image is invalid`, `invalid kernel file` or `invalid argument`). With the change it works after every raise.
- The gfx942 differences are run-to-run noise: two runs of 380cc9e1 differ by up to 5.2e-7 in the same entries.
- The backward functions called on their own with real GPU tensors on the gfx90a build: all 18 call paths of the new test's table raise.
- Resample, SpatialResample and Warp do not raise. gfx90a build: `grid_sample` 1 call, `grid_pull` 0, max difference from the native path 0 for all three. gfx942 build: `grid_pull` 1, `grid_sample` 0, max 5.7e-7 / 0 / 4.2e-7.

### Tests
- New `tests/networks/layers/test_rocm_missing_target.py`, 39 cases: 18 call paths (10 forward, 8 backward) that must raise without reaching the kernel; the same 18 reaching the kernel for a covered device, a generic target, a build with no recorded targets, CPU tensors, and `torch.version.hip` None (for the last two the target list is not read); `PHLFilter` features unchanged; one lookup per device; a device without an index. Build, device and kernels are mocked on fake tensors.
- `test_spatial_gpu_support.py` (24 cases, same assertions): drops the per-device cache around its mocks and imports the match rule from its new place.
- Both files: **63 passed** on the gfx942 build and on the gfx90a build; **61 passed, 2 skipped** with `HIP_VISIBLE_DEVICES=-1`. With the check disabled in a scratch copy, 20 of the 39 new cases fail.
- Tests ran from a `git archive` export of the commit's tree (fa43c850, identical to the commit's) with the clone's `_C.so`, so the GMM tests' run-time extension build did not point at a checkout.
- Plan test list 1 plus the new file: **725 passed, 0 skipped, 0 failed** (686 + 39). Plan test list 2: **98 passed, 8 skipped**, as before. `test_handler_mlflow.py -k "not test_dataset_tracking"`: 22 passed. `^(test_set_determinism|test_vis_gradcam)$` in one runner process: Ran 23, OK.
- Full unit runner, same pattern and exclusions as the gfx942 validation at 380cc9e1: **17569 tests, failures=2, errors=0, skipped=203**, against 17530 / 2 / 0 / 203 there; the 39 more are the new file. The 2 failures are the same `TestCuCIM.test_read_malformats_2/_3` (hipCIM behavior).
- **That run was split, not one process:** `tests/runner.py -s <directory>` once per test directory, up to 8 jobs at a time (15 minutes instead of 45). The union was checked: 17569 unique test ids, no selected module left out except `tests/test_utils.py`, which has no tests. State leaking from one directory's tests into another's is therefore not covered here; the validator's single-process run covers it.
- black, isort and ruff (the repository's settings) are clean on the changed Python files. The repository no longer configures flake8 (`--flake8` is an alias for ruff); flake8 run by hand reports one N812 on an import line that was there before and that the ruff settings ignore. pyrefly: 0 errors. `prose.py` on the message and `jargon.py --port MONAI`: clean.

### Environment (built fresh in the job, nothing copied)
Python 3.12.3 venv; TheRock ROCm 10.2.0 and torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), torchvision 0.29.2, from `https://stable.repo.amd.com/rocm/whl-next/`; amd-cupy 14.1.1, amd-hipcim 26.6.0, NumPy 2.5.5, pytest 9.2.0; rocPyDecode 8f3f715 built in the job. Test environment as in the 380cc9e1 validation. Two notes for the next job: `print_dependencies.py` is now `monai/config/print_dependencies.py`, and pytest is not in its lists, so install `pytest pytest-timeout`.

### What the review must check
1. The table of entries above is complete, and every `_C` kernel call has the check in front of it, on the tensor whose device the C++ code dispatches on.
2. CUDA and CPU behavior is as upstream: `missing_rocm_target` returns before any lookup when `torch.version.hip` is None or the device is not a GPU, and the CUDA branch of `_compiled_unsupported` is unchanged.
3. The per-device cache: neither the build nor a device changes within a process, and the tests that mock them clear it before and after.
4. Resample, SpatialResample and Warp cannot raise: they and the check use the same cached decision on the same device.
5. The error text, and its rebuild command for a feature mismatch (it names the processor without `xnack`/`sramecc`, which matches either setting).
6. **CUDA nvcc compile check: not owed for this round.** `git diff 380cc9e1..5c0c6d9b -- setup.py monai/csrc monai/_extensions` is empty, so the mi355 check at 91bd2d0c still describes the compiled code. The CUDA GPU run listed there is still owed.
7. The commit message against the evidence here, and the split unit run.

After review, both platforms need validation again at 5c0c6d9b. The delta is Python only. On gfx1100, a build for another target (gfx1101 was used before) should show the same table.

### PR-body text for the limitation that remains
> On ROCm, layers that call the compiled `monai._C` kernels directly (`grid_pull` and its siblings, the bilateral and permutohedral filters, `LLTM`) raise an error when the extension was built without code for the GPU in use. CUDA builds are unchanged: there, as before this PR, the kernels do not check for launch errors, so an extension built without the GPU's architecture can return wrong values from these layers without an error.

This replaces the "known limitation" wording proposed in round 2 (porter question 1, reviewer question 1).

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. `GaussianMixtureModel` has the same silent failure on ROCm, outside `_C`. It compiles its kernels at run time for the targets in `PYTORCH_ROCM_ARCH`. Measured here with `PYTORCH_ROCM_ARCH=gfx90a` set while running on gfx942: `learn` and `apply` return, the output is all zeros (sum 0, against 256 with gfx942), and the next launch raises `invalid device function`. It happens only when that variable is set at run time and leaves out the GPU, or, from reading `loader.py` (not run), when a cached build is reused on a different GPU, because the cache name does not include the target. Recommendation: fix it in a small follow-up round on this port, by having `load_module` build for the current GPU on ROCm and put the target in the cache name.
2. User code that calls `monai._C.grid_pull(...)` itself, bypassing `monai.networks.layers`, still gets no error. Recommendation: leave it. `_C` is a private module, nothing in MONAI calls it that way, and covering it means a check in the shared C++ sources, with a new nvcc check.

## Review 2026-12-22 (reviewer, linux-gfx942): porter round 4, 380cc9e1..5c0c6d9b: review-passed

Scope: the one commit 5c0c6d9b (`[ROCm] Raise when _C has no code for the GPU a layer runs on`). Verdict: **review-passed at 5c0c6d9b1ff20ad21a76187a0c02dff6793510d4**, nothing blocking. One squash-list item, one correction to these notes, three questions for Jeff. A child agent checked the source claims (check coverage, fallback gates, cache, CPU/CUDA behavior, message, current-device gap); the GMM correction rests on the measurement below. Nothing was pushed to the fork.

### Environment
- The round-4 porter job's venv copied with `cp -al` to `$FLEET_VENV` (the dispatcher's venv set aside); 129 text files naming that job rewritten with `sed -i`, `__pycache__` dropped, then `/usr/bin/grep -rl` for the job id over the venv, binaries included: none. The porter's own copy still names itself. Trap: `grep` in the agent's shell is a wrapper that honors `.gitignore`, and a uv venv has a `.gitignore` of `*`, so a plain `grep -r` reports no references whatever the truth; use `/usr/bin/grep`.
- Fresh fork clone at 5c0c6d9b, `protect-fork MONAI` run. `_C` built twice from it: gfx942 in the clone, gfx90a only in a throwaway worktree (`PYTORCH_ROCM_ARCH=<target> python setup.py build_ext --inplace`), one GPU target each (`strings`, `rocm_arch_list()`). rocPyDecode 8f3f715f6ecf rebuilt. Tests ran from `git archive` exports of 380cc9e1 and 5c0c6d9b with those `_C.so` files, so no run-time build pointed at a checkout. torch 2.15.0+rocm10.2.0, MI300X `gfx942:sramecc+:xnack-`, the pinned GPU, `ulimit -c 0`, a timeout on every GPU run.

### Entry points on hardware (11 cases: the 4 grid functions, both bilateral modes, PHLFilter, CRF, both trainable filters, LLTM; one process each)
| run | result |
|---|---|
| gfx90a build, 380cc9e1 | the defect reproduces: 9 of 11 forwards return, off by 0.51 to 14 from the gfx942 result, and the next launch raises; CRF and LLTM raise from the launch after the kernel (`invalid argument`, `device kernel image is invalid`) |
| gfx90a build, 5c0c6d9b, forward | all 11 raise the new error; the next launch works |
| gfx90a build, 5c0c6d9b, backward | all 9 that have a backward raise it through the autograd engine (forward kernel replayed from recorded gfx942 returns, real check and real backward); the next launch works |
| gfx942 build, 5c0c6d9b against 380cc9e1 | equal within run-to-run differences: at most 9.5e-7, except grid_count forward 4.8e-6, and two runs of 380cc9e1 differ by the same 9.5e-7 and 4.8e-6 |
| gfx942 build, `torch.version.hip = None` | runs, same differences |
| CPU tensors, gfx90a build at 5c0c6d9b against 380cc9e1 | identical (0), outputs and gradients |

- Fallback: Resample, SpatialResample, Warp and DVF2DDF on the gfx90a build call `grid_sample` 1/1/1/3 times and `grid_pull` 0 times, and equal the native path exactly. On the gfx942 build they use `grid_pull`, within 8.6e-7 of native.
- The commit's reproducer: on the gfx90a build 380cc9e1 prints 332.77 (CPU) and 0 (GPU); 5c0c6d9b raises.
- `torch.compile` of a module calling `grid_pull`: same result as eager on the gfx942 build, raises the same error on the gfx90a build. Dynamo adds a warning about the cached function; the kernel call was already a graph break.
- Inventory: 14 kernel bindings in `ext.cpp`, 17 Python call sites, a check before each. No missed entry. `USE_COMPILED` has three gates (`Resample`, `spatial_resample`, `Warp`), each on the same device and cached decision as the check, so none can start raising.
- Deleting each of the 17 checks in turn makes the new test file fail every time, in the matching case.
- Cost: 0.42 us per check on a GPU tensor, 0.28 us on a CPU tensor, 93 us for the first one; the smallest `grid_pull` tried (8x8x8) takes 25.6 us per call. With `hip = None` or a CPU tensor the cache is not touched.
- Error text: its rebuild command works on a stale tree. The editable build step (`setup.py editable_wheel`, `PYTORCH_ROCM_ARCH=gfx942`) over an in-place gfx90a `_C.so` replaced it with a gfx942-only one. Run without installing, because the unit runner was using the venv.

### Tests
- `test_rocm_missing_target.py` and `test_spatial_gpu_support.py`: 63 passed on each build; 61 passed, 2 skipped without a GPU.
- The second Test Plan command (filtering, grid_pull, lltm, warp): 365 passed. `test_gmm.py`: 5 passed.
- Full unit runner, one process (`tests/runner.py` with the pattern and exclusions of the 380cc9e1 validation, `cucim` imported first, no split): **Ran 17569 in 2583 s, failures=2, errors=0, skipped=203**. The failures are the known hipCIM `TestCuCIM.test_read_malformats_2/_3`. Same counts as the porter's split run, so no interaction between directories was hidden.
- black, isort, ruff (the repository's settings), `jargon.py --port MONAI` and `prose.py` on the message: clean. flake8 is not configured in the repository; run by hand it reports E203, E501 and N812 on lines the commit does not touch. Title 60 characters, `[ROCm]`, signed off, "Authored with Claude.", no Co-Authored-By.
- `git diff 380cc9e1..5c0c6d9b -- setup.py monai/csrc monai/_extensions pyproject.toml` is empty: no new nvcc check is owed.

### Squash list (commit message only, not blocking)
- 5c0c6d9b says the gfx942 results equal the earlier ones "to within 1e-6; two runs without it differ by up to 5e-7". That holds for the porter's inputs only. Suggested: "differ from before this change by up to 5e-6, the same size as the difference between two runs without it."

### Correction to "Porter round 4", question 1
The porter's unrun reading, that a cached GaussianMixtureModel build is reused on a different GPU because the cache name lacks the target, does not hold. Measured: a cache directory holding a gfx90a build, reused by a new process with `PYTORCH_ROCM_ARCH=gfx942`, and by another with it unset, was recompiled for gfx942 both times and gave the right result (sum 256). With the variable unset PyTorch compiles for the visible GPUs. What remains is the case the porter measured, reproduced here: `PYTORCH_ROCM_ARCH=gfx90a` set at run time returns all zeros, and the next launch raises `invalid device function`.

### Remaining gap, there before this commit (not blocking, not measured)
From the source: the C++ kernels launch on the current device (`getCurrentCUDAStream()` or a plain launch, no device guard anywhere in `monai/csrc`), while the check uses the tensor's device. They differ only when a tensor on `cuda:1` is used while `cuda:0` is current. If the two GPUs have different targets and the build covers only the tensor's, the check passes and the kernel can still launch where there is no code. One GPU is pinned in this job, so it was not run.

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. GaussianMixtureModel (porter question 1): fix the silent zeros? Recommendation: yes, before the platforms revalidate, so they validate once. Smaller than the porter proposed: on ROCm, raise in `load_module` when `PYTORCH_ROCM_ARCH` is set and does not cover the GPU, reusing `rocm_target_supported`. No cache-name change, and no overriding of a variable the user set.
2. Direct `monai._C.grid_pull(...)` calls from user code (porter question 2): cover them? Recommendation: no, agreeing with the porter. `_C` is private, nothing in MONAI calls it that way, and it would need a check in the shared C++ sources plus a new nvcc check.
3. The mixed-GPU gap above: act on it? Recommendation: leave it out of this port. It needs GPUs of different targets, an incomplete build and a non-current device together; the missing device guard is upstream's and affects CUDA too, so it fits a separate upstream fix.

## Ruling 2026-12-22 (jeffdaily): GaussianMixtureModel must not return unwritten output silently

Answers round-4 question 1 (porter and reviewer). On ROCm, `load_module` raises the same kind of error as the `_C` check when `PYTORCH_ROCM_ARCH` is set and does not cover the current GPU. Unset: no change. No cache-name change. CUDA and CPU stay as upstream.

## Porter round 5 (2026-12-22, linux-gfx942): `load_module` raises when `PYTORCH_ROCM_ARCH` leaves out the GPU

Base 5c0c6d9b; one new commit, nothing amended, rebased or force-pushed. New head aa41f78e81300e7e2e36c00791626a0399e332b0, `[ROCm] Raise when PYTORCH_ROCM_ARCH leaves out the GPU in load_module` (69 characters).

### The change
- `monai/utils/rocm.py`: new `check_requested_rocm_targets(name)`. It reads `PYTORCH_ROCM_ARCH` and compares it with the current device through round 4's `rocm_target_supported` (same generic-target table and feature rule). Not cached, because the variable can change within a process.
- `monai/_extensions/loader.py`: `load_module` calls it right after the module-name check, before anything is compiled. This is the only run-time build in `monai/`, and `GaussianMixtureModel` its only user there. The cache name is unchanged.
- The error: `The extension gmm would have no code for cuda:0 (gfx942:sramecc+:xnack-), PYTORCH_ROCM_ARCH requests it for: gfx90a. Unset PYTORCH_ROCM_ARCH to compile for the visible GPUs, or add this GPU's target to it, for example: PYTORCH_ROCM_ARCH=gfx942`
- It returns before looking at the device when `torch.version.hip` is None, when no GPU is available, and when the variable is unset or empty.
- The device compared is the current one: `load_module` has no tensor, and `gmm.cpp` allocates its parameters on the current device.
- `docs/source/installation.md`: one sentence in the ROCm note on build targets.

### Two things that a plain reuse of the matcher would have broken (measured at 5c0c6d9b first)
- **Commas.** PyTorch splits the variable at spaces and semicolons only, but the compiler accepts `--offload-arch=gfx90a,gfx942`, so `PYTORCH_ROCM_ARCH=gfx90a,gfx942` works. The check splits at commas too.
- **`native` and `amdgcnspirv`** work and cannot be compared with a device name. A list holding any target that does not start with `gfx` is not checked, so such a list can still fail silently (question 1).

### Correction to round 4: the output is unwritten, not always zeros
Round 4 and its review report all zeros with `gfx90a`. That depends on what the memory held. With a smaller input (the commit's reproducer: 1 channel, 8x8) 5c0c6d9b printed sums of 34.98, 35.15, 35.21 and 35.55 in four runs, where the right one is 64; in the three runs where it was compared, the first half of the output equaled the input features exactly. The commit message says "never written" for this reason.

### Hardware evidence (MI300X, `gfx942:sramecc+:xnack-`)
Fixed input (3 channels, 16x16, 2 classes, 2 components), one process, private source copy and private build directory per case, then one more kernel launch. "Same" is a maximum absolute difference of 0 between 5c0c6d9b and the new tree.

| `PYTORCH_ROCM_ARCH` | 5c0c6d9b | aa41f78e |
|---|---|---|
| unset | sum 256 | same |
| `gfx942` | sum 256 | same |
| `gfx90a,gfx942` | sum 256 | same |
| `gfx9-4-generic` | sum 256 | same |
| `native` | sum 256 | same |
| `amdgcnspirv` | sum 256 | same |
| `gfx90a` | sum 0, no error; next launch: `invalid device function` | raises; nothing compiled; next launch works |
| `gfx942:xnack+` | sum 0, no error; next launch: `invalid device function` | raises; nothing compiled; next launch works |

In one process, `gfx90a` raises, and after setting the variable to `gfx942` the model then runs (sum 256).

### Tests (all on tree d39467c3, the commit's tree)
- `test_rocm_missing_target.py`: 18 new cases, 57 in the file (5 that raise, each through `load_module` and `GaussianMixtureModel`; 13 that build, among them `gfx11-generic` on a gfx1100, separators, feature match, unset, empty, `hip` None, no GPU). Environment, device and `cpp_extension.load` are mocked. With the call in `load_module` removed in a scratch copy, the 5 raising cases fail.
- With `test_spatial_gpu_support.py`: **81 passed**; **79 passed, 2 skipped** with `HIP_VISIBLE_DEVICES=-1`.
- `test_gmm.py`: **5 passed** with the variable unset and **5 passed** with `gfx942`. With `gfx90a` all 5 fail with the new error, as they should. With no GPU and `gfx90a` set: 1 passed, 4 skipped, before and after the change.
- `filtering`, `test_grid_pull.py`, `test_lltm.py`, `blocks/warp`: **365 passed**.
- black, isort, ruff, flake8 (`--max-line-length 120`): clean on the three Python files. pyrefly: 0 errors. `jargon.py --port MONAI` and `prose.py` on the message: clean.
- Not run: the full unit runner (left to the validators), real CUDA hardware, a gfx11 GPU.

### Environment
The round-4 porter job's venv copied with `cp -al`; the 129 text files naming that job rewritten with `sed -i` (new inodes), `__pycache__` dropped, then `/usr/bin/grep -rl` over the whole venv, binaries included, and a symlink search: no reference left. `_C` built fresh for gfx942 in a `git archive` export under `agent_space/`; every test and run-time build used such exports and build directories in the job, never the fork clone. torch 2.15.0+rocm10.2.0, `ulimit -c 0`, the pinned GPU, a timeout on every GPU run.

### What the review must check
1. When the variable is unset or empty, and on CUDA and CPU, `load_module` behaves as at 5c0c6d9b.
2. No setting that works today raises: the separators, and the skip for targets that do not start with `gfx`.
3. The current device is the right one to compare with (`gmm.cpp` `init`, and the plain launches in `gmm_cuda.cu`).
4. The error text and the commit message against the evidence here, including "never written" in place of "all zeros".
5. The new import in `loader.py` creates no import cycle (`monai.utils.rocm` imports only torch and the standard library).
6. **nvcc check: not owed.** `git diff 5c0c6d9b..aa41f78e -- setup.py monai/csrc monai/_extensions` touches only `loader.py`, no compiled source. The CUDA GPU run listed in earlier rounds is still owed.
7. **After this review gfx942 and gfx1100 each revalidate once, at this head**, which covers rounds 4 and 5 together (both are validated at 380cc9e1). gfx1100 uses MOAT's `cupy-rocm-10-2` 14.2.0 wheel in place of `amd-cupy`, per the 2026-12-22 CuPy ruling above. On gfx1100, `PYTORCH_ROCM_ARCH=gfx11-generic` should run and `gfx90a` should raise.

The squash-list item from the round-4 review (the "1e-6" sentence of 5c0c6d9b) still stands.

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. A `PYTORCH_ROCM_ARCH` list holding a target that is not a GPU name is not checked, so `native` compiled on a host with a different GPU could still return unwritten output (not measured). Recommendation: accept it. The target `native` resolves to is known only to the compiler, both names work here, and raising on them would break working setups.

## Review 2026-12-22 (reviewer, linux-gfx942): porter round 5, 5c0c6d9b..aa41f78e: changes-requested

Scope: the one commit aa41f78e81300e7e2e36c00791626a0399e332b0. The `load_module` check itself is correct for every GPU-target value tried. One blocking finding, in the test file, which came in with round 4 (5c0c6d9b) and was missed by its review; one small gap to close in the same round. Child agents fact-checked both from the source. Nothing was pushed to the fork.

### Blocking
1. `tests/networks/layers/test_rocm_missing_target.py:176`: **the file fails on any install without a compiled `monai._C`, and upstream's CI has such a job.** 36 of the 39 round-4 tests error there (pytest counts 108 failures with subtests); the 18 new cases pass. The docstring says the file runs without `monai._C`.
   - Cause: `patch.object(module, "_C")` without a replacement makes `unittest.mock` inspect the original attribute (`hasattr(obj, "__func__")`). The original is the stub from `optional_import`, which raises `OptionalImportError` on any attribute.
   - Reach: `tests/min_tests.py` selects the file (checked by running its selection), and the `min-dep` job of `.github/workflows/ci_tests.yml` runs `./runtests.sh --min` on an install that never builds `_C` (`setup.py` defaults `BUILD_MONAI` to 0). An upstream PR would fail that job.
   - Fix, tried in a scratch copy: `patch.object(module, "_C", MagicMock())`. Without `_C`: 57 passed, 90 subtests passed, with and without a GPU; through the `min_tests` selection: Ran 57, 0 errors (108 errors at aa41f78e).
   - The next round must run this file, and `test_spatial_gpu_support.py`, on a tree with no `_C.so`. All earlier runs had one, which is why nobody saw it.

### Close in the same round (would not block alone)
2. `monai/utils/rocm.py:136`: a `PYTORCH_ROCM_ARCH` holding only separators (`" "`, `";"`, `","`) still returns unwritten output silently. The check treats it as unset, but PyTorch does not: it passes empty `--offload-arch` flags and the compiler falls back to gfx906. Measured on both commits: sum 0, no error, then `invalid device function`. The 2026-12-22 ruling covers it (set, and not covering the GPU). Fix, tried in a scratch copy: return early only when the variable is unset or empty, `if not os.environ.get("PYTORCH_ROCM_ARCH") or not all(...)`; all three values then raise and the next launch works. The error then lists no targets ("requests it for: ."), so word that case. Add a test case.

### `PYTORCH_ROCM_ARCH` on hardware (MI300X, `gfx942:sramecc+:xnack-`)
Fixed input, one process, source copy and build directory per case and commit, then one more kernel launch. "Same": maximum absolute difference 0 from 5c0c6d9b, and 0 from the unset result.

| value | 5c0c6d9b | aa41f78e |
|---|---|---|
| unset, `gfx942`, `gfx90a,gfx942`, `gfx9-4-generic`, `native`, `amdgcnspirv` | sum 256 | same |
| `gfx942:xnack-`, `gfx942:sramecc+`, `gfx942:sramecc+:xnack-`, `gfx942:xnack+;gfx942:xnack-` | sum 256 | same |
| `gfx90a, gfx942`, `gfx90a ; gfx942 ;`, ` gfx942 `, trailing tab, trailing newline | sum 256 | same |
| `gfx90a;native`, `gfx90a;amdgcnspirv` | sum 256 | same |
| `gfx90a`, `gfx942:xnack+`, `gfx942:sramecc-`, `gfx9-4-generic:xnack+` | sum 0, no error; next launch `invalid device function` | raises; next launch works |
| `GFX942` | build error | same build error |
| `gfx90a<TAB>gfx942` | build error | raises the new error |
| `" "`, `";"` (and `","`, run on aa41f78e only) | sum 0, no error; next launch fails | unchanged: finding 2 |

- **Feature suffixes are real misses, not false errors.** With `HSA_XNACK=1` the device reports `gfx942:sramecc+:xnack+`, and the check follows it: `gfx942:xnack+` then runs (sum 256, same) and `gfx942:xnack-` raises, where 5c0c6d9b returned 0 silently. Unset runs in both modes.
- One setting that worked now raises: in one process, create the model with the variable unset, then set it to `gfx90a` and create the same model again. 5c0c6d9b reuses the loaded build (sum 256); aa41f78e raises. Accepted: the variable does ask for the wrong GPU, and a fresh process would have failed.
- The commit's reproducer: 5c0c6d9b with `gfx90a` printed 35.02, 35.07, 35.12 and 35.27 in four runs; unset prints 64 on both commits; aa41f78e with `gfx90a` raises. The commit message's claims hold.

### CUDA, CPU, imports
- With `torch.version.hip` None and `gfx90a` set, the check returns without querying GPU availability or the device (mocks that raise on use). With no GPU and `gfx90a` set, `test_gmm.py` gives 1 passed, 4 skipped on both commits. No CUDA hardware was used.
- `monai.utils.rocm`, `monai._extensions.loader`, `monai._extensions`, `monai.networks.layers.gmm` and `monai` each import first in a fresh process: no cycle.
- `git diff 5c0c6d9b..aa41f78e -- setup.py monai/csrc pyproject.toml` is empty and `monai/_extensions` changes only `loader.py`: no nvcc check owed.
- The current device is the right one to compare: `gmm.cpp` allocates and `gmm_cuda.cu` launches on it, with no device guard. The check runs at creation only, so making a GPU with another target current afterwards is not caught (from the source; one GPU is pinned here).
- The documentation sentence is accurate. The one before it covers the unset case.

### Tests (with a gfx942 `_C` built here from the 5c0c6d9b export; its compiled sources equal aa41f78e's)
- Round-4 files: 81 passed; 79 passed, 2 skipped without a GPU. `test_gmm.py`: 5 passed unset, 5 passed with `gfx942`, 5 failed with the new error with `gfx90a`; 5 passed at 5c0c6d9b.
- filtering 119, grid_pull and lltm 226, warp 20: 365 passed.
- Mutants (run without `_C`, so against a baseline of 108 failures): removing the call, the comma, the `hip` test, the availability test, the non-GPU-name test, or using device 0 instead of the current one each adds 1 to 5 failures.
- black, isort, ruff, flake8 (`--max-line-length 120`), `jargon.py --port MONAI`, `prose.py` on the message: clean. Title 69 characters, `[ROCm]`, signed off, "Authored with Claude.", no Co-Authored-By.
- Not run: the full unit runner, CUDA hardware, a gfx11 GPU.

### Squash list
Nothing new from aa41f78e. The "1e-6" item of 5c0c6d9b still stands.

### Environment
The round-5 porter job's venv copied with `cp -al`, its references rewritten with `sed -i` (new inodes), `__pycache__` dropped; `/usr/bin/grep -rl` for that job id over the venv and a symlink search: none left. The porter's copy still names itself. Fresh fork clone with `protect-fork`; everything ran from `git archive` exports and build directories under `agent_space/`. torch 2.15.0+rocm10.2.0, the pinned GPU, `ulimit -c 0`, a timeout on every GPU run. Keep `LD_PRELOAD` from the job's `env.sh`: two runs that load many modules aborted without it.

### After the fix
gfx942 and gfx1100 each revalidate once, at the new head, covering rounds 4 to 6. The fix is small enough for a delta review.

### Question for Jeff (nothing acted on)
1. Leave `PYTORCH_ROCM_ARCH` lists that contain `native` or `amdgcnspirv` unchecked (porter question 1)? Recommendation: yes, agreeing with the porter. Both work here, alone and beside `gfx90a`. `amdgcnspirv` is not tied to one GPU, and `native` is resolved on the machine that compiles, which for this run-time build is normally the one that runs. What remains is a build directory shared between machines with different GPUs: the recorded flag is literally `native`, so nothing triggers a rebuild on the second machine (from the source, not run). Raising on these names would break working setups to cover that.

## Lesson for cuda-to-rocm: run mocked tests on a tree without the compiled extension

A test that mocks a compiled extension must also be run where the extension was never built, because upstream CPU CI often looks like that. On MONAI, `patch.object(module, "_C")` passed on every GPU host and failed without `_C`: with no replacement given, `unittest.mock` inspects the original attribute, and a lazy-import stub raises on any attribute access. Pass the replacement explicitly (`patch.object(module, "_C", MagicMock())`).

## Porter round 6 (2026-12-22, linux-gfx942): tests without `_C`, and separator-only `PYTORCH_ROCM_ARCH`

Base aa41f78e; three new commits, nothing amended, rebased or force-pushed. New head 2a75b2821b363ee634636218fa9557fb5b529eee.

- ab1e5d3c `[ROCm] Run the missing-target tests without a compiled monai._C` (review finding 1): `patch.object(module, "_C", MagicMock())`.
- 724e2254 `[ROCm] Raise when PYTORCH_ROCM_ARCH holds only separators` (review finding 2), with 5 new raising cases and 1 that builds.
- 2a75b282 `[ROCm] Run the missing-target tests on PyTorch's PyPI and CPU builds`: **not in the request.** The reviewer's fix makes the file pass with ROCm PyTorch, but not on the PyTorch builds `min-dep` installs, so that job would still have failed. It is a third commit because the first was already made and nothing is amended.

### Finding 1: the reviewer's fix was needed, and not enough
Whole file `test_rocm_missing_target.py`, no `_C` in the tree:

| PyTorch | aa41f78e | 724e2254 (reviewer's fix) | 2a75b282 |
|---|---|---|---|
| 2.15.0+rocm10.2.0, with and without a GPU | 108 failed, 39 passed | passes | 63 passed |
| 2.12.1 from PyPI (CUDA 13.0 build, triton 3.7.1), Python 3.11, no GPU | 108 failed, 39 passed | 59 failed, 45 passed | 63 passed |
| 2.12.1+cpu, Python 3.11 | 108 failed, 39 passed | 59 failed, 45 passed | 63 passed |

(pytest counts failed subtests, so failures can exceed the number of tests.)

- `min-dep` runs Ubuntu, Windows and macOS with PyTorch 2.12.1. Only the Linux builds were run here; the CPU-only one stands in for the Windows and macOS wheels.
- Cause 1: `patch.dict(sys.modules, ...)` drops every module imported while it is active. The first fake tensor imports parts of PyTorch that register operators; the second import raises (`Only a single TORCH_LIBRARY ...`). With triton 3.9.0 installed it aborted the process. The ROCm venv does not show it. Now only the `monai._C` entry is set and restored.
- Cause 2, CPU-only build: indexing a fake GPU tensor with `None` raises, and autograd recording a function on one aborts the process (`LLTM` has parameters). Now `unsqueeze`, and `torch.no_grad()` around the calls.
- The tests still catch the defects: with the check in front of the kernels disabled, 20 fail (the same number as in round 4); with the call in `load_module` removed, the 10 raising cases fail.
- The file through the selection of `tests/min_tests.py`: Ran 63, OK, in all three environments.

### Finding 2: separators, and also whitespace
- `check_requested_rocm_targets` returns early only when the variable is unset or empty. When no target is left the error says `PYTORCH_ROCM_ARCH requests it for: no GPU.`
- Beyond the review: a value holding only a tab or a newline, and `gfx90a;<TAB>`, were silent too (measured at aa41f78e). Targets are now stripped of whitespace, which closes all three.

MI300X (`gfx942:sramecc+:xnack-`), fixed input, private source copy and build directory per case, then one more kernel launch. "Same": maximum absolute difference 0 from aa41f78e and from the unset result.

| value | aa41f78e | new |
|---|---|---|
| `" "`, `";"`, `","`, `" ;, "`, tab, newline, `gfx90a;<TAB>` | sum 0, no error (built for gfx906, or gfx90a); next launch `invalid device function` | raises, nothing compiled, next launch works |
| unset, `gfx942`, `gfx90a,gfx942`, `gfx9-4-generic`, `native`, `amdgcnspirv` | sum 256 | same |
| `gfx942:xnack-`, `gfx942:sramecc+`, `gfx942:sramecc+:xnack-`, `gfx942:xnack+;gfx942:xnack-` | sum 256 | same |
| `gfx90a, gfx942`, `gfx90a ; gfx942 ;`, ` gfx942 `, trailing tab, trailing newline, `gfx942;<TAB>` | sum 256 | same |
| `gfx90a;native`, `gfx90a;amdgcnspirv` | sum 256 | same |
| `HSA_XNACK=1`: unset, `gfx942:xnack+` | sum 256 | same |
| `gfx90a`, `gfx942:xnack+`, `gfx942:sramecc-`, `gfx9-4-generic:xnack+`, `gfx90a<TAB>gfx942`; `gfx942:xnack-` with `HSA_XNACK=1` | raises | raises |
| `GFX942`, `<TAB>gfx942` | build error | build error |
| `<TAB>gfx90a` | build error | raises the new error |

- The commit's reproducer with `";"`: 35.53 and 35.49 in two runs at aa41f78e, raises now; unset prints 64 on both.
- Lists with `native` or `amdgcnspirv` are still not checked, as instructed (question 1).

### Tests
- `test_rocm_missing_target.py` (63 cases) and `test_spatial_gpu_support.py` (24), from exports of the commit: with `_C` **87 passed**; without `_C` **86 passed, 1 skipped** (that test needs `_C`); without a GPU 85 passed, 2 skipped in both trees; PyPI and CPU-only PyTorch 85 passed, 2 skipped.
- `test_gmm.py`: **5 passed** unset and **5 passed** with `gfx942`; with `gfx90a` and with `" "` all 5 fail with the new error, as they should; no GPU and `gfx90a` set: 1 passed, 4 skipped.
- filtering 119, grid_pull and lltm 226, warp 20: **365 passed**. These and the GMM runs came before 2a75b282, which changes only the mocked test file.
- black, isort, ruff, flake8 (`--max-line-length 120`), pyrefly on `rocm.py`, `jargon.py --port MONAI`, `prose.py` on the three messages: clean.
- Not run: the full unit runner, the whole `runtests.sh --min`, CUDA hardware, a gfx11 GPU, Windows or macOS.

### Two one-off events
- One GMM run with the variable unset gave 4 passed, 1 skipped. That test skips on "Error building extension"; five GMM runs were sharing one source tree, into which the run-time build writes `gmm_hip.hip`. The build message was not kept, so the race is the likely cause, not a proven one. Two unset runs and one `gfx942` run in private trees gave 5 passed each.
- Two processes in the ROCm venv segfaulted: one on aa41f78e's code while exiting after printing its result, one on the new code (`gfx942:sramecc+`) before printing anything. The second case passed in 4 of 4 repeats, and 30 plain imports (15 per commit) were clean. Cause not found; it happens on both commits.

### Environment
The round-5 review job's venv copied with `cp -al`; the 129 text files naming that job rewritten with `sed -i` (new inodes), `__pycache__` dropped, then `/usr/bin/grep -rl` for the old job id and a symlink search: none left. `_C` built fresh for gfx942 from an export of aa41f78e. Two more venvs under `agent_space/` for PyPI and CPU-only PyTorch 2.12.1. torch 2.15.0+rocm10.2.0, `ulimit -c 0`, the pinned GPU, a timeout on every GPU run. Trap: this job's shell has a `PYTHONPATH` that makes `pip` skip `typing_extensions`; unset it before installing into a new venv.

### What the review must check
1. `test_rocm_missing_target.py` on a tree without `_C`, with ROCm PyTorch and with PyTorch 2.12.1 from PyPI and CPU-only.
2. `_set_compiled_module` restores the previous `monai._C` entry, also when `_build` runs several times in one test, and with a real `_C` present.
3. `torch.no_grad()` hides nothing: the check runs in each forward, and the backward functions are called directly.
4. No `PYTORCH_ROCM_ARCH` value that worked before raises now (table above), and unset or empty, CUDA and CPU return before the device is queried.
5. The three commit messages against the evidence here.
6. **nvcc check: not owed.** `git diff aa41f78e..2a75b282 -- setup.py monai/csrc monai/_extensions pyproject.toml` is empty. The CUDA GPU run listed in earlier rounds is still owed.
7. After this review gfx942 and gfx1100 each revalidate once, at this head, covering rounds 4 to 6. On gfx1100, the round-5 instructions stand (MOAT's CuPy wheel; `gfx11-generic` runs, `gfx90a` raises).

Squash list: nothing new. The "1e-6" sentence of 5c0c6d9b still stands.

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. Leave `PYTORCH_ROCM_ARCH` lists that contain `native` or `amdgcnspirv` unchecked? Recommendation: yes, as both reviewers and the round-5 porter recommend. Both work on this GPU, alone and beside `gfx90a`, and raising on them would break working setups. What remains is `native` compiled on a machine with a different GPU, for example through a shared build directory (not measured).

## Lesson for cuda-to-rocm: run mocked GPU tests on the PyTorch builds upstream CI installs

For `validation.md`, next to the lesson on running without the compiled extension. A mocked GPU test that passes with ROCm PyTorch can still fail, or abort the whole test process, on the PyPI or CPU-only build that upstream CI uses. Seen on MONAI with PyTorch 2.12.1: `patch.dict(sys.modules, ...)` also drops modules imported while it is active, and parts of PyTorch raise or abort when imported twice, so set and restore the single entry instead; on a CPU-only build, indexing a fake `cuda` tensor with `None` raises and autograd aborts when it records a function on one, so use `unsqueeze` and `torch.no_grad()`. Two small venvs (`torch` from PyPI, and from `https://download.pytorch.org/whl/cpu`) find this in seconds without a GPU.

## Review 2026-12-22 (reviewer, linux-gfx942): porter rounds 5 and 6, 5c0c6d9b..2a75b282: review-passed

Scope: aa41f78e, ab1e5d3c, 724e2254, 2a75b282. Verdict: **review-passed at 2a75b2821b363ee634636218fa9557fb5b529eee**, nothing blocking. Both round-5 findings are fixed. One wording flaw in the new error (question 2), one squash-list item. A child agent fact-checked the source claims and the commit messages. Nothing was pushed to the fork.

### Tests without `_C`
`test_rocm_missing_target.py` and `test_spatial_gpu_support.py` together, no `_C.so` in the tree:

| PyTorch | aa41f78e | 2a75b282 |
|---|---|---|
| 2.15.0+rocm10.2.0, with a GPU | 108 failed, 62 passed, 1 skipped | 86 passed, 1 skipped |
| 2.15.0+rocm10.2.0, no GPU | not run | 85 passed, 2 skipped |
| 2.12.1+cu130, no GPU | 108 failed, 61 passed, 2 skipped | 85 passed, 2 skipped |
| 2.12.1+cpu | 108 failed, 61 passed, 2 skipped | 85 passed, 2 skipped |
| 2.13.0+cpu, 2.14.1+cpu, 2.15.0+cpu (Python 3.11) | not run | 85 passed, 2 skipped each |

- The last row is new: `min-dep` also runs these versions on Ubuntu, and the porter tested 2.12.1 only. Through the `min_tests` selection every row at 2a75b282 gives Ran 63, OK. Python 3.13 and 3.14, Windows and macOS were not run.
- The whole `min_tests` suite in one process (2.12.1+cpu, `QUICKTEST=True`): 2a75b282 Ran 10507, failures=1, errors=13; 380cc9e1 Ran 10444 with the same 14 names. The 63 more are the new file, all passing. The 13 errors need `yaml`, which this venv lacks. The failure is a port clash between my two parallel runs; that module passes alone.
- With `_C`: 87 passed; without a GPU 85 passed, 2 skipped.
- The mock restores `sys.modules["monai._C"]` after the whole file, whether it was absent or present, and drops no other module.
- Mutants, no `_C`, 2.12.1+cpu (baseline 63 passed): check before the kernels off 20 failed; call in `load_module` removed 10; `strip` removed 2; comma removed 2; separator-only treated as unset 3; non-GPU-name test removed 2; `hip` test removed 1 (`load_module`) and 18 (`_C` check); availability test removed 1.

### `PYTORCH_ROCM_ARCH` on hardware (MI300X, `gfx942:sramecc+:xnack-`)
44 values on 5c0c6d9b and 2a75b282, one process each with its own source copy and build directory, then one more kernel launch. "Same": maximum absolute difference 0 from the unset result at 5c0c6d9b. **No value that worked at 5c0c6d9b raises now, and no value returns wrong output silently now.**

| value | 5c0c6d9b | 2a75b282 |
|---|---|---|
| unset, `gfx942`, `gfx90a,gfx942`, `gfx942,gfx90a`, `gfx9-4-generic`, `native`, `amdgcnspirv`, `gfx90a;native`, `gfx90a;amdgcnspirv` | sum 256 | same |
| `gfx942:xnack-`, `gfx942:sramecc+`, `gfx942:sramecc+:xnack-`, `gfx9-4-generic:sramecc+:xnack-`, `gfx942:xnack+;gfx942:xnack-` | sum 256 | same |
| `gfx90a, gfx942`, `gfx90a ; gfx942 ;`, `gfx90a;;gfx942`, ` gfx942 `, trailing tab, newline or CR, `gfx942;<TAB>` | sum 256 | same |
| `HSA_XNACK=1`: unset, `gfx942:xnack+`, `gfx942:sramecc+:xnack+` | sum 256 | same |
| `gfx90a`, `gfx90a,`, `gfx90a;<TAB>`, `gfx9-generic`, `gfx942:xnack+`, `gfx942:sramecc-`, `gfx9-4-generic:xnack+`; `gfx942:xnack-` with `HSA_XNACK=1` | sum 0, no error; next launch fails | raises, nothing compiled, next launch works |
| `" "`, `";"`, `","`, `" ;, "`, tab, newline | sum 0, no error (built for gfx906); next launch fails | raises, nothing compiled, next launch works |
| `gfx90a<TAB>gfx942`, `<TAB>gfx90a` | build error | raises the new error |
| `GFX942`, `<TAB>gfx942`, `gfx942:xnack+,gfx942` | build error | build error |

- **`gfx942:xnack+` on an `xnack-` device is a real miss, not a false error.** At 5c0c6d9b it built, returned unwritten output, and broke the next launch. With `HSA_XNACK=1` the device reports `xnack+`, and the check follows it both ways. `:sramecc-` is a real miss too.

### Other checks
- `test_gmm.py`, a private tree per run: 5 passed unset, 5 passed with `gfx942`; 5 failed with the new error for `gfx90a` and for `";"`, as they should; no GPU and `gfx90a` set: 1 passed, 4 skipped. filtering 119, grid_pull and lltm 226, warp 20: 365 passed, with `_C` built here for gfx942.
- CUDA and CPU: on 2.12.1+cu130 and 2.12.1+cpu with `gfx90a` set, `load_module` makes the same `cpp_extension.load` call at 5c0c6d9b and 2a75b282, and the device is never queried. The compile itself was mocked; no CUDA hardware was used.
- nvcc check not owed: `git diff 5c0c6d9b..2a75b282 -- setup.py monai/csrc pyproject.toml` is empty, and `monai/_extensions` changes only `loader.py`. The CUDA GPU run listed in earlier rounds is still owed.
- The documentation sentence is accurate. `load_module` is the only run-time build in `monai/`, `GaussianMixtureModel` its only user, and the new import makes no cycle.
- black, isort, ruff, flake8 (`--max-line-length 120`), `jargon.py --port MONAI`, `prose.py` on the four messages: clean. Titles 57 to 69 characters, `[ROCm]`, signed off, "Authored with Claude.", no Co-Authored-By. `moat-port` is not behind `dev`.
- Both lessons (rounds 5 and 6) match what was measured here.
- Not run: the full unit runner, CUDA hardware, a gfx11 GPU.

### The two segfaults the porter saw: not caused by the change
- **`gfx942:sramecc+` probe (on the new code).** It died while importing MONAI. Its directory holds 56 `.pyc` files where a finished run has 438, the last one `monai/networks/utils.py`; `gmm.py` was not imported and the build directory is empty. So `load_module` and the new check had not run. Of the changed code only imports and function definitions had executed.
- **Crash at exit (on aa41f78e's code).** That command only imports MONAI and prints. It never calls `load_module`.
- Not reproduced: 0 crashes in 88 probes (44 per commit), and in 320 stress runs, up to 48 at a time: 128 on 5c0c6d9b, 128 on 2a75b282 and 64 importing only PyTorch.
- The root cause is unknown. No core or native stack was kept, so which library crashed cannot be said.

### Error text, not blocking
`monai/utils/rocm.py:147-148`: for a feature mismatch the advice "or add this GPU's target to it" does not work. `gfx942:xnack+,gfx942` is a build error, because the compiler wants a feature in all entries for one processor or in none. "Unset" and the example, `PYTORCH_ROCM_ARCH=gfx942`, both work, and following the bad advice fails loudly, never with wrong output. Suggested: "or set it to targets that include this GPU".

### Squash list (commit messages only, not blocking)
- 5c0c6d9b: the "1e-6" item from the round-4 review still stands.
- 2a75b282: "gave 59 failures" counts failed subtests, while ab1e5d3c counts tests ("36 of its 57 tests"). Suggested: "gave 59 failures, counting subtests".

### Environment
The round-6 porter job's venv and its two small venvs copied with `cp -al`; references rewritten with `sed -i` (new inodes), `__pycache__` dropped; `/usr/bin/grep -rl` for that job id and a symlink search: none left, and none of this job's id in the porter's copies. Three more venvs for 2.13.0, 2.14.1 and 2.15.0 CPU inside this job's venv directory. Everything ran from `git archive` exports. torch 2.15.0+rocm10.2.0, the pinned GPU, `ulimit -c 0`, a timeout on every GPU run.

### Next
gfx942 and gfx1100 each revalidate once at 2a75b282, covering rounds 4 to 6. On gfx1100 the round-5 instructions stand (MOAT's CuPy wheel; `gfx11-generic` runs, `gfx90a` raises).

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. Leave `PYTORCH_ROCM_ARCH` lists that contain `native` or `amdgcnspirv` unchecked (porter question 1)? Recommendation: yes, agreeing with the porter. All four such values tried work here, alone and beside `gfx90a`, so raising would break working setups. `amdgcnspirv` is not tied to one GPU. `native` means the GPUs of the machine that compiles, which for a run-time build is normally the one that runs. What remains is a build directory shared between machines with different GPUs (not measured).
2. Fix the error text above now, or leave it? Recommendation: leave it for the next round that touches the code. The example it prints works, and a round now would only delay the two revalidations.

## Validation 2026-12-23 (validator, linux-gfx942): completed at 2a75b282

Verdict: **completed at 2a75b2821b363ee634636218fa9557fb5b529eee** on MI300X (`gfx942:sramecc+:xnack-`, one GPU pinned through `HIP_VISIBLE_DEVICES`). Covers porter rounds 4 to 6 since this platform's pass at 380cc9e1. No port failure. Every count equals the earlier gfx942 one, plus the 63 new tests. Nothing was pushed to the fork.

### Environment
- The round-6 review job's venv copied through `tar` (separate inodes, not `cp -al`; its small CPU/CUDA venvs and `__pycache__` left out) to `$FLEET_VENV`; the dispatcher's venv set aside as `venv.dispatcher`. The 129 text files naming that job rewritten; then `/usr/bin/grep -rlE` for any earlier MONAI job id over the whole venv, binaries included, and a symlink search: none left. Same stack as at 380cc9e1: Python 3.12.3, torch 2.15.0+rocm10.2.0, TheRock ROCm 10.2.0, amd-cupy 14.1.1, amd-hipcim 26.6.0, NumPy 2.5.5, MLflow 3.19.0, pytest 9.2.0. rocPyDecode 8f3f715f6ecf rebuilt in the job.
- Fresh fork clone at 2a75b282, `protect-fork MONAI` run. Tests ran from `git archive` exports with the built `_C.so`, one export per concurrent run, because the GMM run-time build writes into its source tree and must not point at a checkout. At 380cc9e1 they ran from the clone.
- Test environment as at 380cc9e1 (`LD_PRELOAD`, `BUILD_MONAI=1`, `ROCM_PATH`/`LIBVA_DRIVERS_PATH` unset, private and initially empty MIOpen, extension, HF and torch caches, `cucim` imported before torch in the runner processes, `ulimit -c 0`, a timeout on every GPU run). The unit runner shared the GPU with the other runs below.

### Build
`BUILD_MONAI=1 PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=28 $FLEET_VENV/bin/python -m pip install --no-build-isolation --no-deps -v -e <src>`: 127 s, `BUILD_MONAI_CPP=True, BUILD_MONAI_CUDA=True, TORCH_VERSION=21500`, `-DMONAI_ROCM_ARCH_LIST=gfx942` on all 23 compile lines, only `amdgcn-amd-amdhsa--gfx942` in `_C.so`. 35894 `warning:` lines, the same as at 380cc9e1. `rocm_arch_list()` = `gfx942`, `_compiled_unsupported(cuda:0)` False. A second `_C` for gfx90a only, built from an export (`setup.py build_ext --inplace`), serves the missing-target runs.

### Results
| run | 2a75b282 | earlier on this GPU | difference |
|---|---|---|---|
| full unit runner, one process, pattern and exclusions of the 380cc9e1 validation | **Ran 17593 in 2324 s, failures=2, errors=0, skipped=203** | 380cc9e1: 17530 / 2 / 0 / 203 | +63 = `test_rocm_missing_target.py`, new since then, all passing |
| `runner.py -p '^(test_set_determinism\|test_vis_gradcam)$'` | Ran 23, OK | 380cc9e1: same | none |
| `test_handler_mlflow.py -k "not test_dataset_tracking"` | 22 passed, 1 deselected | 380cc9e1: same | none |
| plan test list 1 | 686 passed, 0 skipped (filtering 119, GMM 5, spatial GPU support 24) | 380cc9e1: 686 | none; the new file is not in the list |
| plan test list 2 | 98 passed, 8 skipped | 91bd2d0c: same | none; skips are nvImageCodec (7) and Kvikio (1) absent |
| `MONAI_DICOM_READER=rocjpeg`, rocJPEG reader file | 18 passed, the 3 GPU integration tests ran | 91bd2d0c: same | none |
| allowed-weight modules, network on | Ran 290, OK (skipped=1) | 91bd2d0c: same | none |
| no-weight modules, downloads blocked | Ran 86, OK | 91bd2d0c: same | none |
| excluded-weight modules, downloads blocked | Ran 375, errors=40, skipped=185 | 91bd2d0c: same | none; the 40 are blocked downloads: 23 test_perceptual_loss, 14 test_bundle_download, 1 each test_text_encoding, test_senet, test_swin_unetr |

- The 2 unit failures are the known `TestCuCIM.test_read_malformats_2/_3` (`(RuntimeError, ValueError, OpenSlideError) not raised`): hipCIM behavior, untouched by the port. `test_set_determinism` ran before the Grad-CAM module in that process.
- The telemetry row of the unit run says exit 0 because the wrapper did not pass the code on; the runner's own exit code was 1, from those 2 failures.
- List 2, the weight groups and the integration suite were not rerun at 380cc9e1 (its delta was one test file). They were rerun here because rounds 4 to 6 change library code.
- Weights as ruled on 2026-12-21: the 22 modules and `test_dataset_tracking` stayed out of the unit run. The allowed group used the licence table of the 91bd2d0c validation and fetched torchvision, lukemelas and `bert-base-uncased` weights plus the four Generative fixtures. Untested with their pretrained weights: test_flexible_unet, test_resnet, test_perceptual_loss, test_senet, test_swin_unetr, test_text_encoding, test_bundle_download.

### Missing target on hardware (`_C` built for gfx90a only)
One process per entry: fixed input, forward, backward where there is one, then one more kernel launch. "Off by": maximum absolute difference from the gfx942 `_C` at 380cc9e1, forward / backward.

| entry | gfx90a `_C`, 380cc9e1: forward off by | gfx90a `_C`, 2a75b282 | gfx942 `_C`, 2a75b282: off by | two runs of 380cc9e1 differ by |
|---|---|---|---|---|
| grid_pull | 0.92, no error | raises | 0 / 9.5e-7 | 0 / 9.5e-7 |
| grid_push | 2.7, no error | raises | 2.4e-7 / 1.1e-6 | 2.4e-7 / 9.5e-7 |
| grid_count | 4.4, no error | raises | 4.8e-7 / 1.9e-6 | 9.5e-7 / 2.9e-6 |
| grid_grad | 0.93, no error | raises | 0 / 9.5e-7 | 0 / 9.5e-7 |
| BilateralFilter, approximate | 0.63, no error | raises | 1.8e-7 / 3.6e-7 | 1.2e-7 / 2.4e-7 |
| BilateralFilter, exact | 0.63, no error | raises | 0 / 0 | 0 / 0 |
| PHLFilter | 0.52, no error | raises | 1.8e-7 / - | 3.6e-7 / - |
| CRF | `invalid argument` from a later operation | raises | 3.6e-7 / - | 3.6e-7 / - |
| TrainableBilateralFilter | 0.67, no error | raises | 0 / 0 | 0 / 0 |
| TrainableJointBilateralFilter | 0.64, no error | raises | 0 / 0 | 0 / 0 |
| LLTM | 0.38, no error | raises | 0 / 0 | 0 / 0 |

- Every raise is `monai._C has no code for cuda:0 (gfx942:sramecc+:xnack-), it was compiled for: gfx90a. ...`, and the next launch works. At 380cc9e1 the launch after the kernel fails instead.
- The 18 call paths of the port's own test table (10 forward, 8 backward) called with real GPU tensors and the real gfx90a `_C`: **18 of 18 raise**, next launch fine each time.
- Fallback, gfx90a `_C`: Resample, SpatialResample and Warp each call `grid_sample` once and `grid_pull` never, and `torch.equal` the native result. With the gfx942 `_C` each calls `grid_pull` once and is within 4.8e-7 / 6.0e-8 / 8.3e-7 of native. Same behavior as at 91bd2d0c.
- `GaussianMixtureModel` is not in `_C`; it compiles when created, for `PYTORCH_ROCM_ARCH`. A gfx90a-only `_C` therefore does not affect it: with the variable unset it gives the right result (sum 256). What decides is the variable:

| `PYTORCH_ROCM_ARCH` | 380cc9e1 | 2a75b282 |
|---|---|---|
| unset, `gfx942`, `gfx90a,gfx942`, `gfx9-4-generic` | sum 256 | sum 256 |
| `gfx90a`, `gfx942:xnack+`, `" "`, `";"` | sum 0, no error; next launch `invalid device function` | raises, nothing compiled, next launch works |

- `test_rocm_missing_target.py` with `test_spatial_gpu_support.py`: 87 passed with the gfx942 `_C` and with the gfx90a one; 86 passed, 1 skipped without `_C`; 85 passed, 2 skipped without a GPU. `test_gmm.py` with `PYTORCH_ROCM_ARCH=gfx90a`: all 5 fail with the new error, as they should.
- Trap for a run without `_C`: deleting `_C.so` from the export is not enough when MONAI is also installed editable, because the editable finder then supplies `monai._C` from the clone (the first try passed 87 that way). Remove that finder from `sys.meta_path` and assert `find_spec("monai._C") is None`.

### Integration suite (`tests/integration/*.py`, one process each, 5 at a time)
29 of the 36 files (`__init__.py` included) pass. The seven that fail are the seven of the 91bd2d0c validation, with the same errors. Four were also run on a 380cc9e1 export with the same `_C.so`, and fail there too:

| file | 2a75b282 | 380cc9e1, today | class |
|---|---|---|---|
| test_auto3dseg_ensemble, test_integration_gpu_customization | MLflow "filesystem tracking backend ... maintenance mode" | not run | dependency (MLflow 3.19.0) |
| test_integration_lazy_samples | `KeyError: 'filename_or_obj'` | not run | upstream (same at upstream b4dce70e, 91bd2d0c validation) |
| test_integration_unet_2d | 20 s `TimedCall` timeout, 3 of 3, also with a filled MIOpen cache | same | environment: with the timer removed it passes in 59 s |
| test_integration_segmentation_3d | stored values match; repeatability off by rel 2.5e-3, rerun 7.5e-5 | rel 1.9e-4 | ROCm (`miopen-conv3d-wrw-nondeterministic`) |
| test_integration_classification_2d | stored values match; repeatability off by rel 2.7e-3, rerun 1.6e-2 | rel 9.4e-3 | ROCm (non-deterministic 2-D convolution backward) |
| test_integration_workflows | `no matched results ... output_sums_2`, first value 0.1422429, rerun 0.1422205 | same error, 0.1422310 | environment, as at 91bd2d0c |

- Correction to the 91bd2d0c validation: it calls the `output_sums_2` values deterministic across runs. The first run here reproduced its 0.1422429 and 0.1516595, but the two later runs, which shared the GPU with other trainings, differ from it by up to 3.6e-5 (one run on each commit). The stored value is 0.1423349, so the conclusion stands.
- The 91bd2d0c validation says "28 of 35 files". The tree has 36 `.py` files there and here, so it is 29 of 36 with the same seven failures.

### CUDA gate
Not rerun and not owed: `git diff 380cc9e1..2a75b282 -- setup.py monai/csrc pyproject.toml` is empty, and `monai/_extensions` changes only `loader.py`, so the CUDA 12.8 compile check at 91bd2d0c (linux-gfx950) still describes the compiled code. The run on a CUDA GPU listed there is still owed. No CUDA toolkit on this host.

### Content checks
`python3 utils/jargon.py --port MONAI`: clean. The ROCm build, the new errors and `PYTORCH_ROCM_ARCH` are documented in `docs/source/installation.md`, and what it says matches the behavior measured above. The `src` tree has no modified tracked file.

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
None is new from this run; these are still open and do not block this record.
1. Error text of `load_module`, `monai/utils/rocm.py` (round-6 review, question 2). With `PYTORCH_ROCM_ARCH=gfx942:xnack+` on this `xnack-` GPU it advises "or add this GPU's target to it", and the reviewer measured that `gfx942:xnack+,gfx942` is a build error. "Unset" and the printed example both work. Recommendation: leave it for the next round that changes code; a round now would cost both platforms another validation.
2. Leave `PYTORCH_ROCM_ARCH` lists containing `native` or `amdgcnspirv` unchecked (rounds 5 and 6, question 1)? Recommendation: yes. They work on this GPU, and raising would break working setups. What remains is a build directory shared between machines with different GPUs, which nobody has measured.
3. Do the four Generative fixtures in MONAI's `testing_data` (test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer) count as allowed weights? The 2026-12-21 ruling asks for a licence per file, and the dataset card gives Apache-2.0 for the whole dataset only. gfx942 ran them, gfx1100 did not. Recommendation: yes, accept the card for these four MONAI-made files so both platforms run the same set, and keep the re-hosted SENet and Swin UNETR files excluded.

## Validation 2026-12-23 (validator, linux-gfx1100): completed at 2a75b282

Verdict: **completed at 2a75b2821b363ee634636218fa9557fb5b529eee** on gfx1100 (wave32). Covers porter rounds 4 to 6 since this platform's pass at 380cc9e1. No port failure. The full unit runner passes with no failure or error, and every count difference is explained below. Nothing was pushed to the fork.

Two limits of this evidence:
- **69 of the 71 CuPy sort/unique cases pass without reaching CuPy's sort.** They got there through cuCIM, which is not installed here by the ruling. CuPy's sort itself was tested directly and works (see "CuPy" below).
- The first full unit run had one error, a time limit hit while I ran other tests on the same GPU. The verdict rests on a second full run with the GPU to itself.

### Environment
- AMD Radeon Pro W7800 48GB (gfx1100, as torch names it; earlier sections of this platform say RX 7900 XTX), `HIP_VISIBLE_DEVICES=2` as pinned, `MAX_JOBS=10` split over the parallel builds.
- Built fresh, nothing copied: no earlier MONAI job is left on this host. `/usr/bin/python3.12 -m venv --without-pip $FLEET_VENV` (the host has no `ensurepip`), then pip added with `uv pip install --python $FLEET_VENV/bin/python pip`. The dispatcher's 3.11 venv is set aside as `venv.dispatcher-py311`.
- Packages as in the 91bd2d0c recipe, pinned to its versions: Python 3.12, torch 2.15.0+rocm10.2.0, torchvision 0.29.2, triton 3.9.0, TheRock ROCm 10.2.0 (`rocm[libraries,devel,device-gfx1100]`), NumPy 2.5.5, MLflow 3.19.0, transformers 5.27.1, ITK 5.4.8, pydicom 3.0.2, Pillow 13.0.0, pytest 9.2.0, nvsubquadratic 0.2.0.
- **CuPy per the 2026-12-22 ruling:** `cupy-rocm-10-2` 14.2.0+rocm10.2.amd0, the cp312 manylinux wheel of https://github.com/ROCm/cupy/releases/tag/v14.2.0-amd0, installed by URL. `amd-cupy` and `amd-hipcim` were filtered out of the requirements and never installed.
- **No `LD_PRELOAD` at all.** The release wheel compiles its kernels without the libamdhip64 preload that `amd-cupy` needed (checked with an empty kernel cache and torch imported first), and without hipCIM its Taskflow preload has no purpose.
- rocPyDecode 8f3f715f6ecf built in the job, so the GPU rocJPEG tests run in the unit runner. They skipped at 380cc9e1.
- Fresh fork clone at 2a75b282, `protect-fork MONAI` run. Tests ran from `git archive` exports with the built `_C.so`, one per concurrent run, because the GMM run-time build writes into its source tree and must not point at a checkout. At 380cc9e1 they ran from the clone.
- Rest as at 380cc9e1: `BUILD_MONAI=1`, `PYTORCH_ROCM_ARCH=gfx1100`, `ROCM_PATH`/`ROCM_HOME`/`LIBVA_DRIVERS_PATH`/`QUICKTEST` unset, `OPENBLAS_NUM_THREADS=32`, `OMP_NUM_THREADS=1`, short `TMPDIR`, private and initially empty MIOpen, CuPy, extension, HF and torch caches, `ulimit -c 0`, a timeout on every GPU run.

### Build
The 380cc9e1 command: exit 0 in 215 s (three builds at once). `BUILD_MONAI_CPP=True`, `BUILD_MONAI_CUDA=True`, `TORCH_VERSION=21500`, `-DMONAI_ROCM_ARCH_LIST=gfx1100` on all 23 compile lines, 35884 `-Wunused-value` lines as before, 0 errors. `_C.so` holds gfx1100 code only; `rocm_arch_list()` = `gfx1100`, `_compiled_unsupported(cuda)` False. Two more `_C` builds from exports (`setup.py build_ext --inplace`), one target each: gfx1101 (the foreign target) and gfx11-generic.

### Results
| run | 2a75b282 | earlier on this GPU | difference |
|---|---|---|---|
| full unit runner, one process, 380cc9e1 pattern and exclusions, GPU to itself | **Ran 17593 in 1907 s, OK, failures=0, errors=0, skipped=418** | 380cc9e1: 17527 run (17530 found), failures=2, errors=0, skipped=204 | explained below |
| the same, first run, GPU shared with my other runs | Ran 17593 in 3020 s, errors=1, skipped=418 | | `test_highresnet` `test_script` hit its 800 s limit, see "The stall" |
| MLflow without the bundle download | 22 passed, 1 deselected | 380cc9e1: same | none |
| plan test list 1 plus `test_rocm_missing_target.py` | 749 passed, 0 skipped | 380cc9e1: 686 | +63, the new file |
| plan test list 2 | 98 passed, 8 skipped | 91bd2d0c: same | none (7 nvImageCodec, 1 Kvikio) |
| `test_spatial_gpu_support.py` and `test_rocm_missing_target.py` on the gfx1101 and the gfx11-generic `_C` | 87 passed on each | 91bd2d0c: 24 passed each (first file) | the new file |
| allowed-weight modules, network on | Ran 151, OK (skipped=1) | 91bd2d0c: same | none |
| no-weight modules, downloads blocked | Ran 86, OK | 91bd2d0c: same | none |
| excluded-weight modules, downloads blocked | Ran 514, errors=44, skipped=185 | 91bd2d0c: same | none; all 44 errors are blocked downloads (checked one by one in the log) |

Unit runner against 380cc9e1:
- **Tests:** in this environment the two commits' modules load 17530 and 17593 tests, and the only module that differs is `test_rocm_missing_target.py` (0 and 63). At 380cc9e1 the runner reported 17530 found but 17527 run; the 3 are the GPU rocJPEG tests, by inference: that class skipped as a whole there and runs here.
- **Skips, 204 to 418:** +215 cases that need cuCIM, counted by skip reason (`Requires cucim`, `cuCIM transforms are required`) in a pytest run of the CuPy/cuCIM modules (113 in the cuCIM transform files, 102 in the whole-slide-image files); -1 for the rocJPEG class, which runs now. The 91bd2d0c run, which had rocJPEG too, skipped 203, and 203 + 215 = 418.
- **Failures, 2 to 0:** `TestCuCIM.test_read_malformats_2/_3` are hipCIM behavior. They are skipped now, not fixed.

### CuPy: the 71 sort/unique errors of the 91bd2d0c validation
- The eight modules (test_keep_largest_connected_component and its `d` variant, test_hausdorff_distance, test_auto3dseg, test_surface_dice, test_compute_meandice, vista3d test_point_based_window_inferer, test_surface_distance): **467 passed, 0 failed**. No `hipErrorInvalidKernelFile` anywhere.
- **Only 2 of those 467 tests call CuPy's precompiled sort** (both in test_compute_meandice), counted by wrapping `cupy.cuda.thrust.sort/argsort/lexsort` per test. In the other modules MONAI takes the GPU path only when cuCIM is importable (for example `monai/transforms/utils.py:1209` and `:2626`, `monai/metrics/utils.py:252`) and uses scikit-image or SciPy otherwise. A plain "71 errors gone" would overstate this run.
- So the sort was tested directly: `cupy.sort`, `argsort` and `unique` (with index, inverse and counts) against NumPy for 16 dtypes and 4 shapes, `lexsort`, and `cupyx.scipy.ndimage.label` followed by `unique`: **195 checks, all equal**. That is the function that failed with `amd-cupy` 14.1.1 on this GPU.
- All CuPy/cuCIM modules (`grep -rlE "cucim|cupy" tests`, plus the eight): 1059 passed, 228 skipped. pytest also reports 2 errors, which are not tests: it collects the helpers `test_resampler_lazy` and `test_local_inversion` as tests and finds no fixtures. The runner does not collect them.

### Missing target on hardware (`_C` built for gfx1101 only)
One process per entry: fixed input, forward, backward where there is one, then one more kernel launch. "Off by": maximum absolute difference from the gfx1100 `_C` at 380cc9e1, forward / backward.

| entry | gfx1101 `_C`, 380cc9e1: forward off by | gfx1101 `_C`, 2a75b282 | gfx1100 `_C`, 2a75b282: off by | gfx11-generic `_C`, 2a75b282: off by | two runs of 380cc9e1 differ by |
|---|---|---|---|---|---|
| grid_pull | 21, no error | raises | 0 / 4.8e-7 | 0 / 2.4e-7 | 0 / 4.8e-7 |
| grid_push | 2.2, no error | raises | 2.4e-7 / 4.8e-7 | 2.4e-7 / 4.8e-7 | 2.4e-7 / 3.6e-7 |
| grid_count | 3, no error | raises | 1.2e-7 / 2.4e-7 | 1.2e-7 / 2.4e-7 | 1.2e-7 / 3.6e-7 |
| grid_grad | 22, no error | raises | 0 / 9.5e-7 | 0 / 4.8e-7 | 0 / 9.5e-7 |
| BilateralFilter, approximate | 0.7, no error | raises | 2.4e-7 / 3.6e-7 | 1.8e-7 / 3.6e-7 | 1.8e-7 / 3.6e-7 |
| BilateralFilter, exact | 0.81, no error | raises | 0 / 0 | 0 / 0 | 0 / 0 |
| PHLFilter | 0.5, no error | raises | 2.1e-7 / - | 2.1e-7 / - | 1.2e-7 / - |
| CRF | `invalid argument` from a later operation | raises | 0 / - | 0 / - | 0 / - |
| TrainableBilateralFilter | 0.72, no error | raises | 0 / 0 | 0 / 0 | 0 / 0 |
| TrainableJointBilateralFilter | 0.68, no error | raises | 0 / 0 | 0 / 0 | 0 / 0 |
| LLTM | 2.9, no error | raises | 0 / 0 | 0 / 0 | 0 / 0 |

- Every raise is `monai._C has no code for cuda:0 (gfx1100), it was compiled for: gfx1101. ...`, and the next launch works. At 380cc9e1 a later launch fails instead (`device kernel image is invalid`, `invalid kernel file`, `invalid argument`).
- The 8 backward functions called directly with real GPU tensors on the gfx1101 `_C` also raise, 8 of 8, next launch fine.
- **Fallback, gfx1101 `_C`:** Resample, SpatialResample and Warp each call `grid_sample` once and `grid_pull` never, and `torch.equal` the native result; next launch fine. With the gfx1100 and gfx11-generic `_C` each calls `grid_pull` once, within 6.6e-7 / 0 / 1.1e-6 of native. Same as at 91bd2d0c.
- `GaussianMixtureModel` compiles when created, for `PYTORCH_ROCM_ARCH`, so that variable decides, not `_C` (private source copy and build directory per case):

| `PYTORCH_ROCM_ARCH` | 380cc9e1 | 2a75b282 |
|---|---|---|
| unset | sum 256 | sum 256 |
| `gfx1100`, `gfx11-generic`, `gfx90a,gfx1100` | not run | sum 256 |
| `gfx90a`, `";"` | compiles, then `CUDA error: invalid device function` | raises the new error, nothing compiled, next launch works |
| `gfx1101`, `gfx9-4-generic`, `" "` | not run | raises the new error, nothing compiled, next launch works |

  On gfx1100 the old code did not stay silent for this input: an error came out of `learn`/`apply` itself. gfx942 returned unwritten output.

### Integration suite (`tests/integration/test_*.py`, 35 files, one process each)
29 pass; four of those skip every test (test_auto3dseg_hpo, test_integration_autorunner, test_integration_nnunet_bundle, test_integration_nnunetv2_runner). The six that fail are the six of the 91bd2d0c validation, with the same errors. Run here because rounds 4 to 6 change library code; not rerun at 380cc9e1.

| file | result | class |
|---|---|---|
| test_auto3dseg_ensemble, test_integration_gpu_customization | MLflow "filesystem tracking backend ... maintenance mode" | dependency (MLflow 3.19.0) |
| test_integration_lazy_samples | `KeyError: 'filename_or_obj'` | upstream |
| test_integration_unet_2d | 20 s limit in 3 runs, then passes in 12 s; a 380cc9e1 export passes in 16 s with the same warmed kernel cache | environment (cold MIOpen kernel compile) |
| test_integration_segmentation_3d | stored values match; repeatability off by 1.8e-4 (rel 2.3e-3), rerun alone 8.3e-5 (rel 1.1e-3) | ROCm (`miopen-conv3d-wrw-nondeterministic`) |
| test_integration_workflows | stored values match; repeatability off by 7.0e-6 (rel 7.6e-6) | same |

In the first run test_integration_segmentation_3d also hit the 360 s limit of its `test_timing`, during the stall below. Alone, `test_timing` passes.

### The stall during the parallel runs
From about 01:12 to 01:25 UTC the unit runner and three integration processes on this GPU all stopped making progress. They resumed when `test_highresnet` `test_script` was killed at its 800 s limit. Alone that test passes in 41 s, three times out of three, and in 39 s in the second full run; `test_integration_workers` took 891 s in the stall and 99 s alone. It was not reproduced, and the kernel log is not readable here, so the cause is unknown. It involves several processes sharing one GPU, and this delta does not touch that network.

### Weights
As ruled on 2026-12-21. The 22 modules and `test_handler_mlflow` stayed out of the unit run, and the HF and torch caches of both unit runs are empty afterwards. The allowed group fetched the torchvision and lukemelas files of the licence table and `bert-base-uncased`, nothing else. The four Generative fixtures were not loaded, as before on this platform. Untested with their pretrained weights: test_autoencoderkl, test_controlnet, test_diffusion_model_unet, test_transformer, test_senet, test_swin_unetr, test_text_encoding, test_resnet, test_flexible_unet, test_perceptual_loss, test_bundle_download, `test_handler_mlflow::test_dataset_tracking`.

### CUDA gate and content checks
- CUDA: `cuda-not-validated: no nvcc or conda on this host`, and not owed: `git diff 91bd2d0c 2a75b282 -- setup.py monai/csrc pyproject.toml` is empty, so the CUDA 12.8 compile check at 91bd2d0c (linux-gfx950) still describes the compiled code. The run on a CUDA GPU listed there is still owed.
- `python3 utils/jargon.py --port MONAI`: clean. `docs/source/installation.md` describes the ROCm build and the new errors, and matches the behavior measured above. The `src` tree has no modified tracked file.

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)
1. Run the cuCIM-backed paths on gfx1100 once MOAT's `cucim` port has a build for it? 215 cuCIM cases are skipped here, and 69 of the 71 former CuPy errors pass without using CuPy's sort. Recommendation: yes, as a follow-up on the `cucim` side (its build plus this CuPy wheel, running MONAI's CuPy/cuCIM modules). It should not hold this port: MONAI's code is the same on both GPUs, and gfx942 ran these paths with hipCIM.

## Lesson for cuda-to-rocm: check that a test which now passes still reaches the code that failed

For `validation.md`. After swapping a dependency, a test can turn green because it no longer takes the failing path. On MONAI (gfx1100), 71 tests had failed in CuPy's precompiled sort. With a CuPy wheel that has code for the GPU all of them passed, but cuCIM had been removed in the same step, and without it MONAI uses the CPU: only 2 tests still called that sort. Wrap the function that failed, count its calls per test, and test it directly when the count drops.

## Follow-up 2026-12-23 (linux-gfx1100): the cuCIM cases run with MOAT's cuCIM wheel

Answers question 1 of "Validation 2026-12-23 (validator, linux-gfx1100)". At 2a75b282, with `cucim-rocm-10-2` 27.2.0 (cuCIM port 34975c3), `cupy-rocm-10-2` 14.2.0 and no `LD_PRELOAD`, all 215 cases skipped there pass, `TestCuCIM.test_read_malformats_2/_3` included. The eight modules of the former CuPy sort errors pass (467 tests), and 55 of those tests now reach CuPy's sort, against 2 without cuCIM. `GPU_PINNED_MIN_XFER_SIZE=100000` was set for every GPU process.

One correction to that section's skip count: of the 102 cases it puts in the whole-slide-image files, 10 are in `tests/apps/pathology/test_lesion_froc.py`.

Details, commands and limits: `projects/cucim/notes.md` on `port/cucim`, "MONAI with the cucim-rocm-10-2 wheel on gfx1100 (2026-12-23)". No state was changed.
