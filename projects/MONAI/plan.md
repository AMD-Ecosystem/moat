# MONAI plan

Written 2026-12-03 (planner, linux-gfx942) for upstream `dev` at f300d3def29bfd2de1717b3a46881ba92d5cda17 ("Add AMD ROCm optional dependencies: hipcim, amd_cupy and all_amd (#9161)", 2026-12-01). That commit is the `dev` tip on 2026-12-03. It contains both AMD-team merges, #9290 (4bcb9aef) and #9161. This plan revises the 2026-11-20 plan (base a85d75e1) for the new base and for Jeff's three rulings (notes.md: "Rulings 2026-12-02" and "Ruling 2026-12-03"). The earlier 2026-11-10 plan was written against amd-develop and was superseded by the independent-port ruling. amd-develop and the `amd-monai` package were not read for this plan.

## Project

- Upstream: https://github.com/Project-MONAI/MONAI, default branch `dev`, Apache-2.0.
- Fork: https://github.com/AMD-Ecosystem/MONAI, owned by AMD's ROCm-LS team. Its GitHub default branch stays `amd-develop` (Jeff's ruling, the one exception to the moat-port-default rule). `fork_default_branch` = `dev` (the upstream mirror). The mirror is stale, so the porter fetches upstream `dev` before cutting.
- **Port base: upstream `dev` at f300d3de.** `moat-port` is cut from that exact commit and pushed to the fork as a new branch. If the porter has to cut from a later tip, record that sha in notes.md and re-check the "What #9161/#9290 changed" section against it.
- Scope: the whole project (Jeff, 2026-11-10 and 2026-11-18):
  - `monai._C` and the runtime-built GMM extension;
  - the optional GPU dependencies with their ROCm equivalents;
  - since 2026-12-02, two feature items: a rocJPEG GPU DICOM decoder and a `torch.cuda.gds` (hipFile) GPUDirect Storage backend;
  - the GPU, unit and integration suites.

  TensorRT stays deferred.
- Hard dependency: `cupy`, the MOAT project for the Windows ROCm build of CuPy, recorded in `depends_on` by the 2026-11-18 ruling.

## Existing AMD support

Upstream already carries a partial ROCm port, contributed by the AMD team. That code is upstream code and in scope as such:

- #9153 (merged 2026-10-06):
  - `setup.py` accepts `ROCM_HOME` when `CUDA_HOME` is None, so `BUILD_MONAI=1` builds the device half of `_C` on a ROCm torch;
  - `loader.py` keys the GMM JIT cache on `torch.version.hip`;
  - adds `Dockerfile.rocm`;
  - `test_densenet.py` skips bit-exactness on ROCm.

  Earlier, #6161 (2023) added the `__HIP_PLATFORM_AMD__` shuffle branch in `gmm_cuda.cu`.
- #9290 (merged 2026-11-23): `print_config`/`check_env` report `HIP version` on a ROCm torch.
- #9161 (merged 2026-12-02, closes #9285):
  - adds the `hipcim` (`amd-hipcim`), `amd_cupy` (`amd-cupy`) and `all_amd` extras;
  - builds `Dockerfile.rocm` from `print_dependencies.py all_amd`;
  - adds a "GPU-enabled installation (AMD ROCm)" section to `docs/source/installation.md`.

Judgment: authoritative but partial. Upstream documents Instinct (gfx942/gfx950) on Linux only. Nobody claims Radeon (wave32) or Windows, and nothing upstream decodes DICOM or does GPUDirect Storage on ROCm. No kernel is NVIDIA-tuned (no CUTLASS, CuTe, wgmma or tensor-core code), so a mechanical port is the whole answer for the extension. Upstream does not link platform forks, so an upstream PR is a valid vehicle. Whether we send one is Jeff's call after validation (Open questions, 4).

### Overlap ruling (Jeff, 2026-12-03): stay clear

The port does not touch:
- the `pyproject.toml` extras or `print_dependencies.py`;
- the version reporting in `check_env.py`/`deviceconfig.py`;
- `Dockerfile.rocm`.

The only permitted overlap is additive install notes for the two new GPU paths in the ROCm section of `docs/source/installation.md`.

### What #9161/#9290 changed for the port (a85d75e1 -> f300d3de)

- **Linux install route.** It is now upstream's own: `pip install --extra-index-url https://pypi.amd.com/rocm-<series>.0/simple/ 'monai[all_amd]'`, or `print_dependencies.py all_amd testing`, which is what `Dockerfile.rocm` runs. This replaces the old plan's `grep -vE '^(cucim-cu|nvidia-|cupy-cuda|...)'` filter. CuPy on Linux is now `amd-cupy` (AMD index, 14.1.1 for ROCm 10.0, cp310-cp313 wheels) rather than "a CuPy ROCm wheel". hipCIM is `amd-hipcim` (26.6.0 for ROCm 10.0, cp312 only, so **test venvs on Linux use Python 3.12**). PyPI carries an unrelated `amd-cupy` 0.0.2 placeholder: install only with the AMD `--extra-index-url`, and check `cupy.__version__` afterwards.
- **ROCm series.** The upstream docs pin the SDK to `rocm[...]==10.0.*`, because the AMD extension wheels are built for 10.0. A host on a newer SDK (this host has TheRock 10.1.0) records whether `amd-cupy`/`amd-hipcim` import and run there. It does not silently downgrade the SDK under the shared torch.
- **Minimum versions.** Python >= 3.11 and `torch>=2.12.1`.
- **`monai._C` additions.** `_C` gained `compiled_with_cuda()` and `monai_torch_version()` (`ext.cpp`, host code only). `print_config` prints them. On a ROCm build, `compiled_with_cuda()` returns 1 because `WITH_CUDA` is defined for the HIP device build. That is the expected value; it is not a defect to "fix" (version reporting is out of scope by ruling).
- **Docs.** `docs/source/installation.md` now has the ROCm section the old plan wanted to write. The port's doc change shrinks to install notes for the two new paths and, if absent, the `BUILD_MONAI=1` runtime requirement.
- **Unchanged since a85d75e1:** `setup.py`, `monai/_extensions/`, `monai/transforms/spatial/functional.py`, every `.cu`/`.cuh` file, and `tests/transforms/test_spatial_gpu_support.py`. Risk 1 below still stands as written.
- **New CI and runner changes.** `ci_tests_gpu.yml` (self-hosted NVIDIA GPU runner, #9112) is new. `runtests.sh` no longer excludes `test_perceptual_loss` from `--unittests`, so that test now runs in the unit suite.

## Build classification

**torch-extension**, Strategy B (recorded `ext_type: torch-extension`).

- `setup.py` `get_extensions()`: with `BUILD_MONAI=1`, builds a `CUDAExtension` named `monai._C` from `monai/csrc/**/*.cpp` + `**/*.cu`, with `WITH_CUDA` defined. It builds a CPU-only `CppExtension` when no toolkit is found. `BUILD_CUDA = FORCE_CUDA or (torch.cuda.is_available() and (CUDA_HOME or ROCM_HOME))`.
- `monai/_extensions/loader.py` `load_module()`: `torch.utils.cpp_extension.load` JIT-builds `monai/_extensions/gmm` at first use, with a 300 s build timeout.
- `pyproject.toml` `[build-system]` requires torch. Builds against an installed ROCm torch need `--no-build-isolation`.
- Everything else, including both new feature items, is pure Python on PyTorch, CuPy, pydicom and rocPyDecode.

## Port strategy

B: torch's hipify runs on every `.cu`/`.cuh` file through both `CUDAExtension` and JIT `load`, and #9153 already selects the device path on ROCm. Sources stay in CUDA spelling. The work is:
- the compiled-path defect (risk 1);
- the two Python feature items;
- the docs notes;
- building and testing on wave64, wave32 and Windows, plus whatever those platforms expose.

## CUDA surface inventory

surface.json floor (regex census at f300d3de, identical to a85d75e1): 13 files, 24 kernels, 30 launches, 131 device-code markers, 4 warp-intrinsic sites. There is no cuBLAS/cuFFT/cuRAND/cuSPARSE/cuSOLVER/cuDNN, no Thrust/CUB/CUTLASS, and no NCCL, textures, driver API or NVRTC.

| component | files | surface | HIP mapping / verdict |
|---|---|---|---|
| bilateral (precise + PHL) | `csrc/filtering/bilateral/bilateralfilter_cuda{,_phl}.cu` | `__constant__` buffers, `cudaMemcpyToSymbol` | hipify adds `HIP_SYMBOL`; fine |
| permutohedral lattice | `csrc/filtering/permutohedral/permutohedral_cuda.cu`, `hash_table.cuh` | `BLOCK_SIZE 32` blocks, `atomicCAS`/`atomicExch` hash table, raw `cudaMalloc`/`cudaMemset`, `__constant__` pointers, `#include <THC/THCAtomics.cuh>` | hipify rewrites the include to `THH/THHAtomics.cuh`, which the ROCm torch wheel ships. The un-memset `ranks`/`zeros` sit under the commented-out `LINEAR_D_MEMORY`, so they are dead code. `matrix` (permutohedral_cuda.cu:473) is not memset: `createMatrix` must write every entry before `splat` reads it (reviewer checks). |
| trainable (joint) bilateral | `csrc/filtering/trainable_*/*_gpu_{forward,backward}.cu` | many `__constant__` symbols, `BLOCK_SIZE 32`, half dispatch | fine |
| resample push/pull | `csrc/resample/pushpull_cuda.cu`, `csrc/utils/resample_utils.h` | 1024-thread launch with `C10_LAUNCH_BOUNDS_1(1024)`, `gpuAtomicAdd` incl. half/double | HIP max flat work-group is 1024; half/double atomics are CAS-emulated on RDNA, correct |
| LLTM | `csrc/lltm/lltm_cuda.cu` | 1024 threads, no launch bounds | HIP default flat-work-group max is 1024; fine |
| GMM (JIT) | `_extensions/gmm/gmm_cuda.cu`, `gmm_cuda_linalg.cuh` | `__SHFL_DOWN`/`__SHFL_XOR` (AMD branch: no `_sync`, width = warpSize), `tid >> 5`, `tid & 31`, blocks of `WARPS << 5`, `dim3(32, MIXTURE_COUNT)` | wavefront-sensitive, analysed below; correct on both widths by reading |

GMM on wave64 (read at a85d75e1, file unchanged at f300d3de):
- The `__SHFL_DOWN` reductions (offsets 16..1) leave each 32-lane half's sum in lane 0 / lane 32. Those are the only lanes that write `s_matrix_component`.
- The second stage runs in `warp_index == 0`, with offsets starting at `warp_count/2`.
- The `__SHFL_XOR` butterflies (masks 1..16) never flip bit 5, so each 32-thread row stays inside its own half of a 64-wide wavefront.
- On wave32 the code has CUDA semantics exactly.

Do not "fix" `>> 5` / `& 31` to `warpSize`.

Python-level surface (all optional imports; a missing module makes the path and its tests skip):

| dependency | where | ROCm equivalent | plan |
|---|---|---|---|
| cuCIM | `data/wsi_reader.py`, `transforms/*`, `metrics/utils.py`, `auto3dseg/utils.py` | `amd-hipcim` (upstream `hipcim` extra; Linux, cp312) | Linux: install and exercise. Windows: CPU readers (openslide/tifffile), named as a CPU fallback (Jeff, 2026-11-18). |
| CuPy | 13 modules | `amd-cupy` (upstream `amd_cupy` extra) on Linux; MOAT `cupy` port on Windows | Linux: `amd-cupy`. Windows: build CuPy from the MOAT cupy port per `projects/cupy/notes.md` "Install as a dependency" and run these paths (Jeff, 2026-11-18). |
| TensorRT / torch_tensorrt / polygraphy / cuda-python | `networks/trt_compiler.py`, `networks/utils.py` | MIGraphX (would be a new backend) | deferred (`monai-tensorrt-to-migraphx`, ruled `defer` 2026-11-18). Stays inert and its tests skip. The docs name the gap only if the ROCm section needs it. |
| nvImageCodec pydicom plugin | `data/nvimgcodec_pydicom_plugin.py`, `NvImgCodecPydicomReader`, `monai[nvimgcodec]` | rocJPEG via rocPyDecode's `rocPyJpegDecode`, JPEG Baseline only | **now** (Jeff, 2026-12-02): feature item F1 below. The NVIDIA reader stays unchanged and inert on ROCm. |
| kvikio (RAPIDS GDS) | `GDSDataset` in `data/dataset.py`, `to_gpu` in `PydicomReader`/`NibabelReader` (`data/image_reader.py`) | hipFile through `torch.cuda.gds` | **now** (Jeff, 2026-12-02): feature item F2 below |
| nvsubquadratic (Hyena blocks) | `networks/blocks/hyena.py` | not needed: the base wheel is pure PyTorch | validator installs `nvsubquadratic --no-deps` (it pins `torch<2.15`) plus `omegaconf einops` and runs the Hyena tests on the GPU |
| pynvml | `utils/tf32.py`, `utils/module.py`, MLflow GPU metrics | amdsmi | inert: `has_ampere_or_later` is False when `torch.version.cuda` is None; nothing to port |
| NVTX | `handlers/nvtx_handlers.py`, `utils/nvtx.py` via `torch.cuda.nvtx` | roctx through torch | run the NVTX tests |
| apex | `networks/layers/factories.py` | none needed | optional, skips |
| `nvidia-smi` | `tests/test_utils.py` `query_memory` | falls back on OSError | no change |

## Feature items (Jeff, 2026-12-02)

Both are new MONAI code paths, Linux only, and leave the CUDA path untouched. Feasibility was measured on this host on 2026-12-03 (notes.md, "Planner (2026-12-03, linux-gfx942)"). Both work on gfx942.

### F1. rocJPEG GPU DICOM decoding (JPEG Baseline), CPU for the rest

Hook points:
- New `monai/data/rocjpeg_pydicom_plugin.py`, parallel to `nvimgcodec_pydicom_plugin.py`. It provides:
  - `is_rocjpeg_available()` (rocPyDecode importable, a HIP device present, and a decoder that actually initializes);
  - `register_as_decoder_plugin()` / `unregister_as_decoder_plugin()`, which add and remove a pydicom (>= 3) decoder plugin on `pydicom.pixels.decoders.JPEGBaseline8BitDecoder` only (UID 1.2.840.10008.1.2.4.50);
  - the frame-decode function the plugin points at.

  Every other transfer syntax keeps pydicom's own CPU decoders: JPEG Extended 12-bit (.51), JPEG Lossless (.57/.70), JPEG-LS, JPEG 2000, HTJ2K and RLE. That is the named CPU fallback.
- New `RocJpegPydicomReader(PydicomReader)` in `monai/data/image_reader.py`, modelled on `NvImgCodecPydicomReader`: lazy registration, `verify_suffix` True only when the plugin is usable, `to_gpu` ignored. Register it in `SUPPORTED_READERS` (`monai/transforms/io/array.py`) as `rocjpegpydicomreader` and in `DICOM_READER_ENV_MAP` as `MONAI_DICOM_READER=rocjpeg`. Export it from `monai/data/__init__.py`, and update the `MONAI_DICOM_READER` docstrings in `array.py`/`dictionary.py`. With the variable unset, the default registration order puts it next to `nvimgcodecpydicomreader`, so `itkreader` stays the default DICOM reader. `test_get_default_reader_registration_order*` gain the new key and must keep the CUDA expectations otherwise unchanged.
- Decode: frame bytes -> `pyRocJpegDecode.decoder(device_id, backend=0)` with `ROCJPEG_OUTPUT_RGB` -> `image.to_numpy()` (host, packed rows) -> bytes for pydicom.
  - 4:0:0 grayscale: take channel 0 (R=G=B was measured).
  - Colour: the plugin outputs RGB and must tell pydicom that the colour-space conversion was done, as pydicom's Pillow plugin does for YBR_FULL_422. The reviewer checks the resulting `PhotometricInterpretation` handling against `PydicomReader` on the same file.
  - The binding offers only `ROCJPEG_OUTPUT_RGB` and `ROCJPEG_OUTPUT_RGB_PLANAR`. `ROCJPEG_OUTPUT_Y` and `ROCJPEG_OUTPUT_NATIVE` print "ERROR: Unsupported output format, defaulting to ROCJPEG_OUTPUT_RGB." and fall back, so do not request them.
  - A GPU-resident tensor via `torch.from_dlpack(image)` has a row pitch (stride 2048 for a 640x3 row) and must be consumed by strides.
- Make it work with the documented install, inside MONAI and guarded to Linux, per the "just works" rule:
  - (a) Before importing `rocpyjpegdecode`, call `rocm_sdk.preload_libraries("rocjpeg")` when `rocm_sdk` is importable (TheRock pip SDK). The binding has no rpath to the SDK's `librocjpeg.so.1`, and the import fails without the preload. A system `/opt/rocm` install resolves it through ld.so.
  - (b) TheRock's bundled libva (`_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_va.so.2`) looks for its driver as `<core root>/lib/rocm_sysdeps/lib/radeonsi_drv_video.so` (strace, 2026-12-03). The core package has the driver library itself (`librocm_sysdeps_gallium_drv_video.so`) but not the `radeonsi_drv_video.so` symlink. That symlink exists only in the expanded devel tree (`_rocm_sdk_devel/lib/rocm_sysdeps/lib/radeonsi_drv_video.so -> librocm_sysdeps_gallium_drv_video.so`, same md5). Without `LIBVA_DRIVERS_PATH`, `rocJpegCreate` fails with `ROCJPEG_STATUS_NOT_INITIALIZED`; with it pointing at the devel directory, decoding works.
    - The plugin sets `LIBVA_DRIVERS_PATH` only when all of these hold: it is unset; `rocm_sdk` is the ROCm source; the core directory lacks `radeonsi_drv_video.so`; and the same SDK's devel directory has it.
    - That loads the SDK's own bundled driver, the one libva was built to load. It is a lookup fix, not a driver switch, which keeps the skill rule "do not switch the VA driver from inside the application". MONAI must never point libva at the system Mesa or anywhere else.

    The reviewer checks this guard.
  - (c) Availability: a missing binding, no device, or a decoder that does not initialize makes `is_rocjpeg_available()` False, with one warning naming the cause. Decoding then stays on the CPU, and none of this ever raises out of `LoadImage`.
  - (d) Per-frame gating, from the cuda-to-rocm skill ("Image and video codecs", rocJPEG 1.10). Before calling rocJPEG, walk the JPEG markers on the host. Hand rocJPEG only frames that meet all of these:
    - SOF0, 8-bit precision, 1 or 3 components;
    - sampling 4:4:4, 4:4:0, 4:2:2 or 4:2:0, and at least 64x64;
    - a frame header, defined quantization tables, a well-formed scan header with data, and an end-of-image marker.

    Anything else (SOF1 inside a mislabelled file, progressive, arithmetic-coded, 4:1:1, small, malformed) decodes on the CPU with a warning naming the reason. A stream with no scan hangs the VCN JPEG engine and costs a ring reset and the process's GPU context, so the host check is mandatory. Any other rocJPEG failure on a frame that passed the check (OOM, decode error) is raised, not silently retried on the CPU.
  - (e) Per-process reference check (skill: "A rocDecode success status does not mean right pixels"). The first time a process registers the plugin, decode one embedded small baseline JPEG (grayscale and 4:2:0 colour) through the same code path and compare it with its known decoded pixels. A mismatch beyond the measured bounds refuses the GPU path for the process, with a named CPU reason. TheRock's bundled VA driver gave wrong rocDecode frames on gfx90a, and nobody has measured rocJPEG there.

  Draft the missing-symlink issue for TheRock (`ROCm/TheRock`: the core wheel's libva looks for `rocm_sysdeps/lib/radeonsi_drv_video.so`, which only the devel tree provides) as an upstream tool bug for Jeff. Do not post it.
- Install note: rocPyDecode has no wheel on PyPI or on AMD's index (checked 2026-12-03 for ROCm 7.2.0, 10.0.0 and 10.1.0). It is built from source (`ROCm/rocPyDecode`, `jpegDecode/` standalone CMake build against the ROCm SDK, about 1 minute, host code only, no GPU targets needed), or comes from the distro packages of a system ROCm install. The ROCm section of `installation.md` gets a short paragraph on this, and on the baseline-only coverage with the CPU fallback named.

Tests:
- New `tests/data/test_rocjpeg_pydicom_reader.py`, mirroring `test_nvimgcodec_pydicom_reader.py`:
  - mocked unit tests (lazy registration, `verify_suffix`, `to_gpu` ignored, env-var selection, fallback when unavailable), which run everywhere;
  - host-side gating tests (d): a SOF1, a progressive, a 4:1:1, a 32x32 and a no-scan stream are each routed to the CPU with the named reason. The no-scan stream must never reach rocJPEG. The check is the only barrier in front of the hardware, so run this test on a GPU no other job is using. The tests also cover the reference check (e), with an injected wrong digest;
  - a GPU integration test gated on `rocpyjpegdecode`. It compares `RocJpegPydicomReader` with `PydicomReader` on pydicom's bundled JPEG Baseline samples (`SC_rgb_jpeg_lossy_gdcm.dcm`, and `SC_rgb_dcmtk_+eb+cy+s2.dcm` / `+s4` if bundled) and on a grayscale 4:0:0 baseline DICOM built in the test (encode with Pillow, wrap with `pydicom.encaps.encapsulate`). It checks that the plugin, not Pillow, decoded (`decoder._available` holds only our label while decoding), and that a non-baseline sample (`JPEG2000.dcm`) still decodes on the CPU with the plugin registered.
- Tolerances from the measurement (risk 16):
  - grayscale `atol=1`;
  - RGB 4:4:4 `atol=3`;
  - chroma-subsampled RGB: rocJPEG's VCN upsampling differs from libjpeg-turbo's fancy upsampling (measured max 6 on 4:2:2 and 9 on 4:2:0), so assert on a mean-absolute-difference bound plus a max bound taken from the measured values, and record them.

  The test is ROCm-only, so this is not a loosened CUDA tolerance.
- The existing `test_nvimgcodec_pydicom_reader.py` must still pass with its CUDA expectations untouched. Its integration class skips on ROCm (no `nvidia.nvimgcodec`).

How a validator exercises it:
- Linux gfx942 / gfx90a / gfx1100 / gfx1201: build rocPyDecode `jpegDecode` into the job directory, put its `install/lib` on `PYTHONPATH`, and install `pydicom` and `pillow`. Then run `pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py tests/data/test_nvimgcodec_pydicom_reader.py tests/data/test_init_reader.py tests/transforms/test_load_image.py` and `MONAI_DICOM_READER=rocjpeg pytest tests/data/test_rocjpeg_pydicom_reader.py`. The GPU integration test must RUN and pass.
  - rocJPEG decodes on the VCN JPEG engine, so the per-arch question is whether the hardware backend initializes on that GPU. Record the result and the decode time. A failure to initialize on one arch is a measured per-arch gap for Jeff, not a skip.
  - Record the measured differences against `PydicomReader` per arch.
- Windows gfx1151: Linux-only by ruling. rocJPEG uses VA-API, and rocPyDecode supports Linux only. The Windows validator should see:
  - `rocpyjpegdecode` not importable;
  - `RocJpegPydicomReader.verify_suffix` returning False, with one warning;
  - `LoadImage` decoding DICOM on the CPU through `PydicomReader`/`ITKReader`;
  - the mocked unit tests run and pass;
  - the GPU integration test skipping with a reason naming rocPyDecode / Linux only.

  That skip is expected and recorded as such. Any other outcome (import error at `import monai`, a raised exception from `LoadImage`) is a failure.

### F2. `torch.cuda.gds` (hipFile) backend for GPUDirect Storage

Hook points (CUDA behavior unchanged: kvikio stays first whenever it is importable):
- `monai/data/image_reader.py`:
  - **Backend selection.** In `PydicomReader.__init__` and `NibabelReader.__init__`, `to_gpu` today requires CuPy and kvikio. It becomes: CuPy and (kvikio, or the torch GDS backend). The torch GDS backend is available when `sys.platform != "win32"` and `torch.cuda.gds.is_available()`.
  - **Reads.** `_get_array_data_from_gpu` (DICOM pixel data at `value_tell`) and `NibabelReader._get_array_data` (whole file) read into a `torch.empty(n, dtype=torch.uint8, device=...)` buffer with `torch.cuda.gds.GdsFile(filename, os.O_RDONLY).load_storage(buf.untyped_storage(), offset)`. The buffer is then handed to the unchanged CuPy code with `cp.from_dlpack(buf)` (zero copy). The rest of the `to_gpu` path is CuPy throughout (`cp.stack`, `swapaxes`, rescale), so CuPy stays required; on ROCm Linux it is `amd-cupy`.
  - **Warmup.** `warmup_kvikio` gets a torch-backend branch, or a backend-neutral sibling the constructor calls.
  - **Messages.** The warning text names both backends.
- `monai/data/dataset.py` `GDSDataset`:
  - On a cache hit with the torch backend, read each cached array directly into a `torch.empty(shape, dtype, device=f"cuda:{device}")` with `GdsFile.load_storage`. No CuPy is needed, and `cp.cuda.Device` becomes `torch.cuda.device`.
  - On a cache write, `kvikio_numpy.tofile` (a raw host write) becomes `ndarray.tofile`, which writes the same bytes, so a cache written by either backend reads with the other.
  - Raise a clear `RuntimeError` at construction when neither backend is available. Today it fails late, with an `OptionalImportError` on the first cache hit.
  - Upstream slip at `dataset.py:1684` (list-of-dicts cache-hit branch: `item[i].reshape` should be `item_k.reshape`). Write the new torch branch correctly. Leave the kvikio branch as upstream has it, and record the slip in notes.md as a separate upstream fix for Jeff, not part of this port.
- Measured constraints:
  - `GdsFile` opens with `O_DIRECT`. Unaligned offsets and sizes worked on overlayfs and tmpfs (352/1000, 1234/77777).
  - `GdsFile.load_storage` reads exactly `storage.nbytes()` bytes, so size the buffer to the read.
  - `torch.cuda.gds` exists only when torch was built with hipFile: `USE_CUFILE`, ROCm >= 7.14, not WIN32 (`/var/lib/jenkins/pytorch/CMakeLists.txt:404`, `cmake/Dependencies.cmake:1184`).
  - `GdsFile.__init__` raises on win32.
- Install note (ROCm section of `installation.md`): `to_gpu=True` and `GDSDataset` work on ROCm through PyTorch's `torch.cuda.gds` (hipFile) when PyTorch reports `torch.cuda.gds.is_available()`, with `amd-cupy` for the reader path, and on Linux only. On a filesystem without direct GPU I/O support, hipFile uses its POSIX compatibility path.

Tests (gates widened, CUDA cases unchanged):
- `tests/data/test_gdsdataset.py`: `skipUnless(has_cp and has_kvikio_numpy)` becomes "kvikio or the torch GDS backend". Add one test that forces the torch backend when kvikio is also installed, so a CUDA host with kvikio covers both, and one cross-backend cache read if both are present.
- `tests/transforms/test_load_image.py` (`TEST_CASE_GPU_1..6`, the three `@SkipIfNoModule("kvikio")` tests) and `tests/data/test_init_reader.py` (`test_load_image_to_gpu`, `test_readers_to_gpu`): gate on a shared test helper ("kvikio or torch GDS backend") instead of `SkipIfNoModule("kvikio")`.

How a validator exercises it:
- Linux gfx942 / gfx90a / gfx1100 / gfx1201: first record `torch.cuda.gds.is_available()` (it must be True), the torch build, and the filesystem type of the test temp directory. Then, with `amd-cupy` installed, run `pytest -v -rs tests/data/test_gdsdataset.py tests/transforms/test_load_image.py tests/data/test_init_reader.py`. Every GDS and `to_gpu` case must RUN and pass, not skip.
  - Fleet containers sit on overlayfs, where hipFile necessarily takes its POSIX compatibility path. A validator there proves the API path and the results, not DMA throughput. A host with a GDS-capable local filesystem (ext4/xfs on NVMe with the amdgpu P2P stack) may add a run there as extra evidence; record which one ran.
  - A Linux ROCm torch without hipFile (`is_available()` False) is an environment gap to record and fix by using a hipFile-enabled torch. It is never a pass.
- Windows gfx1151: Linux-only. PyTorch disables `USE_CUFILE` on WIN32 and `GdsFile` raises on win32. The Windows validator should see:
  - `torch.cuda.gds.is_available()` False;
  - `to_gpu=True` warning once and loading on the CPU;
  - `GDSDataset(...)` raising the new clear `RuntimeError`;
  - every GDS / `to_gpu` test skipping with a reason naming the missing backend.

  Those skips are expected and recorded. Anything else is a failure.

## Risk list

1. **`_compiled_unsupported()` disables the compiled path on gfx12 (a real ROCm defect, unchanged at f300d3de).** `monai/transforms/spatial/functional.py:58-96` applies the CUDA rule "compute capability major >= 12, or above `MONAI_MAX_COMPUTE_CAPABILITY`". On ROCm, `major`/`minor` are the gfx version: gfx942 = 9.4, gfx1100 = 11.0, gfx1151 = 11.5, gfx1201 = 12.0. `TORCH_CUDA_ARCH_LIST` is unset, so `max_compute_capability()` is 0, and every gfx12 device is marked unsupported. `Resample`, `SpatialResample` and `Warp` then fall back silently to `grid_sample` on RDNA4 and newer. Fix: return False when `torch.version.hip` is set. On ROCm, a missing arch fails loudly ("no kernel image is available") rather than producing silent wrong results. Update `tests/transforms/test_spatial_gpu_support.py` (`test_cuda_device_detection`, `test_resample_compilation_flag_respected`, `test_compiled_unsupported_logic`) for the ROCm expectation without changing the CUDA cases.
2. **GMM JIT build timeout** (300 s). Measure the build time on every platform. If it is close, raise the default in `loader.py`; do not skip.
3. **GMM test hides build failures as skips** (`test_gmm.py:286-291`, `@skip_if_quick`). Treat any GMM skip as a failure and run without `QUICKTEST`.
4. **Compiled-path tests need `BUILD_MONAI=1` at test time** (`USE_COMPILED`). `test_bilateral_approx_cuda.py` and `test_phl_cuda.py` must run, not skip. `print_config` now also prints `monai._C.compiled_with_cuda: 1` for a device build, which is a quick check.
5. **GMM on wave64 (gfx942/gfx90a):** correct by reading; `test_gmm.py` must run and pass.
6. **GMM on wave32 (gfx1100/gfx1201/gfx1151):** CUDA semantics; low risk.
7. **`BLOCK_SIZE 32` launches:** performance only; out of scope.
8. **Windows extension build (gfx1151).** Upstream builds only the CPU `_C` on Windows. Expected failure classes:
   - `omp_flags()` gives `/openmp` under clang-cl (check `torch_parallel_backend()` first);
   - the `[device-gfx1151]` torch extra;
   - ninja and the host compiler on PATH for the GMM JIT.

   Workarounds go in `setup.py`/`loader.py`, guarded to win32 + ROCm.
9. **Windows JIT (GMM):** classify DLL-load and exit-127 failures as environment failures first.
10. **CuPy on Windows from source.** If the build is too heavy for the gfx1151 host, record the measured reason and bring it to Jeff.
11. **Dependency installs replace the ROCm torch.** Use `print_dependencies.py all_amd testing` with the AMD index, never `all` or `nvimgcodec`, and check `torch.version.hip` after every install. `amd-hipcim` needs Python 3.12. Use `nvsubquadratic --no-deps`.
12. **RDNA numerical tolerance:** classify each failure. Any bump is gated on `torch.version.hip`.
13. **Intermittent MIOpen faults:** rerun the failing module in a fresh process and record first-pass and rerun results separately.
14. **CUDA no-regression.** Any change to `.cu`, `setup.py` or `loader.py` is compiled with real nvcc (mi355 host) before it goes to Jeff. The Python changes (`functional.py`, `image_reader.py`, `dataset.py`, `array.py`) get their CUDA unit tests run where a CUDA GPU is available. Otherwise record `cuda-not-validated: <reason>`.
15. **rocJPEG environment (F1).** The pip-SDK library preload and the libva driver path (F1 hook point, items a/b) are the difference between "works" and "silently CPU". The validator records that `RocJpegPydicomReader` actually decoded on the GPU (plugin label in `_available`, decode time), not only that the test passed. On gfx90a specifically, compare decoded pixels with the CPU decode, because the bundled VA driver mis-decodes rocDecode video on that arch. If the reference check (F1 e) refuses the GPU there, that is a measured per-arch gap for Jeff, with the same `strace`/`LIBVA_DRIVERS_PATH=/usr/lib/x86_64-linux-gnu/dri` split the skill describes.
16. **rocJPEG vs libjpeg pixel differences (F1).** Chroma upsampling differs for 4:2:2/4:2:0 (measured max 6/9, mean 0.80/1.15), and grayscale is within 1. A DICOM viewer comparison would not notice, but `atol=2`, the NVIDIA test's bound, fails for subsampled colour. Use the measured, documented bounds. Coverage is narrow by nature: JPEG Baseline is 8-bit only, so 12/16-bit CT and MR (JPEG Lossless, J2K) decode on the CPU. The docs say so.
17. **GDS backend semantics (F2).** O_DIRECT, exact-size storage reads, a hipFile-enabled torch, and compatibility mode on overlayfs (F2 constraints). The CuPy hand-off assumes `cp.from_dlpack` accepts a ROCm torch tensor with `amd-cupy`. That was not testable here (the fleet guard forbids pip installs in this job), so the porter checks it first.

## File-by-file change list

Required at the base:

- `monai/transforms/spatial/functional.py`: `_compiled_unsupported()` returns False on a ROCm torch (risk 1).
- `tests/transforms/test_spatial_gpu_support.py`: ROCm branch of the expectations.
- `monai/data/rocjpeg_pydicom_plugin.py` (new): F1 plugin helpers and the frame decoder.
- `monai/data/image_reader.py`: `RocJpegPydicomReader`, `DICOM_READER_ENV_MAP["rocjpeg"]`, `__all__`, the `get_preferred_dicom_reader_key` docstring (F1); and the GDS backend selection, reads and warmup in `PydicomReader`/`NibabelReader` (F2).
- `monai/data/__init__.py`: export `RocJpegPydicomReader`.
- `monai/transforms/io/array.py`, `monai/transforms/io/dictionary.py`: `SUPPORTED_READERS` entry and the `MONAI_DICOM_READER` docstrings.
- `monai/data/dataset.py`: `GDSDataset` torch backend and the construction-time check (F2).
- `tests/data/test_rocjpeg_pydicom_reader.py` (new); `tests/data/test_nvimgcodec_pydicom_reader.py` (registration-order expectations only); `tests/data/test_gdsdataset.py`, `tests/transforms/test_load_image.py`, `tests/data/test_init_reader.py` (backend gates); a shared skip helper in `tests/test_utils.py` if needed.
- `docs/source/installation.md`, ROCm section only, additive:
  - the rocJPEG DICOM decoder (rocPyDecode build, baseline only, CPU fallback named, Linux only);
  - `torch.cuda.gds` for `to_gpu`/`GDSDataset` (Linux only);
  - `BUILD_MONAI=1` at runtime for the compiled extensions, if the section does not already say it.

  Optionally, one line in the `NvImgCodecPydicomReader`/`GDSDataset` docstrings pointing to the ROCm counterpart.

Likely, if validation exposes them:

- `setup.py`: Windows + ROCm guards (risk 8).
- `monai/_extensions/loader.py`: Windows JIT flags; the build timeout (risk 2).
- Test tolerances gated on ROCm, per failure, with the measured differences recorded.

Not in scope: the extras, `print_dependencies.py`, version reporting and `Dockerfile.rocm` (ruling 2026-12-03); a MIGraphX backend (deferred); GPU decoding of non-baseline transfer syntaxes (no ROCm library); a kvikio port; performance work on 32-thread blocks; the `dataset.py:1684` kvikio-branch slip (a separate upstream fix).

## Build commands

Linux (any arch; gfx942 shown). Use a job venv with Python 3.12 (amd-hipcim is cp312 only) and a ROCm torch for the host arch that reports `torch.cuda.gds.is_available()`. The `rocm[libraries,devel]` SDK must be present: `devel` carries the hipcc toolchain and the VA driver rocJPEG needs. A system `/opt/rocm` also works.

```bash
export PYTORCH_ROCM_ARCH=gfx942          # gfx90a / gfx1100 / gfx1201 / gfx1151 per host
export OMP_NUM_THREADS=1 MAX_JOBS=<physical cores>
AMD_INDEX=https://pypi.amd.com/rocm-10.0.0/simple/
$PY monai/config/print_dependencies.py build-system | xargs -d '\n' $PY -m pip install --no-build-isolation
$PY monai/config/print_dependencies.py all_amd testing > agent_space/rocm-req.txt
$PY -m pip install --extra-index-url $AMD_INDEX -r agent_space/rocm-req.txt pytest parameterized
$PY -c "import torch, cupy; print(torch.__version__, torch.version.hip, torch.cuda.gds.is_available(), cupy.__version__)"
BUILD_MONAI=1 utils/timeit.sh MONAI compile -- $PY -m pip install --no-build-isolation --no-deps -e .
export BUILD_MONAI=1
$PY -c "import monai; monai.config.print_config()" | grep -E "HIP version|compiled_with_cuda|USE_COMPILED"
$PY -c "from monai._extensions import load_module; load_module('gmm', {'CHANNEL_COUNT':1,'MIXTURE_COUNT':2,'MIXTURE_SIZE':3}, verbose_build=True)"
$PY -c "from cucim import CuImage"
$PY -m pip install --no-deps nvsubquadratic && $PY -m pip install omegaconf einops
# F1: rocPyDecode JPEG binding, built into the job directory
git clone --depth 1 https://github.com/ROCm/rocPyDecode agent_space/rocPyDecode
R=$(rocm-sdk path --root)   # or /opt/rocm
cmake -S agent_space/rocPyDecode/jpegDecode -B agent_space/rocPyDecode/jpegDecode/build -G Ninja \
  -DCMAKE_PREFIX_PATH=$R -DROCM_PATH=$R -DCMAKE_INSTALL_PREFIX=$PWD/agent_space/rocpyjpeg \
  -DPython3_EXECUTABLE=$PY -DPYTHON_VERSION_SUGGESTED=3.12
cmake --build agent_space/rocPyDecode/jpegDecode/build --parallel && cmake --install agent_space/rocPyDecode/jpegDecode/build
export PYTHONPATH=$PWD/agent_space/rocpyjpeg/lib
$PY -c "from monai.data.rocjpeg_pydicom_plugin import is_rocjpeg_available; print(is_rocjpeg_available())"   # True
```

The setup log must print `BUILD_MONAI_CUDA=True`. The hipified `*.hip` / `*_hip.*` siblings and the JIT's hipified GMM files are untracked build output and must not be committed. Also confirm that the non-editable route works from a fresh clone (`pip install --no-build-isolation .`, then run the GPU tests from outside the tree).

Windows (gfx1151): the same sequence in a TheRock ROCm Windows torch venv (`torch[device-gfx1151]`), with CuPy built from the MOAT cupy port. There is no hipCIM, no rocPyDecode and no GDS on Windows (F1/F2 Windows expectations). Record the compiler `CUDAExtension` selects for the `.cpp` and `.hip` files, and the GMM JIT build time.

## Test plan

GPU tests that exercise the compiled code (must RUN and pass on every platform; `BUILD_MONAI=1`, no `QUICKTEST`):

```bash
BUILD_MONAI=1 utils/timeit.sh MONAI test -- $PY -m pytest -v -rs \
  tests/networks/layers/filtering tests/networks/layers/test_gmm.py \
  tests/networks/layers/test_grid_pull.py tests/networks/layers/test_lltm.py \
  tests/utils/test_enum_bound_interp.py tests/transforms/test_spatial_gpu_support.py \
  tests/networks/blocks/warp tests/transforms/test_resampler.py \
  tests/transforms/test_resample_backends.py tests/transforms/functional/test_resample.py
```

On gfx12, also check that `_compiled_unsupported(torch.device('cuda'))` is False after the risk-1 fix.

Feature-item tests (F1 and F2; Linux must RUN them, Windows records the expected skips):

```bash
BUILD_MONAI=1 utils/timeit.sh MONAI test -- $PY -m pytest -v -rs \
  tests/data/test_rocjpeg_pydicom_reader.py tests/data/test_nvimgcodec_pydicom_reader.py \
  tests/data/test_gdsdataset.py tests/transforms/test_load_image.py tests/data/test_init_reader.py
MONAI_DICOM_READER=rocjpeg BUILD_MONAI=1 $PY -m pytest -v -rs tests/data/test_rocjpeg_pydicom_reader.py
```

Optional-dependency paths (must run where the dependency exists):

```bash
# Linux: amd-hipcim + amd-cupy installed; the test files that reference cucim or cupy
BUILD_MONAI=1 $PY -m pytest -v -rs $(grep -rlE "cucim|cupy" tests --include='test_*.py')
BUILD_MONAI=1 $PY -m pytest -v -rs tests/networks/blocks/test_hyena_block.py tests/networks/nets/test_hyena_nd_unetr.py
```

Full unit suite (upstream's runner), then integration:

```bash
BUILD_MONAI=1 utils/timeit.sh MONAI test -- ./runtests.sh --unittests      # no --build: already installed
BUILD_MONAI=1 utils/timeit.sh MONAI test -- ./runtests.sh --net            # integration, Linux wave64 and wave32
```

Evidence per platform:
- passed/failed/errored/skipped counts (first pass, plus any fresh-process rerun, recorded separately);
- the GPU-test skip list with reasons;
- head sha;
- torch, ROCm/HIP, amd-cupy, amd-hipcim and rocPyDecode versions;
- the GMM JIT build time;
- for F1, whether the rocJPEG hardware backend initialized, plus the measured pixel differences;
- for F2, `torch.cuda.gds.is_available()` and the test filesystem type.

Non-GPU regression set: the same suite's CPU cases. A failure there is checked against the same suite at f300d3de on the same host before it is charged to the port.

Platform order (Jeff's ruling): Linux wave64 (gfx942; gfx90a if available) and Linux wave32 (gfx1100, gfx1201) first. Windows gfx1151 goes last, only after both Linux gates pass at the same head. gfx1201 proves risk 1.

CUDA no-regression (before presenting): on the mi355 host with real nvcc, `BUILD_MONAI=1 pip install --no-build-isolation -e .` against a CUDA torch, then `pytest tests/transforms/test_spatial_gpu_support.py tests/networks/layers/test_grid_pull.py`. Where a CUDA GPU with kvikio is available, also run `tests/data/test_gdsdataset.py tests/transforms/test_load_image.py tests/data/test_nvimgcodec_pydicom_reader.py`, which covers the kvikio-first ordering and the unchanged NVIDIA reader. Record the commands and results, or `cuda-not-validated: <exact reason>`.

## Open questions

Questions 1-3 of 2026-11-20 are answered (notes.md):
- 1 = now, option (b): rocJPEG baseline-JPEG decoder (F1), 2026-12-02.
- 2 = now, option (c): `torch.cuda.gds` backend (F2), 2026-12-02.
- 3 = stay clear of #9161/#9290 and move the base to a `dev` tip containing both (f300d3de), 2026-12-03.

Remaining, not blocking the porter:

4. Delivery: an upstream PR to Project-MONAI, or only Jeff's comparison with amd-develop. Jeff decides after validation.
5. For Jeff when the port is presented, not before:
   - the TheRock libva driver-path issue draft (F1, hook point b);
   - the `dataset.py:1684` upstream slip, as a separate upstream fix.
