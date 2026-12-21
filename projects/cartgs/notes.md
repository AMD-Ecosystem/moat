# cartgs notes

## Intake screen (2026-12-21, linux-gfx1100 fleet worker, headless)

Requested by a community member in port request https://github.com/AMD-Ecosystem/moat/issues/67 (bjoernellens1, 2026-11-25). Upstream https://github.com/DapengFeng/cartgs, screened at `547c9055f52529dd920cdb3e4211d8e1c0ee68e3` (2025-02-05). CaRtGS (RA-L) is a real-time Gaussian-splatting SLAM system: ORB-SLAM3 tracking plus a LibTorch C++ Gaussian mapper with a custom CUDA rasterizer and a splat-wise backward pass. It is a derivative of Photo-SLAM (HuajianUP/Photo-SLAM); the CMake project is still named `photo-slam`.

### Licence (recorded fact: `GPL-3.0 AND non-commercial (Inria Gaussian-Splatting License)`, tier 4)

The repository carries two licence files, and the per-file headers say cleanly which file is under which. This is mixed licensing, but not ambiguous: every file names its own terms.

- `LICENSE`: GPL-3.0 text. Covers the SLAM glue (33 files with GPL headers: `src/gaussian_mapper.cpp`, `include/gaussian_mapper.h`, `examples/`, ...) and the vendored ORB-SLAM3 (GPL-3.0).
- `LICENSE.md`: the Inria/MPII Gaussian-Splatting License, research and evaluation use only, with section 4.2 carrying the non-commercial limitation into derivative works. 28 files carry the Inria header ("free for non-commercial, research and evaluation use under the terms of the LICENSE.md file"), and they are the CUDA surface: `cuda_rasterizer/{auxiliary.h,backward.cu,backward.h,config.h,forward.cu,forward.h,rasterize_points.*,rasterizer.h,rasterizer_impl.*}`, `third_party/simple-knn/*`, `src/gaussian_{model,parameters,rasterizer,renderer}.cpp`, the matching headers, and `python/diff-gaussian-rasterization/`. The `gaussian_*` headers say "Derivative Works of Gaussian Splatting ... as part of Photo-SLAM, and modified by Dapeng Feng in 2024".
- MIT: `cuda_rasterizer/adam.cu`, `adam.h` (Mallick and Goel et al., the Taming-3DGS optimizer), and the MIT performance-optimization note in the Inria headers. BSD-style: `include/sh_utils.h` (PlenOctree), `third_party/colmap/utils/endian.h`. `third_party/tinyply` 2.3.4 is public domain (header in `tinyply.h`; `tinyply.cpp` has none). `viewer/imgui` is MIT; ORB-SLAM3's Thirdparty (DBoW2, g2o BSD, Sophus MIT) is permissive. `cuda_rasterizer/conv.cu`, `python/{eval,run,utils,shapeReplicaGT}.py` and `scripts/img2vid.py` carry no header and fall under the root GPL-3.0.
- Submodules `third_party/opencv` (`a03b813`) and `third_party/opencv_contrib` (`b236c71`) are Apache-2.0, and are build dependencies only.
- `python3 utils/licenses.py check DapengFeng/cartgs` reports GPL-3.0 tier 3 from GitHub's field alone; that misses `LICENSE.md`. `python3 utils/licenses.py scan-nvidia agent_space/cartgs-screen`: no NVIDIA proprietary licence text.

Consequence: almost every line a HIP port touches (rasterizer, simple-knn) is in Inria-licensed files, so the contribution is a derivative of Inria non-commercial code inside a GPL-3.0 project. MOAT precedent goes both ways and the clearance is a person's: 3DGS-LM (tier 4, Inria rasterizer) was cleared by jeffdaily on 2026-08-06 ("the risk is in USING these projects, not in contributing to them; covers this project only"), while xbillowy/diff-surfel-rasterizations was dispositioned `license-blocked` with the fork as the deliverable. For use (shipping it in AMD software) the non-commercial terms bar it outright; this screen is about contribution only.

### Duplicate effort

- Upstream: zero pull requests ever (open or closed); branches are `main` and `gh_pages`; 5 issues, none about AMD/ROCm/HIP. README has no AMD/ROCm/HIP mention.
- Forks (5): rvlab-univ/cartgs (0 commits ahead), OpenSourceRoboticsRepos, ShineAhn, tfgbestneal, 3DXScape, none pushed after upstream. `szcascsa/cartgs` is a separate research variant with no HIP code.
- AMD-Ecosystem and ROCm: no cartgs or Photo-SLAM repository (`AMD-Ecosystem/cartgs`, `AMD-Ecosystem/Photo-SLAM` both 404); no repo search hit for Gaussian-splatting SLAM on ROCm.
- The requester says they have a local HIP candidate exercised on gfx1151, but it is not public (no cartgs repository under their account). Their public related work is a ROCm port of RTG-SLAM, https://github.com/bjoernellens1/RTG-SLAM/tree/rocm-7.2, which uses the same Inria rasterizer and CUB tile sort. That is a useful reference for the planner, not a duplicate of this port. The issue also proposes a shared CUB/hipCUB radix-sort wrapper across 3DGS mappers; that is outside a minimal port and would be the person's call.
- Inside MOAT: `gaussian_splatting` (joeyan), `faster-gaussian-splatting` and op43dgs/3DGS-LM ported the same Inria rasterizer and simple-knn; their notes record the recurring fixes (spaced `<< <` launch syntax, `#include <cfloat>` for FLT_MAX, the `__CUDACC__` define in simple-knn).

Verdict: none. No existing or in-flight AMD port anywhere public.

### Viability and CUDA surface

Genuine CUDA, about 4.1k lines across 11 `.cu` files: `cuda_rasterizer/*.cu`, `src/operate_points.cu`, `src/stereo_vision.cu`, `third_party/simple-knn/*.cu`. Built through CMake `LANGUAGES CXX CUDA` with `find_package(CUDA)`, `find_package(Torch)` (LibTorch C++, cu121 in `build.sh`), and a hard-coded `CUDA_ARCHITECTURES "75;86"` on `cuda_rasterizer`.

- Libraries: CUB (`DeviceRadixSort`, `DeviceScan`, `DeviceReduce`, `BlockReduce`), Thrust (`device_vector`, `sequence`), cooperative groups. All map to hipCUB/rocThrust/HIP cooperative groups.
- Wavefront: `backward.cu` (the splat-wise backward, CaRtGS's contribution) uses `cg::tiled_partition<32>(block)` with `shfl_up`, `meta_group_size/rank`, and `auxiliary.h` defines `NUM_WARPS (BLOCK_SIZE / 32)`, with buckets of 32 splats per warp. Logical 32-wide tiles exist on wave64 in HIP, but the planner must check the bucket indexing assumes a logical tile of 32 and not a hardware warp. 16x16 blocks. No inline PTX, no `__half`, no textures.
- OpenCV CUDA: `include/camera.h`, `include/tensor_utils.h`, `include/gaussian_mapper.h`, `src/gaussian_mapper.cpp` use `cv::cuda::GpuMat`, `cv::cuda::resize` (cudawarping), cudaimgproc, and `cv::cuda::createStereoSGM` (cudastereo). MOAT's `opencv_contrib` port has cudawarping (4535/4535), cudaimgproc (3671/3671) and cudastereo (128/128) passing, so this is recorded as `depends_on: [opencv_contrib]`. `build.sh` also builds OpenCV with cuDNN/cuFFT/cuBLAS/NVCUVID/NVCUVENC on; those are not needed by CaRtGS's own code and the planner should build the minimal module set.
- CPU-side dependencies: ORB-SLAM3 (vendored) with DBoW2/g2o/Sophus, Eigen3, jsoncpp, glm, glfw3/OpenGL (viewer), optional realsense2. LibTorch ROCm is available.
- Tests: none in-tree. Validation would be an end-to-end run of `bin/tum_rgbd` or `bin/replica_rgbd` with `no_viewer` on TUM RGB-D / Replica (download scripts in `scripts/`) and comparing PSNR/ATE with the paper or a CUDA baseline on the mi355 or NVIDIA fleet host. The requester names headless RGB-D as the first target, which matches.
- Upstream activity: last push 2025-02-20, issue #4 unanswered since 2025-03-28, no PR ever opened. Dormant but not archived; a PR can be opened, but a response is unlikely. Per the standing practice for dormant upstreams, a clean complete port would still be sent; the fork would be the practical deliverable either way.

### Recommendation

Fork (`set-intake fork`, viable yes). The port is technically ordinary for an Inria-rasterizer project, MOAT already has the OpenCV CUDA modules it needs passing, there is no competing AMD effort, and a community member asked for it. What decides it is the licence: the CUDA surface is Inria non-commercial (tier 4), so taking it up needs the same per-project clearance 3DGS-LM got, or a `license-blocked` decline as with diff-surfel-rasterizations. If declined, the reason would be `license-blocked`.
