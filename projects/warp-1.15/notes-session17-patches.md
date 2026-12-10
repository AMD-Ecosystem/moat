# warp-1.15 porting session 17: prepared fork commits (not pushed)

The three commits on `release/1.15.0.amd0` on top of `3a31d7ce`, prepared on linux-gfx950 on 2026-12-02 and not pushed, because the porting lock could not be taken from `ported` (see "Porting session 17" in `notes.md`). Apply with `git am` on a clone at `3a31d7ce`; the result must be tree `f22e58c0035649c1a9fd93d646f61cd827e3e0fc` (commit `a2b04cd6836bd8aee8be5c2a4ad7eee593c62b46` when authored as here).

````
From a1002046c45eff6b6114eadb7e563662347cefb9 Mon Sep 17 00:00:00 2001
From: Jeff Daily <jeff.daily@amd.com>
Date: Wed, 2 Dec 2026 23:14:58 +0000
Subject: [PATCH 1/3] [ROCm] Copy with a kernel in captures on HIP devices
 other than 0

On a machine with two AMD GPUs, a graph captured on the second device fails to instantiate (hipErrorNotSupported) when it holds a device-to-device copy whose source and destination were both allocated during the capture. HIP reserves the address range of every graph allocation through device 0, so it assigns such a copy node to device 0, and the graph then looks like a multi-device graph, which HIP refuses. The padded BSR transpose and triplet assembly make this copy (the sort output copied back), and so does wp.copy between two arrays allocated in the capture.

On HIP, the three device-to-device copies in sparse.cu and the one in wp_memcpy_d2d now go through a helper that copies with a small kernel instead of hipMemcpyAsync while the stream captures on a device other than 0 and that device is the current device. A kernel node takes its device from the current device, so the graph stays on one device. Outside a capture, on device 0, or when the stream belongs to another device than the current one (a peer copy, which a kernel on the stream's device could not read), the helper calls hipMemcpyAsync as before. Every added line is inside a HIP-only preprocessor block with the original call in the other branch, so the CUDA build is unchanged.

With the copies working, the skip of the four padded BSR capture tests on HIP devices other than 0 is removed, and they run on every device again. The pinned host copy skip stays: its graphs copy between host memory and a capture allocation, which this change does not touch, and test_cuda_graph_alloc_transient_stream still fails to instantiate on the second device without it.

Authored with Claude.

Test Plan:

On a machine with two AMD GPUs, the four tests pass on the second device:

```
python -m unittest -v warp.tests.test_apic.TestApic.test_capture_with_padded_bsr_transpose_cuda_1 warp.tests.test_apic.TestApic.test_capture_padded_bsr_transpose_rebuilds_offsets_cuda_1 warp.tests.test_sparse.TestSparse.test_padded_bsr_capture_triplets_and_overflow_cuda_1 warp.tests.fem.test_fem_integrate.TestFemIntegrate.test_padded_sparse_assembly_cuda_1
```

With two GPUs and with one:

```
python -m warp.tests -s autodetect -p 'test_sparse.py'
python -m warp.tests -s autodetect -p 'test_apic.py'
python -m warp.tests -s autodetect -p 'test_fem_integrate.py'
python -m warp.tests -s autodetect -p 'test_graph.py'
python -m warp.tests -s autodetect -p 'test_copy.py'
python -m warp.tests -s autodetect -p 'test_async.py'
python -m warp.tests -s autodetect -p 'test_streams.py'
```

Signed-off-by: Jeff Daily <jeff.daily@amd.com>
---
 warp/native/cuda_util.h              |  4 +++
 warp/native/sparse.cu                | 16 +++++++++++
 warp/native/warp.cu                  | 41 ++++++++++++++++++++++++++++
 warp/tests/fem/test_fem_integrate.py |  3 --
 warp/tests/test_apic.py              |  8 ------
 warp/tests/test_sparse.py            |  3 --
 warp/tests/unittest_utils.py         | 14 ----------
 7 files changed, 61 insertions(+), 28 deletions(-)

diff --git a/warp/native/cuda_util.h b/warp/native/cuda_util.h
index f434c9e4e..0d3ab6d56 100644
--- a/warp/native/cuda_util.h
+++ b/warp/native/cuda_util.h
@@ -60,6 +60,10 @@ inline dim3 wp_launch_grid(size_t num_blocks, unsigned int block_dim)
         kernel<<<WP_LAUNCH_GRID(num_blocks, 256), 256, 0, stream>>>args; \
         end_cuda_range(WP_TIMING_KERNEL_BUILTIN, stream); }}
 #endif  // _DEBUG
+
+#if WP_ENABLE_HIP
+cudaError_t wp_hip_memcpy_d2d_async(void* dest, const void* src, size_t n, cudaStream_t stream);
+#endif
 #endif  // defined(__CUDACC__) || defined(__HIPCC__)
 
 
diff --git a/warp/native/sparse.cu b/warp/native/sparse.cu
index e9069787c..dbcb7a240 100644
--- a/warp/native/sparse.cu
+++ b/warp/native/sparse.cu
@@ -1269,9 +1269,13 @@ WP_API void wp_bsr_matrix_from_triplets_device(
         // or not Ensures the sorted keys are available in summed_block_indices if
         // needed
         if (return_summed_blocks && d_keys.Current() != tpl_block_indices) {
+#if WP_ENABLE_HIP
+            check_cuda(wp_hip_memcpy_d2d_async(tpl_block_indices, d_keys.Current(), nnz * sizeof(int), stream));
+#else
             check_cuda(cudaMemcpyAsync(
                 tpl_block_indices, d_keys.Current(), nnz * sizeof(int), cudaMemcpyDeviceToDevice, stream
             ));
+#endif
         }
     }
 
@@ -1451,9 +1455,15 @@ WP_API void wp_bsr_transpose_device(
         // or not. For compact output, ensure the sorted keys are available in
         // src_block_indices.
         if (!padded && d_keys.Current() != src_block_indices) {
+#if WP_ENABLE_HIP
+            check_cuda(
+                wp_hip_memcpy_d2d_async(src_block_indices, src_block_indices + nnz, size_t(nnz) * sizeof(int), stream)
+            );
+#else
             check_cuda(cudaMemcpyAsync(
                 src_block_indices, src_block_indices + nnz, size_t(nnz) * sizeof(int), cudaMemcpyDeviceToDevice, stream
             ));
+#endif
         }
     }
 
@@ -1461,10 +1471,16 @@ WP_API void wp_bsr_transpose_device(
     const int* sorted_src_blocks = d_keys.Current();
     if (padded) {
         sorted_src_blocks = sorted_src_block_indices.buffer();
+#if WP_ENABLE_HIP
+        check_cuda(wp_hip_memcpy_d2d_async(
+            sorted_src_block_indices.buffer(), d_keys.Current(), size_t(nnz) * sizeof(int), stream
+        ));
+#else
         check_cuda(cudaMemcpyAsync(
             sorted_src_block_indices.buffer(), d_keys.Current(), size_t(nnz) * sizeof(int), cudaMemcpyDeviceToDevice,
             stream
         ));
+#endif
     } else {
         sorted_src_blocks = src_block_indices;
     }
diff --git a/warp/native/warp.cu b/warp/native/warp.cu
index 16b3da29c..6e9ef8e06 100644
--- a/warp/native/warp.cu
+++ b/warp/native/warp.cu
@@ -1491,6 +1491,43 @@ bool wp_memcpy_d2h(void* context, void* dest, void* src, size_t n, void* stream)
     return result;
 }
 
+#if WP_ENABLE_HIP
+static __global__ void hip_memcpy_d2d_kernel(uint8_t* dest, const uint8_t* src, size_t n)
+{
+    const size_t stride = size_t(gridDim.x) * blockDim.x;
+    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
+    if (((uintptr_t(dest) | uintptr_t(src) | n) & 15) == 0) {
+        for (; i < n / 16; i += stride)
+            reinterpret_cast<uint4*>(dest)[i] = reinterpret_cast<const uint4*>(src)[i];
+        return;
+    }
+    for (; i < n; i += stride)
+        dest[i] = src[i];
+}
+
+// HIP assigns a captured device-to-device memcpy between two allocations made in the capture to device 0, and a graph
+// captured on another device then fails to instantiate (hipErrorNotSupported), so a capture on another device copies
+// with a kernel when the memory belongs to the current device (the kernel cannot reach a peer device's memory)
+cudaError_t wp_hip_memcpy_d2d_async(void* dest, const void* src, size_t n, cudaStream_t stream)
+{
+    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
+    int stream_device = 0;
+    int current_device = 0;
+    if (n == 0 || hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusActive
+        || hipStreamGetDevice(stream, &stream_device) != hipSuccess || stream_device == 0
+        || hipGetDevice(&current_device) != hipSuccess || current_device != stream_device)
+        return cudaMemcpyAsync(dest, src, n, cudaMemcpyDeviceToDevice, stream);
+
+    const unsigned int threads = 256;
+    const size_t items = (((uintptr_t(dest) | uintptr_t(src) | n) & 15) == 0) ? n / 16 : n;
+    const unsigned int blocks = unsigned(std::min<size_t>((items + threads - 1) / threads, 4096));
+    hip_memcpy_d2d_kernel<<<blocks, threads, 0, stream>>>(
+        static_cast<uint8_t*>(dest), static_cast<const uint8_t*>(src), n
+    );
+    return cudaGetLastError();
+}
+#endif
+
 bool wp_memcpy_d2d(void* context, void* dest, void* src, size_t n, void* stream)
 {
     ContextGuard guard(context);
@@ -1503,7 +1540,11 @@ bool wp_memcpy_d2d(void* context, void* dest, void* src, size_t n, void* stream)
 
     begin_cuda_range(WP_TIMING_MEMCPY, cuda_stream, context, "memcpy DtoD");
 
+#if WP_ENABLE_HIP
+    bool result = check_cuda(wp_hip_memcpy_d2d_async(dest, src, n, cuda_stream));
+#else
     bool result = check_cuda(cudaMemcpyAsync(dest, src, n, cudaMemcpyDeviceToDevice, cuda_stream));
+#endif
 
     end_cuda_range(WP_TIMING_MEMCPY, cuda_stream);
 
diff --git a/warp/tests/fem/test_fem_integrate.py b/warp/tests/fem/test_fem_integrate.py
index cc66a11c4..47d91623a 100644
--- a/warp/tests/fem/test_fem_integrate.py
+++ b/warp/tests/fem/test_fem_integrate.py
@@ -516,9 +516,6 @@ def test_integrate_high_order(test, device):
 
 
 def test_padded_sparse_assembly(test, device):
-    if not is_graph_copy_between_capture_allocations_supported(device):
-        test.skipTest(GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED)
-
     with wp.ScopedDevice(device):
         geo = fem.Grid3D(res=(4, 4, 4))
         space = fem.make_polynomial_space(geo, degree=1)
diff --git a/warp/tests/test_apic.py b/warp/tests/test_apic.py
index 10feac259..5f66ebac2 100644
--- a/warp/tests/test_apic.py
+++ b/warp/tests/test_apic.py
@@ -15,14 +15,12 @@ import warp as wp
 import warp._src.context as wp_context
 from warp._src.apic.capture import APICapture
 from warp.tests.unittest_utils import (
-    GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED,
     add_function_test,
     get_cuda_test_devices,
     get_test_devices,
     get_test_devices_with_cuda_graph_module_load,
     get_test_devices_with_graph_capture_allocation,
     get_test_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
-    is_graph_copy_between_capture_allocations_supported,
 )
 
 
@@ -2104,9 +2102,6 @@ def test_capture_with_bsr_transpose(test, device):
 
 def test_capture_with_padded_bsr_transpose(test, device):
     """Padded BSR transpose replay must preserve row_counts and status pointers."""
-    if not is_graph_copy_between_capture_allocations_supported(device):
-        test.skipTest(GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED)
-
     from warp.sparse import (  # noqa: PLC0415
         BSR_STATUS_ROW_CAPACITY_EXCEEDED,
         bsr_set_from_triplets,
@@ -2162,9 +2157,6 @@ def test_capture_padded_bsr_transpose_rebuilds_offsets(test, device):
     now restores the capacity layout (CPU from the recorded op, CUDA from a
     snapshot copy captured into the graph), so the captured graph rebuilds the
     destination even after every destination buffer is reset."""
-    if not is_graph_copy_between_capture_allocations_supported(device):
-        test.skipTest(GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED)
-
     from warp.sparse import bsr_set_from_triplets, bsr_set_transpose, bsr_zeros  # noqa: PLC0415
 
     A = bsr_zeros(2, 2, block_type=wp.float32, device=device, row_capacity=2)
diff --git a/warp/tests/test_sparse.py b/warp/tests/test_sparse.py
index 21267da97..04dde429c 100644
--- a/warp/tests/test_sparse.py
+++ b/warp/tests/test_sparse.py
@@ -1083,9 +1083,6 @@ def test_padded_bsr_capture_constructs_matrix(test, device):
 def test_padded_bsr_capture_triplets_and_overflow(test, device):
     """Test padded BSR triplet capture, including row-capacity overflow status."""
 
-    if not is_graph_copy_between_capture_allocations_supported(device):
-        test.skipTest(GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED)
-
     rows = wp.array([0, 0, 1], dtype=int, device=device)
     columns = wp.array([0, 2, 1], dtype=int, device=device)
     values = wp.array([1.0, 2.0, 3.0], dtype=float, device=device)
diff --git a/warp/tests/unittest_utils.py b/warp/tests/unittest_utils.py
index 3257971ce..71c73ed99 100644
--- a/warp/tests/unittest_utils.py
+++ b/warp/tests/unittest_utils.py
@@ -199,10 +199,6 @@ GRAPH_HOST_COPY_OF_CAPTURE_ALLOCATION_UNSUPPORTED = (
     "HIP cannot instantiate a graph captured on a device other than 0 that copies between pinned host "
     "memory and memory allocated during the capture"
 )
-GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED = (
-    "HIP cannot instantiate a graph captured on a device other than 0 that copies between two allocations "
-    "made during the capture"
-)
 MULTI_DEVICE_GRAPH_UNSUPPORTED = "HIP cannot instantiate a graph with kernel nodes on more than one device"
 
 
@@ -235,16 +231,6 @@ def is_graph_host_copy_of_capture_allocation_supported(device) -> bool:
     return all(not d.is_hip or d.ordinal == 0 for d in _devices(device))
 
 
-def is_graph_copy_between_capture_allocations_supported(device) -> bool:
-    """Return whether a graph captured on ``device`` may copy between two allocations made during the capture.
-
-    HIP fails to instantiate such a graph (``hipErrorNotSupported``) when it is captured on a device
-    other than device 0; tests that need it skip with
-    :data:`GRAPH_COPY_BETWEEN_CAPTURE_ALLOCATIONS_UNSUPPORTED` there.
-    """
-    return all(not d.is_hip or d.ordinal == 0 for d in _devices(device))
-
-
 def is_multi_device_graph_supported(devices) -> bool:
     """Return whether one graph may hold kernel nodes for all of ``devices``.
 
-- 
2.55.0


From 44a57ae1e59b128ae2bafca92b3b8a7b78739356 Mon Sep 17 00:00:00 2001
From: Jeff Daily <jeff.daily@amd.com>
Date: Wed, 2 Dec 2026 23:22:48 +0000
Subject: [PATCH 2/3] [ROCm] Round CLOSEST texture lookups down on HIP software
 sampling

AMD GPUs without image support (and gfx90a 3D or mipmapped textures, and the Windows mipmapped fallback) sample textures on the device with the same code as the CPU device. With CLOSEST filtering and WRAP addressing that code clamps the rounded texel index instead of wrapping it, so in the first half texel past a seam it returns the last texel. NVIDIA GPUs, and AMD GPUs that sample in hardware, return texel 0 there (floor(frac(u) * size)). A 64-texel WRAP texture sampled at u * 64 = 0.1 gives texel 0 on a V100 and on a W7800, and texel 63 on an MI355X.

When compiled for a HIP device, the three CLOSEST branches of the software sampler now take the texel index from cpu_nearest_texel_index, carried from the upstream fix for these seams (GH-1301): reduce a WRAP or MIRROR coordinate by its period in double precision, scale it to the level, clamp other modes to one texel outside, take the floor, and apply the address mode to the index. The CPU device keeps its current rounding, and CUDA does not compile this code.

A new test samples 1D, 2D and 3D CLOSEST + WRAP textures next to every seam on each GPU device and compares with floor(frac(u) * size).

Authored with Claude.

Test Plan:

```
python -m warp.tests -s autodetect -p 'test_texture.py'
python -m unittest -v warp.tests.cuda.test_texture.TestTexture.test_texture_closest_wrap_seam_cuda_0
```

Signed-off-by: Jeff Daily <jeff.daily@amd.com>
---
 warp/native/texture.h           | 36 +++++++++++++
 warp/tests/cuda/test_texture.py | 90 +++++++++++++++++++++++++++++++++
 2 files changed, 126 insertions(+)

diff --git a/warp/native/texture.h b/warp/native/texture.h
index 6a3454a3b..e268f4947 100644
--- a/warp/native/texture.h
+++ b/warp/native/texture.h
@@ -300,6 +300,27 @@ inline int cpu_apply_address_mode_index(int idx, int size, int address_mode)
     }
 }
 
+#if defined(__HIP_DEVICE_COMPILE__)
+// AMD GPUs that sample in software round a CLOSEST coordinate down to a texel index as CUDA's hardware sampler does,
+// so a WRAP coordinate just past a seam selects texel 0 rather than the last texel. The CPU sampler keeps its own
+// rounding.
+inline int cpu_nearest_texel_index(float coord, int normalized, int base_dim, int level_dim, int address_mode)
+{
+    double reduced = double(coord);
+    if (address_mode == WP_TEXTURE_ADDRESS_WRAP || address_mode == WP_TEXTURE_ADDRESS_MIRROR) {
+        const double period
+            = (normalized ? 1.0 : double(base_dim)) * (address_mode == WP_TEXTURE_ADDRESS_MIRROR ? 2.0 : 1.0);
+        // Keep negative remainders: adding the period can round them up to its
+        // endpoint. Integer addressing below handles either sign directly.
+        reduced = fmod(reduced, period);
+    }
+    double texel = normalized ? reduced * double(level_dim) : reduced * double(level_dim) / double(base_dim);
+    if (address_mode != WP_TEXTURE_ADDRESS_WRAP && address_mode != WP_TEXTURE_ADDRESS_MIRROR)
+        texel = max(-1.0, min(texel, double(level_dim)));
+    return cpu_apply_address_mode_index(int(floor(texel)), level_dim, address_mode);
+}
+#endif
+
 // Check if index is within bounds (for border mode)
 inline bool cpu_in_bounds_1d(int x, int w) { return x >= 0 && x < w; }
 
@@ -432,12 +453,16 @@ inline float cpu_sample_1d_channel_at_level(const Texture* tex, int level, float
     float tx = cpu_apply_address_mode_1d(coord_u, w, tex->address_mode_u);
 
     if (tex->filter_mode == WP_TEXTURE_FILTER_CLOSEST) {
+#if defined(__HIP_DEVICE_COMPILE__)
+        const int x = cpu_nearest_texel_index(u, tex->use_normalized_coords, tex->width, w, tex->address_mode_u);
+#else
         // Nearest neighbor
         int x = (int)floor(tx + 0.5f);
 
         if (tex->address_mode_u != WP_TEXTURE_ADDRESS_BORDER) {
             x = cpu_clamp_index(x, w);
         }
+#endif
 
         return cpu_fetch_texel_1d(tex, level, x, channel);
     } else {
@@ -471,6 +496,10 @@ inline float cpu_sample_2d_channel_at_level(const Texture* tex, int level, float
     float ty = cpu_apply_address_mode_1d(coord_v, h, tex->address_mode_v);
 
     if (tex->filter_mode == WP_TEXTURE_FILTER_CLOSEST) {
+#if defined(__HIP_DEVICE_COMPILE__)
+        const int x = cpu_nearest_texel_index(u, tex->use_normalized_coords, tex->width, w, tex->address_mode_u);
+        const int y = cpu_nearest_texel_index(v, tex->use_normalized_coords, tex->height, h, tex->address_mode_v);
+#else
         int x = (int)floor(tx + 0.5f);
         int y = (int)floor(ty + 0.5f);
 
@@ -480,6 +509,7 @@ inline float cpu_sample_2d_channel_at_level(const Texture* tex, int level, float
         if (tex->address_mode_v != WP_TEXTURE_ADDRESS_BORDER) {
             y = cpu_clamp_index(y, h);
         }
+#endif
 
         return cpu_fetch_texel_2d(tex, level, x, y, channel);
     } else {
@@ -523,6 +553,11 @@ inline float cpu_sample_3d_channel_at_level(const Texture* tex, int level, float
     float tz = cpu_apply_address_mode_1d(coord_w, d, tex->address_mode_w);
 
     if (tex->filter_mode == WP_TEXTURE_FILTER_CLOSEST) {
+#if defined(__HIP_DEVICE_COMPILE__)
+        const int x = cpu_nearest_texel_index(u, tex->use_normalized_coords, tex->width, w, tex->address_mode_u);
+        const int y = cpu_nearest_texel_index(v, tex->use_normalized_coords, tex->height, h, tex->address_mode_v);
+        const int z = cpu_nearest_texel_index(w_coord, tex->use_normalized_coords, tex->depth, d, tex->address_mode_w);
+#else
         int x = (int)floor(tx + 0.5f);
         int y = (int)floor(ty + 0.5f);
         int z = (int)floor(tz + 0.5f);
@@ -536,6 +571,7 @@ inline float cpu_sample_3d_channel_at_level(const Texture* tex, int level, float
         if (tex->address_mode_w != WP_TEXTURE_ADDRESS_BORDER) {
             z = cpu_clamp_index(z, d);
         }
+#endif
 
         return cpu_fetch_texel_3d(tex, level, x, y, z, channel);
     } else {
diff --git a/warp/tests/cuda/test_texture.py b/warp/tests/cuda/test_texture.py
index b828dc53e..709ef9fad 100644
--- a/warp/tests/cuda/test_texture.py
+++ b/warp/tests/cuda/test_texture.py
@@ -2022,6 +2022,94 @@ def test_texture3d_address_mode_tuple(test, device):
     test.assertEqual(tex.address_mode_w, wp.TextureAddressMode.MIRROR)
 
 
+@wp.kernel
+def sample_texture1d_at_u(
+    tex: wp.Texture1D,
+    us: wp.array[float],
+    output: wp.array[float],
+):
+    """Sample a 1D texture at specified U coordinates."""
+    tid = wp.tid()
+    output[tid] = wp.texture_sample(tex, us[tid], dtype=float)
+
+
+def wrap_seam_coords(size: int) -> np.ndarray:
+    """Normalized coordinates a tenth of a texel or more from the texel boundaries next to each WRAP seam."""
+    texels = [k + f for k in (-2, -1, 0, 1, size - 1, size, size + 1) for f in (0.1, 0.4, 0.6, 0.9)]
+    return (np.array(texels, dtype=np.float64) / size).astype(np.float32)
+
+
+def wrap_closest_texel(coords: np.ndarray, size: int) -> np.ndarray:
+    """Texel index that GPU texture hardware selects with CLOSEST filtering and WRAP addressing."""
+    u = coords.astype(np.float64)
+    return np.floor((u - np.floor(u)) * size).astype(np.int64)
+
+
+def test_texture_closest_wrap_seam(test, device):
+    """Test that CLOSEST filtering with WRAP addressing selects texel floor(frac(u) * size) next to the seams.
+
+    In the first half texel past a seam the selected texel is texel 0, not the last texel.
+    """
+    width, height, depth = 64, 8, 4
+    us, vs, ws = wrap_seam_coords(width), wrap_seam_coords(height), wrap_seam_coords(depth)
+
+    # 1D: each texel holds its index
+    tex1d = wp.Texture1D(
+        np.arange(width, dtype=np.float32),
+        filter_mode=wp.TextureFilterMode.CLOSEST,
+        address_mode=wp.TextureAddressMode.WRAP,
+        device=device,
+    )
+    output = wp.zeros(len(us), dtype=float, device=device)
+    wp.launch(
+        sample_texture1d_at_u,
+        dim=len(us),
+        inputs=[tex1d, wp.array(us, dtype=float, device=device), output],
+        device=device,
+    )
+    np.testing.assert_array_equal(output.numpy(), wrap_closest_texel(us, width))
+
+    # 2D: each texel holds x + width * y
+    tex2d = wp.Texture2D(
+        np.arange(width * height, dtype=np.float32).reshape((height, width)),
+        filter_mode=wp.TextureFilterMode.CLOSEST,
+        address_mode=wp.TextureAddressMode.WRAP,
+        device=device,
+    )
+    grid_u, grid_v = np.meshgrid(us, vs, indexing="ij")
+    uvs = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1)
+    output = wp.zeros(len(uvs), dtype=float, device=device)
+    wp.launch(
+        sample_texture2d_at_uv,
+        dim=len(uvs),
+        inputs=[tex2d, wp.array(uvs, dtype=wp.vec2f, device=device), output],
+        device=device,
+    )
+    expected = wrap_closest_texel(uvs[:, 0], width) + width * wrap_closest_texel(uvs[:, 1], height)
+    np.testing.assert_array_equal(output.numpy(), expected)
+
+    # 3D: each texel holds x + width * (y + height * z)
+    tex3d = wp.Texture3D(
+        np.arange(width * height * depth, dtype=np.float32).reshape((depth, height, width)),
+        filter_mode=wp.TextureFilterMode.CLOSEST,
+        address_mode=wp.TextureAddressMode.WRAP,
+        device=device,
+    )
+    grid_u, grid_v, grid_w = np.meshgrid(us, vs, ws, indexing="ij")
+    uvws = np.stack([grid_u.ravel(), grid_v.ravel(), grid_w.ravel()], axis=1)
+    output = wp.zeros(len(uvws), dtype=float, device=device)
+    wp.launch(
+        sample_texture3d_at_uvw,
+        dim=len(uvws),
+        inputs=[tex3d, wp.array(uvws, dtype=wp.vec3f, device=device), output],
+        device=device,
+    )
+    expected = wrap_closest_texel(uvws[:, 0], width) + width * (
+        wrap_closest_texel(uvws[:, 1], height) + height * wrap_closest_texel(uvws[:, 2], depth)
+    )
+    np.testing.assert_array_equal(output.numpy(), expected)
+
+
 def test_texture2d_wrap_linear_edge(test, device):
     """Test WRAP mode with LINEAR filtering at texture edge.
 
@@ -3217,6 +3305,8 @@ add_function_test(
     TestTexture, "test_texture3d_address_mode_tuple", test_texture3d_address_mode_tuple, devices=all_devices
 )
 add_function_test(TestTexture, "test_texture2d_wrap_linear_edge", test_texture2d_wrap_linear_edge, devices=all_devices)
+# GPU texture hardware rounds CLOSEST coordinates down, which the CPU sampler does not do next to WRAP seams
+add_function_test(TestTexture, "test_texture_closest_wrap_seam", test_texture_closest_wrap_seam, devices=cuda_devices)
 add_function_test(
     TestTexture, "test_texture2d_mirror_linear_edge", test_texture2d_mirror_linear_edge, devices=all_devices
 )
-- 
2.55.0


From a2b04cd6836bd8aee8be5c2a4ad7eee593c62b46 Mon Sep 17 00:00:00 2001
From: Jeff Daily <jeff.daily@amd.com>
Date: Wed, 2 Dec 2026 23:14:58 +0000
Subject: [PATCH 3/3] [ROCm] Refuse a captured pageable host copy staged on
 another device

wp.copy between a non-contiguous array on one GPU and pageable host memory, captured on a stream of another GPU, stages the GPU side in a temporary array allocated during the capture. HIP backs every allocation made during a capture with memory of the capturing stream's device, whatever device the allocation is for, so the staging array does not live on its device. On two AMD GPUs without peer access, launching such a graph crashes the process inside hipGraphLaunch (ten test_async cases).

On HIP, wp.copy now raises a RuntimeError for exactly that pattern before allocating: during a capture, a non-contiguous GPU array on a device other than the capturing stream's, copied to or from pageable host memory. Pinned host memory is still allowed, and so is everything on CUDA and the CPU. test_async expects the error for those cases on HIP and is unchanged on CUDA.

Authored with Claude.

Test Plan:

With two GPUs and with one:

```
python -m warp.tests -s autodetect -p 'test_async.py'
python -m warp.tests -s autodetect -p 'test_copy.py'
python -m warp.tests -s autodetect -p 'test_streams.py'
```

Signed-off-by: Jeff Daily <jeff.daily@amd.com>
---
 warp/_src/context.py          | 18 ++++++++++++++++++
 warp/tests/cuda/test_async.py | 12 ++++++++++++
 2 files changed, 30 insertions(+)

diff --git a/warp/_src/context.py b/warp/_src/context.py
index b31518d09..c590ddfca 100644
--- a/warp/_src/context.py
+++ b/warp/_src/context.py
@@ -12812,6 +12812,24 @@ def copy(
     # are not contiguous, we must use temporary staging buffers for the transfer.
     # TODO: We can skip the staging if device access is enabled.
     if src.device != dest.device:
+        # HIP backs an allocation made during a capture with memory of the capturing stream's device, so a staging
+        # buffer for another device would not be on that device, and launching a graph that copies between it and
+        # pageable host memory crashes.
+        if runtime.is_hip and stream.is_capturing:
+            for staged, other in ((src, dest), (dest, src)):
+                if (
+                    not staged.is_contiguous
+                    and staged.device.is_cuda
+                    and staged.device != stream.device
+                    and other.device.is_cpu
+                    and not getattr(other, "pinned", False)
+                ):
+                    raise RuntimeError(
+                        f"Failed to allocate a staging buffer on {staged.device} during graph capture on "
+                        f"{stream.device}: HIP cannot copy between pageable host memory and an allocation "
+                        "made for another device during the capture"
+                    )
+
         # If the source is not contiguous, make a contiguous copy on the source device.
         if not src.is_contiguous:
             # FIXME: We can't use a temporary CPU allocation during graph capture,
diff --git a/warp/tests/cuda/test_async.py b/warp/tests/cuda/test_async.py
index 196424ae3..e35f4d021 100644
--- a/warp/tests/cuda/test_async.py
+++ b/warp/tests/cuda/test_async.py
@@ -392,6 +392,18 @@ def copy_template(test, src_ctor, dst_ctor, src_device, dst_device, n, params: C
                         # can't allocate CPU staging buffer during capture
                         expected_error_type, expected_error_regex = RuntimeError, r"^Failed to allocate"
 
+            # HIP cannot stage a copy with pageable host memory on a device other than the capturing stream's
+            if expected_error_type is None and stream.device.is_hip:
+                for staged, other in ((src, dst), (dst, src)):
+                    if (
+                        not staged.is_contiguous
+                        and staged.device.is_cuda
+                        and staged.device != stream.device
+                        and other.device.is_cpu
+                        and not getattr(other, "pinned", False)
+                    ):
+                        expected_error_type, expected_error_regex = RuntimeError, r"^Failed to allocate"
+
             # p2p copies and mempool access
             if expected_error_type is None and src_device.is_cuda and dst_device.is_cuda:
                 # If the source is a contiguous mempool allocation or a non-contiguous array
-- 
2.55.0

````
