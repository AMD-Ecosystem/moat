# warp-1.15: caching allocator prototype, two HIP backends (study patch)

Companion to "Prototype: caching allocator backends on HIP" in `notes.md` (2026-12-01, linux-gfx942 MI300X). Study code, not a fork commit. One file, `warp/native/warp.cu`, 414 added lines and 1 removed, all under `#if WP_ENABLE_HIP`. Made against `release/1.15.0.amd0` at `d6123863`; `git apply --check` also passes at `b2bb767c` (that head adds only a test timeout in `warp/tests/test_examples.py`).

The backend is chosen at process start by environment variables that exist only for this study:

- `WARP_HIP_ALLOC_CACHE=async` (the default when unset): backend A, the design from the "Design study: caching allocator on HIP" section, with one change: the default threshold is now the device's total memory (jeff's ruling), where the study used `UINT64_MAX`.
- `WARP_HIP_ALLOC_CACHE=malloc`: backend B. Cache misses come from `hipMalloc` and releases use `hipFree`. On out-of-memory it releases the cache and retries once. Releases, and the retry, wait until no capture is active.
- `WARP_HIP_ALLOC_CACHE=0` (or `off`): today's path, uncached.
- `WARP_HIP_ALLOC_CACHE_CAPTURE_MISS=relaxed|pool|plain` (B only; default `relaxed`): how B serves a cache miss while any Warp capture is active. `relaxed` calls `hipMalloc` with the thread's capture mode exchanged to relaxed; `pool` calls `hipMallocAsync`; `plain` calls `hipMalloc` unchanged (a negative control). Only `relaxed` works on gfx942 (see notes.md).
- `WARP_HIP_ALLOC_CACHE_VERBOSE=1`: print one line to stderr for each out-of-memory release or retry.

## Apply, build, run (any Linux ROCm host)

```bash
git clone --branch release/1.15.0.amd0 https://github.com/AMD-Ecosystem/warp warp-src
cd warp-src && git checkout d6123863   # or later
# save the diff block below as proto.diff, then:
git apply proto.diff
python build_lib.py --rocm-path "$(python -m rocm_sdk path --root)" --hip-arch <gfx> -j <physical cores> --no-rocm-rpath
```

Run from a directory outside the tree, with `PYTHONPATH=<warp-src>`, its own `WARP_CACHE_PATH` per concurrent stream of runs (`python -m warp.tests` clears the kernel cache when it starts, which breaks any other process that shares the cache), `ulimit -c 0` and `timeout`:

```bash
WARP_HIP_ALLOC_CACHE=malloc python -m warp.tests -s autodetect -p test_graph.py
WARP_HIP_ALLOC_CACHE=malloc WARP_HIP_ALLOC_CACHE_VERBOSE=1 python oomcheck2.py fit    # and: fail
WARP_HIP_ALLOC_CACHE=malloc WARP_HIP_ALLOC_CACHE_CAPTURE_MISS=relaxed python test_alloc_cache_rule2.py
HIP_VISIBLE_DEVICES=<two GPUs> WARP_HIP_ALLOC_CACHE=malloc python peercheck.py
python -B probe_step.py microduck_velstand.mjb 4096 --steps 60 --maxmatch 1024   # warp-1.14 notes recipe
```

`oomcheck2.py` sizes everything from the device's total memory (half, a quarter, two thirds). On a 32 GiB card that is 16, 8 and 21 GiB. The rule-2 test's out-of-memory case holds half the device cached and requests 60%. On an APU, or below 16 GiB, do not run either of them (laptop rule).

## Patch

```diff
diff --git a/warp/native/warp.cu b/warp/native/warp.cu
index 0dc6ffa2..23b619f6 100644
--- a/warp/native/warp.cu
+++ b/warp/native/warp.cu
@@ -656,6 +656,10 @@ static bool capturable_tmp_alloc(void* context, const void* data, size_t size, v
     return true;
 }
 
+#if WP_ENABLE_HIP
+static bool alloc_cache_put(void* context, void* ptr);
+#endif
+
 static void deferred_free(void* ptr, void* context, bool is_async)
 {
     FreeInfo free_info;
@@ -679,6 +683,13 @@ static int free_deferred_allocs(void* context = NULL)
             ContextGuard guard(free_info.context);
 
             if (free_info.is_async) {
+#if WP_ENABLE_HIP
+                if (alloc_cache_put(free_info.context, free_info.ptr)) {
+                    ++num_freed_allocs;
+                    it = g_deferred_free_list.erase(it);
+                    continue;
+                }
+#endif
                 // this could be a regular stream-ordered allocation or a graph allocation
                 cudaError_t res = cudaFreeAsync(free_info.ptr, NULL);
                 if (res != cudaSuccess) {
@@ -846,6 +857,357 @@ contains_any(HaystackIter haystack_begin, HaystackIter haystack_end, NeedleIter
 }
 
 
+#if WP_ENABLE_HIP
+// Caching layer for HIP devices (study prototype: two backends, chosen by WARP_HIP_ALLOC_CACHE=async|malloc|0).
+//
+// HIP's default memory pool returns freed memory to the driver at the next synchronization regardless of
+// hipMemPoolAttrReleaseThreshold, so code that allocates and frees large temporaries every step pays for the
+// driver release each step. This layer keeps freed blocks and reuses them. A block freed on stream S is reused
+// only by later allocations on S (stream order makes this safe); blocks are never handed out while the
+// allocating stream is capturing, so graph allocations keep their own memory nodes. Cached memory is released
+// at context synchronization beyond the release threshold and when its stream is unregistered.
+//
+// async: misses come from hipMallocAsync. A failed hipMallocAsync leaves part of the request mapped in the pool,
+// so the cache is released before an allocation that would not fit, and a failure is not retried.
+// malloc: misses come from hipMalloc and releases use hipFree; on out-of-memory the cache is released and the
+// allocation retried once. hipMalloc while a capture is active elsewhere is legal only in relaxed capture mode,
+// and hipFree synchronizes, so releases (and the retry) wait until no capture is active.
+enum AllocCacheBackend { ALLOC_CACHE_OFF = 0, ALLOC_CACHE_ASYNC = 1, ALLOC_CACHE_MALLOC = 2 };
+
+// how the malloc backend serves a miss while a capture is active (study switch WARP_HIP_ALLOC_CACHE_CAPTURE_MISS)
+enum AllocCacheCaptureMiss { CAPTURE_MISS_RELAXED = 0, CAPTURE_MISS_POOL = 1, CAPTURE_MISS_PLAIN = 2 };
+
+struct AllocCacheBlock {
+    size_t size = 0;
+    CUstream stream = NULL;
+    bool from_pool = true;  // hipMallocAsync, else hipMalloc
+};
+
+struct AllocCache {
+    std::multimap<std::pair<CUstream, size_t>, void*> free_blocks;  // (stream, size) -> ptr; NULL stream: orphaned
+    std::unordered_map<void*, AllocCacheBlock> blocks;  // every pointer the cache owns, live or free
+    uint64_t cached_bytes = 0;  // bytes in free_blocks
+    uint64_t cached_pool_bytes = 0;  // of which from the pool
+    uint64_t live_bytes = 0;  // bytes handed out and not freed
+    uint64_t live_malloc_bytes = 0;  // of which from hipMalloc
+    uint64_t live_high = 0;
+    uint64_t threshold = 0;  // bytes (live + cached) to keep at synchronization
+};
+
+// never destroyed: Python may free arrays after static destructors run at exit
+static std::unordered_map<int, AllocCache>& g_alloc_caches = *new std::unordered_map<int, AllocCache>;  // by ordinal
+static std::recursive_mutex& g_alloc_cache_mutex = *new std::recursive_mutex;
+
+static int alloc_cache_backend()
+{
+    static int backend = -1;
+    if (backend < 0) {
+        const char* env = getenv("WARP_HIP_ALLOC_CACHE");
+        if (env && (!strcmp(env, "0") || !strcmp(env, "off")))
+            backend = ALLOC_CACHE_OFF;
+        else if (env && !strcmp(env, "malloc"))
+            backend = ALLOC_CACHE_MALLOC;
+        else
+            backend = ALLOC_CACHE_ASYNC;
+    }
+    return backend;
+}
+
+static int alloc_cache_capture_miss()
+{
+    static int mode = -1;
+    if (mode < 0) {
+        const char* env = getenv("WARP_HIP_ALLOC_CACHE_CAPTURE_MISS");
+        if (env && !strcmp(env, "pool"))
+            mode = CAPTURE_MISS_POOL;
+        else if (env && !strcmp(env, "plain"))
+            mode = CAPTURE_MISS_PLAIN;
+        else
+            mode = CAPTURE_MISS_RELAXED;
+    }
+    return mode;
+}
+
+static bool alloc_cache_verbose()
+{
+    static int verbose = -1;
+    if (verbose < 0) {
+        const char* env = getenv("WARP_HIP_ALLOC_CACHE_VERBOSE");
+        verbose = env && env[0] == '1';
+    }
+    return verbose != 0;
+}
+
+// the device's cache, created with the default threshold (device total memory)
+static AllocCache& alloc_cache_get(int ordinal)
+{
+    auto it = g_alloc_caches.find(ordinal);
+    if (it != g_alloc_caches.end())
+        return it->second;
+    AllocCache& cache = g_alloc_caches[ordinal];
+    size_t total = 0;
+    cache.threshold = hipDeviceTotalMem(&total, ordinal) == hipSuccess ? total : UINT64_MAX;
+    return cache;
+}
+
+static inline size_t alloc_cache_round(size_t s)
+{
+    const size_t small = 512, large = size_t(2) << 20;
+    if (s < (size_t(1) << 20))
+        return s < small ? small : (s + small - 1) / small * small;
+    return (s + large - 1) / large * large;
+}
+
+// make `stream` wait for the device's other streams known to Warp (the ordering a free on the legacy null
+// stream gives, since Warp's streams are blocking)
+static void order_after_device_streams(CUstream stream)
+{
+    hipDevice_t device;
+    if (hipStreamGetDevice(stream, &device) != hipSuccess)
+        return;
+    for (const auto& kv : g_streams) {
+        hipDevice_t other_device;
+        if (kv.first != stream && hipStreamGetDevice(kv.first, &other_device) == hipSuccess && other_device == device) {
+            check_cu(cuEventRecord_f(kv.second.cached_event, kv.first));
+            check_cu(cuStreamWaitEvent_f(stream, kv.second.cached_event, CU_EVENT_WAIT_DEFAULT));
+        }
+    }
+}
+
+static uint64_t alloc_cache_bytes(int ordinal)
+{
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    return alloc_cache_get(ordinal).cached_bytes;
+}
+
+static void alloc_cache_mark_live(AllocCache& cache, const AllocCacheBlock& block)
+{
+    cache.live_bytes += block.size;
+    if (!block.from_pool)
+        cache.live_malloc_bytes += block.size;
+    cache.live_high = std::max(cache.live_high, cache.live_bytes);
+}
+
+static void* alloc_cache_take(int ordinal, CUstream stream, size_t size)
+{
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    AllocCache& cache = alloc_cache_get(ordinal);
+    auto it = cache.free_blocks.lower_bound(std::make_pair(stream, size));
+    if (it == cache.free_blocks.end() || it->first.first != stream || it->first.second > size + size / 8)
+        return NULL;
+    void* ptr = it->second;
+    const AllocCacheBlock& block = cache.blocks[ptr];
+    cache.cached_bytes -= block.size;
+    if (block.from_pool)
+        cache.cached_pool_bytes -= block.size;
+    alloc_cache_mark_live(cache, block);
+    cache.free_blocks.erase(it);
+    return ptr;
+}
+
+static void alloc_cache_add_live(int ordinal, void* ptr, size_t size, CUstream stream, bool from_pool)
+{
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    AllocCache& cache = alloc_cache_get(ordinal);
+    AllocCacheBlock& block = cache.blocks[ptr];
+    block = { size, stream, from_pool };
+    alloc_cache_mark_live(cache, block);
+}
+
+// return a freed pointer to the cache (no capture is active); false if the cache does not own it
+static bool alloc_cache_put(void* context, void* ptr)
+{
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    int ordinal = wp_cuda_context_get_device_ordinal(context);
+    auto cache_iter = g_alloc_caches.find(ordinal);
+    if (cache_iter == g_alloc_caches.end())
+        return false;
+    AllocCache& cache = cache_iter->second;
+    auto block_iter = cache.blocks.find(ptr);
+    if (block_iter == cache.blocks.end())
+        return false;
+    AllocCacheBlock& block = block_iter->second;
+    ContextInfo* context_info = get_context_info(context);
+    CUstream stream = context_info ? context_info->stream : NULL;
+    cache.live_bytes -= block.size;
+    if (!block.from_pool)
+        cache.live_malloc_bytes -= block.size;
+    if (!stream) {
+        // no stream to order the reuse on: give the block back
+        if (block.from_pool)
+            check_cuda(cudaFreeAsync(ptr, NULL));
+        else
+            check_cuda(cudaFree(ptr));
+        cache.blocks.erase(block_iter);
+        return true;
+    }
+    order_after_device_streams(stream);
+    block.stream = stream;
+    cache.cached_bytes += block.size;
+    if (block.from_pool)
+        cache.cached_pool_bytes += block.size;
+    cache.free_blocks.emplace(std::make_pair(stream, block.size), ptr);
+    return true;
+}
+
+// whether cached blocks may be given back now: hipFree synchronizes, which a capture forbids
+static bool alloc_cache_can_release() { return alloc_cache_backend() != ALLOC_CACHE_MALLOC || g_captures.empty(); }
+
+// free cached blocks, largest first, until live + cached <= keep_bytes (or all of those on `only_stream`, or
+// all orphaned ones with `orphans`)
+static uint64_t
+alloc_cache_release(int ordinal, uint64_t keep_bytes, CUstream only_stream = NULL, bool orphans = false)
+{
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    auto cache_iter = g_alloc_caches.find(ordinal);
+    if (cache_iter == g_alloc_caches.end() || !alloc_cache_can_release())
+        return 0;
+    AllocCache& cache = cache_iter->second;
+    bool selective = only_stream || orphans;
+    std::vector<std::multimap<std::pair<CUstream, size_t>, void*>::iterator> order;
+    for (auto it = cache.free_blocks.begin(); it != cache.free_blocks.end(); ++it)
+        if (!selective || it->first.first == only_stream)
+            order.push_back(it);
+    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a->first.second > b->first.second; });
+    uint64_t released = 0;
+    bool synchronized = false;
+    for (auto it : order) {
+        if (!selective && cache.live_bytes + cache.cached_bytes <= keep_bytes)
+            break;
+        void* ptr = it->second;
+        const AllocCacheBlock& block = cache.blocks[ptr];
+        if (block.from_pool) {
+            check_cuda(cudaFreeAsync(ptr, it->first.first));
+            cache.cached_pool_bytes -= block.size;
+        } else {
+            if (!synchronized) {
+                // the block may still be in use by queued work on its stream
+                check_cu(cuCtxSynchronize_f());
+                synchronized = true;
+            }
+            check_cuda(cudaFree(ptr));
+        }
+        cache.cached_bytes -= block.size;
+        released += block.size;
+        cache.blocks.erase(ptr);
+        cache.free_blocks.erase(it);
+    }
+    return released;
+}
+
+// release the cache down to keep_bytes and hand pool memory back to the driver now rather than at the next
+// synchronization (the pool keeps freed memory until it is trimmed)
+static uint64_t alloc_cache_release_and_trim(int ordinal, uint64_t keep_bytes)
+{
+    uint64_t released = alloc_cache_release(ordinal, 0, NULL, true);
+    released += alloc_cache_release(ordinal, keep_bytes);
+    if (released > 0) {
+        check_cu(cuCtxSynchronize_f());
+        cudaMemPool_t pool;
+        if (check_cuda(cudaDeviceGetDefaultMemPool(&pool, ordinal)))
+            check_cuda(hipMemPoolTrimTo(pool, size_t(std::min<uint64_t>(keep_bytes, SIZE_MAX))));
+    }
+    return released;
+}
+
+static void alloc_cache_trim_all(void* context)
+{
+    if (alloc_cache_backend() == ALLOC_CACHE_OFF || !alloc_cache_can_release())
+        return;
+    int ordinal = wp_cuda_context_get_device_ordinal(context);
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    auto cache_iter = g_alloc_caches.find(ordinal);
+    if (cache_iter != g_alloc_caches.end())
+        alloc_cache_release_and_trim(ordinal, cache_iter->second.threshold);
+}
+
+// a stream is going away: release its blocks, or orphan them until a release is allowed
+static void alloc_cache_stream_unregister(void* context, CUstream stream)
+{
+    if (alloc_cache_backend() == ALLOC_CACHE_OFF)
+        return;
+    ContextGuard guard(context);
+    int ordinal = wp_cuda_context_get_device_ordinal(context);
+    std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+    auto cache_iter = g_alloc_caches.find(ordinal);
+    if (cache_iter == g_alloc_caches.end())
+        return;
+    AllocCache& cache = cache_iter->second;
+    if (alloc_cache_can_release()) {
+        alloc_cache_release(ordinal, 0, stream);
+    } else {
+        for (auto it = cache.free_blocks.lower_bound(std::make_pair(stream, size_t(0)));
+             it != cache.free_blocks.end() && it->first.first == stream;) {
+            cache.blocks[it->second].stream = NULL;
+            cache.free_blocks.emplace(std::make_pair(CUstream(NULL), it->first.second), it->second);
+            it = cache.free_blocks.erase(it);
+        }
+    }
+}
+
+static hipError_t alloc_cache_hip_malloc(void** ptr, size_t size, bool capture_active)
+{
+    if (!capture_active || alloc_cache_capture_miss() == CAPTURE_MISS_PLAIN)
+        return hipMalloc(ptr, size);
+    // hipMalloc while any capture is active is legal only in relaxed mode (as for cudaMalloc on CUDA)
+    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
+    check_cuda(hipThreadExchangeStreamCaptureMode(&mode));
+    hipError_t res = hipMalloc(ptr, size);
+    check_cuda(hipThreadExchangeStreamCaptureMode(&mode));
+    return res;
+}
+
+// malloc backend: a cache miss outside the allocating stream's capture
+static void* alloc_cache_malloc(int ordinal, CUstream stream, size_t size)
+{
+    void* ptr = NULL;
+    bool capture_active = !g_captures.empty();
+    if (capture_active && alloc_cache_capture_miss() == CAPTURE_MISS_POOL) {
+        if (check_cuda(cudaMallocAsync(&ptr, size, stream)) && ptr)
+            alloc_cache_add_live(ordinal, ptr, size, stream, true);
+        return ptr;
+    }
+    hipError_t res = alloc_cache_hip_malloc(&ptr, size, capture_active);
+    if (res == hipErrorOutOfMemory && !capture_active && alloc_cache_bytes(ordinal) > 0) {
+        (void)hipGetLastError();
+        uint64_t released = alloc_cache_release_and_trim(ordinal, 0);
+        ptr = NULL;
+        res = hipMalloc(&ptr, size);
+        if (alloc_cache_verbose())
+            fprintf(
+                stderr, "Warp alloc cache: hipMalloc(%zu) out of memory, released %llu bytes, retry: %s\n", size,
+                (unsigned long long)released, hipGetErrorName(res)
+            );
+    }
+    if (!check_cuda(res))
+        return NULL;
+    alloc_cache_add_live(ordinal, ptr, size, stream, false);
+    return ptr;
+}
+
+// async backend: a cache miss outside the allocating stream's capture
+static void* alloc_cache_malloc_async(int ordinal, CUstream stream, size_t size)
+{
+    // A failed hipMallocAsync leaves part of the request mapped in the pool for good, so drop the cache
+    // before an allocation that would not fit instead of retrying after the failure.
+    if (g_captures.empty() && alloc_cache_bytes(ordinal) > 0) {
+        size_t free_bytes = 0, total_bytes = 0;
+        if (check_cuda(hipMemGetInfo(&free_bytes, &total_bytes)) && size + (size_t(1) << 30) > free_bytes) {
+            uint64_t released = alloc_cache_release_and_trim(ordinal, 0);
+            if (alloc_cache_verbose())
+                fprintf(
+                    stderr, "Warp alloc cache: hipMallocAsync(%zu) would not fit in %zu free, released %llu bytes\n",
+                    size, free_bytes, (unsigned long long)released
+                );
+        }
+    }
+    void* ptr = NULL;
+    if (check_cuda(cudaMallocAsync(&ptr, size, stream)) && ptr)
+        alloc_cache_add_live(ordinal, ptr, size, stream, true);
+    return ptr;
+}
+#endif
+
 void* wp_alloc_pinned(size_t s, const char* tag)
 {
     void* ptr = NULL;
@@ -924,6 +1286,20 @@ void* wp_alloc_device_async(void* context, size_t s, const char* tag)
     CUstream stream = context_info->stream;
 
     void* ptr = NULL;
+#if WP_ENABLE_HIP
+    int backend = alloc_cache_backend();
+    if (backend != ALLOC_CACHE_OFF && stream && !wp_cuda_stream_is_capturing(stream)) {
+        int ordinal = wp_cuda_context_get_device_ordinal(context);
+        s = alloc_cache_round(s);
+        ptr = alloc_cache_take(ordinal, stream, s);
+        if (!ptr)
+            ptr = backend == ALLOC_CACHE_MALLOC ? alloc_cache_malloc(ordinal, stream, s)
+                                                : alloc_cache_malloc_async(ordinal, stream, s);
+        if (g_alloc_tracker.enabled && ptr)
+            g_alloc_tracker.record_alloc(ptr, s, ALLOC_KIND_DEVICE, ordinal, tag);
+        return ptr;
+    }
+#endif
     check_cuda(cudaMallocAsync(&ptr, s, stream));
 
     if (ptr) {
@@ -1047,7 +1423,8 @@ void wp_free_device_async(void* context, void* ptr, void** dbg_node_ret)
             // should safely complete.
 #if defined(__HIP_PLATFORM_AMD__)
             // On HIP a free on the null stream keeps the host waiting for queued device work.
-            free_async_after_device_streams(context, ptr);
+            if (!alloc_cache_put(context, ptr))
+                free_async_after_device_streams(context, ptr);
 #else
             check_cuda(cudaFreeAsync(ptr, NULL));
 #endif
@@ -2876,6 +3253,12 @@ int wp_cuda_device_set_mempool_release_threshold(int ordinal, uint64_t threshold
         fprintf(stderr, "Warp error: Failed to set memory pool attribute on device %d\n", ordinal);
         return 0;
     }
+#if WP_ENABLE_HIP
+    if (alloc_cache_backend() != ALLOC_CACHE_OFF) {
+        std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+        alloc_cache_get(ordinal).threshold = threshold;
+    }
+#endif
 
     return 1;  // success
 }
@@ -2896,6 +3279,12 @@ uint64_t wp_cuda_device_get_mempool_release_threshold(int ordinal)
         return 0;
     }
 
+#if WP_ENABLE_HIP
+    if (alloc_cache_backend() != ALLOC_CACHE_OFF) {
+        std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+        return alloc_cache_get(ordinal).threshold;
+    }
+#endif
     uint64_t threshold = 0;
     if (!check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold))) {
         fprintf(stderr, "Warp error: Failed to get memory pool release threshold on device %d\n", ordinal);
@@ -2929,6 +3318,15 @@ uint64_t wp_cuda_device_get_mempool_used_mem_current(int ordinal)
         );
         return 0;
     }
+#if WP_ENABLE_HIP
+    if (alloc_cache_backend() != ALLOC_CACHE_OFF) {
+        // cached pool blocks are not in use; hipMalloc blocks are, though the pool does not see them
+        std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+        const AllocCache& cache = alloc_cache_get(ordinal);
+        mem_used = (mem_used > cache.cached_pool_bytes ? mem_used - cache.cached_pool_bytes : 0)
+            + cache.live_malloc_bytes;
+    }
+#endif
 
     return mem_used;
 }
@@ -2957,6 +3355,13 @@ uint64_t wp_cuda_device_get_mempool_used_mem_high(int ordinal)
         );
         return 0;
     }
+#if WP_ENABLE_HIP
+    if (alloc_cache_backend() == ALLOC_CACHE_MALLOC) {
+        // the pool does not see hipMalloc blocks
+        std::lock_guard<std::recursive_mutex> lock(g_alloc_cache_mutex);
+        mem_high_water_mark = std::max(mem_high_water_mark, alloc_cache_get(ordinal).live_high);
+    }
+#endif
 
     return mem_high_water_mark;
 }
@@ -3090,6 +3495,10 @@ void wp_cuda_context_synchronize(void* context)
         check_cu(cuCtxSynchronize_f());
     }
 
+#if WP_ENABLE_HIP
+    alloc_cache_trim_all(context);
+#endif
+
     // check_cuda(cudaDeviceGraphMemTrim(wp_cuda_context_get_device_ordinal(context)));
 }
 
@@ -3486,6 +3895,10 @@ void wp_cuda_stream_unregister(void* context, void* stream)
 
     CUstream cuda_stream = static_cast<CUstream>(stream);
 
+#if WP_ENABLE_HIP
+    alloc_cache_stream_unregister(context, cuda_stream);
+#endif
+
     StreamInfo* stream_info = get_stream_info(cuda_stream);
     if (stream_info) {
         // release stream info
```

## test_alloc_cache_rule2.py

```python
"""Rule 2 of the allocator study: cache misses and release requests on stream B while stream A captures.

Run once per backend (WARP_HIP_ALLOC_CACHE=async|malloc|0) and, for malloc, per
WARP_HIP_ALLOC_CACHE_CAPTURE_MISS=relaxed|pool|plain.
"""

import os
import unittest

import numpy as np

import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()
G = 1 << 30


@wp.kernel
def fill(a: wp.array(dtype=wp.int32), v: wp.int32):
    i = wp.tid()
    a[i] = v


@wp.kernel
def add(a: wp.array(dtype=wp.int32), b: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a[i] = a[i] + b[i]


def label():
    return "%s/%s" % (
        os.environ.get("WARP_HIP_ALLOC_CACHE", "async"),
        os.environ.get("WARP_HIP_ALLOC_CACHE_CAPTURE_MISS", "relaxed"),
    )


class TestRule2(unittest.TestCase):
    def setUp(self):
        self.device = wp.get_device("cuda:0")
        wp.load_module(device=self.device)
        self.n = 1 << 20

    def _graph_ok(self, graph, x, y):
        x.zero_()
        wp.capture_launch(graph, stream=self.sa)
        wp.synchronize_device(self.device)
        np.testing.assert_array_equal(x.numpy(), np.full(self.n, 10, dtype=np.int32))

    def test_miss_and_release_on_other_stream_during_global_capture(self):
        n = self.n
        self.sa = sa = wp.Stream(self.device)
        sb = wp.Stream(self.device)
        sc = wp.Stream(self.device)
        x = wp.zeros(n, dtype=wp.int32, device=self.device)
        y = wp.full(n, 3, dtype=wp.int32, device=self.device)
        # blocks cached on stream B and on stream C (C is destroyed during the capture: a release request)
        with wp.ScopedStream(sb):
            t = wp.empty(3 * n, dtype=wp.int32)
            del t
        with wp.ScopedStream(sc):
            t = wp.empty(5 * n, dtype=wp.int32)
            del t
        wp.synchronize_device(self.device)
        used0 = wp.get_mempool_used_mem_current(self.device)

        wp.capture_begin(stream=sa, capture_mode=wp.CaptureMode.GLOBAL)
        errors = []
        try:
            wp.launch(fill, dim=n, inputs=[x, 7], stream=sa)
            with wp.ScopedStream(sb):
                # a size the cache has not seen: a miss on B while A captures
                try:
                    z = wp.empty(7 * n + 123, dtype=wp.int32)
                    wp.launch(fill, dim=7 * n + 123, inputs=[z, 5])
                except Exception as e:
                    z = None
                    errors.append("miss: %s" % str(e).splitlines()[0][:160])
                # a cache hit on B while A captures
                h = wp.empty(3 * n, dtype=wp.int32)
                wp.launch(fill, dim=3 * n, inputs=[h, 4])
            del sc  # unregister stream C with cached blocks: release must wait
            wp.launch(add, dim=n, inputs=[x, y], stream=sa)
        finally:
            graph = wp.capture_end(stream=sa)
        print(f"\n[{label()}] during capture: {errors or 'no errors'}", flush=True)
        self.assertIsNotNone(graph)
        self._graph_ok(graph, x, y)
        np.testing.assert_array_equal(h.numpy(), np.full(3 * n, 4, dtype=np.int32))
        if z is not None:
            np.testing.assert_array_equal(z.numpy()[:16], np.full(16, 5, dtype=np.int32))
        del z, h
        wp.synchronize_device(self.device)
        print(f"[{label()}] used before {used0 / 2**20:.1f} MiB, after {wp.get_mempool_used_mem_current(self.device) / 2**20:.1f} MiB",
              flush=True)
        self.assertEqual(errors, [])

    def test_oom_on_other_stream_during_global_capture(self):
        n = self.n
        total = self.device.total_memory
        self.sa = sa = wp.Stream(self.device)
        sb = wp.Stream(self.device)
        x = wp.zeros(n, dtype=wp.int32, device=self.device)
        y = wp.full(n, 3, dtype=wp.int32, device=self.device)
        with wp.ScopedStream(sb):
            t = wp.empty((total // 2 // G, G), dtype=wp.uint8)
            del t  # cached on B
        wp.synchronize_device(self.device)
        big = int(total * 0.6) // G * G

        wp.capture_begin(stream=sa, capture_mode=wp.CaptureMode.GLOBAL)
        failed = None
        try:
            wp.launch(fill, dim=n, inputs=[x, 7], stream=sa)
            with wp.ScopedStream(sb):
                try:
                    b = wp.empty((big // G, G), dtype=wp.uint8)
                    del b
                except Exception as e:
                    failed = str(e).splitlines()[0][:160]
            wp.launch(add, dim=n, inputs=[x, y], stream=sa)
        finally:
            graph = wp.capture_end(stream=sa)
        print(f"\n[{label()}] {big / G:.0f} GiB during capture: {'failed: ' + failed if failed else 'ok'}", flush=True)
        self.assertIsNotNone(graph)
        self._graph_ok(graph, x, y)
        # after the capture the release (and for malloc, the retry) is allowed
        with wp.ScopedStream(sb):
            b = wp.empty((big // G, G), dtype=wp.uint8)
            wp.synchronize_device(self.device)
            del b
        print(f"[{label()}] {big / G:.0f} GiB after capture: ok", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
```

## oomcheck2.py

```python
"""Out-of-memory release and recovery through Warp (study script).

usage: python oomcheck2.py fit|fail
fit:  hold half the device in Warp arrays, free them (into the cache), then allocate two thirds.
fail: hold half live and a quarter more cached, then request two thirds (cannot fit even after release),
      then free the live half and request two thirds again.
"""
import ctypes, os, sys
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()
d = "cuda:0"; G = 1 << 30
rt = ctypes.CDLL("libamdhip64.so.7"); pool = ctypes.c_void_p(); rt.hipDeviceGetDefaultMemPool(ctypes.byref(pool), 0)
print("backend", os.environ.get("WARP_HIP_ALLOC_CACHE", "async(default)"), "warp", wp.__file__, flush=True)


def state(label):
    v = ctypes.c_uint64(); rt.hipMemPoolGetAttribute(pool, 5, ctypes.byref(v))
    f, t = ctypes.c_size_t(), ctypes.c_size_t(); rt.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t))
    print(f"{label}: warp used {wp.get_mempool_used_mem_current(d) / G:.1f} pool reserved {v.value / G:.1f} "
          f"device free {f.value / G:.1f} GiB", flush=True)
    return t.value


def try_alloc(label, n):
    try:
        a = wp.empty((n // G, G), dtype=wp.uint8); wp.synchronize()
        state(f"{label} {n / G:.0f} GiB: ok"); return a
    except Exception as e:
        print(f"{label} {n / G:.0f} GiB: FAILED {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)
        state(f"{label} after failure"); return None


total = state("start")
print("threshold", wp.get_mempool_release_threshold(d), flush=True)
half, two3, quarter = total // 2 // G * G, total * 2 // 3 // G * G, total // 4 // G * G
if sys.argv[1] == "fit":
    a = try_alloc("hold", half)
    del a; wp.synchronize(); state("freed")
    b = try_alloc("alloc", two3)
    del b; wp.synchronize()
    wp.set_mempool_release_threshold(d, 0); wp.synchronize(); state("threshold 0 + synchronize")
else:
    live = try_alloc("live", half)
    c = try_alloc("to cache", quarter)
    del c; wp.synchronize(); state("cached")
    b = try_alloc("request", two3)
    del live, b; wp.synchronize(); state("live freed")
    b = try_alloc("request again", two3)
    del b; wp.synchronize()
    wp.set_mempool_release_threshold(d, 0); wp.synchronize(); state("threshold 0 + synchronize")
print("END", flush=True)
```

## peercheck.py

```python
"""Kernel on cuda:0 reads an array allocated on cuda:1 under mempool access only, then peer access only."""
import os, sys, subprocess
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()


@wp.kernel
def readk(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dst[i] = src[i] + 1.0


mode = sys.argv[1] if len(sys.argv) > 1 else "driver"
if mode == "driver":
    for m in ("mempool", "peer"):
        r = subprocess.run([sys.executable, __file__, m], capture_output=True, text=True, timeout=300)
        out = (r.stdout + r.stderr).strip().splitlines()
        print(f"{m}: rc={r.returncode} :: " + " | ".join(l for l in out if "Warp CUDA error" in l or l.startswith(("RESULT", "defaults")))[:300])
    sys.exit(0)
d0, d1 = wp.get_device("cuda:0"), wp.get_device("cuda:1")
print("defaults: peer", wp.is_peer_access_enabled(d1, d0), "mempool", wp.is_mempool_access_enabled(d1, d0))
wp.set_peer_access_enabled(d1, d0, mode == "peer")
if mode == "mempool":
    wp.set_mempool_access_enabled(d1, d0, True)
n = 1 << 20
src = wp.array(np.arange(n, dtype=np.float32), device=d1)
dst = wp.zeros(n, dtype=wp.float32, device=d0)
wp.launch(readk, dim=n, inputs=[src, dst], device=d0)
wp.synchronize()
ok = np.array_equal(dst.numpy(), np.arange(n, dtype=np.float32) + 1)
print("RESULT", mode, "correct" if ok else "WRONG")
```
