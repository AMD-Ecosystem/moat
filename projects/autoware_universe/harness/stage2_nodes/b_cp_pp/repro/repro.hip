// Pattern of CenterPointTRT::detect: kernels on a blocking stream (cudaStreamCreate), then
// thrust::count_if/copy_if/sort with thrust::device on the legacy null stream, plus the
// cuda_blackboard compatible-callback pattern (event recorded on a non-blocking stream, waited on
// by hipStreamLegacy). Loops; prints each iteration so a hang is visible.
#include <hip/hip_runtime.h>
#include <thrust/count.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <cstdio>
#include <cstdlib>

struct Box { float x, y, z, l, w, h, yaw, score; int label; };
struct keep { __device__ bool operator()(const Box & b) { return b.score > 0.f; } };
struct greater_score { __device__ bool operator()(const Box & a, const Box & b) { return a.score > b.score; } };

__global__ void busy(float * a, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = a[i];
  for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f;
  a[i] = v;
}
__global__ void gen(Box * b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  b[i].score = (i % 1000 == 0) ? 0.5f + (i % 7) * 0.01f : 0.f;
}
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s failed: %s\n", #x, hipGetErrorString(e)); exit(1);} } while (0)
int main(int argc, char ** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 20;
  int busy_iters = argc > 2 ? atoi(argv[2]) : 20000;
  int legacy_wait = argc > 3 ? atoi(argv[3]) : 1;
  int nlaunch = argc > 4 ? atoi(argv[4]) : 40;
  hipStream_t stream, side;
  CK(hipStreamCreate(&stream));
  CK(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
  const int N = 480 * 480;
  float * a; CK(hipMalloc(&a, 32 * N * sizeof(float)));
  CK(hipMemset(a, 0, 32 * N * sizeof(float)));
  float * host = (float *)malloc(1 << 20); float * dev; CK(hipMalloc(&dev, 1 << 20));
  for (int it = 0; it < iters; ++it) {
    // cuda_blackboard compatible callback: copy on side stream, record event, legacy waits
    hipEvent_t ev; CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    CK(hipMemcpyAsync(dev, host, 1 << 20, hipMemcpyHostToDevice, side));
    CK(hipEventRecord(ev, side));
    CK(hipEventSynchronize(ev));
    hipEvent_t ready; CK(hipEventCreateWithFlags(&ready, hipEventDisableTiming));
    CK(hipEventRecord(ready, side));
    if (legacy_wait) CK(hipStreamWaitEvent(hipStreamLegacy, ready, 0));
    // network-like work on the blocking stream
    for (int k = 0; k < nlaunch; ++k) hipLaunchKernelGGL(busy, dim3((32 * N + 255) / 256), dim3(256), 0, stream, a, 32 * N, busy_iters / nlaunch);
    // postprocess
    thrust::device_vector<Box> boxes(N);
    gen<<<(N + 255) / 256, 256, 0, stream>>>(thrust::raw_pointer_cast(boxes.data()), N);
    auto n = thrust::count_if(thrust::device, boxes.begin(), boxes.end(), keep());
    thrust::device_vector<Box> det(n);
    thrust::copy_if(thrust::device, boxes.begin(), boxes.end(), det.begin(), keep());
    thrust::sort(det.begin(), det.end(), greater_score());
    // consumer dependency for free stream: record on null stream, side waits
    hipEvent_t e2; CK(hipEventCreateWithFlags(&e2, hipEventDisableTiming));
    CK(hipEventRecord(e2, nullptr));
    CK(hipStreamWaitEvent(side, e2, 0));
    CK(hipEventDestroy(e2)); CK(hipEventDestroy(ev)); CK(hipEventDestroy(ready));
    printf("iter %d boxes %ld\n", it, (long)n); fflush(stdout);
  }
  CK(hipDeviceSynchronize());
  printf("done\n");
  return 0;
}
