# ZhiLight fix round moat-fix-81: check scripts (2026-12-08)

Referenced from notes.md, `## Fix round moat-fix-81`. Paths under the job directory are placeholders.

## Kernel token comparison (base vs tip, after nvcc -E with the real compile command)

```python
"""Compare the preprocessed CUDA token streams of named kernels in two .i files."""
import re, sys
KERNELS = ["KERNEL_quant_group_32", "KERNEL_quant_group_32_v2", "KERNEL_dequant_sum_quant_g32"]
TOK = re.compile(r'[A-Za-z_]\w*|\d[\w.]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|::|->|<<|>>|[^\s\w]')

def body(src, name):
    src = re.sub(r'^#.*$', '', src, flags=re.M)        # drop line markers
    m = re.search(r'\b' + name + r'\s*\(', src)
    assert m, name
    start = src.rfind('template', 0, m.start())         # include template header
    i = src.index('{', m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += {'{': 1, '}': -1}.get(src[j], 0)
        if depth == 0:
            return TOK.findall(src[start:j + 1])

a, b = (open(p).read() for p in sys.argv[1:3])
ok = True
for k in KERNELS:
    ta, tb = body(a, k), body(b, k)
    same = ta == tb
    ok &= same
    print(f"{k}: base={len(ta)} tokens tip={len(tb)} tokens identical={same}")
sys.exit(0 if ok else 1)
```

## Kernel extractor for the HIP probe

```python
"""Extract the three quant kernels verbatim from quant_reduce_kernel.cu."""
import re, sys
src = open(sys.argv[1]).read()
out = []
for name in ["KERNEL_quant_group_32", "KERNEL_quant_group_32_v2", "KERNEL_dequant_sum_quant_g32"]:
    m = re.search(r'\b' + name + r'\s*\(', src)
    start = src.rfind('template', 0, m.start())
    i = src.index('{', m.end()); d = 0
    for j in range(i, len(src)):
        d += {'{': 1, '}': -1}.get(src[j], 0)
        if d == 0: break
    out.append(src[start:j + 1])
open(sys.argv[2], 'w').write("\n\n".join(out) + "\n")
```

## HIP quant probe (compile: hipcc -O3 --offload-arch=gfx950 -ffp-contract=on -DUSE_HIP=1 -DUSE_ROCM=1 -I<src>/hip_compat -include <src>/hip_compat/zhilight_cuda_to_hip.h -I<src>/3rd/bmengine/bmengine/include -I<dir with kernels.inc> probe.hip)

```cpp
// Runs the three int8 group-quant kernels (extracted verbatim from the fork
// source) and compares them with a host reference of the CUDA base semantics:
// abs_max is reduced in the element type T (fabsf(x) rounded to T), then
// widened back to float.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>
typedef __half half;
typedef __hip_bfloat16 nv_bfloat16;
#include <bmengine/functions/reduce.cuh>
namespace int8_op {
using namespace bmengine;
#include "kernels.inc"
}
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP %s line %d\n", hipGetErrorString(e), __LINE__); exit(2);} } while (0)

template<typename T> float tof(T x) { return float(x); }
template<typename T> T fromf(float x) { return T(x); }
template<typename T> uint16_t bits(T x) { uint16_t b; memcpy(&b, &x, 2); return b; }

template<typename T>
void ref_quant(const std::vector<T>& in, int M, std::vector<int8_t>& q, std::vector<T>& s) {
    q.resize(M * 32); s.resize(M);
    for (int m = 0; m < M; m++) {
        T mx = fromf<T>(0.f);
        for (int i = 0; i < 32; i++) { T a = fromf<T>(fabsf(tof(in[m*32+i]))); if (tof(a) > tof(mx)) mx = a; }
        float amax = tof(mx);
        for (int i = 0; i < 32; i++) q[m*32+i] = int8_t(nearbyintf(tof(in[m*32+i]) * 127.0f / amax));
        s[m] = fromf<T>(amax / 127.0f);
    }
}
template<int WS, typename T>
void ref_dsq(const std::vector<T>& my, const std::vector<int8_t>& qo, const std::vector<T>& so, int M,
             std::vector<int8_t>& q, std::vector<T>& s, bool fma_) {
    q.resize(M * 32); s.resize(M);
    for (int m = 0; m < M; m++) {
        float sum[32];
        for (int i = 0; i < 32; i++) {
            float x = tof(my[m*32+i]);
            for (int r = 0; r < WS - 1; r++) {
                float a = float(qo[r*M*32 + m*32+i]), b = tof(so[r*M + m]);
                x = fma_ ? fmaf(a, b, x) : x + a * b;
            }
            sum[i] = x;
        }
        T mx = fromf<T>(0.f);
        for (int i = 0; i < 32; i++) { T a = fromf<T>(fabsf(sum[i])); if (tof(a) > tof(mx)) mx = a; }
        float amax = tof(mx);
        for (int i = 0; i < 32; i++) q[m*32+i] = int8_t(nearbyintf(sum[i] * 127.0f / amax));
        s[m] = fromf<T>(amax / 127.0f);
    }
}
template<typename T>
int cmp(const char* what, const std::vector<int8_t>& q, const std::vector<int8_t>& rq,
        const std::vector<T>& s, const std::vector<T>& rs) {
    int qm = 0, sm = 0;
    for (size_t i = 0; i < q.size(); i++) qm += q[i] != rq[i];
    for (size_t i = 0; i < s.size(); i++) sm += bits(s[i]) != bits(rs[i]);
    printf("  %-34s q-mismatch=%d/%zu scale-bit-mismatch=%d/%zu\n", what, qm, q.size(), sm, s.size());
    return qm + sm;
}

template<typename T>
int run_quant(const char* tn, int M, std::mt19937& g) {
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<T> in(M * 32);
    for (auto& x : in) x = fromf<T>(nd(g));
    std::vector<int8_t> rq; std::vector<T> rs; ref_quant(in, M, rq, rs);
    T *din, *ds; int8_t* dq;
    CK(hipMalloc(&din, in.size() * 2)); CK(hipMalloc(&dq, in.size())); CK(hipMalloc(&ds, M * 2));
    CK(hipMemcpy(din, in.data(), in.size() * 2, hipMemcpyHostToDevice));
    std::vector<int8_t> q(M * 32); std::vector<T> s(M);
    int bad = 0; char buf[96];
    int8_op::KERNEL_quant_group_32<T><<<(M + 31) / 32, dim3(32, 32)>>>(din, dq, ds, M);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(q.data(), dq, q.size(), hipMemcpyDeviceToHost)); CK(hipMemcpy(s.data(), ds, M * 2, hipMemcpyDeviceToHost));
    snprintf(buf, sizeof buf, "quant_group_32<%s> M=%d", tn, M); bad += cmp(buf, q, rq, s, rs);
    CK(hipMemset(dq, 0, q.size())); CK(hipMemset(ds, 0, M * 2));
    int8_op::KERNEL_quant_group_32_v2<T><<<M / 32, 32>>>(din, dq, ds, M);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(q.data(), dq, q.size(), hipMemcpyDeviceToHost)); CK(hipMemcpy(s.data(), ds, M * 2, hipMemcpyDeviceToHost));
    snprintf(buf, sizeof buf, "quant_group_32_v2<%s> M=%d", tn, M); bad += cmp(buf, q, rq, s, rs);
    hipFree(din); hipFree(dq); hipFree(ds);
    return bad;
}

template<int WS, typename T>
int run_dsq(const char* tn, int M, std::mt19937& g, bool fixture) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::vector<T> my(M * 32), so((WS - 1) * M); std::vector<int8_t> qo((WS - 1) * M * 32);
    for (auto& x : my) x = fromf<T>(nd(g));
    for (auto& x : qo) x = int8_t(qd(g));
    for (auto& x : so) x = fromf<T>(fabsf(nd(g)) / 127.f);
    if (fixture) {  // group 0: lane 0 sums to 1 + 2^-12, lane 1 is 0.5, the rest 0
        for (int i = 0; i < 32; i++) { my[i] = fromf<T>(0.f); for (int r = 0; r < WS - 1; r++) qo[r*M*32+i] = 0; }
        my[0] = fromf<T>(1.f); my[1] = fromf<T>(0.5f);
        qo[0] = 1; so[0] = fromf<T>(ldexpf(1.f, -12));
    }
    std::vector<int8_t> rq, rq2; std::vector<T> rs, rs2;
    ref_dsq<WS>(my, qo, so, M, rq, rs, true); ref_dsq<WS>(my, qo, so, M, rq2, rs2, false);
    T *dmy, *dso, *ds; int8_t *dqo, *dq;
    CK(hipMalloc(&dmy, my.size() * 2)); CK(hipMalloc(&dso, so.size() * 2)); CK(hipMalloc(&ds, M * 2));
    CK(hipMalloc(&dqo, qo.size())); CK(hipMalloc(&dq, M * 32));
    CK(hipMemcpy(dmy, my.data(), my.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dso, so.data(), so.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dqo, qo.data(), qo.size(), hipMemcpyHostToDevice));
    int8_op::KERNEL_dequant_sum_quant_g32<WS, T><<<M, 32>>>(dmy, dqo, dso, dq, ds, M);
    CK(hipDeviceSynchronize());
    std::vector<int8_t> q(M * 32); std::vector<T> s(M);
    CK(hipMemcpy(q.data(), dq, q.size(), hipMemcpyDeviceToHost)); CK(hipMemcpy(s.data(), ds, M * 2, hipMemcpyDeviceToHost));
    char buf[96]; snprintf(buf, sizeof buf, "dequant_sum_quant_g32<%d,%s> M=%d", WS, tn, M);
    int a = cmp(buf, q, rq, s, rs);
    int bad = a;
    if (a) { printf("    (vs non-FMA reference)\n"); bad = cmp(buf, q, rq2, s, rs2); }
    if (fixture) {
        float dq05 = float(q[1]) * tof(s[0]);
        printf("    fixture: q[0.5 lane]=%d (base expects 64), scale=%.14g, reconstructed=%.10g\n", q[1], tof(s[0]), dq05);
        if (q[1] != 64) bad++;
    }
    hipFree(dmy); hipFree(dso); hipFree(ds); hipFree(dqo); hipFree(dq);
    return bad;
}

int main() {
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    printf("device %s %s warpSize=%d\n", p.name, p.gcnArchName, p.warpSize);
    std::mt19937 g(1234);
    int bad = 0;
    for (int M : {32, 256, 8224}) { bad += run_quant<half>("half", M, g); bad += run_quant<nv_bfloat16>("bf16", M, g); }
    bad += run_dsq<2, half>("half", 257, g, true);
    bad += run_dsq<2, nv_bfloat16>("bf16", 257, g, false);
    bad += run_dsq<4, half>("half", 257, g, false); bad += run_dsq<4, nv_bfloat16>("bf16", 257, g, false);
    bad += run_dsq<8, half>("half", 257, g, false); bad += run_dsq<8, nv_bfloat16>("bf16", 257, g, false);
    printf("%s\n", bad ? "FAIL" : "PASS: all kernels match the base (T-typed max) semantics");
    return bad ? 1 : 0;
}
```

## Per-object SASS comparison

```bash
#!/bin/bash
# usage: sass_cmp.sh <base_build> <tip_build>  -- compares device SASS of every .cu object
B=$1; T=$2; export PATH=/usr/local/cuda-12.8/bin:<job>/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin:$PATH
same=0; diff=0; nodev=0
for o in $(cd $T && find . -name '*.cu.o' | sort); do
  if [ ! -f "$B/$o" ]; then echo "ONLY-TIP $o"; continue; fi
  a=$(cuobjdump -sass "$B/$o" 2>/dev/null | grep -vE '^\s*$|Fatbin|code for sm|arch =|host =|compile_size|identifier' | sed 's#/\*[0-9a-f]*\*/##g' | md5sum)
  b=$(cuobjdump -sass "$T/$o" 2>/dev/null | grep -vE '^\s*$|Fatbin|code for sm|arch =|host =|compile_size|identifier' | sed 's#/\*[0-9a-f]*\*/##g' | md5sum)
  n=$(cuobjdump -sass "$T/$o" 2>/dev/null | grep -c Function)
  if [ "$n" = 0 ]; then nodev=$((nodev+1)); fi
  if [ "$a" = "$b" ]; then same=$((same+1)); else diff=$((diff+1)); echo "DIFF $o"; fi
done
echo "identical=$same differ=$diff (objects with no device functions: $nodev)"
```

## Added-line hip scan over the PR diff

```python
import re,subprocess,sys
base=sys.argv[1]
files=subprocess.check_output(['git','diff','--name-only',base,'--','*.cu','*.cuh','*.h','*.hpp','*.cpp','*.c']).decode().split()
pat=re.compile(r'\bhip[A-Za-z_0-9]*|\bHIP[A-Z_0-9]*\b|__hip|rocprim|rocm|__shfl(_down|_xor|_up)?\s*\(|__GFX|amdgcn|__builtin_amdgcn',re.I)
for f in files:
    if f.startswith('hip_compat/'): continue
    try: lines=open(f).read().split('\n')
    except FileNotFoundError: continue
    # added line numbers
    d=subprocess.check_output(['git','diff','-U0',base,'--',f]).decode()
    added=set()
    for m in re.finditer(r'^@@ -\S+ \+(\d+)(?:,(\d+))? @@',d,re.M):
        s=int(m.group(1));n=int(m.group(2) or 1)
        added.update(range(s,s+n))
    stack=[]
    for i,l in enumerate(lines,1):
        t=l.strip()
        if re.match(r'#\s*if',t): stack.append([t,False])
        elif re.match(r'#\s*el',t) and stack: stack[-1]=[stack[-1][0]+' ||ELSE '+t,True]
        elif re.match(r'#\s*endif',t) and stack: stack.pop()
        if i in added and pat.search(l) and not t.startswith('//'):
            hipg=[s for s in stack if re.search(r'HIP|USE_ROCM|__HIP',s[0])]
            ok = hipg and not hipg[-1][1]
            print(('OK  ' if ok else 'CHK ')+f'{f}:{i}: {t[:110]}', '| guards:',[s[0][:60] for s in stack][-2:])
```

## hipBLASLt handle-cast reproducer (gfx950 GEMM failure root cause)

Build and run (no project code involved):

```
R=$(/opt/python-3.11-venv/bin/rocm-sdk path --root)
$R/bin/hipcc -O2 --offload-arch=gfx950 cast.cpp -o cast -L$R/lib -lhipblaslt -lhipblas -Wl,-rpath,$R/lib
ROCR_VISIBLE_DEVICES=<n> ./cast
# gfx950:sramecc+:xnack-
# hipblasLtCreate handle       M=16  K=4 N=2 max_abs_err=0
# hipblasHandle_t cast         M=16  K=4 N=2 max_abs_err=0
# hipblasLtCreate handle       M=32  K=4 N=2 max_abs_err=0
# hipblasHandle_t cast         M=32  K=4 N=2 max_abs_err=3.375
# hipblasLtCreate handle       M=64  K=4 N=2 max_abs_err=0
# hipblasHandle_t cast         M=64  K=4 N=2 max_abs_err=3.375
```

```cpp
// hipBLASLt called with a hipblasHandle_t cast to hipblasLtHandle_t (valid for
// cuBLAS/cuBLASLt, not for hipBLAS/hipBLASLt) vs a real hipblasLtCreate handle.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define CK(x) do { int s_ = (int)(x); if (s_) { printf("ERR line %d status %d\n", __LINE__, s_); exit(1); } } while (0)

static void gemm(hipblasLtHandle_t h, const char* tag, int M, int K, int N) {
  std::vector<__half> a(M * K), b(N * K), c(2 * M * N);
  std::vector<float> ref(M * N);
  for (int i = 0; i < M * K; ++i) a[i] = __float2half((i % 7 - 3) * 0.25f);
  for (int i = 0; i < N * K; ++i) b[i] = __float2half((i % 5 - 2) * 0.5f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float s = 0;
      for (int k = 0; k < K; ++k) s += __half2float(a[m * K + k]) * __half2float(b[n * K + k]);
      ref[m * N + n] = s;
    }
  void *dA, *dB, *dC;
  CK(hipMalloc(&dA, a.size() * 2)); CK(hipMalloc(&dB, b.size() * 2)); CK(hipMalloc(&dC, c.size() * 2));
  CK(hipMemcpy(dA, a.data(), a.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, b.data(), b.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemset(dC, 0, c.size() * 2));
  hipblasLtMatmulDesc_t d;
  CK(hipblasLtMatmulDescCreate(&d, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  hipblasOperation_t t = HIPBLAS_OP_T;
  CK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
  hipblasLtMatrixLayout_t la, lb, lc;
  CK(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, K, N, K));
  CK(hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, K, M, K));
  CK(hipblasLtMatrixLayoutCreate(&lc, HIP_R_16F, N, M, N));
  float alpha = 1.f, beta = 0.f;
  CK(hipblasLtMatmul(h, d, &alpha, dB, lb, dA, la, &beta, dC, lc, dC, lc, nullptr, nullptr, 0, 0));
  CK(hipMemcpy(c.data(), dC, c.size() * 2, hipMemcpyDeviceToHost));
  double err = 0;
  for (int i = 0; i < M * N; ++i) err = fmax(err, fabs(__half2float(c[i]) - ref[i]));
  int tail = 0;  // fp16 elements written past the M x N output
  for (int i = M * N; i < 2 * M * N; ++i) tail += __half2float(c[i]) != 0.f;
  printf("%-28s M=%-3d K=%d N=%d max_abs_err=%-10g nonzero_past_end=%d\n", tag, M, K, N, err, tail);
  hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb); hipblasLtMatrixLayoutDestroy(lc);
  hipblasLtMatmulDescDestroy(d);
  hipFree(dA); hipFree(dB); hipFree(dC);
}

int main() {
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
  printf("%s\n", p.gcnArchName);
  hipblasHandle_t hb; CK(hipblasCreate(&hb));
  hipblasLtHandle_t hl; CK(hipblasLtCreate(&hl));
  for (int M : {16, 32, 64}) {
    gemm(hl, "hipblasLtCreate handle", M, 4, 2);
    gemm((hipblasLtHandle_t)hb, "hipblasHandle_t cast", M, 4, 2);
  }
  return 0;
}
```
