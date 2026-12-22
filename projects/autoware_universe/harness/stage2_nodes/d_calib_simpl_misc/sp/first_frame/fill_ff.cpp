// LD_PRELOAD shim: every hipMalloc / hipMallocAsync made from outside libamdhip64 returns memory
// filled with 0xFF bytes (a float NaN), so a read of memory nobody wrote shows up as NaN.
// FILL_CALLER=<substring>: fill only allocations whose caller's shared object path contains it.
// At exit it prints, per caller object, how many allocations and bytes it filled.
#include <hip/hip_runtime_api.h>

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace
{
std::mutex m;
std::map<std::string, std::pair<size_t, size_t>> * counts;

bool wanted(void * caller, std::string & who)
{
  Dl_info info{};
  who = dladdr(caller, &info) && info.dli_fname ? info.dli_fname : "?";
  const char * only = std::getenv("FILL_CALLER");
  return !only || who.find(only) != std::string::npos;
}

void count(const std::string & who, size_t n)
{
  std::lock_guard<std::mutex> l(m);
  if (!counts) counts = new std::map<std::string, std::pair<size_t, size_t>>;
  auto & c = (*counts)[who];
  c.first += 1;
  c.second += n;
}

struct Report
{
  ~Report()
  {
    std::lock_guard<std::mutex> l(m);
    if (!counts) return;
    for (auto & kv : *counts) {
      std::fprintf(stderr, "FILL_FF %s allocations %zu bytes %zu\n", kv.first.c_str(),
                   kv.second.first, kv.second.second);
    }
  }
} report;
}  // namespace

extern "C" hipError_t hipMalloc(void ** ptr, size_t size)
{
  using fn = hipError_t (*)(void **, size_t);
  static fn real = reinterpret_cast<fn>(dlsym(RTLD_NEXT, "hipMalloc"));
  const hipError_t e = real(ptr, size);
  std::string who;
  if (e == hipSuccess && *ptr && size && wanted(__builtin_return_address(0), who)) {
    hipMemset(*ptr, 0xFF, size);
    hipDeviceSynchronize();
    count(who, size);
  }
  return e;
}

extern "C" hipError_t hipMallocAsync(void ** ptr, size_t size, hipStream_t stream)
{
  using fn = hipError_t (*)(void **, size_t, hipStream_t);
  static fn real = reinterpret_cast<fn>(dlsym(RTLD_NEXT, "hipMallocAsync"));
  const hipError_t e = real(ptr, size, stream);
  std::string who;
  if (e == hipSuccess && *ptr && size && wanted(__builtin_return_address(0), who)) {
    hipMemsetAsync(*ptr, 0xFF, size, stream);
    hipStreamSynchronize(stream);
    count(who, size);
  }
  return e;
}
