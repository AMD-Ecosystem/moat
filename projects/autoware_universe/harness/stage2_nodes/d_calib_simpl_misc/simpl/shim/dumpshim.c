// LD_PRELOAD shim: dump host source buffers of hipMemcpyAsync H2D copies of the SIMPL input sizes.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
typedef int (*fn_t)(void *, const void *, size_t, int, void *);
static int cnt[3];
int hipMemcpyAsync(void * dst, const void * src, size_t n, int kind, void * stream) {
  static fn_t real = 0;
  if (!real) real = (fn_t)dlsym(RTLD_NEXT, "hipMemcpyAsync");
  const char * dir = getenv("DUMP_DIR");
  if (dir && kind == 1) {
    int w = n == 19200 ? 0 : n == 48000 ? 1 : n == 2450000 ? 2 : -1;
    if (w >= 0) {
      const char * nm[3] = {"actor", "lane", "rpe"};
      char p[1024]; snprintf(p, sizeof p, "%s/frame_%d_%s.bin", dir, cnt[w]++, nm[w]);
      FILE * f = fopen(p, "wb"); if (f) { fwrite(src, 1, n, f); fclose(f); }
    }
  }
  return real(dst, src, n, kind, stream);
}
