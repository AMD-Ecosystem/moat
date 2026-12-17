# warp-1.17: scripts of the evidence session (linux-gfx1250, evidence only): 01543347, default and strict mode

Referenced from that section of `notes.md`. Adapted from warp-1.16's `notes-evidence-gfx1250-scripts.md` (on `main`); scratch copies were in the job's `agent_space/f/`. Changes against 1.16: `warp-1.16` paths read `warp-1.17`; `items.sh` runs the 1.17 items (override with `ITEMS=`); `stallwatch.sh`, `tapeloop.py` and `cmp116.py` are new. `idle_wait.sh`, `suite.sh`, `one.sh`, `ut.sh`, `dev.sh`, `dev.py`, `split.py`, `junit_sum.py` and `logres.py` are 1.16's with only the path change, so they are not repeated here; read them in warp-1.16's file. Each full suite ran as `utils/timeit.sh warp-1.17 test -- agent_space/f/suite.sh <tag> [HSA_DISABLE_GFX12_STRICT=0]` with `stallwatch.sh run/<tag>/suite.log run/<tag>/suite.pid` beside it; the second pair of suites ran through `run2.sh`. Bundle targets were listed with `clang-offload-bundler --list --type=o --input=<bundle>` from the ROCm SDK's `lib/llvm/bin`.

## `build.sh`

```bash
#!/bin/bash
# build the fork clone for gfx1250 and gfx1250-strict from the job venv
export PATH=$FLEET_VENV/bin:$PATH
cd $(dirname $(readlink -f $0))/../../projects/warp-1.17/src
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --hip-arch gfx1250,gfx1250-strict -j 128 --no-rocm-rpath
```

## `items.sh`

```bash
#!/bin/bash
# usage: items.sh <tag> [env...]; the 1.17 items alone, each file through one.sh
F=$(dirname $(readlink -f $0)); tag=$1; shift
for p in ${ITEMS:-test_kernel_attributes.py test_cuda_max_registers.py test_cuda_smem_spilling.py test_launch.py test_tile_shared_memory.py test_tile_composite_row.py test_tile_low_precision_stack.py test_tile_matmul_strides.py test_utils.py test_sparse.py test_array.py test_fabricarray.py test_bvh.py test_mesh_query_aabb.py test_texture.py test_module_aot.py test_hip_alloc_cache.py test_streams.py test_unified_memory.py test_volume_write.py test_cluster_dim.py test_version.py test_large.py test_async.py}; do
  $F/one.sh $tag $p "$@"
done
```

## `stallwatch.sh`

```bash
#!/bin/bash
# usage: stallwatch.sh <log> <pidfile>; print a line when <log> has not grown for 240 s (with py-spy stacks of
# every python child of the suite), and when the suite process exits. Never kills anything.
log=$1; pf=$2; last=0; same=0
while kill -0 $(cat $pf) 2>/dev/null; do
  s=$(stat -c %s $log); if [ "$s" = "$last" ]; then same=$((same+30)); else same=0; last=$s; fi
  if [ $same -eq 240 ] || [ $same -eq 1200 ]; then
    d=$(dirname $log)/stall_$(date -u +%H%M%S).txt
    for p in $(pgrep -P $(cat $pf)) $(cat $pf); do echo "== pid $p $(ps -o stat=,pcpu=,etime= -p $p)"; sudo $FLEET_VENV/bin/py-spy dump --native --pid $p 2>&1 | head -40; done > $d
    echo "STALL $(date -u +%T) log idle ${same}s, stacks in $d; $(amd-smi metric -g 0 -u 2>/dev/null | grep -m1 GFX_ACTIVITY)"
  fi
  sleep 30
done
echo "EXIT $(date -u +%T) $(tail -1 $(dirname $log)/suite.log)"
```

## `run2.sh`

```bash
#!/bin/bash
cd <moat clone>; F=<moat clone>/agent_space/f   # both were absolute paths in the job
for m in default2 strict2; do
  e=; [ $m = strict2 ] && e=HSA_DISABLE_GFX12_STRICT=0
  utils/timeit.sh warp-1.17 test -- $F/suite.sh $m $e > $F/suite_$m.out 2>&1 &
  until [ -s $F/run/$m/suite.pid ] || ! kill -0 $! 2>/dev/null; do sleep 2; done
  (cd $F; ./stallwatch.sh run/$m/suite.log run/$m/suite.pid > watch_$m.txt 2>&1)
  wait
done
echo ALLDONE > $F/run2.done
```

## `tapeloop.py`

```python
# loop the body of upstream's test_tape_copy_adjoint_stream (warp/tests/test_tape.py) and count wrong gradients
import os, sys, collections
import numpy as np
import warp as wp
assert wp.__file__.startswith(os.environ["S"]), wp.__file__
from warp.tests.test_tape import mul_constant, sum_kernel
wp.init(); device = "cuda:0"; n = 1 << 20; bad = collections.Counter()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
for it in range(N):
    stream = wp.Stream(device)
    x = wp.array(np.ones(n, dtype=np.float32), dtype=float, requires_grad=True, device=device)
    doubled = wp.zeros_like(x); dst = wp.zeros_like(x)
    loss = wp.zeros(1, dtype=float, requires_grad=True, device=device)
    tape = wp.Tape()
    with tape:
        wp.copy(dst, x, stream=stream)
        wp.launch(mul_constant, dim=n, inputs=[x, doubled], device=device)
        wp.launch(sum_kernel, dim=n, inputs=[doubled], outputs=[loss], device=device)
        wp.launch(sum_kernel, dim=n, inputs=[dst], outputs=[loss], device=device)
    tape.backward(loss)
    g = x.grad.numpy()
    if not (g == 3.0).all():
        bad[tuple(np.unique(g)[:4])] += 1
print("iterations", N, "wrong", sum(bad.values()), dict(bad))
```

## `cmp116.py`

```python
# per-test status of 1.17 junit runs against a 1.16 junit (ids by class.name; 1.16 "crashed" suites are errors without a message)
import sys, collections, xml.etree.ElementTree as ET
def st(p):
    d = {}
    for tc in ET.parse(p).getroot().iter('testcase'):
        k = 'pass'
        for c in tc:
            if c.tag in ('failure', 'error'): k = 'bad'
            elif c.tag == 'skipped': k = 'skip'
        d[tc.get('classname').split('.')[-1] + '.' + tc.get('name')] = k
    return d
old = st(sys.argv[1]); news = [st(p) for p in sys.argv[2:]]
common = set(old).intersection(*news)
print('1.16 ids', len(old), '1.17 ids', len(news[0]), 'common', len(common), 'only 1.17', len(set(news[0]) - set(old)), 'only 1.16', len(set(old) - set(news[0])))
c = collections.Counter()
for k in sorted(common):
    t = (old[k],) + tuple(n[k] for n in news)
    if len(set(t)) > 1:
        c[t] += 1
        if 'bad' in t[1:] or (t[0] == 'pass' and 'skip' in t[1:]): print(' ', t, k)
for t, n in c.most_common(): print(n, t)
new = collections.Counter(news[0][k] for k in set(news[0]) - set(old)); print('new ids by status (first 1.17 run):', dict(new))
```
