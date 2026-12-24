# warp-1.18: scripts of the evidence session (linux-gfx1250, evidence only): e52e8c16, default and strict mode

Referenced from that section of `notes.md`. Adapted from warp-1.17's `notes-evidence-gfx1250-scripts.md` (on `main`), which itself points to warp-1.16's; scratch copies were in the job's `agent_space/f/`. Unchanged apart from `warp-1.18` in the paths, so not repeated here: `one.sh`, `dev.sh`, `dev.py`, `split.py`, `junit_sum.py` (warp-1.16's file) and `stallwatch.sh` (warp-1.17's file). `build.sh` is 1.17's with `python -m rocm_sdk path --root` in place of `rocm-sdk path --root`. Changed or new: `idle_wait.sh` also reads the host-wide KFD process list; `suite.sh` logs that list's length against this container's `/dev/kfd` holders; `chain.sh` runs the four suites one after the other; `lanes.sh` runs the items in four lanes; `segsort.sh`, `setpc.sh`, `bad.py`, `sph.sh`, `load.sh`, `tapeload.py`, `loadsync.sh` and `tapesync.py` are new. `ut.sh` is 1.16's. **`load.sh` in strict mode took the GPU down twice in two runs; do not run it on a shared host without asking.** `segsort_many.py` is porting session 10's and `segsort_selector.hip` is the gfx950 Phase 3 check's, both in `notes.md`; the latter was built with `hipcc -O2 --offload-arch=<gfx1250|gfx1250-strict> -std=c++17`.

## `idle_wait.sh`

```bash
#!/bin/bash
# usage: idle_wait.sh [n]; <n> checks 5 s apart that no foreign process uses the GPU. Refuses at once, never waits for one.
# /dev/kfd holders in this container must carry this FLEET_JOB; /sys/class/kfd/kfd/proc lists the whole host (host PIDs),
# so with none of our own holders running it must show no process that has queues.
n=${1:-2}
for i in $(seq $n); do
  own=0
  for p in $(sudo fuser /dev/kfd 2>/dev/null); do
    if ! sudo tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qxF "FLEET_JOB=$FLEET_JOB"; then
      echo "busy $(date -u +%T) pid $p $(ps -o user=,cmd= -p $p | cut -c1-120)"; exit 1
    fi
    own=$((own+1))
  done
  if [ $own -eq 0 ]; then for p in /sys/class/kfd/kfd/proc/*; do [ -d $p ] || continue
    q=$(ls $p/queues 2>/dev/null | wc -l); echo "host kfd pid $(basename $p) queues=$q"
    [ $q -gt 0 ] && { echo "busy $(date -u +%T) host-wide"; exit 1; }
  done; fi
  [ $i -lt $n ] && sleep 5
done
echo "idle $(date -u +%T)"
```

## `suite.sh`

```bash
#!/bin/bash
# usage: [RUNNER_ARGS=...] suite.sh <tag> [env...]; full suite once from a scratch dir outside the tree, fresh cache,
# with a 20 s occupancy log: amd-smi process count on GPU 0 against this job's python process count
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.18/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; shift
mkdir -p $F/run/$tag; cd $F/run/$tag
amd-smi process -g 0 > amdsmi_start.txt 2>&1
$F/idle_wait.sh 2 || { echo "GPU busy, suite not started"; exit 2; }
( while true; do
    n=$(ls /sys/class/kfd/kfd/proc | wc -l); o=$(sudo fuser /dev/kfd 2>/dev/null | wc -w)
    echo "$(date -u +%T) host_kfd=$n own_kfd=$o"; sleep 20
  done ) > occupancy.log 2>&1 &
echo $! > occ.pid
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
env "$@" PYTHONPATH=$S python -c "import warp,os; assert warp.__file__.startswith(os.environ['S']); print(warp.__file__)" > suite.log 2>&1
echo "suite start $(date -u +%T)" >> suite.log
env "$@" PYTHONPATH=$S python -m warp.tests -s autodetect $RUNNER_ARGS --junit-report-xml $F/run/$tag/suite.xml >> suite.log 2>&1 &
echo $! > suite.pid; echo "$(date -u +%T) suite pid $(cat suite.pid) tag $tag" >> $F/pids.txt
wait $(cat suite.pid); rc=$?
kill $(cat occ.pid)
echo "suite rc=$rc $(date -u +%T)" | tee -a suite.log
```

## `chain.sh`

```bash
#!/bin/bash
# full suites, one at a time (8 workers each), the watcher beside each
cd <moat clone>; F=<moat clone>/agent_space/f
for m in default strict default2 strict2; do
  e=X=1; case $m in strict*) e=HSA_DISABLE_GFX12_STRICT=0;; esac
  utils/timeit.sh warp-1.18 test -- $F/suite.sh $m $e > $F/suite_$m.out 2>&1 &
  until [ -s $F/run/$m/suite.pid ] || ! kill -0 $! 2>/dev/null; do sleep 1; done
  (cd $F; ./stallwatch.sh run/$m/suite.log run/$m/suite.pid > watch_$m.txt 2>&1) &
  wait
done
echo ALLDONE > $F/chain.done
```

## `lanes.sh`

```bash
#!/bin/bash
# usage: lanes.sh <tag> [env...]; the items, each file in its own runner process through one.sh, in four lanes side by side
# (at most four test files on the GPU at once, fewer than the suite's 8 workers). Idle check once, before the lanes.
F=$(dirname $(readlink -f $0)); tag=$1; shift
$F/idle_wait.sh 2 || exit 2
L1="test_large.py test_volume_write.py test_cluster_dim.py test_version.py test_tile_construction.py test_tile_block_dim_mismatch.py"
L2="test_async.py test_texture.py test_texture_compiler.py test_unified_memory.py test_streams.py test_hip_alloc_cache.py test_module_aot.py test_module_variants.py"
L3="test_utils.py test_sparse.py test_array.py test_fabricarray.py test_bvh.py test_mesh_query_aabb.py test_fem_geometry.py test_apic_utility_algorithms.py test_func_inline.py test_swept_volume.py test_volume_validation.py test_sparse_marching_cubes.py"
L4="test_kernel_attributes.py test_cuda_max_registers.py test_cuda_smem_spilling.py test_launch.py test_tile_shared_memory.py test_tile_composite_row.py test_tile_low_precision_stack.py test_tile_matmul_strides.py test_tile_sort.py test_tile_reduce.py test_tile_oob.py test_tape.py"
for l in "$L1" "$L2" "$L3" "$L4"; do ( for p in $l; do NOIDLE=1 $F/one.sh $tag $p "$@"; done ) & done; wait
```

## `segsort.sh`

```bash
#!/bin/bash
# usage: segsort.sh <tag> [env...]; segsort_many.py, int and float keys, the five sizes of the gfx1100 and gfx1201 validations
F=$(dirname $(readlink -f $0)); ulimit -c 0; export HIP_VISIBLE_DEVICES=0 S=$(readlink -f $F/../../projects/warp-1.18/src) PATH=$FLEET_VENV/bin:$PATH
tag=$1; shift; mkdir -p $F/run/$tag; cd $F/run/$tag; $F/idle_wait.sh 1 || exit 2
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
for k in int float; do
  env "$@" PYTHONPATH=$S timeout -k 30 600 python $F/segsort_many.py cuda:0 $k 1048576 67108860 67108861 67109864 100000000 2>&1; echo "$k rc=$?"
done
```

## `setpc.sh`

```bash
#!/bin/bash
# usage: setpc.sh <hsaco>...; file size and counts of s_set_pc_i64 / s_swap_pc_i64 per code object (in parallel)
export O=$($FLEET_VENV/bin/python -m rocm_sdk path --root)/lib/llvm/bin/llvm-objdump
printf '%s\n' "$@" | xargs -P 16 -I{} bash -c 'd=$($O -d --mcpu=gfx1250 {}); echo "$(basename {}) $(stat -c %s {}) set_pc=$(grep -c s_set_pc_i64 <<<"$d") swap_pc=$(grep -c s_swap_pc_i64 <<<"$d")"' | sort
```

## `bad.py`

```python
# per-test comparison of junit runs: counts, tests not passing in any run, tests whose status differs between runs, skip differences
import sys, re, collections, xml.etree.ElementTree as ET
def st(p):
    d = {}
    for tc in ET.parse(p).getroot().iter('testcase'):
        k, m = 'pass', ''
        for c in tc:
            if c.tag in ('failure', 'error'): k, m = 'BAD', (c.get('message') or c.text or '')[:200].replace('\n', ' ')
            elif c.tag == 'skipped' and k == 'pass': k, m = 'skip', (c.get('message') or c.text or '')[:100]
        i = tc.get('classname').split('.')[-1] + '.' + tc.get('name')
        if d.get(i, ('',))[0] != 'BAD': d[i] = (k, m)
    return d
runs = [st(p) for p in sys.argv[1:]]
for p, r in zip(sys.argv[1:], runs): print(p.split('/')[-2], len(r), dict(collections.Counter(v[0] for v in r.values())))
ids = set().union(*runs); print('union', len(ids), 'common', len(set(ids).intersection(*runs)))
diff = collections.Counter()
for i in sorted(ids):
    t = tuple(r.get(i, ('absent', ''))[0] for r in runs)
    if 'BAD' in t: print(t, i, '|', next(r[i][1] for r in runs if r.get(i, ('',))[0] == 'BAD'))
    elif len(set(t)) > 1:
        m = next((r[i][1] for r in runs if r.get(i, ('',))[0] == 'skip'), ''); diff[(t, re.sub(r'\d+', 'N', m))] += 1
for k, n in diff.most_common(): print(n, k)
```

## `sph.sh`

```bash
#!/bin/bash
# usage: sph.sh <tag> <runs> [env...]; example_sph as the suite runs it (600 s limit), <runs> times one after the other, wall time each;
# a run that passes 200 s gets one native py-spy dump of its stack
F=$(dirname $(readlink -f $0)); ulimit -c 0; export HIP_VISIBLE_DEVICES=0 S=$(readlink -f $F/../../projects/warp-1.18/src) PATH=$FLEET_VENV/bin:$PATH
tag=$1; n=$2; shift 2; mkdir -p $F/run/$tag; cd $F/run/$tag; export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
for i in $(seq $n); do
  t0=$(date +%s.%N)
  env "$@" PYTHONPATH=$S timeout -k 30 600 python -m warp.examples.core.example_sph --device cuda:0 --stage-path $F/run/$tag/$i.usd > $i.log 2>&1 & p=$!
  ( sleep 200; c=$(pgrep -P $p | head -1); [ -n "$c" ] && sudo $FLEET_VENV/bin/py-spy dump --native --pid $c > stack_$i.txt 2>&1 ) > /dev/null 2>&1 & w=$!
  wait $p; rc=$?; pkill -P $w; kill $w 2>/dev/null
  echo "$tag run $i rc=$rc $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s"
done
```

## `load.sh`

```bash
#!/bin/bash
# usage: load.sh <tag> [env...]; test_large's very large kernel, and beside it: tapeload.py twice, example_sph once, the radix bit-range tests once
F=$(dirname $(readlink -f $0)); ulimit -c 0; export HIP_VISIBLE_DEVICES=0 S=$(readlink -f $F/../../projects/warp-1.18/src) PATH=$FLEET_VENV/bin:$PATH
tag=$1; shift; mkdir -p $F/run/$tag; cd $F/run/$tag; $F/idle_wait.sh 2 || exit 2
r() { l=$1; shift; local t0=$(date +%s.%N); WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX) PYTHONPATH=$S timeout -k 30 600 "$@" > $l.log 2>&1; rc=$?; echo "$tag $l rc=$rc $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s | $(grep -vE 'hotswap|synthesized' $l.log | grep -E 'WRONG|^iterations|^Ran|^OK|^FAILED|rror' | head -8 | tr '\n' ';')"; }
export "$@"
r large python -m unittest -v -k very_large_kernel_cuda_0 warp.tests.test_large & L=$!
sleep 15
r tape1 python $F/tapeload.py 100 & r tape2 python $F/tapeload.py 100 &
r sph python -m warp.examples.core.example_sph --device cuda:0 --stage-path $F/run/$tag/o.usd &
r radix python -m unittest -k bit_range_cuda_0 warp.tests.test_utils &
wait
```

## `tapeload.py`

```python
# tapeload.py <seconds>: the body of test_tape_copy_adjoint_stream in a loop for <seconds>; every wrong gradient is printed with
# its iteration time, a second readback, and the other arrays' gradients
import os, sys, time, collections
import numpy as np
import warp as wp
assert wp.__file__.startswith(os.environ["S"]), wp.__file__
from warp.tests.test_tape import mul_constant, sum_kernel
wp.config.quiet = True; wp.init(); device = "cuda:0"; n = 1 << 20; bad = 0; it = 0; slow = 0.0
u = lambda a: np.unique(a.numpy())[:4].tolist()
end = time.time() + float(sys.argv[1])
while time.time() < end:
    t0 = time.time()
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
    g = x.grad.numpy(); dt = time.time() - t0; slow = max(slow, dt); it += 1
    if not (g == 3.0).all():
        bad += 1
        print(f"WRONG it={it} dt={dt:.2f}s x.grad={np.unique(g)[:4].tolist()} n_wrong={(g != 3.0).sum()} again={u(x.grad)} dst.grad={u(dst.grad)} doubled.grad={u(doubled.grad)} dst={u(dst)} loss={u(loss)}", flush=True)
print("iterations", it, "wrong", bad, f"slowest {slow:.2f}s")
```

## `loadsync.sh`

```bash
#!/bin/bash
# usage: loadsync.sh <tag> [env...]; the very large kernel, and tapesync.py in its three modes beside it
F=$(dirname $(readlink -f $0)); ulimit -c 0; export HIP_VISIBLE_DEVICES=0 S=$(readlink -f $F/../../projects/warp-1.18/src) PATH=$FLEET_VENV/bin:$PATH
tag=$1; shift; mkdir -p $F/run/$tag; cd $F/run/$tag; $F/idle_wait.sh 2 || exit 2
r() { l=$1; shift; local t0=$(date +%s.%N); WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX) PYTHONPATH=$S timeout -k 30 600 "$@" > $l.log 2>&1; rc=$?; echo "$tag $l rc=$rc $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s | $(grep -vE 'hotswap|synthesized' $l.log | grep -E 'WRONG|^iterations|^Ran|^OK|^FAILED|rror' | head -8 | tr '\n' ';')"; }
export "$@"
r large python -m unittest -v -k very_large_kernel_cuda_0 warp.tests.test_large & L=$!
sleep 15
for m in none after both; do r sync_$m python $F/tapesync.py 100 $m & done
wait
```

## `tapesync.py`

```python
# tapesync.py <seconds> <none|after|both>: tapeload.py's loop with the ordering the test leaves out. "after": the default stream waits
# for the copy's stream after the forward copy; "both": the copy's stream also waits for the default stream before it.
import os, sys, time
import numpy as np
import warp as wp
assert wp.__file__.startswith(os.environ["S"]), wp.__file__
from warp.tests.test_tape import mul_constant, sum_kernel
wp.config.quiet = True; wp.init(); device = wp.get_device("cuda:0"); n = 1 << 20; bad = bad_loss = it = 0; mode = sys.argv[2]; vals = {}
end = time.time() + float(sys.argv[1])
while time.time() < end:
    stream = wp.Stream(device)
    x = wp.array(np.ones(n, dtype=np.float32), dtype=float, requires_grad=True, device=device)
    doubled = wp.zeros_like(x); dst = wp.zeros_like(x)
    loss = wp.zeros(1, dtype=float, requires_grad=True, device=device)
    tape = wp.Tape()
    with tape:
        if mode == "both": stream.wait_stream(device.stream)
        wp.copy(dst, x, stream=stream)
        if mode != "none": device.stream.wait_stream(stream)
        wp.launch(mul_constant, dim=n, inputs=[x, doubled], device=device)
        wp.launch(sum_kernel, dim=n, inputs=[doubled], outputs=[loss], device=device)
        wp.launch(sum_kernel, dim=n, inputs=[dst], outputs=[loss], device=device)
    tape.backward(loss)
    g = x.grad.numpy(); it += 1; bad_loss += float(loss.numpy()[0]) != 3.0 * n
    if not (g == 3.0).all():
        bad += 1; k = tuple(np.unique(g)[:4].tolist()); vals[k] = vals.get(k, 0) + 1
print("mode", mode, "iterations", it, "wrong gradient", bad, "wrong loss", bad_loss, vals)
```
