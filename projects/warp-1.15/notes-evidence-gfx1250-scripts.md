# warp-1.15: scripts of the evidence session (2026-12-03, linux-gfx1250): 5f4ca527, default and strict mode

Referenced from that section of `notes.md`. Scratch copies were in the job's `agent_space/f/`. `one.sh` and `ut.sh` also accept `NOIDLE=1` (skip the idle wait, used only for runs beside this job's own suite) and `TMO=<s>` (timeout backstop, default 1800 s). The `s_set_pc_i64` reproducer is warp-1.14's `tailspill.hip` (warp-1.14 `notes-evidence-gfx1250-final-scripts.md`), not rerun here.

## `idle_wait.sh`

```bash
#!/bin/bash
# wait until GPU 0 shows no process other than the PIDs in $ALLOW_PIDS in <n> consecutive samples 10 s apart; give up after <max> s.
n=${1:-3}; max=${2:-600}; ok=0; t0=$(date +%s)
while true; do
  other=$(amd-smi process -g 0 2>&1 | grep -oE 'PID: [0-9]+' | cut -d' ' -f2 | grep -vxF -f <(printf '%s\n' ${ALLOW_PIDS:-none}) | head -1)
  if [ -n "$other" ]; then ok=0; else ok=$((ok+1)); fi
  [ $ok -ge $n ] && { echo "idle $(date -u +%T)"; exit 0; }
  [ $(( $(date +%s) - t0 )) -ge $max ] && { echo "busy $(date -u +%T) pid $other"; exit 1; }
  sleep 10
done
```

## `suite.sh`

```bash
#!/bin/bash
# usage: suite.sh <tag> [env...]; full suite once from a scratch dir outside the tree, fresh cache,
# with a 20 s occupancy log: amd-smi process count on GPU 0 against this job's python process count
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.15/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; shift
mkdir -p $F/run/$tag; cd $F/run/$tag
amd-smi process -g 0 > amdsmi_start.txt 2>&1
$F/idle_wait.sh 2 600 || { echo "GPU busy, suite not started"; exit 2; }
( while true; do
    n=$(amd-smi process -g 0 2>&1 | grep -c 'PID:'); o=$(pgrep -u $(id -u) -x python | wc -l)
    echo "$(date -u +%T) amd-smi_pids=$n our_python=$o"; sleep 20
  done ) > occupancy.log 2>&1 &
echo $! > occ.pid
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
env "$@" PYTHONPATH=$S python -c "import warp,os; assert warp.__file__.startswith(os.environ['S']); print(warp.__file__)" > suite.log 2>&1
echo "suite start $(date -u +%T)" >> suite.log
env "$@" PYTHONPATH=$S python -m warp.tests -s autodetect >> suite.log 2>&1 &
echo $! > suite.pid; echo "$(date -u +%T) suite pid $(cat suite.pid) tag $tag" >> $F/pids.txt
wait $(cat suite.pid); rc=$?
kill $(cat occ.pid)
echo "suite rc=$rc $(date -u +%T)" | tee -a suite.log
```

## `one.sh`

```bash
#!/bin/bash
# usage: one.sh <tag> <test file> [env...]; one test file alone (normal parallel runner), fresh cache, outside the tree
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.15/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; p=$2; shift 2
mkdir -p $F/run/$tag; cd $F/run/$tag
[ -n "$NOIDLE" ] || $F/idle_wait.sh 1 600 >/dev/null || { echo "GPU busy, $p not started"; exit 2; }
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
l=$(basename $p).log
env "$@" PYTHONPATH=$S timeout -k 30 ${TMO:-1800} python -m warp.tests -s autodetect -p "$p" > $l 2>&1
echo "$p rc=$? $(grep -E '^Ran ' $l) $(grep -E '^(OK|FAILED)' $l)"
```

## `ut.sh`

```bash
#!/bin/bash
# usage: ut.sh <tag> <label> [env...] -- <unittest args>; python -m unittest from a scratch dir, fresh cache
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.15/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; lab=$2; shift 2; envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
mkdir -p $F/run/$tag; cd $F/run/$tag
$F/idle_wait.sh 1 600 >/dev/null || { echo "GPU busy, not started"; exit 2; }
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
env "${envs[@]}" PYTHONPATH=$S python -m unittest -v "$@" > $lab.log 2>&1
echo "$lab rc=$? $(grep -E '^Ran ' $lab.log) $(grep -E '^(OK|FAILED)' $lab.log)"
```

## `items.sh`

```bash
#!/bin/bash
# usage: items.sh <tag> [env...]; the 1.15 items alone, each file through one.sh
F=$(dirname $(readlink -f $0)); tag=$1; shift
for p in test_texture.py test_cluster_dim.py test_utils.py test_streams.py test_bvh.py test_mesh_query_aabb.py test_large.py test_async.py; do
  $F/one.sh $tag $p "$@"
done
```

## `dev.sh`

```bash
#!/bin/bash
# usage: dev.sh <tag> <script.py> [env...]; short device check from a scratch dir, fresh cache
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.15/src})
export PATH=$FLEET_VENV/bin:$PATH R=$(rocm-sdk path --root)
tag=$1; py=$2; shift 2
mkdir -p $F/run/$tag; cd $F/run/$tag
$F/idle_wait.sh 1 600 >/dev/null || { echo "GPU busy"; exit 2; }
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
env "$@" PYTHONPATH=$S python $F/$py
```

## `dev.py`

```python
import os, sys, glob, subprocess
import warp as wp
assert wp.__file__.startswith(os.environ["S"]), wp.__file__
wp.init()
d = wp.get_device("cuda:0")
print("arch", d.arch, getattr(d, "_arch_name", None), d.name)
print("cache flag", wp.config.enable_hip_alloc_cache, wp._src.context.runtime.is_hip_alloc_cache_enabled)
@wp.kernel
def k(a: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = a[i] * 2.0 + 1.0
a = wp.ones(1024, dtype=float, device="cuda:0")
wp.launch(k, dim=1024, inputs=[a], device="cuda:0")
print("result", a.numpy()[:3])
keys = wp.array([5, 3, 1, 4, 2, 0, 7, 6] + [0] * 8, dtype=int, device="cuda:0")
vals = wp.array(list(range(8)) + [0] * 8, dtype=int, device="cuda:0")
wp.utils.radix_sort_pairs(keys, vals, 8)
print("sorted", keys.numpy()[:8])
for n in (4 << 20, 1000):
    ptrs = []
    for _ in range(5):
        x = wp.empty(n, dtype=wp.uint8, device="cuda:0")
        ptrs.append(hex(x.ptr)); del x
        wp.synchronize_device("cuda:0")
    print("alloc/free x5", n, "B:", ptrs, "same" if len(set(ptrs)) == 1 else "DIFFERENT")
for f in glob.glob(os.environ["WARP_CACHE_PATH"] + "/**/*.hsaco", recursive=True):
    print(os.path.relpath(f, os.environ["WARP_CACHE_PATH"]))
    print(subprocess.run([os.environ["R"] + "/lib/llvm/bin/llvm-readelf", "-h", f], capture_output=True, text=True).stdout.split("Flags:")[1].split("\n")[0])
```

## `split.py`

```python
import sys
d = open(sys.argv[1], "rb").read()
offs = []; i = 0
while (i := d.find(b"CCOB", i)) >= 0: offs.append(i); i += 4
offs.append(len(d))
for n, (a, b) in enumerate(zip(offs, offs[1:])):
    open(f"{sys.argv[2]}/b{n:02d}.bin", "wb").write(d[a:b])
print(len(offs) - 1, "bundles")
```
