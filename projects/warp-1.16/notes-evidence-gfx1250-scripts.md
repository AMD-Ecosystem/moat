# warp-1.16: scripts of the evidence session (linux-gfx1250, evidence only): 27b3dd28, default and strict mode

Referenced from that section of `notes.md`. Adapted from warp-1.15's `notes-evidence-gfx1250-scripts.md`; scratch copies were in the job's `agent_space/f/`. Changes against 1.15: `idle_wait.sh` checks `/dev/kfd` holders with `sudo fuser` and refuses at once (no waiting) when a holder belongs to anything but this fleet job; `suite.sh` writes a junit XML and takes runner options through `RUNNER_ARGS`; `items.sh` runs the 1.16 items (override with `ITEMS=`); `build.sh`, `junit_sum.py` and `logres.py` are new. `one.sh` and `ut.sh` accept `NOIDLE=1` and `TMO=<s>` as in 1.15 (`ut.sh` ignores `TMO`). Stacks of stuck workers were taken with `sudo py-spy dump --native --pid <pid>` (py-spy installed into the job venv).

## `idle_wait.sh`

```bash
#!/bin/bash
# usage: idle_wait.sh [n]; check <n> times, 5 s apart, that no process outside this fleet job holds /dev/kfd
# (a holder whose environment carries another FLEET_JOB, or none); exit 1 at once if one does, never wait for it.
n=${1:-2}
for i in $(seq $n); do
  for p in $(sudo fuser /dev/kfd 2>/dev/null); do
    if ! sudo tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qxF "FLEET_JOB=$FLEET_JOB"; then
      echo "busy $(date -u +%T) pid $p $(ps -o user=,cmd= -p $p | cut -c1-120)"; exit 1
    fi
  done
  [ $i -lt $n ] && sleep 5
done
echo "idle $(date -u +%T)"
```

## `build.sh`

```bash
#!/bin/bash
# build the fork clone for gfx1250 and gfx1250-strict from the job venv
export PATH=$FLEET_VENV/bin:$PATH
cd $(dirname $(readlink -f $0))/../../projects/warp-1.16/src
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --hip-arch gfx1250,gfx1250-strict -j 128 --no-rocm-rpath
```

## `suite.sh`

```bash
#!/bin/bash
# usage: [RUNNER_ARGS=...] suite.sh <tag> [env...]; full suite once from a scratch dir outside the tree, fresh cache,
# with a 20 s occupancy log: amd-smi process count on GPU 0 against this job's python process count
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.16/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; shift
mkdir -p $F/run/$tag; cd $F/run/$tag
amd-smi process -g 0 > amdsmi_start.txt 2>&1
$F/idle_wait.sh 2 || { echo "GPU busy, suite not started"; exit 2; }
( while true; do
    n=$(amd-smi process -g 0 2>&1 | grep -c 'PID:'); o=$(pgrep -u $(id -u) -x python | wc -l)
    echo "$(date -u +%T) amd-smi_pids=$n our_python=$o"; sleep 20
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

## `one.sh`

```bash
#!/bin/bash
# usage: one.sh <tag> <test file> [env...]; one test file alone (normal parallel runner), fresh cache, outside the tree
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.16/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; p=$2; shift 2
mkdir -p $F/run/$tag; cd $F/run/$tag
[ -n "$NOIDLE" ] || $F/idle_wait.sh 1 || { echo "GPU busy, $p not started"; exit 2; }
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
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.16/src})
export PATH=$FLEET_VENV/bin:$PATH
tag=$1; lab=$2; shift 2; envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
mkdir -p $F/run/$tag; cd $F/run/$tag
$F/idle_wait.sh 1 || { echo "GPU busy, not started"; exit 2; }
export WARP_CACHE_PATH=$(mktemp -d $F/run/$tag/kc.XXXX)
env "${envs[@]}" PYTHONPATH=$S python -m unittest -v "$@" > $lab.log 2>&1
echo "$lab rc=$? $(grep -E '^Ran ' $lab.log) $(grep -E '^(OK|FAILED)' $lab.log)"
```

## `items.sh`

```bash
#!/bin/bash
# usage: items.sh <tag> [env...]; the 1.16 items alone, each file through one.sh
F=$(dirname $(readlink -f $0)); tag=$1; shift
for p in ${ITEMS:-test_volume_write.py test_tile_matmul_strides.py test_streams.py test_utils.py test_hip_alloc_cache.py test_unified_memory.py test_cluster_dim.py test_version.py test_texture.py test_large.py test_async.py}; do
  $F/one.sh $tag $p "$@"
done
```

## `dev.sh`

```bash
#!/bin/bash
# usage: dev.sh <tag> <script.py> [env...]; short device check from a scratch dir, fresh cache
ulimit -c 0
export HIP_VISIBLE_DEVICES=0
F=$(dirname $(readlink -f $0)); export S=$(readlink -f ${SRC:-$F/../../projects/warp-1.16/src})
export PATH=$FLEET_VENV/bin:$PATH R=$(rocm-sdk path --root)
tag=$1; py=$2; shift 2
mkdir -p $F/run/$tag; cd $F/run/$tag
$F/idle_wait.sh 1 || { echo "GPU busy"; exit 2; }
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

## `junit_sum.py`

```python
import sys, re, collections, xml.etree.ElementTree as ET
r = ET.parse(sys.argv[1]).getroot()
st = collections.Counter(); skips = collections.Counter(); bad = []
for tc in r.iter('testcase'):
    k = 'pass'
    for c in tc:
        if c.tag in ('failure', 'error'): k = c.tag; bad.append((c.tag, tc.get('classname'), tc.get('name'), (c.get('message') or '')[:120]))
        elif c.tag == 'skipped': k = 'skip'; skips[re.sub(r'\d+', 'N', (c.get('message') or c.text or '')[:90])] += 1
    st[k] += 1
print(dict(st), sum(st.values()))
for m, n in skips.most_common(): print(f'  {n:4d} {m}')
if '-v' in sys.argv:
    for b in bad: print(*b)
```

## `logres.py`

```python
# per-test results from the streamed unittest lines of a suite log, against the test ids of a junit XML
import sys, re, collections, xml.etree.ElementTree as ET
ids = [f"{tc.get('classname')}.{tc.get('name')}" for tc in ET.parse(sys.argv[2]).getroot().iter('testcase')]
res = {}; last = None
for l in open(sys.argv[1], errors='replace'):
    l = l.rstrip('\n')
    m = re.match(r'^(\S+) \((warp\.tests\.[^)]*)\)(?: \.\.\. ?(.*))?$', l)
    if m:
        last = m.group(2)
        if m.group(3) is None: continue
        full, r = m.group(2), m.group(3).strip()
    else:
        m2 = re.match(r'^.*\.\.\. ?(ok|skipped.*|FAIL|ERROR|expected failure)$', l)
        if not (m2 and last): continue
        full, r = last, m2.group(1)
    if not r: continue
    k = 'ok' if r.startswith('ok') else 'skip' if r.startswith('skipped') else 'FAIL' if r.startswith('FAIL') else 'ERROR' if r.startswith('ERROR') else 'other:' + r[:30]
    res.setdefault(full, k)
short = {}
for f in res: short.setdefault(f.split('.', 2)[-1] if False else '.'.join(f.split('.')[-2:]), f)
st = collections.Counter(); missing = []
for i in ids:
    k = res.get(short.get(i.split('.')[-1] and '.'.join(i.split('.')[-2:]), ''), None)
    if k is None: missing.append(i); k = 'none'
    st[k] += 1
print(dict(st), len(ids))
cls = collections.Counter('.'.join(m.split('.')[:-1]) for m in missing)
for c, n in cls.most_common(40): print(f'  missing {n:4d} {c}')
for f, k in res.items():
    if k not in ('ok', 'skip'): print(' ', k, f)
```
