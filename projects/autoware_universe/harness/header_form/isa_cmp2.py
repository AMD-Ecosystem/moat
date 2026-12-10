#!/usr/bin/env python3
"""Compare the gfx942 device code of two HIP workspaces.

usage: isa_cmp2.py <ws_a> <ws_b> <outdir>
For each ELF under build/ and install/ (objects and shared libraries) with a .hip_fatbin section:
split the section into offload bundles, unbundle every gfx942 code object, and compare, per code
object: llvm-objdump -d (instructions), llvm-readelf --notes (kernel metadata: register counts,
LDS, arguments), and the .rodata / symbol table dumps, with __hip_cuid_<hash> names masked.
"""
import os, re, subprocess, sys
A, B, O = sys.argv[1:4]
os.makedirs(O, exist_ok=True)
LB = os.environ['ROCM_SDK'] + '/lib/llvm/bin'
CUID = re.compile(rb'__hip_cuid_[0-9a-f]+')


def run(*a):
    return subprocess.run(a, capture_output=True).stdout


def code_objects(elf, tag):
    sec = os.path.join(O, tag + '.fb')
    subprocess.run(['objcopy', '-O', 'binary', '--only-section=.hip_fatbin', elf, sec], check=True)
    d = open(sec, 'rb').read()
    starts = [m.start() for m in re.finditer(rb'__CLANG_OFFLOAD_BUNDLE__|CCOB', d)]
    cos = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(d)
        p = f'{sec}.{k}'
        open(p, 'wb').write(d[s:e])
        for t in run(f'{LB}/clang-offload-bundler', '--type=o', f'--input={p}', '--list').split():
            if b'gfx942' in t:
                subprocess.run([f'{LB}/clang-offload-bundler', '--type=o', f'--input={p}', '--unbundle',
                                f'--targets={t.decode()}', f'--output={p}.co'], check=True)
                cos.append(f'{p}.co')
    return cos


def views(co):
    v = []
    v.append(b'\n'.join(run(f'{LB}/llvm-objdump', '-d', '--mcpu=gfx942', co).split(b'\n')[2:]))
    v.append(run(f'{LB}/llvm-readelf', '--notes', co))
    v.append(b'\n'.join(run(f'{LB}/llvm-objdump', '-s', '-j', '.rodata', co).split(b'\n')[2:]))
    syms = CUID.sub(b'__hip_cuid_X', run(f'{LB}/llvm-readelf', '--syms', co))
    # symbol order depends on the path-derived cuid name; compare the set without the index column
    v.append(b'\n'.join(sorted(re.sub(rb'^\s*\d+:', b'', l) for l in syms.split(b'\n'))))
    return [CUID.sub(b'__hip_cuid_X', x) for x in v]


tot = same = 0
for root in ('build', 'install'):
    for dp, dn, fn in os.walk(os.path.join(A, root)):
        for f in sorted(fn):
            pa = os.path.join(dp, f)
            if os.path.islink(pa) or not (f.endswith('.o') or '.so' in f):
                continue
            if b'.hip_fatbin' not in run('readelf', '-S', pa):
                continue
            rel = os.path.relpath(pa, A)
            pb = os.path.join(B, rel)
            tag = rel.replace('/', '_')
            ca, cb = code_objects(pa, tag + '.a'), code_objects(pb, tag + '.b')
            tot += 1
            ok = len(ca) == len(cb) and len(ca) > 0
            lines = 0
            if ok:
                for x, y in zip(ca, cb):
                    vx, vy = views(x), views(y)
                    lines += vx[0].count(b'\n')
                    if vx != vy:
                        ok = False
            same += ok
            print(f"{'same' if ok else 'DIFF'} bundles={len(ca)}/{len(cb)} isa_lines={lines} {rel}")
print(f'files={tot} same={same} diff={tot - same}')
