#!/usr/bin/env python3
"""Convert one stage-2 package to the guarded compat-header form.

usage: s2_guard.py <repo> <upstream-base> <pkgdir>
- header: drop the non-HIP branch (empty with CUDA apart from the include guard)
- each changed C/C++/CUDA file whose upstream text has CUDA includes: upstream text with
  those includes guarded by `#if !defined(__HIP_PLATFORM_AMD__)` and the compat include
  inserted before the first include (clang-format places it afterwards)
- other changed files are left as they are
"""
import glob
import re
import subprocess
import sys

CUDA_INC = re.compile(
    r'^#include\s*[<"](cuda_runtime\.h|cuda_runtime_api\.h|cuda\.h|cuda_fp16\.h|cublas_v2\.h|'
    r'curand\.h|cub/[^>"]+)[>"]\s*(//.*)?$')
INCLUDE = re.compile(r'^#include\s*[<"]([^>"]+)[>"]')
GUARD = '#if !defined(__HIP_PLATFORM_AMD__)'
EMPTY_NOTE = '// With CUDA it is empty: the sources include the CUDA headers themselves.'


def convert_header(path):
    lines = open(path).read().split('\n')
    depth, top, els, end = 0, None, None, None
    for i, l in enumerate(lines):
        s = l.strip()
        if s.startswith('#if'):
            depth += 1
            if s == '#if defined(__HIP_PLATFORM_AMD__)' and top is None:
                top, top_depth = i, depth
        elif s == '#else' and top is not None and depth == top_depth and els is None:
            els = i
        elif s.startswith('#endif'):
            if top is not None and depth == top_depth and end is None and els is not None:
                end = i
            depth -= 1
    assert top is not None and els is not None and end is not None, path
    out = lines[:els] + lines[end:]
    # comment: after the "Maps ..." comment block, before the blank line and #if
    j = top - 1
    while out[j].strip() == '':
        j -= 1
    assert out[j].startswith('//'), (path, out[j])
    if EMPTY_NOTE not in out:
        out.insert(j + 1, EMPTY_NOTE)
    open(path, 'w').write('\n'.join(out))


def convert_source(repo, base, rel, compat):
    old = subprocess.run(['git', '-C', repo, 'show', f'{base}:{rel}'], capture_output=True,
                         text=True)
    if old.returncode != 0:
        return 'new-file-kept'
    lines = old.stdout.split('\n')
    if not any(CUDA_INC.match(l) for l in lines):
        return 'kept'
    out, i = [], 0
    while i < len(lines):
        if CUDA_INC.match(lines[i]):
            run = []
            while i < len(lines) and CUDA_INC.match(lines[i]):
                run.append(lines[i])
                i += 1
            out += [GUARD] + run + ['#endif']
            continue
        out.append(lines[i])
        i += 1
    for j, l in enumerate(out):
        if INCLUDE.match(l) or l == GUARD:
            if l.startswith('#include "'):
                out.insert(j, f'#include "{compat}"')
            else:
                out[j:j] = [f'#include "{compat}"', '']
            break
    open(f'{repo}/{rel}', 'w').write('\n'.join(out))
    return 'regenerated'


def main():
    repo, base, pkg = sys.argv[1:4]
    hdrs = glob.glob(f'{repo}/{pkg}/include/autoware/*/cuda_runtime_compat.hpp')
    assert len(hdrs) == 1, hdrs
    hdr = hdrs[0]
    compat = hdr[len(f'{repo}/{pkg}/include/'):]
    convert_header(hdr)
    print(f'header       {hdr[len(repo) + 1:]}')
    names = subprocess.run(['git', '-C', repo, 'diff', '--name-only', base, 'HEAD', '--', pkg],
                           capture_output=True, text=True, check=True).stdout.split()
    for n in names:
        if not re.search(r'\.(cu|cuh|hpp|h|cpp)$', n) or n.endswith('cuda_runtime_compat.hpp'):
            continue
        print(f'{convert_source(repo, base, n, compat):12} {n}')


if __name__ == '__main__':
    main()
