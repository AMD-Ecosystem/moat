#!/usr/bin/env python3
"""What a CUDA build sees of each changed C++ file of the given packages.

For every C/C++/CUDA file changed between <base> and the work tree in the given package directories: take the new text, evaluate `#if !defined(__HIP_PLATFORM_AMD__)` /
`#if defined(__HIP_PLATFORM_AMD__)` blocks as a CUDA build would (__HIP_PLATFORM_AMD__
undefined; `#ifdef` / `#ifndef AUTOWARE_TENSORRT_COMMON_MIGRAPHX` likewise), drop the include of the package's cuda_runtime_compat.hpp, and compare the
include lines (as an ordered list) and the non-include lines with the old text.
Prints one line per file; exit 1 on any difference beyond include order.

usage: cuda_view_check.py <repo> <base> <pkgdir>...
"""
import re
import subprocess
import sys

COMPAT = re.compile(r'^#include\s*["<]autoware/[a-z_]+/cuda_runtime_compat\.hpp[">]\s*$')
INC = re.compile(r'^#include\s')


def cuda_view(text):
    out, stack = [], []
    for line in text.split('\n'):
        s = line.strip()
        if s == '#if !defined(__HIP_PLATFORM_AMD__)':
            stack.append(('guard', True))
            continue
        if s == '#ifndef AUTOWARE_TENSORRT_COMMON_MIGRAPHX':
            stack.append(('guard', True))
            continue
        if s == '#ifdef AUTOWARE_TENSORRT_COMMON_MIGRAPHX':
            stack.append(('guard', False))
            continue
        if s == '#if defined(__HIP_PLATFORM_AMD__)':
            stack.append(('guard', False))
            continue
        if s.startswith('#if'):
            stack.append(('other', None))
        elif s == '#else' and stack and stack[-1][0] == 'guard':
            stack[-1] = ('guard', not stack[-1][1])
            continue
        elif s.startswith('#endif') and stack:
            kind, _ = stack.pop()
            if kind == 'guard':
                continue
        if all(v for k, v in stack if k == 'guard'):
            out.append(line)
    return out


def main():
    repo, base, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    names = subprocess.run(['git', '-C', repo, 'diff', '--name-only', base, '--', *dirs],
                           capture_output=True, text=True, check=True).stdout.split()
    bad = 0
    for n in names:
        if not re.search(r'\.(cu|cuh|hpp|h|cpp)$', n) or '/hip/' in n or n.endswith('cuda_runtime_compat.hpp'):
            continue
        try:
            new = open(f'{repo}/{n}').read()
        except FileNotFoundError:
            print(f'removed        {n}')
            continue
        old = subprocess.run(['git', '-C', repo, 'show', f'{base}:{n}'], capture_output=True,
                             text=True).stdout
        nv = [l for l in cuda_view(new) if not COMPAT.match(l)]
        ov = cuda_view(old)
        if nv == ov:
            verdict = 'identical'
        elif [l for l in nv if not INC.match(l)] == [l for l in ov if not INC.match(l)] and \
                sorted(l for l in nv if INC.match(l)) == sorted(l for l in ov if INC.match(l)):
            verdict = 'include-order'
        elif [l for l in nv if l.strip()] == [l for l in ov if l.strip()]:
            verdict = 'blank-lines'
        else:
            verdict = 'DIFFERENT'
            bad = 1
        print(f'{verdict:14} {n}')
    sys.exit(bad)


if __name__ == '__main__':
    main()
