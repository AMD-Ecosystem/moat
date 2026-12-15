"""Collect the leading license comment of every libdrm source file that is
compiled into libdrm.so and libdrm_amdgpu.so (following quoted #include
directives inside the source tree), and print them verbatim, grouped by
identical text.

Usage: python -I libdrm_notices.py <libdrm source root> <out file> <list file>
"""
import os
import re
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2]
LIST = sys.argv[3]

SEEDS = {
    "libdrm.so.2": ["xf86drm.c", "xf86drmHash.c", "xf86drmRandom.c", "xf86drmSL.c", "xf86drmMode.c"],
    "libdrm_amdgpu.so.1": [
        "amdgpu/amdgpu_asic_id.c", "amdgpu/amdgpu_bo.c", "amdgpu/amdgpu_cs.c",
        "amdgpu/amdgpu_device.c", "amdgpu/amdgpu_gpu_info.c", "amdgpu/amdgpu_vamgr.c",
        "amdgpu/amdgpu_vm.c", "amdgpu/handle_table.c", "amdgpu/amdgpu_userq.c",
    ],
}
# meson include_directories: inc_root ('.'), inc_drm ('include/drm'), plus the
# including file's own directory.
SEARCH = [".", "include/drm"]
INC = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def resolve(name, from_dir):
    for d in [from_dir] + SEARCH:
        p = os.path.normpath(os.path.join(d, name)).replace("\\", "/")
        if os.path.isfile(os.path.join(ROOT, p)):
            return p
    return None


def closure(seeds):
    seen, todo = [], list(seeds)
    while todo:
        f = todo.pop(0)
        if f in seen:
            continue
        seen.append(f)
        with open(os.path.join(ROOT, f), encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        for inc in INC.findall(text):
            r = resolve(inc, os.path.dirname(f))
            if r and r not in seen:
                todo.append(r)
    return seen


def leading_comment(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace", newline="") as fh:
        text = fh.read()
    # The first /* ... */ block that mentions a copyright.
    for m in re.finditer(r"/\*.*?\*/", text, re.S):
        block = m.group(0)
        if re.search(r"copyright|SPDX", block, re.I):
            return block
    return None


groups = {}
order = []
per_lib = {}
for lib, seeds in SEEDS.items():
    files = closure(seeds)
    per_lib[lib] = files
    for f in files:
        c = leading_comment(f)
        key = c if c is not None else "(no license comment in file)"
        if key not in groups:
            groups[key] = []
            order.append(key)
        if f not in groups[key]:
            groups[key].append(f)

with open(LIST, "w", encoding="utf-8", newline="\n") as fh:
    for lib, files in per_lib.items():
        fh.write(f"{lib}:\n")
        for f in sorted(files):
            fh.write(f"  {f}\n")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(
        "libdrm 2.4.134 ships no LICENSE or COPYING file; its meson.build declares\n"
        "license 'MIT' and each source file carries its own notice. Below, verbatim,\n"
        "is the leading license comment of every source and header file in the\n"
        "libdrm-libdrm-2.4.134 release that is compiled into libdrm.so.2 and\n"
        "libdrm_amdgpu.so.1 (meson options -Damdgpu=enabled, intel, nouveau,\n"
        "radeon and vmwgfx disabled), grouped where the text is identical.\n"
    )
    for key in order:
        files = groups[key]
        fh.write("\n" + "=" * 72 + "\n")
        fh.write("From: " + ", ".join(files) + "\n")
        fh.write("=" * 72 + "\n")
        fh.write(key.replace("\r\n", "\n") + "\n")
