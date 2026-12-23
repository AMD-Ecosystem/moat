<!-- Gathered 2026-12-07 for jeff's ruling that release archives bundling ROCm carry the license texts the ROCm SDK wheels omit. Each `<component>/` folder here is what an archive copies into its `licenses/` folder: the texts plus a SOURCE.txt naming the exact source and TheRock's build recipe. Paths below such as `texts/<component>/`, `src/`, `work/`, `therock-9a27442/` and `wheel-10.2.0/` refer to the gathering workspace, which is not kept: `texts/<component>/` is `<component>/` here, and `tools/` holds the libdrm notice generator and its compiled-file list. -->

# License texts for third-party libraries bundled in the ROCm 10.2.0 SDK wheels

Scope: the libraries that rocm-sdk-core 10.2.0 (https://stable.repo.amd.com/rocm/whl-next/) ships in `_rocm_sdk_core/lib/rocm_sysdeps/lib` (Linux) plus `rocm_kpack`, for which neither wheel carries any license file.

- TheRock commit: `9a27442c51d1857d642a0990bdd5de19a55226aa` (from `share/therock/therock_manifest.json` in the wheel; re-read here from the Linux wheel by HTTP range request, `wheel-10.2.0/therock_manifest.json`).
- rocm-systems submodule pin at that commit (gitlink `rocm-systems`, same value in the manifest): `43fa692e568e65a1fb84f2d1c74415b042839f10`.
- Every tarball below was downloaded from the TheRock mirror URL that TheRock pins, and its hash matched TheRock's `URL_HASH`. Each was also downloaded from the original upstream URL that TheRock's comment names ("Originally mirrored from"; zlib from https://www.zlib.net/fossils/ and the GitHub release, because zlib.net only keeps the latest release at its top level), and all seven are byte-identical to the mirror copies (sha256 below).
- Files under `texts/` are byte-identical copies of the files named (checked with `cmp`), except the two `EXCERPT-*` files (an exact line range of one source file, produced with `sed -n`) and `texts/libdrm/NOTICES-from-source-headers.txt` (verbatim license comments collected by `tools/libdrm_notices.py`, see libdrm).
- Hashes of the TheRock files quoted here were read through `gh api .../contents/<path>?ref=9a27442c...`; copies are in `therock-9a27442/`.

## Summary

| Component | Version | Shipped library (Linux wheel path under `_rocm_sdk_core/`) | SPDX of the shipped library | Files in `texts/<component>/` |
|---|---|---|---|---|
| bzip2 | 1.0.8 | `lib/rocm_sysdeps/lib/librocm_sysdeps_bz2.so` | `bzip2-1.0.6` | `LICENSE` |
| libdrm | 2.4.134 | `lib/rocm_sysdeps/lib/librocm_sysdeps_drm.so.2`, `librocm_sysdeps_drm_amdgpu.so.1`, `lib/rocm_sysdeps/share/libdrm/amdgpu.ids` | `MIT` | `NOTICES-from-source-headers.txt` |
| elfutils | 0.195 | `lib/rocm_sysdeps/lib/librocm_sysdeps_elf.so.1`, `librocm_sysdeps_dw.so.1`, `librocm_sysdeps_asm.so.1` | `LGPL-3.0-or-later OR GPL-2.0-or-later` | `COPYING` (GPLv3 text), `COPYING-LGPLV3`, `COPYING-GPLV2`, `EXCERPT-libelf_elf_begin.c_lines1-29.txt` |
| xz (liblzma) | 5.8.1 | `lib/rocm_sysdeps/lib/librocm_sysdeps_liblzma.so.5` | `0BSD` | `COPYING`, `COPYING.0BSD` |
| numactl (libnuma) | 2.0.19 | `lib/rocm_sysdeps/lib/librocm_sysdeps_numa.so.1` | `LGPL-2.1-only` | `LICENSE.LGPL2.1`, `README.md` |
| zstd | 1.5.7 | `lib/rocm_sysdeps/lib/librocm_sysdeps_zstd.so.1` | `(BSD-3-Clause OR GPL-2.0-only) AND MIT` | `LICENSE`, `COPYING`, `EXCERPT-lib_dictBuilder_divsufsort.c_lines1-25.txt` |
| zlib | 1.3.2 | `lib/rocm_sysdeps/lib/librocm_sysdeps_z.so.1` | `Zlib` | `LICENSE` |
| rocm_kpack | 0.1.0 (rocm-systems `43fa692e`) | `lib/librocm_kpack.so.0` (Windows wheel: `bin/rocm_kpack.dll`) | `MIT` | `LICENSE` |

## bzip2 1.0.8

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/bzip2-1.0.8.tar.gz (original: https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz)
- TheRock pin: `URL_HASH "SHA512=083f5e675d73f3233c7930ebe20425a533feedeaaa9d8cc86831312a6581cefbe6ed0d08d2fa89be81082f2a5abdabca8b3c080bf97218a1bd59dc118a30b9f3"` in `third-party/sysdeps/common/bzip2/CMakeLists.txt` (lines 11-13)
- Tarball sha256: `ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269`
- Build: TheRock compiles `blocksort.c huffman.c crctable.c randtable.c compress.c decompress.c bzlib.c` with its own CMake into `librocm_sysdeps_bz2` (static on Windows).
- SPDX: `bzip2-1.0.6` (the SPDX identifier for this license text; the 1.0.8 text is the same template).
- Files:
  - `texts/bzip2/LICENSE` from `bzip2-1.0.8/LICENSE`, sha256 `c6dbbf828498be844a89eaa3b84adbab3199e342eb5cb2ed2f0d4ba7ec0f38a3`
- Note: the license's conditions bind source redistribution (1) and altered source (3); there is no binary-notice clause, so shipping the text is courtesy plus good practice.

## libdrm 2.4.134

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/libdrm-libdrm-2.4.134.tar.bz2 (original: https://gitlab.freedesktop.org/mesa/libdrm/-/archive/libdrm-2.4.134/libdrm-libdrm-2.4.134.tar.bz2)
- TheRock pin: `URL_HASH "SHA256=D77E5AF336B6491F9E2427378244912EF5295C3C034AF76846C0FCFFE2EB869C"` in `third-party/sysdeps/linux/libdrm/CMakeLists.txt` (lines 11-13)
- Tarball sha256: `d77e5af336b6491f9e2427378244912ef5295c3c034af76846c0fcffe2eb869c`
- Build: meson with `-Damdgpu=enabled -Dintel=disabled -Dnouveau=disabled -Dradeon=disabled -Dvmwgfx=disabled -Dman-pages=disabled`. Before building, TheRock's `inline_amdgpu_ids.sh` replaces `amdgpu/amdgpu_asic_id.c` with a generated table built from `data/amdgpu.ids`; `data/amdgpu.ids` is also installed as `share/libdrm/amdgpu.ids` and is in the core wheel.
- SPDX: `MIT` (`meson.build`: `license : 'MIT'`; every compiled file carries an MIT/X11-style notice, several with the "(including the next paragraph)" variant).
- The release has no LICENSE or COPYING file at all. `texts/libdrm/NOTICES-from-source-headers.txt` therefore holds, verbatim, the leading license comment of each source and header file compiled into the two libraries (the `#include "..."` closure of the meson source lists in `meson.build` line 260 and `amdgpu/meson.build`), grouped where identical (21 distinct blocks). Compiled-file list: `data/rocm-licenses/tools/libdrm_compiled_files.txt`. Generator: `data/rocm-licenses/tools/libdrm_notices.py` (both kept outside this folder, because release packaging copies every subfolder here into `licenses/`), run as `python -I tools/libdrm_notices.py src/libdrm/x/libdrm-libdrm-2.4.134 texts/libdrm/NOTICES-from-source-headers.txt work/libdrm_compiled_files.txt`.
  - `texts/libdrm/NOTICES-from-source-headers.txt`, sha256 `ef4ad4232b5fb65e5241c1f7feb213cc4fc861be0314951aa7dc7384fc9f6da2` (UTF-8: some upstream headers use the copyright sign)
  - Copyright holders covered: Precision Insight; VA Linux Systems; Tungsten Graphics; Dave Airlie; Jakob Bornecrantz; Red Hat; Intel; NVIDIA; Advanced Micro Devices.
- `data/amdgpu.ids` has no license header of its own.

## elfutils 0.195 (libelf, libdw, libasm)

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/elfutils-0.195.tar.bz2 (original: https://sourceware.org/elfutils/ftp/0.195/elfutils-0.195.tar.bz2)
- TheRock pin: `URL_HASH "SHA512=e1e1fdf4f7f72bf520deb0103bb8fd208dc247bab14af100c6fb56d38c0ef6c6d54ff5bd15b84e4f70e2b2ea481e5999fea2842360f8932a861122df79b5fc8f"` in `third-party/sysdeps/linux/elfutils/CMakeLists.txt` (lines 11-13)
- Tarball sha256: `37629fdf7f1f3dc2818e138fca2b8094177d6c2d0f701d3bb650a561218dc026`
- SPDX: `LGPL-3.0-or-later OR GPL-2.0-or-later` for all three libraries. Source of that statement: the header of every libelf/libdw/libasm file (checked `libelf/elf_begin.c`, `libelf/libelf.h`, `libdw/dwarf_begin.c`, `libasm/asm_begin.c`) and `config/elfutils.spec.in` (`License: GPLv2+ or LGPLv3+` for the libs and libelf packages). The tarball has no plain-text file that states the dual license, so the header is included as an excerpt.
- Why three texts: the GPLv2+ option needs `COPYING-GPLV2`; the LGPLv3+ option needs `COPYING-LGPLV3` and also the GPLv3 text, because LGPLv3 incorporates GPLv3 and its section 4(b) requires accompanying the work with "a copy of the GNU GPL and this license document". In elfutils, `COPYING` is the GPLv3 text.
- Files:
  - `texts/elfutils/COPYING` from `elfutils-0.195/COPYING` (GPL-3.0 text), sha256 `8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903`
  - `texts/elfutils/COPYING-LGPLV3` from `elfutils-0.195/COPYING-LGPLV3`, sha256 `da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768`
  - `texts/elfutils/COPYING-GPLV2` from `elfutils-0.195/COPYING-GPLV2`, sha256 `8177f97513213526df2cf6184d8ff986c675afb514d4e68a404010521b880643`
  - `texts/elfutils/EXCERPT-libelf_elf_begin.c_lines1-29.txt` = lines 1-29 of `elfutils-0.195/libelf/elf_begin.c` (copyright and dual-license grant), sha256 `c0f4e1de641781fcbbf0b6239075218ac1d2b64b94075bbd40d4792cd53dcd58`
- TheRock modifies the source before building (`third-party/sysdeps/linux/elfutils/patch_source.sh`: renames symbol versions `ELFUTILS_*` to `AMDROCM_SYSDEPS_1.0_ELFUTILS_*` in `*.map`, `*.c` and `configure`, and renames the libraries to `librocm_sysdeps_{elf,dw,asm}` in the `Makefile.in` files). Under either license the shipped binaries are a modified version, and the source obligation (corresponding source or a written offer) applies in addition to the texts.

## xz 5.8.1 (liblzma)

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/xz-5.8.1.tar.bz2 (original: https://github.com/tukaani-project/xz/releases/download/v5.8.1/xz-5.8.1.tar.bz2)
- TheRock pin: `URL_HASH SHA256=5965c692c4c8800cd4b33ce6d0f6ac9ac9d6ab227b17c512b6561bce4f08d47e` in `third-party/sysdeps/common/liblzma/CMakeLists.txt` (URL line 10, hash line 14)
- Tarball sha256: `5965c692c4c8800cd4b33ce6d0f6ac9ac9d6ab227b17c512b6561bce4f08d47e`
- SPDX: `0BSD`. `COPYING` says "liblzma is under the BSD Zero Clause License (0BSD)"; all 189 SPDX tags in `src/liblzma` and `src/common` are `0BSD`. Only liblzma is shipped (no xz tools, so none of the GPL/LGPL parts named in `COPYING`).
- Files:
  - `texts/xz/COPYING` from `xz-5.8.1/COPYING`, sha256 `616a3ad264ce29b8f1cb97e53037b139d406899ca8d1f799651e17bfa09830b8`
  - `texts/xz/COPYING.0BSD` from `xz-5.8.1/COPYING.0BSD`, sha256 `0b01625d853911cd0e2e088dcfb743261034a091bb379246cb25a14cc4c74bf1`
- Note: 0BSD requires no notice; `COPYING` suggests "Copyright (C) The XZ Utils authors and contributors" if one is wanted.

## numactl 2.0.19 (libnuma)

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/numactl-2.0.19.tar.gz (original: https://github.com/numactl/numactl/releases/download/v2.0.19/numactl-2.0.19.tar.gz)
- TheRock pin: `URL_HASH "SHA256=f2672a0381cb59196e9c246bf8bcc43d5568bc457700a697f1a1df762b9af884"` in `third-party/sysdeps/linux/numactl/CMakeLists.txt` (lines 11-13)
- Tarball sha256: `f2672a0381cb59196e9c246bf8bcc43d5568bc457700a697f1a1df762b9af884`
- SPDX: `LGPL-2.1-only`. `README.md` lines 25-31: "`libnuma` is under the GNU Lesser General Public License, v2.1." The headers of `libnuma.c`, `syscall.c`, `distance.c`, `affinity.c` and `numa.h` grant "version 2.1." with no "or later" (`sysfs.c`, `rtnetlink.c` have no license header). Only libnuma is shipped (the GPL-2.0 `numactl` program and demos are not).
- Files:
  - `texts/numactl/LICENSE.LGPL2.1` from `numactl-2.0.19/LICENSE.LGPL2.1`, sha256 `dc626520dcd53a22f727af3ee42c770e56c97a64fe3adb063799d8ab032fe551`
  - `texts/numactl/README.md` from `numactl-2.0.19/README.md` (license statement, lines 25-31), sha256 `56ea0c5b6cc2634a2b4b646c7dfb208ffc716755733c266efdd0dfdddda91af5`
- TheRock modifies the source (`third-party/sysdeps/linux/numactl/patch_source.sh`: renames `libnuma.la` to `librocm_sysdeps_numa.la` in `Makefile.am`, prefixes the `libnuma_*` symbol versions with `AMDROCM_SYSDEPS_1.0_` in `versions.ldscript` and `*.c`). LGPL-2.1 source obligation applies in addition to the text.

## zstd 1.5.7

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/zstd-1.5.7.tar.gz (original: https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz)
- TheRock pin: `URL_HASH "SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3"` in `third-party/sysdeps/common/zstd/CMakeLists.txt` (lines 11-13)
- Tarball sha256: `eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3`
- Build: `build/cmake` with `-DZSTD_LEGACY_SUPPORT=OFF -DZSTD_BUILD_PROGRAMS=OFF`; `ZSTD_BUILD_DICTBUILDER` keeps its default `ON` (and TheRock exports the ZDICT API with `-DZDICTLIB_VISIBLE=default`), so `lib/dictBuilder/divsufsort.c` is compiled into libzstd.
- SPDX: `(BSD-3-Clause OR GPL-2.0-only) AND MIT`. `README.md`: "Zstandard is dual-licensed under BSD OR GPLv2"; every library file except `lib/dictBuilder/divsufsort.{c,h}` carries that dual header. divsufsort is MIT, "Copyright (c) 2003-2008 Yuta Mori", and its notice "shall be included in all copies or substantial portions of the Software".
- Files:
  - `texts/zstd/LICENSE` from `zstd-1.5.7/LICENSE` (BSD-3-Clause), sha256 `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8`
  - `texts/zstd/COPYING` from `zstd-1.5.7/COPYING` (GPL-2.0 text, the other option of the dual license), sha256 `f9c375a1be4a41f7b70301dd83c91cb89e41567478859b77eef375a52d782505`
  - `texts/zstd/EXCERPT-lib_dictBuilder_divsufsort.c_lines1-25.txt` = lines 1-25 of `zstd-1.5.7/lib/dictBuilder/divsufsort.c`, sha256 `49ea9487741f926c49d0e6a4da9ffde7e315d413f5f823830acd743fdedb2afa`
- A redistributor choosing the BSD option needs `LICENSE` (binary redistribution must reproduce it) plus the divsufsort notice; `COPYING` is optional under that choice.

## zlib 1.3.2

- URL pinned: https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/zlib-1.3.2.tar.gz (original named by TheRock: https://www.zlib.net/zlib-1.3.2.tar.gz, now 404; same bytes at https://www.zlib.net/fossils/zlib-1.3.2.tar.gz and https://github.com/madler/zlib/releases/download/v1.3.2/zlib-1.3.2.tar.gz)
- TheRock pin: `URL_HASH "SHA256=bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16"` in `third-party/sysdeps/common/zlib/CMakeLists.txt` (lines 11-13)
- Tarball sha256: `bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16`
- SPDX: `Zlib`. `LICENSE` is identical in content to the "Copyright notice" section of `README` (lines 82-103); README adds that the library "does not include third-party code".
- Files:
  - `texts/zlib/LICENSE` from `zlib-1.3.2/LICENSE`, sha256 `e32ff4e00d9d94930537635291da39e7e612703334bf6fde8c7f1686fe8a45a2` ("(C) 1995-2026 Jean-loup Gailly and Mark Adler")

## rocm_kpack (AMD)

- Source: `ROCm/rocm-systems` at `43fa692e568e65a1fb84f2d1c74415b042839f10`, directory `shared/kpack` (project `rocm-kpack` VERSION 0.1.0). Pinned by the TheRock submodule gitlink `rocm-systems` (also in the wheel's manifest); built by `core/CMakeLists.txt` lines 30-53 (`EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/kpack"`), packaged by `core/artifact-core-kpack.toml` (components dbg, dev, lib).
- Downloaded: https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/kpack/LICENSE; `git hash-object` = `0c29e7606e44cc4070b8aec95ab202a41b647deb`, matching the tree entry at that commit.
- SPDX: `MIT` (`LICENSE`; sources carry `SPDX-License-Identifier: MIT`, "Copyright (c) 2025 Advanced Micro Devices, Inc.").
- Files:
  - `texts/rocm_kpack/LICENSE` from `shared/kpack/LICENSE`, sha256 `e071e8c7d920817b6415f4b87c115c6aefafe137e36843b3723f28dde5f484c3`
- kpack's CMake has no install rule for `LICENSE` (at the 10.2.0 pin and at rocm-systems `b5d77dc6`, the pin at TheRock main), which is why the wheels carry none.
- Compiled-in dependency: msgpack-cxx 7.0.0 (header-only, `third-party/msgpack-cxx/CMakeLists.txt`, SHA256 `7504b7af7e7b9002ce529d4f941e1b7fb1fb435768780ce7da4abaac79bb156f`), BSL-1.0. BSL-1.0 waives the notice requirement for machine-executable object code, so no text is required for it. zstd is a runtime (shared) dependency, covered above.

## hip (AMD HIP runtime and hiprtc; Windows gap)

- Source: `ROCm/rocm-systems` at `43fa692e568e65a1fb84f2d1c74415b042839f10`, `projects/hip/LICENSE.md` (`git hash-object` `4d43ac8700191c7a688e99ca2a25685963a61bb2`, matching the tree entry; `projects/clr/LICENSE.md` at that commit is byte-identical). Pinned by the TheRock submodule gitlink `rocm-systems`.
- Downloaded: https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/hip/LICENSE.md
- SPDX: `MIT`.
- Files:
  - `hip/LICENSE.md` from `projects/hip/LICENSE.md`, sha256 `b185aaa652b0bf066c37a0d6314ce4bf4521e4a3c9bf46edd2f6a777ac522223`
- The Linux 10.2.0 devel wheel already carries the identical file as `share/doc/hip/LICENSE.md` (same sha256), so on Linux the SDK's own folder is copied first and this one is not used. The Windows 10.2.0 SDK has no `share/doc/hip` at all (its devel `share/doc` lists amd_comgr, half, hipblas, hipblas-common, hipblaslt, hipcc, hipcub, hipdnn_frontend, hipfft, hiprand, hipsolver, hipsparse, miopen-hip, rocblas, rocdecode, rocfft, rocm-cmake, rocm-core, rocprim, rocrand, rocsolver, rocsparse, rocthrust), while Windows archives bundle `amdhip64_7.dll`, `hiprtc0717.dll` and `hiprtc-builtins0717.dll` (mumax3-3.12 Windows round, 2026-12-08). Added 2026-12-08 under the same ruling.

## NOTICES.txt (ROCm SDK notices file; Windows gap)

- Source: the Linux `rocm-sdk-devel` 10.2.0 wheel, `_rocm_sdk_devel/share/doc/NOTICES.txt` (its `therock_manifest.json` names TheRock `9a27442c51d1857d642a0990bdd5de19a55226aa`), copied 2026-12-17 from three separate installs with the same sha256. The wheel's RECORD lists the file without a hash.
- Files:
  - `NOTICES.txt` (top level of this folder, not a component folder), sha256 `52d2c9ea42f14953ba8383c373a41fba2d7d841dd0c2ca2e5a67833dba948b4c`, 40897 bytes. It is ROCgdb's `gdb/NOTICES.txt` (finding 1 below).
- The Windows 10.2.0 SDK ships no `share/doc/NOTICES.txt`. jeff ruled 2026-12-17 that Windows release archives take this copy, so they carry the same notices file as the Linux archives. On Linux the SDK's own file is copied first; tools that copy only the subfolders of this directory (mumax3's `ROCM_EXTRA_LICENSES`, catboost's Linux `cli`) ignore it.

## Discrepancies and findings

1. `share/doc/NOTICES.txt` line 788 ("zlib 1.2.11") is not about the sysdeps zlib. (The file is not in the core wheel, whose filter drops `doc` components; it comes with the rocgdb `doc` component, which the devel wheel carries.) That file is ROCgdb's `gdb/NOTICES.txt` (ROCm/rocgdb at the manifest pin `1326d1cb924108c6d8768915bf02c51496e595b4`, 808 lines, sha256 `52d2c9ea42f14953ba8383c373a41fba2d7d841dd0c2ca2e5a67833dba948b4c`), copied to `share/doc/` by TheRock's `debug-tools/rocgdb/CMakeLists.txt` line 362. It describes the zlib copy inside the gdb/binutils tree, whose own `zlib/zlib.h` at that pin says 1.2.12, not 1.2.11. The zlib TheRock builds and ships in `rocm_sysdeps` is 1.3.2. So NOTICES.txt names the wrong version even for ROCgdb's copy, and nothing documents the shipped zlib 1.3.2.
2. The Linux rocm-sdk-core 10.2.0 wheel contains no license file for any `rocm_sysdeps` library and none for kpack (file list: `wheel-10.2.0/linux_core_filelist.txt`; the only license files are for amd_comgr, hipcc, aqlprofile, rocminfo, rocprofiler-register, rocr, roctracer and amdsmi). `lib/rocm_sysdeps/share/doc` does not exist in the core wheel; the expat and mpfr docs can only come from the devel wheel's `_devel.tar` (the devel wheel takes every component except `test`; the 3.3 GB tar was not opened here). Cause: `core_artifact_filter()` in `build_tools/build_python_packages.py` selects only the `lib` and `run` components (main adds `sys`), never `doc`; and the core `sysdeps` artifact (`third-party/sysdeps/linux/artifact.toml`) declares no `doc` entries at all, while none of the core sysdeps recipes installs a license file.
3. The Windows rocm-sdk-core 10.2.0 wheel likewise ships `bin/rocm_kpack.dll`, `lib/rocm_sysdeps/bin/rocm_sysdeps_va.dll`, `rocm_sysdeps_va_win32.dll` and `vaon12_drv_video.dll` (libva, Mesa) with no license file. On Windows TheRock builds bzip2, zlib, zstd and liblzma as static libraries (not checked here which DLLs embed them).
4. The Linux core wheel also ships, with no license file, sysdeps outside the eight components above: `libiberty.so.0` (libiberty), `librocm_sysdeps_cap.so.2` / `psx.so.2` (libcap), `blkid.so.1` / `mount.so.1` (util-linux), `expat.so.1` and `bin/xmlwf` (expat), `formw/menuw/ncursesw/panelw.so.6` and `bin/{tic,infocmp,tput,...}` (ncurses), `gmp.so.10` (GMP), `mpfr.so.6` (MPFR), `mnl.so.0` (libmnl), `nl_*.so.200` (libnl), `sqlite3.so` (SQLite), `va.so.2` / `va-drm.so.2` (libva), `gallium_drv_video.so` (Mesa). If our archives bundle any of these, they need the same treatment.
5. All seven TheRock mirror tarballs are byte-identical to the upstream originals.
6. The core wheel's file names are the TheRock-private ones (`librocm_sysdeps_<name>.so.N`), not `libbz2.so` etc.
7. For the copyleft components (elfutils, numactl; plus libiberty, util-linux, GMP, MPFR, libnl, libmnl if bundled) license texts alone do not satisfy the license: binary redistribution also needs the corresponding source (TheRock's mirror tarball plus TheRock's patch scripts at the commit) or a written offer. TheRock PR #10387 lists this as an open question for AMD's own license review ("that the public TheRock sources and the mirrored source tarballs satisfy the GPL and LGPL source requirements").

## Existing TheRock reports (duplicate search, 2026-12-07)

Searched ROCm/TheRock issues and PRs (open and closed) for license, licence, LICENSE files, license texts, license review, third party notices, THIRD_PARTY, copyleft, GPL, LGPL, written offer, corresponding source, sbom, attribution, doc component, share/doc, rocm-sdk-core license, kpack license, copyright notices. No issue or PR reports missing license texts for the core sysdeps (bzip2, libdrm, elfutils, xz, numactl, zstd, zlib) or for rocm_kpack in the Python wheels. Related items:

- https://github.com/ROCm/TheRock/pull/10387 (merged 2026-12-03): ships LTTng sysdeps (userspace-rcu, lttng-ust, lttng-tools, popt, libxml2, TraceLogging) with `doc` components holding their license texts in `lib/rocm_sysdeps/share/doc/<name>/` for the native `amdrocm-sysdeps` package; notes the package's License field was `MIT` "though the package already held GPL and LGPL code". Does not touch the core sysdeps or the Python wheels.
- https://github.com/ROCm/TheRock/pull/6750 (merged 2026-12-01): added those LTTng sysdeps, kept out of packages pending license review.
- https://github.com/ROCm/TheRock/pull/9699 (merged 2026-11-04): ships rocprofiler-compute and rocprofiler-systems licenses in the rocm-profiler wheel by letting its filter take the `doc` component. Same class of fix, for a different wheel.
- https://github.com/ROCm/TheRock/pull/9476 (merged), https://github.com/ROCm/TheRock/pull/9620 (merged), https://github.com/ROCm/TheRock/pull/10381 (merged), https://github.com/ROCm/TheRock/pull/9619 (open): `share/doc` / `doc` component packaging for hipkernelprovider, hipBLASLt and MIOpen providers.
- https://github.com/ROCm/TheRock/issues/4318 (closed 2026-04-02): corresponding source for librocprof-trace-decoder.so; different component.

## Status at TheRock main (`1e34a68c812f9dba8cf978a0a55add92e3e97b48`, 2026-12-07)

Still current. At main: the seven core sysdeps pin the same versions and hashes; none of their recipes installs a license; `third-party/sysdeps/linux/artifact.toml` is unchanged (no `doc` entries for the core `sysdeps` artifact); `core/artifact-core-kpack.toml` is unchanged (dbg, dev, lib) and kpack's CMake still installs no `LICENSE`; `core_artifact_filter()` takes `lib`, `run` and `sys`, still not `doc`. Copies: `therock-main/`.
