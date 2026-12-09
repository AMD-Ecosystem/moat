# mumax3-3.12 notes

Release line of the `mumax3` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v3.12` on https://github.com/AMD-Ecosystem/mumax3 copies tag `v3.12` (`upstream_tag`), and the port lives
on `release/3.12.amd0`. The port is the `mumax3` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v3.12`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (linux-gfx90a, planner)

Plan: `plan.md`. Replay of the dev line = one commit: `moat-port` is `a76378a3` on `3fe3d41f` (= `v3.12` + one `bench/gpus.txt` line). `git cherry-pick a76378a3` onto `v3.12` is clean; the result differs from `a76378a3` only in `bench/gpus.txt`.

Measured on TheRock ROCm 10.1.0 (HIP 7.16), MI250X gfx90a, Go 1.22.12, on a local trial replay (nothing pushed):

- The dev line's committed amdgcnspirv images (made by ROCm 7.2.1 hipcc) are not usable under ROCm 10.1: each finalizes to an ELF with a 4,294,969,734-byte `.rodata`. Read back with 10.1 `amd-llvm-spirv -r`, the image declares `@llvm.embedded.module = internal constant [4294967295 x i8] zeroinitializer`; 10.1 hipcc emits `[0 x i8]`. Standalone `hipModuleLoadData` of the committed madd2 image: 57.9 s, 12.7 GB RSS, 4,240 MiB device memory, 8.1 GB comgr cache entry; 10.1-built image: 0.26 s, 144 MiB. mumax3 `./cuda/` tests 169 s vs 0.95 s after regeneration; standardproblem4 stalled (killed after 12 min) vs PASS in 10.2 s. Registered `comgr-spirv-old-embedded-module-4gib-rodata` (deferred.json).
- Regenerating with 10.1 hipcc: `cd cuda && rm -f *_wrapper_hip.go && make wrappers BACKEND=hip` (65 wrappers, 5 s), test module: `cd cuda/cu/testdata && hipcc --genco --offload-arch=amdgcnspirv -include hip/hip_runtime.h testmodule.cu -o testmodule_amdgcnspirv.co`. Then `./cuda/` ok, `./cuda/cu/` 12/12, `./cuda/cufft/` ok, SP4 m=(-0.98461187, 0.12604600, 0.04326894) PASS, SP5 mx/my/mz=(-0.23488347, -0.09453283, 0.02296199) PASS.
- TheRock build flags (no /opt/rocm): `R=$(rocm-sdk path --root)`; `CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__" CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" go install -tags hip github.com/mumax/3/...`.
- Run GPU work with a job-local `AMD_COMGR_CACHE_DIR`: stale images write 4 GiB cache entries, and the host's shared `~/.cache/comgr` took 32 of them (128 GB) before they were deleted.
- `httpfs` tests bind fixed port 12345; on a shared host they fail with `address already in use` (environment).

Dev-line impact (for the `mumax3` project, not acted on here): its committed images on frozen `moat-port` (open PR mumax/3#400) hit this on any ROCm 10.x runtime, and its windows-gfx1101/gfx1201 readings on TheRock 7.14 (~100-136 s and 100-150 GB per kernel, recorded as cold JIT) match the same signature.

## Lesson for cuda-to-rocm: embedded amdgcnspirv images are tied to the producing toolchain

A project that ships prebuilt generic SPIR-V (`--offload-arch=amdgcnspirv`) images, the AMD analog of embedding PTX, cannot assume forward compatibility across ROCm releases. Images built by ROCm 7.2.1 hipcc declare `@llvm.embedded.module` as a `[4294967295 x i8]` array when read by ROCm 10.1 tooling, and the 10.1 runtime finalizes them into a 4 GiB `.rodata`: about a minute, ~13 GB host RAM and 4 GiB device memory per module load, plus a 4 GiB comgr cache entry. The symptom looks like a hang or very slow "first JIT". Check with `clang-offload-bundler --unbundle --targets=hip-spirv64-amd-amdhsa--amdgcnspirv`, `amd-llvm-spirv -r`, `llvm-dis`, then grep `llvm.embedded.module`. Regenerate the images with the toolchain whose runtime will load them, and ship that runtime with any binary release.

## Porter round 2026-12-04 (linux-gfx1100, porter)

Host: Radeon Pro W7800 48GB (gfx1100), Ubuntu 24.04, gcc 13.3, Go 1.22.12 (job-local tarball), TheRock `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx1100==10.2.0` in the job venv (HIP 7.17, hipcc AMD clang 24.0.0git). Job-local `AMD_COMGR_CACHE_DIR`.

Fork `release/3.12.amd0` now (pushed, `head_sha` advanced to `2a689d11`):

```
2a689d11 [ROCm] README: name the ROCm version the HIP images need
b765e130 [ROCm] Regenerate the HIP kernel images with ROCm 10.2
4190e7f2 [ROCm] Add AMD GPU support via the HIP backend   (cherry-pick -x of a76378a3)
49fbeb0b Merge branch '3.12'   (= v3.12 = mirror-v3.12)
```

- Strategy step 1 (replay): `git cherry-pick -x a76378a3` clean; `git diff a76378a3 4190e7f2 --stat` = `bench/gpus.txt | 1 -` only. Author and message kept.
- Before regenerating, the replayed ROCm 7.2.1 images on ROCm 10.2 / gfx1100: `go test -tags hip ./cuda/cu/` ok in 49.6 s with an 8.1 GB comgr cache. Risk 1 holds on 10.2 and on wave32, not only 10.1 / gfx90a.
- Strategy step 2 (regenerate): `cd cuda && rm -f *_wrapper_hip.go && make wrappers BACKEND=hip HIPCC=$R/bin/hipcc` (65 wrappers) and `cd cuda/cu/testdata && hipcc --genco --offload-arch=amdgcnspirv -include hip/hip_runtime.h testmodule.cu -o testmodule_amdgcnspirv.co`. 66 files changed, all `//go:build hip` or the HIP test module; the CUDA build sees none of them.
- Build: `R=$(rocm-sdk path --root); CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__" CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" GOFLAGS=-mod=mod go install -tags hip github.com/mumax/3/...` exit 0. Risk 2 checked: ROCm 10.2 headers still declare every deprecated context API and `hipMemAllocHost` (deprecation warnings only).
- Tests at `2a689d11` (same compiled output as `b765e130`):
  - `go test -tags hip -count=1 ./cuda/ ./cuda/cu/ ./cuda/cufft/ ./data/...`: 8/8 (0.60 s), 12/12 (0.52 s), FFT1D, data ok.
  - `./httpfs/` ok, `./script/` ok (port 12345 was free this time). `./gui/` fails to build under `go test` vet: `gui/range.go:16:9: fmt.Sprintf format %v reads arg #5, but call has 4 args`. Upstream bug in v3.12, `gui/` untouched by the port; not ours.
  - standardproblem4 PASS 9.8 s, m = (-0.98461193, 0.12604561, 0.04326905); first block (0.96696639, 0.12527955, 0). standardproblem5 PASS 8.3 s, mx/my/mz = (-0.23488352, -0.09453281, 0.02296199). `mumax3 -vet *.mx3` 176/176 OK.
  - Full suite (`mumax3 -paranoid=false -f -http "" *.go *.mx3` in `test/`, 791 s): 180 OK, 1 failed: `savefile.mx3`, only because I passed `-o <dir>` and the script loads `savefile.out/ovf1t.ovf` by relative path. Rerun alone with the default output dir: exit 0, 15 OK. So 181/181.
  - `bench/bench.mx3` exit 0, 186 s; peak 6.38e8 cell-updates/s at 1,048,576 cells (`benchmark.txt` columns N, N*evals/wall, t/eval).
  - comgr cache after everything: 1.5 MB.
- Reverse compatibility (plan Risk 2's untested case): the same binary run against the base env's ROCm 10.1 runtime (`LD_LIBRARY_PATH=<10.1 sdk>/lib`, binary has RUNPATH so it is overridden; boot line `HIP Driver 7.16`): `./cuda/cu` test binary PASS, standardproblem4 PASS with all OK, comgr cache 1 MB. So 10.2-built images finalize fine on a 10.1 runtime. Older runtimes (7.x) untested.
- Docs (porter step 7): the README "Build for AMD GPUs" section already came with the replay. Its line "ROCm 7.2 or newer is recommended" no longer matched the committed images, so `2a689d11` changes it to "ROCm 10.1 or newer, since the committed kernel images are built with ROCm 10.2". This is a release-line-only text change; the dev line's README is unchanged (its images are the 7.2.1 ones).
- `jargon.py --port mumax3-3.12` clean; `prose.py` clean on both new commit bodies. Pushed with an explicit `https://github.com/AMD-Ecosystem/mumax3` URL (the job guard refuses `git push origin` by name).
- `surface.json`: every component `covered` except the two release archives, which are `owed` (below).

### Stopped at strategy step 3 (release scripts): waits on jeff

Plan step 3 / commit 3 (`deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`) is not done, deliberately. What those scripts produce and bundle is exactly what the open questions decide:

- Q1 (archive or wheel): whether the scripts build `.tar.gz`/`.zip` archives only, or also a `py3-none-<platform>` wheel; this sets the output format and naming.
- Q2 (what the archives bundle): full ROCm user-space runtime (amdhip64, amd_comgr, hipfft/rocfft, hiprand/rocrand and their TheRock deps) vs. only the FFT/RAND libraries with an installed ROCm required. This is the core of the Linux script (`lib/` contents, rpath) and decides the Windows DLL set. The 10.1-runtime result above is new input for Q2: a newer user-installed runtime than the image builder works at least one release back; it does not show 7.x works.
- Q3 (version string) decides whether the scripts or `engine/engine.go` stamp `+rocm10.2.0`; left at `"mumax 3.12"` until ruled.
- Q4 (binary-distribution licence) gates publishing, not writing the scripts, but the ROCm notices the archive carries follow from Q2.

Also not done, and why:

- Windows build/run on this line: no Windows host here, and the Windows archive shape waits on Q1/Q2. The Windows gate is still owed for validation.
- CUDA no-regression compile with real nvcc: this host has no nvcc. Commit 1 is byte-identical to the dev line's `a76378a3` in every non-`bench/` file, and commits 2 and 3 change only `//go:build hip` files, the HIP test module and README, so the CUDA build compiles exactly the dev line's CUDA tree. Still owed per standing practice on an nvcc host: `cd cuda && make realclean && make CUDA_CC=90 && cd .. && go install github.com/mumax/3/...`.

State: left at `porting` with the work lock held by linux-gfx1100, not `ported`, because the plan's change list is incomplete until step 3 lands. Once jeff answers Q1-Q3, the next porter round (any Linux host; `set-state mumax3-3.12 <platform> porting` re-stamps the lock) writes the release scripts, builds the Linux archive, runs the artifact gate from the extracted archive with no ROCm on `LD_LIBRARY_PATH`, then sets `ported`. If jeff prefers review of the source port to start now with the archives owed, a person can rule that and the lock can be released then.

## Release ruling 2026-12-04: tags and versions carry no ROCm version

jeff, 2026-12-04: a release tag changes only when the source changes; a new ROCm minor never by itself cuts a new release. For this line:
- The tag format is `v{version}-amd{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}` and the briefly recorded `v{version}+rocm.{rev}`). The first release is `v<ver>-amd0`, a later fix release `v<ver>-amd1`, matching the port branch `release/<ver>.amd<rev>`. The ROCm version never goes in the tag.
- The GitHub release title is plain English with no revision: "<Project> <ver> for AMD GPUs"; a fix release adds ", update N".
- Only the wheel/package version names ROCm, and it always carries the port revision: `<ver>+rocm<X.Y>.amd<rev>` (e.g. `+rocm10.2.amd0` for the first release, `+rocm10.2.amd1` for the fix release tagged `-amd1`), never `+rocm10.2.0`. The build stamps `rocm<X.Y>` from the ROCm actually used; `<rev>` is an integer constant in the port's source that a fix release increases. pip orders `rocm10.2.amd0 < rocm10.2.amd1 < rocm10.3.amd0`, every package maps to exactly one tag, and a published file is never replaced by a same-named rebuild (jeff 2026-12-04; main 09e44bae).
- Non-Python artifacts (archives, conda packages) use the same `<ver>+rocm<X.Y>.amd<rev>` string wherever the version appears in the file name.
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the `rocm<X.Y>` part of the wheel's local version label (`+rocm<X.Y>.amd<rev>`, below) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
## Porter round 2026-12-05 (linux-gfx1100, porter): release scripts and Linux archive

Resumed the 2026-12-04 round (its job had stopped; `set-state ... porting` re-stamped the lock). jeff's answers taken (2026-12-04): Q1 release archives only, no wheel; Q2 bundle the whole ROCm user-space runtime on both OSes (Linux rpath `$ORIGIN/lib`, Windows DLLs beside the exe); Q3 `engine.VERSION` stays `"mumax 3.12"`; each archive carries mumax3's LICENSE and the license files of every bundled ROCm component; publishing waits on jeff's license review, so the archives are only built.

Host: Radeon Pro W7800 48GB (gfx1100), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local tarball), job venv with `rocm[libraries,devel,device-all]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` (HIP 7.17, `.info/version` 10.2.0). Job-local `AMD_COMGR_CACHE_DIR`.

Fork `release/3.12.amd0` head now `0a092d9e` (pushed): `0a092d9e [ROCm] Add release scripts for the HIP build` on top of `2a689d11`. One file pair added, `deploy/deploy_linux_hip.bash` and `deploy/deploy_windows_hip.ps1`; no source, image or README change this round.

### What the scripts do

- Same shape as upstream's `deploy_linux.bash` / `deploy_windows.ps1`: run from `deploy/`, output `build/mumax3.12_linux_rocm<maj.min>/` + `.tar.gz` (Windows: `build/mumax3.12_windows_rocm<maj.min>.zip`, zip of the folder contents like upstream), executables `mumax3`, `mumax3-convert`, `mumax3-server`, plus `LICENSE`, `-ldflags "-X main.commitHash=..."`. The ROCm version in the name comes from `<rocm>/.info/version`.
- ROCm root: argument, else `$ROCM_PATH`, else `rocm-sdk path --root`, else `/opt/rocm`.
- Linux bundle = the `ldd` closure of `mumax3` and of rocFFT's out-of-process kernel compiler `lib/rocfft/<ver>/rocfft_rtc_helper`, restricted to files under `<rocm>/lib`, copied with their relative layout (`lib/`, `lib/rocm_sysdeps/lib/`, `lib/rocfft/1.0.41/`) because TheRock libraries find each other through `$ORIGIN`-relative RUNPATHs. Result: amdhip64, amd_comgr, hsa-runtime64, hiprtc, hipfft, rocfft (+ helper), hiprand, rocrand, rocm_kpack, rocprofiler-register, and 8 `rocm_sysdeps` libs (bz2, drm, drm_amdgpu, elf, liblzma, numa, z, zstd). `libhiprtc-builtins` was in a first draft and removed: nothing references it and it is never loaded (LD_DEBUG).
- Device code: TheRock 10.2 keeps rocFFT/rocRAND kernels in per-arch kpack archives (`<sdk>/.kpack/{fft,rand}_lib_<gfx>.kpack`; with `device-all` the full set is in `_rocm_sdk_libraries/.kpack`, while `_rocm_sdk_devel/.kpack` only had the first device package's gfx1100). `librocm_kpack` searches `../.kpack/` and `.kpack/` relative to the library, so the archive carries them in `lib/.kpack/` (Windows: `.kpack\` beside the DLLs, the same `.kpack/` rule). 25 archs x 2 = 50 files: gfx908 gfx90a gfx942 gfx950 gfx1010-1012 gfx1030-1036 gfx1100-1103 gfx1150-1153 gfx1200 gfx1201 gfx1250. The mumax3 kernels themselves need no per-arch files (one generic amdgcnspirv image each).
- Licenses: `licenses/` gets `share/doc/<c>` for hip, rocr, amd_comgr, hipfft, rocfft, hiprand, rocrand, rocprofiler-register, rocm-core, plus `share/doc/NOTICES.txt`. Gap for jeff's license review: the SDK ships no license text for `rocm_kpack` or for the eight `rocm_sysdeps` libraries (zlib's notice is in NOTICES.txt; bzip2, libdrm, elfutils libelf, xz/liblzma, numactl libnuma, zstd are not). The script copies what the SDK ships and does not invent texts.
- Kernel images: both scripts ship the committed images; `REGENERATE=1` (Linux) / `-REGENERATE` (Windows) rebuilds them with the ROCm being bundled. This deviates from the plan's "the Linux script regenerates the images", because regeneration is not reproducible (next section): it would make every archive differ from the tagged tree.
- Windows script: MinGW import libraries via `gendef` + `dlltool` for amdhip64/hipfft/hiprand (the dev line's recipe), DLLs found by walking `objdump -p` imports from `mumax3.exe` plus `amd_comgr*.dll`, `hiprtc-builtins*.dll` and `rocfft_rtc_helper.exe` if the SDK has them. Written, not run: no Windows host here.

### Linux archive and artifact gate

```
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"   # into the job venv
cd deploy && ./deploy_linux_hip.bash                          # 3 min incl. go install; tree stays clean
tar -xzf build/mumax3.12_linux_rocm10.2.tar.gz -C <clean dir>
env -i HOME=<dir> PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=0 <dir>/mumax3.12_linux_rocm10.2/mumax3 -paranoid=false -cache "" -http "" standardproblem4.mx3   # and 5, rk4temperature
```

- Archive at `0a092d9e`: `mumax3.12_linux_rocm10.2.tar.gz`, 193,409,079 bytes, sha256 `a40191ae8b931543024d3d6917c4c6ec88becacafcd25f574eb98064c7c8ec84`; 362 MB extracted (comgr 169 MB, rocFFT and rocRAND most of the rest, kpacks 50 files). Boot line prints `commit hash: 0a092d9e`, `HIP-7.17`, `HIP Driver 7.17`.
- Gate (clean extract, `env -i`, PATH=/usr/bin:/bin, no LD_LIBRARY_PATH or ROCM_PATH, no hipcc/rocminfo on PATH): standardproblem4 all OK, m = (-0.98461193, 0.12604561, 0.04326905), first block (0.96696639, 0.12527956, 0), 13.3 s cold; standardproblem5 all OK, mx/my/mz = (-0.23488352, -0.09453281, 0.02296199), 8.4 s; rk4temperature all OK (exercises hipRAND).
- `ldd` and `LD_DEBUG=libs` on the run: every shared object except glibc (libc, libdl, libm, libpthread, librt, ld-linux), libstdc++ and libgcc_s is loaded from the extract, including those of the 8 `rocfft_rtc_helper` processes rocFFT spawns. `ROCM_KPACK_DEBUG=1`: rocRAND's kernel came from `lib/.kpack/rand_lib_gfx1100.kpack` (3.59 MB code object).
- Full suite run with the extracted archive's binary (`cd test && <extract>/mumax3 -paranoid=false -f -http "" *.go *.mx3`): 181 OK, 0 failed, 742 s.
- Binary-compatibility facts for the container: the executables need GLIBC_2.34 (built here on Ubuntu 24.04: `__libc_start_main`, `pthread_*`, `res_search`); the bundled TheRock libraries need at most GLIBC_2.28 and GLIBCXX_3.4.22. libstdc++ and libgcc_s come from the system.

### What the manylinux_2_28 release container needs (not set up yet)

- Base `quay.io/pypa/manylinux_2_28_x86_64` (AlmaLinux 8, glibc 2.28, gcc-toolset); its gcc is what cgo uses, so the executables drop to <= GLIBC_2.28 and match the bundled libraries.
- Go >= 1.22.4 (go.mod); 1.22.12 tarball works. `git` (for the commit hash), `tar`, `gzip`, `ldd` (glibc), `objdump` (optional checks).
- A Python of the image (`/opt/python/cp312-cp312/bin/python -m venv`) with `rocm[libraries,devel,device-all]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`; `rocm-sdk` on PATH so the script finds the root (or pass it). `device-all` is required, or the archive carries rocFFT/rocRAND kernels only for the archs installed.
- Build from a neutral path (e.g. `/src/mumax3`, venv under `/opt`), because hipcc embeds paths (next section) if anyone regenerates there.
- No GPU is needed to build; the artifact gate (above) then runs on a GPU host from the extracted tarball.

### Generic images embed the build command line (finding; no code change)

- Regenerating the 65 images with the same ROCm 10.2 hipcc in this job's clone changed all 65 wrappers relative to `b765e130`. Cause: hipcc's SPIR-V path adds `-fembed-bitcode=marker`, and each image carries `@llvm.cmdline` with the full cc1 invocation (`-fdebug-compilation-dir=<checkout>/cuda`, `-resource-dir <rocm install>`, host gcc include dirs) plus a `__hip_cuid_<hash>` that hashes the input path and output name. So images differ per checkout path and per host.
- The committed images therefore contain build-host paths: this line's (`b765e130`) contain the earlier job's venv path (`/var/lib/jenkins/fleet/jobs/<job>/venv/...`) and checkout path; the dev line's images in `a76378a3` (open upstream PR mumax/3#400) contain `-fdebug-compilation-dir=/var/lib/jenkins/moat/projects/3/src/cuda`. The jargon scan cannot see this (inside base64 SPIR-V). Question for jeff below.
- Tried `-Xclang -fembed-bitcode=off` (local commit, never pushed, dropped): images became path-independent and byte-reproducible (65/65 identical from a second directory), 2.85 MB -> 2.05 MB, all unit tests, SP4/SP5 and 175/181 of the suite passed, but finalized code was 3.5x slower: 2000 `Steps()` on 256x256 took 12.4 s vs 3.5 s, and `wallclocktime.mx3` failed (Relax overran by 11 ms, 0.111 vs 0.105 +/- 0.005) with every such binary and passed with the old one. The SPIR-V IR was identical apart from the marker, cmdline and cuid; `libamd_comgr` references `llvm.cmdline`, so comgr evidently takes the optimization level from the embedded command line and finalizes without `-O3` when it is missing. Not usable.
- Side observation: an image built by ROCm 10.1 hipcc (default flags), read back with ROCm 10.2 `amd-llvm-spirv`, declares `@llvm.embedded.module` as `[18446744073709551615 x i8]` (the Risk 1 signature, one ROCm step later), yet it loads on the 10.2 runtime in 0.09 s (standalone `hipModuleLoadData` loader, madd2). So the readback signature alone does not predict the 4 GiB finalization; 7.2.1 -> 10.x is the only pair seen to fail. Added to the existing deferred item's evidence here, not as a new item.

### Not done in this round, and why

- Windows archive build and its gate: needs the Windows host (validated there later, per jeff). `surface.json` keeps `artifact:windows-x86_64` owed.
- nvcc CUDA compile check: runs later on the mi355 host (jeff's ruling). This round's only fork change is two new files under `deploy/`, which the CUDA build never reads.
- Dev-line candidate: none. Nothing general was fixed on this line this round (the release scripts are release-line only, and the embed-bitcode change was dropped).

### Questions for jeff

1. Embedded build paths in the committed images (both lines). Options: (a) accept; (b) regenerate this line's images once from neutral paths (e.g. in the manylinux container, checkout at `/src/mumax3`, SDK venv under `/opt`) so they carry no fleet or MOAT path, a generated-files-only commit like `b765e130`; (c) also do that for the dev line in its next fix round, since its images show a `moat` path inside the open upstream PR. Recommendation: (b) when the container exists, and (c).
2. License texts the ROCm SDK does not ship (rocm_kpack, and bzip2, libdrm, libelf, liblzma, libnuma, zstd of `rocm_sysdeps`): source them from TheRock's sources for the license review, or ask the ROCm packaging team to ship them in `share/doc`.

## Lesson for cuda-to-rocm: generic SPIR-V images carry the compile command line, and comgr needs it

(Reference file: platform-limits.md, next to the amdgcnspirv / SPIR-V material.) hipcc `--offload-arch=amdgcnspirv` adds `-fembed-bitcode=marker`, so each image carries `@llvm.cmdline`: the full cc1 invocation with the build directory, the ROCm install path and host include dirs, plus a `__hip_cuid_<hash>` derived from the input path and output name. Images built from the same source and compiler differ between machines and checkouts, and they publish the builder's paths (check with `clang-offload-bundler --unbundle --targets=hip-spirv64-amd-amdhsa--amdgcnspirv`, `amd-llvm-spirv -r`, `llvm-dis`, grep `llvm.cmdline`). Do not strip it with `-Xclang -fembed-bitcode=off`: the image becomes reproducible, but the SPIR-V holds unoptimized IR and comgr reads the optimization level from that command line, so the finalized kernels ran 3.5x slower in one simulation code (identical IR otherwise). To keep paths neutral, build the images from neutral directories instead.

## Review 2026-12-05 (linux-gfx1100, reviewer)

Scope: `mirror-v3.12...release/3.12.amd0` at `0a092d9e` (4 commits: the cherry-pick `4190e7f2` of the reviewed dev-line `a76378a3`, checked identical apart from `bench/gpus.txt`; the image regeneration `b765e130`; README `2a689d11`; release scripts `0a092d9e`). Checked against the 2026-12-04 release ruling: no `+rocm<X.Y>` label, ROCm pin or ROCm-specific name in the source; `engine/engine.go:21` `VERSION` is still `"mumax 3.12"`; the archive names come from `<rocm>/.info/version` at build time (`deploy/deploy_linux_hip.bash:19,23`, `deploy/deploy_windows_hip.ps1:14-19`); archives only, no wheel; the Linux archive the porter built (sha256 `a40191ae...c84`, re-read on this host) has the plan's layout (`mumax3`, `mumax3-convert`, `mumax3-server`, `LICENSE`, `licenses/`, `lib/` with the full runtime, RUNPATH `$ORIGIN/lib`). `jargon.py --port mumax3-3.12` clean. Verdict: changes requested, three items.

1. The committed kernel images publish MOAT and fleet paths (`b765e130`, all 65 `cuda/*_wrapper_hip.go` and `cuda/cu/testdata/testmodule_amdgcnspirv.co`). Verified here on `cuda/madd2_wrapper_hip.go`: base64-decode `madd2_spirv`, `clang-offload-bundler --unbundle --type=o --targets=hip-spirv64-amd-amdhsa--amdgcnspirv`, `amd-llvm-spirv -r`, `llvm-dis`; `@llvm.cmdline` contains `-fdebug-compilation-dir=/var/lib/jenkins/fleet/jobs/<job>/moat/projects/mumax3-3.12/src/cuda` and `-resource-dir`/include paths under `/var/lib/jenkins/fleet/jobs/<job>/venv/...`. That is MOAT vocabulary and build-host paths inside source the line tags and releases publicly, which the no-MOAT-vocabulary rule forbids and `jargon.py` cannot see. This settles the porter's question 1 in favor of option (b) unless jeff explicitly rules to accept: regenerate once from neutral paths (checkout at e.g. `/tmp/mumax3` or `/src/mumax3`, the ROCm SDK venv at a neutral prefix such as `/tmp/rocm-sdk`, not a symlink, since clang derives the resource dir from its own location), keep the default flags (not `-fembed-bitcode=off`, per the porter's measurement), commit as a generated-files-only `[ROCm]` commit like `b765e130`, and confirm with the same `llvm-dis` grep that no `/var/lib/jenkins`, `fleet`, `moat` or `projects/` string remains in any image. Re-run `./cuda/ ./cuda/cu/ ./cuda/cufft/` and SP4/SP5 on the regenerated images. The dev line's images (open mumax/3#400) carry the same kind of path; that belongs to the `mumax3` project, not this round.

2. `deploy/deploy_windows_hip.ps1` can produce a zip that lacks the executables or DLLs without failing. Lines 62-64 copy from `${env:GOPATH}/bin`, but Go on Windows defaults GOPATH to `%USERPROFILE%\go` without setting the variable (and ignores it when GOBIN is set), so the source becomes `/bin/mumax3.exe`; `Copy-Item` raises only a non-terminating error, line 72's `Get-Item` then enqueues nothing usable, and line 107 zips the rest. The script has no `$ErrorActionPreference = "Stop"`, does not check `$LASTEXITCODE` after `gendef`/`dlltool` (27-28), and does not fail when line 25 finds no DLL (`$dll` null). Fix: resolve the bin directory with `go env GOBIN` / `go env GOPATH` as `deploy_linux_hip.bash:44-45` already does, set `$ErrorActionPreference = "Stop"` at the top, check `$LASTEXITCODE` after each native tool, and throw when an import-library DLL is not found. The Linux script's `ldd ... not found` check (`deploy_linux_hip.bash:73`) has no Windows counterpart; add one (every DLL `objdump -p` lists for the copied files is either in the build directory or a Windows system DLL).

3. The ruling asks to record per platform whether the binary is coupled to the ROCm minor; notes.md does not. Linux, checked here on the porter's archive: `mumax3` NEEDED is `libamdhip64.so.7`, `libhipfft.so.0`, `libhiprand.so.1`, `libc.so.6` (RUNPATH `$ORIGIN/lib`), so the executable is not coupled by soname; the coupling that remains is the committed images built by one ROCm (Risk 1), which the per-ROCm validation runs cover. Record that, and record the Windows answer (`objdump -p mumax3.exe` imports) when the Windows archive is first built.

Checked and not findings: the README's "ROCm 10.1 or newer, since the committed kernel images are built with ROCm 10.2" (`README.md`, Build for AMD GPUs) is a statement about the committed generated files, not a pin, and stays true when a later ROCm's assets are built from the same commit; the `/opt/rocm-10.2.0` in the Linux script's usage comment is only an example path. The two `## Lesson for cuda-to-rocm` sections hold up: the decoded `madd2` SPIR-V here is unoptimized IR (allocas on every argument) while its `@llvm.cmdline` carries `-O3`, consistent with the second lesson's mechanism.

## Ruling 2026-12-04: embedded build paths in kernel images

jeff, 2026-12-04: leave both this line's committed kernel images and the development line's images (open PR mumax/3#400) as they are; the embedded hipcc command lines contain nothing sensitive. No regeneration commit.

## Porter round 2026-12-05b (linux-gfx1100, porter): review items 2 and 3, release naming

Answers notes "Review 2026-12-05". Item 1 (build paths inside the committed images) is closed by jeff's ruling (above, "Ruling 2026-12-04: embedded build paths in kernel images"): images left as they are, no regeneration. Release rules applied: notes "Release ruling 2026-12-04".

Host: Radeon Pro W7800 48GB (gfx1100), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local tarball), job venv with `rocm[libraries,devel,device-all]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` (`.info/version` 10.2.0, HIP 7.17). `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`.

Fork `release/3.12.amd0` head now `340ac4c8` (pushed, a plain fast-forward from `0a092d9e`): `[ROCm] Release scripts: versioned names, stop on any Windows error`. Files: `deploy/AMD_REVISION` (new, `0`), `deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`, `README.md`.

- Naming (ruling): archives and their top directory are `mumax3.12+rocm<X.Y>.amd<rev>_<os>` (`.tar.gz` Linux, `.zip` Windows). `<X.Y>` comes from `<rocm root>/.info/version` at build time; `<rev>` is the integer in `deploy/AMD_REVISION`, which both scripts read, and a fix release raises it. Kept upstream's `mumax3.12` prefix (upstream names its own `mumax3.12_linux_cuda12.9.tar.gz`). `engine.VERSION` is still `"mumax 3.12"` (Q3).
- No ROCm version left in source or docs: the Linux script's usage example `/opt/rocm-10.2.0` is now `/opt/rocm`; README "Build for AMD GPUs" no longer says "ROCm 10.1 or newer, since the committed kernel images are built with ROCm 10.2". It now says to use the ROCm that built the committed images or a newer one, "as named in the release notes". A new paragraph describes the release archives ROCm-neutrally (scripts, bundled runtime and license files, naming scheme, `deploy/AMD_REVISION`) and points to the release notes for the exact ROCm and commands. `git grep -nE "10\.[12]|rocm-?1[0-9]|gfx[0-9]" -- deploy README.md` on the port's files: no ROCm version and no GPU-target list in the scripts. The README's existing "Validated on gfx90a (CDNA2), gfx1100 (RDNA3) and gfx1201 (RDNA4)" (from the dev-line commit) is a validation statement, not a build target list; left.
- Review item 2 (`deploy_windows_hip.ps1`): `$ErrorActionPreference = "Stop"` at the top, and an `Invoke-Native` helper that throws on a non-zero `$LASTEXITCODE`. It wraps `rocm-sdk`, `gendef`, `dlltool`, `go build`/`go install`/`go env`, `hipcc`, `cuda2go`, `gofmt` and `objdump`. The bin directory comes from `go env GOBIN`, else `go env GOPATH`/bin, as in the Linux script. The script throws when an import-library DLL (amdhip64/hipfft/hiprand) or `amd_comgr*.dll` is missing. The three executables are copied with Stop semantics, so a missing one fails. New final check, the counterpart of the Linux `ldd ... not found`: every DLL that any bundled `.exe`/`.dll` imports (`objdump -p`) must be in the build directory, an `api-ms-`/`ext-ms-` API set, or in `%SystemRoot%\System32`; otherwise the script throws with the list. `git rev-parse` sits in try/catch, because Windows PowerShell 5.1 turns redirected native stderr into a terminating error under Stop. Both scripts now fail when no rocFFT/rocRAND kpack was copied. Limit of the System32 clause: a DLL found in System32 on the build host (e.g. the MSVC runtime, if the SDK does not ship it) passes the check but may be missing on a clean target; the Windows artifact gate on an Adrenalin-only machine is what catches that. **Not run**: no Windows host and no PowerShell on this host (installing pwsh here to parse the script was not permitted in this job). The Windows build and gate stay owed (`surface.json`).
- Review item 3: recorded in the next section.

### ROCm-minor coupling per platform

- linux-x86_64 (checked on the `340ac4c8` archive): `readelf -d mumax3` NEEDED = `libamdhip64.so.7`, `libhipfft.so.0`, `libhiprand.so.1`, `libc.so.6`; RUNPATH `$ORIGIN/lib`. The executable imports only major-version sonames, so it is not tied to a ROCm minor by soname, and it loads whatever runtime the archive bundles. One coupling remains: the committed kernel images are built by one ROCm (plan Risk 1; 7.2.1-built images fail on 10.x, while 10.2-built images loaded fine on a 10.1 runtime). Validating the released commit under each new ROCm minor covers it, and the archive for that minor bundles its own runtime anyway. Verdict: a new ROCm minor needs a rebuild only to bundle that runtime, not because of the executable.
- windows-x86_64: not yet built. Record `objdump -p mumax3.exe` (and the bundled DLLs' imports, e.g. a `hiprtc<maj><min>.dll`-style versioned name as in Warp) when the Windows archive is first built on the Windows host.

### Linux archive and artifact gate at `340ac4c8`

```
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"   # job venv
cd deploy && ./deploy_linux_hip.bash          # exit 0; tree clean afterwards (git status --porcelain empty)
tar -xzf build/mumax3.12+rocm10.2.amd0_linux.tar.gz -C <empty dir>
cd test && env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=0 <dir>/mumax3.12+rocm10.2.amd0_linux/mumax3 -paranoid=false -cache "" -http "" -o <out> <script>.mx3
```

- Archive: `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,406,654 bytes, sha256 `397184e947c9485be1b5a2b2f676b209007742c1e52414866097de7e5daeedbc`. 363 MB extracted; top level `LICENSE`, `lib/`, `licenses/` (amd_comgr, hip, hipfft, hiprand, rocfft, rocm-core, rocprofiler-register, rocr, rocrand, NOTICES.txt), `mumax3`, `mumax3-convert`, `mumax3-server`; `lib/.kpack` 50 files (25 archs: gfx908 gfx90a gfx942 gfx950 gfx1010-1012 gfx1030-1036 gfx1100-1103 gfx1150-1153 gfx1200 gfx1201 gfx1250). Boot line `commit hash: 340ac4c8`, `HIP-7.17`, `HIP Driver 7.17`, `arch=gfx1100, using generic amdgcnspirv image`.
- `LD_LIBRARY_PATH= ldd` on the extracted `mumax3`: every ROCm library and all 8 `rocm_sysdeps` resolve inside the extract; only glibc pieces, libstdc++ and libgcc_s come from the system.
- Gate (clean extract, `env -i`, no ROCm on PATH/LD_LIBRARY_PATH): standardproblem4 exit 0, 6/6 OK, 10.8 s, m = (-0.98461193, 0.12604560, 0.04326905), first block (0.96696639, 0.12527956, 0); standardproblem5 exit 0, 3/3 OK, 10.5 s, mx/my/mz = (-0.23488352, -0.09453282, 0.02296199); rk4temperature exit 0, 3/3 OK, 2.8 s (hipRAND). Same values as the `0a092d9e` archive. This round changed no compiled source, so the full-suite result recorded there (181/181) is not repeated.
- `jargon.py --port mumax3-3.12` clean (after fetching `mirror-v3.12` into the clone). `prose.py` on the commit body reports one item: the literal file name `mumax<version>+rocm<X.Y>.amd<rev>_<os>` contains lower-case `rocm`. That is the file name, not prose; left.

### Still owed (unchanged by this round)

- Windows archive build, its Adrenalin-only artifact gate, and the Windows coupling record: Windows host.
- nvcc CUDA compile check: mi355 host, per jeff. This round touched only `deploy/` and README, which the CUDA build never reads.
- License texts the SDK does not ship (rocm_kpack; bzip2, libdrm, libelf, liblzma, libnuma, zstd of `rocm_sysdeps`): ROCm 10.2's `share/doc` still has none (re-checked this round), and no other license file for them exists in the SDK wheels. Earlier question 2 for jeff stands.

## Review 2026-12-05b (linux-gfx1100, reviewer)

Scope: the round's delta `0a092d9e..340ac4c8` (one commit, `[ROCm] Release scripts: versioned names, stop on any Windows error`: `README.md`, `deploy/AMD_REVISION`, `deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`), checked against "Release ruling 2026-12-04" and the earlier review's items. Item 1 of the earlier review is closed by jeff's ruling on embedded build paths and not counted; the missing ROCm license texts are an open question for jeff and not counted. Verdict: review passed, no findings.

- Naming: both scripts build `mumax${VERSION}_<os>` with `VERSION=3.12+rocm<X.Y>.amd<rev>` (`deploy_linux_hip.bash:24,27`, `deploy_windows_hip.ps1:31,34`); `<X.Y>` comes from `<rocm root>/.info/version` at build time and `<rev>` from `deploy/AMD_REVISION` (`0`). That matches the ruling's `<ver>+rocm<X.Y>.amd<rev>` for non-Python artifacts. The hard-coded `3.12` mirrors upstream's own `deploy_linux.bash:20` / `deploy_windows.ps1:12` (`mumax3.12_..._cuda...`); `engine.VERSION` is unchanged.
- No ROCm version in source or docs: `git diff mirror-v3.12...340ac4c8` outside the generated wrappers and `.co` files has no added line naming a ROCm or HIP version (grep for `rocm[-_ ]?<digit>`, `ROCm <digit>`, `HIP <digit>`, `<maj>.<min>.<patch>`). The README now points to the release notes for the ROCm that built the committed images.
- Earlier item 2 (Windows script): `$ErrorActionPreference = "Stop"` at the top; `Invoke-Native` throws on a non-zero `$LASTEXITCODE` and wraps every native tool except `git rev-parse` (deliberately tolerated, falls back to `unknown` as upstream does); bin directory from `go env GOBIN` / `go env GOPATH`; throws on a missing import-library DLL, missing `amd_comgr`, missing executables (Copy-Item under Stop), no kpacks, and missing `NOTICES.txt`; the final import check (bundled, `api-ms-`/`ext-ms-`, or System32) is the counterpart of the Linux `ldd ... not found` check. Re-read for Stop-mode traps: the wildcard `Get-ChildItem` calls for optional `hiprtc-builtins*.dll` / `rocfft_rtc_helper.exe` return nothing without error on no match, so they stay optional; parameter-like tokens (`-tags`, `-ldflags`, `-O3`, `-include`) reach the native tool through `$args` because `Invoke-Native` declares no parameters. Not run here (no PowerShell on this host); the Windows build and gate stay with the Windows validation, as the porter recorded.
- Earlier item 3: ROCm-minor coupling recorded for linux-x86_64 (major-version sonames only, RUNPATH `$ORIGIN/lib`; re-read and consistent with what this reviewer saw on the `0a092d9e` archive), Windows owed at its first build.
- Linux script: the new empty-kpack check (`deploy_linux_hip.bash:74-75`) closes the hole where `cp ... || true` could ship an archive with no rocFFT/rocRAND device code.
- Commit: title 66 characters with `[ROCm]`, AI disclosure, literal Test Plan, no agent trailer. `jargon.py --port mumax3-3.12` clean; `prose.py` on the body flags only the literal file-name pattern containing `rocm`, which is a file name, not prose.

## Validation 2026-12-05 (linux-gfx1100, validator)

Head `340ac4c8` on `release/3.12.amd0` (review-passed at this sha), fresh clone checked out at the head; tree clean after every step (`git status --porcelain` empty). Host: Radeon Pro W7800 48GB (gfx1100, wave32), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local tarball, `GOTOOLCHAIN=local`), job venv with `rocm[libraries,devel,device-all]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` (`.info/version` 10.2.0, HIP 7.17). `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, job-local `AMD_COMGR_CACHE_DIR`. Verdict: pass.

Build (exit 0, deprecation warnings only):

```
R=$(rocm-sdk path --root)
CGO_ENABLED=1 GOFLAGS=-mod=mod CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__" CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" go install -tags hip github.com/mumax/3/...
```

GPU unit tests and non-GPU packages:

- `go test -tags hip -count=1 -v ./cuda/ ./cuda/cu/ ./cuda/cufft/`: 8/8 (0.73 s), 12/12 (0.57 s), TestExampleFFT1D PASS (1.72 s).
- `./data/...` ok, `./httpfs/...` ok (port 12345 free), `./script/...` ok. `./engine/` and `./oommf/` have no test files; under `go test` they stop at Go 1.22 vet on untouched upstream files (`engine/bib.go:40:2: fprintln arg list ends with redundant newline`); with `-vet=off` both report `[no test files]`. Same class as the `gui/range.go` vet error already recorded; upstream, not the port.

Standard problems (built binary, `-paranoid=false -http ""`):

- standardproblem4 exit 0, 6/6 OK, 9.8 s: first block (0.96696633, 0.12527966, 0), final m = (-0.98461193, 0.12604576, 0.04326905).
- standardproblem5 exit 0, 3/3 OK, 8.3 s: mx/my/mz = (-0.23488352, -0.09453282, 0.02296199).
- `mumax3 -vet *.mx3`: 176/176 OK. Boot line `HIP-7.17`, `HIP Driver 7.17`, `arch=gfx1100, using generic amdgcnspirv image`.

Full script suite: 181/181 OK.

- `mumax3 -paranoid=false -f -http "" *.go *.mx3` run in a copy of `test/` outside the clone (to keep the tree clean): 176 OK, 5 failed, 752 s. The 5 were exactly the Go-program tests (`antenna.go`, `custom_anisotropy.go`, `shifted.go`, `standardproblem4.go`, `thermometer.go`), each with `cuda.h: No such file or directory` from `github.com/mumax/3@v3.9.3+incompatible/cuda/cu`: outside the module, `go run` fetched upstream's CUDA release from the proxy. Harness error, not the port.
- Rerun of those 5 inside the clone (`cd test && mumax3 -paranoid=false -f -http "" *.go`): 5 OK, 0 failed. Outputs are `*.out`, gitignored. Lesson for whoever reruns: run the `.go` tests from `test/` inside the module.

Release archive, built from this tree:

```
cd deploy && GOBIN=<job dir>/deploy-bin ./deploy_linux_hip.bash   # exit 0, 22 s; tree clean afterwards
```

- `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,404,192 bytes, sha256 `effa9f647afe0ef4e3f16bfc61a25b037b98462993c8ed27ea620b6939b86c41` (differs from the porter's `397184e9...` build of the same commit; tar mtimes and the build path are not reproducible). Kpacks for 25 archs, as before.

Artifact gate (clean extract into an empty directory; every run under `env -i HOME=<dir> PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=0`, so no ROCm on PATH or LD_LIBRARY_PATH, no ROCM_PATH; `-cache "" -http ""`):

- `ldd` of the extracted `mumax3` with an empty environment: all ROCm libraries and the 8 `rocm_sysdeps` resolve inside the extract; only glibc, libstdc++ and libgcc_s from the system.
- standardproblem4 exit 0, 6/6 OK, 11.4 s, final m = (-0.98461193, 0.12604560, 0.04326905); standardproblem5 exit 0, 3/3 OK, 11.0 s, (-0.23488352, -0.09453281, 0.02296199); rk4temperature exit 0, 3/3 OK, 2.4 s (hipRAND). Boot line `commit hash: 340ac4c8`, `HIP-7.17`, `HIP Driver 7.17`. Same values as the porter's gate.

Content checks: `python3 utils/jargon.py --port mumax3-3.12` clean. Documentation: README "Build for AMD GPUs" covers the HIP build and the release archives (reviewed at this head). Not findings, per jeff: the embedded build paths in the kernel images (accepted, ruling 2026-12-04) and the missing ROCm license texts (his open question).

CUDA no-regression gate: not run here (no CUDA toolkit on this host). Still owed on the mi355 host, as recorded; nothing compiled by the CUDA build changed since `4190e7f2`.

Still owed for the line (not this platform): the windows gate and Windows archive, the wave64 gate.
## Validation 2026-12-05 (linux-gfx90a, validator): GPU pass on ROCm 10.1; archive gate not run on ROCm 10.2; no verdict recorded

Host: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-, wave64), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local tarball), `HIP_VISIBLE_DEVICES=1`, everything under `ulimit -c 0`, job-local `AMD_COMGR_CACHE_DIR` (360 KB after all runs). Fork `release/3.12.amd0` at `340ac4c8`, built in `projects/mumax3-3.12/src`; tree clean afterwards (`git status --porcelain` empty).

ROCm: the host's base TheRock SDK, `rocm[libraries,devel]` 10.1.0 with every `rocm-sdk-device-*` package (HIP 7.16). ROCm 10.2 is not on this host, and installing `rocm[libraries,devel,device-all]==10.2.0` into the job venv was refused in this job (the job's command guard, then the session's permission check), so it was not installed. Everything below therefore ran the committed 10.2-built kernel images on a 10.1 runtime, the reverse-compatibility case the 2026-12-04 porter round already saw pass on gfx1100.

### Source build and tests (pass)

```
R=$(rocm-sdk path --root)
CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__" CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" GOFLAGS=-mod=mod go install -tags hip github.com/mumax/3/...
go test -tags hip -count=1 -v ./cuda/ ./cuda/cu/ ./cuda/cufft/ ./data/... ./httpfs/ ./script/ ./engine/ ./mag/ ./oommf/ ./draw/
cd test && mumax3 -paranoid=false -f -http "" *.go *.mx3
```

- Build exit 0 (deprecation warnings for the HIP context API and `hipMemAllocHost` only).
- `./cuda/` ok 0.96 s, `./cuda/cu/` ok 0.53 s, `./cuda/cufft/` ok 2.52 s, `./data/` ok, `./script/` ok; 30 `--- PASS`, 0 `--- FAIL`. `./engine/` and `./oommf/` have no test files; under `go test` they fail vet only (`engine/bib.go:40,60` redundant newline, `engine/table.go:159` and `oommf/ovf2.go:46` int-to-string), files identical to `mirror-v3.12`, so upstream v3.12, not the port. `./httpfs/` panics `listen tcp :12345: bind: address already in use`: another process on this shared host holds the port (environment, as recorded at planning).
- Full suite in the fork's `test/` (the `*.go` scripts must run inside the module; from a copy outside it `go run` resolves upstream v3.9.3 and fails on `cuda.h`): **181 OK, 0 failed**, 623 s.
- standardproblem4 (from the archive run below, same binary build): first block (0.96696657, 0.12527899, 0), m = (-0.98461193, 0.12604600, 0.04326894), 6/6 OK. standardproblem5: mx/my/mz = (-0.23488347, -0.09453283, 0.02296199), 3/3 OK. These match the planning run on this host (10.1-built images) and the gfx1100 runs to within 1e-6.
- Boot line: `mumax 3.12 [linux_amd64 go1.22.12(gc) HIP-7.16]`, `commit hash: 340ac4c8`, `AMD Instinct MI250X / MI250(65520MB), HIP Driver 7.16, arch=gfx90a:sramecc+:xnack-, using generic amdgcnspirv image`.
- CUDA compile gate: not run here; it stays with the mi355 host per jeff (unchanged from the 2026-12-05b porter round). `jargon.py --port mumax3-3.12` clean. README "Build for AMD GPUs" present.

### Linux release archive and artifact gate (built from the 10.1 SDK; one failure)

```
cd deploy && GOBIN=<job dir> ./deploy_linux_hip.bash        # root from rocm-sdk path --root = ROCm 10.1.0; exit 0, 35 s
tar -xzf build/mumax3.12+rocm10.1.amd0_linux.tar.gz -C <empty dir>
env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=1 <dir>/mumax3.12+rocm10.1.amd0_linux/mumax3 -paranoid=false -cache "" -http "" -o <out> <script>.mx3
```

- Archive `mumax3.12+rocm10.1.amd0_linux.tar.gz`, 220,234,299 bytes, sha256 `e40938176fa29bc184491c4a008fbeaf4200226ec546dc27a67b682891baf154`, 462 MB extracted, layout as the porter recorded (`LICENSE`, `lib/`, `licenses/` with the same 10 entries, three executables, `lib/.kpack` 50 files). `readelf -d mumax3`: NEEDED `libamdhip64.so.7`, `libhipfft.so.0`, `libhiprand.so.1`, `libc.so.6`, RUNPATH `$ORIGIN/lib`; `env -i ldd`: only glibc, libstdc++ and libgcc_s from the system.
- standardproblem4 exit 0, 6/6 OK, 12.5 s. standardproblem5 exit 0, 3/3 OK, 8.5 s.
- **rk4temperature exit 2, `panic: HIPRAND_STATUS_LAUNCH_FAILURE`** (`cuda/curand/generator_hip.go:48`, `GenerateNormal`). The in-tree binary against the SDK passes the same script. `ROCM_KPACK_DEBUG=1 AMD_LOG_LEVEL=1` on the extract: the 10.1 `librocrand.so.1` carries one kpack search path, `../.kpack/rand_lib_@GFXARCH@.kpack` relative to `lib/`, i.e. `<archive>/.kpack/`; all four target-ID variants are "archive not found", then `hip_fatbin.cpp:835 Could not find device type specific kpack code objects ... librocrand.so.1`. The script puts the kpacks in `<archive>/lib/.kpack/`, which the 10.2 libraries also search (the porter's 10.2 archive found `lib/.kpack/rand_lib_gfx1100.kpack`), the 10.1 ones do not.
- Check: a second extract of the same archive with `lib/.kpack` moved to `<archive>/.kpack` passes rk4temperature, 3/3 OK, kpack log `opened and cached archive: <archive>/.kpack/rand_lib_gfx90a.kpack`, `loaded code object: 3011528 bytes`.

Assessment: the release archive the line would ship is built from ROCm 10.2, and the gfx1100 gate passed on exactly that. What fails here is a 10.1-built archive, which the README does not promise (it asks for the ROCm that built the images or newer), but `REGENERATE=1` with a 10.1 root is a supported use of the script and would produce the same broken hipRAND, with no error at build time. Putting the kpacks at `<archive>/.kpack` (`../.kpack` from `lib/`, the layout the SDK itself uses: `_rocm_sdk_devel/lib` beside `_rocm_sdk_devel/.kpack`) satisfies both lookups. A porter round can make that change in `deploy_linux_hip.bash` (and check the Windows layout against the SDK's when that host builds it); it changes no compiled source.

No `completed` or `validation-failed` recorded for linux-gfx90a: the requested gate (the 10.2 release archive from a clean extract) was not run, and the failure seen belongs to a 10.1 build of the script, not to the compiled port. Needed to finish this platform: ROCm 10.2 (`rocm[libraries,devel,device-all]==10.2.0`) in this host's job venv, then the same archive build and gate; and jeff's call on whether the kpack placement above is a fix for this line.

## Porter round 2026-12-05c (linux-gfx90a, porter): kpack placement in the release archives

Answers the linux-gfx90a validator's archive finding (notes "Validation 2026-12-05 (linux-gfx90a, validator)"), by jeff's request. Host: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-, wave64), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local go.dev tarball, sha256 `4fa4f869...`, `GOTOOLCHAIN=local`), `HIP_VISIBLE_DEVICES=1`, everything under `ulimit -c 0`, job-local `AMD_COMGR_CACHE_DIR`. Two ROCm roots: the host base SDK `rocm[libraries,devel]` 10.1.0 with every device package (HIP 7.16), and ROCm 10.2.0 installed for this round into the job venv (`"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"`, exit 0; `.info/version` 10.2.0, HIP 7.17; the venv shadows the base SDK, nothing written to the base env).

Fork `release/3.12.amd0` head now `fbeec870` (pushed, a plain fast-forward from `340ac4c8`): `[ROCm] Release scripts: place kpack files as the ROCm root does`. Files: `deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`. No compiled source, image or README change.

### Where the libraries look for kpack files (the evidence for the layout)

rocFFT and rocRAND carry their kpack search paths as strings in the library (`kpack_search_paths`, relative to the library file); `strings -a <lib> | grep '\.kpack'`:

| library | search paths |
|---|---|
| Linux 10.1 `librocrand.so.1` / `librocfft.so.0` | `../.kpack/{rand,fft}_lib_@GFXARCH@.kpack` only |
| Linux 10.2 `librocrand.so.1` | `../.kpack/...` and `.kpack/...` |
| Windows 10.1 `rocrand.dll` / `rocfft.dll` (`rocm-sdk-libraries==10.1.0` win_amd64 wheel, downloaded only to read the strings) | `../.kpack/...` only |
| Windows 10.2 `rocrand.dll` / `rocfft.dll` (10.2.0 win_amd64 wheel) | `../.kpack/...` and `.kpack/...` |

SDK layout: libraries in `<root>/lib` (Linux) or `<root>/bin` (Windows, where the wheel puts `rocrand.dll`/`rocfft.dll`), kpacks in `<root>/.kpack`, i.e. `../.kpack` from the library. The old archives had Linux `lib/.kpack` and Windows `.kpack\` beside the DLLs at the zip root: both match only the `.kpack/` lookup that newer releases added. So the Windows layout differed from the SDK's in the same way and had the same latent failure for an older-ROCm build.

### Change

- Linux: kpacks go to `<archive>/.kpack` (beside `lib/`), the empty-kpack check reads there. Archive top level is now `.kpack LICENSE lib licenses mumax3 mumax3-convert mumax3-server`; no `lib/.kpack`.
- Windows: the three executables, every bundled DLL and `rocfft_rtc_helper.exe` go to `bin\` inside the zip (`$exedir`); `.kpack\`, `LICENSE` and `licenses\` stay at the zip root, so `.kpack` is `..\.kpack` from the DLLs, as in the SDK. The executables move with the DLLs because Windows loads DLLs from the exe's directory; keeping the exes at the root would need DLLs at the root, where `../.kpack` would point outside the archive. The import-closure walk and the final missing-DLL check now run on `bin\`. This changes what a user runs (`bin\mumax3.exe` instead of `mumax3.exe` at the zip root); the README describes no archive layout, so it is unchanged. **Not run**: no Windows host or PowerShell here; the Windows archive build and gate stay owed.

### Builds and gates at `fbeec870`

```
cd deploy && GOBIN=<job dir>/bin101 ./deploy_linux_hip.bash /opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel   # ROCm 10.1; exit 0, 25 s
cd deploy && PATH=$FLEET_VENV/bin:$PATH GOBIN=<job dir>/bin102 ./deploy_linux_hip.bash                                          # rocm-sdk path --root = ROCm 10.2; exit 0, 22 s
tar -xzf build/mumax3.12+rocm<X.Y>.amd0_linux.tar.gz -C <empty dir>
cd test && env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=1 [ROCM_KPACK_DEBUG=1] <dir>/mumax3.12+rocm<X.Y>.amd0_linux/mumax3 -paranoid=false -cache "" -http "" -o <out> <script>.mx3
```

Tree clean after both builds (`git status --porcelain` empty). Both archives: kpacks for 25 archs (50 files: gfx908 gfx90a gfx942 gfx950 gfx1010-1012 gfx1030-1036 gfx1100-1103 gfx1150-1153 gfx1200 gfx1201 gfx1250) in `<archive>/.kpack`; `env -i LD_LIBRARY_PATH= ldd mumax3` from the extract: only glibc pieces (libc, libdl, librt, libm, libpthread, ld-linux), libstdc++ and libgcc_s from the system.

- **ROCm 10.2 release archive** `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,401,322 bytes, sha256 `90c770dc2b45a96aa36f55395aa1b3a4003ea541bd665d54db95923cbc0763de`, 363 MB extracted. Boot `commit hash: fbeec870`, `HIP-7.17`, `HIP Driver 7.17`, `arch=gfx90a:sramecc+:xnack-, using generic amdgcnspirv image`. standardproblem4 exit 0, 6/6 OK, 12 s, first block (0.96696615, ...), final m = (-0.98461187, 0.12604669, 0.04326887); standardproblem5 exit 0, 3/3 OK, 11 s, (-0.23488347, -0.09453282, 0.02296200); rk4temperature exit 0, 3/3 OK, 3 s, rocRAND code object from `<archive>/.kpack/rand_lib_gfx90a.kpack` (`ROCM_KPACK_DEBUG=1`).
- **ROCm 10.1 archive** `mumax3.12+rocm10.1.amd0_linux.tar.gz`, 220,237,397 bytes, sha256 `0b4732e84b4a1cc980e385e8f43dcee0e2607005bf3f18c6326365b6de507691`. Boot `commit hash: fbeec870`, `HIP-7.16`. standardproblem4 exit 0, 6/6 OK, 12 s, final m = (-0.98461193, 0.12604547, 0.04326895); standardproblem5 exit 0, 3/3 OK, 8 s, (-0.23488349, -0.09453283, 0.02296199); **rk4temperature exit 0, 3/3 OK, 2 s** (it failed with `HIPRAND_STATUS_LAUNCH_FAILURE` on the `340ac4c8` 10.1 archive): the kpack log shows the three target-ID variants not found, then `opened and cached archive: <archive>/.kpack/rand_lib_gfx90a.kpack`.
- The same gate on an uncommitted tree before the commit gave the same counts for both roots.
- `jargon.py --port mumax3-3.12` clean (after fetching `mirror-v3.12` into the clone); `prose.py` on the commit body clean.

### Still owed (unchanged by this round)

- Windows archive build and its gate on the Windows host, now also checking the `bin\` layout (`bin\mumax3.exe` runs from a clean extract, `ROCM_KPACK_DEBUG=1` shows `..\.kpack`), and the Windows coupling record.
- nvcc CUDA compile check on the mi355 host; this round touched only `deploy/`, which the CUDA build never reads.
- linux-gfx90a validation at the new head (the wave64 gate) and gfx1100 revalidation (its `340ac4c8` evidence is behind the head now).

## Review 2026-12-05c (linux-gfx90a, reviewer)

Scope: the round's delta `340ac4c8..fbeec870` (one commit, `[ROCm] Release scripts: place kpack files as the ROCm root does`: `deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`). Checked against "Release ruling 2026-12-04" (archives only, full ROCm runtime bundled). Not counted: the embedded build paths (jeff's ruling 2026-12-04) and the missing ROCm license texts (jeff's open question). Verdict: review passed, no findings.

- Kpack search paths re-checked independently with `strings -a <lib> | grep '\.kpack'`: Linux 10.1 `librocrand.so.1`/`librocfft.so.0` (host base SDK) only `../.kpack/...`; Linux 10.2 (a 10.2.0 SDK in another job's venv, read only) `../.kpack/...` and `.kpack/...`; Windows `rocrand.dll`/`rocfft.dll` from the porter's downloaded `rocm_sdk_libraries` 10.1.0 and 10.2.0 win_amd64 wheels the same split, and both wheels put the DLLs in `_rocm_sdk_libraries/bin/`. So `<archive>/.kpack` beside `lib/` (Linux) and `.kpack\` beside `bin\` (Windows) is the one placement both releases find, matching the porter's table.
- Linux script: kpack copy, arch list and the empty-kpack check all moved to `$BUILDDIR/.kpack` (`deploy_linux_hip.bash:71-76`); nothing else references the old `lib/.kpack`; `tar -czf` of the top directory includes the dot directory. The porter's 10.1 and 10.2 archive gates on gfx90a at `fbeec870` (rk4temperature included) cover it.
- Windows script, read line by line since nothing can run it: `$exedir = ${builddir}/bin` (`deploy_windows_hip.ps1:36`) is used for every executable copy (83-85), the import-closure seed and the runtime-loaded DLLs and helper (97-103), the comgr check (104), the import walk (105-113) and the final missing-DLL check (117-125); `${builddir}` remains only for `LICENSE` (86), `.kpack` (129-136), `licenses\` (140-148) and the zip (151). No stale `${builddir}` DLL or exe path is left. `New-Item -ItemType directory` on `${exedir}` creates the parent too. DLL loading is unchanged in substance: `amdhip64` loads `amd_comgr` and the hiprtc builtins from the application directory, which is still the one holding the DLLs; rocFFT's kpack path is `..\.kpack` from `bin\`. `Compress-Archive -Path ${builddir}/*` takes `bin`, `.kpack`, `licenses` and `LICENSE` (a dot name is not hidden on Windows; the old root `.kpack\` relied on the same). The 10.x Windows libraries wheel ships no `rocfft_rtc_helper.exe` in `bin\`, so the optional helper pattern matches nothing there, as before this round.
- No executable depends on its own location: `mumax3-server` runs `mumax3` through its `-exec` flag/PATH, `queue.go:138` re-execs `os.Args[0]`; with all executables together in `bin\`, nothing changes.
- User-facing layout text: README "Build for AMD GPUs" (`README.md:139`) names the scripts, the bundled runtime and the archive naming but describes no internal layout, so nothing there contradicts `bin\`; neither script prints a layout. `plan.md` (Risk 3, the archive table) says the runtime DLLs sit beside `mumax3.exe`, still true inside `bin\`. For whoever drafts the release notes (a person's act): the Windows archive is run as `bin\mumax3.exe` (or with `bin\` on PATH), unlike upstream's CUDA zip with the executable at the root.
- Commit: title 63 characters with `[ROCm]` (release scripts for the HIP build only), AI disclosure, literal Test Plan, no agent trailer. `jargon.py --port mumax3-3.12` clean; `prose.py` on the body clean. Fork clone tree clean.

Still owed (unchanged): Windows archive build and Adrenalin-only gate, which should confirm `bin\mumax3.exe` runs from a clean extract and `ROCM_KPACK_DEBUG=1` shows `..\.kpack`; nvcc compile check on the mi355 host; linux-gfx90a and gfx1100 validation at `fbeec870`.

## Validation 2026-12-05b (linux-gfx90a, validator): pass at `fbeec870`

Head `fbeec870` on `release/3.12.amd0` (review-passed at this sha), fresh clone in `projects/mumax3-3.12/src` checked out at the head; `git status --porcelain` empty after every step. Delta since the last validation: only the archive layout (Linux kpacks at `<archive>/.kpack` beside `lib/`; Windows `bin\`). Host: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-, wave64), Ubuntu 24.04, gcc 13, Go 1.22.12 (go.dev tarball, sha256 `4fa4f869...`, `GOTOOLCHAIN=local`), `HIP_VISIBLE_DEVICES=1`, everything under `ulimit -c 0`, job-local `AMD_COMGR_CACHE_DIR`. Two ROCm roots, both pip SDKs seen by the job venv: ROCm 10.1.0 (HIP 7.16; the host base SDK with every device package, visible in the job venv through its base links, used before 10.2 was installed) and ROCm 10.2.0 (HIP 7.17; `"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"`, exit 0, shadows the base SDK in the venv; the base SDK stays 10.1.0). Verdict: pass.

### Source build and tests (ROCm 10.2)

```
R=$("$FLEET_VENV/bin/python" -m rocm_sdk path --root)    # .info/version 10.2.0
CGO_ENABLED=1 GOFLAGS=-mod=mod CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__" CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" go install -tags hip github.com/mumax/3/...
go test -tags hip -count=1 -v ./cuda/ ./cuda/cu/ ./cuda/cufft/ ./data/... ./httpfs/ ./script/
cd test && mumax3 -vet *.mx3
cd test && mumax3 -paranoid=false -f -http "" *.go *.mx3
```

- Build exit 0, 10 s (deprecation warnings for the HIP context API and `hipMemAllocHost` only).
- GPU unit tests: `./cuda/` ok 0.89 s, `./cuda/cu/` ok 0.41 s, `./cuda/cufft/` ok 2.39 s (TestExampleFFT1D), `./data/` ok, `./script/` ok; 30 `--- PASS`, 0 `--- FAIL`. `./httpfs/` panics `listen tcp :12345: bind: address already in use`, also when rerun alone: the test binds a fixed port that another process on this shared host holds (environment, as at planning and in the earlier gfx90a validation; `httpfs/` is untouched by the port).
- `mumax3 -vet *.mx3`: 176/176 OK.
- Full suite, inside the fork's `test/`: **181 OK, 0 failed**, 722 s (includes `wallclocktime.mx3` and the five `*.go` scripts). Boot line `mumax 3.12 [linux_amd64 go1.22.12(gc) HIP-7.17]`, `HIP Driver 7.17, arch=gfx90a:sramecc+:xnack-, using generic amdgcnspirv image`.

### Linux release archives and artifact gate (both ROCm versions)

```
cd deploy && GOBIN=<job dir>/bin101 ./deploy_linux_hip.bash <10.1 SDK root>/_rocm_sdk_devel      # ROCm 10.1; exit 0
cd deploy && PATH=$FLEET_VENV/bin:$PATH GOBIN=<job dir>/bin102 ./deploy_linux_hip.bash            # rocm-sdk path --root = ROCm 10.2; exit 0
tar -xzf mumax3.12+rocm<X.Y>.amd0_linux.tar.gz -C <empty dir>
cd test && env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=1 ROCM_KPACK_DEBUG=1 <dir>/mumax3.12+rocm<X.Y>.amd0_linux/mumax3 -paranoid=false -cache "" -http "" -o <out> <script>.mx3
```

No ROCm on PATH or LD_LIBRARY_PATH, no ROCM_PATH. Both archives: top level `.kpack LICENSE lib licenses mumax3 mumax3-convert mumax3-server`, no `lib/.kpack`, 50 kpack files (25 archs x fft/rand); `readelf -d mumax3`: NEEDED `libamdhip64.so.7`, `libhipfft.so.0`, `libhiprand.so.1`, `libc.so.6`, RUNPATH `$ORIGIN/lib`; `env -i LD_LIBRARY_PATH= ldd mumax3`: only glibc pieces (libc, libdl, librt, libm, libpthread, ld-linux), libstdc++ and libgcc_s from the system. Boot line in both: `commit hash: fbeec870`.

- **ROCm 10.2 release archive** `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,404,324 bytes, sha256 `e4380728b1ac7e38807b03120abf5daf31987e5021e80ed3ca87464e7e2a96aa`, 363 MB extracted, `HIP-7.17` / `HIP Driver 7.17`. standardproblem4 exit 0, 6/6 OK, 11.6 s, first block (0.96696639, 0.12527971, 0), final m = (-0.98461187, 0.12604618, 0.04326891); standardproblem5 exit 0, 3/3 OK, 11.2 s, mx/my/mz = (-0.23488346, -0.09453281, 0.02296200); rk4temperature exit 0, 3/3 OK, 3.0 s, rocRAND code object from `<archive>/.kpack/rand_lib_gfx90a.kpack`.
- **ROCm 10.1 archive** `mumax3.12+rocm10.1.amd0_linux.tar.gz`, 220,237,346 bytes, sha256 `59d428faee9fb8431d839f30c60bdebf8d5fe665eae0baf7e0ee7fd7a99a1454`, 462 MB extracted, `HIP-7.16` / `HIP Driver 7.16`. standardproblem4 exit 0, 6/6 OK, 13.1 s, first block (0.96696657, 0.12527899, 0), final m = (-0.98461187, 0.12604600, 0.04326894); standardproblem5 exit 0, 3/3 OK, 7.9 s, (-0.23488349, -0.09453283, 0.02296199); rk4temperature exit 0, 3/3 OK, 1.8 s, kpack log `opened and cached archive: <archive>/.kpack/rand_lib_gfx90a.kpack` (the case that failed at `340ac4c8`).
- Archive hashes differ from the porter's builds of the same commit (tar mtimes and build paths are not reproducible); values match the porter's gfx90a gate and the gfx1100 runs to within 1e-6.

### Content checks and owed items

- `python3 utils/jargon.py --port mumax3-3.12`: clean (after creating the local `mirror-v3.12` branch from `origin/mirror-v3.12` in the clone). README "Build for AMD GPUs" present and unchanged by this delta.
- Not findings, per jeff: the embedded build paths in the kernel images (accepted, ruling 2026-12-04) and the missing ROCm license texts (his open question).
- CUDA no-regression compile: not run here (no CUDA toolkit on this host); still owed on the mi355 host. Nothing the CUDA build compiles changed since `4190e7f2`.
- Still owed for the line (not this platform): the Windows archive build and gate (`bin\mumax3.exe` from a clean extract, `..\.kpack`), and gfx1100 revalidation at `fbeec870`.
## Validation 2026-12-05c (linux-gfx1100, validator)

Head `fbeec870` on `release/3.12.amd0` (review-passed at this sha), fresh clone checked out at the head; tree clean after every step (`git status --porcelain` empty). Host: Radeon Pro W7800 48GB (gfx1100, wave32), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local go.dev tarball, sha256 `4fa4f869...`, `GOTOOLCHAIN=local`), `HIP_VISIBLE_DEVICES=0`, everything under `ulimit -c 0`, job-local `AMD_COMGR_CACHE_DIR`. Two ROCm roots, both pip: 10.1.0 (`rocm[libraries,devel]` plus every `rocm-sdk-device-*`, HIP 7.16), the job venv's view of the host base SDK before anything was installed; then 10.2.0 installed into the job venv (`"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"`, exit 0; `.info/version` 10.2.0, HIP 7.17), which shadows the base one. Verdict: pass.

Source build against 10.2 (exit 0, HIP context API / `hipMemAllocHost` deprecation warnings only):

```
R=$(rocm-sdk path --root)
CGO_ENABLED=1 GOFLAGS=-mod=mod CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__" CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" go install -tags hip github.com/mumax/3/...
go test -tags hip -count=1 -v ./cuda/ ./cuda/cu/ ./cuda/cufft/
go test -tags hip -count=1 ./data/... ./httpfs/... ./script/... ./mag/... ./draw/...
go test -tags hip -count=1 -vet=off ./engine/ ./oommf/
cd test && mumax3 -paranoid=false -f -http "" *.go *.mx3
```

- GPU unit tests: `./cuda/` ok 0.61 s, `./cuda/cu/` ok 0.34 s, `./cuda/cufft/` ok 1.74 s; 21 `--- PASS`, 0 `--- FAIL`.
- Non-GPU: `./data/` ok, `./httpfs/` ok, `./script/` ok; `./mag/`, `./draw/`, `./engine/`, `./oommf/` no test files (the last two with `-vet=off`, the upstream vet errors recorded before).
- Full script suite in the clone's `test/`: **180 OK, 1 failed**, 628 s. Standard problems are in it and passed (also in the archive gate below).
  - The failure: `bubbleshiftpos.mx3`, `position[0]: have -5.3248115399754825e-08 want -5.20721817016602e-08 +- 1e-10`, off by 1.18e-9 m, about one 1 nm mesh cell. Rerun 13 times with the same binary: **13/13 OK**, position[0] between -5.2071445e-08 and -5.2071453e-08 (spread about 1e-14). So 1 failure in 14 runs, and a jump of one whole cell. The script uses `shiftregions=true` and `ext_centerbubble()`, which shifts the grid by whole cells from the bubble position, and the GPU reductions accumulate with float atomics (`cuda/reduce.h`, `cuda/atomicf.h`, unchanged in logic from upstream), so the sum order varies from run to run; a shift decision near its threshold then flips by one cell. Compiled code is identical to `340ac4c8` (this round touched only `deploy/`), where the same test passed in both suite runs (gfx1100 181/181, gfx90a 181/181). The port does not touch `engine/` apart from the uname files. Classified as an intermittent test with a tolerance tighter than the one-cell shift resolution, not a port fault and not this delta.
- Boot line: `mumax 3.12 [linux_amd64 go1.22.12(gc) HIP-7.17]`, `commit hash: fbeec870`, `HIP Driver 7.17`, `arch=gfx1100, using generic amdgcnspirv image`.

Release archives, built from this tree (moved out of `deploy/build` after each build; tree clean):

```
cd deploy && GOBIN=<job dir>/bin101 ./deploy_linux_hip.bash <venv view of the 10.1 SDK>/_rocm_sdk_devel   # ROCm 10.1; exit 0
cd deploy && PATH=$FLEET_VENV/bin:$PATH GOBIN=<job dir>/bin102 ./deploy_linux_hip.bash                     # rocm-sdk path --root = ROCm 10.2; exit 0, 20 s
tar -xzf <archive> -C <empty dir>
cd <copies of the three scripts> && env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=0 ROCM_KPACK_DEBUG=1 <extract>/mumax3 -paranoid=false -cache "" -http "" <script>.mx3
```

- `mumax3.12+rocm10.1.amd0_linux.tar.gz`, 220,239,770 bytes, sha256 `a35b8b05627a2b60f7cc5ddfb2aa44e3728c83604ec785cc867457e1beb7575e`, 462 MB extracted. `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,410,401 bytes, sha256 `cbf884be3214fe6a071f2efc55ddfa33a9d38403de093ebf669f1658866938a8`, 363 MB extracted. Both: top level `.kpack LICENSE lib licenses mumax3 mumax3-convert mumax3-server`, no `lib/.kpack`; `.kpack` holds 50 files (25 archs); `env -i ldd mumax3` resolves every ROCm library and `rocm_sysdeps` inside the extract, only glibc pieces, libstdc++ and libgcc_s from the system.
- ROCm 10.2 archive gate: standardproblem4 exit 0, 6/6 OK, 11.7 s, final m = (-0.98461193, 0.12604560, 0.04326905); standardproblem5 exit 0, 3/3 OK, 11.0 s, (-0.23488352, -0.09453281, 0.02296199); rk4temperature exit 0, 3/3 OK, 2.5 s, `kpack: opened and cached archive: <extract>/.kpack/rand_lib_gfx1100.kpack`. Boot `HIP-7.17`, `commit hash: fbeec870`.
- ROCm 10.1 archive gate: standardproblem4 exit 0, 6/6 OK, 11.0 s, final m = (-0.98461199, 0.12604560, 0.04326905); standardproblem5 exit 0, 3/3 OK, 8.5 s, (-0.23488352, -0.09453280, 0.02296199); rk4temperature exit 0, 3/3 OK, 2.2 s, rocRAND code object from `<extract>/.kpack/rand_lib_gfx1100.kpack` (the lookup that failed for 10.1 libraries with the old `lib/.kpack` layout). Boot `HIP-7.16`.

Content checks: `python3 utils/jargon.py --port mumax3-3.12` clean. README "Build for AMD GPUs" present (unchanged this round). Not findings, per jeff: the embedded build paths (accepted) and the missing ROCm license texts (his open question).

CUDA no-regression gate: not run here (no CUDA toolkit on this host); stays with the mi355 host. This round touched only `deploy/`, which the CUDA build never reads.

Still owed for the line (not this platform): the windows gate and Windows archive (`bin\` layout), linux-gfx90a at `fbeec870` (wave64), the nvcc compile check.


## Release build in the manylinux_2_28 container (2026-12-05, primary)

The Linux release archive is built in jeff's manylinux_2_28 build container (ruling 2026-12-04, decision 3; the container and how builds run in it are described in the same section of cuSZ-0.19's, cupy-14.2's and catboost-1.2's notes): `jdaily-manylinux` on the mi300c fleet host, image `quay.io/pypa/manylinux_2_28_x86_64@sha256:d325f4e0a9735c2dd2f37e20ebd5e3c062ad21de0f33cdb8b932d094662f0c05` (AlmaLinux 8.10, glibc 2.28, gcc-toolset-14 gcc for cgo), run as the host user with `HOME=/work`. The script below uses the fork's `deploy/deploy_linux_hip.bash` unchanged (committed kernel images, no regeneration), Go 1.22.12 from go.dev, and `rocm[libraries,devel,device-all]==10.2.0` in a venv of the image's CPython 3.12.

Run 2026-12-05 at fbeec870 (2 min after the SDK install): `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,394,383 bytes, sha256 `f0c547fb61bc3eb526c99b534783a8f256ade35cbd617c6eebbcd581be71ed23`; the fork tree stayed clean. The executables now need at most GLIBC_2.3.2 (`mumax3` RUNPATH `$ORIGIN/lib`, NEEDED libamdhip64/libhipfft/libhiprand plus libresolv/libpthread/libc), against GLIBC_2.34 for the Ubuntu 24.04 builds above; the whole archive, bundled ROCm included, needs at most GLIBC_2.28 / GLIBCXX_3.4.22.

Driver-only gate (throwaway `docker run --rm` on mi300c with only /dev/kfd and /dev/dri, GPU 4 = MI300X, no ROCm in the image, the archive extracted into an empty directory, every run `env -i HOME=<dir> PATH=/usr/bin:/bin` under `ulimit -c 0`):

| Distro | glibc | standardproblem4 | standardproblem5 | rk4temperature |
|---|---|---|---|---|
| AlmaLinux 8.10 | 2.28 | 6/6 OK | 3/3 OK | 3/3 OK |
| Ubuntu 22.04.5 | 2.35 | 6/6 OK | 3/3 OK | 3/3 OK |

Boot line `mumax 3.12 [linux_amd64 go1.22.12(gc) HIP-7.17]`, `commit hash: fbeec870`. `LD_DEBUG=libs`: everything except glibc (libc, libdl, libm, libpthread, librt, libresolv, libnss_files, ld-linux), libstdc++ and libgcc_s initializes from the extract. The release build reruns this at the approved release commit.

```bash
#!/bin/bash
# mumax3-3.12 Linux release archive in the manylinux_2_28 container, with the fork's
# deploy/deploy_linux_hip.bash (committed kernel images, no regeneration). cgo uses the
# image's gcc-toolset gcc, so the executables bind glibc 2.28 like the bundled ROCm.
# Run as the host user with HOME=/work.
set -euo pipefail
SHA=${1:?usage: mumax3_build.sh <sha>}
IDX=https://stable.repo.amd.com/rocm/whl-next/
GOV=1.22.12
W=/work/mumax3
mkdir -p $W && cd $W
log() { echo "[$(date +%T)] $*"; }

if [ ! -x go/bin/go ]; then
  curl -fsSL https://go.dev/dl/go$GOV.linux-amd64.tar.gz | tar -xz
fi
export PATH=$W/go/bin:$PATH GOPATH=$W/gopath GOCACHE=$W/gocache GOBIN=$W/gobin
if [ ! -d src/.git ]; then git clone --quiet --single-branch -b release/3.12.amd0 https://github.com/AMD-Ecosystem/mumax3.git src; fi
git -C src fetch --quiet origin release/3.12.amd0
git -C src checkout --quiet --detach "$SHA"
[ -z "$(git -C src status --porcelain)" ] || { log "source tree not clean"; exit 1; }
log "src at $(git -C src rev-parse HEAD); $(go version); gcc $(gcc -dumpversion)"

if [ ! -x sdk/bin/rocm-sdk ]; then
  /opt/python/cp312-cp312/bin/python -m venv sdk
  sdk/bin/pip install -q --extra-index-url $IDX "rocm[libraries,devel,device-all]==10.2.0"
  sdk/bin/rocm-sdk init
fi
export PATH=$W/sdk/bin:$PATH
log "ROCm $(cat $(rocm-sdk path --root)/.info/version) at $(rocm-sdk path --root)"

rm -rf src/deploy/build
(cd src/deploy && ./deploy_linux_hip.bash) > deploy.log 2>&1 || { tail -30 deploy.log; log "deploy FAILED"; exit 1; }
tail -5 deploy.log
[ -z "$(git -C src status --porcelain --untracked-files=no)" ] || { log "deploy modified tracked files"; git -C src status --porcelain; }
mkdir -p out && rm -f out/* && cp src/deploy/build/mumax3*_linux.tar.gz out/
log "checks"
ALL= /work/check_artifacts.sh $W/out/*.tar.gz
log "done"
```

## CUDA no-regression compile at fbeec870 (job-local nvcc 12.8, 2026-12-05)

Evidence job, not a pipeline role: no lock taken, no stage or platform state changed. The mi355 nvcc host was unavailable, so this ran on a ROCm host (no NVIDIA GPU; compile and link only) with a toolkit installed inside the job directory. Verdict: **no CUDA-path regression**. Head `fbeec870` (`release/3.12.amd0`) and baseline `49fbeb0b` (`mirror-v3.12` tip = tag `v3.12`) configure, compile and link identically with the same toolkit, flags and dependencies; no error and no warning is new at the head. Nothing to fix.

Toolchain (all job-local, separate clones `<job dir>/head` and `<job dir>/base`, separate `GOPATH`/`GOCACHE` per clone):

- CUDA 12.8 Update 1 runfile `cuda_12.8.1_570.124.06_linux.run`, `sh <runfile> --silent --toolkit --toolkitpath=<job dir>/cuda --no-man-page --override --tmpdir=<job dir>/tmp`; `nvcc --version`: release 12.8, V12.8.93. cuFFT `libcufft.so.11`, cuRAND `libcurand.so.10`, driver stub `lib64/stubs/libcuda.so`.
- Go 1.22.12 (go.dev tarball, sha256 `4fa4f869...4d34`), `GOTOOLCHAIN=local`; host gcc 13.3.0 (Ubuntu 24.04) as nvcc's `-ccbin` (the Makefile default `/usr/bin/gcc`).

### Upstream CUDA build (regenerate PTX for sm_80, then go install)

```
export CUDA_HOME=<job dir>/cuda CUDA_CC=80 PATH=<job dir>/tools/go/bin:$CUDA_HOME/bin:$PATH
export CGO_CFLAGS="-I$CUDA_HOME/include" CGO_LDFLAGS="-L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs"
cd cuda && make realclean && make wrappers      # 64 x nvcc -std=c++03 -ccbin=/usr/bin/gcc --compiler-options -Werror --compiler-options -Wall -Xptxas -O3 -ptx -arch=compute_80 -code=sm_80
cd .. && go install -v github.com/mumax/3/...
go vet ./...
```

| | baseline v3.12 | head fbeec870 |
|---|---|---|
| `make wrappers` (64 kernels, nvcc + cuda2go) | rc 0, no warnings | rc 0, no warnings |
| `go install github.com/mumax/3/...` (8 executables) | rc 0 | rc 0 |
| `mumax3` NEEDED | `libcufft.so.11 libcurand.so.10 libcuda.so.1 libc.so.6` | same |
| `go vet ./...` | 75 lines, rc 1 | same 75 findings |

- The 64 generated `.ptx` files are byte-identical between the clones (`cmp`): the head's `#ifdef __HIP_PLATFORM_AMD__` branches in `cuda/reduce.h` and `cuda/atomicf.h` leave the nvcc preprocessing unchanged, and `cuda/cuComplex.h` (the HIP shim) is not on nvcc's include path (the CUDA rule passes no `-I.`; the kernels use `#include <cuComplex.h>`).
- The 65 regenerated `*_wrapper.go` differ between the clones only by the head's leading `//go:build !hip` line and blank line; the head's `cuda2go -backend=cuda` emits the tag, so a regenerated CUDA wrapper still stays out of a `-tags hip` build.
- `go vet`: identical findings after normalizing line numbers (every head offset is +2 from the added build tag); all pre-existing upstream findings (unsafe.Pointer in `cuda/cu`, `cuda/cufft`, `cuda/curand`, printf/unkeyed-field notes elsewhere).
- Undefined dynamic symbols of the packaged `mumax3` (`nm -D | grep ' U '`) are identical between the clones (62 `cu*` entry points).

### deploy/ and upstream's `deploy_linux.bash`

- `git diff --stat mirror-v3.12 fbeec870 -- deploy/ Makefile`: only three new files, `deploy/AMD_REVISION`, `deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`; `deploy/deploy_linux.bash`, `deploy/deploy_windows.ps1` and the top-level `Makefile` are byte-identical to `v3.12`, and no Makefile or Go file reads `deploy/`.
- Ran upstream's `deploy_linux.bash` from `deploy/` in each clone, with one line changed in a job copy: `export CUDA_HOME=/usr/local/cuda-${CUDAVERSION}` -> `export CUDA_HOME=<job dir>/cuda` (the script hard-codes the system path). `-lcuda` resolves through `LIBRARY_PATH=<job dir>/cuda/lib64/stubs`, since the script overwrites `CGO_LDFLAGS` without the stubs directory.

```
cd deploy && GOPATH=<job dir>/gopath-dep-<clone> LIBRARY_PATH=<job dir>/cuda/lib64/stubs bash <job copy of deploy_linux.bash> 12.8 80
```

Both clones: rc 0, ran through packaging, `build/mumax3.12_linux_cuda12.8.tar.gz` holds `mumax3`, `mumax3-convert`, `mumax3-server`, `LICENSE`, `lib/libcufft.so.11`, `lib/libcurand.so.10`; RUNPATH `$ORIGIN/lib`. A serial copy (`make -j 4` -> `make`) also passes in both.
- Upstream race (baseline too, not the port): the first run of the script in each clone, with both clones building at once on a cold cache, failed in `make -j 4` with `no PTX files for topologicalcharge-lattice.cu`. The `%_wrapper.go` rule's `rm -f $(basename $<)*.ptx` for `topologicalcharge.cu` deletes `topologicalcharge-lattice_80.ptx` that a parallel job just made (`hopf*` names do not collide this way). Identical in both clones; the rerun passed in both. Nothing for the port to change.

### Host side effect (fixed in this job)

NVIDIA's runfile creates the `/usr/local/cuda` symlink even with `--toolkit --toolkitpath=...` when `/usr/local` is writable (`/tmp/cuda-installer.log`: `[INFO]: Overwriting symlink`). This job's install and a concurrent CUDA job's install on the same host both made it (it ended up pointing at the other job's toolkit), and the upstream `cgoflags.go` files search `/usr/local/cuda` by default, as CMake's CUDA detection does. The symlink was removed (`rm /usr/local/cuda`, the link only) before any build here; no `/usr/local/cuda-12.8` or `ld.so.conf.d` entry was created. All builds above use explicit job paths. A third concurrent CUDA job recreated the link at 14:50 UTC, after the builds here finished; it was removed again at the end of this job.

## Lesson for moat-porting: the CUDA runfile's --toolkitpath still creates /usr/local/cuda

A job-local CUDA toolkit from NVIDIA's runfile (`--silent --toolkit --toolkitpath=<dir>`) is not fully job-local: when `/usr/local` is writable the installer also points `/usr/local/cuda` at `<dir>`, which turns CUDA on in every other job's auto-detecting build on the host (CMake, cgo defaults that search `/usr/local/cuda`). After the install, check `ls -l /usr/local/cuda` and remove the link if it is new; two concurrent installs leave it pointing at whichever finished last. A conda-forge prefix or NVIDIA's pip wheels avoid it.

## Ruling 2026-12-07: license texts the ROCm SDK does not ship

jeff ruled option (a) on the license texts missing from the ROCm 10.2.0 SDK wheels for libraries our archive copies (rocm_kpack, bzip2, libdrm and libdrm_amdgpu, elfutils libelf, xz liblzma, numactl libnuma, zstd, zlib): take each text from the exact upstream source version that TheRock commit 9a27442c51d1 (the SDK's `the_rock_commit` in share/therock/therock_manifest.json) builds, put it in the archive's `licenses/` folder beside the bundled ROCm components' files and NOTICES.txt, and link those exact source versions in the release notes. A file the SDK ships wins over ours, so the archive stays correct once the SDK ships the texts. A ROCm/TheRock issue asking the SDK to ship them and an open-source-office follow-up on the two LGPL libraries (libelf, libnuma) are drafted for jeff separately. The porter round that adds the texts follows once the set (versions, files, sha256) is gathered.

## Porter round 2026-12-07 (linux-gfx90a, porter): extra license texts in the Linux archive

Implements "Ruling 2026-12-07" for Linux, by jeff's request (the Windows script gets the same input in the Windows round). Host: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-, wave64), Ubuntu 24.04, gcc 13, Go 1.22.12 (job-local go.dev tarball, sha256 `4fa4f869...`, `GOTOOLCHAIN=local`), `HIP_VISIBLE_DEVICES=1`, everything under `ulimit -c 0`. ROCm 10.2.0 installed into the job venv (`"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"`, exit 0; `.info/version` 10.2.0, HIP 7.17; `share/therock/therock_manifest.json` `the_rock_commit` = `9a27442c51d1857d642a0990bdd5de19a55226aa`, the key of `data/rocm-licenses/therock-9a27442c51d1/`).

Fork `release/3.12.amd0` head now `783fab15` (pushed, fast-forward from `fbeec870`): `[ROCm] Release scripts: add license texts the ROCm root lacks`. Files: `deploy/deploy_linux_hip.bash` (+15), `README.md` (one sentence in the release-archive paragraph of "Build for AMD GPUs", where the release build is documented). No compiled source, image or Windows change. No MOAT path, TheRock commit or ROCm version in the fork.

### Change

`ROCM_EXTRA_LICENSES` (optional, environment variable like `REGENERATE`): after the SDK's `share/doc/<c>` folders and NOTICES.txt are copied, each subfolder of that directory is copied with `cp -R` into `licenses/<name>` unless `licenses/<name>` already exists (the SDK's folder wins). Files at the top of the directory are ignored; a value that is not a directory stops the build with `[ERROR] ROCM_EXTRA_LICENSES: ... is not a directory`. Unset or empty: nothing changes. Header comment and README describe it.

Release build input: the data directory also holds `tools/` (the libdrm notice generator and its file list) and `MANIFEST.md`. The file is skipped, but `tools/` is a folder and would be copied as `licenses/tools/` if the data directory were passed as it is. This round passed a staged copy holding only the eight component folders (`for c in bzip2 elfutils libdrm numactl rocm_kpack xz zlib zstd; do cp -R data/rocm-licenses/therock-9a27442c51d1/$c <dir>/; done`). Question for jeff: the release build should either stage the eight folders like this or `tools/` should move out of the per-component directory on main (for example to `data/rocm-licenses/tools/`), so the data directory itself can be passed.

### Builds at 783fab15 (ROCm 10.2.0)

```
cd deploy && ./deploy_linux_hip.bash                                   # rocm-sdk path --root (job venv); each build about 21 s
cd deploy && ROCM_EXTRA_LICENSES=<staged dir> ./deploy_linux_hip.bash
tar -tzf build/mumax3.12+rocm10.2.amd0_linux.tar.gz | sort
```

- Baseline built first at `fbeec870` with the same SDK: 101 entries. Without the input at `783fab15`: the same 101 entries (`diff` empty). Archive 193,397,426 bytes, sha256 `2d9e560fd708ce4dbdced1f97352a6b5e51d3ef0d1477dee8bea0e0e92e5de14`.
- With the input: `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,441,178 bytes, sha256 `c6bd571f674dd856eac071a1e9e57b3b6654619fbff1890d2ce743a4d60ca316`; listing = baseline + 31 entries, all under `licenses/` (8 folders, 23 files). `licenses/` now holds `NOTICES.txt amd_comgr bzip2 elfutils hip hipfft hiprand libdrm numactl rocfft rocm-core rocm_kpack rocprofiler-register rocr rocrand xz zlib zstd`. None of the eight names collides with an SDK folder in 10.2.0.
- sha256 of each copied file equals the checkout's (23/23, 0 mismatches), and each folder's file list equals the checkout's. Values (the license texts match MANIFEST.md): bzip2 LICENSE `c6dbbf82...`; elfutils COPYING `8ceb4b9e...`, COPYING-GPLV2 `8177f975...`, COPYING-LGPLV3 `da7eabb7...`, EXCERPT `c0f4e1de...`; libdrm NOTICES-from-source-headers.txt `ef4ad423...`; numactl LICENSE.LGPL2.1 `dc626520...`, README.md `56ea0c5b...`; rocm_kpack LICENSE `e071e8c7...`; xz COPYING `616a3ad2...`, COPYING.0BSD `0b01625d...`; zlib LICENSE `e32ff4e0...`; zstd LICENSE `70552664...`, COPYING `f9c375a1...`, EXCERPT `49ea9487...`; SOURCE.txt bzip2 `fca73575...`, elfutils `46c4ab30...`, libdrm `513f5931...`, numactl `e54d8969...`, rocm_kpack `1547a602...`, xz `efa6d8bf...`, zlib `9af7a9cd...`, zstd `05b71a4a...`.
- Library to folder (every `librocm_sysdeps_*` and `librocm_kpack` in the archive): `lib/librocm_kpack.so.0` rocm_kpack; `lib/rocm_sysdeps/lib/librocm_sysdeps_bz2.so` bzip2, `_drm.so.2` and `_drm_amdgpu.so.1` libdrm, `_elf.so.1` elfutils, `_liblzma.so.5` xz, `_numa.so.1` numactl, `_z.so.1` zlib, `_zstd.so.1` zstd. Nine libraries, eight folders, none unmapped; no other sysdeps library (MANIFEST finding 4) is bundled.
- Precedence: input with `hip/FAKE` and `zlib/`: `licenses/zlib/` added, `licenses/hip/` stays the SDK's (no FAKE). Nonexistent directory: exit 1 with the error line above.
- Fork tree clean after every build (`git status --porcelain` empty).

### Archive smoke (clean extract of the archive with the input, GPU 1)

```
tar -xzf mumax3.12+rocm10.2.amd0_linux.tar.gz -C <empty dir>
cd <copies of the three scripts> && env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=1 ROCM_KPACK_DEBUG=1 <extract>/mumax3 -paranoid=false -cache "" -http "" -o <out> <script>.mx3
```

Boot `mumax 3.12 [linux_amd64 go1.22.12(gc) HIP-7.17]`, `commit hash: 783fab15`, `HIP Driver 7.17, arch=gfx90a:sramecc+:xnack-, using generic amdgcnspirv image`. standardproblem4 exit 0, 6/6 OK, 11.6 s, first block (0.96696639, 0.12527972, 0), final m = (-0.98461187, 0.12604629, 0.04326890); standardproblem5 exit 0, 3/3 OK, 11.2 s, (-0.23488347, -0.09453280, 0.02296199); rk4temperature exit 0, 3/3 OK, 3.1 s, `kpack: opened and cached archive: <extract>/.kpack/rand_lib_gfx90a.kpack`. Same values as the `fbeec870` gates to within 1e-6.

### Gates

- `python3 utils/jargon.py --port mumax3-3.12`: clean. `utils/prose.py` on the commit body: clean.
- `python3 utils/check.py commits`: one line, `mumax3-3.12 4190e7f: Test Plan has no fenced command block`. Pre-existing, not this round: `4190e7f2` is the cherry-pick of the dev line's `a76378a3`, whose Test Plan is an indented block. It is validated on both Linux platforms and below every later commit, so it cannot be amended without rewriting the release branch; the new commit passes. Raise at the release squash, if there is one.

### Still owed

- Windows: `deploy_windows_hip.ps1` gets the same input in the Windows round, with the Windows-specific gap from MANIFEST finding 3 (`rocm_sysdeps_va*.dll`, `vaon12_drv_video.dll` if bundled; static bzip2/zlib/zstd/liblzma).
- Review of this delta, then linux-gfx90a and linux-gfx1100 revalidation at `783fab15` (packaging-only delta; the compiled tree is unchanged).
- CUDA compile check: unaffected, `deploy/` and README only.

## Review 2026-12-07 (linux-gfx90a, reviewer)

Scope: `fbeec870...783fab15` on `release/3.12.amd0` (`deploy/deploy_linux_hip.bash` +15, `README.md` one sentence), against "Ruling 2026-12-07" and the earlier rulings. Verdict: changes requested, one finding.

1. **The precedence check cannot see an SDK-supplied folder, so the input shadows the SDK's texts instead of yielding to them** (`deploy/deploy_linux_hip.bash:100`; same claim in the header comment lines 15-19, README.md:139 "a folder of the same name from the ROCm installation takes precedence", and the commit body "so the archive keeps the ROCm root's own texts once it ships them"). The test is `[ ! -e $BUILDDIR/licenses/$c ]`, and at that point `licenses/` holds only the fixed list at line 92 (`hip rocr amd_comgr hipfft rocfft hiprand rocrand rocprofiler-register rocm-core`) plus NOTICES.txt. None of those names can match any of the eight input folders, so the check never fires on real input; the `hip/FAKE` test in the porter round exercised a case that cannot occur. When the SDK does ship one of these texts, the script never copies it (it is not in the fixed list) and ships ours in its place. That contradicts the ruling ("A file the SDK ships wins over ours, so the archive stays correct once the SDK ships the texts"), and under the release-line model (a new ROCm minor is built from the same released commit, with no source change) the released script is the only place that can make the SDK win. Reproduced with a stub ROCm root holding `share/doc/zlib/` and `lib/rocm_sysdeps/share/doc/bzip2/` and an input holding `zlib/ bzip2/ hip/`, running lines 90-104 verbatim: `licenses/zlib` and `licenses/bzip2` came out as the input's, and only `licenses/hip` as the SDK's. The second location is where TheRock already puts sysdeps license texts for the native packages (MANIFEST.md: TheRock PR 10387 installs `lib/rocm_sysdeps/share/doc/<name>/`); the core wheel's top-level `share/doc` is the other candidate. Fix: for each input folder `c`, if `$ROCM/share/doc/$c` or `$ROCM/lib/rocm_sysdeps/share/doc/$c` exists, copy that folder into `licenses/$c` (and skip ours); else, if `licenses/$c` does not exist, copy ours. Keep the existing `-e` test as the guard against the fixed-list names and NOTICES.txt. Make the comment, README sentence and commit text say what the code then does (an SDK folder of the same name in either location is used instead). The texts' folder names already follow upstream project names (bzip2, libdrm, zlib...), as TheRock's PR 10387 names do; a different SDK name cannot be matched by any rule and needs no handling now.

Checked, no finding: unset or empty `ROCM_EXTRA_LICENSES` skips the block entirely, and `BUILDDIR` is `rm -rf`'d at line 35, so a previous build with the input cannot leak folders into a later build without it (the archive content is the previous archive's; the gzip bytes carry mtimes and never matched between builds anyway). An empty input directory (unmatched glob) copies nothing; files at its top level are ignored; a non-directory value exits 1. No MOAT path, TheRock commit or ROCm version is in the diff or the commit message. `utils/jargon.py --port mumax3-3.12` clean (after fetching `mirror-v3.12` into the clone), `utils/prose.py` on the commit body clean, `utils/check.py commits` reports only the pre-existing `4190e7f` Test Plan item the porter already recorded; title 61 chars, `[ROCm]` prefix correct (release script for the ROCm build), AI disclosure present, no trailer.

Open for jeff, not a fork defect: the porter's question about `tools/` sitting inside `data/rocm-licenses/therock-9a27442c51d1/` (passing that directory as it is would add `licenses/tools/`). Either the release build stages the eight folders, or `tools/` moves out on main.

## Porter round 2026-12-07b (linux-gfx90a, porter): the ROCm root's license folders win

Answers "Review 2026-12-07" finding 1, with the rule jeff set for all three release lines that carry these texts (mumax3-3.12, cuSZ-0.19, catboost-1.2): for each subfolder `<name>` of the extra-licenses directory, if the ROCm root has `share/doc/<name>` or `lib/rocm_sysdeps/share/doc/<name>` (where TheRock installs sysdeps license texts in its native packages, TheRock PR 10387), the archive gets that folder and not ours; otherwise ours; a name already present in `licenses/` is still never overwritten. Host: MI250X / MI250 (gfx90a:sramecc+:xnack-), Ubuntu 24.04, Go 1.22.12 (go.dev tarball sha256 `4fa4f869...4d34`, `GOTOOLCHAIN=local`), `HIP_VISIBLE_DEVICES=1`, everything under `ulimit -c 0`. ROCm 10.2.0 in the job venv (`"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-all]==10.2.0"`, rc 0; `.info/version` 10.2.0, `the_rock_commit` `9a27442c51d1857d642a0990bdd5de19a55226aa`). The real SDK root's `lib/rocm_sysdeps/share/doc` holds only `expat` and `mpfr`, and its `share/doc` none of the eight names.

Fork `release/3.12.amd0` head now `e397193a` (pushed, fast-forward from `783fab15`): `[ROCm] Release scripts: prefer the ROCm root's license folders`. `deploy/deploy_linux_hip.bash` (loop body and header comment) and the README sentence in "Build for AMD GPUs"; both state the rule above (share/doc first, then lib/rocm_sysdeps/share/doc; a name already in `licenses/` never overwritten). Loop: skip non-directories and names already in `licenses/`; else use `$ROCM/share/doc/$c` or `$ROCM/lib/rocm_sysdeps/share/doc/$c` if a directory, else the input folder; `cp -R` into `licenses/$c`.

### Tests (each build `cd deploy && rm -rf build && [ROCM_EXTRA_LICENSES=<dir>] ./deploy_linux_hip.bash [<root>]`, about 20 s)

Input `<dir>` = the eight folders staged from this checkout's `data/rocm-licenses/therock-9a27442c51d1/` (`for c in bzip2 elfutils libdrm numactl rocm_kpack xz zlib zstd; do cp -R .../$c <dir>/; done`; `tools/` left out as in the previous round). Fake ROCm root = `cp -al` of the SDK's `_rocm_sdk_devel` (with `_rocm_sdk_libraries` symlinked beside it for the kpack files) plus `share/doc/zlib/LICENSE.sdk` and `lib/rocm_sysdeps/share/doc/bzip2/LICENSE.sdk`. Baselines built from a worktree at `783fab15` with the same SDK, Go and caches.

| Build | Entries | Result |
|---|---|---|
| 783fab15, no input | 101 | |
| e397193a, no input | 101 | listing identical to 783fab15 (`diff` empty) |
| 783fab15, input, real SDK | 132 | |
| e397193a, input, real SDK | 132 | listing identical; 23/23 files of the eight folders have the same sha256 as at 783fab15 and as the checkout's data |
| 783fab15, input, fake root | 132 | licenses/zlib and licenses/bzip2 are ours (the reviewer's defect reproduced) |
| e397193a, input, fake root | 130 | `licenses/zlib/LICENSE.sdk` and `licenses/bzip2/LICENSE.sdk` only (from the SDK root, our LICENSE and SOURCE.txt absent); the other six folders identical to the real-SDK build |
| e397193a, input + `hip/FAKE` + top-level file, fake root | 130 | listing identical to the row above: `licenses/hip` stays the SDK's, the file is ignored |
| e397193a, nonexistent input | | exit 1, `[ERROR] ROCM_EXTRA_LICENSES: ... is not a directory` |

Fork tree clean after every build. Archives at e397193a: no input 193,395,701 bytes, sha256 `cb87b7475042edc1ff8e1c3ec58701e8f416fb1a33ffbdb38d2d57d664b9f0d9`; with the input `mumax3.12+rocm10.2.amd0_linux.tar.gz` 193,442,681 bytes, sha256 `c966106645d8c380ac6ab1aa67b4ce25e26bc4bca3e6f911a085c1b93f4ec46e` (gzip bytes carry mtimes, so archive hashes differ per build; the per-file hashes are what is compared).

### Archive smoke (clean extract of the archive with the input, GPU 1)

```
tar -xzf mumax3.12+rocm10.2.amd0_linux.tar.gz -C <empty dir>
cd <copies of the three scripts> && env -i HOME=<dir>/home PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=1 ROCM_KPACK_DEBUG=1 <extract>/mumax3 -paranoid=false -cache "" -http "" <script>.mx3
```

Boot `mumax 3.12 [linux_amd64 go1.22.12(gc) HIP-7.17]`, `commit hash: e397193a`, `HIP Driver 7.17, arch=gfx90a:sramecc+:xnack-, using generic amdgcnspirv image`. standardproblem4 exit 0, 6/6 OK, 11.4 s, final m = (-0.98461181, 0.12604637, 0.04326890); standardproblem5 exit 0, 3/3 OK, 11.1 s, (-0.23488347, -0.09453282, 0.02296200); rk4temperature exit 0, 3/3 OK, 3.0 s, `kpack: opened and cached archive: <extract>/.kpack/rand_lib_gfx90a.kpack`. Same as the `783fab15` smoke to within 1e-6.

### Gates

- `python3 utils/jargon.py --port mumax3-3.12`: clean (needs a local `mirror-v3.12` branch in the clone: `git branch mirror-v3.12 origin/mirror-v3.12`). `utils/prose.py` on the commit body: clean.
- `python3 utils/check.py commits`: only the pre-existing `4190e7f: Test Plan has no fenced command block` (see the previous round); `e397193a` passes (title 63 chars, `[ROCm]`, AI disclosure, fenced Test Plan, no trailer).

### Still owed

- Review of `783fab15...e397193a`, then linux-gfx90a and linux-gfx1100 revalidation at `e397193a` (packaging-only delta).
- cuSZ-0.19 and catboost-1.2 need the same rule in their release scripts (their own rounds).
- jeff's open question from the previous round: stage the eight folders in the release build, or move `tools/` out of `data/rocm-licenses/therock-9a27442c51d1/` on main.
- Windows script and CUDA compile check as before (`deploy/` and README only).

## Review 2026-12-07b (linux-gfx90a, reviewer)

Scope: `783fab15^..e397193a` on `release/3.12.amd0` (both license commits together: `deploy/deploy_linux_hip.bash` lines 8, 16-21 and 98-111, the README sentence in "Build for AMD GPUs"), against "Ruling 2026-12-07" and "Review 2026-12-07" finding 1. Verdict: review passed, no findings. Finding 1 of the previous review is resolved.

Checked, no finding:

- Order matches the rule: per input subfolder, the `licenses/<name>` guard comes first (line 102), so a fixed-list name (`hip` etc.) or `NOTICES.txt` is never overwritten even when the ROCm root also has that folder; then `$ROCM/share/doc/<name>`, then `$ROCM/lib/rocm_sysdeps/share/doc/<name>` (line 103, first directory wins); else the input folder (line 109). Lines 98-111 run verbatim against a stub root (`share/doc/{hip,zlib}`, `lib/rocm_sysdeps/share/doc/{bzip2,zlib}`, a plain file `share/doc/xz`) with an input of `hip zlib bzip2 xz NOTICES.txt/` folders plus a top-level file, into a `licenses/` already holding `hip/` and `NOTICES.txt`: `zlib` came from `share/doc` (not sysdeps), `bzip2` from sysdeps, `xz` ours (an SDK file of that name is not a folder), `hip` kept the ROCm copy, the `NOTICES.txt/` folder and the top-level file were skipped, rc 0. Nonexistent input: exit 1 with the `[ERROR]` line. Empty value: block skipped. Empty directory (unmatched glob): nothing copied, rc 0. `cp -R` always targets a path the guard proved absent, so it creates `licenses/<name>` rather than nesting; trailing-slash input paths from the `*/` glob copy as the folder itself.
- Without the input the archive is unchanged (block not entered; `BUILDDIR` is removed at line 37), matching the porter's 101-entry listing diff.
- Header comment (lines 16-21), README sentence and the `e397193a` commit body all state the same rule and order. The `783fab15` body's precedence claim was false for that commit alone; `e397193a`'s body explains and corrects it, and the branch is not rewritten, so it is not actionable (worth fixing in the text if the release is ever squashed).
- No MOAT vocabulary, TheRock commit or ROCm version in the diff or either commit message. `utils/jargon.py --port mumax3-3.12` clean (with a local `mirror-v3.12` branch in the clone); `utils/prose.py` clean on both bodies; `utils/check.py commits` reports only the pre-existing `4190e7f` Test Plan item. Titles 61 and 62 chars, `[ROCm]` correct (ROCm release script), AI disclosure present, fenced Test Plans, no trailer. The Test Plan's `../test` scripts exist. Fork tree clean.
- No GPU source or build change, so no fault class applies; revalidation at `e397193a` on linux-gfx90a and linux-gfx1100 is still owed (packaging-only delta).

Still open for jeff, not a fork defect: stage the eight folders in the release build, or move `tools/` out of `data/rocm-licenses/therock-9a27442c51d1/` on main.

Filed 2026-12-07 for the license-texts ruling: https://github.com/ROCm/TheRock/issues/10555 (jeff approved the draft; packaging facts only, the LGPL source question is for the open-source office separately). When the wheels ship the texts, the archive packaging prefers the SDK copies by itself.

## Open-source office answer (2026-12-07)

AMD's open-source office answered jeff's 2026-12-04 license review request for the binary release (GPL-3.0 mumax3 with the bundled ROCm runtime): fine to proceed, provided mumax3 depends on the ROCm libraries and not the other way around, since putting them in one archive adds no reciprocal obligation (their analogy: a GIMP download that includes an MSVC runtime component); the obligations run from mumax3 to the libraries. That is the case (mumax3 loads the HIP runtime, hipFFT, hipRAND and their dependencies; nothing in ROCm depends on mumax3), so the publishing hold from decision 9 (2026-12-04) lifts once jeff confirms it to them. The LGPL source question for the bundled elfutils and numactl libraries goes to the office in the same reply.

Open-source office, 2026-12-07 (answer to the LGPL follow-up on elfutils and numactl): the corresponding-source concern was "too paranoid"; getting TheRock to include the licenses is the right thing. The archive ships the texts from data/rocm-licenses as built; no source archive or written offer is needed. License questions for this archive are closed.

## Validation 2026-12-08 (windows-gfx1151, validator): GPU gate passes; the Windows release script fails on the documented command

Head `e397193a` (`release/3.12.amd0`), src checked out there, tracked tree clean. Host: Windows 11, AMD Radeon 8060S (gfx1151, wave32), Go 1.24.5 (`GOTOOLCHAIN=local`), Strawberry MinGW gcc/gendef/dlltool/objdump, ROCm 10.2.0 from `https://stable.repo.amd.com/rocm/whl-next/` (`pip install "rocm[libraries,devel,device-all]==10.2.0"` into a venv under `D:/Develop/mx3/sdk102venv`; `.info/version` 10.2.0, HIP 7.17, `the_rock_commit` `9a27442c51d1857d642a0990bdd5de19a55226aa`, so `data/rocm-licenses/therock-9a27442c51d1/` applies). Verdict: validation-failed (plain), for a packaging defect; the GPU runs below passed.

### Build with the documented command

```
cd deploy && .\deploy_windows_hip.ps1        # PATH: venv Scripts (rocm-sdk), Go, MinGW; GOBIN outside the clone
```

- Compile and DLL bundling succeeded: `go install -tags hip` exit 0; `bin\` holds mumax3.exe, mumax3-convert.exe, mumax3-server.exe, amd_comgr.dll (127 MB), amdhip64_7.dll, hipfft.dll, hiprand.dll, hiprtc0717.dll, hiprtc-builtins0717.dll, rocfft.dll, rocfft_rtc_helper.exe, rocm_kpack.dll, rocrand.dll; `.kpack\` 44 files, 22 archs (gfx908 gfx90a gfx1010-1012 gfx1030-1036 gfx1100-1103 gfx1150-1153 gfx1200 gfx1201; the Windows SDK has no gfx942/950/1250). The missing-import check passed.
- **The script then aborts, no zip is produced** (defect 1): the Windows 10.2.0 SDK ships `share/doc` folders only for amd_comgr, hipfft, hiprand, rocfft, rocm-core, rocrand (plus others not bundled); there is no `hip`, `rocr`, `rocprofiler-register` folder (three warnings, fine) and **no `share/doc/NOTICES.txt`**, so the unconditional `Copy-Item "$ROCM/share/doc/NOTICES.txt"` at `deploy_windows_hip.ps1:148` throws `PathNotFound` under `$ErrorActionPreference = "Stop"` before `Compress-Archive`. The Linux script is conditional on it; the Windows one needs the same guard.
- **The Windows script has no `ROCM_EXTRA_LICENSES` input at all** (defect 2; `grep EXTRA_LIC deploy/deploy_windows_hip.ps1` empty; only the Linux script got it in the 2026-12-07 rounds, which said the Windows round would follow). The only bundled library without an SDK license folder on Windows is `rocm_kpack.dll`: no `rocm_sysdeps` DLL is bundled (the SDK's `lib/rocm_sysdeps/bin` holds rocm_sysdeps_va.dll, rocm_sysdeps_va_win32.dll, vaon12_drv_video.dll, none imported by the exe or the bundled DLLs), so MANIFEST finding 3's VA libraries do not apply to this archive. Mapping of bundled files to license folders: amd_comgr.dll amd_comgr, amdhip64_7.dll and hiprtc*.dll hip (absent from the SDK, so no hip folder), hipfft hipfft, hiprand hiprand, rocfft + rocfft_rtc_helper rocfft, rocrand rocrand, rocm_kpack rocm_kpack (only from our extra texts).

### Stand-in archive (hand-finished, for the gate only)

The build folder `deploy/build/mumax3.12+rocm10.2.amd0_windows/` was completed by hand with `licenses/rocm_kpack/` copied from `data/rocm-licenses/therock-9a27442c51d1/rocm_kpack` and zipped as the script's last line does (`Compress-Archive -Path <folder>/*`; the `.kpack` folder is included). This is NOT the script's output, so it is not a release candidate.

- `D:\Develop\mx3\mumax3.12+rocm10.2.amd0_windows.zip`, 168,585,092 bytes, sha256 `b948da33065a14e25cc9fb7ddcf4478e936cca301c1726df69cf5acc84871697`. Contents `bin\`, `.kpack\` (44), `licenses\` (amd_comgr hipfft hiprand rocfft rocm-core rocm_kpack rocrand), `LICENSE`. No NOTICES.txt, no hip/rocr/rocprofiler-register folders (the SDK lacks them).

### Driver-only gate (extract of the stand-in archive)

Expanded into a fresh directory; each run in a fresh PowerShell with `PATH=C:\Windows\System32;C:\Windows` only (no ROCm SDK, no Go, no MinGW on PATH; no ROCM_PATH/HIP_PATH), `ROCM_KPACK_DEBUG=1`, working copies of the project's `test/` scripts, `<extract>\bin\mumax3.exe -paranoid=false -cache= -http= <script>.mx3`, one process at a time.

- Boot: `mumax 3.12 [windows_amd64 go1.24.5(gc) HIP-7.17]`, `commit hash: e397193`, `AMD Radeon(TM) 8060S Graphics, HIP Driver 7.17, arch=gfx1151, using generic amdgcnspirv image`.
- standardproblem4: exit 0, all expectations OK, 14.7 s; first block (0.96696639, 0.12527956, 0), final m = (-0.98461187, 0.12604561, 0.04326905). Linux gfx90a record: (-0.98461181, 0.12604637, 0.04326890); gfx1100: (-0.98461193, 0.12604560, 0.04326905).
- standardproblem5: exit 0, 3/3 OK, 10.0 s; (-0.23488352, -0.09453281, 0.02296199); Linux (-0.23488347, -0.09453282, 0.02296200).
- rk4temperature (hipRAND): exit 0, 3/3 OK, 3.4 s; m = (-0.00099450, 0.00087325, 0.83649778).
- `ROCM_KPACK_DEBUG=1`: rocrand.dll's kernel loaded from `D:\Develop\mx3\gate\ex\.kpack\rand_lib_gfx1151.kpack` (3,594,304 bytes) via the pattern `..\.kpack\rand_lib_@GFXARCH@.kpack` relative to `bin\`; the `bin\.kpack` and generic-gfx11 candidates were "not found", as expected.
- `-cache ""` loses its empty argument through PowerShell (the first sp4 run took `-http` as the cache path, harmless: a kernel-cache warning); later runs use `-cache= -http=`.
- Not run: the full 181-script suite and `go test` on this host (laptop safety; the Linux records cover them at the same compiled tree, `deploy/` is the only delta since `4190e7f2`).

### Verdict and what is owed

- Compiled tree identical in effect to what linux-gfx90a and linux-gfx1100 validated; the Windows GPU gate passes with driver-only PATH. Plain `validation-failed` because the documented Windows release command does not produce the archive (defect 1) and lacks the extra-licenses input the ruling requires (defect 2). Porter: (1) guard the NOTICES.txt copy; (2) add `ROCM_EXTRA_LICENSES` with the Linux rule (ROCm root's `share/doc/<name>` or `lib/rocm_sysdeps/share/doc/<name>` wins, else the input folder, never overwrite a name already in `licenses/`), README sentence for Windows; (3) the release build needs the eight-folder staging or `tools/` moved (jeff's open question). Then a Windows rerun of the build and the gate (about 15 minutes; the SDK venv and Go are already in place at `D:/Develop/mx3`).
- CUDA gate: not run (no Linux CUDA toolkit here).

## Porter round 2026-12-08 (windows-gfx1151, porter): Windows release script

Answers "Validation 2026-12-08 (windows-gfx1151, validator)" defects 1 and 2. Host: Windows 11, Radeon 8060S (gfx1151), Windows PowerShell 5.1, Go 1.24.5 (`GOTOOLCHAIN=local`), Strawberry MinGW gcc/gendef/dlltool/objdump, ROCm 10.2.0 in `D:/Develop/mx3/sdk102venv` (the validator's venv; `rocm-sdk path --root` = `_rocm_sdk_devel`, `the_rock_commit` `9a27442c51d1`). MOAT main at `1fb61a5a`, so `data/rocm-licenses/therock-9a27442c51d1/` holds the eight component folders and MANIFEST.md only (`tools/` moved to `data/rocm-licenses/tools/` on main, which answers the earlier staging question: the folder is passed as it is).

Fork `release/3.12.amd0` head now `b01245b2` (pushed, fast-forward from `e397193a`), two commits, `deploy/deploy_windows_hip.ps1` and one README sentence only:

- `3ab9b0af` `[ROCm] Windows release script: allow a ROCm root without NOTICES.txt`: the NOTICES.txt copy is now `Test-Path`-guarded with a warning, like the component folders above it. Correction to the validation note: the Linux script does NOT guard it (`deploy_linux_hip.bash:97` is a plain `cp` under `set -e`, as are the component copies at :95); it works only because the Linux 10.2.0 SDK ships NOTICES.txt and every listed folder. Not changed this round (Windows scope); it would fail the same way on a Linux ROCm root without the file.
- `b01245b2` `[ROCm] Windows release script: add license texts the ROCm root lacks`: `[String]$ROCM_EXTRA_LICENSES = $env:ROCM_EXTRA_LICENSES` (parameter, house style of the script, defaulting to the Linux variable name), same rule as Linux: per subfolder `<name>` (`Get-ChildItem -Directory`, so top-level files and hidden folders are skipped), skip if `licenses/<name>` exists, else `$ROCM/share/doc/<name>`, else `$ROCM/lib/rocm_sysdeps/share/doc/<name>` (first directory wins), else the input folder; `Copy-Item -Recurse` to the absent `licenses/<name>`. A value that is not a directory throws `ROCM_EXTRA_LICENSES: <path> is not a directory`. `-LiteralPath` throughout for input-derived names. README "Build for AMD GPUs" release paragraph, after the Linux sentence: "With `deploy_windows_hip.ps1`, pass the same directory as `-ROCM_EXTRA_LICENSES <directory>` or set the same environment variable." No license text, MOAT path, TheRock commit or ROCm version in the fork.

### Rule test (license section run verbatim, stub roots)

`agent_space/mx3-lic-harness.ps1` extracts the script's lines from "# License files of the bundled ROCm components" to before "# Finally" and runs them under PowerShell 5.1. Input folders `hip zlib bzip2 xz NOTICES.txt` plus a top-level `MANIFEST.md`.

- Root A (`share/doc/{hip,zlib}`, `share/doc/NOTICES.txt`, `share/doc/xz` as a plain file, `lib/rocm_sysdeps/share/doc/{bzip2,zlib}`): `hip` = SDK (fixed list), `zlib` = share/doc (not sysdeps), `bzip2` = sysdeps, `xz` = ours, `NOTICES.txt` = the SDK file (input folder of that name skipped), MANIFEST.md not copied.
- Root B (empty share/doc): all five folders ours, NOTICES warning, no failure.
- No input: block skipped. Empty input directory: nothing copied. Nonexistent input: throws with the message above.

### Builds at the final tree (documented command from `deploy\`, each 70-110 s)

```
cd deploy
.\deploy_windows_hip.ps1
.\deploy_windows_hip.ps1 -ROCM_EXTRA_LICENSES D:\Develop\moat\data\rocm-licenses\therock-9a27442c51d1
```

(PATH: venv `Scripts`, Go, `C:\Strawberry\c\bin`; GOBIN/GOPATH/GOCACHE under `D:/Develop/mx3`; wrapper `agent_space/mx3-build.ps1`.) Both exit 0 with warnings for `hip`, `rocr`, `rocprofiler-register` and NOTICES.txt; the zip is written.

- No input: 65 entries, 168,583,983 bytes, sha256 `90a7cbf91366caba989f8a2bbee9b5be76371c8ad43b0e4c3886d7dc4c874388`; `licenses\` = amd_comgr hipfft hiprand rocfft rocm-core rocrand.
- With the input, rebuilt after committing so the embedded commit hash is `b01245b`: `D:\Develop\mx3\porter1208\final\mumax3.12+rocm10.2.amd0_windows.zip` (copy of `deploy\build\...zip`), 168,637,899 bytes, sha256 `ba1be3c3c4c38898811aa07b2df00b00d5cc55230df871b07720e1e2cd9d5bda`, 88 entries = no-input listing + 23 files under `licenses\` (an earlier with-input build of the same tree before the commit, hash `3ab9b0a`, had the identical listing). `licenses\` = amd_comgr bzip2 elfutils hipfft hiprand libdrm numactl rocfft rocm-core rocm_kpack rocrand xz zlib zstd; no `tools`, no MANIFEST.md. From `Expand-Archive` into a fresh folder: the six SDK folders are identical to the SDK's `share/doc/<c>` (`diff -r`), and all 23 files of the eight input folders have the checkout's sha256 (bzip2 2, elfutils 5, libdrm 2, numactl 3, rocm_kpack 2, xz 3, zlib 2, zstd 4).
- Fork tree clean after every build (`git status --porcelain` empty).

### Archive smoke (fresh `Expand-Archive` of the final zip)

`<extract>\bin\mumax3.exe -paranoid=false -cache= -http= standardproblem4.mx3` from a working copy of `test/standardproblem4.mx3`, in a fresh PowerShell with `PATH=C:\Windows\System32;C:\Windows` only, no ROCM_PATH/HIP_PATH, fresh `AMD_COMGR_CACHE_DIR` (runner `agent_space/mx3-smoke.ps1`, 180 s cap). Run only after the other session's warp GPU suite on this laptop had ended (one GPU process at a time). Boot `mumax 3.12 [windows_amd64 go1.24.5(gc) HIP-7.17]`, `commit hash: b01245b`, `AMD Radeon(TM) 8060S Graphics, HIP Driver 7.17, arch=gfx1151, using generic amdgcnspirv image`. Exit 0, 6/6 OK, 17.6 s; first block (0.96696633, 0.12527966, 0), final m = (-0.98461193, 0.12604576, 0.04326905); the validator's stand-in run at `e397193a`: (-0.98461187, 0.12604561, 0.04326905). Full Windows validation (sp5, rk4temperature, kpack check) is the validator's rerun at `b01245b2`.

### For jeff (not fork defects)

- The rule copies every input folder, so the Windows archive also carries libdrm, elfutils and numactl (Linux-only libraries, not in the Windows SDK) and bzip2, xz, zlib, zstd (static in TheRock's Windows build; MANIFEST finding 3 did not check which DLLs embed them). Only rocm_kpack maps to a bundled DLL for certain. Extra texts are harmless; a Windows-specific input set is the alternative.
- The Windows 10.2.0 SDK ships no `share/doc/hip`, yet the archive bundles `amdhip64_7.dll`, `hiprtc0717.dll` and `hiprtc-builtins0717.dll`, so HIP's license text is missing from the Windows archive (`rocr` and `rocprofiler-register` are not bundled on Windows, so their warnings are harmless). Adding a `hip` folder to `data/rocm-licenses/therock-9a27442c51d1/` would fill it with no fork change: on Windows `licenses/hip` is absent so the input is used, on Linux the SDK's `hip` folder is copied first and wins. NOTICES.txt is also absent from the Windows SDK. Both belong with TheRock issue 10555.

### Gates

- `python utils/jargon.py --port mumax3-3.12`: clean (after `git branch mirror-v3.12 FETCH_HEAD` from `git fetch origin mirror-v3.12` in the clone). `utils/prose.py` on both bodies: clean.
- `python utils/check.py commits`: only the pre-existing `4190e7f: Test Plan has no fenced command block`; both new commits pass (titles 68 chars, `[ROCm]`, AI disclosure, fenced Test Plan, no trailer).
- `moatlib.py protect-fork mumax3-3.12` run on the clone before the push (the clone had no pre-push hook).
- Orient: `detect_arch` found no hipInfo on PATH in the worktree, so the session ran with `MOAT_PLATFORM=windows-gfx1151`.
- CUDA compile check: not run (no CUDA path touched; `deploy/` and README only).

## Review 2026-12-09 (linux-gfx90a, reviewer)

Scope: `e397193a..b01245b2` on `release/3.12.amd0` (`3ab9b0af`, `b01245b2`: `deploy/deploy_windows_hip.ps1` lines 6-7 and 149-174, the README sentence in "Build for AMD GPUs"), against "Validation 2026-12-08 (windows-gfx1151, validator)" defects 1 and 2 and the Linux rule at `deploy_linux_hip.bash:98-111`. Verdict: review passed, no findings. Reviewed from the code and the porter's recorded PS 5.1 stub-root runs and archive listings; no PowerShell on this host (installing a job-local pwsh was refused by the session's permission policy), so nothing was executed here.

Checked, no finding:

- Under `$ErrorActionPreference = "Stop"`: the NOTICES.txt copy (149-153) is now `Test-Path`-guarded with a warning, the same pattern as the component loop at 142-148, so the Windows SDK without the file no longer aborts before `Compress-Archive`. The new block uses no cmdlet that throws on a normal path: `Test-Path` returns booleans, `Get-ChildItem -LiteralPath ... -Directory` on a proven container, and `Copy-Item` only to a destination the guard at 164 proved absent. The only throw is the deliberate one at 160.
- File vs folder tests: input checked with `-PathType Container` (a file or nonexistent path throws, matching Linux `[ -d ] || exit 1`); the existing-name guard at 164 has no `-PathType`, so a file *or* folder already in `licenses/` (NOTICES.txt, `hip`) blocks, matching Linux `[ ! -e ]`; the ROCm-root candidates use `-PathType Container`, so a plain file of that name in `share/doc` falls through to the input, matching Linux `[ -d $sdk ]`. Order is the same: guard, `share/doc/<name>`, `lib/rocm_sysdeps/share/doc/<name>`, input.
- Control flow: `break` (169) and `continue` (164) sit in `foreach` statements, not a `ForEach-Object` pipeline, so they leave only the inner loop and skip to the next input folder respectively.
- Copy semantics: destination `licenses/<name>` never exists at the copy (guard at 164), so `Copy-Item -Recurse` creates it with the source's contents rather than nesting `licenses/<name>/<name>`; the porter's with-input archive has all 23 files of the eight folders at the checkout's sha256 and the six SDK folders `diff -r`-identical to `share/doc`.
- Paths: every input-derived path uses `-LiteralPath` and is a single quoted or variable argument, so spaces and wildcard characters in the input or in `$ROCM` (absolute, from `Resolve-Path`) are safe. A relative `-ROCM_EXTRA_LICENSES` resolves against the PowerShell location, which is `deploy\` at line 158 (`Push-Location`/`Pop-Location` at 45-48 and the `Set-Location ../deploy` at 65 restore it), the same base as the Linux script, which also runs from `deploy/`. Unset env var binds `$null` to `[String]` as `""`, so the block is skipped, as Linux `-n` skips an empty value.
- Small divergence, not a defect: `Get-ChildItem` without `-Force` skips folders with the Hidden attribute, while bash `*/` skips dot-named folders; the porter's note says hidden folders are skipped, which is true in the Windows sense only. The input is a curated license directory, so it has no practical effect.
- The Linux script still copies NOTICES.txt and the fixed component folders unguarded (`deploy_linux_hip.bash:94-97`); outside this delta and correct for the Linux SDK, which ships them. The porter recorded it; only a concern if a Linux ROCm root without those files becomes a supported input.
- README: the added sentence names the Windows parameter and environment variable correctly, and the rule sentence after it now covers both scripts.
- Commits: titles 68 and 68 chars, `[ROCm]` correct (ROCm release script only), AI disclosure, fenced Test Plans, no trailer; bodies' claims (Windows SDK lacks NOTICES.txt and a rocm_kpack license; plain-file fallthrough; top-level files ignored; nonexistent path stops) match the code and the validator's and porter's records. `utils/jargon.py --port mumax3-3.12` clean (local `mirror-v3.12` branch made from `origin/mirror-v3.12`); `utils/prose.py` clean on both bodies; `utils/check.py commits` reports only the pre-existing `4190e7f` Test Plan item. Fork tree clean.
- No GPU source or build change, so no fault class applies and the CUDA path is untouched. The Windows validator rerun at `b01245b2` is owed (build with and without the input, the driver-only gate); linux-gfx90a and linux-gfx1100 evidence can carry forward over this `deploy/`-and-README delta.

Still for jeff, as the porter recorded (not fork defects): the Windows archive gets all eight input folders (libdrm, elfutils, numactl are Linux-only), and the Windows SDK ships no `share/doc/hip` or NOTICES.txt although the HIP DLLs are bundled; a `hip` folder in the license data would fill that with no fork change.

## Validation 2026-12-08 (windows-gfx1151, validator, rerun at b01245b2): pass

Head `b01245b2` (`release/3.12.amd0`, review-passed), src checked out there, tracked tree clean, `jargon.py --port mumax3-3.12` clean, README documents the Windows script and `-ROCM_EXTRA_LICENSES`. Host: Windows 11, Radeon 8060S (gfx1151, wave32), Go 1.24.5 (`GOTOOLCHAIN=local`), Strawberry MinGW, ROCm 10.2.0 pip SDK in `D:/Develop/mx3/sdk102venv` (the_rock_commit `9a27442c51d1`).

Build (clean `deploy/build`, documented command from `deploy\`, exit 0, wrapper `agent_space/mx3-build.ps1`):

```
.\deploy_windows_hip.ps1 -ROCM_EXTRA_LICENSES D:\Develop\moat\data\rocm-licenses\therock-9a27442c51d1
```

Warnings only for hip/rocr/rocprofiler-register in the SDK and NOTICES.txt (expected). Archive `D:\Develop\mx3\v1208\mumax3.12+rocm10.2.amd0_windows.zip`: 168,639,019 bytes, sha256 `c426dbf86874cbb991f12af51d2c2b80941dc1c5b538a3df255c6237301fec0e` (the script's own output, nothing hand-finished). Layout: `bin\` (mumax3/-convert/-server .exe, amd_comgr, amdhip64_7, hipfft, hiprand, hiprtc0717, hiprtc-builtins0717, rocfft, rocfft_rtc_helper.exe, rocm_kpack, rocrand), `.kpack\` (44 files), `licenses\`, `LICENSE`.

Licenses folder: amd_comgr bzip2 elfutils hip (LICENSE.md, SOURCE.txt) hipfft hiprand libdrm numactl rocfft rocm-core rocm_kpack rocrand xz zlib zstd (15). Every bundled DLL has its folder (amdhip64 and hiprtc -> hip, amd_comgr, hipfft, hiprand, rocfft, rocrand, rocm-core, rocm_kpack); no `tools/`.

Driver-only gate (fresh `Expand-Archive`, PATH=`C:\Windows\System32;C:\Windows` only, no ROCM_PATH/HIP_PATH, `ROCM_KPACK_DEBUG=1`, `bin\mumax3.exe -paranoid=false -cache= -http=`, one process at a time, runner `agent_space/mx3-smoke.ps1`): boot `mumax 3.12 [windows_amd64 go1.24.5(gc) HIP-7.17]`, `commit hash: b01245b`, `arch=gfx1151, using generic amdgcnspirv image`.
- standardproblem4: exit 0, 6/6 OK, 12.9 s; first block (0.96696639, 0.12527956, 0), final (-0.98461193, 0.12604560, 0.04326905).
- standardproblem5: exit 0, 3/3 OK, 6.8 s; (-0.23488352, -0.09453281, 0.02296199).
- rk4temperature (hipRAND): exit 0, 3/3 OK, 2.7 s; (-0.00099450, 0.00087325, 0.83649778).
- kpack: rocrand kernel loaded from `<extract>\.kpack\rand_lib_gfx1151.kpack` (3,594,304 bytes) via `..\.kpack` from `bin\`.
Not run: the 181-script suite and `go test` (laptop safety; Linux gfx90a/gfx1100 cover the identical compiled tree, delta since is `deploy/` and README). CUDA gate: not run (no CUDA toolkit on this host; Linux validators own it).

## Release archives at b01245b2 (primary, 2026-12-09)
- Linux: manylinux_2_28 container (`agent_space/manylinux/mumax3_build.sh b01245b2...`, extra licenses from MOAT main's data/rocm-licenses/therock-9a27442c51d1 after the tools/ move and the hip/ addition): `mumax3.12+rocm10.2.amd0_linux.tar.gz`, 193,434,201 bytes, sha256 `af65620f73868d72aebaee88ac469c04501486050815a7ba771b494d07cb04d8`; highest symbol versions GLIBC_2.28 / GLIBCXX_3.4.22; RUNPATH `$ORIGIN/lib` only; licenses: amd_comgr bzip2 elfutils hip hipfft hiprand libdrm numactl rocfft rocm-core rocm_kpack rocprofiler-register rocr rocrand xz zlib zstd (no tools/); check_artifacts: every bundled sysdeps/kpack library has its folder. Driver-only gate (throwaway AlmaLinux 8.10 and Ubuntu 24.04 containers, only /dev/kfd and /dev/dri, MI300X): standardproblem4 6/6, standardproblem5 3/3, rk4temperature 3/3 on both, commit hash b01245b2, no library loaded from outside the archive except the C library family.
- Windows: the windows-gfx1151 validation's archive at b01245b2 (`mumax3.12+rocm10.2.amd0_windows.zip`, 168,639,019 bytes, sha256 `c426dbf86874cbb991f12af51d2c2b80941dc1c5b538a3df255c6237301fec0e`, on the laptop under D:/Develop/mx3/v1208).
Next: the release review PR draft for jeff.

Surface: `artifact:windows-x86_64` moved from owed to covered (primary, 2026-12-09): the documented Windows script built the archive and the windows-gfx1151 validation at b01245b2 passed its driver-only gate (section above).
