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
- The tag format is `v{version}+rocm.{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}`).
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the wheel's local version label (`+rocm<X.Y>`, e.g. `+rocm10.2`) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
