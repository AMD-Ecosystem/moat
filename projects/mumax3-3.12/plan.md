# mumax3-3.12 plan

## Project

- Name: `mumax3-3.12`, release line of mumax3 (https://github.com/mumax/3) at upstream tag `v3.12` (`49fbeb0bbf66`, "Merge branch '3.12'", 2026-04-20). Upstream cuts releases only as tags; the last release is still v3.12.
- Fork: https://github.com/AMD-Ecosystem/mumax3. Pristine mirror `mirror-v3.12` (written only by `mirror-branch`) and port branch `release/3.12.amd0` both sit exactly at `49fbeb0bbf66` today (`git rev-parse origin/mirror-v3.12 origin/release/3.12.amd0` on 2026-12-04).
- Delivery: `fork-release` (ruled by jeff 2026-12-03, ROCm wheel hosting program). No upstream PR from this line; the dev line's upstream PR mumax/3#400 stays open and is never closed or replaced by this line. Sign-off is an in-fork review PR `release/3.12.amd0` -> `mirror-v3.12`, never merged; approval tags `v3.12+rocm10.2.0` (`tag_format` `v{version}+rocm10.2.{rev}`).
- Source of the port: the `mumax3` development line (`moat-port` on the same fork, head `a76378a35fc6`, review-passed, validated on linux-gfx90a, linux-gfx1100, windows-gfx1201 and windows-gfx1101). This line carries that work; it does not re-derive it. The design rationale for the port itself is `projects/mumax3/plan.md` and `projects/mumax3/notes.md` on the trunk.
- Build type: `go-cgo-driver-api` (already recorded; unchanged from the dev line).

## Existing AMD support

The dev line is the AMD support: our own validated HIP backend, open upstream as mumax/3#400 (MERGEABLE against `dev`, no maintainer response since 2026-06-11). Nothing else exists (dev-line plan, "Existing AMD support"). Decision: replay it; no new porting strategy.

## Replay analysis: which dev-line commits apply

`moat-port` carries exactly one commit over upstream:

```
git merge-base origin/moat-port upstream/dev    # 3fe3d41fcb6b
git log --oneline 3fe3d41f..origin/moat-port     # a76378a3 [ROCm] Add AMD GPU support via the HIP backend
git log --merges 3fe3d41f..origin/moat-port      # (none)
```

The dev line's intermediate history (stage commits, the additive restructure, the amdgcnspirv re-port) was squashed into `a76378a3` before the upstream PR; only the squash is on the fork. `a76378a3`: 196 files, +8361/-46.

Its base `3fe3d41f` ("Update gpus.txt", 2026-06-03) is `v3.12` plus that one commit, which touches only `bench/gpus.txt` (`git rev-list --count v3.12..3fe3d41f` = 1, `0` the other way). The port never touches `bench/`.

| Commit | Applies to v3.12 | Notes |
|---|---|---|
| `a76378a3` [ROCm] Add AMD GPU support via the HIP backend | yes, clean | the whole port |

Conflicts with the tag: none. Trial replay on 2026-12-04 in a local scratch branch (nothing pushed):

```
git checkout -b trial-replay v3.12
git cherry-pick a76378a3            # clean, no conflict
git diff a76378a3 HEAD --stat       # bench/gpus.txt | 1 -   (the only difference)
```

So the replayed tree equals the validated dev-line tree except for one line of benchmark data. Every `.cu` source, every committed `*_wrapper_hip.go` (the embedded amdgcnspirv images), `cuda/cu/testdata/testmodule_amdgcnspirv.co`, the Makefile and cuda2go are byte-identical to what four platforms validated.

The source applies cleanly, but the committed images do not work on a newer ROCm (Risk 1): the dev line's images were produced by ROCm 7.2.1 hipcc in June and finalize to a 4 GiB `.rodata` each under ROCm 10.1. The release line therefore regenerates the embedded images with the release ROCm (ROCm 10.2, per the tag format) in its own commit. That is the only content change beyond the replay.

Upstream commits after v3.12 (`master` 15 commits, `dev` 30, CUDA 13 and Go 1.26 work on branches) are deliberately not carried: this line is v3.12 plus our port. A later upstream tag in the 3.12 series arrives through `set-upstream-tag` and a sync round; a 3.13 is a new line.

## Port strategy

Replay, then add only what the release deliverable needs:

1. `git cherry-pick -x a76378a3` onto `release/3.12.amd0`. Keep the original author and message (`-x` records the source commit). The commit message already carries the rationale, AI disclosure and Test Plan.
2. `[ROCm] Regenerate the HIP kernel images with ROCm 10.2`: `cd cuda && rm -f *_wrapper_hip.go && make wrappers BACKEND=hip` with the ROCm 10.2 `hipcc`, plus `cuda/cu/testdata/testmodule_amdgcnspirv.co` rebuilt (`hipcc --genco --offload-arch=amdgcnspirv -include hip/hip_runtime.h testmodule.cu -o testmodule_amdgcnspirv.co` in `cuda/cu/testdata`). Generated files only; the body names the hipcc version and the Risk 1 symptom. Without it every kernel load costs ~1 min and 4 GiB of device memory, and a full simulation runs out of device memory.
3. One release-line commit adding the ROCm release scripts beside upstream's (see "Release artifacts" below): `deploy/deploy_linux_hip.bash` and `deploy/deploy_windows_hip.ps1`. Upstream's `deploy_linux.bash` / `deploy_windows.ps1` are what produce upstream's own release archives; the ROCm siblings make our artifacts repeatable from the tagged commit instead of from a recipe in notes. They leave the CUDA scripts untouched. The Linux script regenerates the images (step 2's command) before `go install`, so a release is always built from images matching the ROCm it bundles.

No hand-written device-code or binding change is planned. If the release build against ROCm 10.2 needs one, it is a separate `[ROCm]` commit, and the same fix is owed to the dev line.

## CUDA surface inventory

Unchanged from the dev line; the port already covers all of it (dev-line plan, "CUDA surface inventory", and notes "The port, in three stages"):

- 65 `.cu` kernels (66 `__global__`, 23 device-code markers in the regex census of `v3.12`) plus helper headers, compiled once to a generic `amdgcnspirv` image each and embedded in `*_wrapper_hip.go`.
- CUDA Driver API via hand-written cgo (`cuda/cu`) -> HIP driver API (`*_hip.go` siblings under `//go:build hip`).
- cuFFT (`cuda/cufft`) -> hipFFT; cuRAND (`cuda/curand`) -> hipRAND.
- Wave-width fixes: `reduce.h` all-`__syncthreads` tree, `atomicf.h` atomicCAS fmaxabs, both `#ifdef __HIP_PLATFORM_AMD__`.
- No warp intrinsics, textures, cuBLAS, cuSPARSE, Thrust or CUB.

The regex census (`surface.json` `cuda`) finds no library markers because the library and driver use is in Go cgo preambles, which is why the components list in `surface.json` is hand-written (below).

## Port surface

`surface.json` (generated from `v3.12` by `utils/surface.py generate`, then extended by hand) lists 20 components, because the regex floor sees only the 71 `.cu`/`.h` files and none of the Go cgo bindings: the three bindings (`cuda/cu`, `cuda/cufft`, `cuda/curand`), the kernel package, the image codegen, the seven `cmd/` executables, the Go GPU tests per package, the non-GPU test set, the `.mx3` suite, the benchmark, and the two release archives. Nothing is scoped out. The porter marks each one `covered` as the replay, regeneration and archives land; an archive not yet built for a platform goes under `owed`, never `scoped_out`.

## Risk list

1. **Stale SPIR-V images (measured; the main finding of this plan).** The dev line's committed images were produced by ROCm 7.2.1 hipcc. Under TheRock ROCm 10.1.0 (HIP 7.16, gfx90a), each one finalizes to an ELF whose `.rodata` is 4,294,969,734 bytes. Read back with ROCm 10.1 `amd-llvm-spirv -r`, the image declares `@llvm.embedded.module = internal constant [4294967295 x i8] zeroinitializer`; the same `madd2.cu` compiled by 10.1 hipcc declares `[0 x i8]`. Standalone `hipModuleLoadData` loader (`agent_space/repro`, not committed): committed madd2 image 57.9 s, 12.7 GB RSS, 4,240 MiB device memory, 8.1 GB comgr cache; 10.1-built image 0.26 s, 144 MiB, 32 KB cache. In mumax3 this means `./cuda` tests take 169 s instead of 0.95 s, `./cuda/cu` 54 s instead of 0.46 s, standardproblem4 made no progress in 12 min (killed while it was writing 4 GiB cache entries), and the shared `~/.cache/comgr` grew by 32 x 4 GiB (deleted afterwards). Regenerating the images with 10.1 hipcc fixes all of it (evidence below). So amdgcnspirv images are not forward-compatible from ROCm 7.2 to 10.1 in practice, which the dev line's design assumed. Consequences: (a) the release line regenerates the images with the ROCm it ships against (strategy step 2) and bundles that runtime (Q2); (b) the dev line's committed images (frozen `moat-port`, open PR mumax/3#400) hit this on any ROCm 10.x runtime, which is a finding for the `mumax3` project, not fixed here; (c) the dev line's Windows readings on TheRock 7.14 (~100-136 s and 100-150 GB per kernel, recorded as "cold JIT") match this signature. Registered as `comgr-spirv-old-embedded-module-4gib-rodata` (`deferred.json`, a ROCm bug report for a person to rule on).
2. **ROCm 10.2 pin.** The tag format names ROCm 10.2; the dev line was validated on ROCm 7.2.1 (Linux) and TheRock 7.14 (Windows). The binding uses the deprecated HIP context API (`hipCtxCreate`, `hipCtxSynchronize`, `hipCtxGetApiVersion`, `hipCtxEnable/DisablePeerAccess`) and `hipMemAllocHost`. Checked on this host with TheRock ROCm 10.1.0 (HIP 7.16): all are still declared (deprecation warnings only) and the replayed tree builds and passes (evidence below). A removal in 10.2 would be a build break, not a silent fault; the porter checks the 10.2 headers first. The reverse of Risk 1 (images from 10.2 hipcc finalized by an older runtime) is untested; bundling the runtime (Q2 (a)) avoids depending on it.
3. **Windows runtime binding.** The Adrenalin driver's `System32\amdhip64_7.dll` cannot finalize SPIR-V (dev-line notes, windows-gfx1201 2026-06-10): the Windows archive must ship the full ROCm runtime DLLs next to `mumax3.exe`, or every kernel load fails with `hipErrorInvalidValue`. The artifact gate must run the extracted archive on a machine with only the Adrenalin driver, not from a dev shell with TheRock on PATH.
4. **First-load finalization latency.** comgr finalizes each embedded image on first use: ~3 ms per module on gfx1100 (dev-line notes); with matching images on ROCm 10.1 gfx90a the whole of standardproblem4, finalization included, runs in 10 s. The ~100-136 s per module the dev line saw on Windows is probably Risk 1, to be re-measured with regenerated images on the windows gate.
5. **Linux library resolution.** Upstream's Linux archive sets `-Wl,-rpath,$ORIGIN/lib` and bundles cufft/curand, relying on the system driver for libcuda. The ROCm analog must decide whether `libamdhip64` and `libamd_comgr` come from the archive or from the user's ROCm install (Q2). If bundled, their transitive TheRock dependencies (`rocm_sysdeps`, `rocm_kpack`, hiprtc) must be bundled too; `ldd` on the extracted tree with no ROCm on `LD_LIBRARY_PATH` is the check.
6. **Licence of a binary distribution.** mumax3 is GPL-3.0. The licence clearance on the dev line (jeff, 2026-08-06) covers contribution; binary distribution with bundled ROCm libraries is jeff's call before tagging (hosting-survey plan, "Open"). Not a porting blocker; a publishing one.
7. **httpfs test port clash.** `httpfs` tests bind fixed TCP port 12345 and fail when another job on a shared host holds it (`panic: listen tcp :12345: bind: address already in use`, seen here). Environment, not port; run that package where the port is free.

## File-by-file change list

On `release/3.12.amd0`:

- Commit 1, cherry-pick of `a76378a3`: the 196 files of the dev-line port, unchanged (`cuda/cu/*_hip.go`, `cuda/cufft/*_hip.go`, `cuda/curand/*_hip.go` and shim, 65 `cuda/*_wrapper_hip.go` plus `//go:build !hip` on the 65 CUDA wrappers and 26 cgo files, `cuda/Makefile`, `cuda/cuda2go.go`, `cuda/fatbin_hip.go`, `cuda/init_hip.go`, `cuda/reduce.h`, `cuda/atomicf.h`, `cuda/cuComplex.h`, `cmd/mumax3/gpuinfo*.go`, `cmd/mumax3/main.go`, `engine/uname*.go`, `engine/engine.go`, `README.md`, `.gitignore`, test data).
- Commit 2, `[ROCm] Regenerate the HIP kernel images with ROCm 10.2`: the 65 `cuda/*_wrapper_hip.go` and `cuda/cu/testdata/testmodule_amdgcnspirv.co`, regenerated (strategy step 2). The `.cu` sources and the CUDA `*_wrapper.go` are untouched.
- Commit 3, `[ROCm] Add release scripts for the HIP build`: `deploy/deploy_linux_hip.bash`, `deploy/deploy_windows_hip.ps1`, modelled on upstream's scripts (same output layout `build/<name>/`, same executables, `LICENSE`, `-ldflags "-X main.commitHash=..."`), with the ROCm library set of Q2 and the archive names below. `engine/engine.go` `VERSION` stays `"mumax 3.12"` unless Q3 rules otherwise.

## Build commands

Toolchain: Go >= 1.22.4 (go.mod; 1.22.12 used here), a C compiler, ROCm (TheRock `rocm[libraries,devel]` 10.2 for the release build). `hipcc` from the same ROCm is needed once, for strategy step 2; after that the images are committed and a plain `go install` needs only the runtime.

Linux, from the port branch:

```
R=$(rocm-sdk path --root)        # or /opt/rocm
export CGO_ENABLED=1 GOFLAGS=-mod=mod
export CGO_CFLAGS="-I$R/include -D__HIP_PLATFORM_AMD__"
export CGO_LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib"
go install -tags hip github.com/mumax/3/...
```

Windows (TheRock SDK; MinGW import libraries as in the dev-line notes, windows-gfx1101):

```
set CGO_CFLAGS=-I%ROCM_PATH%/include -D__HIP_PLATFORM_AMD__
set CGO_LDFLAGS=-L<mingw import libs> -lamdhip64 -lhipfft -lhiprand
go install -tags hip github.com/mumax/3/cmd/mumax3 github.com/mumax/3/cmd/mumax3-convert github.com/mumax/3/cmd/mumax3-server
```

Regenerating the images (only if a `.cu` changes): `cd cuda && make wrappers BACKEND=hip`.

CUDA no-regression: the cherry-pick is the dev line's commit whose CUDA path was proven structurally unchanged (`//go:build !hip` added, nothing removed). Per standing practice the porter still compiles the default CUDA build on the mi355 host with real nvcc (`cd cuda && make realclean && make CUDA_CC=90 && cd .. && go install github.com/mumax/3/...`) and records the result.

## Release artifacts (the ruled matrix)

Ruling (jeff, 2026-12-03): py3-none-any where the package allows it; otherwise latest stable torch, Python 3.10-3.13, Linux x86_64, one binary covering all GPU archs, plus Windows for every project without a Windows waiver.

mumax3 is not a Python package: it is a Go executable with no torch or Python ABI, so neither the py3-none-any nor the torch x Python axes apply. What remains of the ruling is the platform axis and the one-binary rule:

| Artifact | Platform | Contents |
|---|---|---|
| `mumax3.12_linux_rocm10.2.tar.gz` | Linux x86_64 | `mumax3`, `mumax3-convert`, `mumax3-server`, `LICENSE`, ROCm notices, `lib/` (Q2 set), rpath `$ORIGIN/lib` |
| `mumax3.12_windows_rocm10.2.zip` | Windows x86_64 | same executables (`.exe`), `LICENSE`, ROCm notices, runtime DLLs beside the exe (Risk 2) |

- One binary for every arch: already true. Each kernel is one generic `amdgcnspirv` image finalized at load on any supported gfx target; there is no per-arch list to build. This is the direct counterpart of upstream's "PTX for every CC" archives, and it means a single artifact per OS, not one per ROCm arch family.
- Windows: no Windows waiver exists (the dev line validated windows-gfx1201 and windows-gfx1101), so the Windows archive is in scope.
- Shape mirrors upstream's own assets for v3.12 (`mumax3.12_linux_cuda12.9.tar.gz`, `mumax3.12_windows_cuda12.9.zip`, `gh release view v3.12 -R mumax/3`), so a mumax user finds the ROCm archive where they expect it. A pip wheel is not proposed (Q1).
- Artifact gate on each required gate platform: extract the archive into a clean directory on a host or shell with no ROCm on `PATH`/`LD_LIBRARY_PATH` (Windows: Adrenalin driver only), run `mumax3 -paranoid=false -cache "" -http "" test/standardproblem4.mx3` and `standardproblem5.mx3` from the extracted binary; both must print all `OK`.
- Publishing the archives as a GitHub release on the fork is a separate act that needs jeff's approval of the exact content (moat-checkup, release lines); the planner and porter only build them.

## Test plan

Unit tests (Linux and Windows; on Windows via `go test -c` with the runtime DLLs staged next to the test binary, dev-line notes):

```
go test -tags hip -count=1 ./cuda/ ./cuda/cu/ ./cuda/cufft/    # 8/8, 12/12, FFT1D
go test -tags hip -count=1 ./data/... ./httpfs/...             # non-GPU regression
```

Headline GPU gates (self-checking, reference values in-script):

```
cd test
mumax3 -paranoid=false -cache /tmp -http "" standardproblem4.mx3   # M.Average within TOL
mumax3 -paranoid=false -cache /tmp -http "" standardproblem5.mx3   # mx/my/mz within 1e-4
mumax3 -vet *.mx3                                                  # 176 scripts parse
```

Full suite where time allows (Linux): `cd test && ./run.bash $GOPATH/bin/mumax3`. Cross-arch: compare SP4's `M.Average()` with the dev line's recorded values (gfx90a -0.98461181, 0.12604699, 0.04326887).

Required gates: wave64, wave32 and windows (`config/arches.toml`), each validated at the line's `head_sha`, plus the artifact gate above from the built archives.

Evidence already gathered by this planner (linux-gfx90a, MI250X, TheRock ROCm 10.1.0 / HIP 7.16, Go 1.22.12, `HIP_VISIBLE_DEVICES=2`), on a local trial replay (`v3.12` + cherry-pick of `a76378a3`, not pushed). Build `go install -tags hip github.com/mumax/3/...`: exit 0 in 16 s, deprecation warnings only.

- With the dev line's committed images: `./cuda/` ok in 169 s, `./cuda/cu/` ok in 54 s, `./cuda/cufft/` ok, `./data/` ok, `./httpfs/` FAIL on port 12345 in use (Risk 7). standardproblem4 made no progress in 12 min (stack: `hipModuleLoadData` -> `amd_comgr_do_action` -> comgr cache writes of 4 GiB entries) and was killed (Risk 1).
- After `cd cuda && rm -f *_wrapper_hip.go && make wrappers BACKEND=hip` (65 wrappers, 5 s) and rebuilding the test module with 10.1 hipcc: `./cuda/` ok in 0.95 s, `./cuda/cu/` 12/12 PASS in 0.46 s, `./cuda/cufft/` ok. standardproblem4 PASS in 10.2 s: m = (-0.98461187, 0.12604600, 0.04326894), against the dev line's gfx90a (-0.98461181, 0.12604699, 0.04326887); its first ExpectV block (0.96696657, 0.12527899, 0) also OK. standardproblem5 PASS in 7.8 s: mx = -0.23488347, my = -0.09453283, mz = 0.02296199 (dev line: -0.2348835, -0.0945328, 0.0229620). Job-local comgr cache after all runs: 1.6 MB.

This is planning evidence, not a validation record: it is not tied to a fork commit.

## Open questions for jeff

Q1. **Archive or wheel.** The ruling speaks of wheels, but mumax3 has no Python layer. Options: (a) release archives shaped like upstream's (`.tar.gz` / `.zip`, table above); (b) additionally a platform wheel (`py3-none-manylinux_2_28_x86_64`, `py3-none-win_amd64`) that only carries the executable, as some Go and Rust tools ship on PyPI. Recommendation: (a) only; mumax users download archives from the release page, and a wheel adds packaging code with no consumer.

Q2. **What the archives bundle.** Upstream bundles cufft/curand and relies on the installed NVIDIA driver for libcuda. Options: (a) bundle the whole ROCm user-space runtime the binary needs (amdhip64, amd_comgr, hipfft, rocfft, hiprand, rocrand and their TheRock dependencies) on both OSes, so the archive runs with only the kernel driver (Linux) or Adrenalin (Windows); (b) bundle only hipfft/rocfft/hiprand/rocrand on Linux and require an installed ROCm 10.2 runtime. Windows needs (a) regardless (Risk 3). Recommendation: (a) on both. Risk 1 shows the embedded images must match the finalizer that loads them, and bundling the runtime the images were built with is the only way the archive controls that. Cost is archive size (upstream's are ~290 MB already).

Q3. **Version string.** `engine.VERSION = "mumax 3.12"` is printed in every output table header. Leave it (the boot line already reports `HIP-<ver>` and the generic image) or make it `mumax 3.12+rocm10.2.0` as warp-1.14 did? Recommendation: leave it; the header is parsed by post-processing tools, and the backend is already identified in the output.

Q4. **Licence for binary distribution.** GPL-3.0 binaries with bundled ROCm libraries (MIT / Apache-2.0 notices): jeff's call before the tag (already listed as open in the hosting plan).
