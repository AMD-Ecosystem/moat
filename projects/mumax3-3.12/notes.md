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
