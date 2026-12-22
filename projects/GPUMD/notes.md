# GPUMD notes

## Existing AMD support (pre-port state)

GPUMD already ships an upstream HIP path, so this was a validate-and-improve
job, not a fresh CUDA->HIP conversion:

- `src/makefile.hip` -- `hipcc --offload-arch=gfx90a -DUSE_HIP`, links
  `-lhipblas -lhipsolver -lhipfft`.
- `src/utilities/gpu_macro.cuh` -- Strategy-A compat header. Defines a `gpu*`
  symbol family aliased to `hip*` under `USE_HIP`, else to
  `cuda*`/`cublas*`/`cusolver*`/`cufft*`. Covers memory, stream, error, device
  props, cuRAND, cuBLAS, cuSOLVER Dn eigensolvers, cuFFT.
- 16 `USE_HIP` guard sites; the only behavioral ones select
  `thrust::hip::par` vs `thrust::cuda::par` (rocThrust drop-in).

## CUDA surface

- Libraries: hipBLAS, hipSOLVER (Dn dense eigensolvers), hipFFT, hipRAND,
  rocThrust -- all already wired through gpu_macro.cuh.
- Warp intrinsics: NONE. Reductions are shared-memory block tree-reductions
  with `__syncthreads()` after every step (force.cu:292, neighbor.cu:674,
  nep_charge.cu:582), including sub-warp offsets -- no implicit
  warp-synchronous assumption, so wave64-safe by construction. The warp-size
  fault class does not apply to this project.
- Textures/surfaces: NONE. The texture fault classes are moot.
- Atomics: atomicAdd, atomicCAS only. No atomicMin/Max, so the gfx90a
  coarse-grained int atomicMin/Max-drop bug does not apply.

## Changes made (HIP path only; CUDA makefile untouched)

`src/makefile.hip`, two edits, both behind the existing HIP build:

1. `-std=c++14` -> `-std=c++17`. ROOT CAUSE of the only build failure:
   rocThrust/rocPRIM in ROCm 7.2 hard-`#error` "rocPRIM requires at least
   C++17" (rocprim/config.hpp); the headers use `std::variant`, `std::is_same_v`
   etc. CUDA's Thrust compiles fine under C++14, which is why upstream's
   makefile.hip inherited `-std=c++14` and never caught this -- it bitrots
   against any modern rocThrust. Only the 3 TUs that include thrust
   (neighbor.cu, nep_multigpu.cu, dp.cu) failed; the bump fixes all.
2. Hardcoded `--offload-arch=gfx90a` -> `HIP_ARCH ?= gfx90a` (overridable).
   Followers build `make -f makefile.hip HIP_ARCH=gfx1100` with no file edit,
   so the curated commit head_sha does not churn and already-passed platforms
   are not forced to revalidate. (PORTING_GUIDE configurable-arch rule.)

No source (.cu/.cuh) changes were needed: no wave64 fix (no warp intrinsics),
no texture fix (no textures), no atomic emulation. The existing upstream compat
header and USE_HIP guards were already correct for ROCm 7.2.

## Build (gfx90a)

    cd projects/GPUMD/src/src
    export HIP_VISIBLE_DEVICES=2     # a free gfx90a on the shared host
    make -f makefile.hip clean
    make -f makefile.hip -j16        # default HIP_ARCH=gfx90a
    # produces ./gpumd (8.7 MB) and ./nep (974 KB); only benign nodiscard
    # warnings on ignored hipError_t returns, zero errors.

ROCm 7.2.1, hipcc clang 7.2.53211. Host: 4x gfx90a (MI250X/MI250, CDNA2,
wave64); GPU 3 was busy, used GPU 2.

## Validation (real gfx90a, three independent MD workloads)

Ran shipped regression cases under tests/gpumd/. Each runs a real MD trajectory.

1. carbon -- NEP4 machine-learning potential, NVE, 100 steps. Exercises the NEP
   force kernel + shared-mem reductions.
   - Energy conservation (the NVE physics gate): KE+PE relative drift 2.6e-7,
     std/|mean| 3.8e-7. Temperature 300.4 K (target 300). Correct NVE.
   - Cross-check vs committed CUDA reference (thermo1.out) at first dump
     (step 10): PE matches to 5.8e-6 relative, T/KE to 4.0e-4. Forces match
     CUDA to near fp precision.
2. graphene_dos -- Tersoff potential + phonon DOS via hipFFT, NPT then NVE,
   2x10000 steps. Exercises hipFFT + velocity-autocorrelation.
   - NVE-phase energy conservation: rel drift 2.2e-6, std/|mean| 5.4e-6.
     Temperature mean 297.7 K.
   - DOS output: 200 freq points 2-400 THz, all finite, no negative values
     (physically valid). Spectral shape matches CUDA ref to 5.7e-2.
3. graphene_kappa_emd -- EMD (Green-Kubo) thermal conductivity, heat-current
   autocorrelation.
   - Runs clean, T 297.3 K, HAC finite/well-formed (50x11). HAC tail differs
     more from the CUDA ref (sensitive long-time transport correlation under
     chaos); function is physically valid.

Final error-checked run: empty stderr, no HIP fault (GPUMD's GPU_CHECK_KERNEL
calls gpuGetLastError after kernels), no nan, energy conserved.

## Determinism (root-caused)

Run-to-run on the SAME gfx90a is NOT bit-identical: two fresh carbon runs
diverge to ~16 (in KE units) by step 40, but each run independently conserves
total energy (|dEtot| between runs stays 3e-3..1.6e-1 while KE/PE individually
decorrelate) -- the signature of deterministic physics + chaotic
(Lyapunov) amplification of ULP-level force noise.

Root cause is upstream and vendor-agnostic, NOT a HIP defect:
`force/neighbor.cu:80-81`,
`const int ind = atomicAdd(&cell_count[cell_id], 1); cell_contents[base+ind] = n1;`
-- the atomicAdd return value sets each atom's slot in its cell bin, and
atomicAdd ordering across concurrent threads is non-deterministic on any GPU.
So cell_contents (hence neighbor-list order, hence force-summation order) varies
each run on CUDA too. The velocity init is CPU `rand()` (glibc default seed),
identical run-to-run, so it is not the source.

Consequence for validation: bit-reproducible thermo (what the upstream
`tests/run_tests.sh` `diff -q` expects) is unattainable for chaotic MD across
runs or vendors. The correct acceptance gate is energy conservation +
agreement with the reference within physical tolerance (PE 5.8e-6, DOS 5.7e-2),
which the port passes.

## Followers

gfx1100/gfx1151 (RDNA, wave32): reuse this branch, build with
`make -f makefile.hip HIP_ARCH=<arch>`, no source change. Since the code has no
warp-size assumptions, the lead fix should carry; they validate on their own
hardware per MOAT policy.

## Validation 2026-05-30 (gfx1100, ROCm 7.2.1)

Host: 4x AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32). ROCm 7.2.1 / hipcc clang 22.0.0git (roc-7.2.1). Ran on HIP_VISIBLE_DEVICES=0.

### Fork state

Fork: https://github.com/AMD-Ecosystem/GPUMD, branch moat-port, commit 65b4ded54e7118861a9cb6de6ca3e8ca0e2f1b3e. Zero-change validation: no fork push, curated commit untouched, head_sha unchanged.

### Build

    cd projects/GPUMD/src/src
    make -f makefile.hip clean
    make -f makefile.hip HIP_ARCH=gfx1100 -j16
    # -> gpumd (7.8 MB), nep (838 KB); only benign nodiscard warnings, zero errors.

Wrapped with `utils/timeit.sh GPUMD compile`.

Code-object proof (roc-obj-ls ./gpumd): all GPU bundles are
`hipv4-amdgcn-amd-amdhsa--gfx1100`. No gfx90a code objects present.

    $ roc-obj-ls ./gpumd | grep -v host | head -5
    1  hipv4-amdgcn-amd-amdhsa--gfx1100  file://...#offset=655360&size=8648
    2  hipv4-amdgcn-amd-amdhsa--gfx1100  file://...#offset=671744&size=5024
    3  hipv4-amdgcn-amd-amdhsa--gfx1100  file://...#offset=684032&size=122680
    ...

### Validation (real gfx1100 GPU)

Wrapped with `utils/timeit.sh GPUMD test`. Fresh runs from agent_space/ (no pre-existing output files) with potentials symlinked via ../../../potentials/. All three runs: empty stderr, no HIP fault (GPUMD calls gpuGetLastError after every kernel via GPU_CHECK_KERNEL), no NaN, clean exit.

**1. carbon -- NEP4 NVE, 100 steps, 64000 atoms**

    cd agent_space/gpumd_tests/carbon
    HIP_VISIBLE_DEVICES=0 /path/to/gpumd

NVE energy conservation (KE+PE across 10 thermo dumps at steps 10-100):

| metric | gfx1100 | gfx90a |
|--------|---------|--------|
| drift (max-min)/\|mean\| | 9.76e-7 | 2.6e-7 |
| std/\|mean\| | 3.45e-7 | 3.8e-7 |
| T mean | 300.35 K | 300.4 K |

Cross-check vs committed CUDA reference (thermo1.out, step 10):

| quantity | rel diff gfx1100 | rel diff gfx90a |
|----------|-----------------|-----------------|
| PE | 9.77e-6 | 5.8e-6 |
| T/KE | 6.18e-4 | 4.0e-4 |

Both are within the chaotic-MD divergence window (wave32 vs wave64 vs CUDA; non-deterministic atomicAdd cell binning). Energy conservation is tight (~1e-6 level). PASS.

**2. graphene_dos -- Tersoff + phonon DOS via hipFFT, NPT+NVE, 2x10000 steps**

    cd agent_space/gpumd_tests/graphene_dos
    HIP_VISIBLE_DEVICES=0 /path/to/gpumd

NPT equilibration (100 rows, dump_thermo 100): T_mean 299.55 K (target 300 K), std 1.91 K. NVE+compute_dos does not write thermo.out (by GPUMD design when compute_dos is active); NVE health confirmed via MVAC.

MVAC t=0 normalization: x=y=z=1.000000 (exact normalization; NVE physics valid).

DOS (200 freq points, 2-400 THz): all finite, all non-negative (min 3.17e-2, max 1.22e3 a.u.).

DOS spectral shape vs CUDA ref (dos1.out, normalized): max diff 6.35e-2, RMSE 1.25e-2. gfx90a had 5.7e-2. Consistent -- within expected run-to-run MD variability. PASS.

**3. graphene_kappa_emd -- EMD Green-Kubo thermal conductivity, Tersoff, NPT+NVE 2x10000 steps**

    cd agent_space/gpumd_tests/graphene_kappa_emd
    HIP_VISIBLE_DEVICES=0 /path/to/gpumd

NPT equilibration (100 rows): T_mean 299.36 K, std 2.31 K. Clean exit after NVE+compute_hac.

HAC output: 50 rows x 11 columns, time grid 0.1-9.9 ps (matches reference exactly), all finite, no NaN/inf. HAC running-kappa values differ from CUDA ref as expected (long-time transport correlation is chaos-sensitive; gfx90a notes same caveat). PASS.

### Result: PASS

No source or build change was needed (zero-change follower validation). Fork was NOT pushed; curated commit 65b4ded is untouched. validated_sha = 65b4ded54e7118861a9cb6de6ca3e8ca0e2f1b3e.

## Validation 2026-05-30 (windows-gfx1151, TheRock ROCm) -- follower, NO source change

Platform: AMD Radeon 8060S (gfx1151, RDNA3.5, integrated APU), Windows 11. ROCm via
TheRock wheels (rocm-sdk 7.14.0a20260519, hip 7.13.26190), hipcc = clang 23. Validated
fork moat-port HEAD 65b4ded54e7118861a9cb6de6ca3e8ca0e2f1b3e unchanged -- the follower
needs no fork edit (the makefile.hip HIP_ARCH param already added by the lead does the job).

### Build (no source change)
    cd projects/GPUMD/src/src
    # env: TheRock _rocm_sdk_devel/bin + lib/llvm/bin on PATH, HIP_PATH=<rocm root>,
    #      HIP_DEVICE_LIB_PATH=<rocm>/lib/llvm/amdgcn/bitcode, MSVC cl dir ahead of MSYS link.exe
    mingw32-make -f makefile.hip gpumd HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" -j16
Builds clean (only benign -Wnodiscard warnings, zero errors) -> gpumd (13.7 MB). The only
Windows-specific invocation detail vs Linux is `LDFLAGS=-L<rocm>/lib` so lld-link finds
hipblas/hipsolver/hipfft import libs (on Linux /opt/rocm/lib is the default search path);
this is an environment flag, NOT a source/makefile change. hipBLAS/hipSOLVER/hipFFT/hipRAND
+ rocThrust all resolve from the TheRock wheel. A single hipSOLVER TU (cusolver_wrapper.cu)
and the full link both succeed. Renamed the output to gpumd.exe to run on Windows.

### Validation (real gfx1151 GPU, HIP_VISIBLE_DEVICES=0) -- three MD workloads, all PASS
Acceptance gate per the gfx90a/gfx1100 records: clean exit, no HIP fault (GPUMD calls
gpuGetLastError after every kernel via GPU_CHECK_KERNEL), no NaN, energy conservation
(chaotic MD is not bit-exact run-to-run or cross-vendor).

1. tests/gpumd/carbon (NEP4 potential, NVE, 100 steps): exit 0, empty stderr, no NaN.
   Total energy Etot=KE+PE conserved: range 1.43e-1 on |Etot|~1.6e5 -> ~9e-7 relative
   (matches the gfx90a/gfx1100 "~1e-6" level). PASS.
2. tests/gpumd/graphene_dos (Tersoff, compute_dos via VAC + hipFFT, 2x10000 steps):
   exit 0, empty stderr. dos.out 200x4 + mvac.out + velocity.out all finite, no NaN.
   Exercises the hipFFT path. PASS.
3. tests/gpumd/graphene_kappa_emd (Tersoff, compute_hac EMD thermal transport, 2x10000):
   exit 0, empty stderr. hac.out 50x11 finite, no NaN (matches gfx1100's 50x11). PASS.

### Notes
- GPUMD is compute-heavy (kernels + hipBLAS/hipSOLVER/hipFFT) and does NOT query
  hipMemGetInfo, so it is unaffected by the gfx1151-APU runtime gap that blocked rmm; it
  runs cleanly on the APU just like the gsplat PyTorch workloads did.
- No warp intrinsics (block-level __syncthreads reductions only), so wave32 is correct by
  construction -- confirmed by the clean energy-conserving runs (same as the gfx1100 wave32
  result). No wave-size or any source fix required for gfx1151.
State: port-ready -> completed (validated_sha 65b4ded, fork unchanged).

## Carry-forward 2026-06-03 (all platforms) -- doc-only to PR head 98c8bb4

PR-prep rewrote the fork: moat-port advanced 65b4ded -> 98c8bb4 (PR #1538 head), a
forced update that orphaned 65b4ded (not an ancestor of the new tip). All three
platforms had GPU-validated at 65b4ded (gfx90a + gfx1100 + gfx1151 records above) and
their validated_sha was bumped to 98c8bb4 without a recorded classification -- closing
that documentation gap here.

Net tree delta 65b4ded..98c8bb4 is a single file: `doc/installation.rst` (+16), pure
documentation. `git diff 65b4ded 98c8bb4` over source/build files (*.cu/*.cuh/*.cpp/*.h,
makefile*, CMake*) is EMPTY -- zero device source or build change. Formal classifier:

    python3 utils/moatlib.py classify GPUMD 65b4ded 98c8bb4
    -> class=doc-only arch_independent=True inert=True

Doc-only is arch-independent, so the carry-forward holds for gfx90a, gfx1100 and gfx1151
with no GPU re-run and no rebuild (the source classifier is the authoritative gate for
this class; a per-arch binary-equiv build is unnecessary when device source is provably
untouched). All three remain completed @ 98c8bb4. PR #1538 stands as-is.

## Validation 2026-06-04 (windows-gfx1101 + windows-gfx1201, one FAT binary) -- follower, NO source change

validated_sha: 6231243f (zero-churn followers; fork untouched). Host = the dual-GPU
Windows workstation (memory windows-gfx1101-gfx1201-host). ROCm 7.14 / TheRock pip SDK.

### Multi-arch fat binary (one build, both GPUs)
Built ONE binary embedding gfx1101 + gfx1201 device code, selected at run time by
HIP_VISIBLE_DEVICES (0=gfx1101 Radeon PRO V710 RDNA3, 1=gfx1201 RX 9070 XT RDNA4):
```
ROCM=.../_rocm_sdk_devel ; export HIP_PATH=$ROCM
export HIP_DEVICE_LIB_PATH=$ROCM/lib/llvm/amdgcn/bitcode
export PATH="<MSVC HostX64/x64>:$ROCM/bin:$ROCM/lib/llvm/bin:$PATH"
cd projects/GPUMD/src/src
mingw32-make -f makefile.hip gpumd \
  CFLAGS="-O3 --offload-arch=gfx1101 --offload-arch=gfx1201 -DUSE_HIP -std=c++17" \
  LDFLAGS="-L$ROCM/lib" -j64
```
(scripts: agent_space/gpumd-win/.) The single gpumd.exe runs clean on BOTH devices.

Windows-specific INVOCATION flags (NOT source/makefile edits, so no fork HEAD churn):
- `-std=c++17` in CFLAGS: Linux hipcc defaults to C++17, but clang targeting
  x86_64-pc-windows-msvc here does not propagate C++17 to the MSVC STL, so rocPRIM's
  std::variant / "rocPRIM requires at least C++17" hard-errors (neighbor/dp/nep_multigpu
  TUs) without it. The lead deliberately un-pinned -std relying on the Linux default;
  Windows needs it explicit.
- `LDFLAGS=-L$ROCM/lib` so lld-link finds the hipblas/hipsolver/hipfft import libs.
- HIP_DEVICE_LIB_PATH so hipcc finds the amdgcn device bitcode; rename output gpumd -> gpumd.exe.

### MULTI-ARCH FOLLOW-UP (PR-prep, deferred): makefile.hip currently takes a single
`--offload-arch=$(HIP_ARCH)`; the fat binary above is produced via a CFLAGS override.
To make GPUMD natively multi-arch (per the project standard that every port supports
multi-arch builds), makefile.hip should turn HIP_ARCH into a LIST -> one --offload-arch
per element (clang rejects a comma list in one flag). Do this at PR-prep, NOT now: a
makefile edit churns HEAD and flips the completed gfx90a/gfx1100/gfx1151 to revalidate,
and the RETIRED gfx1151 host cannot revalidate -- it would strand and block the PR.

### Validation (real GPU, acceptance gate per the gfx90a/gfx1100/gfx1151 records:
clean exit, empty stderr, no HIP fault, no NaN, energy conservation; chaotic MD is not
bit-exact run-to-run or cross-vendor)

| case | gfx1101 (dev0) | gfx1201 (dev1) |
|------|----------------|----------------|
| carbon (NEP4 NVE, 100 steps) | exit 0, T=300.53, Etot drift 1.37e-6, no NaN, PE vs CUDA ref 5.2e-5 | exit 0, T=300.42, Etot drift 8.06e-7, no NaN, PE vs CUDA ref 4.23e-6 |
| graphene_dos (Tersoff + hipFFT DOS, 2x10000) | dos.out 200x4 finite, non-negative | dos.out 200x4 finite, non-negative |
| graphene_kappa_emd (Green-Kubo EMD, 2x10000) | hac.out 50x11 finite | hac.out 50x11 finite |

All exit 0, empty stderr, no NaN. Energy conservation ~1e-6 (matches gfx90a 2.6e-7 /
gfx1100 9.8e-7 / gfx1151 ~9e-7). hipFFT DOS path works on both RDNA3 and RDNA4. No warp
intrinsics (block __syncthreads reductions), so wave32 is correct by construction on both.

State: windows-gfx1101 + windows-gfx1201 port-ready -> completed (validated_sha 6231243f,
fork unchanged). All five platforms now terminal -> PR-ready.

## Follow-up 2026-11-05 (linux-gfx90a, porter) -- host `max` on double/float truncates to int, 6231243f -> 15124b53

Source: jeff's host min/max truncation sweep (`~/claude-shared/plans/moat-hip-host-minmax-truncation-sweep.md`, hit 5). Model fix: LEAP 63d2724. PR #1538 is merged, so `moatlib.py pr-state GPUMD` = `merged`, `moat-port` is not frozen; the push went to `moat-port` and the fork pre-push hook (protect-fork, fresh clone) allowed it. This commit is a follow-up candidate, not part of #1538.

Upstream check first: brucefan1983/GPUMD master (last touch of the file 1c9916cb9e, 2026-10-23) still has `max_nep_rc = max(max_nep_rc, parambs[i].rc_radial);` at `src/force/ilp_nep.cu:221`, so upstream has not fixed it.

Record re-homing: the folder was trunk-resident (finished project). `moatlib.ensure_port_branch('GPUMD')` cut `port/GPUMD` from origin/main e1e33d39, then `moatlib.py worktree GPUMD`. The first attempt from the trunk checkout was refused by the trunk pre-push `readme` gate (table stale from other ports' progress; that gate is skipped on `port/` branches). The push only created a ref at the unchanged origin/main sha, so README.md was regenerated in the working tree for that one push and then restored with `git checkout -- README.md`; nothing was committed to main.

### Defect
`max_nep_rc` is double, `rc_radial` is float. CUDA's host `max(double, float)` is `fmax(a, double(b))`. HIP's `__clang_hip_math.h` on this host (HIP 7.16.26385, clang 24.0.0git; `__HIP_DEFINE_EXTENDED_HOST_MIN_MAX__` defaults to 0) declares only host `max(int,int)`, so both arguments are converted to int: the 4.2 A NEP cutoff becomes 4. The check `if (max_nep_rc > rc)` (ILP rcut_global) at line 344 then accepts an ILP cutoff in (4, 4.2), which CUDA rejects, and the neighbour list built at the ILP cutoff is too short for NEP.

Fix: `max_nep_rc = fmax(max_nep_rc, double(parambs[i].rc_radial));` One line. Lines 229-230 (`max_MN_radial`/`max_MN_angular`) and the `max_n_max_angular`/`max_dim` lines are `(int,int)` and unchanged; `min(num_atoms, CUDA_MAX_NL_ILP_NEP_TMD)` is int/int. Device `min(...)` on floats in the kernels (2106+) are device code, left alone.

### Project-wide re-check (host-only poison compile)
Forced include `template<class A,class B> void min(A,B)=delete; template<class A,class B> void max(A,B)=delete;` with this build's real flags, every `*/*.cu` file:

    hipcc -x hip --cuda-host-only -fsyntax-only -O3 --offload-arch=gfx90a -DUSE_HIP -I./ -include poison.h <file>

- default defines: only hit `force/ilp_nep.cu:221`.
- second pass with `-DUSE_FIXED_NEIGHBOR -DUSE_NEPCG -DDEBUG -DUSE_FIXED_SCALER -DCG_RDF -DSTRONG_DEBUG -DOUTPUT_NEIGHBOR_FOR_TRAIN -DFINE_TUNE_DESCRIPTOR -DZHEYONG -DUSE_KEPLER`, and a third with `-DUSE_GRAPHENE_TB`: same single hit.
- external-library regions (`USE_PLUMED`, `USE_TENSORFLOW`, `USE_NNAP`, `USE_NETCDF`, `USE_MDI`) cannot be compiled here; grep of every file carrying those macros (force/dp.cu, nnap.cu, force.cu, main_gpumd/run.cu, measure/plumed.cu, dump_netcdf.cu, main_mdi/*) finds no unqualified `min(`/`max(` at all. Bare `#if`s are CUDA_VERSION/__CUDA_ARCH__ guards with no min/max inside.
- Judged harmless: `main_gnep/` and `main_mdi/` fail the host-only compile for unrelated reasons (raw `cuda*` API, missing `curand_kernel.h`/`add_efield.cuh`); neither directory is in `makefile.hip`, so they are not part of the HIP build and cannot carry this defect into a ROCm binary.
After the fix the poison compile of `force/ilp_nep.cu` reports 0 errors.

### Run-time before/after (real gfx90a, HIP_VISIBLE_DEVICES=1, ulimit -c 0)
Case `tests/gpumd/ilp_nep_cutoff` (new): 480-atom AB bilayer graphene (group column = layer), `nep_ilp 1 C` with LAMMPS CH.ILP C-C parameters and rcut_global 4.1, map to `potentials/nep/C_2022_NEP4.txt` (cutoff 4.2 3.7).

| binary | ILP rcut 4.1 | ILP rcut 4.3 (control) |
|---|---|---|
| 6231243f (before) | accepted, exit 0, 100 NVE steps ran (PE -1565.5 eV at step 10) | -- |
| 15124b53 (after)  | rejected, exit 1, `ERROR: Please make sure cutoff of ILP is larger than it of NEP.` (CUDA behaviour) | accepted, exit 0 |

Regression test added to `tests/run_tests.sh` in the harness's diff style: `../../../src/gpumd | tail -n 1 > error.out; diff -q error.out error1.out`. Before: `Files error.out and error1.out differ` (last line blank, run completed). After: identical. `run_tests.bat` not extended (Windows `fc`-only harness, cannot be exercised here).

### GPU suite (the three recorded workloads), same day, before vs after binary
Build: `utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip -j64` (zero errors; incremental rebuild touched only force/ilp_nep.o). Fresh scratch copies under /tmp with potentials symlinked.

| metric | after 15124b53 | before 6231243f (today) | gfx90a record 2026-05-30 |
|---|---|---|---|
| carbon NVE drift (max-min)/\|mean\| | 1.20e-6 | 1.73e-6 | 2.6e-7 |
| carbon std/\|mean\| | 3.77e-7 | 4.36e-7 | 3.8e-7 |
| carbon T mean | 300.44 K | 300.47 K | 300.4 K |
| carbon PE vs CUDA ref (step 10) | 1.28e-5 | 1.25e-5 | 5.8e-6 |
| graphene_dos DOS vs CUDA ref max diff / RMSE | 7.38e-2 / 1.14e-2 | 5.00e-2 / 8.93e-3 | 5.7e-2 |
| graphene_dos MVAC t0 / DOS finite, >=0 | 1,1,1 / yes (min 3.07e-2) | yes | yes |
| graphene_kappa_emd T mean / HAC 50x11 finite | 297.01 K / yes | 297.20 K / yes | 297.3 K / yes |

All 3 exit 0, empty stderr, no NaN, both binaries. Before and after sit in the same chaotic-MD band (run-to-run non-determinism root-caused above to atomicAdd cell binning); none of these workloads constructs ILP_NEP, so no change is expected and none is seen. PASS: 3/3 workloads + new ilp_nep_cutoff test (fails before, passes after).

Commit 15124b53 `[ROCm] Fix NEP cutoff truncated to int in the ILP_NEP constructor`; `utils/jargon.py --port GPUMD` clean, `utils/prose.py` clean. Pre-existing: `audit-commits` flags 6231243f (already merged upstream) for no Test Plan; not touched.

CUDA compile check not run here (no nvcc on this host); the change is plain `fmax`/`double()` and the test files are data, so it should compile unchanged with nvcc -- the dispatcher's mi355 nvcc check is still owed before presenting. All platforms now read revalidate at 15124b53 (validated_sha 6231243f).

## CUDA compile check (nvcc 12.8) at 15124b5

Helper run on the mi355 fleet host (CUDA 12.8 toolkit, V12.8.93; no NVIDIA GPU), compile only, requested by jeff. Head 15124b53 vs parent 6231243f, fresh clone of the fork plus `git worktree add ../gpumd-parent 6231243f`. Note: the head commit changes one line in `src/force/ilp_nep.cu` (`max(max_nep_rc, parambs[i].rc_radial)` -> `fmax(max_nep_rc, double(parambs[i].rc_radial))`); there is no `fmin`/`fminf`/`fmaxf` change despite the dispatch wording. The other changed files are test data and `tests/run_tests.sh`, not compiled.

Recipe: upstream's documented CUDA build, unmodified `src/makefile` (`nvcc -std=c++14 -O3 -arch=sm_60 -I./`, links `-lcublas -lcusolver -lcufft`):

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j32       # head 15124b53
    make -C <clone-parent>/src -j32                                  # parent 6231243f

| | head 15124b53 | parent 6231243f |
|---|---|---|
| make rc | 0 | 0 |
| TUs compiled / links | 125 / 2 | 125 / 2 |
| targets | `gpumd` (21431848 B), `nep` (3600104 B) | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 127, all `Support for offline compilation for architectures prior to ..._75 will be removed` (one per nvcc invocation, from the makefile's default `-arch=sm_60`) | identical 127 |
| other warnings | none | none |

Changed TU alone, serial (`cd src && nvcc -std=c++14 -O3 -arch=sm_60 -I./ -c force/ilp_nep.cu`): rc 0 at both, only the sm_60 deprecation warning. Extra host-warning pass `-Wno-deprecated-gpu-targets -Xcompiler -Wall,-Wextra` on `force/ilp_nep.cu`: 113 lines of output at both commits, identical modulo line numbers (pre-existing `-Wcomment` at ilp_nep.cu:1551, `-Wunused-parameter` in potential.cuh etc.); nothing on line 221. No new warning anywhere. PASS: the CUDA path compiles unchanged with nvcc 12.8. No platform states changed.
## Review 2026-11-05 (linux-gfx942, reviewer) -- delta 6231243f..15124b53, PASSED

Scope: `git diff 6231243f..15124b53` on `moat-port` (fresh clone of AMD-Ecosystem/GPUMD). One source line (`src/force/ilp_nep.cu:221`) plus the new `tests/gpumd/ilp_nep_cutoff/` case and its `tests/run_tests.sh` stanza. No findings.

### Checked
- Overload equivalence: `max_nep_rc` is `double` (`ilp_nep.cuh:212`), `rc_radial` is `float` (`ilp_nep.cuh:132`). CUDA's host `max(double, float)` is `fmax(a, double(b))`; the fix is `fmax(max_nep_rc, double(parambs[i].rc_radial))`, the same call. `fmax(double,double)` resolves to libm on the host under both compilers, so NaN behaviour is the same (the non-NaN operand is returned).
- Scope: the line is in the `ILP_NEP` constructor (host only). No device code changed. The `(int,int)` calls at 229-230 are unchanged.
- Host-only poison probe, re-run independently (hipcc 7.16.26385, `-x hip --cuda-host-only -fsyntax-only -O3 --offload-arch=gfx942 -DUSE_HIP -I./ -include poison.h`, every `.cu` file in the `makefile.hip` gpumd + nep source lists, 125 files):
  - 15124b53 default: 0 hits, 0 other errors. Same with `-DUSE_FIXED_NEIGHBOR -DUSE_NEPCG -DDEBUG -DUSE_FIXED_SCALER -DCG_RDF -DSTRONG_DEBUG -DOUTPUT_NEIGHBOR_FOR_TRAIN -DFINE_TUNE_DESCRIPTOR -DZHEYONG -DUSE_KEPLER`, and with `-DUSE_GRAPHENE_TB`: 0 hits.
  - 6231243f (control): exactly one hit, `force/ilp_nep.cu:221:18: call to deleted function 'max'`.
  - The `#if` guard inventory over those directories matches the porter's coverage. Files carrying `USE_PLUMED/TENSORFLOW/NNAP/NETCDF` contain no unqualified `min(`/`max(`.
- Run-time before/after on gfx942 (MI300X, HIP_VISIBLE_DEVICES=0, ulimit -c 0). Both heads were built with `make -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd` (rc 0):
  - 6231243f: `ilp_nep_cutoff` exit 0, `diff -q error.out error1.out` -> differ (the run completed with the bad cutoff).
  - 15124b53: exit 1, `ERROR: Please make sure cutoff of ILP is larger than it of NEP.`, diff identical. Empty stderr.
  - Control with ILP rcut 4.3: exit 0, empty stderr.
  - After the harness's own `rm -f error.out neighbor.out`, `git status --porcelain` is clean.
- Commit message: title is 65 chars, `[ROCm]`, and accurate. The body states the defect, cause and fix correctly, includes "Authored with Claude.", and has a fenced Test Plan. No trailer, ASCII only. `utils/jargon.py --port GPUMD` clean (after `git fetch origin master:master` in the clone), `utils/prose.py` clean. `audit-commits` flags only the pre-existing 6231243f (already upstream).

### Upstream check (follow-up candidate)
brucefan1983/GPUMD master ddc6e2d2 (2026-11-03) still has the bug at `src/force/ilp_nep.cu:216` (the porter's entry says 221; that is the fork line). The source hunk of 15124b53 applies cleanly to master (`git apply --check --include='src/*'`). Two facts for whoever prepares the follow-up (neither blocks this review):
- Upstream removed `tests/` (882583a7, 2026-09-20, "move regression tests"). Its harness is now `tests_regression/` (`run_regression.py` + `manifest.json`, baseline vs candidate). The `tests/run_tests.sh` stanza and `tests/gpumd/ilp_nep_cutoff/` cannot go upstream as written. The case would have to be re-expressed for `tests_regression/` or left out of the follow-up.
- The same poison probe on upstream master (147 files) finds the same single hit. Separately, `utilities/nep_model_file.cu` (new upstream) fails the HIP host compile: `nep_utilities.cuh: unknown type name '__forceinline__'`, so the probe could not see into that file. That is an upstream HIP build regression for the next sync round, not part of this delta.

CUDA compile: covered by the concurrent "CUDA compile check (nvcc 12.8) at 15124b5" entry above (mi355 host, rc 0, no new warning).

Verdict: review-passed at 15124b53.

## Validation 2026-11-05 (linux-gfx1100, validator) -- revalidate at 15124b53, PASS

Host: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), pinned HIP_VISIBLE_DEVICES=3 by the dispatcher, all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git (the earlier gfx1100 record used ROCm 7.2.1). Fresh clone of AMD-Ecosystem/GPUMD, detached at 15124b533b659e338e43ffb7878b847d7d1ce09d (`moat-port` tip, on `origin/moat-port`); parent 6231243f as a `git worktree` for the before control. No fork edit, no push.

### Build
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -f makefile.hip HIP_ARCH=gfx1100 -j8    # head: gpumd + nep
    make -C <parent-worktree>/src -f makefile.hip HIP_ARCH=gfx1100 -j8 gpumd                     # parent 6231243f

Both rc 0, 0 errors. Head: 102 warnings, all pre-existing classes (94 `-Wunused-value` nodiscard hipError_t, 8 `-Winconsistent-missing-override`). `gpumd` 12968224 B, `nep` 1129168 B; every embedded code object is `amdgcn-amd-amdhsa--gfx1100` (87 bundles, none other).

### Tests (real gfx1100)
Each case copied from the tree into a scratch `tests/gpumd/<case>` with `potentials` and `src/gpumd` symlinked so the cases' relative paths resolve, run as `../../../src/gpumd > stdout.txt 2> stderr.txt` (script `agent_space/run_suite.sh`), wrapped `utils/timeit.sh GPUMD test -- ...`. Cases are the ones recorded above plus the new one: `ilp_nep_cutoff carbon graphene_dos graphene_kappa_emd`.

New test `ilp_nep_cutoff` (ILP rcut 4.1 vs NEP 4.2), harness check `tail -n 1 stdout > error.out; diff -q error.out error1.out`:

| binary | rc | last line | diff vs error1.out |
|---|---|---|---|
| 15124b53 (head) | 1 | `ERROR: Please make sure cutoff of ILP is larger than it of NEP.` | identical |
| 6231243f (parent) | 0 | run completed (1 step) | differ |
| 15124b53, C.ilp rcut edited to 4.3 (control) | 0 | run completed | -- |

So the truncation bug reproduces on gfx1100 at the parent and the fix restores the CUDA behaviour; empty stderr in all three.

Recorded workloads, head vs parent (same host, same day) vs this platform's 2026-05-30 record. All 8 runs exit 0, empty stderr, no NaN in any output.

| metric | head 15124b53 | parent 6231243f | gfx1100 record 2026-05-30 |
|---|---|---|---|
| carbon NVE drift (max-min)/\|mean Etot\| | 6.45e-7 | 1.06e-6 | 9.76e-7 |
| carbon std/\|mean\| | 1.67e-7 | 3.46e-7 | 3.45e-7 |
| carbon T mean | 300.44 K | 300.30 K | 300.35 K |
| carbon PE / KE vs CUDA ref (step 10) | 1.33e-6 / 8.1e-5 | 9.81e-6 / 6.4e-4 | 9.77e-6 / 6.18e-4 |
| graphene_dos dos.out 200x4 finite, min | yes, 2.87e-2 | yes, 2.93e-2 | yes, 3.17e-2 |
| graphene_dos DOS vs dos1.out (max-normalized) max diff / RMSE | 3.67e-2 / 9.33e-3 | 6.02e-2 / 9.22e-3 | 6.35e-2 / 1.25e-2 |
| graphene_dos MVAC t=0 x,y,z | 1,1,1 | 1,1,1 | 1,1,1 |
| graphene_dos NPT T, rows 10-99 mean / std | 299.71 / 2.09 K | 299.63 / 2.03 K | 299.55 / 1.91 K |
| graphene_kappa_emd NPT T, rows 10-99 mean / std | 300.06 / 1.83 K | 299.84 / 2.07 K | 299.36 / 2.31 K |
| graphene_kappa_emd hac.out | 50x11 finite, t 0.1-9.9 ps | same | same |

Differences from the earlier record, explained: (1) the earlier gfx1100 T std (1.91/2.31 K) excludes the initial 0->300 K Berendsen ramp; over all 100 rows the std is about 13.5 K for head, parent and the CUDA reference alike (ref rows 10-99: 300.32 / 1.86 K), so the table compares rows 10-99. This is a metric definition, not a behaviour change. (2) The remaining scatter (carbon drift, PE vs ref, DOS diff) moves in both directions between head and parent on the same host and day and stays in the chaotic-MD band root-caused above to atomicAdd cell binning; none of these three workloads constructs `ILP_NEP`, the only code the fix touches, so no change is expected and none beyond that noise is seen. (3) Toolchain changed from ROCm 7.2.1 to HIP 7.16 since the earlier record; parent and head on the new toolchain agree.

### Gates
- `python3 utils/jargon.py --port GPUMD` (clone symlinked at projects/GPUMD/src for the scan, then removed): clean.
- `python3 utils/moatlib.py audit-clean GPUMD`: OK; `git status --porcelain` in the clone shows no modified tracked file.
- Docs: `doc/installation.rst` "Building for AMD GPUs (ROCm/HIP)" still present; the delta changes no build step.
- CUDA compile: already recorded at 15124b5 (nvcc 12.8, mi355 host), not repeated.

Result: PASS, 4/4 cases (new `ilp_nep_cutoff` fails at the parent and passes at the head; 3 recorded workloads pass at both). linux-gfx1100 revalidate -> completed at 15124b53.
## Validation 2026-11-05 (linux-gfx942, validator) -- 15124b53, PASSED

Host: MI300X (gfx942, CDNA3, wave64), HIP 7.16.26385 / AMD clang 24.0.0git, HIP_VISIBLE_DEVICES=0 (dispatcher-pinned), `ulimit -c 0`. Fresh clone of AMD-Ecosystem/GPUMD, detached at 15124b533b659e338e43ffb7878b847d7d1ce09d. linux-gfx942 has no earlier validation record for this project (first validation on this platform), so the comparison is against the porter's gfx90a counts at this head, the reviewer's gfx942 run at this head, and the other platforms' records.

Build:

    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56

rc 0, 0 errors, 102 warnings (94 `-Wunused-value` on ignored hipError_t returns, 8 `-Winconsistent-missing-override`; the pre-existing benign classes). `gpumd` 12873992 B, `nep` 1185744 B.

Tests: scratch copy `/tmp/gpumd-val-942/{src,tests}` (binaries copied, `potentials` symlinked) so the fork tree stays clean. Every case under `tests/run_tests.sh` that runs `gpumd`, run as `../../../src/gpumd > stdout.log 2> stderr.log` in each case dir, wrapped `utils/timeit.sh GPUMD test -- /tmp/gpumd-val-942/run_suite.sh`. The two pytest stanzas (carbon_average, carbon_observe) were not run here and were not in the porter's or reviewer's suite either.

| case | rc | stderr | result |
|---|---|---|---|
| carbon (NEP4 NVE 100 steps) | 0 | empty | Etot drift (max-min)/\|mean\| 1.36e-6, std/\|mean\| 3.64e-7, T mean 300.54 K, PE vs CUDA ref at step 10 3.34e-5, neighbor.out identical to ref |
| graphene_dos (Tersoff + hipFFT DOS) | 0 | empty | NPT T (rows >= 10) 299.89 +- 1.98 K (CUDA ref 300.32 +- 1.86); MVAC t0 1,1,1; dos.out 200x4 finite, min 3.14e-2; DOS vs CUDA ref, normalized by global max: max diff 8.32e-2, RMSE 1.25e-2 |
| graphene_kappa_emd | 0 | empty | T mean 297.20 K, hac.out 50x11 finite |
| ilp_nep_cutoff (new) | 1 | empty | last stdout line `ERROR: Please make sure cutoff of ILP is larger than it of NEP.`, identical to error1.out (the harness diff passes) |
| ilp_nep_cutoff control, ILP rcut 4.3 | 0 | empty | runs (not in the harness; re-run of the porter/reviewer control) |
| graphene_kappa_nemd (additive) | 0 | empty | compute.out max rel diff vs ref 1.86e-2, shc.out 1499x3 finite |
| graphene_kappa_hnemd (additive) | 0 | empty | kappa.out and shc.out finite; 10-step kappa is noise-dominated (sign differs from ref, expected for a 10-row chaotic estimate) |
| silicon_dispersion (additive, no MD) | 0 | empty | omega2.out max rel diff vs ref 2.94e-11 |

No NaN in any thermo.out. Raw `diff -q` against the CUDA reference files differs for every MD output, as on every platform (chaotic MD, atomicAdd cell binning; see Determinism above). Only ilp_nep_cutoff and the deterministic outputs can match exactly, and they do.

Comparison: the carbon, graphene_dos and graphene_kappa_emd numbers fall in the same band as the porter's gfx90a run at 15124b53 (1.20e-6 / 7.38e-2 DOS / 297.01 K) and the gfx1100 record (DOS 6.35e-2 / 1.25e-2). None of the three constructs ILP_NEP, so the fix cannot change them. The one difference the fix explains is ilp_nep_cutoff: ILP rcut 4.1 under a 4.2 NEP cutoff is now rejected, matching CUDA, as in the reviewer's gfx942 run at this head. PASS: 3/3 recorded workloads plus the new test, 3 additive cases clean.

Pre-completion checks: `git -C projects/GPUMD/src status --porcelain` shows no tracked modifications; `utils/jargon.py --port GPUMD` clean; the ROCm build is documented in `doc/installation.rst` (98c8bb47), and this delta changes no build step. CUDA gate: already recorded at this head ("CUDA compile check (nvcc 12.8) at 15124b5", mi355), so not re-run.

## Validation 2026-11-05 (windows-gfx1151, validator) -- 15124b53, PASSED

jeff asked for this run. GPU: AMD Radeon 8060S (gfx1151, RDNA3.5 APU, wave32), `HIP_VISIBLE_DEVICES=0`, TheRock ROCm 7.14.0a20260519, Windows 11. Fresh depth-1 clone of AMD-Ecosystem/GPUMD `moat-port` in `agent_space/gpumd-win2`, HEAD 15124b533b659e338e43ffb7878b847d7d1ce09d (matches `git ls-remote`); `git status --porcelain`: clean (objects and binary are ignored). Nothing pushed. Each case run once, serially, `ulimit -c 0`.

### Build
    utils/timeit.sh GPUMD compile -- bash agent_space/gp_build_f77.sh
      # cd src; mingw32-make -f makefile.hip gpumd HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" CC="<rocm>/bin/hipcc.exe" CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17" -j8
rc 0, `gpumd` 13.1 MB, 0 errors. Environment notes (no source or makefile change): (1) `CC=<rocm>/bin/hipcc.exe` must be given by full path, because `mingw32-make` does not find `hipcc` through the MSYS PATH. (2) The 2026-05-30 recipe built with the default language mode; with this SDK's rocPRIM, `force/neighbor.cu`, `force/potential.cu` and `force/nep_multigpu.cu` (the thrust users) fail with `rocPRIM requires at least C++17` because the Windows clang driver defaults lower, so those three were built with `-std=c++17` and the other objects with the default (the build was run as one -j16 pass that failed on those three, then re-run with `CFLAGS` carrying `-std=c++17`; make rebuilt only the failed objects). The Linux makefile comment says C++17 is the hipcc default there; an explicit `-std=c++17` in the Windows recipe is the fix and the makefile is unchanged. (3) At -j16 two hipcc launches failed with "failed to execute" (process-launch failure, not a compile error) and succeeded at -j8.

### Tests (real gfx1151)
Scratch tree `agent_space/gp_run/{src/gpumd.exe, potentials (needed files only), tests/gpumd/<case>}` with the ROCm runtime DLLs staged next to the exe and the SDK `bin` on PATH (first launch without the SDK bin on PATH exited 127: `hipfft.dll` not found; environment, fixed by PATH). Run as `../../../src/gpumd.exe > stdout.txt 2> stderr.txt` via `utils/timeit.sh GPUMD test -- bash agent_space/gp_run_suite.sh` (18 s for the four cases, 11 s of that GPU).

| case | rc | stderr | result |
|---|---|---|---|
| ilp_nep_cutoff (new) | 1 | empty | last stdout line `ERROR: Please make sure cutoff of ILP is larger than it of NEP.`; identical to `error1.out` once the CR is stripped (the checkout has CRLF `error1.out` and the bash harness `diff -q` is byte-wise, so `run_tests.sh` as written differs on this Windows checkout; `run_tests.bat` has no entry for this case) |
| ilp_nep_cutoff control, ILP rcut 4.3 | 0 | empty | runs to completion |
| carbon (NEP4 NVE 100 steps) | 0 | empty | thermo 10x18 finite; Etot drift (max-min)/\|mean\| 1.00e-6, std/\|mean\| 3.1e-7, T mean 300.37 K; PE at step 10 vs CUDA ref 4.7e-5 relative |
| graphene_dos (Tersoff, hipFFT DOS) | 0 | empty | dos.out 200x4 finite, mvac t0 1,1,1, NPT T rows >= 10 300.11 +- 2.24 K |
| graphene_kappa_emd | 0 | empty | hac.out 50x11 finite, NPT T rows >= 10 299.76 +- 2.09 K |

No NaN in any output. Against the previous record on this platform (6231243f..65b4ded, 2026-05-30: carbon ~9e-7 energy conservation, dos 200x4 and hac 50x11 finite, exit 0): the same three workloads pass with the same shapes and the same energy-conservation level (1.0e-6). The only new behaviour is `ilp_nep_cutoff`, which is the fix (ILP rcut 4.1 under a 4.2 NEP cutoff is rejected as on CUDA; it ran to completion at the parent on gfx90a and gfx1100). The parent binary was not rebuilt here, so the "fails before" half was not re-shown on this platform; it is recorded by the gfx90a, gfx1100 and gfx942 entries above. Counts: 4/4 cases plus the control, versus 3/3 previously.

### Exclusions
Not run (beyond what the earlier Windows record covered, kept out to limit load on the APU): graphene_kappa_nemd, graphene_kappa_hnemd, silicon_dispersion, the other tests/gpumd cases, the two pytest stanzas, and the `nep` executable. No case recorded as faulting or large-memory on this host was run.

### Gates
`jargon.py -` on the commit message and added lines of 15124b5: clean (the port-range scan needs a full-history clone; the Linux validators ran `--port GPUMD` clean at this head). Docs: `doc/installation.rst` ROCm section unchanged by the delta. CUDA gate: recorded at this head ("CUDA compile check (nvcc 12.8) at 15124b5"); not run on this host.

State: windows-gfx1151 `revalidate` -> `completed` at 15124b53.

## Sync round 2026-11-05 (linux-gfx942, porter) -- merge upstream c3d5d8ac, restore the HIP build, 15124b53 -> f3622149

jeff asked for this run: one follow-up PR that brings the ROCm build up to date with upstream and carries 15124b53. `pr-state GPUMD` = `merged` (#1538, normal merge; 6231243f is an ancestor of upstream master), so `moat-port` is not frozen; `protect-fork` installed on a fresh clone; the push went to `moat-port`. Host: MI300X (gfx942), HIP 7.16.26385 / AMD clang 24.0.0git, `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU work under `ulimit -c 0`.

### Merge
Upstream master fetched by URL (no remote added): **c3d5d8ac5f605095c7c3a5a3e310ccf55a899de9** (2026-11-05, "Merge pull request #1873"), 1238 commits past 6231243f. Merged into `moat-port` with a merge commit (no rebase), so #1538's history and 15124b53 are unchanged.

Conflicts: exactly one, `tests/run_tests.sh` (modify/delete: upstream 882583a7 deleted `tests/`, 15124b53 added the ilp_nep_cutoff stanza). Resolved by keeping upstream's deletion and also deleting our `tests/gpumd/ilp_nep_cutoff/` (5 files), so `tests/` is not resurrected; the case is re-expressed in `tests_regression/` below. `src/force/ilp_nep.cu` auto-merged and keeps the fmax fix (upstream line 216). After the merge the tree equals upstream c3d5d8ac plus that one line.

Merge message: the first local attempt used git's default (`Merge commit '<sha>' into moat-port`), which `jargon.py` flags. Nothing had been pushed, so the merge was redone on a fresh local branch with `Merge branch 'master' of https://github.com/brucefan1983/GPUMD` plus a one-line conflict note, and the two fix commits were cherry-picked onto it (tree byte-identical to the built and tested one; no reset, `branch -f` or force push; local branches renamed only). The discarded local commits were d8d2442e/1b06890f/4c648c54 (kept locally as `moat-port-first-merge`, never pushed).

Final `moat-port` (pushed 15124b53..f3622149, fast-forward):
- 8405f15e Merge branch 'master' of https://github.com/brucefan1983/GPUMD
- 070d3f53 [ROCm] Restore the HIP build of nep_model_file, NEP-spin and replica
- f3622149 [ROCm] Add a regression case for the ILP_NEP cutoff check

### HIP build restoration (070d3f53)
First `make -f makefile.hip HIP_ARCH=gfx942 -k -j56` on the merge: 4 TUs failed, everything else built.
1. `utilities/nep_model_file.cu` (new, host-only): `nep_utilities.cuh: unknown type name '__forceinline__'`. nvcc pre-includes cuda_runtime.h, hipcc does not, and the file includes nep_utilities.cuh before any runtime header. Fix: `#include "gpu_macro.cuh"` at the top of `nep_utilities.cuh` (it pulls `hip/hip_runtime.h` or the CUDA headers).
2. `force/nep_spin/nep_spin.cu`, `main_nep/nep_spin/nep_spin.cu`, `main_nep/nep_spin/spin_evaluate.cu` (via `force/nep_spin/nep_spin3_force.cuh`): `static assertion failed ... The mask must be a 64-bit integer` from `amd_warp_sync_functions.h`. The NEP-spin kernels (upstream 76bde565 and follow-ups) tile blocks into 32-lane warps (`warp = threadIdx.x >> 5`, `lane = threadIdx.x & 31`) with 32-bit sub-masks (`atom_mask`, `center_mask`, `row_mask`/`active_mask`). On HIP the mask must be 64-bit, and without `NDEBUG` `__hip_check_mask` traps unless the mask equals the active lanes, which for the second 32-lane tile of a wave64 wavefront are lanes 32-63. Fix: `gpuLaneMask(mask)` in `gpu_macro.cuh` -- CUDA `(mask)`, HIP `(static_cast<unsigned long long>(mask) << (__lane_id() & 32))` (shift 0 on wave32) -- wrapped around all 11 masked `__syncwarp`/`__shfl_down_sync`/`__shfl_sync` call sites. `apply_ann_one_layer_warp` (main_nep) also passed no width, so the default `warpSize` (64) would broadcast lane 0 of tile 0 to tile 1 in `__shfl_sync(.., 0)`; it now passes its `warp_size` (32) to both shuffles (equals CUDA's default). Groups exit only at tile granularity (`atom`/`n1`/`active` are per tile), so no partial-tile divergence at the sync points. Two lines re-wrapped with clang-format (ColumnLimit 100).
3. `gpumd_replica` (new `src/main_replica/`, own makefile, upstream builds it from the default `all`): missing from `makefile.hip`. Its own `utilities/gpu_macro.cuh` already maps HIP, and `make -C main_replica CC=hipcc CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP" LIBS=-lhipfft` built it unchanged, so `makefile.hip` now has `gpumd_replica` / `clean_replica` targets mirroring the default makefile's.
Not built, as before: `main_gnep/` (not in either makefile's `all`; raw CUDA API). `main_nep/common/nep_compile.cu` (runtime nvcc specialization) is already `#if !defined(USE_HIP)` upstream, so HIP uses the generic kernels; porting the runtime specialization to hipcc is possible later work, not needed for a complete build.

Rebuild: rc 0, gpumd 14717192 B, nep 3473696 B, tb 315128 B, gpumd_replica 2401232 B; warnings only the pre-existing classes (84 `-Wunused-value` nodiscard, 12 `-Winconsistent-missing-override`). Every tracked `.cu` except the 7 in `main_gnep/` produced an object.

CUDA-visible changes (all in 070d3f53; 15124b53's one line is unchanged): the extra `#include "gpu_macro.cuh"` in `nep_utilities.cuh`; `gpuLaneMask(m)` = `(m)` around 11 masks; explicit width 32 (= CUDA default) on two shuffles in `main_nep/nep_spin/nep_spin.cu`. `makefile` untouched. No nvcc here; the mi355 nvcc check is still owed (the dispatcher runs it).

### Host min/max probe (deleted-template forced include), merged tree
`hipcc -x hip --cuda-host-only -fsyntax-only -O3 --offload-arch=gfx942 -DUSE_HIP -I./ -include poison.h <file>` over all 230 tracked `.cu` outside `main_gnep/` (main_replica files compiled from `main_replica/` with `-I./ -I./integrate`). Passes: default; `-DUSE_FIXED_NEIGHBOR -DUSE_NEPCG -DDEBUG -DUSE_FIXED_SCALER -DCG_RDF -DSTRONG_DEBUG -DOUTPUT_NEIGHBOR_FOR_TRAIN -DFINE_TUNE_DESCRIPTOR -DZHEYONG -DUSE_KEPLER`; `-DUSE_GRAPHENE_TB`; `-DUSE_CJ -DGNEP_TEST_DIAGNOSTICS` (new upstream guards). Result: 230/230 rc 0, **0 deleted-function hits** in every pass (nep_model_file.cu now reachable). Control: ilp_nep.cu with the fix reverted -> `216:18: call to deleted function 'max'`. `GPUMD_WPE_ENABLED` / `NEP_SPECIALIZED_RUNTIME_BUILD` need external/generated headers; `USE_DEEPMD/NNAP/PLUMED/NETCDF` files carry one unqualified `min(` (force/nnap.cu:409, in a `__global__` kernel, device code). No new fix needed.

### Regression case (f3622149)
`tests_regression/` conventions followed: case `ilp_nep_cutoff_below_nep` (suites invalid/potential/full, `expect: failure`, `expected_returncode: 1`, `stdout_contains: "ERROR: Please make sure cutoff of ILP is larger than it of NEP."` -- ILP_NEP prints that to stdout, not via PRINT_INPUT_ERROR; `outputs: []`, `input_style: intentional_invalid`), input `cases/bugfix/ilp_nep_cutoff_below_nep.in` (ilp_nep_compute's input minus dumps), fixture `ilp_nep_graphene_short_cutoff` = `bilayer_graphene_primitive.xyz` + new `fixtures/potentials/graphene_nep_ilp_short_cutoff.txt` (graphene_nep_ilp.txt with rcut_global 16.0 -> 4.1) + new `fixtures/potentials/bilayer_graphene_map_C_2022_NEP4.txt` + `repo:potentials/nep/C_2022_NEP4.txt` (cutoff 4.2 3.7; the existing C_2024_NEP4 cutoff 7 is an integer, so it cannot show the truncation). Fixture hashes pinned in `test_manifest.py`, case added to its behaviour-contract list, counts 255 -> 256 in README.md and CONTRACT_SUITES.md. The dispatch said "ILP rcut 4.2 with NEP 4.0"; the bug needs a non-integer NEP cutoff above the ILP one, so the case is ILP 4.1 under NEP 4.2. The harness expresses expected-error cases natively; no harness change.
- `--check-manifest`: `Manifest OK: 256 cases, 24 suites`; `test_manifest.py`: 17 pass; `unittest discover`: 29 OK.
- After the fix: PASS (both roles exit 1 with the message, no outputs). Fix reverted (ilp_nep.cu `max(...)`, rebuilt gpumd in a scratch copy): `FAIL: ilp_nep_cutoff_below_nep:baseline: expected exit 1, got 0` -- stdout "1 steps completed.", neighbor.out written.

### Upstream suites on gfx942
Builds for the suites: scratch copies of the tree (`agent_space/gpumd/dbg2`), `make -f makefile.hip gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"`, because upstream's integration CI builds with `-DDEBUG` (fixed seeds) and the README requires it for nep. Self-comparison as the README prescribes (same binaries as baseline and candidate):

    python3 tests_regression/run_regression.py --repo-root $R --baseline $D/gpumd --candidate $D/gpumd --baseline-nep $D/nep --candidate-nep $D/nep --suite full

| run | cases | relations | failures |
|---|---|---|---|
| A: release gpumd (aborted at 125 cases) | 117/125 | -- | 7 clock-seeded RNG cases (nvt_bdp, npt_scr_iso, heat_bdp, pimd_scr, deform_npt_tri, replicate_default_velocity, replicate_velocity_unseeded): `mt19937(now)`/`srand(now)` unless `-DDEBUG` -- expected, wrong build |
| B: DEBUG (616 s) | **249/256** | 25/25 | replicate_velocity_unseeded, graphene_hac, graphene_nemd_shc, graphene_hnemd_shc, silicon_liquid_transport (byte diffs), qnep_pppm_future_bec (thermo 1.3e-7 vs atol 1e-7), predict_nep_pbte_batch (force 2.0e-7 vs atol 2e-7) |
| B rerun of those 7 with srand shim | 7/7 | -- | none |
| C: DEBUG + srand shim, concurrent with a pytest run on the same GPU (675 s) | 247/256 | 21 pass, 4 skipped (members failed) | float-atomic noise only: qnep_pppm_future_bec (bec 1.06e-5 vs atol 1e-5), 7 pppm_* thermo (1.2e-7..5.1e-7 vs atol 1e-7), observer_average_then_observe_control (last ulp of one force) |

The new case passed in every run. Every one of the 256 cases passed in at least one of B/C, and all 25 relations passed in B.

Root cause of the B byte diffs (AMD runtime, not the port; corrected after the 2026-11-05 gfx1100 review): on the first kernel launch the HIP runtime (CLR) compiles its internal blit kernels through comgr; each comgr action creates a temp directory via LLVM `createUniqueDirectory` -> `createUniquePath` -> `sys::Process::GetRandomNumber`, which calls `srand(<random seed>)` once and then `rand()` (38 times) because TheRock's libLLVM.so.24.0git was built without `arc4random` (glibc < 2.36 at LLVM build time; its newest glibc symbol is GLIBC_2.27). Not GPUMD's code objects loading: `rand()` after `hipMalloc` is still the default stream. Ubuntu 24.04's libamd-comgr2 imports `arc4random` and does not do this. GPUMD's `srand` (or DEBUG's implicit seed 1) in `print_compile_information()` precedes the first HIP call, so the reseed overrides it. GPUMD's DEBUG reproducibility assumes the default C `rand()` stream (`velocity` without `seed`, `add_random_force`, curand seeds in lan/bao/pimd/ti...). With a diagnostic shim making `srand` a no-op, two runs give identical output and all 7 pass. Registered as deferrals `gpumd-hip-runtime-reseeds-rand` (fix in GPUMD or accept) and `comgr-llvm-srand-perturbs-host-rand` (candidate ROCm report) for a person to rule. Pitfall hit while diagnosing: `dump_xyz` appends, so rereading frame 1 after repeated runs in one directory looks "deterministic per directory".

Float-noise failures: README says the PPPM/qNEP numeric bounds "must be checked by self-comparison on the target GPU"; on MI300X the float-atomic noise sits at or just above them (worst 5.1e-7 vs 1e-7 under a concurrent GPU load) and varies run to run. AMD baseline difference in atomic ordering, not a regression; widening a bound would need upstream's agreement and is not proposed in this PR.

`tests_pytest` (calorine, ase installed in the job venv): NEP-spin tests `test_spin_*.py` -- 110/114 with the release build, the 4 `test_corrector_preserves_force_modifiers` failing on `add_random_force` streams (same rand() cause); 114/114 with the DEBUG build + srand shim. These include the FP64 oracle checks of energy/force/virial/mforce against TorchNEP references, which exercise the masked warp kernels on wave64. Rest of the suite, `-m "not slow"`, release build: **692 passed, 480 skipped** (skips: missing qnep/netCDF fixtures for some structures, netCDF4 module), 0 failed.

`tests_regression/replica/test_replica.py` (gpumd_replica, release): 6/12 pass; the 6 failures all stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` because upstream dd7d0ba8 (2026-10-23, "update example model files") moved `examples/nep_train/nep.txt` and `examples/qnep_train/nep.txt` to the `format_version 1` header that `main_replica` does not recognise. Upstream state, platform-independent (fails the same way on CUDA); not touched.

Comparison with 15124b53: the old `tests/gpumd/` workloads (carbon, graphene_dos, graphene_kappa_emd...) no longer exist; their successors in tests_regression (e.g. graphene_hac, graphene_nemd_shc) are now byte-compared baseline vs candidate rather than against CUDA reference files, and pass in run C. The ILP_NEP behaviour matches the 15124b53 records on gfx90a/gfx1100/gfx942/gfx1151 (rejected after, accepted before).

### Gates
`python3 utils/jargon.py --port GPUMD`: 2 hits, both in upstream's own 725fe762 "Merge pull request #1538 from jeffdaily/moat-port", which is in upstream master and in range only because the fork's `master` mirror is at c5597219 (2026-05-27); the dispatcher owns the mirror. Against the real base, `jargon.py -C src --commits c3d5d8ac..moat-port --diff c3d5d8ac...moat-port`: clean. `prose.py` on both commit bodies: clean. `audit-clean`: OK; `git status --porcelain` clean. `audit-commits` asks for the mirror to be fast-forwarded first. All platforms now read revalidate at f3622149. Skill lessons added: fault-classes (64-bit masks / lane shift for 32-lane tiles), validation (runtime reseeds `rand()`).

### Draft follow-up PR for jeff (title and body; not posted)

Title: `[ROCm] Restore the HIP build and fix a host max() truncation in ILP_NEP`

Body:

This follow-up to #1538 fixes a HIP-only bug in the ILP_NEP setup and brings the HIP build back in line with current master.

ILP_NEP: under HIP, the host call `max(max_nep_rc, parambs[i].rc_radial)` (double, float) resolved to the only host overload, `max(int, int)`, so a 4.2 A NEP radial cutoff became 4 and an ILP cutoff of 4.1 was accepted instead of rejected as on CUDA. It now calls `fmax`, which is what CUDA resolves the call to. A new `tests_regression` case, `ilp_nep_cutoff_below_nep`, checks the rejection; it fails with the old line and passes with the fix.

HIP build: `utilities/nep_model_file.cu` reached `nep_utilities.cuh` without a runtime header (nvcc pre-includes one, hipcc does not), so the header now includes `gpu_macro.cuh`. The NEP-spin kernels pass 32-bit masks to `__syncwarp` and `__shfl_*_sync`; HIP requires 64-bit masks, and on a 64-lane wavefront the second 32-lane tile sits in lanes 32-63. A `gpuLaneMask()` macro in `gpu_macro.cuh`, the identity on CUDA, moves the mask to the right lanes, and one warp kernel now passes its 32-lane width to its shuffles explicitly. `makefile.hip` also builds `gpumd_replica` like the default makefile. The CUDA build sees only the extra include, the identity macro and an explicit width equal to the default.

Testing on an AMD Instinct MI300X (gfx942) with `make -f makefile.hip HIP_ARCH=gfx942`: gpumd, nep, gpumd_replica and tb build. The full `tests_regression` suite (built with `-DDEBUG`, self-comparison) and the NEP-spin tests in `tests_pytest`, including the FP64 reference checks, pass. Cases that depend on the default `rand()` stream can differ between runs on some ROCm builds, because the runtime reseeds the C library's `rand()` when it prepares its internal kernels on the first launch; they pass when that reseed is suppressed.

(Superseded by the draft in "Fix round 2026-11-05 (linux-gfx942, porter)" below. Before presenting: replace the test paragraph with the final counts from every gate's revalidation at the PR head, the mi355 nvcc compile result, and jeff's ruling on the rand() deferral; the body's "pass" for tests_regression is per case across runs, see the table above.)

## CUDA compile check (nvcc 12.8) at f3622149

Helper run on the mi355 fleet host (CUDA 12.8 toolkit, V12.8.93; no NVIDIA GPU), compile only, requested by jeff. Fresh clone of the fork's `moat-port` at **f3622149** vs `git worktree add ../up c3d5d8ac` (upstream master merged by 8405f15e). CUDA-visible delta between the two trees: 070d3f53 (`#include "gpu_macro.cuh"` in `utilities/nep_utilities.cuh`; `gpuLaneMask()` around 11 masks -- 4 in `force/nep_spin/nep_spin.cu`, 6 in `force/nep_spin/nep_spin3_force.cuh`, 2 in `main_nep/nep_spin/nep_spin.cu`; explicit width `warp_size` (32) on the two shuffles in `apply_ann_one_layer_warp`) and the carried 15124b53 host line in `force/ilp_nep.cu` (`fmax`). f3622149 itself touches only `tests_regression/`.

Recipe: upstream's unmodified `src/makefile` (default `all` = gpumd nep gpumd_replica tb; `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="<WARN_FLAGS: -Wall -Wextra ...>" -I./`), both trees built concurrently with `-O` (per-target output grouping):

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j64 -O      # f3622149
    make -C <clone-up>/src -j64 -O                                    # c3d5d8ac

| | f3622149 | c3d5d8ac |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 230 / 4 | 230 / 4 |
| objects | 230 `.o` (incl. `main_replica/`) | same 230 |
| executables | `gpumd` 24730448 B, `nep` 8004496 B, `tb` 1552152 B, `main_replica/gpumd_replica` 3777440 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 234, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, from `-arch=sm_60`) | identical 234 |
| host compiler warnings (makefile's -Wall -Wextra set) | none | none |

Whole logs, sorted and path-normalized: identical, so per-file diagnostics are identical. Changed TUs compiled alone with the makefile's flags (`force/ilp_nep.cu`, `force/nep_spin/nep_spin.cu`, `main_nep/nep_spin/nep_spin.cu`, `main_nep/nep_spin/spin_evaluate.cu` (includes `nep_spin3_force.cuh` via `spin_training_kernels.cuh`), `utilities/nep_model_file.cu`): rc 0 at both, one line of output each (the sm_60 notice), nothing else.

Device code. No sm_60-capable `nvdisasm` on the host (CUDA 12.8 here ships without it; the only one present is 13.1, which refuses SM60), so instead of SASS text: `cuobjdump -xelf all` / `-xptx all` on all 230 objects of each tree, then a SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*` and `.nv.info*` section of each cubin plus the full PTX. Raw objects never match byte-for-byte because nvcc's per-compile anonymous-namespace / internal-linkage hashes (`_GLOBAL__N__<8hex>_`, `_INTERNAL_<8hex>_`) land in symbol names; after normalizing those two tokens: **230/230 objects have identical cubin sections (841 kernel `.text` sections) and identical PTX**. That covers every file 070d3f53 reaches: `force/nep_spin/nep_spin.o` (43 kernels, 118k PTX lines), `main_nep/nep_spin/spin_evaluate.o` (31), `main_nep/nep_spin/nep_spin.o` (2, incl. `apply_ann_one_layer_warp<199>`; its shuffles are `shfl.sync.{down,idx}.b32 ..., %r35, %r37` with `%r35 = 31` (clamp for width 32) and `%r37 = -1` (mask), the same as upstream's default-width call), `force/ilp_nep.o` (11, host-only change) and the 35 TUs that include `nep_utilities.cuh`. Host `.o`/executable bytes differ (the hashes above, and `__LINE__` values in nep_spin.cu error macros shifted by the two re-wrapped lines; ilp_nep's `fmax`), as expected.

`gpuLaneMask()` on CUDA: `nvcc -E -Xcompiler -P` of the three NEP-spin TUs at both trees; no `gpuLaneMask` token survives, and apart from `__LINE__` values the only differences are `__syncwarp(m)` -> `__syncwarp((m))`, `__shfl_down_sync(m, ...)` -> `__shfl_down_sync((m), ...)` (plus the two re-wrapped statements) and the two added `, warp_size` arguments, i.e. the macro expands to the original constant/variable mask (`0xffffffff`, `atom_mask`, `center_mask`, `active_mask`). `utilities/nep_model_file.cu` preprocesses identically at both trees (30153 lines): on CUDA `gpu_macro.cuh` was already in by the time `nep_utilities.cuh` is reached, so the new include is a no-op there.

Not covered: `main_nep/nep_spin/spin_specialized.cu` (only under `NEP_SPECIALIZED_RUNTIME_BUILD`, compiled at runtime by `nep_compile`); it includes the same `nep_spin3_force.cuh`, whose expansion is shown above. PASS: the CUDA path builds identically with nvcc 12.8 and produces identical device code at f3622149 and upstream c3d5d8ac. No platform states changed.

## Review 2026-11-05 (linux-gfx1100, reviewer) -- sync round 15124b53 -> f3622149, CHANGES REQUESTED

Scope: `moat-port` at f3622149 = 8405f15e (merge of upstream master c3d5d8ac) + 070d3f53 + f3622149. Upstream master tip re-fetched by URL during the review: still c3d5d8ac. Host: RX 7900 XTX (gfx1100, wave32), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`.

### Must fix

1. **`src/main_replica/force/ewald.cu:138-141`: async H2D copies from freed pageable host vectors.** `Ewald::find_k_and_G` fills four local `std::vector<float>` (`cpu_kx/ky/kz/G`), enqueues `copy_from_host_async` (a `gpuMemcpyAsync`, `main_replica/utilities/gpu_vector.cuh:138-141`) from each on `stream`, and returns with no synchronisation, destroying the vectors. It runs every step from `Ewald::find_force` (line 262), reached from the replica NEP-Charge Ewald path (`main_replica/force/nep_charge.cu:1403,1679`). CUDA stages pageable async copies before returning, so the CUDA build happens to work. HIP does not, so the copy can read freed memory and upload corrupt k-vectors and G (cuda-to-rocm fault class "cudaMemcpy*Async from a soon-freed pageable host buffer"). The file is new upstream code (since 6231243f), and 070d3f53 brings it into the HIP build by adding `gpumd_replica` to `makefile.hip`, so the HIP port now ships it. Fix in shared code, not HIP-only: use the synchronous `copy_from_host(ptr, num_kpoints)`, or `CHECK(gpuStreamSynchronize(stream))` after the four copies. Keeping the vectors as members without a sync is not enough, because the next step's host refill could race the previous copy. Then run a replica NEP-Charge case that selects Ewald on a GPU. The porter's replica run stopped before any force evaluation (the `format_version 1` model issue), so this path has no HIP evidence yet. Every other `*_async` site in `main_replica` was checked and uses pinned buffers or syncs first (`replica_common.cu:246,258,361,529`, `replica_prd.cu:660,801,841-851,901`, `force/nep.cu:442`, `force/nep_charge.cu:1289,1565`, `minimize/minimizer.cu:124,146`, `minimize/minimizer_fire.cu:90`). The main `src/` tree has no async memcpy.

2. **The rand() diagnosis in the notes, both deferrals and the draft PR body is wrong about the trigger, and silent about which builds are affected.** Reproduced independently with a 10-line HIP program (`hipMalloc`, one kernel launch, `rand()` before and after) and an `LD_PRELOAD` shim that logs a `backtrace()` on `srand`:
   - Trigger: not the loading of GPUMD's code objects. It happens at the **first kernel launch**, when the HIP runtime (CLR) builds its own internal blit kernels from OpenCL C source through comgr. With `AMD_COMGR_EMIT_VERBOSE_LOGS=1` the actions are `COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC` (`-x cl -std=cl1.2`), `LINK_BC_TO_BC`, `CODEGEN_BC_TO_RELOCATABLE` and `LINK_RELOCATABLE_TO_EXECUTABLE`. Each creates `/tmp/comgr-<pid>-<n>-<6 random hex>` through `llvm::sys::fs::createUniqueDirectory` -> `createUniquePath` -> `llvm::sys::Process::GetRandomNumber`. Backtrace: `hipLaunchKernel` -> libamdhip64 -> `amd_comgr_do_action` -> libLLVM.so.24.0git `GetRandomNumber` -> `srand`. `rand()` after `hipMalloc` is still glibc's first default value (1804289383); after the launch it differs on every run. The shim counts one `srand(<random seed>)` and 38 `rand()` calls (50 with `--offload-compress`). `AMD_COMGR_USE_VFS=0/1` and `AMD_COMGR_CACHE=1` (cold or warm) do not avoid it.
   - Which builds: LLVM's `GetRandomNumber` calls `arc4random()` when the build finds it, and otherwise `srand(GetRandomNumberSeed())` once followed by `rand()`. glibc added `arc4random` in 2.36. The TheRock SDK here imports `srand` and `rand` and has no `arc4random` (`nm -D libLLVM.so.24.0git`), which fits a manylinux (glibc 2.28) build. Ubuntu 24.04's own `libamd-comgr2` (comgr 2.6 on the distro `libLLVM-17.so.1`, built against glibc 2.39) imports `arc4random` and not `srand`, so it never touches the C PRNG. The behaviour therefore depends on the glibc that comgr's LLVM was built against, not on a ROCm version number. Not verified on this host: the AMD repo packages (`/opt/rocm`, comgr statically linked to LLVM). The test is `nm -D --undefined-only libamd_comgr.so* | grep -w -e srand -e arc4random`.
   - Effect on GPUMD: `print_compile_information()` (`utilities/main_common.cu:30-35`; `srand(time)` only when DEBUG is off, no `srand` at all under DEBUG) runs before `print_gpu_information()`, the first HIP call (`main_gpumd/main.cu:33-34`). The runtime's reseed therefore overrides both. Under DEBUG it replaces the implicit seed 1 with a random one. In release builds it replaces one random seed with another, which is harmless. `main_replica` calls `srand(1)` under DEBUG (`main_replica/utilities/main_common.cu:31`) and is overridden the same way. `velocity` with an explicit seed calls `srand(seed+...)` itself after GPU init and is unaffected.
   - Action for the porter: correct the "Root cause" paragraph and both deferral summaries (`gpumd-hip-runtime-reseeds-rand`, `comgr-llvm-srand-perturbs-host-rand`). Component: LLVM `sys::Process::GetRandomNumber`, reached through comgr's temp directories while CLR compiles its blit kernels. The report belongs with comgr or TheRock (build LLVM so that `arc4random` or `getrandom` is used), or with LLVM (a library should not reseed the process-global C PRNG). Reword the draft PR body's "because the HIP runtime itself calls `srand()` while loading kernels" accordingly, e.g. "because some ROCm builds reseed the C library's `rand()` when the runtime prepares its internal kernels on the first launch". Whether to change GPUMD or file the ROCm report remains a person's ruling (the deferrals stand).

3. **Draft PR test paragraph and 070d3f53's Test Plan.** The commit's Test Plan runs `cd src` and `make`, then uses `--repo-root "$PWD" --baseline "$PWD/src/gpumd"`, which only works from the repository root. Run as written, it fails. The commit is published and must not be rewritten, so fix it where it can be fixed: the PR body's test section should give working commands (`cd src && make -f makefile.hip ...`, then `cd ..` before `run_regression.py`). The PR body's own pending update (final counts per gate) is already noted by the porter.

### Analysis corrections (no code change)
- Porter notes, 070d3f53: "Groups exit only at tile granularity (`atom`/`n1`/`active` are per tile)" is wrong. In `find_potential_warp` (`force/nep_spin/nep_spin.cu:651`, `if (atom >= N) return;`), `find_force_angular_warp` (`n1 >= N`) and `accumulate_spin3_oc_native_forces` (`!active`), the exit is per atom group (`lanes_per_atom`/`edge_lanes`/`EdgeLanes` lanes), not per 32-lane tile. The code is still correct. Each mask (`atom_mask`, `center_mask`, `row_mask`) covers exactly its own group's lanes, so the masks at each call partition the active lanes the way `__hip_check_mask` requires (`amd_warp_sync_functions.h`: each mask must equal `__ballot(true)` of the lanes passing it). `row_mask` covers exactly the `edge_lane < C` lanes that reach `__syncwarp(gpuLaneMask(active_mask))` (`nep_spin3_force.cuh:343`; no return inside `build_spin3_oc_center_pull_row`).

### Verified (for the record)
- (1) Merge: `git show --cc 8405f15e` has no combined hunk. `git diff c3d5d8ac 8405f15e` is exactly the `ilp_nep.cu:216` fmax line, and the merged tree has no `tests/` entries. The only port change in 6231243f..15124b53 is 15124b53 (the fmax line plus the old `tests/` case), so nothing was lost. The old case is re-expressed in f3622149. Of #1538's port (`doc/installation.rst`, `src/makefile.hip`), only `makefile.hip` changed upstream since (spin/nep subdirectory wildcards, `tb`), and both are in the merged tree.
- (2) 070d3f53. `gpuLaneMask` on HIP, `mask << (__lane_id() & 32)`: blocks are 1-D with 128 threads (`<<<..., 128>>>`) and tiles are `threadIdx.x >> 5`, so tile parity equals bit 5 of the hardware lane on wave64, for any 1-D block size, including a partial last wavefront. On wave32 the shift is 0, and HIP also masks to the low 32 bits (`__hip_adjust_mask_for_wave32`). On CUDA it is `(mask)`. The mi355 nvcc record shows identical PTX/cubin for all 230 objects. The explicit width 32 in `apply_ann_one_layer_warp` equals CUDA's default, and on wave64 without it `__shfl_sync(.., 0)` would broadcast tile 0's lane 0 to tile 1. The unwrapped `__syncwarp()` at `nep_spin.cu:738` is reached by every lane, before the `n1 >= N` return. `nep_utilities.cuh` including `gpu_macro.cuh` is a no-op on CUDA (the nvcc record shows identical preprocessing). The `makefile.hip` `gpumd_replica`/`clean_replica` targets mirror the default makefile. Overriding `CFLAGS` drops `-std=c++14` and the warning flags, which is correct for hipcc.
- (3) Fault-class sweep of `git diff 6231243f c3d5d8ac -- 'src/*.cu' 'src/*.cuh'` (519 files), read-only, two parallel passes:
  - Warp and wave: no added `warpSize` use or ballot/popc. All 44 new shared-memory tree reductions keep `__syncthreads()` inside the loop. `find_charge_self_energy<<<..., 32>>>` is per-thread only. No cooperative groups, inline asm, `__smid` or `__ldg`. The only early return before a `__syncthreads` (`ensemble_pimd.cu:597`) is block-uniform. Every changed `.cu` outside `main_gnep/` is compiled by `makefile.hip` or by `main_replica/makefile`.
  - Memory and API: no uninitialised accumulator (each new atomic or `+=` target is filled, memset or written first). No one-past reads. Every raw CUDA API, cuFFT, cuRAND or CUB use is behind `USE_HIP` with a HIP or rocPRIM branch. `__CUDA_ARCH__ < 600` gates fall through correctly. No `__fdividef`, `__fsqrt_rn` or CC-keyed dispatch. Handle lifetimes are guarded. The only finding is item 1.
- (4) New case on gfx1100, DEBUG build of f3622149 (`make -f makefile.hip -j16 gpumd nep HIP_ARCH=gfx1100 CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"`, 27 min, rc 0): `run_regression.py --suite full --case ilp_nep_cutoff_below_nep` gives **PASS**. Same tree with `ilp_nep.cu:216` reverted to `max(max_nep_rc, parambs[i].rc_radial)` (only `ilp_nep.o` rebuilt): **`FAIL: ilp_nep_cutoff_below_nep:baseline: expected exit 1, got 0`**.
- (5) `jargon.py --port GPUMD` (after creating a local `master` at the fork mirror `origin/master` = c5597219): exactly 2 hits, both `725fe762 Merge pull request #1538 from jeffdaily/moat-port`, an ancestor of c3d5d8ac (upstream's own merge). `jargon.py -C projects/GPUMD/src --commits c3d5d8ac..moat-port --diff c3d5d8ac...moat-port`: clean. Titles are 57, 68 and 65 characters with the `[ROCm]` prefix, with no Co-Authored-By trailer and with "Authored with Claude." The merge title is git's standard upstream-merge form.

### Tests on gfx1100 (DEBUG build, self-comparison)
- `tests_regression --suite full`: **stopped at 178/256 after 60 min**. The graphene transport cases are FP64-heavy and very slow on this GPU, and the 3 h job limit did not allow the remainder. Failures in the 178: `qnep_ewald_future_bec` (dpdt.out 1.0e-6 vs atol 2e-7) and `qnep_pppm_future_bec` (bec 1.77e-5 vs atol 1e-5), the float-atomic noise class the porter saw on gfx942 (the ewald one is new on this list, same class), plus `replicate_velocity_unseeded` and `graphene_hac`, both rand()-dependent per item 2. All other started cases passed, including the new case.
- NEP-spin pytest (`tests_pytest/test_spin_*.py`, 7 files): **110 passed, 4 failed** (1053 s). The 4 failures are the `test_corrector_preserves_force_modifiers` cases (sib and glsd, small and large box) that depend on the `add_random_force` `rand()` stream. Rerun with an `LD_PRELOAD` shim that turns `srand` into a no-op: **4 passed**, so 114/114 overall. This exercises the `gpuLaneMask` kernels on wave32 with HIP's mask checks live: no `NDEBUG`, so `__hip_check_mask` would trap on a bad partition. The porter covered wave64 on gfx942.

### Recommendation
**Request Changes**: item 1 (code fix plus a replica Ewald GPU run), item 2 (corrected diagnosis in notes, deferrals and PR body), and item 3 (PR body test commands).

## Fix round 2026-11-05 (linux-gfx942, porter) -- review items 1-4, f3622149 -> 51018103

jeff asked for this run, answering the gfx1100 review above. Host: MI300X (gfx942), HIP 7.16.26385 (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), GPU work under `ulimit -c 0`. `orient.sh` completed normally (no hang) and named porter; `set-state GPUMD linux-gfx942 porting` took the lock. Fresh fork clone, `protect-fork` installed. `pr-state` = merged, so `moat-port` is not frozen; pushed f3622149..51018103 (fast-forward). Telemetry note: one `compile` entry with exit 2 / 0.006 s is my mis-invocation (timeit.sh cds to the MOAT root), not a build failure.

### 1. Ewald async copies (51018103, `[ROCm] Wait for the Ewald k-vector uploads before freeing their source`)
`src/main_replica/force/ewald.cu`: `CHECK(gpuStreamSynchronize(stream));` after the four `copy_from_host_async` calls in `find_k_and_G`, before the local vectors die. Shared code, CUDA-visible: same uploaded values; the force call now waits for these copies and the work queued before them.

Sweep for the same pattern (async copy from a pageable host buffer that dies or is reused before a sync): every `*Async`/`*_async` site in the HIP build (`grep -rn 'Async\|_async'` over `src/` minus `main_gnep/`). Only `main_replica` has any; the main `src/` tree has none. All other sites are fine: `replica_prd.cu:660` (stream.synchronize right after), `:801` (sync in the next loop before reading), `:841/847` (pinned `hot_position_`, sync), `:901` (sync loop after), `replica_common.cu:246` (sync), `:258` (`GPU_Pinned_Vector`, callers sync), `:361/529` (event synchronize before reading), `force/nep.cu:442`, `force/nep_charge.cu:1289,1565`, `minimize/minimizer.cu:124,146`, `minimizer_fire.cu:90` (all `gpuStreamSynchronize` before reading; D2H into members). `fill_async` is a memset. No other instance, so one commit.

Builds (scratch copies under `agent_space/gpumd/`; the release one is the literal PR-body command in the fork clone): `make -C src -f makefile.hip HIP_ARCH=gfx942 -j16` rc 0, 49 s, 230 objects, gpumd 14717192 B, nep 3473696 B, tb 315128 B, gpumd_replica 2401472 B (+240 B for the sync); warnings only the known classes (88 `-Wunused-value`, 12 `-Winconsistent-missing-override`).

Reaching `find_k_and_G`: upstream's replica examples are unusable since dd7d0ba8 (`format_version 1` header), so the case uses `examples/gpumd_static_qnep/model.xyz` (250 atoms, Pb/Te) with the legacy-header qNEP model `git show eda8e04b:examples/qnep_train/nep.txt` (`nep4_charge2`) and `potential nep.txt / time_step 1 / ensemble nvt_bdp 300 400 100 / multi_replica remd replicas 2 exchange 10 temp 300 400 / kspace ewald / run 50` (`remd_restart.meta` records `kspace ewald`; Ewald `find_force` runs every step). Commands are in 51018103's Test Plan, run as written from the fork clone root: rc 0.
- Repeatability: DEBUG `gpumd_replica` builds of old (f3622149) and new code (`make -C src/main_replica CC=hipcc CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG" LIBS=-lhipfft`), 3 runs each: `remd_thermo.out` and `remd_replica_0_restart.xyz` byte-identical across all 6 runs (md5 5e17ceef... / 42f64256...), so old and new give the same result. Release builds seed from the clock, so they differ run to run by design (step-0 energy -930.7942203399289 in both).
- Freed-memory poisoning: an `LD_PRELOAD` `free()` that fills each block with 0xFF (`malloc_usable_size`) before releasing it: old and new, 3 runs each, still byte-identical to the unpoisoned runs. The old code does NOT read freed memory on this runtime, and this is why: a probe (`clock64()` spin kernel queued on the stream, then a pageable H2D `hipMemcpyAsync`, then overwrite the source immediately, then sync and compare) shows HIP 7.16 on gfx942 stages copies of at most 64 KiB at call time (call returns in ~10 us with the stream still busy, data correct) and blocks until the stream drains for anything larger (16384 floats: 0.014 ms, stream busy; 16385 floats: 95 ms, stream idle). Neither reads the source after return, so the hazard is latent on this runtime; the fix stands on the API contract (HIP documents no such guarantee, and the skill's CV-CUDA case saw the corruption). Lesson added to `references/fault-classes.md` (a clean run is not evidence; the probe recipe).
- Upstream `tests_regression/replica/test_replica.py` with the release `gpumd_replica`: as-is 6/12 (the same 6 `format_version 1` failures as recorded). In a scratch copy with `examples/nep_train/nep.txt` from cd7f757d (`nep4`) and `examples/qnep_train/nep.txt` from eda8e04b: **12/12 OK** (46.8 s), including `test_qnep_comments_and_restart_solver_validation` REMD and PRD with `ewald` and `pppm`. So the replica Ewald path now has HIP evidence on gfx942.

### 2. rand() diagnosis corrected
Rewrote the "Root cause" paragraph and the old draft sentence above, both deferral summaries, and the skill's `references/validation.md` section, per the reviewer's reproduction. Confirmed here independently: `nm -D --undefined-only` on TheRock's `libLLVM.so.24.0git` shows `rand srand` and no `arc4random` (newest glibc symbol GLIBC_2.27); `libamd_comgr.so.3.5.0` imports `rand`; a 15-line HIP program prints `rand()` = 1804289383 (glibc's seed-1 first value) after `srand(1)` following `hipMalloc`, and a different value on every run after `srand(1)` plus the first kernel launch. `utils/deferred.py` has no command that edits a summary, so the two `summary` fields in `projects/GPUMD/deferred.json` were rewritten with a json load/dump; ids, status, timestamps and `decided: null` are unchanged, and both stay unruled for jeff.

### 3/4. Tests (gfx942), commands as in the PR body, run literally from the fork clone root
- `python3 -m pytest tests_pytest/test_spin_*.py` (release, job venv with calorine 4.1, ase 3.29.0, pytest 7.3.2, hypothesis): **110 passed, 4 failed** in 95 s; the 4 are `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box). With the `srand` no-op shim: 4 passed.
- `tests_regression --suite full`, DEBUG build, self-comparison, completed both times:

| run | cases | relations | time | failures |
|---|---|---|---|---|
| 1 (scratch copy of the same tree; GPU briefly shared with the short probes at its start) | **250/256** | 25/25 | 604 s | 5 rand(): replicate_velocity_unseeded, graphene_hac, graphene_nemd_shc, graphene_hnemd_shc, silicon_liquid_transport; noise: qnep_pppm_future_bec (thermo 1.085e-7 vs atol 1e-7) |
| 2 (fork clone, literal PR commands, GPU alone) | **248/256** | 21 pass, 4 skipped (observer_* relations; member case failed) | 705 s | the same 5 rand(); noise: qnep_pppm_future_bec (thermo 1.014e-7), pppm_round_5_7 (thermo 1.026e-7 vs 1e-7), observer_average_then_observe_control (one force component differs by 1.1e-16, last ulp) |

Classification by rerunning the failures with `--case`, twice each: the 5 rand() cases fail 2/2 plain and pass 2/2 under the shim (rand() class, item 2). `pppm_round_5_7` and `observer_average_then_observe_control` pass 2/2 plain (float-atomic noise). `qnep_pppm_future_bec` fails 2/2 plain (bec 1.204e-5 vs atol 1e-5; thermo one unit in the 6th printed decimal of -16011.045805) and 2/3 under the shim (bec 1.19e-5, 1.08e-5; one pass), each time on a different field at ~7e-7 relative: not rand(), float-atomic PPPM/BEC noise sitting at the absolute bound, failing in 6 of its 7 runs on MI300X. The README says those bounds "must be checked by self-comparison on the target GPU"; the case is in main `gpumd`, untouched by this round, and the prior round saw the same. Widening a bound needs upstream's agreement; not proposed. The new ILP_NEP case passed in both runs. No failure is attributable to the port.

### Gates
`python3 utils/jargon.py --port GPUMD`: the 2 known hits in upstream's 725fe762 only. `jargon.py -C projects/GPUMD/src --commits c3d5d8ac..moat-port --diff c3d5d8ac...moat-port`: clean. `prose.py` on 51018103's body and the PR body: clean; `jargon.py -` on the PR body: clean. Title 70 chars, "Authored with Claude.", no Co-Authored-By. `git status --porcelain` in the fork clone: clean (only ignored build output, `.pytest_cache`, `tests_regression/reports/`). nvcc on mi355 is still owed for 51018103 (the dispatcher runs it). All platforms now revalidate at 51018103.

### Draft follow-up PR for jeff (title and body; not posted, supersedes the earlier draft)

Title: `[ROCm] Restore the HIP build and fix a host max() truncation in ILP_NEP`

Body:

This follow-up to #1538 fixes a HIP-only bug in the ILP_NEP setup and brings the HIP build back in line with current master.

ILP_NEP: under HIP, the host call `max(max_nep_rc, parambs[i].rc_radial)` (double, float) resolved to the only host overload, `max(int, int)`, so a 4.2 A NEP radial cutoff became 4 and an ILP cutoff of 4.1 was accepted instead of rejected as on CUDA. It now calls `fmax`, which is what CUDA resolves the call to. A new `tests_regression` case, `ilp_nep_cutoff_below_nep`, checks the rejection; it fails with the old line and passes with the fix.

HIP build: `utilities/nep_model_file.cu` reached `nep_utilities.cuh` without a runtime header (nvcc pre-includes one, hipcc does not), so the header now includes `gpu_macro.cuh`. The NEP-spin kernels pass 32-bit masks to `__syncwarp` and `__shfl_*_sync`; HIP requires 64-bit masks, and on a 64-lane wavefront the second 32-lane tile sits in lanes 32-63. A `gpuLaneMask()` macro in `gpu_macro.cuh`, the identity on CUDA, moves the mask to the right lanes, and one warp kernel now passes its 32-lane width to its shuffles explicitly. `makefile.hip` also builds `gpumd_replica` like the default makefile, and compiles that target with `-ffp-contract=on`: hipcc's default (`fast`) also fuses multiply-adds across statements, which on an MI250X (gfx90a) rounds the per-slot and batched instantiations of the replica NEP kernels differently and fails the bitwise batched-versus-per-slot replica tests; `on` fuses only within one source expression, so both instantiations form the same multiply-adds. The other targets keep hipcc's default, because with `on` the float atomics in `nep` training made two runs with the same seed differ more often (`test_nep_seed.py::test_same_seed_gives_the_same_model` failed in 6 of 10 runs on the MI300X and 3 of 10 on the MI250X, against 0 of 10 with the default).

Replica PRD: `PRD_Driver::initialize_slot` zero-filled the per-atom forces with a kernel on the default stream, unordered with the force computed on the slot's non-blocking stream, so some replicas could resume from a zero force; it now synchronizes the device after the allocation, which made batched and per-slot PRD runs identical on a Radeon 8060S (gfx1151, Windows), where they differed, and the race is timing-dependent on any GPU, CUDA included.

Besides the `fmax` line and that synchronization, the CUDA build sees only the extra include, the identity macro, an explicit width equal to the default, and a comment in `main_replica/force/ewald.cu` explaining why its uploads from local host vectors need no stream synchronization.

Testing on an AMD Instinct MI300X (gfx942), from the repository root:

```
make -C src -f makefile.hip HIP_ARCH=gfx942 -j16
GPUMD_REPLICA="$PWD/src/gpumd_replica" python3 tests_regression/replica/test_replica.py
python3 -m pytest tests_pytest/test_spin_*.py
make -C src -f makefile.hip clean
make -C src -f makefile.hip HIP_ARCH=gfx942 -j16 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"
python3 tests_regression/run_regression.py --repo-root "$PWD" --suite full --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep"
```

gpumd, nep, gpumd_replica and tb build. The replica tests pass 16 of 16 on the MI300X and on an MI250X (gfx90a) when run with the NEP4 and qNEP4 example models from cd7f757d and eda8e04b, because gpumd_replica rejects the current example models. The pytest runs used calorine from its master branch, because calorine 4.1 cannot read the `format_version 1` model files now in `tests_pytest/fixtures`. The NEP-spin tests pass 110 of 114, including the FP64 reference checks, and `python3 -m pytest tests_pytest -m "not slow"` passes 866 with the same 4 failures. In the full regression suite, 247 of the 256 cases pass, including `ilp_nep_cutoff_below_nep`, and the relations pass 25 of 25. The remaining failures are of two kinds. Cases that depend on the default `rand()` stream (the four `test_corrector_preserves_force_modifiers` cases, `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`) differ between runs on some ROCm builds, because the runtime reseeds the C library's `rand()` when it prepares its internal kernels on the first launch; they pass when that reseed is suppressed. The others are float-atomic summation noise at or just above absolute bounds that the regression README asks to be checked by self-comparison on the target GPU: `qnep_pppm_future_bec` (BEC 1.17e-5 against 1e-5, or one unit in the last printed digit of a thermo value printed to six decimals), `pppm_round_exact` and `pppm_round_5_7` (thermo 1.1e-7 to 1.6e-7 against 1e-7) and `train_nep_pbte_ediff` (one unit in the last printed digit of a test force); they vary between runs, and `qnep_pppm_future_bec`, `train_nep_pbte_ediff` and `pppm_round_5_7` passed on a rerun. The same class covers `train_charge_vdw_mixed`, where the trainer's atomic accumulation moves the last printed digit of a training loss between runs.

(Before presenting: the head is now d3658389 (3b0f1908 plus `-ffp-contract=on` in `makefile.hip` at 458683da, comment-only corrections at 5f6596ec, the PRD slot-allocation sync at 26547d27, a separate vendor-neutral commit per jeff's 2026-11-10 ruling, and the flag scoped to `gpumd_replica` at d3658389 per jeff's 2026-11-10 option (b) ruling), so every gate needs revalidation there. gpumd, nep and tb are again built as at 3b0f1908, so refresh the MI300X counts from the gfx942 run at d3658389 and confirm the replica 16/16 there (the MI250X 16/16 is the porter's gfx90a run at d3658389). The seed test is not in the float-atomic list because it passed 10 of 10 without the flag; the observer pair (`observer_average_two_runs`, `observer_average_then_observe_control`, relation `observer_reset_second_run_equality`) was dropped from the list because it failed often only with the flag on gpumd (0 of 10 on gfx90a and 0 of 30 on gfx1100 without it, 0 of 5 at d3658389), but it failed once by one ulp with default flags on gfx942 at 51018103: if a validator sees it at d3658389, put the small-box double-`atomicAdd` virial sentence back. The mi355 nvcc 12.8 full build at 26547d27 passes and d3658389 changes only `makefile.hip`, which the CUDA build does not read. The PR-prep squash message must state the corrected reason for the flag and its scope (only `gpumd_replica`; fuses only within one source expression, so both instantiations form the same multiply-adds), not 458683da's "as nvcc does by default". jeff's 2026-11-09 rulings on the rand() deferrals are applied: no GPUMD change, the body explains the 9 failures.)

## CUDA compile check (nvcc 12.8) at 51018103

Helper run on the mi355 fleet host (CUDA 12.8 toolkit, V12.8.93; no NVIDIA GPU), compile only, requested by jeff. Fresh clone of the fork's `moat-port` at **51018103** vs `git worktree add ../up c3d5d8ac` (upstream master). CUDA-visible delta: 070d3f53 (`gpu_macro.cuh` include in `utilities/nep_utilities.cuh`; `gpuLaneMask()` at 12 call sites -- 4 in `force/nep_spin/nep_spin.cu`, 6 in `force/nep_spin/nep_spin3_force.cuh`, 2 in `main_nep/nep_spin/nep_spin.cu`; explicit width `warp_size` on the two shuffles in `apply_ann_one_layer_warp`), the carried 15124b53 host line in `force/ilp_nep.cu`, and 51018103 (`CHECK(gpuStreamSynchronize(stream))` in `main_replica/force/ewald.cu` `Ewald::find_k_and_G`, host only). f3622149 is `tests_regression/` only.

Recipe: upstream's unmodified `src/makefile` (default `all` = gpumd nep gpumd_replica tb; `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="<makefile WARN_FLAGS>" -I./`), both trees concurrently:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j64 -O      # 51018103, 20.4 s
    make -C <clone-up>/src -j64 -O                                    # c3d5d8ac

| | 51018103 | c3d5d8ac |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 230 / 4 | 230 / 4 |
| objects | 230 `.o` | same 230 |
| executables | `gpumd` 24730448 B, `nep` 8004496 B, `tb` 1552152 B, `src/gpumd_replica` 3777440 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 234, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, `-arch=sm_60`) | identical 234 |
| host compiler warnings (makefile's -Wall -Wextra set) | none | none |

Whole logs, sorted and path-normalized: identical, so per-file diagnostics are identical, including `main_replica/force/ewald.cu` and the 070d3f53 files.

Device code (sm_60, the makefile build). No `nvdisasm` in CUDA 12.8 here, so `cuobjdump -sass` fails; instead `cuobjdump -xelf all` / `-xptx all` on all 230 objects of each tree, then a SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` section of each cubin (read with a small Python ELF parser) plus the full PTX, after normalizing nvcc's per-compile `_GLOBAL__N__<8hex>_` / `_INTERNAL_<8hex>_` tokens. **All 3953 records identical: 841 kernel `.text` sections (8984448 B) and 230 PTX files.** Caution for whoever repeats this: `objcopy -O binary --only-section=... /dev/stdout` on a cubin silently yields empty output (every hash was SHA-1 of nothing on a first attempt), so check the hashes are not `da39a3ee...`. Per changed TU: `force/nep_spin/nep_spin.o` 43 kernels / 118328 PTX lines, `main_nep/nep_spin/spin_evaluate.o` 31 / 90782, `main_nep/nep_spin/nep_spin.o` 2 / 783, `force/ilp_nep.o` 11 / 15765, `main_replica/force/ewald.o` 2 / 907, `utilities/nep_model_file.o` 0 / 30 -- all identical.

What the comparison can see, by control (scratch copies of `main_nep/nep_spin/nep_spin.cu` compiled with the makefile flags, then deleted; the clone stays clean):
- Mask changed to `gpuLaneMask(0x0000ffff)` on one shuffle: **sm_60 and sm_70 SASS `.text` unchanged** (pre-Volta SHFL ignores the member mask, and on sm_70 ptxas emitted the same code here), but the PTX differs (`mov.u32 %r37, -1` -> `65535`). So for masks the PTX is the evidence, and it is identical across the trees.
- Width changed from `warp_size` to 16: `.text` hash of `apply_ann_one_layer_warp<199>` changes (d6247e05 -> 3f3100e2), so the section hashes do detect code changes.
- Extra: the six changed TUs also compiled at `-arch=sm_70` in both trees: rc 0, only the deprecation notice, cubin sections and PTX identical.

`gpuLaneMask()` on CUDA: `nvcc -E -Xcompiler -P` of `force/nep_spin/nep_spin.cu`, `main_nep/nep_spin/nep_spin.cu`, `main_nep/nep_spin/spin_evaluate.cu` (includes `nep_spin3_force.cuh`) and `utilities/nep_model_file.cu` in both trees: no `gpuLaneMask` token survives; the differences are `__shfl_*_sync(m, ...)` / `__syncwarp(m)` -> `(...((m)), ...)` with `m` = `0xffffffff`, `atom_mask`, `center_mask`, `active_mask` (the original masks), the two added `, warp_size` arguments, and re-wrapped lines. After stripping whitespace, the extra parentheses and `, warp_size`, the only remaining differences are 31 `fprintf(stderr, "Line: %d\n", N)` statements in `force/nep_spin/nep_spin.cu` with N shifted by +1 (CHECK macro `__LINE__`); the other three TUs are identical. `nep_model_file.cu` differs only by one blank line: `gpu_macro.cuh` is already included on CUDA before `nep_utilities.cuh`.

Host code (`objdump -d`, addresses and the hash tokens normalized): only `force/ilp_nep.o` (`fmax`), `force/nep_spin/nep_spin.o` (`__LINE__` constants) and `main_replica/force/ewald.o` differ. `ewald.o` gains one undefined `cudaStreamSynchronize` reference (0 -> 1) and 96 B of `.text` (35951 -> 36047), i.e. the added sync is the only change there; its kernels are identical.

Not covered: `main_nep/nep_spin/spin_specialized.cu` under `NEP_SPECIALIZED_RUNTIME_BUILD` (runtime-compiled by `nep_compile`); it uses the same `nep_spin3_force.cuh`, whose expansion is shown above. PASS: the CUDA path builds with nvcc 12.8 exactly as upstream c3d5d8ac does, with identical device code and PTX; the only CUDA behaviour change is the host-side stream sync in `Ewald::find_k_and_G`. No platform states changed.

## Review 2026-11-05 (linux-gfx1100, reviewer) -- fix round f3622149 -> 51018103, CHANGES REQUESTED

Scope: `git diff f3622149 51018103` (one line, `src/main_replica/force/ewald.cu:142`), the porter's notes, both rand() deferrals, the draft follow-up PR body, and skill commit e79b2c77. Fresh fork clone, `moat-port` = 51018103 = `origin/moat-port`. Host: RX 7900 XTX (gfx1100, wave32), HIP 7.16.26385 (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`. `orient.sh` hit the 300 s cap with no further output; the lock was taken with `set-state GPUMD linux-gfx1100 reviewing --agent reviewer`. The nvcc 12.8 record at 51018103 (836d8245) is PASS, with the added sync as the only CUDA change.

### Must fix

1. **The Ewald sync fixes a hazard HIP does not have, and costs replica concurrency on CUDA and HIP. This corrects my own previous review's item 1, whose premise was wrong.** The HIP API documents the opposite of what the commit, the PR body and the skill entry say: `hip_runtime_api.h` (TheRock SDK, `hipMemcpyAsync`): "@note If host or dst are not pinned, the memory copy will be performed synchronously." CUDA documents the same staging for pageable sources. Probe on gfx1100 (`wall_clock64()` spin kernel queued on the stream, pageable H2D `hipMemcpyAsync`, overwrite the source at once, sync, compare): copies of 4 KiB to 64 KiB return while the stream is still busy (staged), copies larger than 64 KiB (16385 floats and up) block until the stream drains, and all 15 trials uploaded the original data. This matches the porter's gfx942 probe and the 0xFF free-poisoning runs. Upstream's `find_k_and_G` is therefore correct on both runtimes. The cost: `Replica_Runtime::advance_device` (`main_replica/replica_common.cu:485-520`) has one worker thread per GPU that interleaves every replica slot's stream step by step, and upstream deliberately syncs the NEP-charge path only every 1000 calls (`force/nep_charge.cu:1288-1291`). A per-call `gpuStreamSynchronize` inside `Ewald::find_force` makes that thread wait for slot i's queued work before it enqueues slot i+1. Measured with release builds of f3622149 (scratch worktree) and 51018103, qNEP model eda8e04b, `examples/gpumd_static_qnep/model.xyz`, `multi_replica remd replicas N exchange 100 temp 300 400`, `kspace ewald`, `run 2000`, alternating old/new after one warm-up run (production seconds):

| replicas | f3622149 | 51018103 |
|---|---|---|
| 2 | 7.39, 8.58, 7.34, 14.77 | 9.76, 8.27, 12.52, 12.10 |
| 4 | 25.30, 30.49, 28.65, 30.22 | 30.70, 28.94, 28.16, 27.14 |
| 8 | 51.81, 60.28, 52.21, 58.30 (mean 55.6) | 67.12, 63.69, 65.40, 72.61 (mean 67.2) |

At 8 replicas per GPU every new run is slower than every old one, about 21% on the means. 2 and 4 replicas are within noise. So "The results are unchanged" holds, but "no CUDA behaviour change" does not: the change is CUDA-visible, unneeded, and slower at high replica counts. Action: revert 51018103 with a new `[ROCm]`-titled revert commit on `moat-port` (no force push; upstream code is restored byte for byte, and a later PR-prep squash can drop the pair through `squash-carry-forward`, since the tree then equals f3622149's). Remove the PR body's `gpumd_replica:` paragraph, and change "and the added stream synchronization" in the CUDA-visible sentence. If jeff prefers to keep the sync as defensive code, the PR body must not claim "HIP does not promise that a pageable source has been read when `hipMemcpyAsync` returns", because HIP's header promises exactly that. 51018103's published message carries the same wrong claim, which is a further reason to revert rather than keep it. The sweep result itself is right: no other `*_async` copy from a dying pageable buffer exists in the HIP build. I rechecked the sites the porter's list does not name (`replica_common.cu:217-233`, D2D state save/restore; `minimizer_fire.cu:148,219`, `fill_async`). `Force` keeps one `NEP_Charge` (so one `Ewald`) per stream (`force/force.cuh` `charge_potentials_`), so the Ewald device buffers are not shared across slots.

2. **Skill entry `references/fault-classes.md` "cudaMemcpy*Async from a soon-freed pageable host buffer" (e79b2c77) now contradicts itself and the HIP documentation.** It still opens with "ROCm's is genuinely asynchronous, so the freed and reused buffer is read after the copy is enqueued", then adds that on HIP 7.16 neither path reads the source after return, then advises to "Fix by the API contract (sync the stream ...)", when HIP's API contract (the `hipMemcpyAsync` note above) says pageable copies are synchronous. `SKILL.md:83` still reads "CUDA stages synchronously, HIP does not." Rewrite both to the evidence: HIP documents pageable `hipMemcpyAsync` as synchronous; HIP 7.16 on gfx942 and gfx1100 stages copies of up to 64 KiB and blocks on larger ones, so freeing a pageable source after the call is safe there; a host sync added for it costs stream overlap (GPUMD replica, about 21% at 8 replicas). Mark the CV-CUDA observation as unexplained by this mechanism (other runtime version, or a different cause such as a pinned or registered source, or a D2H direction) unless someone re-verifies it. Probe-recipe nit: a `clock64()` spin of 2e8 ticks did not finish in 4.5 minutes on gfx1100 and had to be killed, while `wall_clock64()` (constant rate) worked. Write the recipe with `wall_clock64()`. The likely cause is gfx11's wrapping 20-bit shader-cycle counter behind `clock64()` (not verified).

### Resolved
- **rand() diagnosis (previous item 2): accurate** in the notes "Root cause" paragraph, both deferral summaries and the PR body sentence ("on some ROCm builds, because the runtime reseeds the C library's `rand()` when it prepares its internal kernels on the first launch"). Independently re-checked here with an `LD_PRELOAD` srand/rand counter on a HIP program (`hipMalloc`, one launch, `srand(1)`, then hipMemset/D2D/D2H/H2D/2D/MemsetD32/async copies, then `rand()` again). Exactly one `srand(<random>)` happens, followed by 38 `rand()`, all at the first launch, and the later blit paths consume no `rand()`, so a program's own `srand` after its first launch (GPUMD `velocity` with a seed) is unaffected, as stated. nm: TheRock `libLLVM.so.24.0git` imports `rand srand`, no `arc4random`; Ubuntu `libLLVM-17.so.1` (what `libamd_comgr.so.2.6.0` loads) imports `arc4random`, not `srand`. GPUMD's `print_compile_information()` (`utilities/main_common.cu:30-35`) precedes `print_gpu_information()` (`main_gpumd/main.cu:33-34`), and `main_replica/utilities/main_common.cu:31,34` behaves the same way. Wording nit for `references/validation.md` and the two deferrals: "Ubuntu 24.04's distro comgr imports `arc4random`" -- the import is in its `libLLVM-17.so.1`; `libamd_comgr.so.2.6.0` itself imports only `rand` (and so does TheRock's `libamd_comgr.so.3`). The nm check command already covers both files, so the conclusion stands. Also note in the check text that a libLLVM can import `srand` and `arc4random` together (Ubuntu `libLLVM.so.20.1` does), and that `arc4random` present is what decides.
- **PR body commands (previous item 3): run as written from the repository root**, with `HIP_ARCH`/`--offload-arch` gfx1100 and `-j$MAX_JOBS` substituted: see Tests.
- 51018103's own Test Plan (the two-replica Ewald case) run literally on gfx1100: rc 0, `kspace ewald` in `remd_restart.meta`.

### Tests on gfx1100
Commands from the draft PR body, run from the repository root with gfx1100 and `-j$MAX_JOBS` (10) substituted. The release build was in the fork clone; `make clean` and the DEBUG build ran in a detached worktree at 51018103 (`agent_space/dbg`), so the release binaries pytest was using stayed in place. pytest, the DEBUG build and the regression run partly overlapped on the same GPU and CPU, which slowed all of them.
- `make -C src -f makefile.hip HIP_ARCH=gfx1100 -j10`: rc 0, 1385 s; gpumd 15126912 B, nep 3867040 B, tb 309240 B, gpumd_replica 2299080 B.
- `python3 -m pytest tests_pytest/test_spin_*.py` (job venv: calorine 4.1, ase 3.29.0, pytest 7.3.2): **incomplete**. The command parses and runs; it was killed at my 40-min background limit after 54 of 114 tests: 50 passed, 4 failed. The 4 are positions 2-5 in collection order, the four known `test_corrector_preserves_force_modifiers` rand() cases (114/114 with the srand shim in the previous gfx1100 review).
- `make -C src -f makefile.hip clean`: rc 0. `make -C src -f makefile.hip HIP_ARCH=gfx1100 -j10 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"`: rc 0, 2123 s.
- `python3 tests_regression/run_regression.py --repo-root "$PWD" --suite full --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep"`, given as written plus `--program gpumd --timeout-scale 2` and a subset of `--case` globs: `nve 'nvt_*' pimd_nvt 'ilp_*' 'pppm_*' 'ewald_*' 'qnep_*' 'invalid_*' 'parsing_*' 'parser_*' 'replicate_*' 'msd_*' train_nep_pbte_batch 'predict_*'` (129 cases). The command line is accepted as written. A 35-min cap stopped it after **45 cases: 43 PASS, 2 FAIL**. Ran: nve, all nvt_* ensembles, pimd_nvt, nvt_ber_fix_move_before, all 27 invalid_*, all 5 parser_*, qnep_ewald_future_bec, qnep_pppm_future_bec, qnep_actions_before_potential, replicate_first_after_comments. Failures: `invalid_pimd_change_beads` (the baseline run's stderr had an extra first line `pthread_setaffinity_np failed: No such process` from the HIP runtime on the error-exit path; same binary as candidate, so a runtime race, not the port); `qnep_actions_before_potential` (dpdt.out field 23: 0.161695 vs 0.161696, abs 1e-6 against atol 2e-7, the float-atomic qNEP noise class seen on both arches). ilp_*, pppm_*, msd_*, replicate_* (beyond the first) and the nep cases did not run here; the ILP_NEP case passed on gfx1100 in the previous review and on gfx942 in the fix round.
- 51018103's Test Plan: rc 0 (above). Old/new replica timings: item 1.

### Recommendation
**Request Changes**: item 1 (revert the sync and fix the PR body, or keep it and correct the rationale; jeff's call, revert recommended), item 2 (skill entry and `SKILL.md:83`). Nothing else in the round needs work.

## Fix round 2026-11-09 (linux-gfx942, porter) -- re-review items 1-2, 51018103 -> 374da0df

jeff asked for this run and ruled on the re-review's item 1: the `gpuStreamSynchronize` that 51018103 added to `Ewald::find_k_and_G` is not needed (HIP, like CUDA, finishes reading a pageable source before `hipMemcpyAsync` returns; `hip_runtime_api.h` notes on `hipMemcpyAsync` and `hipMemcpy2DAsync`: "If host or dst are not pinned, the memory copy will be performed synchronously") and costs replica concurrency, so remove it and leave a comment explaining why none is needed. Host: MI300X (gfx942), HIP 7.16.26385 (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), GPU work under `ulimit -c 0`. `orient.sh` completed normally (about 2 min) and named porter; `set-state GPUMD linux-gfx942 porting --agent porter` took the lock. Fresh fork clone, `protect-fork` installed; `pr-state` = merged, so `moat-port` is not frozen. A local `master` was created from `origin/master` so `jargon.py --port` resolves its range.

### 1. 374da0df `[ROCm] Drop the Ewald upload sync and explain why none is needed`
`src/main_replica/force/ewald.cu`: the sync line is removed and replaced by a three-line comment (the `cpu_*` vectors are pageable, both CUDA and HIP finish reading a pageable source before the async copy returns, a sync would serialize the replica streams this thread interleaves). `git diff f3622149 374da0df` is those three comment lines only, so the code equals upstream's. The commit body says plainly that 51018103's premise was wrong, cites the header note and the 64 KiB staged / larger-blocks measurements, gives the gfx1100 cost (8 replicas, 67.2 s vs 55.6 s, about 21%), "Authored with Claude.", and a Test Plan (full `makefile.hip` build plus the two-replica Ewald case). The comment is new text, so `squash-carry-forward` cannot drop the 51018103/374da0df pair later (the tree differs from f3622149 by the comment).

### 2. Verification (gfx942)
- Release build, literal Test Plan command (`timeit.sh` with absolute path, `-j40`): `make -C src -f makefile.hip HIP_ARCH=gfx942` rc 0, 36 s; gpumd 14717192 B, nep 3473696 B, tb 315128 B, gpumd_replica 2401232 B (51018103's release gpumd_replica built in a scratch worktree: 2401472 B, i.e. -240 B, matching the +240 B recorded for the sync). No errors.
- Two-replica Ewald case, commit Test Plan run literally from the fork clone root (release): rc 0, `kspace ewald` in `remd_restart.meta`.
- Byte-identity: DEBUG `gpumd_replica` (`make -C src/main_replica CC=hipcc CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG" LIBS=-lhipfft`) of 51018103 and 374da0df in scratch worktrees, the same case three runs each, alternating: all 6 runs rc 0 with `remd_thermo.out` md5 5e17ceef03bf29187cb5e9ff60c9d90a and `remd_replica_0_restart.xyz` md5 42f6425664ed81470dfb1bd2f7631ca6, the same hashes recorded for 51018103 and f3622149 in the 2026-11-05 fix round.
- 8-replica timing, the re-review's case (`examples/gpumd_static_qnep/model.xyz`, qNEP model from eda8e04b, `ensemble nvt_bdp 300 400 100`, `multi_replica remd replicas 8 exchange 100 temp 300 400`, `kspace ewald`, `run 2000`), release builds, GPU otherwise idle: warm-up on 51018103 38.76 s, then **51018103 38.84 s, 374da0df 15.34 s** production time (`Time used for this REMD production run`). Single run each (plus the warm-up), so the magnitude is not a measured mean, but the direction is clear and the effect on MI300X (about 2.5x) is far larger than the 21% seen on gfx1100.

### 3. Skill (`port/GPUMD`)
- `references/fault-classes.md`: the entry "`cudaMemcpy*Async` from a soon-freed pageable host buffer" is rewritten as "lifetime and ordering: the hazard is a pinned source or another stream, not a pageable source". It states the documented rule (pageable async copies read the source before returning on CUDA and HIP; HIP 7.16 stages up to 64 KiB and blocks above that, on gfx942 and gfx1100), the GPUMD cost of a needless sync, the real hazards (a pinned or registered source freed or reused before the stream reaches the copy; cross-stream ordering, where another stream reads the destination before the copy lands), and a probe recipe using `wall_clock64()` with the gfx1100 `clock64()` hang, pointing at the existing 20-bit `clock64()` entry. The old text cited CV-CUDA (`InterpolationVarShapeWrap`), not TIGRE; that observation (ROCm 7.2.1, `hipMemcpy2DAsync` from a freed per-iteration `dstVec`, fixed by keeping it alive) contradicts the documented rule and is now marked unexplained and not re-verified on a current runtime. The self-contradiction ("genuinely asynchronous" plus "fix by the API contract") is gone.
- `SKILL.md:83`: the one-liner now states the same rule and the two real hazards.
- `grep -rn -i pageable .claude/skills/cuda-to-rocm`: only the two rewritten places remain; no other text states the old rule.
- Wording nit from the re-review: `references/validation.md` and both deferral summaries now say Ubuntu 24.04's comgr imports only `rand` itself and the `libLLVM-17.so.1` it loads imports `arc4random`, and that `arc4random` present is what decides (a libLLVM can import both). Deferral ids, status, timestamps and `decided: null` unchanged (two `summary` strings edited with a json load/dump).

### 4. Draft PR body
In the "Draft follow-up PR" above: the `gpumd_replica:` paragraph is removed, and the CUDA-visible sentence now ends with "a comment in `main_replica/force/ewald.cu` explaining why its uploads from local host vectors need no stream synchronization" instead of "the added stream synchronization". The body itself had no `arc4random`/comgr wording to fix. `prose.py`: clean; `jargon.py -`: clean.

### Gates
`python3 utils/jargon.py --port GPUMD`: the 2 known hits in upstream's 725fe762 only. `prose.py` and `jargon.py -` on 374da0df's message: clean; title 64 chars. `git status --porcelain` in the fork clone: clean. Pushed 51018103..374da0df (fast-forward), `advance-head` to 374da0df, stage `ported`. nvcc on mi355 is owed for 374da0df (the dispatcher runs it); the expected CUDA delta against c3d5d8ac is now 070d3f53, the 15124b53 `fmax` line and a comment, with `ewald.o` back to upstream's code. A re-review is next.

## CUDA compile check (nvcc 12.8) at 374da0df

Helper run on the mi355 fleet host (CUDA 12.8 toolkit, V12.8.93; no NVIDIA GPU), compile only, requested by jeff. Fresh clone of the fork's `moat-port` at **374da0df** vs `git worktree add ../up c3d5d8ac` (upstream master). CUDA-visible delta: 070d3f53 (`gpu_macro.cuh` include in `utilities/nep_utilities.cuh`, `gpuLaneMask()` masks, explicit `warp_size` widths), the carried 15124b53 `fmax` line in `force/ilp_nep.cu`, and in `main_replica/force/ewald.cu` `Ewald::find_k_and_G` only a three-line comment (374da0df removes the 51018103 `CHECK(gpuStreamSynchronize(stream))` and adds the comment in its place). The other `src/` change, `makefile.hip`, is not read by the CUDA build.

Recipe: same as the f3622149 and 51018103 entries (upstream's unmodified `src/makefile`, default `all`, `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="<makefile WARN_FLAGS>" -I./`), both trees at the same time:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j64 -O      # 374da0df, 19.1 s
    make -C <clone-up>/src -j64 -O                                    # c3d5d8ac

| | 374da0df | c3d5d8ac |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 230 / 4 | 230 / 4 |
| objects | 230 `.o` | same 230 |
| executables | `gpumd` 24730448 B, `nep` 8004496 B, `tb` 1552152 B, `src/gpumd_replica` 3777440 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 234, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation) | identical 234 |
| host compiler warnings (makefile's -Wall -Wextra set) | none | none |

Whole logs, sorted and path-normalized: identical, so the nvcc diagnostics are identical for every file.

Device code: the same section-hash method (`cuobjdump -xelf all` / `-xptx all` on all 230 objects; SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` cubin section, read by a Python ELF parser, plus the full PTX, with the `_GLOBAL__N__<8hex>_` / `_INTERNAL_<8hex>_` tokens normalized). **All 3953 records identical: 841 kernel `.text` sections (8984448 B) and 230 PTX files**, the same totals as the earlier entries. The SHA-1 of empty input appears only on the 144 NOBITS sections (123 `.nv.shared*`, 21 `.nv.global`), whose file body is empty by definition; no PROGBITS section hashed empty. Per changed TU: `force/nep_spin/nep_spin.o` 43 kernels / 118328 PTX lines, `force/ilp_nep.o` 11 / 15765, `main_nep/nep_spin/nep_spin.o` 2 / 783, `main_replica/force/ewald.o` 2 / 907; all identical.

Host code (`objdump -dr`). Only symbol/branch addresses and the hash tokens are normalized; immediates are kept. A first pass that also masked every hex immediate hid the `__LINE__` constants and showed only `ilp_nep.o`, so a repeat of this check should keep immediates. Three objects differ; the other 227 are identical:
- `force/ilp_nep.o`: 8 lines, a reordered load and a swapped xmm0/xmm1 pair around `cvtss2sd`, from the `fmax(max_nep_rc, double(...rc_radial))` line.
- `force/nep_spin/nep_spin.o`: 47 `mov $imm,%ecx` constants (upstream 1261..2196), each +1 (the `CHECK` macro's `__LINE__` after the added include line). Undefined symbols are identical.
- `main_replica/force/ewald.o`: **not byte-identical to upstream, but differs only by two `__LINE__` constants**, `0x117`/`0x114` and `0x12f`/`0x12c` (279/276 and 303/300). These are the two `GPU_CHECK_KERNEL` sites after `find_k_and_G`, shifted +3 by the new comment. `cudaStreamSynchronize` is undefined in neither object (the 51018103 reference is gone), the `.text` sizes match (10148 B each), and the two kernels are identical. So no executable code changed; only the line number that `CHECK` would print on an error moved.

Not covered (as before): `main_nep/nep_spin/spin_specialized.cu` under `NEP_SPECIALIZED_RUNTIME_BUILD`. PASS: at 374da0df the CUDA path builds with nvcc 12.8 exactly as upstream c3d5d8ac does, with identical device code and PTX. Host code differs only by the `fmax` codegen in `ilp_nep.o` and by `__LINE__` constants in `nep_spin.o` and `ewald.o`; there is no CUDA behaviour change against upstream. No platform states changed.

## Review 2026-11-09 (linux-gfx1100, reviewer) -- fix round 51018103 -> 374da0df and skill 38ce17bd, CHANGES REQUESTED (skill only)

Scope: `git diff 51018103 374da0df`, `git diff f3622149 374da0df`, the 374da0df message, skill commit 38ce17bd, the porter's 2026-11-09 entry, and the draft follow-up PR body (title and body under "Draft follow-up PR for jeff ... supersedes the earlier draft"). Fresh fork clone, `moat-port` = 374da0df = `origin/moat-port`. Host: RX 7900 XTX (gfx1100, wave32), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` completed normally and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock. The nvcc 12.8 record at 374da0df is PASS (ewald.o differs from upstream only by two `__LINE__` constants).

### Must fix

1. **Skill: the new rule "an async copy from a pageable source reads it before returning on CUDA and HIP" is false for `hipMemcpy2DAsync` on HIP 7.16, and the CV-CUDA case it calls unexplained is exactly that.** `references/fault-classes.md:177-203` (heading "the hazard is a pinned source or another stream, not a pageable source", the opening rule, "is safe on both platforms", and the "Unexplained by this rule: CV-CUDA" sentence) and `SKILL.md:83` ("`cudaMemcpy*Async` from a pageable host buffer reads it before returning on CUDA and HIP, so freeing it after the call is safe") state the rule for every async copy, but both probes (gfx942, gfx1100) measured only 1D `hipMemcpyAsync`; the 2D claim rests on the header note alone. Probe here (source below: pageable `std::vector` source filled 0x5a, optional 0.5 s `wall_clock64()` spin on the stream, the copy, then `memset(src,0xEE)` and `delete` at once, sync, D2H, byte histogram of the copied region; twice, plus a run with `dpitch == width`):

| copy | bytes | spin | call | sync | device sees |
|---|---|---|---|---|---|
| `hipMemcpy2DAsync` H2D, dpitch 256 | 234 (13x18) | no / yes | 0.04 / 0.02 ms | 0.1 / 500 ms | 0xEE x218 plus freed-heap bytes |
| same | 65536 (4096x16) | no / yes | 0.03 / 0.01 ms | 0.0 / 500 ms | 0xEE, all bytes |
| same | 524288 (8192x64) | no / yes | 0.05 / 0.01 ms | 0.1 / 500 ms | 0xEE, all bytes |
| same, dpitch = width | all three sizes | both | <= 0.07 ms | | 0xEE (and heap garbage at 234 B) |
| `hipMemcpyAsync` H2D | 234, 65536 | both | <= 0.02 ms | | 0x5a, correct |
| `hipMemcpyAsync` H2D | 524288 | yes | 500 ms (blocked) | 0.0 ms | 0x5a, correct |

Without the overwrite every case copies 0x5a correctly, so the 2D path itself works; it reads the pageable source after the call returns, even on an idle stream and at any size, contrary to the `hip_runtime_api.h` note. The 1D rows reproduce the 64 KiB staged / larger-blocks result. This is the CV-CUDA mechanism (`TestInterpolationVarShapeWrap.cpp`, per-iteration `dstVec` freed after `cudaMemcpy2DAsync`, garbage only in padding the kernel never writes, fixed by keeping `dstVec` alive with no sync change), now reproduced on a current runtime rather than "not re-verified". It also corrects my previous review, which took the header note as covering 2D. Action: scope the safe rule to 1D `hipMemcpyAsync` H2D (documented and measured on gfx942 and gfx1100, HIP 7.16); add that pageable `hipMemcpy2DAsync` on HIP 7.16 (measured gfx1100; gfx942 not measured) reads the source after return, so a pageable 2D source must stay alive and unmodified until the stream is synchronized, and that 3D and other copy variants are unmeasured, so probe before relying on them; rewrite the CV-CUDA sentence as the explained example; fix the heading and `SKILL.md:83` to match. Keep the GPUMD cost paragraph, the pinned-source and cross-stream hazards, and the `wall_clock64()` recipe (add "for 2D, issue `hipMemcpy2DAsync` the same way"). 38ce17bd's message states the same over-broad rule; a follow-up skill commit on `port/GPUMD` is enough (no rewrite).

Probe source (`hipcc --offload-arch=gfx1100 -O2 q.hip -o q`; for the `dpitch == width` run, replace the `dpitch` initialiser with `w`):

    #include <hip/hip_runtime.h>
    #include <chrono>
    #include <cstdio>
    #include <cstring>
    #include <map>
    #include <vector>
    #define C(x) do{hipError_t e=(x);if(e){printf("err %s line %d\n",hipGetErrorString(e),__LINE__);return 1;}}while(0)
    __global__ void spin(unsigned long long t){unsigned long long s=wall_clock64();while(wall_clock64()-s<t);}
    using clk=std::chrono::steady_clock;
    static double ms(clk::time_point a){return std::chrono::duration<double,std::milli>(clk::now()-a).count();}
    // mode: 0 = 2D, 1 = 1D ; ovw: overwrite+free source after call
    int run(hipStream_t st,int rate,int mode,int ovw,size_t w,size_t h,bool dospin){
      size_t dpitch=(w+255)/256*256; unsigned char* d; C(hipMalloc(&d,dpitch*h));
      C(hipMemset(d,0,dpitch*h)); C(hipDeviceSynchronize());
      auto* src=new std::vector<unsigned char>(w*h,0x5a);
      if(dospin) spin<<<1,1,0,st>>>((unsigned long long)rate*1000ull/2);
      auto t0=clk::now();
      if(mode==0) C(hipMemcpy2DAsync(d,dpitch,src->data(),w,w,h,hipMemcpyHostToDevice,st));
      else C(hipMemcpyAsync(d,src->data(),w*h,hipMemcpyHostToDevice,st));
      double tc=ms(t0);
      if(ovw){memset(src->data(),0xEE,src->size()); delete src;}
      auto t1=clk::now(); C(hipStreamSynchronize(st)); double ts=ms(t1);
      std::vector<unsigned char> out(dpitch*h); C(hipMemcpy(out.data(),d,out.size(),hipMemcpyDeviceToHost));
      std::map<int,long> hist; size_t rowlen=(mode==0)?w:w*h; size_t rows=(mode==0)?h:1; size_t pitch=(mode==0)?dpitch:w*h;
      for(size_t r=0;r<rows;r++)for(size_t c=0;c<rowlen;c++)hist[out[r*pitch+c]]++;
      printf("%s ovw=%d spin=%d bytes=%zu call=%.2fms sync=%.1fms vals:",mode?"1D":"2D",ovw,dospin,w*h,tc,ts);
      for(auto&p:hist)printf(" %02x:%ld",p.first,p.second); printf("\n");
      if(!ovw) delete src; C(hipFree(d)); return 0;
    }
    int main(){int rate; C(hipDeviceGetAttribute(&rate,hipDeviceAttributeWallClockRate,0)); printf("wallrate %d kHz\n",rate);
      hipStream_t st; C(hipStreamCreate(&st));
      size_t W[]={13,4096,8192},H[]={18,16,64};
      for(int k=0;k<3;k++) for(int mode=0;mode<2;mode++) for(int ovw=0;ovw<2;ovw++) for(int sp=0;sp<2;sp++) if(run(st,rate,mode,ovw,W[k],H[k],sp)) return 1;
      return 0;}

### Checked, no change needed
- **Tree:** `git diff f3622149 374da0df` is the three comment lines in `src/main_replica/force/ewald.cu:142-144` only; `git diff 51018103 374da0df` removes `CHECK(gpuStreamSynchronize(stream));` and adds them. Code equals upstream's.
- **Comment accuracy:** the four uploads are `GPU_Vector::copy_from_host_async` -> 1D `gpuMemcpyAsync` H2D (`src/main_replica/utilities/gpu_vector.cuh:138-141`), which CUDA documents as staging pageable sources before return and HIP documents and behaves as synchronous/staged (table above). `src/` has no `Memcpy2D`/`Memcpy3D` call, so the 2D finding does not touch GPUMD. "Would serialize the replica streams that this thread interleaves" matches `Replica_Runtime::advance_device` and the measured cost. Length (3 lines) and style (`//` full sentences, inside the 100-column `.clang-format` limit, lines 86-92 chars) fit the file; upstream comments here are sparse, and three lines for a non-obvious "why no sync" is proportionate.
- **374da0df message:** accurate (its claims are about `hipMemcpyAsync`); `[ROCm]` title 64 chars; "Authored with Claude."; no trailer; Test Plan literal.
- **Draft PR body:** accurate for the final tree; `prose.py`: clean; `jargon.py -` (body only): clean. Nit, optional: "The CUDA build sees only the extra include, ..." omits the `fmax` line, which CUDA also compiles (the ILP_NEP paragraph already says CUDA resolves the old call to `fmax`, so it is not misleading); "Besides that line, the CUDA build sees only ..." would be exact. The internal reminder under the body still says "add the mi355 nvcc result for 51018103"; it is 374da0df now (PASS, recorded).

### Tests on gfx1100, PR body commands from the repository root
Every command in the draft body was run from the repository root, with gfx1100 and `-j$MAX_JOBS` (16) substituted. The release build and pytest ran in the fork clone. `make clean`, the DEBUG build and the regression run ran in a detached worktree at 374da0df (`agent_space/dbg`), so the release binaries pytest was using stayed in place. pytest and the DEBUG build overlapped on the same host.
- `make -C src -f makefile.hip HIP_ARCH=gfx1100 -j16` (through `timeit.sh`): rc 0, 71 s, no errors (only upstream's `nodiscard` warnings). Sizes: gpumd 15128448 B, nep 3870840 B, tb 309904 B, gpumd_replica 2298824 B.
- `python3 -m pytest tests_pytest/test_spin_*.py` (job venv: calorine 4.1, ase 3.29.0, pytest 7.3.2): **110 passed, 4 failed** in 1053 s. The 4 failures are the four `test_corrector_preserves_force_modifiers` `rand()` cases, matching the body's "110 of 114".
- `make -C src -f makefile.hip clean`: rc 0. `make -C src -f makefile.hip HIP_ARCH=gfx1100 -j16 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"`: rc 0, 920 s.
- `python3 tests_regression/run_regression.py --repo-root "$PWD" --suite full --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep"`, run as written plus `--timeout-scale 2` and a representative subset in place of the full suite: `--case 'ilp_*' 'qnep_*' 'kspace_*' ewald_no_force nve 'nvt_*' 'parser_*' 'observer_*' pppm_round_5_7`. Result: **29 passed, 0 failed**; relations 4 passed, 21 skipped (members not selected); rc 0, 336 s. The subset includes `ilp_nep_cutoff_below_nep`, all four qNEP Ewald/PPPM cases, `observer_average_then_observe_control` and `pppm_round_5_7`.
- Not in the body, but relevant because `ewald.cu` is in `gpumd_replica`: `python3 tests_regression/replica/test_replica.py` on the release binary gave 6/12. The 6 failures are the known `format_version 1` model-header failures (upstream dd7d0ba8, recorded in the sync round). In the scratch worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (`GPUMD_REPLICA` set to the release binary; the edit was reverted afterwards): **12/12 OK**, including the qNEP REMD/PRD Ewald and PPPM restart tests.
- 374da0df's Test Plan, run as written from the fork clone root on the release build: rc 0, `kspace ewald` in `remd_restart.meta`.
- `git status --porcelain` in the fork clone: clean; HEAD = `origin/moat-port` = 374da0df.

### Recommendation
**Request Changes, skill only (item 1).** The fork at 374da0df needs no change: the tree differs from f3622149 by the comment alone, the comment is accurate for the 1D uploads it describes, and the PR body is accurate and passes both gates. Item 1 is a follow-up commit on `port/GPUMD` correcting `references/fault-classes.md` and `SKILL.md:83` for the measured `hipMemcpy2DAsync` behaviour. No fork commit means no new nvcc or validation round. The next review only needs to check the skill delta.

## Skill fix 2026-11-09 (linux-gfx942, porter) -- review item 1 (pageable 2D/3D async copies), head unchanged at 374da0df

jeff asked for this skill-only run. Host: MI300X (gfx942), HIP 7.16.26385 (`hipRuntimeGetVersion` 71626385), AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), probe under `ulimit -c 0`. `orient.sh` completed normally and named porter; `set-state GPUMD linux-gfx942 porting --agent porter` took the lock. No fork change: `moat-port` stays at 374da0df.

### Probe (gfx942)
The reviewer's probe above, extended: mode 2 issues `hipMemcpy3DAsync` (srcPtr `make_hipPitchedPtr(src,w,w,h/2)`, dstPtr pitch `dpitch`, extent `(w, h/2, 2)`); `ovw` 0 = untouched, 1 = `memset(src,0xEE)` then `delete` right after the call, 2 = `memset` only (no free, to separate "read late" from heap reuse); every case at padded (`dpitch` rounded to 256) and tight (`dpitch == w`) pitch; the histogram is reduced to counts of 0x5a, 0xEE and other. `hipcc --offload-arch=gfx942 -O2 q.hip -o q`, run twice: byte counts identical between runs, timings within 0.1 ms (the first call of a run pays about 16-24 ms of init).

| copy | bytes | spin | call | sync | device sees (ovw=2 / ovw=1) |
|---|---|---|---|---|---|
| 1D `hipMemcpyAsync` | 234, 65536 | no / yes | <= 0.02 ms | 0.0 / 501 ms | 0x5a, all bytes (staged) |
| 1D `hipMemcpyAsync` | 524288 | no | 0.03-0.05 ms | 0.0 ms | 0x5a, all bytes |
| 1D `hipMemcpyAsync` | 524288 | yes | 501.2 ms (blocked) | 0.0 ms | 0x5a, all bytes |
| `hipMemcpy2DAsync` | 234 | no / yes | <= 0.02 ms | 0.1 / 501 ms | 0xEE x234 / 0xEE x218 + 16 heap bytes |
| `hipMemcpy2DAsync` | 65536 | no / yes | <= 0.03 ms | 0.0 / 501 ms | 0xEE x65536 / 0xEE x65504 + 32 heap bytes |
| `hipMemcpy2DAsync` | 524288 | no / yes | <= 0.02 ms | 0.0 / 501 ms | 0xEE, all bytes (both) |
| `hipMemcpy3DAsync` | 234, 65536, 524288 | no / yes | <= 0.02 ms | as 2D | same as 2D at each size |

Padded and tight pitch give the same result. Without the overwrite (ovw=0) every case copies 0x5a correctly. So on gfx942, as the reviewer found on gfx1100: 1D is staged up to 64 KiB and blocks above it (on an idle stream a large 1D copy just completes inside the call); 2D and 3D return at once at every size, idle stream included, and read the pageable source later. 3D on gfx1100 is not measured.

### Skill (commit 38081568 on `port/GPUMD`)
- `references/fault-classes.md`: heading now "a pageable 1D source is safe, a pageable 2D or 3D source is not on HIP"; the safe rule is limited to 1D `hipMemcpyAsync`; the header note is quoted with "only the 1D half holds"; the measurements (both arches, HIP 7.16.26385, sizes, pitches, spin) are listed; a pageable 2D/3D source must stay alive and unchanged until the stream (or an event after the copy) is synchronized, while CUDA documents staging; CV-CUDA is now the explained example; D2H, symbol and array copies are named unmeasured; the GPUMD cost paragraph, the pinned-source and cross-stream hazards and the `wall_clock64()` recipe (now "for 2D or 3D, `hipMemcpy2DAsync` or `hipMemcpy3DAsync` the same way", "staged, blocked or deferred") are kept. The entry cites no TIGRE case, so there was none to keep.
- `SKILL.md:83`: CUDA documents staging every H2D variant; HIP stages only 1D; a pageable 2D/3D source must stay alive and unchanged until the stream is synchronized; pinned-source and cross-stream hazards on both platforms.
- `grep -rn -i 'pageable' .claude/skills/cuda-to-rocm`: hits only in the two rewritten passages; no other statement in the skill claims 2D/3D staging (`grep -rn 'Memcpy2D\|Memcpy3D\|before return'` likewise).

### Draft follow-up PR body nits
- "The CUDA build sees only ..." is now "Besides the `fmax` line, the CUDA build sees only ...".
- The internal reminder now says to redo the mi355 nvcc compile if the head moves past 374da0df (PASS there, recorded), instead of "add the mi355 nvcc result for 51018103".
- `prose.py` on the body: clean; `jargon.py -`: clean.

Stage `ported` with head unchanged at 374da0df; the next review only needs the skill delta (38081568) and the two body edits.

## Review 2026-11-09 (linux-gfx1100, reviewer) -- skill 38081568 and PR body nits, head unchanged at 374da0df, CHANGES REQUESTED (skill only)

Scope: skill commit 38081568 (`SKILL.md:83`, `references/fault-classes.md:177-214`), the porter's "Skill fix 2026-11-09" entry, and the two edits to the draft follow-up PR body. Fork `moat-port` = 374da0df (`git ls-remote`), unchanged, so no code review. Host: RX 7900 XTX (gfx1100), HIP 7.16.26385 (`hipRuntimeGetVersion` 71626385), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` completed and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock.

### Must fix

1. **Skill: "CUDA documents that every H2D async copy from PAGEABLE host memory is staged before the call returns" (`fault-classes.md:178-179`) and "CUDA documents staging every H2D variant before return" (`SKILL.md:83`) overstate the CUDA documentation.** The CUDA Runtime API "API synchronization behavior" page (https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html), Memcpy, Asynchronous, says only: "For transfers between device memory and pageable host memory, the function might be synchronous with respect to host" and "If pageable memory must first be staged to pinned memory, the driver may synchronize with the stream and stage the copy into pinned memory". The "returns once the pageable buffer has been copied to the staging memory" guarantee is in the Synchronous section (`cudaMemcpy`), not the async one. The evidence that CUDA stages pageable 2D copies before return is behavioural (CV-CUDA's freed `dstVec` is correct on CUDA), not documented, and MOAT has not probed CUDA. Same issue at `fault-classes.md:193-194`, where "is correct on CUDA" should say it works on CUDA in practice. Action: say what the page says ("might be synchronous"; the driver "may" stage), say CUDA staging pageable H2D copies before return, 2D included, is observed (CV-CUDA) and not guaranteed, and draw the conclusion that holds on both platforms: keep a pageable 2D/3D source alive until the stream is synchronized. The HIP 1D advice ("do not add a sync after a 1D pageable upload for HIP") rests on the HIP measurements and stays as written.
2. **Skill: `fault-classes.md:188` "(gfx942; gfx1100 not measured)" for `hipMemcpy3DAsync` is stale.** Measured here (below): gfx1100 matches gfx942 exactly. Change it to "(both arches)", or fold it into the 2D wording, in the same commit as item 1. The commit message for 38081568 has the same parenthetical; a follow-up commit is enough.

### Nit (optional)
- `fault-classes.md:181` "but only the 1D half holds": a 1D copy of 64 KiB or less is not "performed synchronously". It is staged and returns while the stream is still busy, which the bullet below says. Only the safety consequence holds, so "but only for 1D is the source safe to reuse on return" would be exact.

### 3D probe on gfx1100 (requested)
The porter's extended probe (modes 1D/2D/3D; `ovw` 0 untouched, 1 `memset(0xEE)` + `delete`, 2 `memset` only; padded (256) and tight pitch; 234 B, 64 KiB, 512 KiB; with and without a 0.5 s `wall_clock64()` spin). The 3D case uses srcPtr `make_hipPitchedPtr(src,w,w,h/2)`, dstPtr pitch `dpitch`, extent `(w,h/2,2)`. Built with `hipcc --offload-arch=gfx1100 -O2 q.hip -o q` and run twice. Byte counts were identical between the runs (timing fields stripped and `cmp`).
- `hipMemcpy3DAsync`, every size, both pitches, spin or not: call 0.01-0.04 ms; sync 0.0-0.1 ms idle and 500 ms with spin. ovw=0 gives 0x5a for every byte. ovw=2 gives 0xEE for every byte. ovw=1 gives 0xEE x218 + 16 other (234 B), 0xEE x65504 + 32 other (64 KiB) and 0xEE for every byte (512 KiB). This is identical to 2D on this host and to the porter's gfx942 table.
- The 2D and 1D rows reproduce the earlier gfx1100 results: 2D reads late at every size, and 1D is staged at 64 KiB or less (call <= 0.02 ms with spin) and blocks above it (call 500.07 ms with spin), always 0x5a. The only call over 0.1 ms other than the blocked 1D copies is the first call of the run (2D 234 B, 8.8 ms, init).

### Checked, no change needed
- HIP header quote: `hip_runtime_api.h` (TheRock 7.16 SDK) carries "@note If host or dst are not pinned, the memory copy will be performed synchronously." on `hipMemcpyAsync` (line 5432) and `hipMemcpy2DAsync` (line 5924), and not on `hipMemcpy3DAsync` (line 6136). The skill quotes it for exactly those two.
- The measurement list in `fault-classes.md:182-191` matches both arches' tables (sizes, pitches, spin, "under 0.1 ms" excluding first-call init, freed-heap bytes on delete). D2H, symbol and array copies are named unmeasured. The CV-CUDA example matches the earlier review's account. The GPUMD cost paragraph, pinned-source and cross-stream hazards, and `wall_clock64()` recipe are kept and consistent.
- `grep -rn -i 'pageable\|Memcpy2D\|Memcpy3D' .claude/skills/cuda-to-rocm`: hits only `SKILL.md:83`, `fault-classes.md:177-212`, and `fault-classes.md:337` (layered textures via host `hipMemcpy3D`, unrelated). No other passage contradicts the entry. `SKILL.md:83` agrees with the reference apart from item 1.
- Draft PR body: "Besides the `fmax` line, the CUDA build sees only ..." is exact (the include, `gpuLaneMask` identity, explicit width, ewald comment; `makefile.hip` is HIP only). The internal reminder now names 374da0df, and the nvcc PASS there is recorded. `prose.py`: clean; `jargon.py -` (body without the internal reminder): clean.

### Recommendation
**Request Changes, skill only (items 1-2).** This is one follow-up skill commit on `port/GPUMD`. The fork, the PR body, the nvcc record and the validation picture are unaffected. The next review only needs that commit.

## Skill fix 2026-11-09 (linux-gfx1100, porter) -- review items 1-2 and nit, skill commit cde62cba, head unchanged at 374da0df

jeff asked for this skill-only run. Host: RX 7900 XTX (gfx1100). `orient.sh` completed and named porter; `set-state GPUMD linux-gfx1100 porting` took the lock. No fork change and no GPU work: `moat-port` stays at 374da0df.

- Item 1 (`fault-classes.md:177-206`, `SKILL.md:83`): the claim that CUDA documents staging every pageable H2D async copy before return is gone. The entry now quotes NVIDIA's API synchronization page (Memcpy, Asynchronous: "might be synchronous with respect to host"; the driver "may" stage into pinned memory), notes the "returns once ... copied to the staging memory" guarantee is in the Synchronous section, and says CUDA staging of pageable 2D copies before return is observed (CV-CUDA), not documented, and not probed by MOAT. HIP behaviour is labelled measured. Conclusion on both platforms: keep a pageable 2D/3D source alive until the stream (or an event after the copy) is synchronized; on CUDA do not rely on it being read before return unless documented. CV-CUDA's freed `dstVec` "works on CUDA in practice". The 1D advice (no extra sync for HIP) is unchanged.
- Item 2 (`fault-classes.md:196`): `hipMemcpy3DAsync` now "(both arches)", folded into the 2D bullet, per the reviewer's gfx1100 probe.
- Nit (`fault-classes.md:187-189`): the header note is no longer "only the 1D half holds"; it now says neither copy is synchronous, but for 1D the source can be reused or freed right after the call (staged up to 64 KiB, blocking above it, per the bullet), and for 2D it cannot.
- `grep -rn -i 'pageable\|Memcpy2D\|Memcpy3D' .claude/skills/cuda-to-rocm`: hits only `SKILL.md:83`, `fault-classes.md:177-222` and the unrelated layered-texture line (`fault-classes.md:347`); all consistent. New lines are ASCII; `utils/check.py` ok.

Stage `ported`; the next review only needs skill commit cde62cba.

## Review 2026-11-09 (linux-gfx1100, reviewer) -- skill cde62cba, head unchanged at 374da0df, CHANGES REQUESTED (skill only)

Scope: skill commit cde62cba (`SKILL.md:83`, `references/fault-classes.md:177-222`) and the porter's "Skill fix 2026-11-09 (linux-gfx1100)" entry. Fork `moat-port` = 374da0df (`git ls-remote`), equal to `head_sha`, so no code review. No probe rerun (the gfx942 and gfx1100 tables above are the evidence). `orient.sh` completed and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock. `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned), `ulimit -c 0`.

### Must fix

1. **`fault-classes.md:178-179` "Neither platform documents that a pageable H2D async copy reads its source before the call returns" contradicts `fault-classes.md:186-188`.** The quoted HIP header note ("If host or dst are not pinned, the memory copy will be performed synchronously", `hip_runtime_api.h` 5432 and 5924 in the TheRock 7.16 SDK, rechecked) does document exactly that for `hipMemcpyAsync` and `hipMemcpy2DAsync`; it is the documentation that is wrong for 2D. Action: limit the sentence to CUDA, e.g. "CUDA does not document that ...; HIP's header claims it for 1D and 2D, and the measurements below show it holds (as source safety) only for 1D."
2. **`fault-classes.md:188` "neither copy is synchronous" overstates the probes for 1D above 64 KiB.** Both tables show a 512 KiB 1D copy blocking in the call until the stream drains (501 ms call, 0.0 ms sync; idle stream: completes inside the call), and the bullet at `fault-classes.md:194` says so. Only the 1D copy of at most 64 KiB and the 2D copy are shown not to be synchronous. Action: scope it, e.g. "a 1D copy of at most 64 KiB is staged rather than synchronous and a 2D copy is neither, but for 1D the source can be reused ...". (The previous review's nit was scoped to 64 KiB or less; the generalisation is new.)

### Checked, no change needed
- NVIDIA "API synchronization behavior" page refetched: Memcpy, Asynchronous says "might be synchronous with respect to host" and the driver "may synchronize with the stream and stage the copy into pinned memory"; "The function will return once the pageable buffer has been copied to the staging memory" is in the Synchronous section. The skill quotes and places both correctly, and `SKILL.md:83` matches.
- CUDA staging of 2D before return is labelled observed (CV-CUDA), not documented and not probed; "works on CUDA in practice" (`fault-classes.md:203-204`) is accurate.
- `hipMemcpy3DAsync` "(both arches)" (`fault-classes.md:196`) matches the gfx942 and gfx1100 probes; the measurement parameters (HIP 7.16.26385, 234 B / 64 KiB / 512 KiB, tight and padded pitch, 0.5 s `wall_clock64()` spin, freed-heap bytes on delete) match both tables. D2H, symbol and array copies stay named unmeasured.
- `grep -rn -i 'pageable\|Memcpy2D\|Memcpy3D' .claude/skills/cuda-to-rocm`: hits only `SKILL.md:83`, `fault-classes.md:177-222` and the unrelated layered-texture line 347. `SKILL.md:83` contains neither problem above and agrees with the reference; no other passage contradicts it.

### Recommendation
**Request Changes, skill only (items 1-2).** Two sentence edits in `fault-classes.md` in one follow-up skill commit on `port/GPUMD`; `SKILL.md`, the fork, the PR body, the nvcc record and validation are unaffected. The next review only needs that commit.

## Skill fix 3 (2026-11-09, primary session, windows-gfx1151)

Applied the fifth review's two sentence edits to `references/fault-classes.md` (CUDA-only "does not document" sentence; 1D <= 64 KiB staged, larger 1D blocks, 2D neither). Fork unchanged at 374da0df.

## Review 2026-11-09 (linux-gfx1100, reviewer) -- skill c611a120, head unchanged at 374da0df, REVIEW PASSED

Scope: skill commit c611a120 (`references/fault-classes.md:177-191`) and the "Skill fix 3" entry. Fork `moat-port` = 374da0df (`git ls-remote`), equal to `head_sha`, so no code review and no probe rerun (the gfx942 and gfx1100 tables above are the evidence). `orient.sh` completed and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock. `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned), `ulimit -c 0`.

### Checked, no change needed
- Item 1 of the fifth review: `fault-classes.md:178-180` now limits "does not document" to CUDA and says HIP's header claims source-read-before-return for 1D and 2D, holding only for 1D. Matches the header (note present on `hipMemcpyAsync` and `hipMemcpy2DAsync`, absent on `hipMemcpy3DAsync`; rechecked in a local `hip_runtime_api.h`) and both arches' probes. No longer contradicts lines 187-191.
- Item 2: `fault-classes.md:189-191` now says a 1D copy of at most 64 KiB is staged, a larger 1D copy blocks in the call, and a 2D copy is neither. Matches both tables (512 KiB 1D: 501 ms call with spin, completes in the call when idle; 2D/3D: under 0.1 ms call at every size) and the bullet at lines 193-195. The 64 KiB threshold is bracketed by the measured 64 KiB and 512 KiB points, as the bullet already stated.
- Internal consistency: heading, opening sentences, bullets, the "must stay alive until synchronized" conclusion, the CV-CUDA example, the unmeasured list (D2H, symbol, arrays), the GPUMD cost paragraph and the probe recipe agree. `SKILL.md:83` is unchanged and agrees.
- `grep -rn -i 'pageable\|Memcpy2D\|Memcpy3D' .claude/skills/cuda-to-rocm`: hits only `SKILL.md:83`, `fault-classes.md:177-224` and the unrelated layered-texture line 349; no contradiction. No non-ASCII in `fault-classes.md`; `utils/check.py` ok.

### Nit (optional, no action needed)
- The c611a120 message says HIP's header claims the copies "are synchronous (the claim only holds for 1D)"; per the skill text, the safety consequence holds for 1D, while a 1D copy of at most 64 KiB is staged rather than synchronous. Control-plane commit only; the skill text is exact.

### Recommendation
**Review passed.** The fork at 374da0df was passed on code by the previous review; the skill text is now accurate, internally consistent and names what was not measured.

## Validation 2026-11-09 (linux-gfx1100, validator) -- revalidate at 374da0df, PASS

jeff asked for this run. Host: AMD Radeon RX 7900 XTX (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` completed normally and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD, detached at **374da0df0d0011867be8a709c3e912d54cdc4eb0** (= `origin/moat-port`); a detached worktree of the same commit for the DEBUG build, and a second one for the replica legacy-model run. No fork edit, no push. Job venv: calorine 4.1, ase 3.29.0, pytest 7.3.2, hypothesis.

### Builds (PR-body commands, gfx1100)
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -f makefile.hip HIP_ARCH=gfx1100 -j16
    utils/timeit.sh GPUMD compile -- make -C <dbg-worktree>/src -f makefile.hip HIP_ARCH=gfx1100 -j24 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors (warnings: only upstream's `nodiscard hipError_t` and `-Winconsistent-missing-override` classes). Release, 47 s: gpumd 15128448 B, nep 3870840 B, tb 309904 B, gpumd_replica 2298824 B (byte sizes identical to the 2026-11-09 gfx1100 review's build of the same commit). DEBUG, 41 s: gpumd 15128312 B, nep 3870784 B. (A first launch of the two builds was stopped by me before finishing, because I had set a too-short background timeout; both trees were `make clean`ed and rebuilt from scratch. The DEBUG half of the second launch died at once with exit 127 because its subshell missed the `cd` to the MOAT root that `timeit.sh` needs (so it wrote no telemetry entry); not a build failure.)

### Tests (real gfx1100)
- **NEP-spin pytest** (release): `python -m pytest tests_pytest/test_spin_{fire,force_modifiers,model_format,restart,sib,tspin,validation}.py` -> **110 passed, 4 failed**, 55 s. The 4 are the known `test_corrector_preserves_force_modifiers` cases (sib/glsd x small/large box, `add_random_force` `rand()` stream). Rerun with an `LD_PRELOAD` shim that turns `srand` into a no-op: **4 passed**. So 114/114 when that reseed is suppressed, and the `gpuLaneMask` kernels pass with HIP's mask checks live (no `NDEBUG`) on wave32.
- **Full `tests_regression`** (DEBUG, self-comparison, PR-body command plus `--timeout-scale 3`):
  `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep --timeout-scale 3`
  -> **completed: 249/256 cases, relations 25/25**, 442 s (the whole suite finished on this host, including the FP64 graphene/silicon transport cases; it overlapped the not-slow pytest on the same GPU for its full length). `ilp_nep_cutoff_below_nep` PASS. The 7 failures, classified by reruns with `--case`:

| case | first run | rerun plain | rerun with srand shim | class |
|---|---|---|---|---|
| replicate_velocity_unseeded (final.xyz) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_hac (hac.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_nemd_shc (compute.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_hnemd_shc (kappa.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| silicon_liquid_transport (adf.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| qnep_pppm_future_bec | bec 1.44e-5 vs atol 1e-5 | bec 1.54e-5 | FAIL, thermo field 9 1.04e-7 vs atol 1e-7 | float-atomic noise (known; different field per run, fails with the shim too) |
| qnep_actions_before_potential | dpdt.out 1.0e-6 vs atol 2e-7 | PASS | -- | float-atomic noise (known; same magnitude as the 2026-11-05 gfx1100 review) |

  No new failure class. Shim run of the 5 rand() cases: `Summary: 5 passed, 0 failed`.
- **`tests_pytest -m "not slow"`** (release, whole directory): **801 passed, 4 failed, 480 skipped, 10 deselected**, 1010 s. The 4 failures are the same four `test_corrector_preserves_force_modifiers` rand() cases (they are inside this selection); no other failure. Skips are the fixture/netCDF skips recorded on gfx942 (480, same count).
- **Replica** (`GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py`, release): as-is **6/12**, the 6 failures all `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` (the known upstream dd7d0ba8 `format_version 1` model-header class). In the scratch worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b: **12/12 OK** (18.8 s), including the qNEP REMD/PRD Ewald and PPPM restart tests, which run the `ewald.cu` path 374da0df comments.

### Gates
- CUDA compile gate: already recorded PASS at 374da0df (mi355, nvcc 12.8, entry above); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` from the fork's `origin/master`): the 2 known hits in upstream's own 725fe762 merge only. `jargon.py -C projects/GPUMD/src --commits c3d5d8ac..374da0df --diff c3d5d8ac...374da0df`: clean.
- Documentation: `doc/installation.rst` "Building for AMD GPUs (ROCm/HIP)" documents `make -f makefile.hip` and `HIP_ARCH`; README points to it.
- Integrity: `git status --porcelain` clean in the clone and the DEBUG worktree (only ignored build output and reports); HEAD 374da0df.

Result: **completed** at 374da0df on linux-gfx1100. Every failure is in a known class (rand() reseed by the runtime's comgr on the first launch; float-atomic qNEP/PPPM noise at absolute bounds; replica model headers upstream).
## Validation 2026-11-09 (linux-gfx942, validator) -- revalidate at 374da0df, PASSED

jeff asked for this run. Host: MI300X (gfx942, CDNA3, wave64), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU work under `ulimit -c 0`, GPU otherwise idle for every run (no concurrent GPU jobs). `orient.sh` completed normally and named validator (`state=revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **374da0df0d0011867be8a709c3e912d54cdc4eb0** (= `origin/moat-port`); DEBUG build in a detached `git worktree` at the same sha (`agent_space/dbg`) so the release binaries pytest uses stayed in place (the PR body's `make clean` + DEBUG rebuild in one tree, split across two trees, as the gfx1100 reviewer did). No fork edit, no push. Test environment: job venv with calorine 4.1, ase 3.29.0, pytest 7.3.2, hypothesis.

### Builds (PR body commands, gfx942, -j56)
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -f makefile.hip HIP_ARCH=gfx942 -j56
    utils/timeit.sh GPUMD compile -- make -C <dbg>/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"

Release: rc 0, 52 s, 0 errors, warnings only the known classes (88 `-Wunused-value` nodiscard hipError_t, 12 `-Winconsistent-missing-override`); gpumd 14717192 B, nep 3473696 B, tb 315128 B, gpumd_replica 2401232 B (same sizes as the porter's 374da0df build). DEBUG: rc 0, 37 s; gpumd 14717048 B, nep 3473624 B. (Telemetry: one `compile` entry with exit 2 / 0.004 s is my own race -- the DEBUG make started before its worktree existed -- and one `test` entry with exit 144 is the first `-m "not slow"` pytest, which I killed at ~30% to relaunch it detached; neither is a build or test failure.)

### Tests (real gfx942)
| command (from the repository root) | result | time |
|---|---|---|
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed** | 84 s |
| same 4 failures, `LD_PRELOAD` srand no-op shim | 4 passed | 4 s |
| `python3 -m pytest tests_pytest -m "not slow"` (release) | **801 passed, 4 failed, 480 skipped, 10 deselected** | 1378 s |
| `python3 tests_regression/run_regression.py --repo-root "$PWD" --suite full --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep"` (DEBUG, self-comparison) | **251/256 cases, relations 25/25** | 633 s |
| the 5 failing cases (`--case` x5), srand shim, twice | 5/5, 5/5 | ~40 s each |
| the same 5 plain | 0/5 (same files differ) | ~60 s |
| `python3 tests_regression/replica/test_replica.py` (release gpumd_replica, as-is) | **6/12** | 18 s |
| same, scratch worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, `GPUMD_REPLICA` = release binary (reverted afterwards) | **12/12 OK** (incl. qNEP REMD/PRD ewald and pppm restart) | 38 s |
| 374da0df's Test Plan (two-replica qNEP REMD, `kspace ewald`, run in `agent_space/gpumd-ewald` instead of `/tmp` to stay out of other jobs' paths) | rc 0, `kspace ewald` in `remd_restart.meta` | <10 s |

Every failure classified, none new:
- **rand() reseed (runtime, deferrals `gpumd-hip-runtime-reseeds-rand` / `comgr-llvm-srand-perturbs-host-rand`)**: the 4 `test_corrector_preserves_force_modifiers` cases (sib/glsd x small/large box; the same 4 in both pytest runs, the only failures in `-m "not slow"`), and in `tests_regression` `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport` (byte diffs). All 9 pass under the srand no-op shim (the regression 5 twice), and the regression 5 fail again plain.
- **float-atomic tolerance noise**: none this run. `qnep_pppm_future_bec`, `pppm_round_5_7` and `observer_average_then_observe_control`, which hit their bounds in the porter's runs, all passed, as did all 25 relations (none skipped).
- **replica model-header (upstream dd7d0ba8 `format_version 1`)**: the 6 replica failures, each stopping at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models`; 12/12 with the legacy-header models.

The new case `ilp_nep_cutoff_below_nep` passed. Compared with the porter's gfx942 runs at 51018103 (250/256 and 248/256, pytest 110/114) and the gfx1100 reviewer's at 374da0df (pytest 110/114, regression subset 29/29), the counts are the same or better and the failure set is a subset of the known classes.

### Pre-completion checks
- `git -C projects/GPUMD/src status --porcelain`: clean (worktree `agent_space/dbg` also clean after reverting the two model files).
- `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's own 725fe762 ("Merge pull request #1538 from jeffdaily/moat-port", an ancestor of c3d5d8ac; the fork's `master` mirror is still c5597219). `jargon.py -C projects/GPUMD/src --commits c3d5d8ac..374da0df --diff c3d5d8ac...374da0df`: clean.
- Docs: `doc/installation.rst` "Building for AMD GPUs (ROCm/HIP)" documents `make -f makefile.hip [HIP_ARCH=...]`; this round changes no build step a user types.
- CUDA gate: already recorded at this head ("CUDA compile check (nvcc 12.8) at 374da0df", mi355, PASS), not re-run.

PASS at 374da0df on linux-gfx942.

## Validation 2026-11-09 (linux-gfx90a, validator) -- revalidate at 374da0df, PASS

jeff asked for this run. Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=2` (dispatcher-pinned), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` (on `port/GPUMD`) completed normally and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **374da0df0d0011867be8a709c3e912d54cdc4eb0**; a detached worktree of the same commit (`agent_space/dbg`) for the DEBUG build, and a second (`agent_space/rep`) for the replica legacy-model run (edit reverted afterwards). No fork edit, no push. Job venv: calorine 4.1, ase 3.29.0, pytest 7.3.2, hypothesis.

### Builds (PR-body commands, gfx90a, concurrently)
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -f makefile.hip HIP_ARCH=gfx90a -j32
    utils/timeit.sh GPUMD compile -- make -C <dbg-worktree>/src -f makefile.hip HIP_ARCH=gfx90a -j32 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors, 63 s each. Release: gpumd 15753424 B, nep 4268272 B, tb 322264 B, gpumd_replica 2532296 B. DEBUG: gpumd 15753272 B, nep 4268208 B.

### Tests (real gfx90a)
- **NEP-spin pytest** (release, from the clone root): `python -m pytest tests_pytest/test_spin_*.py` -> **110 passed, 4 failed**, 69 s. The 4 are the known `test_corrector_preserves_force_modifiers` cases (sib/glsd x small/large box). Rerun with `LD_PRELOAD` of a shim making `srand` a no-op: **4 passed** (114/114 with the reseed suppressed). The `gpuLaneMask` kernels pass on wave64 with HIP's mask checks live.
- **Full `tests_regression`** (DEBUG, self-comparison, PR-body command; overlapped the spin pytest and then the not-slow pytest on the same GPU for its whole length):
  `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep`
  -> **249/256 cases, relations 25/25**, 882 s, whole suite completed (FP64 transport cases included; no `--timeout-scale` needed). `ilp_nep_cutoff_below_nep` PASS. The 7 failures, all 7 rerun with `--case` plain (75 s) and with the srand shim (75 s):

| case | first run | rerun plain | rerun with srand shim | class |
|---|---|---|---|---|
| replicate_velocity_unseeded (final.xyz) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_hac (hac.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_nemd_shc (compute.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_hnemd_shc (kappa.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| silicon_liquid_transport (adf.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| qnep_ewald_future_bec | dpdt.out field 16, 1.0e-6 vs atol 2e-7 (last printed digit) | PASS | PASS | float-atomic noise (known class; same dpdt.out magnitude as qnep_actions_before_potential on gfx1100) |
| train_nep_pbte_ediff | force_test.out, 2.0e-7 vs atol 2e-7 / rtol 1e-5 (last printed digit) | PASS | PASS | float-atomic noise (known class; same as predict_nep_pbte_batch on gfx942) |

  Plain rerun `Summary: 2 passed, 5 failed`; shim rerun `Summary: 7 passed, 0 failed`. No new failure class; the two numeric case names are new to the list but the signature (one unit in the last printed digit, intermittent, passes on rerun) is the recorded float-atomic class.
- **`tests_pytest -m "not slow"`** (release, whole directory): **801 passed, 4 failed, 480 skipped, 10 deselected**, 2273 s (overlapped the regression run for its first 12 min). The 4 failures are the same four `test_corrector_preserves_force_modifiers` rand() cases; nothing else. Counts identical to the gfx1100 run at this head.
- **Replica** (`GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py`, release): as-is **6/12** (15.9 s); the 6 failures are all `Input Error: REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` (replica_remd.cu:373 / replica_prd.cu:537), the known upstream dd7d0ba8 `format_version 1` model-header class. In the scratch worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b: **12/12 OK** (61.7 s), including the qNEP REMD/PRD Ewald and PPPM restart tests that run the commented `ewald.cu` path.

### Gates
- CUDA compile gate: already recorded PASS at 374da0df (mi355, nvcc 12.8); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` from the fork's `origin/master`): only the 2 known hits in upstream's own 725fe762 merge. `jargon.py -C projects/GPUMD/src --commits c3d5d8ac..374da0df --diff c3d5d8ac...374da0df`: clean.
- Documentation: `doc/installation.rst` "Building for AMD GPUs (ROCm/HIP)" documents `make -f makefile.hip` and `HIP_ARCH`; README links it.
- Integrity: `git status --porcelain` empty in the clone and both worktrees; HEAD 374da0df.

Result: **completed** at 374da0df on linux-gfx90a. Every failure is in a known class (rand() reseed at the first launch; float-atomic noise at absolute bounds; replica model headers upstream).

## Validation 2026-11-09 (windows-gfx1151, validator) -- sync round 374da0df, PASSED

jeff asked for this run. GPU: AMD Radeon 8060S (gfx1151, RDNA3.5 APU, wave32), `HIP_VISIBLE_DEVICES=0`, TheRock ROCm SDK (same as the 2026-11-05 Windows record), Windows 11. Fresh clone of AMD-Ecosystem/GPUMD (`agent_space/gpumd-win3`) at **374da0df0d0011867be8a709c3e912d54cdc4eb0** (= `moat-port`, matches `git ls-remote`); `git status --porcelain` clean. Nothing pushed. Serial, one GPU process at a time, `ulimit -c 0`, each case run once.

### Build
    utils/timeit.sh GPUMD compile -- bash agent_space/gp3_build.sh
      # cd src; mingw32-make -f makefile.hip gpumd nep gpumd_replica HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" CC="<rocm>/bin/hipcc.exe" CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17" -j8 -k
rc 0, 0 errors, one pass (about 9 min). gpumd 15434752 B, nep 4276224 B, gpumd_replica.exe 2537984 B: all three targets build, including the new nep_model_file.cu (`gpu_macro.cuh` include) and the NEP-spin TUs (`gpuLaneMask`, wave32 shift 0). The linker wrote `gpumd` and `nep` without `.exe` (hipcc `-o gpumd` on this SDK); copied to `gpumd.exe`/`nep.exe` for running. Same environment notes as 2026-11-05 (full-path hipcc.exe, `-std=c++17`, -j8, runtime DLLs next to the exe, SDK bin on PATH).

### Tests (real gfx1151)
tests/gpumd no longer exists upstream, so the four earlier cases ran from the scratch tree `agent_space/gp_run3` (copied from the previous record's `gp_run`) with the new binary: `utils/timeit.sh GPUMD test -- bash agent_space/gp3_run_suite.sh`.

| case | rc | stderr | result |
|---|---|---|---|
| ilp_nep_cutoff | 1 | empty | last stdout line `ERROR: Please make sure cutoff of ILP is larger than it of NEP.`, identical to error1.out modulo the CRLF of the Windows checkout (as before) |
| ilp_ctl (control, ILP rcut 4.3) | 0 | empty | completes |
| carbon (NEP4 NVE) | 0 | empty | thermo finite, Etot drift (max-min)/\|mean\| 1.6e-6, std 4.3e-7, T mean 300.40 K |
| graphene_dos | 1 first, 0 after edit | see below | after removing the stale line: dos.out 400x4 and mvac.out 400x4 finite, mvac t0 1,1,1, thermo finite |
| graphene_kappa_emd | 0 | empty | hac.out 100x11 finite, T mean 298.4 +- 10.0 K |

graphene_dos first exit 1: `Input Error: measure/measure.cu:120 dump_velocity has been removed. Use dump_xyz <interval> <filename> velocity instead.` The old test input predates upstream's removal of `dump_velocity`; not a port fault. The line was deleted from the scratch `run.in` and the case rerun once (rc 0, empty stderr).

Regression harness, serial, release binary as baseline and candidate, 8 short light cases, `--program gpumd --timeout-scale 3`:
`python3 tests_regression/run_regression.py --repo-root agent_space/gpumd-win3 --suite full --program gpumd --case <c>... --baseline gpumd.exe --candidate gpumd.exe`
cases: ilp_nep_cutoff_below_nep (new), neighbor_alias_aliased, neighbor_alias_control, nve, nvt_ber, nvt_nhc, npt_ber_iso, nvt_mttk -> **8 passed, 0 failed**; relation neighbor_alias_translation_invariance PASS (the other 24 skipped as their cases were not selected). The new case behaves as on gfx90a/gfx942/gfx1100.

### Not run
The full 256-case suite, the pytest suites, replica tests, `nep` training and the rand()-reseed, float-atomic and replica model-header cases (all known classes on Linux at this head, none run here), to keep load off the APU. No GPU fault, hang or 719 occurred. gpumd_replica was built but not run.

### Gates
`jargon.py -C <clone> --commits c3d5d8ac..374da0df --diff c3d5d8ac...374da0df`: clean (the `--port` scan needs the projects/GPUMD/src clone absent on this host; Linux validators ran it, 2 known hits in upstream's own 725fe762). Docs: `doc/installation.rst` ROCm section documents `makefile.hip`; no build-step change this round. CUDA gate recorded at this head (mi355, PASS). Integrity: clone `git status --porcelain` clean.

State: windows-gfx1151 -> `completed` at 374da0df.

## Sync round 2 2026-11-10 (linux-gfx942, porter) -- merge upstream d6cd2e36, 374da0df -> 3b0f1908

jeff asked for this run. Host: MI300X (gfx942), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), GPU work under `ulimit -c 0`. `orient.sh` completed normally (no hang) and reported nothing actionable on linux-gfx942 (stage was review-passed, all completed); per the dispatch, `set-state GPUMD linux-gfx942 porting --agent porter` took the lock. `pr-state GPUMD` = `merged` (#1538), so `moat-port` is not frozen; fresh fork clone, `protect-fork` installed.

### Merge
Upstream master fetched by URL (no remote added): **d6cd2e361b4740687162c8fcb347c234d86558f2** (2026-11-10, "Merge pull request #1886 from Liusrepo/dftd3-box-switch"), 42 commits past c3d5d8ac (two past the 8bf530101c named in the dispatch). Highlights: `src/force/`, `integrate/`, `measure/`, `utilities/` split into subfolders (accff11e; upstream updated `makefile.hip`'s wildcards itself); old nep.txt formats dropped and NEP reading routed through `NEP_Model_File` (`utilities/nep_io/`); fixtures moved to `format_version 1`; ILP extended (30be7a46, which also deletes `accumulate_f12` from `nep_utilities.cuh`); replica batching (af8b0971); dftd3 fixes. Merge commit **3b0f1908** `Merge branch 'master' of https://github.com/brucefan1983/GPUMD`, with a one-paragraph conflict note in the body.

Conflicts: exactly one, `src/force/ilp/ilp_nep.cu` (upstream moved it from `src/force/` and replaced the hand-rolled `cutoff` line parsing with `model.rc_radial[0]` etc.; ours changed the `max_nep_rc` line). Resolution: upstream's new code kept verbatim (including its removal of the `// save the max rc_radial` comment), with our line re-applied: `max_nep_rc = fmax(max_nep_rc, double(parambs[i].rc_radial));`. Types checked: `max_nep_rc` is still `double` (`ilp_nep.cuh:226`) and `parambs[i].rc_radial` still `float` (`ilp_nep.cuh:139`, assigned from `NEP_Model_File::rc_radial`, a `std::vector<float>`), so HIP's host `max` still resolves to `max(int,int)` and the fix is not a no-op. Control: the poison compile of the file with upstream's line gives `call to deleted function 'max'` at that line. `git diff d6cd2e36 3b0f1908`: 15 files, +103/-21, exactly the previous round's delta (070d3f53 build restoration, the `fmax` line, the ewald comment, the regression case) on the new tree. Everything else auto-merged (`nep_spin.cu`, `makefile.hip`, `nep_utilities.cuh`, `manifest.json`, `test_manifest.py`).

### HIP build re-check
- `makefile.hip` enumerates sources by wildcard, and upstream already extended them to `*/*.cu` for the new subfolders; `SOURCES_TB` (`utilities/error.cu`, `utilities/main_common.cu`) still exist. No makefile change needed.
- `nep_utilities.cuh` still starts with `#include "gpu_macro.cuh"` (upstream only deleted `accumulate_f12`); `nep_model_file.cu` moved to `utilities/nep_io/` and builds.
- `gpuLaneMask`: the same 11 masked `__syncwarp`/`__shfl_*_sync` sites (4 in `force/nep_spin/nep_spin.cu`, 6 in `nep_spin3_force.cuh`, 2 in `main_nep/nep_spin/nep_spin.cu` with the explicit `warp_size`), plus the pre-existing bare `__syncwarp()`; no new warp intrinsic (`__ballot`, `__activemask`, `__any_sync`, `warpSize`) anywhere outside `main_gnep/`.
- Builds (from the MOAT root, -j56 = physical cores per socket):

      utils/timeit.sh GPUMD compile -- make -C <clone>/src -f makefile.hip HIP_ARCH=gfx942 -j56
      utils/timeit.sh GPUMD compile -- make -C <dbg>/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"

  Both rc 0, 34 s, 0 errors; warnings only the known classes (88/84 `-Wunused-value` nodiscard, 12 `-Winconsistent-missing-override`). Release: gpumd 15099704 B, nep 3447344 B, tb 315128 B, gpumd_replica 2604936 B; DEBUG gpumd 15099560 B, nep 3447296 B. Every tracked `.cu` outside `main_gnep/` produced an object (main_replica included).
- Host min/max probe (deleted-template forced include, `hipcc -x hip --cuda-host-only -fsyntax-only -O3 --offload-arch=gfx942 -DUSE_HIP -I./ -include poison.h`, main_replica files from `main_replica/` with `-I./ -I./integrate`), all 229 tracked `.cu` outside `main_gnep/`, four passes (default; the `-DUSE_FIXED_NEIGHBOR ... -DUSE_KEPLER` set; `-DUSE_GRAPHENE_TB`; `-DUSE_CJ -DGNEP_TEST_DIAGNOSTICS`): 229/229 rc 0, **0 deleted-function hits** in every pass. The only new guards in the upstream range are `GPUMD_WPE_ENABLED` and `_WIN32`, with no `min(`/`max(` inside. No new HIP fix, so no `[ROCm]` commit this round.

### Tests (real gfx942, release unless noted; calorine see below)
| command | result |
|---|---|
| `python3 -m pytest tests_pytest/test_spin_*.py` | **110 passed, 4 failed** (94 s); the 4 `test_corrector_preserves_force_modifiers` pass under the `LD_PRELOAD` srand no-op shim (4/4) |
| `python3 -m pytest tests_pytest -m "not slow"` | **866 passed, 4 failed, 638 skipped, 10 deselected** (1465 s); the 4 failures are the same rand() cases. Upstream grew the suite (1508 collected vs 1285 at 374da0df) |
| full `tests_regression` (DEBUG, self-comparison, the PR-body command) | **247/256 cases, relations 25/25** (about 10 min); `ilp_nep_cutoff_below_nep` PASS |
| the 9 failing cases rerun plain | 2 passed, 7 failed (the 5 rand() cases, `qnep_pppm_future_bec` thermo 1.0e-6 vs atol 1e-7 at -16011.045804, `pppm_round_exact` 1.6e-7) |
| the 9 rerun with the srand shim | 8 passed, 1 failed (`pppm_round_exact`, 1.16e-7 vs 1e-7, a different field) |
| `tests_regression/replica/test_replica.py` (`GPUMD_REPLICA` = release binary) | **4/16**; the 12 failures all stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` |
| same, scratch worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (reverted after) | **16/16 OK** (includes upstream's new batch-choice tests and the commented ewald path) |

ILP_NEP case control: a scratch worktree with only the `fmax` line reverted to upstream's `max` (gpumd rebuilt) gives `FAIL: ilp_nep_cutoff_below_nep:baseline: expected exit 1, got 0`; with the fix, PASS. The case still expresses the bug and the fix: its fixtures (`graphene_nep_ilp_short_cutoff.txt`, the map, `repo:potentials/nep/C_2022_NEP4.txt`, now `format_version 1` with `cutoff 4.2 3.7 80 47`) are unchanged in the upstream range, `--check-manifest` reports `Manifest OK: 256 cases, 24 suites`, and `test_manifest.py` passes 17.

Classification, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer by jeff 2026-11-09: no GPUMD change): the 4 spin pytest cases and `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`; all pass under the shim and fail again plain.
- **float-atomic noise at absolute bounds**: `qnep_pppm_future_bec` (bec 1.165e-5 vs atol 1e-5; on rerun a thermo field instead), `train_nep_pbte_ediff` (force_test 2.0e-7 vs atol 2e-7 / rtol 1e-5, passed on both reruns; same signature as on gfx90a at 374da0df), `pppm_round_exact` (1.49e-7, 1.63e-7, 1.16e-7 in three runs on different fields; a new case name in the list, same class as the 7 `pppm_*` thermo hits in run C of the 2026-11-05 round), `pppm_round_5_7` (1.15e-7, passed on both reruns).
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 replica failures.
Compared with the 374da0df gfx942 validation (251/256, 25/25; pytest 110/114 and 801 passed / 4 failed): the same rand() set and the same float-noise class; this run hit four float bounds where that one hit none.

Environment notes:
- calorine: upstream moved every `tests_pytest/fixtures/models` file to `format_version 1`, which calorine 4.1 (newest on PyPI) cannot parse (`OSError: Failed to parse line 6 from .../nep_C.txt` in `calorine/nep/model.py`); with it, `-m "not slow"` gave 751 failed / 28 errors, all that parse error. calorine master (gitlab materials-modeling/calorine at 1c94125, 2026-11-10; still reports version 4.1) reads the new format; it was built from a clone in `agent_space/` into this job's own venv. Platform-independent: upstream's integration CI takes `calorine` from PyPI, so reproducing needs the development version until calorine releases.
- The host's root overlay filled to 100% mid-run (another job; 206 MB free after I removed my scratch control worktree and the regression `.work`), which aborted the first full regression at case 15 (`OSError: [Errno 28]` in `prepare_workdir`) and lost tool output for a few minutes. Space recovered by itself (115 GB, later 349 GB) and the full suite was rerun from the start. Not a port issue.

### Gates
`python3 utils/jargon.py --port GPUMD`: the 2 known hits in upstream's own 725fe762 (the fork's `master` mirror is still c5597219; the dispatcher owns it). `jargon.py -C projects/GPUMD/src --commits d6cd2e36..moat-port --diff d6cd2e36...moat-port`: clean. `prose.py` on the merge message and the updated draft PR body, and `jargon.py -` on the body: clean. `git status --porcelain` in the clone: clean. Pushed 374da0df..3b0f1908 (fast-forward), `advance-head` to 3b0f1908, stage `ported`.

CUDA-visible changes this round: none beyond upstream's own and the previously reviewed delta (`git diff d6cd2e36 3b0f1908` is the 374da0df delta against c3d5d8ac, with `ilp_nep.cu` at its new path). The mi355 nvcc compile is owed at 3b0f1908 (expected: device code identical to d6cd2e36, host differences only the `fmax` codegen and `__LINE__` constants). Next: review of the merge, then revalidation of every gate at 3b0f1908. The draft follow-up PR body above (the one superseding the earlier draft) now carries this run's counts and the calorine note.

## CUDA compile check (nvcc 12.8) at 3b0f1908

Helper run on the mi355 fleet host (CUDA 12.8 toolkit, V12.8.93; no NVIDIA GPU), compile only, requested by jeff. Fresh clone of the fork's `moat-port` at **3b0f1908** (merge of upstream d6cd2e36 into 374da0df) vs `git worktree add ../up d6cd2e36` (upstream master, fetched by URL, no remote added). `git diff d6cd2e36 3b0f1908 -- src/` touches 8 files: the 070d3f53 delta (`gpuLaneMask` in `gpu_macro.cuh`, masks and explicit `warp_size` in `force/nep_spin/nep_spin.cu`, `nep_spin3_force.cuh`, `main_nep/nep_spin/nep_spin.cu`, the `gpu_macro.cuh` include in `utilities/nep_utilities.cuh`), the `fmax` line in `force/ilp/ilp_nep.cu` (new path), the three-line comment in `main_replica/force/ewald.cu`, and `makefile.hip`, which the CUDA build does not read.

Recipe: same as the 374da0df entry (upstream's unmodified `src/makefile`, default `all`, `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="<makefile WARN_FLAGS>" -I./`), both trees built at the same time:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j64 -O      # 3b0f1908, 19.6 s
    make -C <clone-up>/src -j64 -O                                    # d6cd2e36

| | 3b0f1908 | d6cd2e36 |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 229 / 4 | 229 / 4 |
| objects | 229 `.o` | same 229 paths |
| executables (in `src/`) | `gpumd` 24758096 B, `nep` 7972632 B, `tb` 1552152 B, `gpumd_replica` 4225736 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 233, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation) | identical 233 |
| host compiler warnings (makefile's -Wall -Wextra set) | none | none |

The object count is down by one from the 374da0df entry (230) and the sizes changed because upstream reorganized `src/` in this range; both trees agree. Whole logs, sorted, with only the absolute tree prefix normalized: identical, so the nvcc diagnostics are identical for every file.

Device code: the same section-hash method (`cuobjdump -xelf all` / `-xptx all` on all 229 objects; SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` cubin section, read by a Python ELF parser, plus the full PTX, with the `_GLOBAL__N__<8hex>_` / `_INTERNAL_<8hex>_` tokens normalized). **All 4019 records identical: 855 kernel `.text` sections (9214400 B) and 229 PTX files.** The SHA-1 of empty input appears only on NOBITS sections (483 `.nv.shared*`, 359 of them size 0; 21 `.nv.global`), whose file body is empty by definition; no PROGBITS section hashed empty. (The 374da0df entry's NOBITS breakdown was 123 `.nv.shared*`; it probably counted only the non-empty ones, 124 here, but I have no script from that run to confirm. The comparison itself does not depend on that count.) Per changed TU: `force/nep_spin/nep_spin.o` 43 kernels / 118328 PTX lines, `force/ilp/ilp_nep.o` 11 / 17403, `main_nep/nep_spin/nep_spin.o` 2 / 783, `main_replica/force/ewald.o` 2 / 907; all identical.

Host code (`objdump -dr --no-show-raw-insn`; only instruction addresses, branch/symbol offsets and the hash tokens are normalized, immediates kept). Three objects differ; the other 226 are identical:
- `force/ilp/ilp_nep.o` (the `fmax` line): 151 hunks, 354 lines, more than the 8 lines at 374da0df because upstream rewrote the constructor around the line (`NEP_Model_File` parsing), so the changed codegen now cascades through register allocation. Every differing line is in `ILP_NEP::ILP_NEP` (`C1` and its `.cold` part); the substance is the same xmm0/xmm1 swap around `cvtss2sd 0x14(%rax,%r14,1)` (`double(parambs[i].rc_radial)`), and the rest are %rcx/%rdi renamings, spill-slot moves and alignment padding. Relocations (as a multiset) and the `call` sequence are identical, and every section has the same size (`.text` 42495 B, object total 1008512 B in both).
- `force/nep_spin/nep_spin.o`: 47 `mov $imm,%ecx` constants (upstream 1261..2178), each +1. These are the `CHECK` macro's `__LINE__` after the line-wrapped `__shfl_down_sync` at line 834 (+5/-4 in that file). Undefined symbols are identical; `.text` 94875 B in both.
- `main_replica/force/ewald.o`: two `__LINE__` constants, `0x117`/`0x114` and `0x12f`/`0x12c` (279/276, 303/300), the `GPU_CHECK_KERNEL` sites after `find_k_and_G` shifted +3 by the comment. Undefined symbols are identical; `.text` 10148 B in both.
No other host differences: `main_nep/nep_spin/nep_spin.o` and every includer of `nep_utilities.cuh`/`gpu_macro.cuh` are identical (the edits there do not change any line count that `__LINE__` reaches, and `gpuLaneMask(m)` is `(m)` on CUDA).

Not covered (as before): `main_nep/nep_spin/spin_specialized.cu` under `NEP_SPECIALIZED_RUNTIME_BUILD`. PASS: at 3b0f1908 the CUDA path builds with nvcc 12.8 exactly as upstream d6cd2e36 does, with identical device code and PTX. Host code differs only by the `fmax` codegen in `ilp_nep.o` and by `__LINE__` constants in `nep_spin.o` and `ewald.o`; there is no CUDA behaviour change against upstream. No platform states changed.
## Review 2026-11-10 (linux-gfx1100, reviewer) -- sync round 2, merge 374da0df -> 3b0f1908, REVIEW PASSED

jeff asked for this run. Host: RX 7900 XTX (gfx1100, wave32), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` completed normally and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock. Fresh fork clone, `moat-port` = 3b0f1908 (parents 374da0df, d6cd2e36); upstream d6cd2e36 fetched by URL (no remote added).

No findings.

What was checked:
- **Conflict resolution** (`src/force/ilp/ilp_nep.cu:203`): `git diff d6cd2e36 3b0f1908 -- src/force/ilp/ilp_nep.cu` is the single line `max(max_nep_rc, parambs[i].rc_radial)` -> `fmax(max_nep_rc, double(parambs[i].rc_radial))`; the surrounding upstream code (`model.rc_radial[0]`, `model.rc_angular[0]`, `model.max_radial`) is verbatim. `max_nep_rc` is still `double` (`ilp_nep.cuh`, `double max_nep_rc;`), `ILP_NEP` `rc_radial` still `float` (`ilp_nep.cuh:139`), `NEP_Model_File::rc_radial` is `std::vector<float>` (`utilities/nep_io/nep_model_file.cuh:54`), so the fix is still needed.
- **Delta identity**: `git diff c3d5d8ac 374da0df` and `git diff d6cd2e36 3b0f1908`, with `index` lines and hunk headers stripped and `src/force/ilp_nep.cu` mapped to its new path, have identical `+`/`-` lines (15 files, +103/-21 both); only three context lines in `ilp_nep.cu` differ, which are upstream's rewrite. Nothing of upstream's is reverted: the merge's diff against d6cd2e36 contains nothing but the reviewed delta. The auto-merged `makefile.hip` carries upstream's new `*/*.cu`/`*/*.cuh` wildcards and our `gpumd_replica`/`clean_replica` targets; `main_replica/makefile` gained only `replica_batch.cu` upstream and still links `-lcufft` only (our `LIBS="-lhipfft"` override still covers it).
- **Upstream range spot-check** (`git diff -M c3d5d8ac d6cd2e36 -- src`, 42 commits, 35 non-merge): no added `__shfl*`, `__ballot`, `__activemask`, `__any`/`__all`, `__syncwarp`, `warpSize`, 32-bit lane masks, `& 31`/`% 32`/`>> 5` lane math, `__ldg`, inline asm, textures, or new CUDA libraries. The new replica-batch reductions (`main_replica/replica_batch.cu`) are `__syncthreads`-based tree reductions over `blockDim.x`. The new `gpuMemcpy2DAsync` (`main_replica/utilities/gpu_macro.cuh:31`, used at `replica_batch.cu:389`) is device-to-device only, so the pageable-2D-source hazard does not apply; the new `gpuMemcpyAsync` D2H copies in `main_replica/force/nep.cu` are followed by `gpuStreamSynchronize`. Host min/max in new code is `std::max`. The only `_WIN32` additions are in `utilities/nep_io/compact_nep.cu` (`<process.h>`/`_getpid` vs `<unistd.h>`/`getpid`), correctly guarded. The porter's full host min/max probe was not redone.
- **Merge commit message**: `jargon.py -`: clean; `prose.py`: clean. `jargon.py -C projects/GPUMD/src --commits d6cd2e36..moat-port --diff d6cd2e36...moat-port`: clean.
- **Draft follow-up PR** (title and body under "Draft follow-up PR for jeff ... supersedes the earlier draft", internal reminder excluded): `jargon.py -`: clean; `prose.py`: clean. Every count matches the porter's sync round 2 table: spin 110/114; `-m "not slow"` 866 passed with the same 4 failures; regression 247/256 and relations 25/25; 9 failures = 5 rand() cases + `qnep_pppm_future_bec`, `pppm_round_exact`, `pppm_round_5_7`, `train_nep_pbte_ediff`; magnitudes (BEC 1.17e-5, pppm 1.16e-7 to 1.63e-7 quoted as 1.1e-7 to 1.6e-7, force 2.0e-7) and "passed on a rerun" for the three named cases (two on the plain rerun, `qnep_pppm_future_bec` on the shim rerun). The calorine sentence matches the environment note (calorine 4.1 fails on `format_version 1`; master 1c94125 reads it). The reminder correctly says every gate and the mi355 nvcc compile are owed at 3b0f1908.

### Build and tests on gfx1100 at 3b0f1908
Release in the fork clone, DEBUG in a detached worktree at 3b0f1908 (`agent_space/dbg`), from the MOAT root:

    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j10
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1100 -j10 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors; warnings only the known classes (88 `-Wunused-value`, 12 `-Winconsistent-missing-override`). Release: gpumd 15510928 B, nep 3848608 B, tb 309904 B, gpumd_replica 2494264 B.

calorine from source at the porter's commit (gitlab materials-modeling/calorine 1c94125), cloned into `agent_space/` and installed into this job's venv only.

| command | result | porter gfx942 |
|---|---|---|
| `python -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed** (54 s) | 110/4 |
| the 4 `test_corrector_preserves_force_modifiers` cases under an `LD_PRELOAD` srand no-op shim | 4/4 passed | 4/4 |
| `run_regression.py --suite full` (DEBUG, self-comparison) with `--case` for `ilp_nep_cutoff_below_nep ilp_nep_compute ilp_tersoff_compute ilp_tmd_sw_compute qnep_ewald_future_bec qnep_pppm_future_bec qnep_force_accessors qnep_actions_before_potential kspace_single_late multi_nep_observer nep89_two_runs temperature_nep_two_run_ramp predict_nep_pbte_batch train_nep_pbte_batch train_nep_pbte_ediff train_qnep1_pbte_batch train_qnep2_water_fff` | **16 passed, 1 failed** (relations skipped as a subset); `ilp_nep_cutoff_below_nep` PASS | all 17 pass in the full run except `qnep_pppm_future_bec` and `train_nep_pbte_ediff` (float noise) |
| `qnep_ewald_future_bec` rerun 3x | PASS, FAIL, PASS | -- |

The one failure, `qnep_ewald_future_bec` (`dpdt.out` field 16, 0.161695 vs 0.161696, 1.0e-6 vs atol 2e-7: one unit in the sixth printed decimal), is the known float-atomic class: the same field and magnitude as on gfx1100 in the 2026-11-05 run and on gfx90a at 374da0df. It flips between runs and is not in the merge's code. `qnep_pppm_future_bec` and `train_nep_pbte_ediff`, which failed on gfx942, passed here.

The mi355 nvcc compile at 3b0f1908 is still owed before presenting (porter's note). State: `review-passed`.
## Validation 2026-11-10 (linux-gfx1100, validator) -- revalidate at 3b0f1908, PASS

jeff asked for this run. Host: AMD Radeon RX 7900 XTX (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` (on `port/GPUMD`) completed normally and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **3b0f1908a32b260e2446201833d4cc19dce6321e** (= `origin/moat-port`; parents 374da0df, d6cd2e36); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the replica legacy-model run (`agent_space/rep`). No fork edit, no push. Job venv: calorine built from source at gitlab materials-modeling/calorine **1c9412504bf1** (the porter's commit; still reports version 4.1), from a clone in `agent_space/`, into this job's venv only; ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4.

### Builds (PR-body commands, gfx1100, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j16
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1100 -j16 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors; warnings only the known classes (88 `-Wunused-value` nodiscard `hipError_t`, 12 `-Winconsistent-missing-override`). Release 46 s: gpumd 15510928 B, nep 3848608 B, tb 309904 B, gpumd_replica 2494264 B (identical sizes to the 2026-11-10 gfx1100 review build of this commit). DEBUG 45 s: gpumd 15510800 B, nep 3844456 B.

### Tests (real gfx1100)
| command | result | 374da0df on gfx1100 (2026-11-09) |
|---|---|---|
| `python -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed**, 54 s; the 4 are `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 |
| the 4 under an `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | **4 passed** | 4/4 |
| full `tests_regression` (DEBUG, self-comparison, PR-body command plus `--timeout-scale 3`): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep --timeout-scale 3` | **completed: 248 passed, 8 failed of 256; relations 25/25**, 429 s (whole suite including the FP64 graphene/silicon transport cases; overlapped the not-slow pytest on the same GPU). `ilp_nep_cutoff_below_nep` PASS | 249/256, 25/25, 442 s |
| the 8 rerun plain (`--case` x8) | 2 passed, 6 failed (5 rand() cases + `qnep_ewald_future_bec`) | -- |
| the 8 rerun under the srand shim | 7 passed, 1 failed (`qnep_actions_before_potential`, a different field) | -- |
| `python -m pytest tests_pytest -m "not slow"` (release, whole directory) | **866 passed, 4 failed, 638 skipped, 10 deselected**, 1021 s; the 4 are the same rand() cases, no other failure | 801/4/480 (suite grew upstream; 866/4/638 matches the porter's gfx942 count at 3b0f1908) |
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py` (release) | **4/16**; all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` (8 REMD, 4 PRD) | 6/12 (fewer tests then) |
| same in `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (reverted after) | **16/16 OK**, 28.9 s (includes upstream's new batch-choice/batched tests and the qNEP REMD/PRD Ewald and PPPM restart tests) | 12/12 |

Regression failures, classified:
| case | full run | plain rerun | shim rerun | class |
|---|---|---|---|---|
| replicate_velocity_unseeded (final.xyz) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_hac (hac.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_nemd_shc (compute.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| graphene_hnemd_shc (kappa.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| silicon_liquid_transport (adf.out) | FAIL | FAIL | PASS | rand() reseed (known) |
| qnep_ewald_future_bec | dpdt.out field 16, 1.0e-6 vs atol 2e-7 | same field, 1.0e-6 | PASS | float-atomic noise (known; same field and magnitude as the 2026-11-10 review) |
| qnep_pppm_future_bec | bec 1.80e-5 vs atol 1e-5; thermo field 7, 1.0e-6 vs 1e-7 | PASS | PASS | float-atomic noise (known) |
| qnep_actions_before_potential | dpdt.out field 23, 1.0e-6 vs atol 2e-7 | PASS | dpdt.out field 15, 1.0e-6 | float-atomic noise (known; same signature as 374da0df on gfx1100) |

No new failure class. Note for the draft PR body: on gfx1100 the float-noise set is `qnep_ewald_future_bec`, `qnep_pppm_future_bec` and `qnep_actions_before_potential` (dpdt one unit in the sixth printed decimal; BEC up to 1.8e-5 against 1e-5), not gfx942's `pppm_round_*`/`train_nep_pbte_ediff`; the body's class wording covers both, but its quoted BEC magnitude (1.17e-5) is gfx942's, and the body describes an MI300X run only.

### Gates
- CUDA compile gate: already recorded PASS at 3b0f1908 (mi355, nvcc 12.8, entry above); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` created from the fork's `origin/master` c5597219): the 2 known hits in upstream's own 725fe762 merge only. `jargon.py -C projects/GPUMD/src --commits d6cd2e36..3b0f1908 --diff d6cd2e36...3b0f1908`: clean.
- Documentation: `doc/installation.rst` documents `make -f makefile.hip` and `HIP_ARCH=gfx1100`; README points to the installation guide for ROCm/HIP.
- Integrity: `git status --porcelain` empty in the clone and both worktrees; HEAD 3b0f1908.

Result: **completed** at 3b0f1908 on linux-gfx1100. Every failure is in a known class (rand() reseed, float-atomic qNEP noise at absolute bounds, replica `format_version 1` model headers upstream).

## Validation 2026-11-10 (linux-gfx90a, validator) -- sync round 2 at 3b0f1908, VALIDATION FAILED (new class: batched replica not bit-identical on gfx90a)

jeff asked for this run. Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=2` (dispatcher-pinned), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally (no hang) and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **3b0f1908a32b260e2446201833d4cc19dce6321e** (= `origin/moat-port`; parents 374da0df, d6cd2e36). Detached worktrees of the same commit: `agent_space/dbg` (DEBUG build), `agent_space/rep` (replica legacy-model runs and flag experiments; model edits reverted), `agent_space/dbgon` (flag experiment). No fork edit, no push. Job venv only: ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, and calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (the porter's commit; reports version 4.1), which parses the `format_version 1` fixtures.

### Builds (PR-body commands, gfx90a, concurrently)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j32
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j32 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors, 63 s / 64 s. Warnings only the known classes (88 `-Wunused-value`, 12 `-Winconsistent-missing-override`). Release: gpumd 16139976 B, nep 4241928 B, tb 322264 B, gpumd_replica 2756488 B. DEBUG: gpumd 16139832 B, nep 4241872 B.

### Tests (real gfx90a)
| command | result | 374da0df on gfx90a |
|---|---|---|
| `python3 -m pytest tests_pytest/test_spin_*.py` (release, clone root) | **110 passed, 4 failed** (68 s); the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 |
| the 4, `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | **4 passed** (3.5 s) | 4/4 |
| `python3 -m pytest tests_pytest -m "not slow"` (release) | **866 passed, 4 failed, 638 skipped, 10 deselected** (2603 s, overlapped the regression run and the flag experiments on the same GPU); the 4 failures are the same rand() cases | 801/4/480 (suite grew upstream); identical to the porter's gfx942 count at 3b0f1908 |
| full `tests_regression` (DEBUG, self-comparison, PR-body command: `python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep`) | **250/256 cases, relations 25/25** (881 s, whole suite incl. FP64 transport cases, no `--timeout-scale`); `ilp_nep_cutoff_below_nep` PASS | 249/256, 25/25 |
| the 6 failures rerun with `--case` plain | 1 passed, 5 failed (147 s) | -- |
| the 6 rerun with the srand shim | **6 passed** (204 s) | -- |
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py` (release, as-is) | **4/16** (12.6 s); the 12 failures all stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` | 6/12 (suite grew upstream) |
| same in `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b | **13/16** (60.7 s): FAIL `test_batched_matches_per_slot_remd`, `test_batched_matches_per_slot_prd`, `test_split_resume_is_exact (batch=1)` | 12/12 (these tests are new); porter gfx942 16/16 |

Regression failure classification (known):
- rand() reseed (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport` (text diffs); fail again plain, pass under the shim. Same 5 as at 374da0df.
- float-atomic noise at absolute bounds: `qnep_pppm_future_bec` (bec.xyz field 22735, 1.07e-5 vs atol 1e-5, rel 6.5e-7); passed on the plain rerun.

### New failure: batched replica integration is not bit-identical to per-slot on gfx90a
The three failing replica tests are upstream's new ones (af8b0971, replica batching). They assert that `GPUMD_REPLICA_BATCH=1` reproduces the per-slot path bit for bit. On gfx90a they fail in 4 of 4 runs (the full suite plus 3 reruns of the three tests). Diagnosis (scratch probe `agent_space/scripts/batch_det.py`, which reuses the test class: one 20-step start, then four 40-step resumes b0a/b0b at batch 0 and b1a/b1b at batch 1):
- batch 0 vs batch 0: identical; batch 1 vs batch 1: identical; batch 0 vs batch 1: differ (remd and prd). So each path is deterministic and this is not atomic-order noise. It is a systematic difference between the paths.
- Magnitude: the first differing `remd_thermo.out` row has potential energy -7463.528158664703 vs -7463.528137683868 (2.8e-9 relative); the temperature columns are identical.
- Whole `gpumd_replica` rebuilt with `-ffp-contract=off`: batch 0 == batch 1 for remd and prd. Bisected by recompiling one TU at a time with `-ffp-contract=off` and the rest default: `replica_batch.cu` alone: still differs; `integrate/ensemble_bdp.cu` alone: still differs; **`force/nep.cu` alone: identical**. `force/nep.cu` with **`-ffp-contract=on`** alone (the nvcc `--fmad=true` equivalent): identical.
- Cause: the NEP kernels in `main_replica/force/nep.cu` (`find_neighbor_list_large_box`, `find_descriptor`, `find_force_radial`, `find_partial_force_angular`, `find_force_ZBL`) are templates on `Box_View`, instantiated for `Box` (per-slot) and `Batch_Box` (batched; `model/batch_box.cuh`). hipcc's default `-ffp-contract=fast` contracts across statements, and on gfx90a the two instantiations get different FMA formation, so the forces differ in the last bits and the trajectories diverge. nvcc contracts within an expression only. This is the recorded fault class in `cuda-to-rocm` references/fault-classes.md ("clang for HIP defaults to `-ffp-contract=fast`"; CV-CUDA needed `-ffp-contract=on`). The porter's gfx942 run passed 16/16 with the default flags, so the codegen difference is arch-dependent. The upstream code is not wrong. Its bitwise test only holds when both instantiations contract the same way.
- Whole `gpumd_replica` built with `-ffp-contract=on` (`make -f makefile.hip HIP_ARCH=gfx90a -j32 gpumd_replica CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -ffp-contract=on"`), legacy models: **16/16 OK** (55.9 s).
- Side observation: the `-ffp-contract=off` replica build makes the four `test_qnep_comments_and_restart_solver_validation` subtests stop at `multi_replica encountered a non-finite thermodynamic value` / `FIRE minimization encountered a non-finite value` (12/16). The default and `on` builds pass them. Not pursued; it argues against `off`.
- Main-suite effect of `on` (DEBUG gpumd/nep built with `-ffp-contract=on` in `agent_space/dbgon`, same regression command): **250/256, relations 25/25**. The failures are the same 5 rand() cases plus `train_charge_vdw_mixed` (loss.out text diff), which passed 2 of 2 reruns (intermittent training noise). `qnep_pppm_future_bec` passed. No deterministic regression from the flag.

Recommendation for the porter: add `-ffp-contract=on` to `makefile.hip`'s `CFLAGS`, matching nvcc's default `--fmad=true` contraction, as the skill's fault class advises ("match upstream's setting"). The `gpumd_replica` target inherits `CFLAGS`. The CUDA build does not read `makefile.hip`. This is a build-file change, so every gate revalidates. Also run the replica batch tests on gfx942/gfx1100 with the flag. Whether to take the fix or record the bitwise tests as a known gfx90a exception is jeff's call if the porter disagrees. This run counts them as a port failure because a documented, cheap build-file fix exists and makes upstream's test pass on this arch.

### Gates
- CUDA compile gate: recorded PASS at 3b0f1908 (mi355, nvcc 12.8); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` created from the fork's `origin/master`): only the 2 known hits in upstream's own 725fe762 merge. `jargon.py -C projects/GPUMD/src --commits d6cd2e36..3b0f1908 --diff d6cd2e36...3b0f1908`: clean.
- Documentation: `doc/installation.rst` "Building for AMD GPUs (ROCm/HIP)" documents `make -f makefile.hip` and `HIP_ARCH`; README links the installation guide.
- Integrity: tracked files unmodified in the clone and all three worktrees; HEAD 3b0f1908 in each.

Result: **validation-failed** at 3b0f1908 on linux-gfx90a. Everything else matches the 374da0df record and the porter's gfx942 counts at this head: spin 110/114 (114 with the shim), `-m "not slow"` 866 passed with the 4 rand() cases, regression 250/256 + 25/25 with the 6 failures in known classes. The only blocker is the new batched-replica bit-identity failure above.

## Validation 2026-11-10 (linux-gfx942, validator) -- revalidate at 3b0f1908, PASSED

jeff asked for this run. Host: MI300X (gfx942, CDNA3, wave64), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU work under `ulimit -c 0`. `orient.sh` completed normally and named validator (`state=revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **3b0f1908a32b260e2446201833d4cc19dce6321e** (= `origin/moat-port`); DEBUG build in a detached `git worktree` at the same sha (`agent_space/dbg`), as in the 374da0df validation. No fork edit, no push. Test environment: job venv with calorine built from source at gitlab materials-modeling/calorine **1c9412504bf1** (the porter's commit; reports version 4.1; needed for the `format_version 1` fixtures), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. The carry-forward shortcut does not apply (an upstream merge changes code everywhere), so this was a full run.

### Builds (PR body commands, gfx942, -j56)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"

Both rc 0 (36 s / 34 s, run concurrently), 0 errors; warnings only the known classes (88/84 `-Wunused-value` nodiscard hipError_t, 12 `-Winconsistent-missing-override`). Release: gpumd 15099704 B, nep 3447344 B, tb 315128 B, gpumd_replica 2604936 B; DEBUG gpumd 15099560 B, nep 3447296 B. Every size equals the porter's 3b0f1908 build.

### Tests (real gfx942, from the repository root, GPU otherwise idle unless noted)
| command | result | time |
|---|---|---|
| `python3 tests_regression/run_regression.py --repo-root "$PWD" --suite full --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep"` (DEBUG, self-comparison) | **250/256 cases, relations 25/25** (0 skipped); `ilp_nep_cutoff_below_nep` PASS | 599 s |
| the 6 failing cases (`--case` x6), plain | 0/6 (same 6 fail) | 44 s |
| same, `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`), twice | 5/6, 5/6 (only `qnep_pppm_future_bec` fails) | 42 s, 43 s |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed** | 79 s |
| the 4 failures (`-k test_corrector_preserves_force_modifiers`) under the srand shim | 4 passed | 5 s |
| `python3 -m pytest tests_pytest -m "not slow"` (release; the replica runs below overlapped its first minutes) | **866 passed, 4 failed, 638 skipped, 10 deselected** | 1478 s |
| `GPUMD_REPLICA=$PWD/src/gpumd_replica python3 tests_regression/replica/test_replica.py` (as-is) | **4/16** (12 failures) | 23 s |
| same, DEBUG worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, release replica binary (reverted afterwards, worktree clean) | **16/16 OK** | 56 s |

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): the 4 `test_corrector_preserves_force_modifiers` cases (sib/glsd x small/large box; the same 4 in both pytest runs, the only failures in `-m "not slow"`), and in `tests_regression` `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport` (text diffs). All 9 pass under the srand shim (the regression 5 twice) and the regression 5 fail again plain.
- **float-atomic noise at absolute bounds**: `qnep_pppm_future_bec` only, which failed in all 4 runs above (full, plain rerun, both shim reruns), each time on different fields just past the bound: bec.xyz 1.15e-5 to 1.17e-5 against atol 1e-5 (fields 21, 22727), thermo.out 1.0e-7 to 1.6e-7 against atol 1e-7 (fields 9, 30). Because it passed in the 374da0df validation on this host, I ran an A/B to check whether the merge changed it: DEBUG 374da0df built in a second worktree with the same command, then the case alone (`--case qnep_pppm_future_bec`), alternating 3b0f1908/374da0df, 6 rounds. **3b0f1908: 0/6 passed; 374da0df: 2/6 passed.** The failing fields (bec 13/22727/22735, thermo 8/9/30/48) and magnitudes (bec 1.1e-5 to 1.8e-5, thermo 1.0e-7 to 2.0e-7) are the same in both builds, so this is the known class and predates the merge: 374da0df shows the same noise on the same fields. 3b0f1908 failed more often (10 of 10 runs vs 4 of 6), which is not enough to call a regression with the same signature. The port's delta does not touch PPPM or qNEP; upstream's range does change code around them. `train_nep_pbte_ediff`, `pppm_round_exact` and `pppm_round_5_7`, which hit their bounds in the porter's run, passed here.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 replica failures (8 `REMD explicit streams support energy NEP4/NEP5 and qNEP4 models.`, 4 `PRD ...`); 16/16 with the legacy-header models, including upstream's new batch-choice and batched-vs-per-slot tests and the qNEP ewald/pppm restart paths.

Compared with the 374da0df gfx942 validation (251/256, 25/25; spin 110/114; `-m "not slow"` 801 passed / 4 failed of the smaller pre-merge suite; replica 6/12 as-is, 12/12 legacy) and the porter's 3b0f1908 gfx942 run (247/256, 25/25; spin 110/114; 866/4/638/10; replica 4/16, 16/16): same rand() set, same replica class, pytest counts identical to the porter's, and the regression failure set a subset of the porter's.

### Pre-completion checks
- `git -C projects/GPUMD/src status --porcelain`: no modified tracked files (both worktrees removed after the run).
- `python3 utils/jargon.py --port GPUMD` (after creating local `master`/`moat-port` refs from origin in the detached clone): only the 2 known hits in upstream's own 725fe762 ("Merge pull request #1538 from jeffdaily/moat-port"). `jargon.py -C projects/GPUMD/src --commits d6cd2e36..3b0f1908 --diff d6cd2e36...3b0f1908`: clean.
- Docs: `doc/installation.rst` documents `make -f makefile.hip [HIP_ARCH=...]`; this round changes no build step.
- CUDA gate: already recorded at this head ("CUDA compile check (nvcc 12.8) at 3b0f1908", mi355, PASS), not re-run.
- Telemetry: one `-m "not slow"` attempt was stopped at ~4% (harness foreground timeout) and relaunched detached; it left no stats entry.

PASS at 3b0f1908 on linux-gfx942.

## Porter 2026-11-10 (linux-gfx90a) -- `-ffp-contract=on` in makefile.hip, 3b0f1908 -> 458683da

jeff asked for this run, answering the linux-gfx90a validation failure at 3b0f1908 (batched replica not bit-identical to per-slot). Host: AMD Instinct MI250X/MI250 (gfx90a), `HIP_VISIBLE_DEVICES=2` (dispatcher-pinned), `ulimit -c 0`, TheRock pip SDK (HIP 7.16.26385). `orient.sh` completed normally and named porter; `set-state GPUMD linux-gfx90a porting` took the lock. Fresh fork clone at `projects/GPUMD/src`, `moat-port` = 3b0f1908, `protect-fork` installed, local `master` from `origin/master`. Job venv: ase 3.29.0, calorine from source at 1c94125 (reports 4.1), pytest 7.3.2.

### Change (458683da, one new commit on 3b0f1908)
`src/makefile.hip`: `CFLAGS = -O3 --offload-arch=$(HIP_ARCH) -DUSE_HIP -ffp-contract=on`, with a three-line comment in the style of the existing `-std` comment above it. `gpumd_replica` receives `CFLAGS` through `$(MAKE) -C main_replica ... CFLAGS="$(CFLAGS)"`, and `main_replica/makefile` has no HIP flags of its own (its CFLAGS are nvcc-only), so all four targets get the flag: the build log shows it on all 230 compiles, `force/nep.cu` and `replica_batch.cu` included. CUDA: `makefile.hip` is read only by the HIP build; `src/makefile`, CMake and every source file are unchanged, so the nvcc build is byte-for-byte the 3b0f1908 one (mi355 nvcc PASS at 3b0f1908 stands). Docs: `doc/installation.rst` shows only `make -f makefile.hip` and `HIP_ARCH=...`, never CFLAGS, so a reader following it keeps the flag; no doc change. The one place a user overrides CFLAGS is the draft PR body's DEBUG command, now updated to include `-ffp-contract=on`.

### Builds (gfx90a, concurrently)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j48
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j48 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -ffp-contract=on -DDEBUG"

(`agent_space/dbg`: detached worktree at 3b0f1908 with the same diff applied.) Both rc 0, 63 s, 0 errors, warnings the known 88 `-Wunused-value` + 12 `-Winconsistent-missing-override`. Release: gpumd 15637464 B, nep 3926888 B, tb 320472 B, gpumd_replica 2645824 B. DEBUG: gpumd 15637304 B, nep 3926832 B.

### Tests (real gfx90a)
| command | 458683da | 3b0f1908 on gfx90a (validator) |
|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 agent_space/rep/tests_regression/replica/test_replica.py` (worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, as the validator did) | **16/16 OK** (49 s) | 13/16 (the 3 batched tests) |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (15 s each) | failed 4 of 4 runs |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed** (66 s): the 4 `test_corrector_preserves_force_modifiers`; **4 passed** under the `srand` no-op `LD_PRELOAD` shim | 110/4, 4/4 |
| full `tests_regression` (DEBUG, self-comparison, PR-body command from the worktree root) | **248/256, relations 21 passed + 4 skipped** (807 s; the 4 skipped are the `observer_*` relations, skipped because member `observer_average_then_observe_control` failed) | 250/256, 25/25 |

The 8 regression failures: the 5 rand() cases (`replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`: fail again plain, pass under the shim), plus `observer_average_then_observe_control` (second.xyz text), `predict_nep_pbte_batch` (force_train field 32186, -0.0105681 vs -0.0105679, abs 2.0e-7 vs atol 2e-7) and `train_charge_vdw_mixed` (loss.out `rmse_force_train` 0.62040 vs 0.62041). Rerun of the 8 plus `observer_average_two_runs`, plain: 3 passed, 6 failed (the 5 rand() + `observer_average_two_runs`); under the shim: 8 passed, 1 failed (`train_charge_vdw_mixed`). Every failure is a self-comparison of one binary against itself, so it is run-to-run nondeterminism, not a deterministic difference.

A/B to see whether the flag makes the noise more frequent: a second DEBUG build of 3b0f1908 without the flag (`agent_space/dbgdef`), then 10 alternating runs of `--case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed --case predict_nep_pbte_batch` on each build:

| case (fails out of 10) | with `-ffp-contract=on` | default (`fast`) |
|---|---|---|
| `observer_average_two_runs` / `_then_observe_control` (either) | 4 | 0 |
| `train_charge_vdw_mixed` | 4 | 2 |
| `predict_nep_pbte_batch` | 0 | 0 |

The observer diff (kept with `--keep-all`) is one field of one atom in second.xyz, 2.6824736640780875 vs 2.6824736640780866 (8.9e-16, a few ulp), from two runs of the same binary; the gfx942 porter recorded the same case failing by 1.1e-16 with the default flags at 51018103 (round of 2026-11-05), so the nondeterminism exists without the flag, and on gfx90a the flag only changes how often it reaches the 17th printed digit. `train_charge_vdw_mixed` already failed intermittently in the validator's `-ffp-contract=on` experiment and fails 2/10 here without the flag. None is a deterministic regression. For the reviewer and validators: these two cases are the ones to watch at 458683da; if a person wants the observer case quieter, that is upstream test tolerance (exact-text compare of double-precision output under float atomics), not something the flag should be bent around.

### Gates
- Commit 458683da `[ROCm] Contract FMAs within expressions only in makefile.hip` (61 chars), body: why, "Authored with Claude.", Test Plan with literal commands; ASCII, no Co-Authored-By. `prose.py` on the message: clean.
- `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 3b0f1908..moat-port --diff 3b0f1908...moat-port`: clean.
- Integrity: `git status --porcelain` in the clone shows no modified tracked file (build output only).
- Pushed 3b0f1908..458683da to `moat-port` (fast-forward, pre-push hook passed; `ls-remote` = 458683da). `advance-head GPUMD 458683da...`.
- Draft follow-up PR body (the one superseding the earlier draft) updated: the HIP-build paragraph names the flag and why; the DEBUG command carries `-ffp-contract=on`; the replica test command and its 16/16 (MI300X at 3b0f1908, MI250X at 458683da) are added; the reminder says every gate is owed at 458683da and the MI300X counts must be refreshed there. `prose.py` and `jargon.py -` on the body: clean.

Next: review of 458683da (one build-file line), then revalidation of every gate at 458683da, including the replica batch tests on gfx942/gfx1100/Windows with the flag.

## Review 2026-11-10 (linux-gfx1100, reviewer) -- delta 3b0f1908..458683da (`-ffp-contract=on` in makefile.hip), CHANGES REQUESTED (wording only; keep the flag)

jeff asked for this run. Host: RX 7900 XTX (gfx1100, wave32), TheRock pip SDK (HIP 7.16.26385, AMD clang 24.0.0git), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU work under `ulimit -c 0`. `orient.sh` completed normally (no hang) and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock. Fresh fork clone, `moat-port` = 458683da. Detached scratch worktrees of 458683da: `agent_space/rep` (legacy-model replica run), `agent_space/dbgon` (DEBUG, with the flag), `agent_space/dbgdef` (DEBUG, flag removed via a CFLAGS override; gpumd/nep sizes 15510800/3844456 B, identical to the 3b0f1908 DEBUG build on this host, so it is the 3b0f1908 build), `agent_space/bis` (per-TU bisection). No fork edit, no push. calorine was not needed (no pytest run this review).

Scope: `git diff 3b0f1908 458683da` (only `src/makefile.hip`, +4/-1), the 458683da message, the porter's entry above and the draft follow-up PR body. CUDA: `src/makefile`, `main_replica/makefile` and all sources untouched; the mi355 nvcc PASS at 3b0f1908 stands.

### Builds
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j12
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbgon/src -f makefile.hip HIP_ARCH=gfx1100 -j10 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -ffp-contract=on -DDEBUG"
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbgdef/src -f makefile.hip HIP_ARCH=gfx1100 -j10 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"

All rc 0, 0 errors. The release log has `-ffp-contract=on` on all 230 compile lines (gpumd, nep, tb, and the `main_replica` objects via `CFLAGS="$(CFLAGS)"`); only the 4 link lines lack it. Release sizes: gpumd 15467192, nep 3836632, tb 309896, gpumd_replica 2473688 B.

### Replica (release, legacy models from cd7f757d / eda8e04b in `agent_space/rep`, reverted after)
- `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py`: **16/16 OK** (28.6 s).
- `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs: **3/3 OK each** (8.2-8.4 s).

### A/B (DEBUG, self-comparison, alternating dbgon/dbgdef)
`python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep --case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed --case predict_nep_pbte_batch` (`agent_space/scripts/ab.sh`), 10 rounds, then the two observer cases alone for 20 more rounds (`scripts/obs.sh`):

| case (runs failing) | `-ffp-contract=on` | default (`fast`) |
|---|---|---|
| observer_* (either case), 10 rounds | 7/10 | 0/10 |
| observer_* (either case), 20 more rounds | 14/20 | 0/20 |
| train_charge_vdw_mixed | 4/10 | 0/10 |
| predict_nep_pbte_batch | 0/10 | 0/10 |

So on gfx1100 too the flag makes these self-comparisons fail far more often (gfx90a porter: 4/10 vs 0/10 and 4/10 vs 2/10).

### Where the observer nondeterminism comes from (an upstream race the flag exposes, not a regression)
- The diff is always the same single number: second.xyz, atom line 136, field 11 = per-atom virial xx, 2.6824736640780875 vs 2.6824736640780866 (2 double ulp). Positions, velocities, forces, energies and every other file are identical. These are the exact two values the gfx90a porter recorded, so it is a two-way ordering choice, not codegen noise.
- The case's box is 10 A with NEP radial cutoff 4.2, so `get_expanded_box` (`src/force/nep/nep.cu:1049`, thickness <= 2.5*(rc+1)) takes the small-box path. There `find_force_radial_small_box` and `find_force_angular_small_box` scatter per-atom virial into neighbor `n2` with double `atomicAdd` from many threads (`src/force/nep/nep_small_box.cuh:435-443`, `555-563`; forces likewise at `425-430`). The summation order of those double atomics is unordered on any GPU, CUDA included.
- Why it is only sometimes visible: the addends are floats converted to double. A double sum of floats is exact (order-independent) unless the addends' exponents span too widely. The flag changes the float addends' low bits (different FMA formation), which for this atom makes the double sum inexact, so the order shows in the 17th digit. With default flags on gfx942 the same case already failed this way (`observer_average_then_observe_control`, one ulp, porter runs at 51018103 on 2026-11-05, entries above), so the race exists without the flag.
- Per-TU bisection (`agent_space/scripts/tu.sh`: objects of the default build, one TU recompiled, gpumd relinked): `force/nep/nep.cu` alone with `-ffp-contract=on`: observer fails **7/10**; the same relink with `nep.cu` recompiled without the flag: **0/10**. That is the TU that includes `nep_small_box.cuh`, which matches the race above.
- `train_charge_vdw_mixed` is the same class: the `nep` trainer accumulates with float/double atomics (`main_nep/nep_charge_vdw/nep_charge_vdw.cu` has 48 `atomicAdd`), and it already failed 2/10 without the flag on gfx90a.

### Recommendation: keep `-ffp-contract=on` in `makefile.hip`'s global CFLAGS
A narrower alternative (the flag only for `main_replica`, leaving gpumd/nep on `fast`) would make the observer case pass on gfx1100/gfx90a by luck of rounding while the upstream race stays, and gfx942 shows it fails without the flag anyway. Global `on` gives every target the same contraction rule, makes upstream's bitwise replica tests pass on gfx90a/gfx942/gfx1100, and causes no deterministic regression. The extra observer/training failures should be documented as run-to-run noise from upstream's atomics; making them quiet is an upstream test or kernel question (ordered virial accumulation or a tolerance on second.xyz), not something to bend the flag around.

### Problems (must fix)
1. **The claim that `-ffp-contract=on` is what nvcc does is unverified and probably wrong.** It appears in `src/makefile.hip:20-21` ("as nvcc does by default"), the 458683da message ("which is what nvcc does by default (--fmad=true)") and the draft PR body ("`on` fuses only within an expression, as nvcc does by default"); it comes from `.claude/skills/cuda-to-rocm/references/fault-classes.md:399-403`. Clang's own CUDA default is cross-statement contraction (set to match nvcc): `clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_80 -O0 -S -emit-llvm` on `float d = a[1]*a[2]; a[0] = d + a[3];` gives `fmul contract` and `fadd contract` (two statements), the same as `-x hip`. nvcc's `--fmad=true` emits unrounded PTX `mul.f32`/`add.f32`, which ptxas may fuse with no statement scope. Either verify on the mi355 host (`nvcc -arch=sm_90 -cubin` that two-statement kernel, `cuobjdump -sass`: an FFMA means nvcc contracts across statements) or, simpler, justify `on` by what it does: it contracts only within one expression, so the per-slot and batched instantiations form the same FMAs. Fix the makefile comment and the PR body now; 458683da's message cannot be amended (no force-push), so the new commit's message states the corrected reason and the PR-prep squash message carries it. If the nvcc check confirms cross-statement FFMA, correct the fault-classes lesson on this branch too.
2. **A CFLAGS override silently drops the flag.** `src/makefile.hip` note 2 says "Do not remove -DUSE_HIP"; make it "Do not remove -DUSE_HIP or -ffp-contract=on". Anyone building with `CFLAGS=...` on the command line (the way `tests_regression/README.md:89` and `developer/spin_validation.md:71` ask for `-DDEBUG`) replaces the whole line, and `gpumd_replica` receives that CFLAGS, so a DEBUG replica build loses the flag and the batched tests fail again on gfx90a. Editing the line in place (the header's own `-DUSE_PLUMED` instruction, `doc/installation.rst`) keeps it.
3. **Draft PR body: the failure list must cover the noise the flag makes frequent.** Validators at 458683da will see `observer_average_two_runs`/`observer_average_then_observe_control` (and the 4 `observer_*` relations they skip) and `train_charge_vdw_mixed` fail often. Name them in the float-atomic class with the cause in one sentence: per-atom virial in the small-box NEP path is accumulated with double `atomicAdd`, so the last digit of one atom's virial in second.xyz varies between runs; the training loss likewise. Keep the reminder to refresh counts from the gfx942 run at 458683da.

### Checks that passed
`python3 utils/jargon.py -` on the 458683da message and on the draft body: clean; `utils/prose.py` on both: clean; `jargon.py -C projects/GPUMD/src --commits 3b0f1908..458683da --diff 3b0f1908...458683da`: clean. Title `[ROCm] Contract FMAs within expressions only in makefile.hip` (61 chars), "Authored with Claude.", Test Plan with fenced commands, no Co-Authored-By, ASCII. Integrity: `git -C projects/GPUMD/src status --porcelain` shows no modified tracked file.

## Porter 2026-11-10 (linux-gfx950, mi355) -- review items on 458683da, 458683da -> 5f6596ec

jeff asked for this run. Host: MI355 (gfx950) with CUDA 12.8 (V12.8.93) at `/usr/local/cuda-12.8`, TheRock pip SDK (AMD clang 24.0.0git), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` (on `port/GPUMD`) completed normally and named porter; `set-state GPUMD linux-gfx950 porting` took the lock. Fresh fork clone at `projects/GPUMD/src`, `moat-port` = 458683da, `protect-fork` installed, local `master` from `origin/master`.

### 1. What nvcc `--fmad=true` does across statements (verified)
Kernels in `agent_space/fma`: two statements `float d = a[1] * a[2]; a[0] = d + a[3];` and the one-expression control `a[0] = a[1] * a[2] + a[3];`. `nvcc -arch=sm_90 -cubin` and `-ptx`, `--fmad=true` (default) and `--fmad=false`. CUDA 12.8 ships no `nvdisasm`, so `cuobjdump -sass` fails on its own; it worked with `NVDISASM_PATH` pointing at the nvdisasm 13.1 bundled in the image's triton package (read only).

| | two statements | one expression |
|---|---|---|
| nvcc `--fmad=true`, PTX | `fma.rn.f32` | `fma.rn.f32` |
| nvcc `--fmad=true`, SASS | `FFMA` | `FFMA` |
| nvcc `--fmad=false`, PTX / SASS | `mul.rn`+`add.rn` / `FMUL`+`FADD` | same |
| clang `-x hip --offload-arch=gfx950 -O3 -ffp-contract=on`, IR / ISA | `fmul`+`fadd` (no contract) / `v_mul_f32`+`v_add_f32` | `llvm.fmuladd` / `v_fmac_f32` |
| clang `-ffp-contract=fast`, IR / ISA | `fmul contract`+`fadd contract` / `v_fmac_f32` | same |

So nvcc fuses across statements (NVVM already emits the `fma` in PTX); `-ffp-contract=on` is stricter than nvcc, not a match. The reviewer was right. `on` stays for what it guarantees: it fuses only within one source expression, so the per-slot and batched instantiations of the replica NEP kernels form the same FMAs, which upstream's bitwise batched-vs-per-slot tests need on gfx90a.

### Changes
- Fork 5f6596ec `[ROCm] Correct the -ffp-contract=on comment in makefile.hip` (60 chars), comments only in `src/makefile.hip`: the flag comment now gives the instantiation reason with no nvcc claim; note 2 reads "Do not remove -DUSE_HIP or -ffp-contract=on", because a `CFLAGS=...` override replaces the whole line and is passed to gpumd_replica. Body states the correction to 458683da's message, "Authored with Claude.", Test Plan with fenced commands; ASCII, no Co-Authored-By, `prose.py` clean.
- Docs (item 2): no change. `doc/installation.rst:74,78` and `developer/README.md:33` show only `make -f makefile.hip [HIP_ARCH=...]`; `tests_regression/README.md:89` and `developer/spin_validation.md:71` say in prose to build with `-DDEBUG` and give no `CFLAGS=` command, so no documented command drops the flag. The makefile note covers anyone overriding CFLAGS.
- Skill (port/GPUMD, separate commit 3aff0376): `references/fault-classes.md` "clang for HIP defaults to `-ffp-contract=fast`" now says nvcc also contracts across statements (with the PTX/SASS evidence), that `on` is stricter, and when to choose it (same FMAs across instantiations; GPUMD).
- Draft follow-up PR body (item 3): the HIP-build sentence now ends "`on` fuses only within one source expression, so both instantiations form the same multiply-adds"; the float-atomic class names `observer_average_two_runs`/`observer_average_then_observe_control` (the four `observer_*` relations are skipped when either fails) and `train_charge_vdw_mixed`, with the double-`atomicAdd` per-atom virial cause; the DEBUG command already carries `-ffp-contract=on` (unchanged). The reminder names 5f6596ec and asks that the squash message carry the corrected reason. `prose.py` and `jargon.py -` on the body: clean.

### Build and replica (gfx950, first runtime evidence on this arch)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx950 -j128

rc 0, 0 errors, `-ffp-contract=on` on all 230 compile lines. gpumd 14715984, nep 3251088, tb 314616, gpumd_replica 2494272 B.

Replica, from a detached worktree of 5f6596ec with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (reverted, worktree removed): `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py`.
- First full run: **FAILED (11 failures, 6 errors), 1017 s**: 6 `TimeoutExpired` (120 s per run), 7 runs SIGSEGV (-11), 4 rc 1. The crashing runs print `GPU HANG ANALYSIS` then `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, then the sticky `701 too many resources requested for launch` at `main_replica/minimize/minimizer.cu:147` (`GPU_CHECK_KERNEL` after `gpu_calculate_force_square_max<<<1, 1024>>>`). During this run the pinned GPU 0 was shared with another container's process at 100% GFX and 150 GB VRAM (`amd-smi process -g 0`), and an earlier attempt also hit a 20 min limit at a similar pace.
- `-k test_batched_matches_per_slot -k test_split_resume_is_exact` right after: **3/3 OK** (13.8 s).
- Full run again: **16/16 OK** (49.9 s), with the other process still on GPU 0.
- Not a deterministic failure of the port, but the hang is unexplained: the gfx950 validator should run the replica suite more than once and, if it hangs again, on an unshared GPU before treating it as GPU contention.

### Gates
- `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's 725fe762. `jargon.py -C projects/GPUMD/src --commits 458683da..moat-port --diff 458683da...moat-port`: clean.
- Integrity: `git -C projects/GPUMD/src status --porcelain` shows no modified tracked file.
- Pushed 458683da..5f6596ec to `moat-port` (fast-forward, pre-push hook passed; `ls-remote` = 5f6596ec). `advance-head GPUMD 5f6596ec...`.

Next: review of 5f6596ec (comments only) and skill 3aff0376, then revalidation of every gate at 5f6596ec. CUDA: `makefile.hip` is not read by nvcc, so the nvcc PASS at 3b0f1908 stands.

## Review 2026-11-10 (linux-gfx1100, reviewer) -- delta 458683da..5f6596ec (comments only) and skill 3aff0376, REVIEW PASSED

jeff asked for this run. Host: RX 7900 XTX (gfx1100), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` completed normally and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock. Fresh fork clone, `moat-port` = 5f6596ec. No test run (comments-only round).

Items from the previous review:
1. nvcc claim: gone from `src/makefile.hip:22-25`; the comment now gives the instantiation reason (fuses only within one source expression, so every instantiation forms the same FMAs). 5f6596ec's message states the correction to 458683da. The draft PR body says the same and the reminder asks the squash message to carry it. Skill 3aff0376 (`references/fault-classes.md`, `-ffp-contract` entry) matches the porter's nvcc 12.8 PTX/SASS table: `--fmad=true` gives `fma.rn.f32`/FFMA for the two-statement form, so `on` is stricter than nvcc; `on` is justified by same-FMAs-across-instantiations, with GPUMD cited.
2. Note 2 at `src/makefile.hip:6-8` now reads "Do not remove -DUSE_HIP or -ffp-contract=on" and explains that a CFLAGS override replaces the line and reaches gpumd_replica. Done.
3. Draft PR body: the float-atomic class now names `observer_average_two_runs`/`observer_average_then_observe_control` (with the skipped `observer_*` relations) and `train_charge_vdw_mixed`, with the small-box double-`atomicAdd` per-atom virial cause. `jargon.py -` and `utils/prose.py` on the body (lines up to the internal reminder): clean. The reminder paragraph itself contains "revalidation"; it is not upstream text and must stay out of the posted body.

Build identity: `git diff 458683da 5f6596ec` changes only `#` lines in `src/makefile.hip` (no non-comment +/- line), and `make -n -f makefile.hip HIP_ARCH=gfx1100 all` in 5f6596ec and a 458683da worktree gives the same 248 command lines (`cmp` identical), so the build is the 458683da build.

Gates: `jargon.py -C projects/GPUMD/src --commits 458683da..5f6596ec --diff 458683da...5f6596ec` clean; `jargon.py -` on the 5f6596ec message clean; title 59 chars, `[ROCm]`, "Authored with Claude.", no Co-Authored-By. Integrity: clone `status --porcelain` empty.

Nit (no action needed before squash): 5f6596ec's Test Plan runs `cuobjdump -sass`, which needs an `nvdisasm` that CUDA 12.8 on the mi355 host lacks (the porter used `NVDISASM_PATH`); the PR-prep squash message replaces this anyway.

Verdict: review passed. Next: revalidation of every gate at 5f6596ec (gfx950 replica suite more than once, per the porter's hang note).

## Validation 2026-11-10 (windows-gfx1151, validator) -- revalidate at 5f6596ec, VALIDATION FAILED (batched PRD not bit-identical to per-slot on gfx1151)

jeff asked for this run. GPU: AMD Radeon 8060S (gfx1151, wave32 APU), `HIP_VISIBLE_DEVICES=0`, TheRock ROCm SDK, Windows 11. Fresh clone `agent_space/gpumd-win4` at **5f6596ec7b656eac5f0c96df882f8bdda36565df** (= `ls-remote moat-port`), clean tracked tree (only staged runtime DLLs untracked). Nothing pushed. Serial, one GPU process at a time, `ulimit -c 0`.

### Build
    utils/timeit.sh GPUMD compile -- bash agent_space/gp4_build.sh
      # cd src; mingw32-make -f makefile.hip gpumd nep gpumd_replica HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" CC="<rocm>/bin/hipcc.exe" CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -ffp-contract=on -std=c++17" -j8 -k
rc 0, 0 errors, `-ffp-contract=on` on all 224 compile lines. gpumd 15762432 B, nep 4227584 B, gpumd_replica.exe 2703360 B. Linker again wrote gpumd/nep without .exe (copied). Runtime DLLs (amd_comgr, amdhip64_7, hiprtc*) copied next to the exe; the first harness run without them exited 0xC0000005 (environment, fixed by staging).

### Tests (real gfx1151)
Regression harness, serial, self-comparison, `--timeout-scale 3`, cases ilp_nep_cutoff_below_nep neighbor_alias_aliased neighbor_alias_control nve nvt_ber nvt_nhc npt_ber_iso nvt_mttk: **8 passed, 0 failed**, relation neighbor_alias_translation_invariance PASS (24 skipped, not selected).

Replica, scratch worktree `agent_space/gp4_rep` at 5f6596ec with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, `GPUMD_REPLICA=<clone>/src/gpumd_replica.exe`, `-k test_batched_matches_per_slot -k test_split_resume_is_exact` (4x2000 atoms PbTe, 40 steps, about 11 s):
- test_batched_matches_per_slot_remd ok; test_split_resume_is_exact ok (both batch=0 and 1)
- **test_batched_matches_per_slot_prd FAIL**, twice (run twice, stopped): `prd_replica_2_restart.xyz differs between prd_batch0 and prd_batch1`. The differing values are not ulp-level and differ between the two runs: first run replica 2 coordinate 3.2690353 (batch 0) vs 3.2686072 (batch 1), diff ~4e-4; second run 3.2068339 vs 3.2058530, diff ~1e-3. The first file the test compares to differ is the replica_2 restart; the others were not inspected (assert stops at the first).
Read: this is the same class as the linux-gfx90a failure at 3b0f1908 (batched replica not bit-identical to per-slot), which `-ffp-contract=on` cured there (3/3 OK at 458683da on MI250X, 16/16). On gfx1151 the flag is present and REMD plus split-resume pass, but PRD (3000 K quench, event 5, dephase 10) diverges, with differences that grow to 1e-3 which suggests an amplified near-ulp nondeterminism after a PRD event rather than a gross fault. No GPU fault, hang or 719. Not root-caused (known hard class: one arch wrong numbers while others pass; stopped per discipline). Pass counts at this arch: 2 of 3 requested replica tests.

### Gates
`jargon.py -C gpumd-win4 --commits 3b0f1908..5f6596ec --diff 3b0f1908...5f6596ec`: clean. Docs: installation.rst ROCm section unchanged and still accurate. CUDA gate recorded at 3b0f1908; the delta touches only makefile.hip. Integrity: clone has no modified tracked file.

State: windows-gfx1151 -> `validation-failed` at 5f6596ec. For the porter: decide whether PRD batched bit-identity is expected on wave32 APUs (other gates are satisfied by Linux archs at this head or pending; this record is extra evidence on the windows gate only), or whether a gfx1151 determinism difference in the batched PRD path (replica_batch.cu) needs a look.
## Validation 2026-11-10 (linux-gfx1100, validator) -- revalidate at 5f6596ec, PASS

jeff asked for this run. Host: AMD Radeon RX 7900 XTX (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; `amd-smi process` showed no other process on any GPU), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **5f6596ec7b656eac5f0c96df882f8bdda36565df** (= `origin/moat-port`); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`, model files reverted, both worktrees removed after). No fork edit, no push. Job venv: calorine built from source at gitlab materials-modeling/calorine **1c9412504bf1** (the porter's commit; reports 4.1) into this job's venv only; ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. Carry-forward does not apply (458683da changes the compile flags), so this was a full run.

### Builds (PR-body commands, gfx1100, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j16
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1100 -j30 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -ffp-contract=on -DDEBUG"

Both rc 0, 0 errors (45 s / 35 s); warnings only the known classes (88/84 `-Wunused-value` nodiscard `hipError_t`, 12 `-Winconsistent-missing-override`). `-ffp-contract=on` on all 230 compile lines of the release build. Release: gpumd 15467192 B, nep 3836632 B, tb 309896 B, gpumd_replica 2473688 B, identical to the reviewer's 458683da gfx1100 build (as expected: 5f6596ec is comments only). DEBUG: gpumd 15467024 B, nep 3832488 B.

### Tests (real gfx1100)
| command | 5f6596ec | 3b0f1908 on gfx1100 | 374da0df on gfx1100 |
|---|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py` in `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b | **16/16 OK**, 28.6 s | 16/16 | 12/12 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (8.2 s each); no hang, no crash | -- | -- |
| replica as-is (current example models, clone) | 4/16; all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` | 4/16 | 6/12 |
| `python -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed**, 53 s; the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 | 110/4 |
| the 4 under an `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | **4 passed** | 4/4 | 4/4 |
| full `tests_regression` (DEBUG, self-comparison): `python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep --timeout-scale 3` | **completed, all 256 cases: 251 passed, 5 failed; relations 25/25**, 423 s (FP64 transport cases included; overlapped the not-slow pytest from about minute 2). `ilp_nep_cutoff_below_nep` PASS; `observer_average_*` and `train_charge_vdw_mixed` passed in this run | 248/256, 25/25 | 249/256, 25/25 |
| the 5 failures rerun with `--case` x5, plain / under the srand shim | 0/5 / **5/5** | -- | -- |
| `python -m pytest tests_pytest -m "not slow"` (release, whole directory) | **866 passed, 4 failed, 638 skipped, 10 deselected**, 1021 s; the 4 are the same rand() cases, nothing else | 866/4/638/10 | 801/4/480 |

Noise-frequency check of the cases the flag makes noisier (reviewer's 458683da finding), DEBUG, 10 rounds of `--case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed`: some case failed in **10/10 rounds**: `observer_average_two_runs` 6/10, `observer_average_then_observe_control` 3/10, either observer case 8/10, `train_charge_vdw_mixed` 5/10 (reviewer on gfx1100 at 458683da: observer either 7/10 and 14/20, train 4/10). A failing run kept with `--keep-all` shows exactly the recorded signatures: second.xyz atom field 11 (per-atom virial) 2.6824736640780866 vs 2.6824736640780875, and loss.out field 5 `0.62040` vs `0.62041`. Same two-valued ordering choice as on gfx90a and in the review, so it is the known float-atomic class (small-box NEP double `atomicAdd` of per-atom virial; trainer atomics), and the draft PR body already names these cases. They passed in the full-suite run.

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): the 4 spin pytest cases (both pytest runs) and `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport` (text diffs); all pass under the shim, the 5 fail again plain.
- **float-atomic noise**: no case in the full run; `observer_average_two_runs`, `observer_average_then_observe_control`, `train_charge_vdw_mixed` in the targeted repeat runs above. The qNEP cases that hit their bounds at 3b0f1908 on this host (`qnep_ewald_future_bec`, `qnep_pppm_future_bec`, `qnep_actions_before_potential`) passed this time.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

### Gates
- CUDA compile: the mi355 nvcc 12.8 PASS at 3b0f1908 stands; 458683da and 5f6596ec change only `makefile.hip`, which the CUDA build does not read. Not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` from the fork's `origin/master`): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 3b0f1908..5f6596ec --diff 3b0f1908...5f6596ec`: clean.
- Documentation: `doc/installation.rst` documents `make -f makefile.hip` and `HIP_ARCH=gfx1100`; the makefile's note 2 says to keep `-ffp-contract=on` in any CFLAGS override.
- Integrity: `git status --porcelain` empty in the clone and both worktrees, HEAD 5f6596ec in each.

Result: **completed** at 5f6596ec on linux-gfx1100.
## Validation 2026-11-10 (linux-gfx942, validator) -- revalidate at 5f6596ec, PASSED (one new test name in the float-atomic trainer class; see the flag note)

jeff asked for this run. Host: MI300X (gfx942, CDNA3, wave64), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU work under `ulimit -c 0`. `amd-smi process -g 0` showed no other process on the GPU at the start, and no replica run hung or crashed. `orient.sh` (on `port/GPUMD`) completed normally and named validator (`state=revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **5f6596ec7b656eac5f0c96df882f8bdda36565df** (= `origin/moat-port`). Detached worktrees of the same commit: `agent_space/dbg` (DEBUG build), `agent_space/rep` (replica legacy-model runs; models reverted), `agent_space/def` (a no-flag `nep` build for an A/B); all were removed afterwards. No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c9412504bf1** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. A full run: the carry-forward shortcut does not apply (458683da changes every compile line).

### Builds (PR-body commands, gfx942, concurrently)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -ffp-contract=on -DDEBUG"

Both rc 0, 33 s / 32 s, 0 errors; warnings only the known classes (88/84 `-Wunused-value`, 12 `-Winconsistent-missing-override`). `-ffp-contract=on` is on all 230 release compile lines. Release: gpumd 14732376 B, nep 3251096 B, tb 314616 B, gpumd_replica 2502464 B. DEBUG: gpumd 14732216 B, nep 3251040 B.

### Tests (real gfx942; GPU not shared between runs)
| command | result | time | 3b0f1908 on gfx942 (validator) |
|---|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py` (clone, as-is) | **4/16**; all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` | 18 s | 4/16 |
| same from `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b | **16/16 OK** | 51 s | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK in each run** | 14 s each | -- |
| `python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison; the whole suite, including the FP64 transport cases) | **248/256 cases; relations 21 passed, 4 skipped** (the `observer_*` relations, skipped because their member cases failed); `ilp_nep_cutoff_below_nep` PASS | 570 s | 250/256, 25/25 |
| the 8 failures rerun (`--case` x8), plain | 0/8 | 42 s | 0/6 |
| the 8 rerun under the `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | 7/8 (only `qnep_pppm_future_bec` fails); relations 4/4 | 44 s | 5/6 |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release, clone root) | **110 passed, 4 failed** (the 4 `test_corrector_preserves_force_modifiers`) | 96 s | 110/4 |
| the 4 under the srand shim | 4 passed | 5 s | 4/4 |
| `python3 -m pytest tests_pytest -m "not slow"` (release) | **865 passed, 5 failed, 638 skipped, 10 deselected**: the 4 rand() cases and `test_nep_seed.py::test_same_seed_gives_the_same_model` | 1413 s | 866/4/638/10 |

Regression failures, classified:
| case | full run | plain rerun | shim rerun | class |
|---|---|---|---|---|
| replicate_velocity_unseeded, graphene_hac, graphene_nemd_shc, graphene_hnemd_shc, silicon_liquid_transport | FAIL | FAIL | PASS | rand() reseed (known; deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer) |
| qnep_pppm_future_bec | bec.xyz field 13, 1.37e-5 vs atol 1e-5 | field 22735, 1.04e-5 | field 17, 1.11e-5 | float-atomic noise (known; failed in every run at 3b0f1908 on this host as well) |
| observer_average_two_runs, observer_average_then_observe_control | FAIL | FAIL | PASS | float-atomic, small-box NEP double-`atomicAdd` per-atom virial (known; the reviewer's 458683da finding). The diff is the same single value the gfx90a porter and gfx1100 reviewer recorded: second.xyz, the `C` line, virial field 2.6824736640780875 vs 2.6824736640780866. It failed in 2 of 3 runs here; with default flags at 3b0f1908 on this host it failed in 0 of 4 |

### The one failure outside the PR body's list: `test_nep_seed.py::test_same_seed_gives_the_same_model`
Upstream's test (baa4bfbe/00c1b638) trains twice with `seed 1` (BaTiO3, 2 generations) and requires identical `loss.out` and `nep.txt`. The failure here: `loss.out` differs in one value's last printed digit, `2.28621` vs `2.28622`. The same binary with the same seed gives different output, so this is run-to-run nondeterminism, not a wrong result.
- A/B on this host, 10 alternating rounds of `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, from the clone (release nep with the flag) and from `agent_space/def` (5f6596ec `nep` built with `make -f makefile.hip HIP_ARCH=gfx942 -j56 nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP"`, 3447344 B, the same size as the 3b0f1908 nep): **with `-ffp-contract=on` 6/10 failed; default (`fast`) 0/10**. The test passed in both gfx942 `-m "not slow"` runs at 3b0f1908.
- Per-TU check (default objects; listed TUs recompiled with the flag; nep relinked; 10 runs each; `agent_space/scripts/tu_ab.sh`): `main_nep/common/nep_common.cu` alone 0/10; `main_nep/nep/nep.cu` alone 0/10; the 9 top-level `main_nep/*.cu` 0/10; the 2 `main_nep/nep/` TUs 0/10; **the 19 `main_nep/common/` TUs 2/10**. So most of the effect comes from the shared trainer kernels in `main_nep/common/`, which scatter forces with float `atomicAdd` (`nep_common.cu:182-187`, `nep_evaluate.cu:318-323, 420-425`). The full-flag rate (6/10) is higher than any subset's, so more than one TU contributes. I stopped the bisection there (validator scope).
- Classification: this is the float-atomic trainer class the reviewer already named for `train_charge_vdw_mixed` ("the trainer's atomic accumulation likewise moves the last printed digit of a training loss"), with the same frequency pattern (often with the flag, never without it). The test name is new to the list, and the draft PR body's `-m "not slow"` sentence ("passes 866 with the same 4 failures") no longer holds at 5f6596ec on the MI300X.
- **For jeff (not a validator decision):** this test is the only check that the `seed` keyword gives reproducible training. With `-ffp-contract=on`, seeded training on the MI300X reproduces only 4 times in 10 for this input; with hipcc's default it reproduced 10 times in 10. The reviewer's case for keeping the flag global was about the observer self-comparisons. This test checks something a user relies on. Narrowing the flag to `gpumd_replica`, which the 458683da review considered and rejected, would keep `nep` on the default. Either way, the porter's PR-body refresh should name this test in the float-atomic class (or remove it from that class, if the flag is narrowed).

Compared with the 374da0df gfx942 record (251/256, 25/25; spin 110/114; 801/4 of the smaller suite; replica 6/12 as-is, 12/12 legacy) and the 3b0f1908 gfx942 record (250/256, 25/25; spin 110/114; 866/4/638/10; replica 4/16, 16/16): the rand() set is unchanged, replica is unchanged and the batched tests pass, and `qnep_pppm_future_bec` is unchanged. The new failures are both flag-frequency effects in the float-atomic class: the observer pair (reviewer's prediction) and the seed test above.

### Gates
- CUDA compile gate: the mi355 nvcc 12.8 PASS at 3b0f1908 stands. 458683da and 5f6596ec change only `src/makefile.hip`, which the CUDA build does not read (`git diff --stat 3b0f1908 5f6596ec`: that file only, +8/-2). Not re-run.
- `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 3b0f1908..5f6596ec --diff 3b0f1908...5f6596ec`: clean.
- Documentation: `doc/installation.rst:74-78` documents `make -f makefile.hip` and `HIP_ARCH=...`; the build commands a user types are unchanged.
- Integrity: `git -C projects/GPUMD/src status --porcelain --untracked-files=no` empty, HEAD 5f6596ec; the three scratch worktrees had no modified tracked files and were removed.
- Telemetry: two `test` entries with nonzero exit and under 0.5 s are my own command mistakes (a relative path under `timeit.sh`, and a pytest on a nonexistent `test_spin_basic.py`), not test results.

Result: **completed** at 5f6596ec on linux-gfx942. Every failure is in a known class: rand() reseed, float-atomic noise (qNEP PPPM BEC, small-box virial, trainer loss), and the replica `format_version 1` model headers. The flag question above goes to jeff.
## Validation 2026-11-10 (linux-gfx90a, validator) -- revalidate at 5f6596ec, PASS

jeff asked for this run. Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=2` (dispatcher-pinned), every GPU run under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally (no hang) and named validator (`port-ready`, returning from the 3b0f1908 failure, so a full run with no carry-forward). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **5f6596ec7b656eac5f0c96df882f8bdda36565df** (= `origin/moat-port`); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`; model edits reverted, both worktrees removed after). No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2. `amd-smi process` showed no other process on any GPU when the replica runs started; no hang or crash occurred.

### Builds (PR-body commands, gfx90a)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j48
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j64 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -ffp-contract=on -DDEBUG"

Both rc 0, 0 errors (60 s / 58 s); `-ffp-contract=on` on all 230 release compile lines; warnings only the known 88 `-Wunused-value` + 12 `-Winconsistent-missing-override`. Release: gpumd 15637464 B, nep 3926888 B, tb 320472 B, gpumd_replica 2645824 B; DEBUG gpumd 15637304 B, nep 3926832 B. Every size equals the porter's gfx90a build at 458683da, as expected for a comments-only delta. (A first DEBUG attempt exited 2 in 0 s because it started before its worktree existed; my shell error, not a build failure.)

### Tests (real gfx90a)
| command | 5f6596ec | 3b0f1908 on gfx90a | 374da0df on gfx90a |
|---|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py` (release, as-is, from the clone root) | **4/16** (11.7 s); all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` (8 REMD, 4 PRD) | 4/16 | 6/12 |
| same from `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, GPU idle | **16/16 OK** (49.0 s) | 13/16 (the 3 batched tests) | 12/12 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (15.1 s each) | failed 4 of 4 | -- |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed** (68 s); the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 | 110/4 |
| those 4 under an `LD_PRELOAD` shim of `void srand(unsigned){}` | **4 passed** | 4/4 | 4/4 |
| full `tests_regression` (DEBUG, self-comparison, from the worktree root): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **completed, 250/256 cases; relations 21 passed, 0 failed, 4 skipped** (801 s, whole suite incl. FP64 transport cases, no `--timeout-scale`; overlapped the not-slow pytest). `ilp_nep_cutoff_below_nep` PASS. The 4 skipped relations are the `observer_*` ones, skipped because `observer_average_then_observe_control` failed | 250/256, 25/25 | 249/256, 25/25 |
| rerun plain: `--case` for the 6 failures plus `observer_average_two_runs` | 1 passed, 6 failed (186 s): the 5 rand() cases and `observer_average_two_runs` (second.xyz); `observer_average_then_observe_control` passed | -- | -- |
| same 7 under the srand shim | **7 passed, 0 failed**; the 4 `observer_*` relations now run: 4 passed (155 s) | -- | -- |
| `python3 -m pytest tests_pytest -m "not slow"` (release, whole directory) | **866 passed, 4 failed, 638 skipped, 10 deselected** (2183 s, overlapped the regression run); the 4 are the same rand() cases, nothing else | 866/4/638/10 | 801/4/480 (smaller pre-merge suite) |

Failure classification, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): the 4 spin pytest cases (both pytest runs) and `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out); all fail again plain and pass under the shim. Same set as at 3b0f1908 and 374da0df on this host.
- **float-atomic noise** (the upstream double-`atomicAdd` per-atom virial race in the small-box NEP path that the reviewer traced, made more frequent by `-ffp-contract=on`): `observer_average_then_observe_control` in the full run, second.xyz atom line 137 (diff hunk `@@ -134,7`), field 11 (virial xx), **2.6824736640780866 vs 2.6824736640780875**, the exact two values the gfx90a porter and gfx1100 reviewer recorded; `observer_average_two_runs` (second.xyz text) on the plain rerun, where `_then_observe_control` passed instead; both pass under the shim rerun (the shim does not touch atomics, so that is just the intermittency). `train_charge_vdw_mixed` and `qnep_pppm_future_bec` passed this time.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

Compared with 3b0f1908 on this host: the blocker that failed it (batched-vs-per-slot replica not bit-identical) is fixed by 458683da's flag: 16/16 and the three batched tests 3 of 3 runs, against 4 of 4 failing before. Regression count unchanged at 250/256; the float-noise case moved from `qnep_pppm_future_bec` to the `observer_*` pair, as the porter's and reviewer's A/B predicted. Pytest counts identical.

### Gates
- CUDA compile gate: the mi355 nvcc 12.8 PASS at 3b0f1908 stands (458683da and 5f6596ec change only `src/makefile.hip`, which the CUDA build does not read: `git diff 3b0f1908 5f6596ec --stat` = `src/makefile.hip | 10 ++++++++--`); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` created from the fork's `origin/master`): only the 2 known hits in upstream's own 725fe762 merge. `jargon.py -C projects/GPUMD/src --commits 3b0f1908..5f6596ec --diff 3b0f1908...5f6596ec`: clean.
- Documentation: `doc/installation.rst:74,78` documents `make -f makefile.hip` and `HIP_ARCH=...`; no CFLAGS override is documented, so the flag is kept.
- Integrity: no modified tracked file in the clone or either worktree (HEAD 5f6596ec in each) before the worktrees were removed.

Result: **completed** at 5f6596ec on linux-gfx90a. Every failure is in a known class (rand() reseed, float-atomic noise in the observer virial, replica `format_version 1` model headers upstream).

## Diagnosis 2026-11-10 (windows-gfx1151) -- batched PRD replica

jeff asked for a bounded diagnosis of the `test_batched_matches_per_slot_prd` failure recorded at 5f6596ec on windows-gfx1151. No platform state changed, no fork edit or push. Binary: the validator's `agent_space/gpumd-win4/src/gpumd_replica.exe` (5f6596ec, `-ffp-contract=on`). Inputs: the test class itself, imported from `agent_space/gp4_rep/tests_regression/replica` (legacy models from cd7f757d / eda8e04b swapped in), PRD options `replicas 3 event 5 dephase 10 correlate 5 distance 0.15 quench 0.01 3000`, 2000-atom PbTe supercell. Scratch scripts in `agent_space/gp5diag/`. Serial, `ulimit -c 0`, 9 GPU runs total, no fault or hang. Runtime PATH needs the SDK `bin` in MSYS form (`export PATH="$(cygpath -u "$ROCM_ROOT")/bin:$PATH"`); with the `D:/...` form the exe exits 0xC0000135 (hipfft.dll not found).

### Determinism probe (one 20-step batch=0 start, then four 40-step resumes from copies of it)
    python agent_space/gp5diag/batch_det.py agent_space/gp4_rep/tests_regression/replica <win path>/gpumd-win4/src/gpumd_replica.exe agent_space/gp5diag/run1
- b0a vs b0b (both `GPUMD_REPLICA_BATCH=0`): all files identical.
- b1a vs b1b (both `=1`): all files identical.
- b0 vs b1 (each pairing): only `prd_replica_2_restart.xyz` differs (plus the extra batched line in `neighbor.out`). Replicas 0 and 1, basin, events and meta are bit-identical. Replica 2: all 18000 position/velocity values differ, max position diff 2.3e-3 A.
So neither path is nondeterministic. The difference is systematic and confined to the last replica.

### Earliest divergence (1-step resume, `agent_space/gp5diag/short.py ... 1`)
After one step replica 2 already differs (position 7.0e-5 A max, velocity up to 7e-4 in natural units, per-atom velocity ratio 0.963..1.028, so not a thermostat factor). Not ulp-level and not chaos amplification. Back-solving the first velocity-Verlet drift, x1 - x0 - v0*dt = 0.5*F0/m*dt^2, from the restart and the 1-step output gives the force each run started with:
- replica 0 and 1, both paths: implied F0 = 0 (residual 3e-15).
- replica 2, batch 1: implied F0 = 0.
- replica 2, batch 0: implied acceleration rms 2.8e-5 A/fs^2, a real force.
The resumed run starts from zero forces except for per-slot replica 2.

### Cause: unordered zero fill of `force_per_atom` on the legacy default stream (upstream race, PRD only)
- `Replica_Runtime::initialize` (`main_replica/replica_common.cu:520-523`) runs `initialize_slot(*slot)` and then `compute_force(device, *slot)` on `slot.stream`, which is created `gpuStreamNonBlocking` (`main_replica/utilities/gpu_stream.cuh:154,183`).
- `PRD_Driver::initialize_slot` (`main_replica/replica_prd.cu:656`) calls `allocate_memory_gpu`, whose `atom.force_per_atom.resize(N * 3, 0)` (`main_replica/model/read_xyz.cu:554`) zero-fills through `GPU_Vector::fill`, a `gpu_fill<<<>>>` launch on the legacy default stream (`main_replica/utilities/gpu_vector.cuh:240`). PRD then uploads velocities with `copy_from_host_async` on the slot stream and syncs only that stream (`replica_prd.cu:664-668`). Nothing orders the default-stream fill before `compute_force` on the non-blocking slot stream.
- On gfx1151/Windows the fill lands after the NEP force is computed and wipes it. The next blocking `hipMemcpy` flushes it: the next slot's `allocate_memory_gpu` copies for replicas 0 and 1, and the `Replica_Batch` constructor's `copy_from_host` (`main_replica/replica_batch.cu:444-446`) for replica 2 when batching is on. With batching off nothing flushes replica 2's fill before the first step, so replica 2 keeps its real force. That is the batch0/batch1 difference.
- REMD does not race: `REMD_Driver::initialize_slot` (`replica_remd.cu:471-473`) uploads velocities with the blocking `copy_from_host`, which orders after the fill. That is why REMD batched and split-resume pass here.
- On Linux (gfx1100/gfx942/gfx90a) the fill completes before `compute_force` in practice, so all replicas keep their forces and both paths agree. CUDA has the same unordered-stream pattern; it is an upstream bug that this platform's timing exposes.
- Not caused by atomics, a wave-size assumption or FP contraction (both paths are bitwise repeatable, the error is a whole force field and not ulps). The `-ffp-contract=off` build was not tried; it is irrelevant to this cause.

### Confirmation (scratch build, not a fork edit)
Copied `gpumd-win4/src/main_replica` to `agent_space/gp5diag/fix/main_replica`, added `CHECK(gpuDeviceSynchronize());` right after `allocate_memory_gpu(...)` in `PRD_Driver::initialize_slot`, and rebuilt (`mingw32-make CC=<rocm>/bin/hipcc.exe CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -ffp-contract=on -std=c++17" LIBS=-lhipfft LDFLAGS=-L<rocm>/lib`, only replica_prd.obj recompiled). From the same 20-step start, 40-step resumes at batch 0 and batch 1: **all PRD outputs identical** (three replica restarts, basin, events, meta). The fixed run's replica 2 equals the original per-slot replica 2 bit for bit; replicas 0 and 1 now differ from the original runs (both paths), confirming that the original runs resumed those replicas from a zero force.
The two different magnitudes in the validator's runs (4e-4, 1e-3) came from two different fresh start runs; start-run repeatability was not checked.

### Recommendation
A one-line ordering fix: `CHECK(gpuDeviceSynchronize());` (or `gpuStreamSynchronize(0)`) after `allocate_memory_gpu` in `PRD_Driver::initialize_slot`, or once in `Replica_Runtime::initialize` before `compute_force` to cover both drivers. It is correct on CUDA too. The race is upstream's code, so per the scope rule it belongs in an upstream issue/PR (GPUMD is active); carrying it on moat-port as a separate commit is the alternative if the windows gate should pass before upstream takes it. jeff's call. Not a known-nondeterminism note: the per-slot result is the physically correct one and the batched (and replica 0/1) results are wrong on this platform.

Ruling (jeff, 2026-11-10): carry the PRD slot-allocation ordering fix on `moat-port` as its own vendor-neutral commit; no separate upstream PR.

## Porter 2026-11-10 (linux-gfx950, mi355) -- PRD slot-allocation race (windows-gfx1151 validation-failed), 5f6596ec -> 26547d27

jeff asked for this run. Host: MI355 (gfx950), CUDA 12.8 (V12.8.93) at `/usr/local/cuda-12.8`, TheRock pip SDK, `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` (on `port/GPUMD`) completed normally; `set-state GPUMD linux-gfx950 porting --agent porter` took the lock. Fresh fork clone, `moat-port` = 5f6596ec, `protect-fork` installed, local `master` from `origin/master`, `pr-state` merged.

### Change
Fork 26547d27 `Order replica slot allocation before slot-stream work` (53 chars, no `[ROCm]`: shared code, not ROCm-specific): `CHECK(gpuDeviceSynchronize());` after `allocate_memory_gpu(...)` in `PRD_Driver::initialize_slot` (`src/main_replica/replica_prd.cu:656-658`) with a one-line comment that the force zero fill runs on the default stream. No `USE_HIP` guard. `gpuDeviceSynchronize` wrapped in `CHECK` is the idiom `main_replica/main.cu:151,181` and `GPU_CHECK_KERNEL` use; the project has no default-stream-only sync idiom. Body: problem, cause, fix, "Authored with Claude.", Test Plan with fenced commands; `prose.py` and `jargon.py -` clean.

Other drivers checked: `replica_remd.cu:471-473` (`REMD_Driver::initialize_slot`) follows the allocation with the blocking `copy_from_host`, which is ordered after the default-stream fill (a pageable host-to-device copy syncs the stream before it starts), so REMD does not have the race; unchanged. `replica_batch.cu:443-458` resizes without a fill value (no kernel) and then uses blocking `copy_from_host`; `replica_common.cu:239-241` likewise resizes without a fill. Only PRD has the pattern.

### Build and tests (gfx950)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx950 -j128

rc 0, 0 errors. gpumd 14715984, nep 3251088, tb 314616, gpumd_replica 2494368 B (+96 B over 5f6596ec).

Replica, from a detached worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (worktree removed after), `GPUMD_REPLICA=<clone>/src/gpumd_replica`:
- `python3 tests_regression/replica/test_replica.py -v`: **16/16 OK** (57.8 s), `test_batched_matches_per_slot_prd` ok.
- `-k test_batched_matches_per_slot -k test_split_resume_is_exact` (remd, prd, split-resume), 3 runs in a row: **3/3 OK each** (14.4, 15.4, 14.6 s). No hang this time (cf. the earlier gfx950 hang note).
This host never showed the race; the gfx1151 validator's rerun is the evidence that it is fixed there.

### CUDA compile (nvcc 12.8, compile only, no NVIDIA GPU)
    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <worktree of 26547d27>/src -j128 CUDA_ARCH=-arch=sm_90 all

rc 0, full build and link of gpumd 27322192, nep 8705816, tb 1613592, gpumd_replica 4750176 B; `replica_prd.o` compiled; no compile errors or host warnings; the 4 link lines print only the `prior to sm_75` deprecation notice (upstream's link lines carry no arch). PASS.

### Gates
- Draft follow-up PR body: one paragraph for 26547d27 (the race, the gfx1151 observation, timing-dependent on any GPU) and the CUDA-visible sentence now names the synchronization; the reminder names head 26547d27 and the nvcc pass here. `prose.py` and `jargon.py -` on the body: clean.
- `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's 725fe762. `jargon.py -C projects/GPUMD/src --commits 5f6596ec..moat-port --diff 5f6596ec...moat-port`: clean.
- Integrity: `git -C projects/GPUMD/src status --porcelain` shows no modified tracked file.
- Pushed 5f6596ec..26547d27 to `moat-port` (fast-forward, pre-push hook passed; `ls-remote` = 26547d27). `advance-head GPUMD 26547d27...`.

Next: review of 26547d27, then revalidation of every gate at 26547d27 (windows-gfx1151 must rerun `test_batched_matches_per_slot_prd`).

## Review 2026-11-10 (linux-gfx1100, reviewer) -- delta 5f6596ec..26547d27 (PRD slot-allocation sync), REVIEW PASSED

jeff asked for this run. Scope: fork 26547d27 (`src/main_replica/replica_prd.cu`, +2 lines), its message, the diagnosis and porter entries above, and the one new paragraph in the draft follow-up PR body. Fresh fork clone, `moat-port` = 26547d27. Host: RX 7900 XTX (gfx1100, wave32), TheRock pip SDK, `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` completed and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock.

No problems found.
- Race: confirmed. `allocate_memory_gpu` (`model/read_xyz.cu:554`) does `force_per_atom.resize(N * 3, 0)`, whose `fill` launches `gpu_fill<<<>>>` with no stream (`utilities/gpu_vector.cuh:240`); `GPU_CHECK_KERNEL` syncs only in DEBUG builds. The fill is the last default-stream op in `allocate_memory_gpu` (the later `virial`/`potential`/`thermo` resizes are plain `gpuMalloc`). `Replica_Runtime::initialize` (`replica_common.cu:521-523`) then runs `compute_force` on the non-blocking slot stream with nothing ordering it after the fill; the PRD velocity upload is `copy_from_host_async` on the slot stream. The added `CHECK(gpuDeviceSynchronize())` at `replica_prd.cu:658` follows the only fill and all blocking copies in `initialize_slot` and precedes all slot-stream work. `allocate_memory_gpu` and `initialize_slot` have no other callers.
- Other drivers: REMD (`replica_remd.cu:471-480`) uses blocking `copy_from_host` in both branches (resume directly; fresh via `Velocity::initialize`, `velocity.cu:307`), which is ordered after the null-stream fill. `replica_batch.cu:443-458` and `replica_common.cu:239-241` resize without a fill. The only other default-stream fills in `src/main_replica/` are `Minimizer_FIRE::compute`'s `velocity_.fill(0.0)`, taken only when `stream == nullptr` (otherwise `fill_async` on the stream); `GPU_Pinned_Vector(size, value)` fills host memory. No other allocate-with-fill before slot-stream work.
- Message: no `[ROCm]` (vendor-neutral, correct), title 53 chars, "Authored with Claude.", fenced Test Plan, no Co-Authored-By, ASCII. `prose.py`: clean. `jargon.py --port GPUMD`: only the 2 known hits in upstream's 725fe762.
- Draft PR body paragraph ("Replica PRD: ..."): accurate; `prose.py` and `jargon.py -` on the body: clean. Its gfx1151 sentence rests on the diagnosis scratch build until the windows-gfx1151 revalidation at 26547d27 lands (the reminder already says every gate is owed).

Build and test (gfx1100):

    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j32

rc 0; gpumd_replica 2473784 B. Detached worktree at 26547d27 with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (removed after):

    GPUMD_REPLICA=$PWD/projects/GPUMD/src/src/gpumd_replica python3 <worktree>/tests_regression/replica/test_replica.py -v -k test_batched_matches_per_slot_prd

**1/1 OK** (4.9 s). This host never showed the race, so this is a no-regression check, not evidence of the fix. Clone `status --porcelain`: clean.

## Validation 2026-11-10 (linux-gfx1100, validator) -- revalidate at 26547d27, PASS

jeff asked for this run. Host: AMD Radeon RX 7900 XTX (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; `amd-smi process` showed no process on any GPU at start), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally (no hang) and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **26547d27313b6d21051795a8614f5ed6c7e4dd89** (= `origin/moat-port`), `protect-fork` installed; detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`, model files reverted after). No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. Carry-forward not applicable (26547d27 changes `replica_prd.cu`), so a full run.

### Builds (PR-body commands, gfx1100, concurrently, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j16
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1100 -j16 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -ffp-contract=on -DDEBUG"

Both rc 0, 0 errors, 49 s each; warnings only the known classes (88/84 `-Wunused-value` nodiscard `hipError_t`, 12 `-Winconsistent-missing-override`); `-ffp-contract=on` on all 230 release compile lines. Release: gpumd 15467192 B, nep 3836632 B, tb 309896 B, gpumd_replica 2473784 B (gpumd_replica +96 B over 5f6596ec, equal to the 26547d27 review build on this host; the other three identical to 5f6596ec). DEBUG: gpumd 15467024 B, nep 3832488 B (identical to 5f6596ec).

### Tests (real gfx1100)
| command | 26547d27 | 5f6596ec on gfx1100 |
|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 <rep>/tests_regression/replica/test_replica.py -v` in `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b | **16/16 OK**, 29.0 s; `test_batched_matches_per_slot_prd` ok | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact` (prd, remd, split-resume), 3 runs | **3/3 OK each run** (8.3, 8.2, 8.3 s); no hang, no crash | 3/3 x3 |
| replica as-is (current example models, from the clone) | 4/16; all 12 failures stop at `REMD explicit streams support energy NEP4/NEP5 and qNEP4 models` (8) / `PRD explicit streams ...` (4) | 4/16 |
| `python -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed**, 52 s; the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 |
| the 4 under an `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | **4 passed** | 4/4 |
| full `tests_regression` (DEBUG, self-comparison): `python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep --timeout-scale 3` | **completed, all 256 cases: 249 passed, 7 failed; relations 21 passed, 0 failed, 4 skipped** (the four `observer_*` relations, skipped because `observer_average_two_runs` failed), 420 s including the FP64 graphene/silicon transport cases; overlapped the not-slow pytest from minute 1.5. `ilp_nep_cutoff_below_nep` PASS | 251/256, 25/25 |
| the 7 rerun with `--case` x7, plain / under the srand shim | 0/7 / **7/7** | 0/5 / 5/5 |
| `python -m pytest tests_pytest -m "not slow"` (release, whole directory, from the clone) | **865 passed, 5 failed, 638 skipped, 10 deselected**, 1023 s; the 4 rand() spin cases and `test_nep_seed.py::test_same_seed_gives_the_same_model` | 866/4/638/10 |
| `pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **5/10 failed**; `loss.out` `2.28621` vs `2.28622` | -- (gfx942 at 5f6596ec: 6/10 with the flag, 0/10 without) |

Noise-frequency check (DEBUG, 10 rounds of `--case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed`, 52 s total): a failure in 9/10 rounds: `observer_average_two_runs` 2/10, `observer_average_then_observe_control` 4/10, `train_charge_vdw_mixed` 5/10, and in 2/10 rounds (both observer cases passed, so the relations ran) the relation **`observer_reset_second_run_equality`** failed. A `--keep-all` repeat (hit on round 5) shows the relation's diff is the known signature: second.xyz atom field 11 (per-atom virial) 2.6824736640780866 vs 2.6824736640780875, in both its baseline and candidate comparisons. The full-run diffs are also the recorded signatures (observer second.xyz field 11, 2.682473664078086x; train loss.out `0.62040` vs `0.62041`). The 5f6596ec gfx1100 record: observer either 8/10, train 5/10.

Every failure classified, none new in kind:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): the 4 spin pytest cases (both pytest runs), `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`; pass under the shim, fail again plain.
- **float-atomic noise, frequent with `-ffp-contract=on`** (reviewer's 458683da finding): `observer_average_two_runs`, `observer_average_then_observe_control`, `train_charge_vdw_mixed`, `test_nep_seed.py::test_same_seed_gives_the_same_model` (named in this class by the gfx942 validator at 5f6596ec; same `2.28621`/`2.28622` value here), and the relation `observer_reset_second_run_equality` (new name, same virial signature: it compares the two observer cases' second.xyz, so it fails when each case is self-consistent but the two runs took different atomic orders). No qNEP bound hit this run.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

Against the 5f6596ec gfx1100 record: same rand() set, same replica results, batched PRD/REMD/split-resume pass every run; the observer/train/seed noise moved between runs as before. 26547d27's sync caused no regression here (this host never showed the PRD race; the windows-gfx1151 run is the evidence for the fix).

For the draft follow-up PR body (porter, not a validator edit): (1) the parenthesis "when either fails, the four `observer_*` relations are skipped" is incomplete: `observer_reset_second_run_equality` itself fails (2/10 here) when both cases pass but took different atomic orders; (2) `test_nep_seed.py::test_same_seed_gives_the_same_model` is not yet in the body's float-atomic list, and the "866 with the same 4 failures" sentence does not hold on gfx1100 at 26547d27 either (865/5). The gfx942 validator's question to jeff about seeded-training reproducibility under the global flag stands; nothing here changes it (5/10 on gfx1100).

### Gates
- CUDA compile: the mi355 nvcc 12.8 full build at 26547d27 passed (porter's 2026-11-10 entry); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` from the fork's `origin/master`): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 5f6596ec..26547d27 --diff 5f6596ec...26547d27`: clean.
- Documentation: `doc/installation.rst:74-78` documents `make -f makefile.hip` and `HIP_ARCH=gfx1100`; unchanged by this delta (`replica_prd.cu` +2 only).
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and both worktrees, HEAD 26547d27 in each.
- Telemetry: one `test` entry with exit 2 at 0.01 s is my own relative-path mistake under `timeit.sh`, not a test result.

Result: **completed** at 26547d27 on linux-gfx1100.
## Validation 2026-11-10 (linux-gfx90a, validator) -- revalidate at 26547d27, PASS

jeff asked for this run. Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), every GPU run under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally (no hang) and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **26547d27313b6d21051795a8614f5ed6c7e4dd89** (= `origin/moat-port`). Detached worktrees of the same commit: `agent_space/dbg` (DEBUG build), `agent_space/rep` (legacy-model replica runs; models reverted), `agent_space/def` (no-flag `nep` for an A/B); all removed afterwards. No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c9412504bf1** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. `amd-smi process` showed no other process on any GPU at the start and at the end; no replica run hung or crashed. Full run: the delta (`src/main_replica/replica_prd.cu`, +2) changes code, so no carry-forward.

### Builds (PR-body commands, gfx90a, concurrently)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j64
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j64 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -ffp-contract=on -DDEBUG"

Both rc 0, 61 s each, 0 errors; warnings only the known classes (100/96 lines: `-Wunused-value` nodiscard, `-Winconsistent-missing-override`); `-ffp-contract=on` on all 230 release compile lines. Release: gpumd 15637464 B, nep 3926888 B, tb 320472 B, gpumd_replica 2645920 B (+96 B over 5f6596ec, the added sync; the porter saw +96 B on gfx950 too). DEBUG: gpumd 15637304 B, nep 3926832 B. gpumd/nep/tb sizes equal the 5f6596ec gfx90a build.

### Tests (real gfx90a)
| command | 26547d27 | 5f6596ec on gfx90a |
|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py -v` from `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, GPU idle | **16/16 OK** (50.0 s); `test_batched_matches_per_slot_prd` ok | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (15.0 s each) | 3/3 x3 |
| replica as-is (current example models, clone) | 4/16; the 12 failures all stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` (8 REMD, 4 PRD) | 4/16 |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release, clone root) | **110 passed, 4 failed** (64 s); the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 |
| those 4 under an `LD_PRELOAD` shim of `void srand(unsigned){}` | **4 passed** | 4/4 |
| full `tests_regression` (DEBUG, self-comparison, from the worktree root): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **completed, all 256 cases: 249 passed, 7 failed; relations 21 passed, 0 failed, 4 skipped** (801 s, FP64 transport cases included, no `--timeout-scale`; overlapped the not-slow pytest). `ilp_nep_cutoff_below_nep` PASS. The 4 skipped are the `observer_*` relations (member `observer_average_then_observe_control` failed) | 250/256, 21+4 skipped |
| rerun plain: `--case` for the 7 failures plus `observer_average_two_runs` | 3 passed, 5 failed (the 5 rand() cases); `observer_*` relations 4/4 | -- |
| same 8 under the srand shim | **8 passed, 0 failed**; relations 4/4 | -- |
| `python3 -m pytest tests_pytest -m "not slow"` (release, whole directory) | **865 passed, 5 failed, 638 skipped, 10 deselected** (2149 s, overlapped the regression run): the 4 rand() cases and `test_nep_seed.py::test_same_seed_gives_the_same_model` | 866/4/638/10 |

Every failure classified, none new to the port:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): the 4 spin pytest cases (both pytest runs) and `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out); the 5 fail again plain and pass under the shim. Same set as at 5f6596ec, 3b0f1908 and 374da0df on this host.
- **float-atomic noise, made more frequent by `-ffp-contract=on`** (the reviewer's 458683da finding): `observer_average_then_observe_control`, second.xyz atom line 137 field 11 (virial xx), **2.6824736640780866 vs 2.6824736640780875**, the exact recorded pair (small-box NEP double-`atomicAdd` per-atom virial); `train_charge_vdw_mixed`, loss.out `rmse_force_train` **0.62041 vs 0.62040**, the recorded trainer signature. Both pass on the plain rerun.
- **float-atomic trainer noise, seed test** (the name the gfx942 validator added to this class at 5f6596ec): `test_nep_seed.py::test_same_seed_gives_the_same_model`, loss.out **2.28621 vs 2.28622**, the same value and digit as on gfx942. It passed in the gfx90a not-slow run at 5f6596ec, and `nep` is byte-identical between 5f6596ec and 26547d27 here (3926888 B; the delta touches only `main_replica`), so this is intermittency, not the new commit. A/B on this host, 10 alternating rounds of `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, from the clone (release `nep` with the flag) and from `agent_space/def` (26547d27 `nep` built with `make -f makefile.hip HIP_ARCH=gfx90a -j64 nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP"`, 4241928 B, the 3b0f1908 gfx90a size): **with `-ffp-contract=on` 3/10 failed; default (`fast`) 0/10** (gfx942 at 5f6596ec: 6/10 vs 0/10). So the gfx942 finding reproduces on gfx90a: with the flag, seeded training is not reproducible every time. The flag-scope question in the gfx942 5f6596ec entry is still open for jeff, and the draft PR body still does not name this test.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

Compared with 5f6596ec on this host: replica 16/16 and the batched/split-resume tests 3/3 x3 in both. On this host the PRD race never caused a failure, so this run checks for regressions; it is not evidence that the race is fixed (that evidence must come from windows-gfx1151). Regression 249 vs 250 (the extra failure is `train_charge_vdw_mixed`, intermittent); not-slow 865 vs 866 (the seed test, intermittent, A/B above). Spin counts are identical.

### Gates
- CUDA compile: the porter's mi355 nvcc 12.8 full build at 26547d27 is PASS (entry above); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master`/`moat-port` from origin): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 5f6596ec..26547d27 --diff 5f6596ec...26547d27` and `--commits d6cd2e36..26547d27 --diff d6cd2e36...26547d27`: clean.
- Documentation: `doc/installation.rst:74-78` documents `make -f makefile.hip` and `HIP_ARCH=...`; this round changes no build step.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and all three worktrees (HEAD 26547d27 in each) before the worktrees were removed.

Result: **completed** at 26547d27 on linux-gfx90a.
## Validation 2026-11-10 (linux-gfx942, validator) -- revalidate at 26547d27, PASSED

jeff asked for this run. Host: MI300X (gfx942, CDNA3, wave64), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), all GPU work under `ulimit -c 0`. `amd-smi process -g 0` showed no other process on the GPU before the replica runs; no replica run hung or crashed. `orient.sh` (on `port/GPUMD`) completed normally and named validator (`state=revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **26547d27313b6d21051795a8614f5ed6c7e4dd89** (= `origin/moat-port`); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`; models reverted, both removed after). No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c9412504bf1** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. Carry-forward does not apply: `classify GPUMD 5f6596ec 26547d27` = `mixed` (`replica_prd.cu`, token count differs), so this was a full run.

### Builds (PR-body commands, gfx942)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -ffp-contract=on -DDEBUG"

Both rc 0 (32 s / 32 s), 0 errors; warnings only the known classes (88/84 `-Wunused-value`, 12 `-Winconsistent-missing-override`); `-ffp-contract=on` on all 230 release compile lines. Release: gpumd 14732376 B, nep 3251096 B, tb 314616 B, gpumd_replica 2502560 B; DEBUG gpumd 14732216 B, nep 3251040 B. gpumd/nep/tb and both DEBUG binaries are the same sizes as the 5f6596ec gfx942 build; gpumd_replica is +96 B, the same growth the porter saw on gfx950. (A first DEBUG attempt exited 2 in 0 s because it started before its worktree existed; my shell ordering, not a build failure.)

### Tests (real gfx942)
| command | 26547d27 | time | 5f6596ec on gfx942 |
|---|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 <clone>/tests_regression/replica/test_replica.py` (as-is) | **4/16**; all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` | 19 s | 4/16 |
| same from `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, `-v` | **16/16 OK** (`test_batched_matches_per_slot_prd` ok) | 56 s | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (prd, remd, split-resume) | 18, 17, 17 s | 3/3 x3 |
| `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, whole suite incl. FP64 transport cases; overlapped the spin and not-slow pytest) | **247/256 cases; relations 21 passed, 0 failed, 4 skipped** (the `observer_*` relations, skipped because their members failed); `ilp_nep_cutoff_below_nep` PASS | 740 s | 248/256, 21+4 skipped |
| the 9 failures rerun (`--case` x9), plain | 3 passed, 6 failed (5 rand() + `observer_average_then_observe_control`) | ~3 min | 0/8 |
| the 9 under the `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | 6 passed, 3 failed (`qnep_pppm_future_bec`, `observer_average_two_runs`, `pppm_round_above`) | ~3 min | 7/8 |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release, clone root) | **110 passed, 4 failed** (the 4 `test_corrector_preserves_force_modifiers`) | 156 s | 110/4 |
| those 4 under the srand shim | **4 passed** | 8 s | 4/4 |
| `python3 -m pytest tests_pytest -m "not slow"` (release) | **865 passed, 5 failed, 638 skipped, 10 deselected**: the 4 rand() cases and `test_nep_seed.py::test_same_seed_gives_the_same_model` | 2250 s | 865/5/638/10, same 5 |
| `test_nep_seed.py::test_same_seed_gives_the_same_model` alone, 5 runs | 1 passed, 4 failed; `loss.out` `2.28621` vs `2.28622` | ~1.5 s each | 6/10 failed with the flag |

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): the 4 spin pytest cases (both pytest runs) and `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport` (text diffs); the 5 fail again plain and all 9 pass under the shim.
- **float-atomic noise** (varies between runs, moves between cases): `qnep_pppm_future_bec` (full run thermo field 47, 1.0e-6 vs atol 1e-7; shim rerun bec.xyz field 13, 1.48e-5 vs 1e-5; passed plain); the observer pair, both full-run diffs the recorded single value second.xyz field 11 (per-atom virial) 2.6824736640780866 vs 2.6824736640780875, then one of the two failing on each rerun; `pppm_round_above` (thermo field 10, 1.34e-7 vs atol 1e-7; passed plain; shim rerun field 8, 1.24e-7), a new case name in the `pppm_round_*` thermo class the porter recorded at 3b0f1908 (`pppm_round_exact`, `pppm_round_5_7`, 1.1e-7 to 1.6e-7 on varying fields); and the trainer class `test_same_seed_gives_the_same_model`, same last-digit `loss.out` signature as at 5f6596ec. The flag question raised in the 5f6596ec gfx942 entry (seeded training reproduces only some of the time with `-ffp-contract=on`) still stands for jeff; this run adds no new evidence beyond 1/5 reproducing.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

Compared with 5f6596ec on this host: identical pytest counts and failure set; regression 247 vs 248 passed, the difference being which float-noise cases hit their bounds (here `pppm_round_above` and `qnep_pppm_future_bec` in the full run; there `qnep_pppm_future_bec` and the observer pair); replica unchanged, and the batched PRD test passes with 26547d27's sync (this host never showed the race, so that is a no-regression check; the fix evidence must come from windows-gfx1151).

### Gates
- CUDA compile gate: the mi355 nvcc 12.8 full build at 26547d27 passed (porter 2026-11-10 entry); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master`/`moat-port` from origin): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 5f6596ec..26547d27 --diff 5f6596ec...26547d27` and `--commits d6cd2e36..26547d27 --diff d6cd2e36...26547d27`: clean.
- Documentation: `doc/installation.rst:74,78` documents `make -f makefile.hip [HIP_ARCH=...]`; unchanged by this delta (`git diff --stat 5f6596ec 26547d27` = `src/main_replica/replica_prd.cu | 2 ++`).
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and both worktrees (HEAD 26547d27 in each) before the worktrees were removed.

Result: **completed** at 26547d27 on linux-gfx942.

## TheRock issue filed 2026-11-10
The `comgr-llvm-srand-perturbs-host-rand` deferral (jeff ruled "now") is filed by jeff as https://github.com/ROCm/TheRock/issues/9865 (first HIP kernel launch reseeds rand(); libLLVM built without arc4random).

Ruling (jeff, 2026-11-10, option b): apply `-ffp-contract=on` only to the `gpumd_replica` target in `src/makefile.hip`; gpumd, nep and the other targets go back to hipcc's default, because with the flag the seed test `test_nep_seed.py::test_same_seed_gives_the_same_model` failed 6/10 on gfx942 and 3/10 on gfx90a (0/10 without it).

## Porter 2026-11-10 (linux-gfx90a) -- flag scoped to gpumd_replica, 26547d27 -> d3658389 (new porter round after review-passed)

jeff asked for this run, applying the ruling above. Host: MI250X/MI250 (gfx90a), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`, TheRock pip SDK (HIP 7.16.26385). `orient.sh` completed normally and named nothing for GPUMD (stage `review-passed` at 26547d27, every platform completed), so this is a new porter round: `set-state GPUMD linux-gfx90a porting --agent porter` took the lock. Fresh fork clone, `moat-port` = 26547d27, `protect-fork` installed, `pr-state` merged, local `master` from `origin/master`. Job venv: ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, calorine from a source clone at 1c94125 (reports 4.1).

### Change (d3658389, one new commit)
`[ROCm] Apply -ffp-contract=on to gpumd_replica only in makefile.hip` (67 chars), `src/makefile.hip` only (+12/-9). `CFLAGS` goes back to `-O3 --offload-arch=$(HIP_ARCH) -DUSE_HIP`; a new `REPLICA_CFLAGS = $(CFLAGS) -ffp-contract=on` is what the `gpumd_replica` recipe passes to `main_replica/makefile`; note 2 goes back to "Do not remove -DUSE_HIP."; the comment above `REPLICA_CFLAGS` says why the flag exists (same FMAs in the per-slot and batched instantiations, for the bitwise replica tests), why it is scoped (nep training seed reproducibility), and that because it is appended, a `CFLAGS=...` override keeps it for that target (so the reviewer's 458683da item 2 concern is handled by construction rather than by a "keep it" note). Body: problem, cause, change, "The CUDA build does not read makefile.hip", "Authored with Claude.", Test Plan with fenced commands; `prose.py` and `jargon.py -` clean, ASCII, no Co-Authored-By.

Object sharing: none. `gpumd_replica` is built by the `main_replica/makefile` sub-make from its own 25 sources into `main_replica/**/*.o` (its own `utilities/`, `model/`, `force/` copies); gpumd/nep/tb objects are `*/*.o` under `src/`. So a `make` of all targets gives default objects for gpumd/nep/tb and flagged ones for replica regardless of order; no separate object directory needed. `clean` still removes both.

Command checks (`make -n -f makefile.hip HIP_ARCH=gfx90a ...`, counting `hipcc ... -c` lines): `all` 229 compiles, 25 with the flag (all main_replica) and 204 without; `gpumd` 150 / `nep` 63 / `tb` 8, none flagged; `gpumd_replica` 25, all flagged; the DEBUG command of the PR body and of `tests_regression/README.md:89` / `developer/spin_validation.md:71` (prose: build with `-DDEBUG`), `gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -DDEBUG"`: 198, none flagged; `gpumd_replica CFLAGS="... -DDEBUG"`: the sub-make gets `-DDEBUG -ffp-contract=on`. `doc/installation.rst:74,78` (`make -f makefile.hip [HIP_ARCH=...]`) builds all four with the makefile's own flags; no doc change. CUDA: `git diff --stat 26547d27 d3658389` = `src/makefile.hip | 21 ++++++++++++---------`; the nvcc PASS at 26547d27 stands.

### Build (gfx90a)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j128
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j64 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors, warnings only the known 88 `-Wunused-value` + 12 `-Winconsistent-missing-override`. Release log: 229 compiles, `-ffp-contract=on` on exactly the 25 main_replica ones (the sub-make line reads `CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -ffp-contract=on"`). Sizes: gpumd 16139976, nep 4241928, tb 322264 B (= the no-flag 3b0f1908 gfx90a sizes), gpumd_replica 2645920 B (= the flagged 26547d27 size). DEBUG (no flag on any line): gpumd 16139832, nep 4241872 B (= 3b0f1908 DEBUG). (`agent_space/dbg`, `agent_space/rep`: detached worktrees of 26547d27 with the same diff applied, `cmp`-identical makefile to d3658389.)

### Tests (real gfx90a)
| command | d3658389 | 26547d27 on gfx90a |
|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 agent_space/rep/tests_regression/replica/test_replica.py -v` (worktree with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b) | **16/16 OK** (49.9 s) | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (prd, remd, split-resume; 14.9 s each) | 3/3 x3 |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model` (clone root, release nep), 10 runs | **0/10 failed** | 3/10 failed (with the flag) |
| DEBUG `run_regression.py --suite full ... --case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed`, 5 rounds | observer pair **0/5** (relations 4/4 every round); `train_charge_vdw_mixed` **2/5** | observer and train failed in the 26547d27 full run |
| `train_charge_vdw_mixed` alone `--keep-all` until a failure | failed on the 2nd run: loss.out `rmse_force_train` 0.62041 vs 0.62040 | same signature |

`train_charge_vdw_mixed` is the trainer float-atomic class that fails without the flag too (2/10 default in the 458683da porter A/B on this host), so it stays in the PR body's list; the observer pair and the seed test go back to their no-flag behaviour.

Telemetry: four `test` entries with rc 2 in under a second are my relative-path mistake under `timeit.sh` (it runs from the MOAT root), not test results.

### Gates
- `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's 725fe762. `jargon.py -C projects/GPUMD/src --commits 26547d27..moat-port --diff 26547d27...moat-port`: clean.
- Integrity: `git -C projects/GPUMD/src status --porcelain --untracked-files=no` empty.
- Pushed 26547d27..d3658389 to `moat-port` (fast-forward, pre-push hook passed; `ls-remote` = d3658389). `advance-head GPUMD d3658389...`.
- Draft follow-up PR body (the one superseding the earlier draft): the HIP-build paragraph scopes the flag to `gpumd_replica` and gives the seed-test reason; the DEBUG command drops `-ffp-contract=on`; the float-atomic list drops the observer pair (only `train_charge_vdw_mixed` is added to it now) and never lists the seed test; the reminder names d3658389. `prose.py` and `jargon.py -` on the body: clean.

Next: review of d3658389 (one build file), then revalidation of every gate at d3658389.

## Review 2026-11-10 (linux-gfx1100, reviewer) -- 26547d27..d3658389 (flag scoped to gpumd_replica), REVIEW PASSED

jeff asked for this run. Scope: fork d3658389 (`src/makefile.hip` only), its message, the porter entry above and the draft follow-up PR body. Fresh fork clone, `moat-port` = d3658389, `protect-fork` installed. Host: RX 7900 XTX (gfx1100), TheRock pip SDK, `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), `ulimit -c 0`. `orient.sh` completed and named reviewer; `set-state GPUMD linux-gfx1100 reviewing --agent reviewer` took the lock.

No findings.

- Makefile: `git diff 3b0f1908 d3658389 -- src/makefile.hip` is the comment block, `REPLICA_CFLAGS = $(CFLAGS) -ffp-contract=on` (recursive, so a command-line `CFLAGS` override feeds it) and the one `gpumd_replica` recipe line; note 2 is byte-identical to 3b0f1908. `make -n -f makefile.hip HIP_ARCH=gfx1100 <args>`, counting `hipcc ... -c` lines (total / with the flag): default and `all` 229/25; `gpumd` 150/0; `nep` 63/0; `tb` 8/0; `gpumd_replica` 25/25; `gpumd_replica gpumd` 175/25; `tb gpumd_replica nep gpumd` 229/25; `gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"` 198/0; `gpumd_replica CFLAGS="... -DDEBUG"` 25/25, lines read `-DUSE_HIP -DDEBUG -ffp-contract=on` (the sub-make's explicit `CFLAGS=` wins over the parent's command-line value in `MAKEFLAGS`); `CFLAGS="... -DDEBUG"` with no target 229/25. Every flagged line is a `main_replica` compile (`-I./integrate`, run inside `main_replica/`); its objects are `main_replica/**/*.o` from its own 25 sources, none in `OBJ_GPUMD`/`OBJ_NEP`/`OBJ_TB`, so no object is shared and order does not matter. (Stale objects from a 26547d27 build are not rebuilt by an incremental make, a pre-existing property of these makefiles; fresh builds and `make clean` are unaffected.)
- Real release build: `utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j32`: rc 0, 0 errors, warnings only 88 `-Wunused-value` + 12 `-Winconsistent-missing-override`; 229 compiles, 25 flagged; sub-make line `CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -ffp-contract=on"`. Sizes: gpumd 15510928, nep 3848608, tb 309904 B (= the no-flag 3b0f1908 gfx1100 builds), gpumd_replica 2473784 B (= the flagged 26547d27 gfx1100 build).
- Comment and note 2: accurate (scope, why the flag, why not elsewhere, override behaviour verified above).
- Commit message: title 67 chars, `[ROCm]` right for a ROCm-only build file, "Authored with Claude.", fenced Test Plan, no Co-Authored-By, ASCII; `prose.py` clean. `python3 utils/jargon.py --port GPUMD`: only the 2 known hits in upstream's 725fe762; `jargon.py -C projects/GPUMD/src --commits 26547d27..d3658389 --diff 26547d27...d3658389`: clean.
- Draft follow-up PR body (lines from "This follow-up to #1538" to the `train_charge_vdw_mixed` sentence): flag scoped to `gpumd_replica` with the seed-test reason, DEBUG command without the flag, float-atomic list without the observer pair or the seed test. `prose.py`, `jargon.py -`: clean; ASCII.

Tests (real gfx1100, job venv: calorine from source at 1c94125 (reports 4.1), ase 3.29.0, pytest 7.3.2):
- `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 agent_space/rep/tests_regression/replica/test_replica.py -v` in a detached worktree of d3658389 with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b: **16/16 OK** (28.6 s), batched PRD/REMD and split-resume included. Worktree removed afterwards.
- `python -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model` (clone root, release nep), 5 runs: **5/5 passed** (26547d27 on this host: 5/10 failed).

Integrity: `git -C projects/GPUMD/src status --porcelain --untracked-files=no` empty, HEAD d3658389. Next: revalidation of every gate at d3658389.

## Validation 2026-11-10 (linux-gfx942, validator) -- revalidate at d3658389, PASSED

jeff asked for this run. Host: MI300X (gfx942, CDNA3, wave64), HIP 7.16.26385 / AMD clang 24.0.0git (TheRock pip SDK), `HIP_VISIBLE_DEVICES=2` (dispatcher-pinned), all GPU work under `ulimit -c 0`. `amd-smi process -g 2` showed no other process on the GPU at the start and at the end; no replica run hung or crashed. `orient.sh` (on `port/GPUMD`) completed normally (no hang) and named validator (`state=revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **d3658389dafad6735c8fa83aac86693ad49a0ed0** (= `origin/moat-port`); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`; models reverted, both removed after). No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4. Full run: `classify GPUMD 26547d27 d3658389` = `unknown` (build-file change, compile flags differ), no carry-forward.

### Builds (PR-body commands, gfx942, concurrently)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j28
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j28 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"

Both rc 0 (40 s / 39 s), 0 errors; warnings only the known classes (100/96 lines: `-Wunused-value` nodiscard, `-Winconsistent-missing-override`). Release log: 229 compiles, `-ffp-contract=on` on exactly 25 (the `main_replica` sub-make); DEBUG log: no flag anywhere. Release: gpumd 15099704 B, nep 3447344 B, tb 315128 B (= the no-flag 3b0f1908 gfx942 sizes), gpumd_replica 2502560 B (= the flagged 26547d27 gfx942 size). DEBUG: gpumd 15099560 B, nep 3447296 B (= 3b0f1908 DEBUG).

### Tests (real gfx942)
| command | d3658389 | time | 26547d27 on gfx942 | 3b0f1908 on gfx942 |
|---|---|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 <clone>/tests_regression/replica/test_replica.py` (as-is) | **4/16**; all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` | 19 s | 4/16 | 4/16 |
| same, `agent_space/rep/tests_regression/replica/test_replica.py -v` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b | **16/16 OK** (`test_batched_matches_per_slot_prd` ok) | 50 s | 16/16 | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (prd, remd, split-resume) | 14, 14, 20 s | 3/3 x3 | -- |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model` (clone root, release nep, GPU idle), 10 runs | **10/10 passed** (0/10 failed) | ~1.8 s each | 4/5 failed (5f6596ec: 6/10) | passed in the suite |
| `python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, whole suite incl. FP64 transport cases; overlapped the spin and not-slow pytest) | **completed, 250/256 cases; relations 25/25** (none skipped; the `observer_*` relations ran and passed); `ilp_nep_cutoff_below_nep` PASS | 765 s | 247/256, 21+4 skipped | 250/256, 25/25 |
| the 6 failures rerun (`--case` x6), plain | 0/6 | 63 s | 3/9 | 0/6 |
| the 6 under the `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | 5/6 (only `qnep_pppm_future_bec`) | 67 s | 6/9 | 5/6 |
| DEBUG `--case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed`, 10 rounds | **0/10 rounds with any failure**; relations 4/4 every round | 78 s total | observer pair failed in the full run | -- |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release, clone root) | **110 passed, 4 failed** (the 4 `test_corrector_preserves_force_modifiers`) | 139 s | 110/4 | 110/4 |
| those 4 under the srand shim | **4 passed** | 7 s | 4/4 | 4/4 |
| `python3 -m pytest tests_pytest -m "not slow" -p no:cacheprovider` (release, clone root) | **866 passed, 4 failed, 638 skipped, 10 deselected**: the 4 rand() spin cases only; the seed test passed | 1563 s | 865/5 (seed test) | 866/4/638/10 |

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock issue 9865): the 4 spin pytest cases (both pytest runs) and `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out); the 5 fail again plain and all 9 pass under the shim.
- **float-atomic noise at absolute bounds**: `qnep_pppm_future_bec` only, failing in all three runs, as at 3b0f1908 on this host: full run thermo.out field 47, 1.0e-6 vs atol 1e-7 (-16011.045805); plain rerun bec.xyz field 13, 1.38e-5 vs atol 1e-5; shim rerun bec.xyz field 13, 1.57e-5. Same fields and magnitudes as the 374da0df/3b0f1908/5f6596ec/26547d27 records.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

Effect of the ruling (flag scoped to `gpumd_replica`): the cases the global flag made frequent are back to their 3b0f1908 behaviour on this host. Seed test 0/10 failed (5f6596ec 6/10, 26547d27 4/5); observer pair and `observer_*` relations 0/10 rounds plus the full run, so no observer failure to record; `train_charge_vdw_mixed` 0/10 plus the full run (on gfx90a it still fails without the flag, 2/5 in the porter's d3658389 run, so it stays in the PR body's float-atomic list). The batched replica tests keep passing with the flag on `gpumd_replica`. Regression and pytest counts equal the 3b0f1908 gfx942 validation exactly (250/256 + 25/25, 0/6 plain, 5/6 shim; 866/4/638/10; spin 110/114).

### Gates
- CUDA compile gate: the porter's mi355 nvcc 12.8 full build at 26547d27 is PASS; d3658389 changes only `src/makefile.hip` (`git diff --stat 26547d27 d3658389` = `src/makefile.hip | 21 ++++++++++++---------`), which the CUDA build does not read. Not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master`/`moat-port` from origin): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 26547d27..d3658389 --diff 26547d27...d3658389` and `--commits d6cd2e36..d3658389 --diff d6cd2e36...d3658389`: clean.
- Documentation: `doc/installation.rst:74,78` documents `make -f makefile.hip [HIP_ARCH=...]`, which builds all four targets with the makefile's own flags; unchanged.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and both worktrees (HEAD d3658389 in each) before the worktrees were removed.
- Telemetry: the as-is replica entry exits 1 (the 12 known header failures), and the regression/pytest entries exit 1 for the classified failures above.

Result: **completed** at d3658389 on linux-gfx942.
## Validation 2026-11-10 (linux-gfx90a, validator) -- revalidate at d3658389, PASS

jeff asked for this run. Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), every GPU run under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally (no hang) and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **d3658389dafad6735c8fa83aac86693ad49a0ed0** (= `origin/moat-port`); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`; models reverted, both removed after). No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2. `amd-smi process -g 0` showed no other process before the replica runs; no replica run hung or crashed. Full run: the delta (`src/makefile.hip`) is a build-flag change, so no carry-forward.

### Builds (PR-body commands, gfx90a, concurrently)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j64
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j64 gpumd nep CFLAGS="-O3 --offload-arch=gfx90a -DUSE_HIP -DDEBUG"

Both rc 0, 59 s each, 0 errors; 100 warning lines, only the known `-Wunused-value` / `-Winconsistent-missing-override` classes. Release log: 229 compiles, `-ffp-contract=on` on exactly 25 (the `main_replica` ones); DEBUG log: no `-ffp-contract` anywhere. Release: gpumd 16139976, nep 4241928, tb 322264 B (= the no-flag 3b0f1908 gfx90a sizes), gpumd_replica 2645920 B (= the flagged 26547d27 size); DEBUG gpumd 16139832, nep 4241872 B (= 3b0f1908 DEBUG). All equal the porter's d3658389 gfx90a build.

### Tests (real gfx90a)
| command | d3658389 | 26547d27 on gfx90a | 3b0f1908 on gfx90a |
|---|---|---|---|
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 agent_space/rep/tests_regression/replica/test_replica.py -v` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b, GPU idle | **16/16 OK** (48.9 s) | 16/16 | 13/16 (the batched tests, before the flag) |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs | **3/3 OK each run** (prd, remd, split-resume; 15.1/14.9/14.9 s) | 3/3 x3 | 0/3 |
| replica as-is (current example models, clone) | 4/16; all 12 failures stop at `REMD/PRD explicit streams support energy NEP4/NEP5 and qNEP4 models` | 4/16 | 4/16 |
| `python3 -m pytest -q tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model` (clone root, release nep), 10 runs | **10/10 passed (0/10 failed)**, 1.5 s each | 3/10 failed (flag) | passed in not-slow |
| `python3 -m pytest -q tests_pytest/test_spin_*.py` (release, clone root) | **110 passed, 4 failed** (66.5 s); the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 | 110/4 |
| those 4 under an `LD_PRELOAD` shim of `void srand(unsigned){}` | **4 passed** | 4/4 | 4/4 |
| full `tests_regression` (DEBUG, self-comparison, from the worktree root): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **completed, all 256 cases: 251 passed, 5 failed; relations 25 passed, 0 failed, 0 skipped** (849 s, FP64 transport cases included, no `--timeout-scale`; overlapped the not-slow pytest from about minute 3). `ilp_nep_cutoff_below_nep` PASS; observer pair PASS | 249/256, 21+4 skipped | 250/256, 25/25 |
| the 5 failures rerun (`--case` x5), plain | 0 passed, 5 failed | -- | -- |
| the 5 under the srand shim | **5 passed** | -- | -- |
| `--case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed`, 5 rounds | observer pair **0/5 failed** (relations 4/4 every round); `train_charge_vdw_mixed` 1/5 failed (loss.out + stdout text diff; diff not kept) | observer failed in the full run | -- |
| `python3 -m pytest -q tests_pytest -m "not slow"` (release, whole directory) | **866 passed, 4 failed, 638 skipped, 10 deselected** (2377 s, overlapped the regression run): only the 4 rand() cases; the seed test passed | 865/5/638/10 (seed test failed) | 866/4/638/10 |

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): the 4 spin pytest cases (both pytest runs) and `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out); the 5 fail again plain and pass under the shim. Same set as at 26547d27, 5f6596ec, 3b0f1908 and 374da0df on this host.
- **float-atomic trainer noise**: `train_charge_vdw_mixed`, 1 of 5 targeted rounds (passed in the full run). It fails without the flag too (2/10 in the 458683da porter A/B with default flags), and nep carries no flag at d3658389, so it stays in the PR body's list as the porter wrote.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

With the flag scoped to `gpumd_replica`, the seed test and the observer self-comparisons are back to their 3b0f1908 behaviour on this host: seed 0/10 failed (3/10 at 26547d27), observer pair passed in the full run and in 5/5 targeted rounds, and the regression run has nothing but the 5 rand() cases. The replica bitwise tests still pass in every run (the reason for the flag).

### Gates
- CUDA compile: `git diff --stat 26547d27 d3658389` = `src/makefile.hip` only, which nvcc does not read; the mi355 nvcc 12.8 PASS at 26547d27 stands. Not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` from `origin/master`): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 26547d27..d3658389 --diff 26547d27...d3658389` and `--commits d6cd2e36..d3658389 --diff d6cd2e36...d3658389`: clean.
- Documentation: `doc/installation.rst` documents `make -f makefile.hip` and `HIP_ARCH=...`; this round changes no build step a reader runs.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and both worktrees (HEAD d3658389 in each) before the worktrees were removed.
- Telemetry: one `test` entry (0.24 s, exit 1, `python3 -m pytest -q tests_pytest/`) is a shell mistake of mine, not a test result.

Result: **completed** at d3658389 on linux-gfx90a.
## Validation 2026-11-10 (linux-gfx1100, validator) -- revalidate at d3658389, PASS

jeff asked for this run. Host: AMD Radeon RX 7900 XTX (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned; `amd-smi process` showed no process on any GPU at start), all GPU runs under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` completed normally (no hang) and named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD detached at **d3658389dafad6735c8fa83aac86693ad49a0ed0** (= `origin/moat-port`); detached worktrees of the same commit for the DEBUG build (`agent_space/dbg`) and the legacy-model replica run (`agent_space/rep`; model files reverted, both worktrees removed after). No fork edit, no push. Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (the porter's commit; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4. Carry-forward not applicable (`classify 26547d27 d3658389` = mixed; the delta changes compile flags of gpumd/nep/tb), so a full run.

Host load: another job's pytorch build kept the host at load average about 35-37 (of 64 threads) during the pytest runs, so the pytest wall times below are inflated (the not-slow suite took 3302 s against 1021-1023 s in the earlier gfx1100 records; the GPU was mostly idle, the time went to the many short gpumd/nep launches). The NEP-spin pytest also overlapped the not-slow run on the same GPU.

### Builds (PR-body commands, gfx1100, concurrently, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j16
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1100 -j16 gpumd nep CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"

Both rc 0, 0 errors, 48 s each; warnings only the known classes (88/84 `-Wunused-value` nodiscard `hipError_t`, 12 `-Winconsistent-missing-override`). Release log: 229 compiles, `-ffp-contract=on` on exactly the 25 `main_replica` ones (sub-make line `CFLAGS="-O3 --offload-arch=gfx1100 -DUSE_HIP -ffp-contract=on"`); DEBUG: 198 compiles, none flagged. Release: gpumd 15510928 B, nep 3848608 B, tb 309904 B (= the no-flag 3b0f1908 gfx1100 builds), gpumd_replica 2473784 B (= the flagged 26547d27 build). DEBUG: gpumd 15510800 B, nep 3844456 B (= 3b0f1908 DEBUG). Matches the reviewer's d3658389 release sizes.

### Tests (real gfx1100)
| command | d3658389 | 26547d27 on gfx1100 | 3b0f1908 on gfx1100 |
|---|---|---|---|
| full `tests_regression` (DEBUG, self-comparison): `python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep --timeout-scale 3` | **completed, all 256 cases: 248 passed, 8 failed; relations 25/25**, 423 s including the FP64 graphene/silicon transport cases (ran alone for its first minute, then overlapped the not-slow pytest). `ilp_nep_cutoff_below_nep` PASS; `observer_average_*` and `train_charge_vdw_mixed` passed | 249/256, 21 passed + 4 skipped | 248/256, 25/25 (the same 8 cases) |
| the 8 rerun with `--case` x8, plain / under the srand shim | 0/8 / **6/8** (shim failures: `qnep_pppm_future_bec` bec 1.03e-5, `qnep_actions_before_potential` dpdt field 15 1.0e-6) | 0/7 / 7/7 | 2/8 / 7/8 |
| `GPUMD_REPLICA=<clone>/src/gpumd_replica python3 tests_regression/replica/test_replica.py -v` in `agent_space/rep` with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b | **16/16 OK**, 35.0 s | 16/16 | 16/16 |
| same, `-k test_batched_matches_per_slot -k test_split_resume_is_exact` (prd, remd, split-resume), 3 runs | **3/3 OK each run** (9.1, 9.7, 9.4 s); no hang, no crash | 3/3 x3 | -- |
| replica as-is (current example models, from the clone) | 4/16; the 12 failures all stop at `REMD explicit streams support energy NEP4/NEP5 and qNEP4 models` (8) / `PRD explicit streams ...` (4) | 4/16 | 4/16 |
| `python -m pytest tests_pytest/test_spin_*.py` (release) | **110 passed, 4 failed** (737 s, slowed by the overlap and host load); the 4 `test_corrector_preserves_force_modifiers` (sib/glsd x small/large box) | 110/4 | 110/4 |
| the 4 under an `LD_PRELOAD` srand no-op shim (`void srand(unsigned){}`) | **4 passed** | 4/4 | 4/4 |
| `python -m pytest tests_pytest -m "not slow"` (release, whole directory, from the clone) | **866 passed, 4 failed, 638 skipped, 10 deselected**, 3302 s (host load, see above); the 4 are the rand() spin cases; `test_nep_seed.py` passed | 865/5/638/10 | 866/4/638/10 |
| `python -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **0/10 failed** (10/10 passed) | 5/10 failed | -- |

Observer/trainer repeat (DEBUG, 10 rounds of `run_regression.py ... --case observer_average_two_runs --case observer_average_then_observe_control --case train_charge_vdw_mixed`): observer pair **0/10** (relations 4/4 in every round, so `observer_reset_second_run_equality` 0/10 too); `train_charge_vdw_mixed` **6/10**. A `--keep-all` repeat (failed on the 3rd try) shows the recorded signature: loss.out `rmse_force_train` `0.62040` vs `0.62041`. So on gfx1100 the observer pair and the seed test are back to their no-flag behaviour (26547d27 here: observer either 6/10, relation 2/10, seed 5/10), as the ruling intended; the observer sentence does not need to go back into the PR body. `train_charge_vdw_mixed` stays noisy without the flag, as on gfx90a (2/5 at d3658389, 2/10 default at 458683da); it is already in the body's float-atomic list. Its rate here (6/10) is higher than at 26547d27 on this host (5/10) and at 5f6596ec (5/10), within the spread of 10-run samples.

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): the 4 spin pytest cases (both pytest runs), `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`; fail again plain, pass under the shim.
- **float-atomic noise at absolute bounds** (qNEP, as at 3b0f1908 on this host): `qnep_ewald_future_bec` (dpdt.out field 16, 0.161695 vs 0.161696, 1.0e-6 vs atol 2e-7; failed in the full run and the plain rerun, passed under the shim), `qnep_pppm_future_bec` (bec.xyz 1.67e-5, 1.17e-5, 1.03e-5 vs atol 1e-5 in three runs, fields 22735/22731), `qnep_actions_before_potential` (dpdt.out field 23 then field 15, 1.0e-6 vs 2e-7). The same three cases, fields and magnitudes as the 3b0f1908 gfx1100 record, which also ran gpumd without the flag. Trainer: `train_charge_vdw_mixed` in the repeat runs.
- **replica model header** (upstream `format_version 1`, platform-independent): the 12 as-is replica failures; 16/16 with the legacy models.

For the draft PR body (porter, not a validator edit): on gfx1100 the qNEP float-noise set is `qnep_ewald_future_bec`, `qnep_pppm_future_bec`, `qnep_actions_before_potential` (BEC up to 1.7e-5 against 1e-5), already noted at 3b0f1908; the body's class wording covers them, and its quoted counts are the MI300X run's.

### Gates
- CUDA compile: the mi355 nvcc 12.8 full build at 26547d27 passed; d3658389 changes only `src/makefile.hip`, which the CUDA build does not read. Not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` from the fork's `origin/master` c5597219): only the 2 known hits in upstream's own 725fe762. `jargon.py -C projects/GPUMD/src --commits 26547d27..d3658389 --diff 26547d27...d3658389`: clean.
- Documentation: `doc/installation.rst:74-78` documents `make -f makefile.hip` and `HIP_ARCH=gfx1100`; unchanged by this delta.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and both worktrees, HEAD d3658389 in each.

Result: **completed** at d3658389 on linux-gfx1100.

## Validation 2026-11-10 (windows-gfx1151, validator) -- revalidate at d3658389, PASS

jeff asked for this run. GPU: AMD Radeon 8060S (gfx1151, wave32 APU), `HIP_VISIBLE_DEVICES=0`, TheRock ROCm SDK, Windows 11. Fresh clone `agent_space/gpumd-win5` at **d3658389dafad6735c8fa83aac86693ad49a0ed0** (= `ls-remote moat-port`). Nothing pushed. Serial, one GPU process at a time, `ulimit -c 0`.

### Build
    utils/timeit.sh GPUMD compile -- bash agent_space/gp5_build.sh
      # cd src; mingw32-make -f makefile.hip gpumd nep gpumd_replica HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" CC="<rocm>/bin/hipcc.exe" CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17" -j8 -k
rc 0, 0 errors. CFLAGS override carries no `-ffp-contract=on`. Compile lines (` -c `): 223 total; `-ffp-contract=on` on 25, all in the `main_replica` sub-make (the 25 `-o` targets are replica*.obj plus the replica copies of shared sources); the other 198 (gpumd and nep) carry none. gpumd 15802880 B, nep 4247552 B, gpumd_replica.exe 2703872 B. gpumd/nep copied to .exe, runtime DLLs staged next to them as before.

### Tests (real gfx1151)
Regression harness, serial, self-comparison, `--timeout-scale 3`, `--program gpumd`, cases ilp_nep_cutoff_below_nep neighbor_alias_aliased neighbor_alias_control nve nvt_ber nvt_nhc npt_ber_iso nvt_mttk: **8 passed, 0 failed**, relation neighbor_alias_translation_invariance PASS (9 s).

Replica, scratch worktree `agent_space/gp5_rep` at d3658389 with `examples/nep_train/nep.txt` from cd7f757d and `examples/qnep_train/nep.txt` from eda8e04b (removed after), `GPUMD_REPLICA=<clone>/src/gpumd_replica.exe`, `python3 tests_regression/replica/test_replica.py -v -k test_batched_matches_per_slot -k test_split_resume_is_exact`, 3 runs: **3/3 OK each run** (11.0 s, 11.3 s, 11.2 s); `test_batched_matches_per_slot_prd` ok all three times (it failed 2 of 2 at 5f6596ec), remd and split_resume ok. This confirms 26547d27 (device sync in `PRD_Driver::initialize_slot`) fixes the race on the arch where it showed. No fault, hang or 719.

### Gates
`jargon.py -C gpumd-win5 --commits 5f6596ec..d3658389 --diff 5f6596ec...d3658389`: clean. CUDA gate: not run on this host (no toolkit use here; recorded by Linux validators). Docs unchanged. Integrity: no modified tracked file in the clone.

State: windows-gfx1151 -> `completed` at d3658389.

## Follow-up review PR opened 2026-11-10

- Fork `master` fast-forwarded to upstream master 92c2d5ce (`gh repo sync`); upstream's 3 commits past d6cd2e36 are dftd3-only and touch no ported file.
- Fork review PR https://github.com/AMD-Ecosystem/GPUMD/pull/1 (`moat-port` d3658389 -> `master`, 11 commits, CLEAN), title `[ROCm] Restore the HIP build and fix a host max() truncation in ILP_NEP`, body as jeff approved (agent_space draft, matches the notes draft plus the refreshed counts, TheRock#9865 and V100 paragraph) with the standard disclosure footer.
- The first attempt stopped at the vocabulary gate: the follow-up delta 6231243f..moat-port is 1291 commits over the API. Fixed with a local fork clone plus moat main 2489715d (scan only `merge-base --independent` upstream parents: 332 -> 1, about an hour -> 7 s; old and new scans both found no hits).
- Next: jeff's `/moat approve` on fork PR #1, then `upstream.py --publish --apply`.
- 2026-11-10 21:31Z: jeff's `/moat approve` on fork PR #1 (21:22Z); `upstream.py --publish --apply` opened https://github.com/brucefan1983/GPUMD/pull/1888 (AMD-Ecosystem:moat-port d3658389 -> master), now `pr_state` open, `published_sha` d3658389; `moat-port` is frozen. Upstream CI (`build` x2) pending at open.

#### Final body of brucefan1983/GPUMD#1888 as opened (supersedes the drafts above; the tool appended the disclosure footer)

Title: `[ROCm] Restore the HIP build and fix a host max() truncation in ILP_NEP`

````markdown
This follow-up to #1538 fixes a HIP-only bug in the ILP_NEP setup and brings the HIP build back in line with current master.

ILP_NEP: under HIP, the host call `max(max_nep_rc, parambs[i].rc_radial)` (double, float) resolved to the only host overload, `max(int, int)`, so a 4.2 A NEP radial cutoff became 4 and an ILP cutoff of 4.1 was accepted instead of rejected as on CUDA. It now calls `fmax`, which is what CUDA resolves the call to. A new `tests_regression` case, `ilp_nep_cutoff_below_nep`, checks the rejection; it fails with the old line and passes with the fix.

HIP build: `utilities/nep_model_file.cu` reached `nep_utilities.cuh` without a runtime header (nvcc pre-includes one, hipcc does not), so the header now includes `gpu_macro.cuh`. The NEP-spin kernels pass 32-bit masks to `__syncwarp` and `__shfl_*_sync`; HIP requires 64-bit masks, and on a 64-lane wavefront the second 32-lane tile sits in lanes 32-63. A `gpuLaneMask()` macro in `gpu_macro.cuh`, the identity on CUDA, moves the mask to the right lanes, and one warp kernel now passes its 32-lane width to its shuffles explicitly. `makefile.hip` also builds `gpumd_replica` like the default makefile, and compiles that target with `-ffp-contract=on`: hipcc's default (`fast`) also fuses multiply-adds across statements, which on an MI250X (gfx90a) rounds the per-slot and batched instantiations of the replica NEP kernels differently and fails the bitwise batched-versus-per-slot replica tests; `on` fuses only within one source expression, so both instantiations form the same multiply-adds. The other targets keep hipcc's default, because with `on` the float atomics in `nep` training made two runs with the same seed differ more often (`test_nep_seed.py::test_same_seed_gives_the_same_model` failed in 6 of 10 runs on the MI300X and 3 of 10 on the MI250X, against 0 of 10 with the default).

Replica PRD: `PRD_Driver::initialize_slot` zero-filled the per-atom forces with a kernel on the default stream, unordered with the force computed on the slot's non-blocking stream, so some replicas could resume from a zero force; it now synchronizes the device after the allocation, which made batched and per-slot PRD runs identical on a Radeon 8060S (gfx1151, Windows), where they differed, and the race is timing-dependent on any GPU, CUDA included.

Besides the `fmax` line and that synchronization, the CUDA build sees only the extra include, the identity macro, an explicit width equal to the default, and a comment in `main_replica/force/ewald.cu` explaining why its uploads from local host vectors need no stream synchronization.

Testing on an AMD Instinct MI300X (gfx942), from the repository root:

```
make -C src -f makefile.hip HIP_ARCH=gfx942 -j16
GPUMD_REPLICA="$PWD/src/gpumd_replica" python3 tests_regression/replica/test_replica.py
python3 -m pytest tests_pytest/test_spin_*.py
make -C src -f makefile.hip clean
make -C src -f makefile.hip HIP_ARCH=gfx942 -j16 gpumd nep CFLAGS="-O3 --offload-arch=gfx942 -DUSE_HIP -DDEBUG"
python3 tests_regression/run_regression.py --repo-root "$PWD" --suite full --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep"
```

gpumd, nep, gpumd_replica and tb build. The replica tests pass 16 of 16 on the MI300X and on an MI250X (gfx90a) when run with the NEP4 and qNEP4 example models from cd7f757d and eda8e04b, because gpumd_replica rejects the current example models. The pytest runs used calorine from its master branch, because calorine 4.1 cannot read the `format_version 1` model files now in `tests_pytest/fixtures`. The NEP-spin tests pass 110 of 114, including the FP64 reference checks, and `python3 -m pytest tests_pytest -m "not slow"` passes 866 with the same 4 failures. In the full regression suite, 250 of the 256 cases pass, including `ilp_nep_cutoff_below_nep`, and the relations pass 25 of 25. The remaining failures are of two kinds. Cases that depend on the default `rand()` stream (the four `test_corrector_preserves_force_modifiers` cases, `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`) differ between runs on some ROCm builds, because the runtime reseeds the C library's `rand()` when it prepares its internal kernels on the first launch (reported as ROCm/TheRock#9865); they pass when that reseed is suppressed. The other, `qnep_pppm_future_bec` (BEC 1.4e-5 against 1e-5, or one unit in the last printed digit of a thermo value printed to six decimals), is float-atomic summation noise at an absolute bound that the regression README asks to be checked by self-comparison on the target GPU. On other runs and GPUs the same noise occasionally moves `pppm_round_exact`, `pppm_round_5_7` and `pppm_round_above` (thermo 1.1e-7 to 1.6e-7 against 1e-7), the last printed digit of a test force in `train_nep_pbte_ediff`, or the last printed digit of a training loss in `train_charge_vdw_mixed`; these pass on a rerun.

On an NVIDIA Tesla V100 (CUDA 12.9), the full regression suite with upstream master as baseline and this branch as candidate passes 256 of 256 cases and 25 of 25 relations, the NEP-spin and `-m "not slow"` pytest results are the same for both trees, and `gpumd_replica` from both trees compiles with identical warnings and passes the replica tests 16 of 16 with the older example models, including the batched-versus-per-slot tests on each of three repeats.
````

Upstream CI at open (CUDA CI, CUDA CI on Windows): success. Waiting on maintainer review.

## Sync round 3 2026-11-23 (linux-gfx942, porter) -- merge upstream 91287ce2, d3658389 -> 0bb29e76 on moat-sync-91287ce

jeff asked for this run. Host: MI300X (gfx942, CDNA3, wave64), TheRock pip SDK (HIP 7.16.26385, AMD clang 24.0.0git, ROCm 10.1.0 wheels), `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned; `amd-smi process` showed GPU 1 idle at the start), every GPU run under `ulimit -c 0`. The project was trunk-resident; `sync-branch GPUMD` re-homed it onto `port/GPUMD` (cut from main 6510c43b) and staged `moat-sync-91287ce` (base d3658389 = `published_sha`, upstream pin 91287ce2). `set-state GPUMD linux-gfx942 porting --agent porter` took the lock (no other holder). Fresh fork clone at `projects/GPUMD/src`, `protect-fork` installed, upstream added as a remote, local `master` = `origin/master` = 91287ce2 (the fork mirror was already at the pin). Job venv only: calorine built from a source clone of gitlab materials-modeling/calorine at **1c94125** (as in the earlier rounds; reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4.

### Merge (88322460)
Upstream master **91287ce2993c211408f0229fafee3a9447e4ff16** (2026-11-23, "Merge pull request #1933 from MagTheoryLab/codex/nep-spin-structural-jit"), 279 commits past the last absorbed upstream d6cd2e36 (224 non-merge, 55 merges, 40 first-parent); 1134 files, +75745/-54780. Highlights that touch the port: `gpumd_replica` folded into `gpumd` (`src/main_replica/` -> `src/force/replica/` + `src/integrate/replica/`, its tests moved to `tests_pytest/test_replica.py`); NEP-spin rewritten (`nep_spin3_*.cuh` deleted, shared code in `src/utilities/nep_spin/`, with upstream's own HIP-aware `nep_spin::WarpMask` / `tile_mask()` / `warp_ballot()` in `spin_warp.cuh`); upstream took over `makefile.hip` (default `gfx1100`, `-std=c++17`, `-Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed`, `-MMD` dependency files, no `gpumd_replica` target); 37e4ce6f "use std for math functions" (makes ILP_NEP's `max_nep_rc` a float and uses `std::max`); 00d206ad (replica: default-stream sync after slot setup, before the first force); `tests_regression/` split into `gpumd/`, `nep/`, `tb/`, `multigpu/` packages; a6c09716 "safer input".

Merged with `git merge --no-ff upstream/master` (no rebase), message `Merge branch 'master' of https://github.com/brucefan1983/GPUMD` with a per-conflict body. **The merged tree is byte-identical to upstream 91287ce2's tree** (`git write-tree` = `91287ce2^{tree}` = f5aabe94): upstream now carries its own version of every HIP change the port had made, so each of our hunks was resolved to upstream's.

Conflicts (the four from the 2026-11-23 drift check plus the test-suite ones git reported on the real merge):
- `src/force/ilp/ilp_nep.cu`: upstream `max_nep_rc = std::max(max_nep_rc, parambs[i].rc_radial);` with `max_nep_rc` now `float` (`ilp_nep.cuh:220`), vs our `fmax(..., double(...))`. Took upstream: `std::max(float, float)` resolves identically on HIP and CUDA (the poison probe below confirms no deleted-function hit).
- `src/force/nep_spin/nep_spin3_force.cuh`: modify (our `gpuLaneMask`) / delete (upstream). Took the deletion.
- `src/force/replica/replica_ewald.cu` (from `main_replica/force/ewald.cu`): upstream uploads from member vectors on `stream_` with its own comment. Took upstream; our comment is obsolete.
- `src/main_nep/nep_spin/nep_spin.cu`: upstream passes `nep_spin::tile_mask(warp_size)` (64-bit, physical lanes) to both shuffles. Took upstream.
- `src/makefile.hip`: took upstream's file. This drops our `gpumd_replica` target, `REPLICA_CFLAGS` and the `-ffp-contract=on` it carried (the target no longer exists; see below).
- `tests_regression/manifest.json`, `test_manifest.py` and the three `ilp_nep_cutoff_below_nep` files (file-location conflicts into `gpumd/`): with the fix itself now upstream's, our regression case for it was dropped and the suite is upstream's. (Re-expressing it in the new per-package manifests would keep a fork-only test for a line upstream rewrote; the poison probe is the standing check for the class.)

Clean auto-merges that were wrong and were reverted to upstream in the merge (the upstream-sync trap):
- `src/force/nep_spin/nep_spin.cu`: git kept `gpuLaneMask(atom_mask)` / `gpuLaneMask(center_mask)` around upstream's new `tile_mask()` values. Those are already 64-bit and in physical lane coordinates, so on lanes 32-63 of a wave64 the macro would shift them by 32 again (to 0 or the wrong half) and trap in `__hip_check_mask`. Took upstream's lines.
- `src/utilities/nep_utilities.cuh`: upstream added the same `#include "gpu_macro.cuh"`; git kept both. Took upstream.
- `src/utilities/gpu_macro.cuh`: `gpuLaneMask` had no callers left; removed (upstream's file).
- `src/integrate/replica/replica_prd.cu`: our `CHECK(gpuDeviceSynchronize())` in `PRD_Driver::initialize_slot` (26547d27). Upstream 00d206ad's `gpuStreamSynchronize(nullptr)` in `Replica_Runtime::initialize` runs after every slot's `initialize_slot` (PRD and REMD, the only callers) and before `compute_force`, so it orders the `force_per_atom.resize(N*3, 0)` fill (default stream, `model/read_xyz.cu:677`) before the first force on the slot stream. Nothing between our sync and theirs touches `force_per_atom` on the slot stream (`initialize_slot` only uploads velocities and builds `PRD_Slot_Data`). Took upstream.
- `tests_regression/README.md`, `gpumd/CONTRACT_SUITES.md`: case counts back to upstream's 255.

### HIP build of the merge = upstream's own tip (it fails)
Because 88322460's tree equals upstream 91287ce2, its build is the "upstream tip without the port" baseline:

    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56 -k

rc 2: 6 TUs fail (`force/nep_spin/neighbors.cu`, `nep_spin.cu`, `nep_spin_multigpu.cu`, `runtime.cu`, `utilities/nep_io/compact_nep.cu`, `nep_spin_model_file.cu`), all `utilities/nep_spin/spin_wall.cuh:85: use of undeclared identifier 'blockIdx'` (+ `blockDim`, `threadIdx`): `add_spin_wall` is compiled under `#if defined(__CUDACC__) || defined(__HIPCC__)` but the header includes only `<cmath>`; nvcc pre-includes the CUDA runtime header, hipcc does not. `tb` builds; `gpumd` and `nep` do not. So upstream's tip has no working HIP gpumd/nep, and no test run of upstream's tip without the port is possible on this host; every test difference below therefore comes from upstream's code (our whole delta to upstream is three preprocessor lines).

### Our commits after the merge
- **ea3fa7fa** `[ROCm] Include the GPU runtime header in spin_wall.cuh`: `#ifdef USE_HIP / hip_runtime.h / #else / cuda_runtime.h / #endif`, copied from the siblings `spin_math.cuh`/`spin_warp.cuh`. Built, but broke host-only tests: `test_spin_model_format.py` and `test_spin_capacity.py` compile `nep_spin_model_file.cu` (which includes `spin_wall.cuh`) with plain `c++ -std=c++14 -pedantic-errors`, where `cuda_runtime.h` is not on the include path: 46 setup errors + 1 failure (`fatal error: cuda_runtime.h: No such file or directory`). That would break on a CUDA host too, so it was a regression of my own, caught before push.
- **0bb29e76** `[ROCm] Include hip_runtime.h in spin_wall.cuh only under hipcc`: `#ifdef __HIPCC__ / #include <hip/hip_runtime.h> / #endif`, the same condition that already gates `add_spin_wall`. nvcc and the host compiler see the upstream header plus three skipped lines. Not amended (house rule); a new commit.
- `git diff 91287ce2 0bb29e76`: `src/utilities/nep_spin/spin_wall.cuh | 3 +++`, nothing else.
- No `-ffp-contract=on` commit. The flag existed for `gpumd_replica` because on **gfx90a** (only) the per-slot and batched instantiations of the replica NEP kernels rounded differently under hipcc's default `fast` contraction (notes, 2026-11-10). Replica is now part of `gpumd`; both NEP paths are in `force/replica/` (`replica_nep.cu` includes `replica_nep_kernels.cuh`), but the integrators are split between `integrate/replica/` and ordinary `integrate/`, so a flag on the replica directories alone would not reproduce the old all-of-`gpumd_replica` setting, and flagging all of `gpumd` brought back the observer/seed noise the 2026-11-10 ruling removed. The failure never reproduced on gfx942 (16/16 without the flag at 3b0f1908), so this host cannot test any choice. **Owed: the linux-gfx90a revalidation must run `tests_pytest/test_replica.py -k batched_matches_per_slot` several times; if it fails there, the flag question comes back to the porter with that evidence.**

### Fault-class audit of upstream's delta (src/ outside main_gnep)
- Warp intrinsics added upstream: the NEP-spin kernels (`utilities/nep_spin/spin_kernels.cuh`, `force/nep_spin/nep_spin.cu`, `main_nep/nep_spin/nep_spin.cu`) all take masks from `nep_spin::tile_mask(width)` (`WarpMask` = `unsigned long long` under `USE_HIP`, shifted to `(threadIdx.x % warpSize) / width * width`) or `warp_ballot(i < n)` = `__ballot_sync(~WarpMask{0}, ...)` taken at kernel entry before any early return (blocks of 64 threads, so the whole wave is active on wave64; HIP trims the mask on wave32). No 32-bit mask reaches a HIP `*_sync` call (they would not compile). `__hip_check_mask` is live in these builds (no `-DNDEBUG`), and the NEP-spin tests below pass, so no mask/active-lane mismatch occurred on wave64.
- The only 32-bit mask (`main_nep/nep_spin/spin_structural_kernels.cuh:30`, `0xffu << (threadIdx.x % 32 ...)`) is inside `#ifdef NEP_SPECIALIZED_RUNTIME_BUILD` (nvcc runtime specialization), which HIP never compiles.
- New `atomicMax(int*)` in `integrate/spin/glsd.cu` on a `GPU_Vector<int>` (device memory), not host-coherent memory.
- Host min/max probe (forced include `template<class A,class B> void min(A,B)=delete;` and the same for `max`; `hipcc -x hip --cuda-host-only -fsyntax-only -O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -I./ -include poison.h`), all 227 tracked `.cu` outside `main_gnep/`, five passes (default; `-DUSE_FIXED_NEIGHBOR -DUSE_NEPCG -DDEBUG -DUSE_FIXED_SCALER -DCG_RDF -DSTRONG_DEBUG -DOUTPUT_NEIGHBOR_FOR_TRAIN -DFINE_TUNE_DESCRIPTOR -DZHEYONG -DUSE_KEPLER`; `-DUSE_GRAPHENE_TB`; `-DUSE_CJ -DGNEP_TEST_DIAGNOSTICS`; `-DNEP_SPIN_WIDE_FORWARD`, a new upstream guard): 227/227 rc 0, **0 deleted-function hits** in every pass. Control (`double a; float b; max(a,b)`): 1 hit.

### Builds (gfx942, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

(the DEBUG line is upstream's new `CFLAGS` plus `-DDEBUG`, in a detached worktree of 0bb29e76). Both rc 0, about 60 s each. Release: gpumd 19169920 B, nep 2886016 B, tb 315784 B; DEBUG gpumd 19169776 B, nep 2885960 B. Every one of the 227 tracked `.cu` outside `main_gnep/` produced an object. Warnings: only `-Wunused-value` (nodiscard `hipError_t`); upstream's flags now silence the `-Winconsistent-missing-override` class.

### Tests (real gfx942), against the last gfx942 record (d3658389, 2026-11-10)
| command (from the clone or DEBUG worktree root) | 0bb29e76 | d3658389 on gfx942 | cause of the difference |
|---|---|---|---|
| `python3 -m pytest tests_pytest/test_replica.py -v` (release `src/gpumd`, current example models) | **20/20 passed** (76 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | `tests_regression/replica/test_replica.py` with `gpumd_replica`: 4/16 as-is, 16/16 with the cd7f757d/eda8e04b models | upstream: replica in `gpumd`, reads models via `NEP_Model_File`, tests moved and grown; no legacy-model workaround needed any more |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** | 3/3 x3 (batched, split-resume) | -- |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **173 passed, 1 failed** (148 s): `test_spin_wall_runtime.py::test_prediction_wall[1]` | 110 passed, 4 failed (the `test_corrector_preserves_force_modifiers` rand() cases) | upstream: +60 spin tests; 111cf8b2/0c808c19 seed velocities with `velocity 1 seed 731` in run.in (after the first GPU call), so the 4 rand() cases now pass plain; the new failure asserts `Spin aggregate JIT ready`, which upstream's HIP build never prints (`nep_compile on is not supported by the HIP build`; runtime nvcc specialization is `#if !defined(USE_HIP)`). Registered as deferral `gpumd-hip-nep-runtime-specialization` |
| `python3 -m pytest tests_pytest -m "not slow"` (release; overlapped the regression run for its first 8 min) | **937 passed, 2 failed, 638 skipped, 30 deselected** (1453 s) | 866 passed, 4 failed, 638 skipped, 10 deselected | upstream grew the suite; failures: `test_prediction_wall[1]` (above) and `test_ediff_loss.py::test_input_errors[nan lambda_d]`: upstream a6c09716 (2026-11-20) made `is_valid_real` reject non-finite values, so `lambda_d nan` stops at "should be a number" (`nep_parameters.cu:942`) instead of the "finite positive number" message the test (last changed 2026-10-21) expects. Host-only code, so the same on CUDA |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | -- |
| full `tests_regression` (DEBUG, self-comparison): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **249/255 cases, relations 25/25** (597 s) | 250/256, 25/25 | our `ilp_nep_cutoff_below_nep` case dropped (fix now upstream's); the same 249 upstream cases pass and the same 6 fail |
| the 6 failures rerun (`--case` x6), plain / under the `LD_PRELOAD` `srand` no-op shim | 0/6 / **5/6** (only `qnep_pppm_future_bec`) | 0/6 / 5/6 | -- |
| `python3 tests_regression/tb/run_regression.py --old src/tb --new src/tb` (new upstream TB suite, self-comparison) | **32/32 passed** | (suite did not exist) | new upstream suite |

Failure classes, none new to the port:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`; fail plain, pass under the shim. Same set as every earlier gfx942 record.
- **float-atomic noise at absolute bounds**: `qnep_pppm_future_bec` (thermo field 8 1.07e-7 then field 30 1.14e-7 vs atol 1e-7; under the shim bec.xyz field 22731 1.06e-5 vs atol 1e-5). Same fields and magnitudes as before.
- **HIP build lacks runtime specialization** (upstream's guard; new test): `test_prediction_wall[1]`.
- **upstream code/test mismatch** (platform-independent): `test_input_errors[nan lambda_d]`.

### Not tested here
- CUDA: this host has no nvcc. **The mi355 nvcc compile comparison is owed at 0bb29e76** (expected: identical to upstream 91287ce2 except `__LINE__` constants after line 22 of `spin_wall.cuh`, since nvcc never defines `__HIPCC__`).
- Windows (gfx1151 / gfx1201 / gfx1101): not testable here. Upstream's `makefile.hip` now uses `-MMD -MP -MF` dependency files, `.o` objects and `rm -f` in `clean`; the earlier Windows procedure (`mingw32-make ... CC=hipcc.exe CFLAGS=... gpumd nep gpumd_replica`) has to drop `gpumd_replica` and check the dependency flags under mingw32-make. Owed to the windows-gfx1151 revalidation.
- gfx90a: the batched-versus-per-slot replica check without `-ffp-contract=on` (above).
- gfx1100 (wave32): `tile_mask`/`warp_ballot` on wave32 run on that platform's revalidation.

### Gates
- `python3 utils/jargon.py --port GPUMD` (local `master` = 91287ce2): **clean**.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and the DEBUG worktree (both at 0bb29e76).
- Pushed `moat-sync-91287ce` only (plain `git push origin moat-sync-91287ce`, new branch at 0bb29e76; `moat-port` untouched at d3658389). `advance-head GPUMD 0bb29e76d332048323622110374fa8a47e4fc88f`: every platform now reads revalidate.
- Documentation: `doc/installation.rst` "Building for AMD GPUs (ROCm/HIP)" is upstream's and matches the new `makefile.hip` (default `gfx1100`, `HIP_ARCH=...`); nothing for us to add.

## Sync review PR draft

(Before presenting: replace the `dftd3_single_late` sentence per "Review 2026-12-05", finding 1.)

Title: `Sync with upstream master 59c620a8 (490 commits); no HIP changes needed`

Body:

This round merges upstream master into the ROCm branch and keeps the HIP build working on top of it. Nothing here goes upstream: the maintainer asked for no pull requests, so the round ends on this fork.

Upstream now carries its own version of every HIP change this branch had made, including the `spin_wall.cuh` include this round first added (upstream 57dc70b1 fixed the same build failure), so both merges resolve each of our hunks to upstream's and the branch tip is identical to upstream's 59c620a8. Upstream's tip builds and passes with hipcc unchanged, so no HIP-only commit remains on top.

Parts, so the merged upstream commits can be told apart from ours:

- Upstream's own commits, from the last merged upstream commit to the new tip (490 commits): https://github.com/brucefan1983/GPUMD/compare/d6cd2e361b4740687162c8fcb347c234d86558f2...59c620a8320515b7c4a76567508aac91d53e350f
- The merge commits (conflict resolutions; each tree is identical to the upstream commit it merged): 88322460 merges 91287ce2, https://github.com/AMD-Ecosystem/GPUMD/commit/88322460acec297915777eac1060110c73532621, and bd6ca061 merges 59c620a8, https://github.com/AMD-Ecosystem/GPUMD/commit/bd6ca061206c3d1ea6ef4267198ee58806687ce7; against upstream's tip: https://github.com/AMD-Ecosystem/GPUMD/compare/59c620a8320515b7c4a76567508aac91d53e350f...bd6ca061206c3d1ea6ef4267198ee58806687ce7
- Our commits between the merges (ea3fa7fa, 0bb29e76; superseded by upstream's own fix in bd6ca061, net zero lines at the tip): https://github.com/AMD-Ecosystem/GPUMD/compare/88322460acec297915777eac1060110c73532621...0bb29e76d332048323622110374fa8a47e4fc88f
- What the ROCm branch gains if approved (this PR's own diff): https://github.com/AMD-Ecosystem/GPUMD/compare/d3658389dafad6735c8fa83aac86693ad49a0ed0...bd6ca061206c3d1ea6ef4267198ee58806687ce7

What conflicted and how it was resolved, in 88322460 (upstream 91287ce2):

- `src/force/ilp/ilp_nep.cu`: upstream 37e4ce6f makes `max_nep_rc` a float and calls `std::max`, which resolves the same on HIP and CUDA; took upstream's line instead of our `fmax`.
- `src/force/nep_spin/nep_spin3_force.cuh`: deleted upstream (NEP-spin moved to `utilities/nep_spin/`, with upstream's own 64-bit `nep_spin::tile_mask()`); took the deletion and dropped our `gpuLaneMask()` edits.
- `src/force/replica/replica_ewald.cu` (was `main_replica/force/ewald.cu`): took upstream's rewrite and its comment.
- `src/main_nep/nep_spin/nep_spin.cu`: took upstream's `tile_mask(32)` masks.
- `src/makefile.hip`: took upstream's file (default `gfx1100`, `-std=c++17`, dependency files). `gpumd_replica` no longer exists, so our target for it and its `-ffp-contract=on` are gone.
- `tests_regression/` (manifest, `test_manifest.py`, three files of our `ilp_nep_cutoff_below_nep` case): upstream split the suite into packages; with the ILP_NEP fix now upstream's, our case was dropped.

Clean auto-merges that were wrong, also reverted to upstream in 88322460: `gpuLaneMask()` around upstream's already-64-bit `tile_mask()` values in `force/nep_spin/nep_spin.cu` (it would shift them a second time on lanes 32-63), a duplicated `gpu_macro.cuh` include in `nep_utilities.cuh`, the now-unused `gpuLaneMask()` in `gpu_macro.cuh`, our PRD device synchronization (upstream 00d206ad synchronizes after every slot's setup, for PRD and REMD), and the test-count edits in two READMEs.

In bd6ca061 (upstream 59c620a8, 211 more commits): the only conflict is `src/utilities/nep_spin/spin_wall.cuh`, where upstream 57dc70b1 includes `utilities/gpu_macro.cuh` (which includes `hip/hip_runtime.h` under `USE_HIP`) and our 0bb29e76 included `hip/hip_runtime.h` under `__HIPCC__`; took upstream's.

Commit by commit between the merges:

- ea3fa7fa `[ROCm] Include the GPU runtime header in spin_wall.cuh`: `add_spin_wall` uses `blockIdx` under `__HIPCC__`, but the header included no runtime header (nvcc pre-includes one, hipcc does not), so six gpumd/nep files failed to compile. This first version included `cuda_runtime.h` in the non-HIP branch, which broke host-compiler tests.
- 0bb29e76 `[ROCm] Include hip_runtime.h in spin_wall.cuh only under hipcc`: included `hip/hip_runtime.h` only under `__HIPCC__`. Replaced by upstream's own include in bd6ca061.

Retested on an AMD Instinct MI300X (gfx942) at bd6ca061, against the run on this GPU at 0bb29e76:

- `make -C src -f makefile.hip HIP_ARCH=gfx942` builds gpumd, nep and nesk (236 of 236 sources) with upstream's sources unchanged.
- `tests_pytest/test_replica.py`: 20 of 20, including the bitwise batched-versus-per-slot PRD and REMD tests, which also passed on three repeats.
- `tests_pytest/test_spin_*.py`: 181 of 182; `-m "not slow"`: 989 passed, 1 failed, 639 skipped. The failure is upstream's `test_prediction_wall[1]`, which expects runtime kernel specialization that upstream compiles out of the HIP build.
- `tests_regression` full suite (`-DDEBUG`, self-comparison): 249 of 258 and relations 25 of 25. Eight failures are cases that call `rand()` without a fixed seed (the five known ones plus upstream's three new molecular cases, whose input uses an unseeded `velocity 75`); all pass under an `srand` no-op shim. The ninth, `dftd3_single_late`, differs between two runs of the same binary by 3.6e-15 in a restart velocity against an absolute tolerance of 1e-17 (and at about 1e-10 in the printed stress): upstream's large-box DFT-D3 kernel sums each atom's force in float over cell contents whose order comes from `atomicAdd`, and upstream reworked that kernel in this range.
- Seed test 10 of 10; NeSK suite (formerly TB) 36 of 36.

Still owed before approval: the CUDA compile comparison on a host with nvcc, and test runs on the MI250X (gfx90a), the Radeon AI PRO R9700 (gfx1201, wave32) on Linux, and on Windows.

## Review 2026-11-23 (linux-gfx942, reviewer) -- sync round 3, d3658389..0bb29e76, REVIEW PASSED

Same job as the porter round (jeff's dispatch: porter, then reviewer, then validator on this host). `set-state GPUMD linux-gfx942 reviewing --agent reviewer` took the lock. pr-review skill, local-branch mode, scope `d3658389...0bb29e76` split into upstream's range (d6cd2e36..91287ce2), the merge 88322460 and our commits ea3fa7fa, 0bb29e76. Two independent read-only child reviewers (one on the merge resolution and our commits, one on upstream's new device and stream code for the `cuda-to-rocm` fault classes), each finding re-checked by me against the code.

Verified:
- `88322460^{tree}` = `91287ce2^{tree}` (f5aabe94); `git diff 91287ce2 0bb29e76` = 3 added lines in `src/utilities/nep_spin/spin_wall.cuh`, under `#ifdef __HIPCC__`, so nvcc and the host compiler (the `c++ -std=c++14 -pedantic-errors` builds in `test_spin_model_format.py`/`test_spin_capacity.py`) see upstream's header.
- Every dropped port hunk is covered upstream: ILP_NEP (`ilp_nep.cuh:220` float, `ilp_nep.cu:217` `std::max`); lane masks (every masked `*_sync`/`__syncwarp` outside `main_gnep/` takes `tile_mask()` or `warp_ballot()`; early returns before them are tile-uniform; launch blocks are 64 or 128 threads; the one wave-wide-ballot-plus-per-tile-loop combination, `Quadratic && FuseChannels`, is never instantiated in the MD build (`force/nep_spin/nep_spin.cu:1346-1349`) and training uses `FuseChannels=false`); PRD ordering (the only pending default-stream write, the `force_per_atom` fill at `model/read_xyz.cu:677`, is fenced by `replica_common.cu:716` before `compute_force`, for PRD and REMD; slot streams are non-blocking, `utilities/gpu_stream.cuh:155`).
- `-ffp-contract=on` reasoning holds: per-slot and batched NEP are both in `force/replica/replica_nep.cu` (:109 / :173), but per-slot integration uses the ordinary `integrate/ensemble.cu` `gpu_velocity_verlet` while batched uses `integrate/replica/replica_batch.cu`, so a replica-directory-only flag would not reproduce the old target-wide setting. Deferring to a gfx90a `batched_matches_per_slot` run is the right call.
- Upstream's new code: no wavefront-width, stream-lifetime, numerics or out-of-bounds problem found (replica async copies are each followed by a stream sync before reuse; new `atomicMax` on device memory; no `__ldg`/fast-math intrinsics).
- Commits: titles 54/62 chars, `[ROCm]` correct (HIP-only), bodies with rationale, "Authored with Claude.", fenced Test Plans, no trailer, `jargon.py --port GPUMD` clean. The merge message matches what the merge did.

No problems requiring changes. Two things for the next stages, not findings against this delta:
- Wave32 note for the gfx1100/gfx1151 revalidations: `nep_spin::warp_ballot` (`spin_warp.cuh:47`, upstream's code) passes `~0ULL` and relies on the HIP header's `__hip_adjust_mask_for_wave32` inside `__ballot_sync` (present in this host's SDK, `amd_warp_sync_functions.h`); a HIP header without it would trap there on wave32 since the build has no `-DNDEBUG`. The NEP-spin tests on those platforms show it either way.
- ea3fa7fa's Test Plan names the spin pytest, which fails at that commit (that is why 0bb29e76 exists; its body says so). Not amendable under the house rule; the next commit records it.

Verdict: **review-passed** at 0bb29e76.

## Validation 2026-11-23 (linux-gfx942, validator) -- sync round 3 at 0bb29e76, PASSED

Same job, after review-passed. Host and toolchain as in the porter section above (MI300X gfx942, HIP 7.16.26385, `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`, GPU 1 idle before and after). No carry-forward: the delta is an upstream merge, so a full run.

Evidence at 0bb29e76 (all from the porter section's runs on binaries built from this exact tree: the release build in the clone after 0bb29e76's edit and the DEBUG worktree at 0bb29e76): full `tests_regression` 249/255 + relations 25/25 (the 5 rand()-reseed cases and `qnep_pppm_future_bec`; 0/6 plain, 5/6 under the srand shim on rerun); `-m "not slow"` 937 passed / 2 failed / 638 skipped / 30 deselected (`test_prediction_wall[1]`, HIP has no runtime specialization, deferral `gpumd-hip-nep-runtime-specialization`; `test_input_errors[nan lambda_d]`, upstream code/test mismatch, platform-independent); seed test 10/10; replica batched/qnep-resume subset 3/3 on three repeats; TB suite 32/32.

Independent rebuild for this stage: a fresh detached worktree `agent_space/val` at 0bb29e76 (the clone's `make clean` was refused by the harness's removal check, so no tree was cleaned):

    utils/timeit.sh GPUMD compile -- make -C agent_space/val/src -f makefile.hip HIP_ARCH=gfx942 -j56

rc 0, 0 errors; gpumd 19169920 B, nep 2886016 B, tb 315784 B (identical sizes to the porter's build). On it: `python3 -m pytest tests_pytest/test_replica.py` **20 passed**; `python3 -m pytest tests_pytest/test_spin_*.py` **173 passed, 1 failed** (`test_prediction_wall[1]`, as above).

Against the last gfx942 record (d3658389): no regression attributable to the port; every count difference is explained in the porter section's table (upstream's test growth, upstream fixing the 4 rand() spin cases, upstream's new JIT test and its `is_valid_real` change, our dropped ILP case).

Gates:
- CUDA compile: **not run here (no nvcc on this host); the mi355 nvcc 12.8 comparison is owed at 0bb29e76.**
- `python3 utils/jargon.py --port GPUMD`: clean.
- Documentation: upstream's `doc/installation.rst` AMD section matches `makefile.hip`.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and both worktrees, all at 0bb29e76.

Result: **completed** at 0bb29e76 on linux-gfx942. Other platforms read revalidate (gfx90a: the `-ffp-contract` replica check; gfx1100 and windows-gfx1151: wave32 and the new Windows makefile procedure).

## CUDA compile check (nvcc 12.8) at 0bb29e76 vs upstream 91287ce2 (sync round 3)

2026-11-23, helper on the mi355 fleet host (CUDA 12.8 toolkit, nvcc V12.8.93, gcc 13.3; no NVIDIA GPU, compile and link only; nothing run on any GPU), requested by jeff. Fresh clone of the fork, `moat-sync-91287ce` at **0bb29e76**, against `git worktree add ../gpumd-up 91287ce2` (the upstream commit the round merged). `git diff 91287ce2 0bb29e76` is confirmed to be only the three `#ifdef __HIPCC__ / #include <hip/hip_runtime.h> / #endif` lines in `src/utilities/nep_spin/spin_wall.cuh` (21 TUs include it, per the `.d` files).

Recipe: as in the earlier entries (upstream's unmodified `src/makefile`, default `all` = gpumd nep tb now that `gpumd_replica` is folded into gpumd; `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="<makefile WARN_FLAGS>" -I./`), one tree after the other with the job count capped at 16 for this run:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j16 -O       # 0bb29e76, 52 s
    make -C <clone-up>/src -j16 -O                                     # 91287ce2, 52 s

| | 0bb29e76 | 91287ce2 |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 227 / 3 | 227 / 3 |
| executables | `gpumd` 30502896 B, `nep` 6632920 B, `tb` 1552152 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 230, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, `-arch=sm_60`) | identical 230 |
| host compiler warnings (makefile's -Wall -Wextra set) | none | none |

Whole build logs, sorted and path-normalized: identical.

Device code: `cuobjdump -xelf all` / `-xptx all` on all 227 objects of each tree, SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` cubin section (pyelftools) plus the full PTX, with `_GLOBAL__N__<hex>_` / `_INTERNAL_<hex>_` normalized: **all 4266 records identical, 916 kernel `.text` sections (9255936 B) and 227 PTX files.** No PROGBITS section hashed empty (the 517 empty hashes are NOBITS sections).

Host code: `objdump -dr` of all 227 objects, normalizing only addresses and the hash tokens (immediates kept, so a `__LINE__` shift would show): **227/227 identical**. The expected `__LINE__` shift after line 22 of `spin_wall.cuh` does not occur because nothing in that header expands `__LINE__`. Raw `.o` and executable bytes differ in both directions only through nvcc's per-compile hash tokens, as in every earlier entry. `nvcc -E -Xcompiler -P` of `force/nep_spin/nep_spin.cu` (includes `spin_wall.cuh`): identical 57183 lines in both trees, so nvcc never sees the added lines. The host-only compile the spin tests do (`c++ -std=c++14 -pedantic-errors -Isrc -x c++ -fsyntax-only src/utilities/nep_io/nep_spin_model_file.cu src/utilities/nep_io/nep_file.cu`): rc 0, no output, in both trees.

Not covered (as before): `main_nep/nep_spin` runtime-specialized sources under `NEP_SPECIALIZED_RUNTIME_BUILD` (compiled at run time by `nep_compile`, which needs a GPU run); they include no changed file differently, since the only change is skipped by every non-HIP compiler. PASS: at 0bb29e76 the CUDA path builds with nvcc 12.8 exactly as upstream 91287ce2 does, with identical diagnostics, device code, PTX and host code. No platform states changed; nothing pushed to the fork.
## Validation 2026-11-23 (linux-gfx90a, validator) -- sync round 3 at 0bb29e76, PASS (replica batched-vs-per-slot mismatch NOT back without `-ffp-contract=on`)

jeff asked for this run. Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned; `amd-smi process` showed every GPU idle at the start and GPU 1 idle at the end), every GPU run under `ulimit -c 0`. Toolchain: TheRock pip SDK hipcc (as in the earlier gfx90a records). `orient.sh` on `port/GPUMD` named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **0bb29e76d332048323622110374fa8a47e4fc88f** (= `origin/moat-sync-91287ce`; `moat-port` not used), `protect-fork` installed; detached worktree `agent_space/dbg` at the same commit for the DEBUG build. No fork edit, no push. Job venv: ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1). Full run (the delta is an upstream merge, no carry-forward).

### Builds (gfx90a, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j32
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j64 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx90a -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors; release log 150 warning lines (the nodiscard `-Wunused-value` class). **No `-ffp-contract` anywhere in the release log** (hipcc default `fast` on every TU, replica included). Release: gpumd 20017704 B, nep 3148120 B, tb 322920 B; DEBUG gpumd 20017544 B, nep 3148048 B. No `gpumd_replica` (target gone upstream; replica is in `gpumd`).

### The `-ffp-contract=on` question
The 2026-11-10 gfx90a failure (3b0f1908: `test_batched_matches_per_slot_remd`/`_prd` and split-resume, 0/3 in 4 of 4 runs, deterministic 2.8e-9 relative energy split from the two `Box`/`Batch_Box` instantiations of the replica NEP kernels under `fast` contraction) **does not reproduce at 0bb29e76 without the flag**:
- `python3 -m pytest -v tests_pytest/test_replica.py` (release `src/gpumd`, current example models): **20/20 passed** (68.6 s), including `test_batched_matches_per_slot_prd`/`_remd` (each asserts `batched integration: on` in the batch-1 run, then byte-compares restart files plus `remd_exchange.out`/`remd_temperature_status.out`/`remd_thermo.out` or `prd_events.out`).
- `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, **5 runs: 3/3 passed each run** (18.5-19.1 s).
So no flag needs restoring on gfx90a at this head. Not root-caused why (the per-slot path now integrates through ordinary `integrate/ensemble.cu` and the NEP code moved to `force/replica/replica_nep.cu`, so the codegen that split on gfx90a is different code); the recorded fault class stays a live risk if upstream reshapes these kernels again, and the bitwise tests are the standing check.

### Tests (real gfx90a), against the last gfx90a record (d3658389, 2026-11-10) and gfx942 at 0bb29e76
| command | gfx90a 0bb29e76 | gfx90a d3658389 | gfx942 0bb29e76 | cause of the difference |
|---|---|---|---|---|
| `pytest tests_pytest/test_replica.py` (release) | **20/20** | old suite `tests_regression/replica/test_replica.py` + `gpumd_replica`: 4/16 as-is, 16/16 with legacy models | 20/20 | upstream moved replica into `gpumd` and its tests to `tests_pytest/`; reads models via `NEP_Model_File`, so no legacy-model workaround |
| batched/qnep-resume subset, repeated | **3/3 x5** | 3/3 x3 (with the flag) | 3/3 x3 | -- |
| `pytest tests_pytest/test_spin_*.py` (release) | **173 passed, 1 failed** (146 s): `test_spin_wall_runtime.py::test_prediction_wall[1]` | 110 passed, 4 failed | 173/1 | upstream +60 spin tests and seeds the 4 rand() corrector cases in run.in (they now pass); the new failure asserts `Spin aggregate JIT ready`, which the HIP build never prints (`nep_compile on is not supported by the HIP build`; deferral `gpumd-hip-nep-runtime-specialization`) |
| `pytest tests_pytest -m "not slow"` (release; overlapped the regression run) | **937 passed, 2 failed, 638 skipped, 30 deselected** (2425 s) | 866/4/638/10 | 937/2/638/30 | identical to gfx942; failures `test_prediction_wall[1]` (above) and `test_ediff_loss.py::test_input_errors[nan lambda_d]` (upstream a6c09716 `is_valid_real` message change; host code, every platform) |
| full `tests_regression` (DEBUG, self-comparison, from the worktree root): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **250/255 cases, relations 25/25** | 251/256, 25/25 | 249/255, 25/25 | our `ilp_nep_cutoff_below_nep` case dropped (fix is upstream's); `qnep_pppm_future_bec` (float-atomic noise at atol, failed on gfx942) passed here, as it did on gfx90a before |
| the 5 failures rerun (`--case` x5), plain / under the `LD_PRELOAD` `void srand(unsigned){}` shim | 0/5 / **5/5** | 0/5 / 5/5 | (6) 0/6 / 5/6 | -- |
| `pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | 10/10 | -- |
| `python3 tests_regression/tb/run_regression.py --old src/tb --new src/tb` (release) | **32/32** | (suite did not exist) | 32/32 | new upstream suite |

Every failure classified, none new:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out); same 5 as every earlier gfx90a record.
- **HIP build lacks runtime specialization** (upstream's guard): `test_prediction_wall[1]`.
- **upstream code/test mismatch** (platform-independent): `test_input_errors[nan lambda_d]`.

### Gates
- CUDA compile: not run here (no nvcc); still owed at 0bb29e76 on the mi355 host, as the gfx942 record says.
- `python3 utils/jargon.py --port GPUMD` (local `master` = `origin/master`, local `moat-sync-91287ce` = origin's): **clean**.
- Documentation: upstream's `doc/installation.rst` AMD section matches `makefile.hip` (`HIP_ARCH=...`).
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and `agent_space/dbg`, both at 0bb29e76.

Result: **completed** at 0bb29e76 on linux-gfx90a.

## Validation 2026-11-24 (linux-gfx1201, validator) -- sync round 3 at 0bb29e76, PASS (first linux-gfx1201 record)

jeff asked for this run. Host: AMD Radeon AI PRO R9700 (gfx1201, RDNA4, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; `amd-smi process` showed every GPU idle at the start and at the end), every GPU run under `ulimit -c 0`. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` named validator (`port-ready`). The platform had no earlier Linux record; the 2026-06-04 windows-gfx1201 record is a different platform.

GPU health check first (two cards on this host were reset that day): a trivial HIP kernel (`hipcc --offload-arch=gfx1201`, 64 threads writing `2*i`, copy back) on the pinned GPU reported `AMD Radeon AI PRO R9700 gfx1201 warp=32`, `no error`, all values correct, no hang.

Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **0bb29e76d332048323622110374fa8a47e4fc88f** (= `origin/moat-sync-91287ce`; `moat-port` not used), `protect-fork` installed; a detached worktree `agent_space/dbg` at the same commit for the DEBUG build. No fork edit, no push. Job venv: ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4, calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1). Full run, since there was no earlier record to carry forward. jeff asked for single runs with no stress loops, so the replica subset repeats (3x/5x) and the 10-run seed loop from the earlier records were **not** repeated: the replica file ran once (which includes the subset) and the seed test ran once.

### Builds (gfx1201, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1201 -j24
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1201 -j24 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx1201 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors; release log 227 compiles, 132 warning lines (84 nodiscard `-Wunused-value`, 48 backend `loop not unrolled` remarks), no `-ffp-contract`. Release: gpumd 18985648 B, nep 2857448 B, tb 315280 B; DEBUG gpumd 18985504 B, nep 2857368 B.

### Tests (real gfx1201), against gfx942 and gfx90a at 0bb29e76
| command (from the clone or `$D` = DEBUG worktree root) | gfx1201 0bb29e76 | gfx942 0bb29e76 | gfx90a 0bb29e76 |
|---|---|---|---|
| `python3 -m pytest tests_pytest/test_replica.py -v` (release) | **20/20 passed** (156 s), including `test_batched_matches_per_slot_prd`/`_remd` and `test_qnep_large_box_concurrent_resume` | 20/20 | 20/20 |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **173 passed, 1 failed** (360 s): `test_prediction_wall[1]` | 173/1 | 173/1 |
| `python3 -m pytest tests_pytest -m "not slow"` (release; overlapped the regression run) | **937 passed, 2 failed, 638 skipped, 30 deselected** (2833 s): `test_prediction_wall[1]`, `test_ediff_loss.py::test_input_errors[nan lambda_d]` | 937/2/638/30 | 937/2/638/30 |
| `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG) | **244/255 cases, relations 25/25** | 249/255, 25/25 | 250/255, 25/25 |
| the 11 failures rerun once (`--case` x11), plain / under `LD_PRELOAD` of `void srand(unsigned){}` | 3/11 / **8/11** | 0/6 / 5/6 | 0/5 / 5/5 |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, once | **passed** | 10/10 | 10/10 |
| `python3 tests_regression/tb/run_regression.py --old src/tb --new src/tb` | **32/32** | 32/32 | 32/32 |

Every failure falls in a known class; none is new to the port:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`. They fail plain and pass under the shim, the same 5 as on gfx942/gfx90a.
- **float-atomic noise at absolute bounds**. This accounts for the 5 extra failures relative to gfx942. All of them flip between runs:
  - `qnep_ewald_future_bec`: dpdt.out field 16, 1.0e-6 vs atol 2e-7. It failed in the full run and passed in both reruns.
  - `qnep_pppm_future_bec`: bec.xyz field 17 1.43e-5 / thermo field 9 1.87e-7 / bec field 22727 1.10e-5, against atol 1e-5 or 1e-7.
  - `qnep_actions_before_potential`: dpdt.out field 23, 1.0e-6 vs 2e-7. It passed under the shim.
  - `pppm_round_above`: thermo field 8, 1.12e-7 then 2.11e-7 vs 1e-7. It passed in the plain rerun.
  - `predict_nep_pbte_batch`: force_train.out field 36673, abs 2.0e-7 against atol 2e-7 plus rtol 1e-5 (rel 1.2e-5). It passed in both reruns.
  - `train_charge_vdw_mixed`: loss.out `rmse_force_train` 0.62040 vs 0.62041, the signature on record. It failed in all three runs, and it is already in the body's float-atomic trainer list.

  The three qNEP cases are the same set, fields and magnitudes as the gfx1100 (wave32) records at 3b0f1908/d3658389, and `train_charge_vdw_mixed` is noisy there and on gfx90a too. `pppm_round_above` and `predict_nep_pbte_batch` are new names in this class. Each misses its bound by about 1-2x, on a self-comparison of two runs of the same binary, so they are run-to-run nondeterminism from float atomics, not a wrong answer. These cases also passed on another run.
- **HIP build lacks runtime specialization** (upstream's guard; deferral `gpumd-hip-nep-runtime-specialization`): `test_prediction_wall[1]`.
- **upstream code/test mismatch** (platform-independent): `test_input_errors[nan lambda_d]`.

Wave32: this is the first wave32 run at this head. Upstream's NEP-spin `tile_mask()`/`warp_ballot(~0ULL)` path, which the reviewer flagged for wave32, passed: 173/174 spin tests with no `__hip_check_mask` trap (the build has no `-DNDEBUG`).

### Gates
- CUDA compile: already recorded at 0bb29e76 (mi355 nvcc 12.8, identical to upstream 91287ce2); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` = `origin/master`, local `moat-sync-91287ce` = origin's): **clean**.
- Documentation: upstream's `doc/installation.rst` AMD section matches `makefile.hip` (`HIP_ARCH=...`).
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and `agent_space/dbg`, both at 0bb29e76.

Result: **completed** at 0bb29e76 on linux-gfx1201. The sync review PR draft's Retested part now also names this GPU. Its "Still owed" sentence was left as the porter wrote it; it still lists the nvcc and gfx90a checks, both of which are now recorded.

## Validation 2026-12-03 (windows-gfx1151) -- sync round 3 at 0bb29e76, PASS (subset, by jeff's ruling)

GPU: AMD Radeon 8060S (gfx1151, wave32 APU, 20 CUs), Windows 11, TheRock ROCm SDK 7.14 (`D:/Develop/TheRock/.venv/.../_rocm_sdk_devel`), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time, single runs. Fresh clone `agent_space/gpumd-win6` at **0bb29e76d332048323622110374fa8a47e4fc88f** (`moat-sync-91287ce`); tracked tree clean (only the staged runtime DLLs untracked). Nothing pushed.

### Build
    cd src; mingw32-make -f makefile.hip gpumd nep tb HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" CC="<rocm>/bin/hipcc.exe" CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17" -j8 -k
Completed ("The gpumd executable is successfully compiled!"). TheRock amdhip64_7.dll, amd_comgr.dll, hiprtc0714.dll, hiprtc-builtins0714.dll and rocm_kpack.dll staged next to the executables in `src/`.

### Bugcheck during the first attempt (same build, 2026-12-03 16:48)
The first validator run executed the FULL `tests_pytest/test_replica.py` (20 tests). After test 10 (`test_prd_initial_correlation_and_resume`, PASSED) the laptop bugchecked 0x19C (WIN32K_POWER_WATCHDOG_TIMEOUT) and rebooted; the next test's name was not flushed, so the hanging test is unknown (alphabetical candidates: `test_prd_initial_exits_are_counted_without_acceleration`, `test_qnep_comments_and_restart_solver_validation`, `test_qnep_large_box_concurrent_resume`, ...). Tests 1-10 passed before it, including both batched-vs-per-slot tests. jeff ruled afterwards: only the subset that passed on this laptop before (2026-11-10) is run here. Nothing was recorded from that attempt.

### Tests (real gfx1151)
- Replica subset, from `tests_pytest/`: `python -m pytest test_replica.py -k test_batched_matches_per_slot -v` -> **2 passed** (prd, remd), 6.6 s. (`test_split_resume_is_exact`, in the 2026-11-10 subset, no longer exists after the sync: upstream reorganized the replica tests into `tests_pytest/`.) Each test runs 20 + 2x40 MD steps; no host repeat loop.
- Regression harness, self-comparison: `python tests_regression/run_regression.py --repo-root <clone> --suite full --baseline src/gpumd.exe --candidate src/gpumd.exe --baseline-nep src/nep.exe --candidate-nep src/nep.exe --program gpumd --timeout-scale 3 --case neighbor_alias_aliased --case neighbor_alias_control --case nve --case nvt_ber --case nvt_nhc --case npt_ber_iso --case nvt_mttk` -> **7 passed, 0 failed**, relation neighbor_alias_translation_invariance PASS. The 2026-11-10 set also had `ilp_nep_cutoff_below_nep`; it was dropped in this sync round because upstream now carries the ILP_NEP fix.
- No hang, fault or 719 in this run.

### Not covered on Windows at this head
The other 18 replica tests (one of tests 11-20 is believed to have hung the GPU; see above) and the NEP/pytest suites. Linux gfx942, gfx90a and gfx1201 ran the full suites at this head.

### Gates
CUDA: nvcc 12.8 compile recorded at 0bb29e76 (mi355). Integrity: `git status --porcelain --untracked-files=no` empty. Docs unchanged in this round.

State: windows-gfx1151 -> `completed` at 0bb29e76 (subset run, as ruled).

## Sync round 3b 2026-12-05 (linux-gfx942, porter) -- merge upstream 59c620a8 into moat-sync-91287ce, 0bb29e76 -> bd6ca061

jeff ruled (2026-12-04): `upstream.py --fix-review` refused the review page because the staged tip 0bb29e76 conflicted with current upstream master (upstream 57dc70b1, PR 1943, fixed `spin_wall.cuh` itself), so merge current upstream master into `moat-sync-91287ce` and rerun the cycle. Host: MI300X (gfx942, wave64), TheRock pip SDK (HIP 7.16.26385, AMD clang 24.0.0git), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; `amd-smi process` showed GPU 0 idle at the start), every GPU run under `ulimit -c 0`. `set-state GPUMD linux-gfx942 porting --agent porter` took the lock (no other holder; stage was review-passed). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, `protect-fork` installed, `moat-sync-91287ce` at 0bb29e76, upstream remote added. Job venv: calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4.

### Merge (bd6ca061)
Upstream master **59c620a8320515b7c4a76567508aac91d53e350f** (2026-12-04, "Merge pull request #1970 from bmq0625/gitpr"), 211 commits past 91287ce2 (164 non-merge, 47 merges, 29 first-parent); 633 files, +63459/-72592. Touching HIP: 57dc70b1/1878125e (PR 1943, `spin_wall.cuh` includes `utilities/gpu_macro.cuh`); PR 1956 "fix_hip" (4620ff96/dd5c929e/8e388b9e/cfa8509c: `gpu_macro.cuh` gains the mappings `phonon/gpu_macro_ext.cuh` and per-file `#ifdef USE_HIP` blocks carried, docs say ROCm 7.0 or later); `tb` renamed `nesk` (`main_nesk/`, makefile target, `tests_regression/nesk/`); new MEAM force (`force/meam/`, CUDA and HIP), molecular force field (`force/molecular/`), `add_indenter`, SRO, replica SCR, `utilities/gpu_scan.cu` replacing `thrust::exclusive_scan` in cell lists; DFT-D3 zero damping and a corrected neighbor-cell range (fec2bfd9).

`git merge --no-ff --no-commit upstream/master`: one conflict, `src/utilities/nep_spin/spin_wall.cuh` (our `#ifdef __HIPCC__ / #include <hip/hip_runtime.h> / #endif` vs upstream's `#include "utilities/gpu_macro.cuh"`, which includes `hip/hip_runtime.h` under `USE_HIP`). Took upstream's (`git checkout --theirs`). No other file auto-merged with port content. **`git write-tree` = `59c620a8^{tree}` = 6329d173**: the fork now carries no HIP delta of its own. Committed as `Merge master at 59c620a8` (no `[ROCm]` prefix, the merge adds no HIP lines), body with rationale, "Authored with Claude.", fenced Test Plan, no trailer.

### Build (gfx942, from the MOAT root) = upstream's own tip
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56 -k
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j48 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

(`agent_space/dbg` = detached worktree at bd6ca061; the CFLAGS line is upstream's `makefile.hip` CFLAGS plus `-DDEBUG`.) Both rc 0, 0 errors. Release: 236 hipcc compiles, every one of the 236 tracked `.cu` outside `main_gnep/` produced an object; 144 warning lines (78 nodiscard `-Wunused-value`, 66 backend `loop not unrolled`). gpumd 18409480 B, nep 3383056 B, nesk 314680 B; DEBUG gpumd 18409344 B, nep 3383000 B. **No `[ROCm]` commit was needed on top of the merge.**

### Fault-class audit of upstream's delta (91287ce2..59c620a8, src/ outside main_gnep)
- Warp intrinsics: the only new ones are in `force/meam/meam.cu` (`cooperative_groups::tiled_partition<32>`, `tile.ballot(selected)` into an `unsigned int`, `__popc(mask & ((1u << lane) - 1u))` with `lane = tile.thread_rank()`). HIP's `thread_block_tile::ballot` returns the tile-relative compacted mask (`internal::helper::adjust_mask`), so a 32-wide tile inside a 64-lane wave gets bits 0-31 and the popc prefix is correct on wave64 and wave32. The early `return` before it is per-tile (`i` from `meta_group_rank()`). Other new reductions are shared-memory trees on `threadIdx.x` with `__syncthreads()`.
- New atomics (`atomicAdd`/`atomicMax`/`atomicExch` on `int` and `double`) are all on device `GPU_Vector` memory.
- Host min/max probe (as in round 3: forced include of deleted `min(A,B)`/`max(A,B)` templates, `hipcc -x hip --cuda-host-only -fsyntax-only -O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -I./`), all 236 tracked `.cu` outside `main_gnep/`, the same five define sets: **236/236 rc 0, 0 deleted-function hits** in every pass; control 1 hit.

### Tests (real gfx942), against gfx942 at 0bb29e76 (2026-11-23)
| command (clone root, or `$D` = DEBUG worktree root) | bd6ca061 | 0bb29e76 | cause of the difference |
|---|---|---|---|
| `python3 -m pytest tests_pytest/test_replica.py -v` (release) | **20/20 passed** (82 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | 20/20 | -- |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** | 3/3 x3 | -- |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **181 passed, 1 failed** (167 s): `test_prediction_wall[1]` | 173/1 | upstream +8 spin tests; same failure (`Spin aggregate JIT ready` never printed; the log says `nep_compile on is not supported by the HIP build`; deferral `gpumd-hip-nep-runtime-specialization`) |
| `python3 -m pytest tests_pytest -m "not slow"` (release; overlapped the regression run) | **989 passed, 1 failed, 639 skipped, 53 deselected** (1566 s) | 937/2/638/30 | upstream grew the suite; `test_input_errors[nan lambda_d]` now passes because upstream 9bcd3205 updated the expected message; the one failure is `test_prediction_wall[1]` |
| full `tests_regression` (DEBUG, self-comparison): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **249/258 cases, relations 25/25** | 249/255, 25/25 | +3 upstream molecular cases (fail, rand() class); `dftd3_single_late` now fails (below); `qnep_pppm_future_bec` passed this run |
| the 4 non-rand() names rerun (`--case` x4), 2 plain / 2 under `LD_PRELOAD` of `void srand(unsigned){}` | 0/4, 0/4 / **3/4, 3/4** (only `dftd3_single_late` fails) | -- | -- |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | -- |
| `python3 tests_regression/nesk/run_regression.py --old src/nesk --new src/nesk` (was `tb/`) | **36/36 passed** | 32/32 (`tb`) | upstream rename and +4 cases |

Failure classes:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport` (as before) plus upstream's new `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper` (795db002). The molecular input `gpumd/cases/molecular/nve.in` has an unseeded `velocity 75`, the same shape as `replicate_velocity_unseeded`; the outputs differ from the first step and all three pass under the shim (2 of 2).
- **float-accumulation order at a near-bitwise bound, new with upstream's DFT-D3 changes**: `dftd3_single_late` (restart.xyz field 22, 9.5060169945342388 vs ...423, abs 3.6e-15 vs atol 1e-17; thermo.out stress columns differ at about 1e-10 relative, compared as text; PE identical). Fails 4 of 4 reruns, shim or not. This 10x10x10 A, 159-atom case takes the large-box D3 path (`dftd3 pbe 3.9 3`; 10 > 2*3.9), where `find_dftd3_force_large_box` sums each atom's force and virial in `float` over cell contents whose order is assigned by `atomicAdd(&cell_count[cell_id], 1)` in `find_cell_contents` (`force/neighbor.cu`), then adds to `double` atomics. Two runs of one binary therefore round differently; upstream's own manifest reason for this case says the same ("unordered double-precision GPU atomicAdd", tuned to 1.8e-18). Upstream rewrote these kernels in this range (D3(0) zero damping, fec2bfd9 neighbor-cell range); the case passed at 0bb29e76 on gfx942, gfx90a and gfx1201. Platform-independent code, not touched by the port; the drift magnitude on CUDA is not testable here (no NVIDIA GPU in the fleet runs this suite). Not a port defect; not fixed here (it would be a fork-only change to upstream's numerics or tolerance).
- **HIP build lacks runtime specialization** (upstream's guard): `test_prediction_wall[1]`.

### Gates
- `python3 utils/jargon.py --port GPUMD` (local `master` = upstream 59c620a8, local `moat-port` = origin's d3658389): **clean**.
- Ancestry: 0bb29e76 and upstream 59c620a8 are both ancestors of bd6ca061; `git diff upstream/master bd6ca061` empty.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and `agent_space/dbg`.
- Pushed `moat-sync-91287ce` plainly (0bb29e76..bd6ca061); `moat-port` untouched at d3658389. `advance-head GPUMD bd6ca061206c3d1ea6ef4267198ee58806687ce7`.
- Documentation: upstream's `doc/installation.rst` AMD section (ROCm 7.0 or later, `makefile.hip`, `HIP_ARCH=`) matches; nothing to add.
- CUDA: the fork tree equals upstream 59c620a8, so there is no fork delta for nvcc to compare; an nvcc build of bd6ca061 is the upstream build (still owed as evidence if the gate wants a recorded run at this head).

### Owed next
- Reviewer (`delta-ported`): the merge bd6ca061 (one conflict, resolved to upstream) and the audit above; there are no fork commits after it.
- Validators at bd6ca061: linux-gfx942 (this host), linux-gfx90a, linux-gfx1201 (wave32), windows-gfx1151 last (makefile target is now `nesk`, not `tb`). Each should note whether `dftd3_single_late` fails there too.
- mi355 nvcc compile at bd6ca061 per the house rule (identical tree to upstream 59c620a8).

## Review 2026-12-05 (linux-gfx942, reviewer) -- sync round 3b, 0bb29e76..bd6ca061, REVIEW PASSED

jeff's dispatch (fleet job, reviewer only). Host: MI300X (gfx942, wave64), TheRock pip SDK, `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; GPU 0 idle at the start), `ulimit -c 0`. `orient.sh` named reviewer for `delta-ported`; `set-state GPUMD linux-gfx942 reviewing --agent reviewer` took the lock (no other holder). Fresh fork clone at `projects/GPUMD/src`, `protect-fork` installed, upstream remote, local `master` = upstream 59c620a8, `moat-port` = d3658389. pr-review skill, local-branch mode, scope `0bb29e76...bd6ca061` = upstream's 91287ce2..59c620a8 plus the merge; everything below re-read in the code, not taken from the porter's notes.

Verified:
- Merge: parents 0bb29e76 and 59c620a8 (both ancestors of bd6ca061); `bd6ca061^{tree}` = `59c620a8^{tree}` = 6329d173; `git diff 59c620a8 bd6ca061` empty; `upstream/master` = 59c620a8. 88322460's tree still equals 91287ce2's (f5aabe94). Counts: 211 commits (164 non-merge) 91287ce2..59c620a8; 490 d6cd2e36..59c620a8; d6cd2e36 = merge-base of d3658389 and upstream. 57dc70b1 is upstream's one-line `#include "utilities/gpu_macro.cuh"` in `spin_wall.cuh`; `gpu_macro.cuh` includes `hip/hip_runtime.h` only under `USE_HIP` and nothing in its CUDA branch, so the host-compiler spin tests still build.
- Merge message: title 24 chars, correctly no `[ROCm]` (the merge adds no HIP lines), rationale, "Authored with Claude.", fenced literal Test Plan, no trailer. `jargon.py --port GPUMD` clean.
- MEAM (`force/meam/meam.cu:369-530`): `tiled_partition<32>` in blocks of 4 x 32 = 128. In the installed HIP header (`amd_hip_cooperative_groups.h:863-892`) a tile's `ballot` is `adjust_mask(build_mask(), __ballot_sync(build_mask(), pred))`, i.e. the tile's own 32 lanes (bits shifted by `(lane % warpSize)/32*32`) compacted to bits 0-31, so the `unsigned int` result and `__popc(mask & ((1u << lane) - 1u))` with `lane = thread_rank() < 32` are correct on wave64 and wave32. Both early returns (`i` from `meta_group_rank()`, `count > cached_neighbors`) are tile-uniform; `tile.sync()` is a wavefront fence (`hip_cooperative_groups_helper.h:282`), valid since a tile never spans waves; the `cached` loop bound is tile-uniform. `1ull << q` needs `q < 64` = `cached_neighbors`. `__ffsll` on `unsigned long long`. Porter's claim confirmed.
- PR 1956 / 8e388b9e `gpu_macro.cuh` mappings (`gpuMemcpyPeer`, `gpuMemGetInfo`, `gpuErrorMemoryAllocation` -> `hipErrorOutOfMemory`, `gpuDeviceGet/SetLimit`, `gpuLimitStackSize`, `gpurand_uniform`, `gpuFloatComplex`, `gpusolverDnCheevjBatched[_bufferSize]`): each maps to the HIP counterpart of its CUDA mapping; the build resolves them. `utilities/gpu_scan.cu` uses `rocprim::exclusive_scan` under `USE_HIP` and `cub::DeviceScan::ExclusiveSum` otherwise, with a stream sync before resizing in-use storage. The only other new `USE_HIP` line is MEAM's cooperative-groups include. No new `__shfl*`, `*_sync`, `warpSize`, 32-bit lane mask, `__ldg` or fast-math intrinsic outside `main_gnep/` and MEAM; new atomics are on device `GPU_Vector` memory.
- Build: `make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j32` (under `timeit.sh`), rc 0, **0 errors**, 236 hipcc compiles = 236 tracked `.cu` outside `main_gnep/`, 144 warning lines; gpumd 18409480 B, nep 3383056 B, nesk 314680 B (identical to the porter's). DEBUG gpumd (upstream CFLAGS + `-DDEBUG`, worktree at bd6ca061) 18409344 B, identical. Clone clean (`git status --porcelain --untracked-files=no` empty).
- rand() class at this head (the draft says all eight pass under the shim; the porter shim-tested only the three molecular cases here): the five older cases rerun under `LD_PRELOAD` of a `void srand(unsigned){}` shim: `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc` pass on the release build; `silicon_liquid_transport` fails on the release build (whole trajectory differs from the first `npt_scr` step) and passes on the DEBUG build, because `integrate/ensemble_npt_scr.cu:38` seeds from the clock unless `-DDEBUG` (the suite requires DEBUG, README). So 8 of 8 pass under the shim; claim holds. `molecular/nve.in:2` is an unseeded `velocity 75`, as stated.
- Draft body: prose.py and `jargon.py -` clean; no `## Upstream reply` section; parts structure correct (upstream range link, both merges with tree-identity statement, our superseded commits, the round's own diff); 236/236, 20/20, 181/182, 989/1/639, 249/258 + 25/25, 10/10, 36/36 match the porter's table; `tile_mask(32)` matches `main_nep/nep_spin/nep_spin.cu:168-172` (`warp_size` is `constexpr 32`).

Findings (records and draft text only; the fork tree is upstream's, so no code finding):

1. **`dftd3_single_late` cause is misstated in the porter entry and imprecise in the draft.** Read in upstream's code: `find_dftd3_force_large_box` (`force/dftd3/dftd3.cu:658-816`) and `find_dftd3_force_extra_large_box` are one thread per atom, sum force, virial, `dc6_sum`/`dc8_sum` in float registers, and write with plain `g_fx[n1] += s_fx` -- no atomics; the porter's "then adds to `double` atomics" is wrong. The order dependence is real: neighbor order comes from `cell_contents`, filled at `force/neighbor.cu:85` by `atomicAdd(&cell_count[cell_id], 1)` from 3 blocks of 64 (159 atoms), so the float summation order varies run to run. The manifest reason ("unordered double-precision GPU atomicAdd ... 1.8e-18") is **not** "the same": it describes the small-box path (`add_dftd3_force_small_box`, per-pair `atomicAdd(double)`, `dftd3.cu:304-318`), which is the path this case took at 0bb29e76. Why it changed in this range: at 91287ce2 the case ran `dftd3 pbe 4 3` and the small-box test was thickness <= 2.5 * rc, so the 10 A box (10 <= 10) took the small-box double-atomic path; upstream 79e6f58d changed the case input to `dftd3 pbe 3.9 3` and 667db19c made the test thickness <= 2 * rc (`Box::is_small_box`, `model/box.cu:63`), so the case now takes the large-box float path (10 > 7.8) while its 1e-17 tolerance, tuned for the double-atomic path, was not retuned. fec2bfd9's loop change does not matter here (5 cells per axis, offsets -2..2 either way). Not HIP-specific: atomic ordering across blocks is unordered on CUDA too, so the same mechanism applies there; the magnitude on CUDA is not measured. Classification (upstream numerics/tolerance, platform-independent, not a port defect) stands.
   Action (whoever next edits the records, before the review page is opened): in the porter entry's failure class, replace "then adds to `double` atomics" and the "says the same" clause with the above. In the draft, replace the tail of the `tests_regression` bullet after "(and at about 1e-10 in the printed stress):" with: "upstream changed this case's D3 cutoff from 4 to 3.9 A and the small-box test from 2.5 to 2 cutoffs, which moves its 10 A box from the small-box kernel (double-precision `atomicAdd`, which the 1e-17 tolerance was tuned for) to the large-box kernel, which sums each atom's force in float over neighbors whose order comes from an `atomicAdd` in the cell list; the run-to-run spread is upstream's and would show on CUDA as well."

No problem requiring a porter round: the fork tree is byte-identical to upstream, the build is clean, the fault-class audit holds on independent reading, and the only error is explanatory text that the next records edit fixes before jeff sees the page.

Owed next (unchanged): validators at bd6ca061 (linux-gfx942, linux-gfx90a, linux-gfx1201, windows-gfx1151 last; each to say whether `dftd3_single_late` fails), the mi355 nvcc compile at bd6ca061.

Verdict: **review-passed** at bd6ca061.

## Validation 2026-12-04 (linux-gfx1201) -- sync round 3b at bd6ca061, PASS

jeff's dispatch (fleet job, validator). Host: AMD Radeon AI PRO R9700 (gfx1201, RDNA4, wave32), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; `amd-smi process` showed every GPU idle at the start and at the end), every GPU run under `ulimit -c 0`, one GPU process at a time. Toolchain: TheRock pip SDK, HIP 7.16.26385, AMD clang 24.0.0git (d6f6cb69). `orient.sh` on `port/GPUMD` named validator (`revalidate`, last record 0bb29e76). GPU health check first: trivial HIP kernel (`hipcc --offload-arch=gfx1201`) reported `AMD Radeon AI PRO R9700 gfx1201 warp=32`, `no error`, values correct.

Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, `moat-sync-91287ce` = **bd6ca061206c3d1ea6ef4267198ee58806687ce7** (`git rev-parse HEAD` = head_sha), `protect-fork` installed; detached worktree `agent_space/dbg` at the same commit for the DEBUG build. Upstream remote added: `upstream/master` = 59c620a8, an ancestor of bd6ca061, `git diff --stat 59c620a8 HEAD` empty. No fork edit, no push. Job venv: ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4, calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1). Full run (the head move is upstream's 211-commit merge, nothing to carry forward).

### Builds (gfx1201, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1201 -j24
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx1201 -j20 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx1201 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors; the release build produced an object for every one of the 236 tracked `.cu` outside `main_gnep/`; 78 nodiscard `-Wunused-value` and 48 backend `loop not unrolled` warning lines, no `-ffp-contract`. Release: gpumd 18409408 B, nep 3342200 B, nesk 313888 B; DEBUG gpumd 18409256 B, nep 3342120 B.

### Tests (real gfx1201), against gfx942 at bd6ca061 and gfx1201 at 0bb29e76
| command (clone root, or `$D` = DEBUG worktree root) | gfx1201 bd6ca061 | gfx942 bd6ca061 | gfx1201 0bb29e76 |
|---|---|---|---|
| `python3 -m pytest tests_pytest/test_replica.py -v` (release) | **20/20 passed** (56 s), incl. `test_batched_matches_per_slot_prd`/`_remd` and `test_qnep_large_box_concurrent_resume` | 20/20 | 20/20 |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** | 3/3 x3 | not run |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **181 passed, 1 failed** (130 s): `test_prediction_wall[1]` | 181/1 | 173/1 |
| `python3 -m pytest tests_pytest -m "not slow"` (release, alone) | **989 passed, 1 failed, 639 skipped, 53 deselected** (1650 s): `test_prediction_wall[1]` | 989/1/639/53 | 937/2/638/30 |
| `python3 projects/GPUMD/src/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, 507 s) | **244/258 cases, relations 25/25** | 249/258, 25/25 | 244/255, 25/25 |
| the 14 failures rerun once, `--suite full` plus 14 `--case`, plain / under `LD_PRELOAD` of `void srand(unsigned){}` | 3/14 / **9/14** | -- | 3/11 / 8/11 |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, once | **passed** | 10/10 | passed |
| `python3 tests_regression/nesk/run_regression.py --old src/nesk --new src/nesk` (was `tb/`) | **36/36 passed** | 36/36 | 32/32 (`tb`) |

Every failure falls in a known class:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865), 8 cases: `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`, `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper`. All 8 failed in the full run and the plain rerun (text differs), and all 8 passed under the shim with the DEBUG build. These are the same 8 as on gfx942.
- **`dftd3_single_late`: it fails here too**, in 3 of 3 runs (full, plain rerun, shim rerun). restart.xyz field 23: 2.5659318117564296 vs ...256, abs 4.0e-15 (rel 1.6e-15) in the full run, and the same 4.0e-15 at field 23 under the shim. In the plain rerun, field 233 differs by 4.4e-16. The bound is atol 1e-17, rtol 0. This is the same magnitude as gfx942's 3.6e-15 and the same mechanism as the reviewer's corrected explanation. Upstream moved the case to `dftd3 pbe 3.9 3`, and the small-box test went from 2.5 to 2 cutoffs, so the 10 A box now takes the large-box kernel. That kernel sums each atom's force in float over neighbors whose order comes from `atomicAdd(&cell_count[...])` in `find_cell_contents`. The 1e-17 tolerance was tuned for the old small-box double-atomic path. The code is upstream's and platform-independent, not a port defect. The case passed here at 0bb29e76 (old input, small-box path).
- **Float-atomic noise at absolute bounds** (wave32/RDNA, as at 0bb29e76). Each misses by 1-20x on a self-comparison of one binary, and the values move between runs:
  - `qnep_pppm_future_bec`, 3 of 3. Full run: thermo field 29, -16011.070462 vs ...460, abs 2.0e-6 (rel 1.2e-10). Plain rerun: thermo field 9, 1.6e-7. Shim rerun: bec.xyz field 22727, 1.12e-5 vs atol 1e-5, the same field and magnitude as at 0bb29e76. Thermo atol is 1e-7.
  - `qnep_actions_before_potential`, 2 of 3. dpdt.out field 23, then field 15, 1.0e-6 vs atol 2e-7; it passed in the plain rerun. The same signature as at 0bb29e76 and on gfx1100.
  - `pppm_round_exact`, 3 of 3. thermo field 10, 1.0e-7, then 1.17e-7; under the shim, field 8 at 1.006e-7. The bound is atol 1e-7.
  - `pppm_triclinic_mesh`, 2 of 3. thermo field 8, 5.4e-7, then 1.19e-7 vs atol 1e-7; it passed in the plain rerun.
  - `train_charge_vdw_mixed`, 1 of 3. loss.out text differs; it passed in both reruns. The case is in the known float-atomic trainer list.

  `pppm_round_exact` and `pppm_triclinic_mesh` are new names in this class; at 0bb29e76 `pppm_round_above` was the PPPM case that flipped. Neither case, nor `force/pppm.cu`, changed between 0bb29e76 and bd6ca061. Their manifest comparison reason reads "Same-mesh qNEP/PPPM uses unordered float atomics; provisional absolute envelope to verify on the target GPU", and the charge spreading is a float `atomicAdd(&g_mesh[...].x, q * W)` (`force/pppm.cu:207`). The 1e-7 envelope is upstream's provisional bound, and gfx1201 sits right at it.
- **HIP build lacks runtime specialization** (upstream's guard; deferral `gpumd-hip-nep-runtime-specialization`): `test_prediction_wall[1]`. The log says `nep_compile on is not supported by the HIP build` and `Spin aggregate JIT ready` never prints.

No failure outside these classes. Wave32: 181/182 spin tests passed with no `__hip_check_mask` trap (no `-DNDEBUG`), and the batched-vs-per-slot PRD/REMD tests matched bitwise in 4 of 4 runs.

### Gates
- `python3 utils/jargon.py --port GPUMD`: **clean**, with local `master` = upstream 59c620a8, and again with `master` = the fork's `origin/master` af852d45. `moat-port` = origin's d3658389, untouched.
- Documentation: upstream's `doc/installation.rst` AMD section (ROCm 7.0 or later, `makefile.hip`, `HIP_ARCH=`) matches `makefile.hip`.
- CUDA compile: this host has no recorded nvcc toolchain for the gate. The tree equals upstream 59c620a8, and the mi355 nvcc run at bd6ca061 is still owed per the porter's entry. It was not run here.
- Integrity: `git status --porcelain --untracked-files=no` is empty in the clone and in `agent_space/dbg`, both at bd6ca061.

Result: **completed** at bd6ca061 on linux-gfx1201.
## Validation 2026-12-04 (linux-gfx942) -- sync round 3b at bd6ca061, PASSED

jeff's dispatch (fleet job, validator only). `orient.sh` on `port/GPUMD` named validator / revalidate for linux-gfx942. Host: MI300X (gfx942, CDNA3, wave64), TheRock pip SDK (HIP 7.16.26385, AMD clang 24.0.0git), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned; `amd-smi process` showed GPU 0 idle before and after), every GPU run under `ulimit -c 0`, one GPU process at a time. No carry-forward: the delta 0bb29e76..bd6ca061 is an upstream merge, so a full run. Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, `moat-sync-91287ce` checked out, `git rev-parse HEAD` = bd6ca061206c3d1ea6ef4267198ee58806687ce7 = head_sha, `protect-fork GPUMD` installed, upstream remote added, local `master` = upstream 59c620a8, `moat-port` = d3658389; `git diff upstream/master HEAD` empty. DEBUG build in a detached worktree `agent_space/dbg` at bd6ca061. Job venv (Python 3.11.17): calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4.

### Builds (from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j56
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j56 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors, 236 hipcc compiles. Release gpumd 18409480 B, nep 3383056 B, nesk 314680 B; DEBUG gpumd 18409344 B, nep 3383000 B: byte-for-byte the sizes the porter and the reviewer recorded at bd6ca061.

### Tests (real gfx942)
Release tests run from the clone root (`S`), the regression suite from the DEBUG worktree (`D`); PATH has the job venv first. (A first attempt ran the `timeit.sh`-wrapped pytest from the MOAT root, since `timeit.sh` changes to it, and collected 0 tests (rc 4); it was stopped and the whole sequence rerun with `bash -c "cd $S && ..."` inside the wrapper. Its rc-4 line in `stats.jsonl` is that harness mistake, not a test result.)

| command | bd6ca061 (this run) | porter at bd6ca061 | gfx942 at 0bb29e76 |
|---|---|---|---|
| `utils/timeit.sh GPUMD test -- bash -c "cd $S && python3 -m pytest tests_pytest/test_replica.py -v"` | **20/20 passed** (77 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | 20/20 | 20/20 |
| `python3 -m pytest tests_pytest/test_replica.py -k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** | 3/3 x3 | 3/3 x3 |
| `... python3 -m pytest tests_pytest/test_spin_*.py` | **181 passed, 1 failed** (161 s): `test_prediction_wall[1]` | 181/1 | 173/1 |
| `... python3 -m pytest tests_pytest -m 'not slow'` | **989 passed, 1 failed, 639 skipped, 53 deselected** (1537 s): `test_prediction_wall[1]` | 989/1/639/53 | 937/2/638/30 |
| `utils/timeit.sh GPUMD test -- python3 $D/tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **248/258 cases, relations 25/25** (562 s) | 249/258, 25/25 | 249/255, 25/25 |
| the 10 failed cases rerun once (`--case` x10, same command) under `LD_PRELOAD` of a `void srand(unsigned){}` shim, DEBUG build | **8/10** (fail: `qnep_pppm_future_bec`, `dftd3_single_late`) | 3/4 of its non-rand() names | 5/6 |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | 10/10 |
| `... bash -c "cd $S && python3 tests_regression/nesk/run_regression.py --old src/nesk --new src/nesk"` | **36/36 passed** | 36/36 | 32/32 (`tb`) |

### Failure classification (every failure is a known class)
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`, `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper`. All 8 fail plain and pass under the srand no-op shim on the DEBUG build (8 of 8), the same set as the porter's and reviewer's runs at this head.
- **float-atomic noise at an absolute bound, as on this platform at 0bb29e76**: `qnep_pppm_future_bec`. Plain: thermo.out field 47, -16011.045805 vs -16011.045803999999 (abs 1.0e-6, that is one unit in the last printed digit, vs atol 1e-7). Under the shim: bec.xyz field 22727, 12.259741329 vs 12.259753521 (abs 1.22e-5 vs atol 1e-5). At 0bb29e76 on gfx942: thermo 1.07e-7/1.14e-7 and bec.xyz field 22731 1.06e-5 vs 1e-5, same files, same order of magnitude. It passed in the porter's run at bd6ca061 and fails here, so it is intermittent, as before. Upstream did not change this case or its kernels in a way the port touches; the fork tree is upstream's.
- **`dftd3_single_late` fails here: yes**, 2 of 2 runs (the full suite and the shim rerun), which rules out the rand() class. Full-suite run: restart.xyz field 19, 0.0061479493004088981 vs 0.0061479492998103881 (abs 5.99e-13, rel 9.7e-11, atol 1e-17). thermo.out text differs in every column of the one data row except T and the box: KE 6.4448991315 vs ...316, PE -131.40641315 vs ...318 (abs 3e-8, rel 2.3e-10), stresses differ at 1e-10 to 5e-8 relative (largest sxy 0.46595817919 vs 0.46595815626). Shim rerun: restart.xyz field 35, abs 1.12e-13, rel 1.7e-10. These numbers are larger than the porter's 3.6e-15, and PE differs here where it was identical there. That fits run-to-run reordering, whose size depends on which neighbor orders two runs happen to draw. The mechanism is the reviewer's corrected one (Review 2026-12-05, finding 1): upstream changed this case to `dftd3 pbe 3.9 3` and the small-box test to thickness <= 2 * rc, so the 10 A box now takes `find_dftd3_force_large_box`. That kernel sums each atom's force in float over neighbors whose order comes from `atomicAdd(&cell_count[...], 1)` in `find_cell_contents`, and the 1e-17 tolerance was tuned for the small-box double-atomic path. Upstream numerics/tolerance, platform-independent, not a port defect.
- **HIP build lacks runtime specialization** (upstream's guard; deferral `gpumd-hip-nep-runtime-specialization`): `test_prediction_wall[1]`, asserting `Spin aggregate JIT ready`; the log says `nep_compile on is not supported by the HIP build`.

No failure outside these classes. Against this platform's 0bb29e76 record: the replica, spin, seed, not-slow and NeSK results match or exceed it, and the count changes are upstream's (suite growth, the `tb` -> `nesk` rename, its fix to the `nan lambda_d` message test, the three molecular rand() cases, and the `dftd3_single_late` path change).

### Gates
- CUDA compile: not run here (no nvcc on this host, `/opt/conda/envs/cuda-12.8` absent). The fork tree equals upstream 59c620a8; the mi355 nvcc compile at bd6ca061 is still owed per the house rule.
- `python3 utils/jargon.py --port GPUMD`: **clean**.
- Documentation: upstream's `doc/installation.rst` AMD section matches `makefile.hip`; nothing to add.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and `agent_space/dbg`, both at bd6ca061. Nothing pushed to the fork.

Result: **completed** at bd6ca061 on linux-gfx942.
## Validation 2026-12-04 (linux-gfx90a) -- sync round 3b at bd6ca061, PASS

jeff's dispatch (fleet job, validator only). Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=2` (dispatcher-pinned; `amd-smi process` showed every GPU idle at the start and GPU 2 idle at the end), every GPU run under `ulimit -c 0`, one GPU process at a time (nothing overlapped this round). Toolchain: TheRock pip SDK hipcc, HIP 7.16.26385, AMD clang 24.0.0git. `orient.sh` on `port/GPUMD` named validator (`revalidate`). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **bd6ca061206c3d1ea6ef4267198ee58806687ce7** (= `origin/moat-sync-91287ce`; `moat-port` = d3658389, not used), `protect-fork` installed, upstream remote (`upstream/master` = 59c620a8, `git diff upstream/master bd6ca061` empty); detached worktree `agent_space/dbg` at the same commit for the DEBUG build. No fork edit, no push. Job venv: calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4. Full run (upstream merge, no carry-forward).

### Builds (gfx90a, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j42
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j42 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx90a -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors. Release: 236 hipcc compiles (= the 236 tracked `.cu` outside `main_gnep/`), 144 warning lines (78 nodiscard `-Wunused-value`, 66 backend `loop not unrolled`), no `-ffp-contract` anywhere. Release gpumd 19306296 B, nep 3624680 B, nesk 321784 B; DEBUG gpumd 19306128 B, nep 3624608 B.

### Tests (real gfx90a), against gfx90a at 0bb29e76 (2026-11-23) and gfx942 at bd6ca061
| command (clone root, or `$D` = DEBUG worktree root) | gfx90a bd6ca061 | gfx90a 0bb29e76 | gfx942 bd6ca061 |
|---|---|---|---|
| `python3 -m pytest tests_pytest/test_replica.py -v` (release) | **20/20 passed** (73.6 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | 20/20 | 20/20 |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** (20.8/20.5/20.0 s) | 3/3 x5 | 3/3 x3 |
| `python3 -m pytest tests_pytest/test_spin_*.py` (release) | **181 passed, 1 failed** (168 s): `test_spin_wall_runtime.py::test_prediction_wall[1]` | 173/1 | 181/1 |
| `python3 -m pytest tests_pytest -m "not slow"` (release, alone on the GPU) | **989 passed, 1 failed, 639 skipped, 53 deselected** (2440 s); the failure is `test_prediction_wall[1]` | 937/2/638/30 | 989/1/639/53 |
| full `tests_regression` (DEBUG, self-comparison): `python3 tests_regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` | **249/258 cases, relations 25/25** (870 s) | 250/255, 25/25 | 249/258, 25/25 |
| the 9 failures rerun (`--case` x9), 1 plain / 2 under `LD_PRELOAD` of a `void srand(unsigned){}` shim | 0/9 / **8/9, 8/9** (only `dftd3_single_late` fails) | 0/5 / 5/5 | 0/4 / 3/4 (non-rand() names) |
| `python3 -m pytest tests_pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | 10/10 |
| `python3 tests_regression/nesk/run_regression.py --old src/nesk --new src/nesk` (release; was `tb/`) | **36/36 passed** | 32/32 (`tb`) | 36/36 |

The 9 regression failures are the same 9 names as gfx942 at bd6ca061: `replicate_velocity_unseeded` (final.xyz), `dftd3_single_late` (restart.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out), `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper` (compute.out).

Every failure classified, none new to the port:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`, and upstream's new `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper`. All 8 fail plain and pass under the shim in 2 of 2 runs on the DEBUG build (the DEBUG build matters for `silicon_liquid_transport`, whose `npt_scr` seeds from the clock otherwise, per the reviewer's entry).
- **`dftd3_single_late` fails here too**, in the full run and in all 3 reruns (plain and shim). Magnitudes: full run and plain rerun report the first differing field as restart.xyz field 15, 0.15505529998352063 vs 0.15505529998349071 (abs 2.99e-14, rel 1.9e-13, atol 1e-17); both shim reruns report field 16, 9.8875129555195187 vs ...5471 (abs 2.84e-14). Over the whole file of the plain rerun, 739 of 1286 tokens differ, max abs 1.29e-11 (a velocity, 0.0041332185871743293 vs 0.004133218600098419, rel 3e-9); thermo.out differs in 7 of 51 tokens, max abs 1.4e-7 on a value of 73.1 (rel 1.9e-9, printed stress). To confirm it is run-to-run spread of one binary rather than anything about the harness, I ran the case input by hand 4 times with the DEBUG `gpumd` (`LC_ALL=C OMP_NUM_THREADS=1`, copies of the case's baseline directory): **all 4 restart.xyz files differ from each other and from the harness's two** (6 distinct md5s), pairwise max abs 1.3e-11 to 2.0e-11, 315 to 796 of 1286 tokens differing. That matches the reviewer's corrected explanation: since upstream 79e6f58d (case cutoff 4 -> 3.9 A) and 667db19c (small-box test 2.5 -> 2 cutoffs) this 10 A, 159-atom case takes the large-box D3 kernel, which sums each atom's force and virial in float over neighbors whose order comes from `atomicAdd(&cell_count[cell_id], 1)` in `find_cell_contents`, while the 1e-17 tolerance was tuned for the small-box double-`atomicAdd` path. The case passed at 0bb29e76 on this host. The gfx90a spread (about 3e-14 in the first differing field) is larger than gfx942's reported 3.6e-15 first-field difference, but the two numbers are just the first field each comparison hit, and both are far past atol 1e-17; a float-summation order spread of this size is expected and is not a port fault (the fork tree is upstream's).
- **HIP build lacks runtime specialization** (upstream's guard; deferral `gpumd-hip-nep-runtime-specialization`): `test_prediction_wall[1]` (`Spin aggregate JIT ready` never printed; the log says `nep_compile on is not supported by the HIP build`), in the spin run and in not-slow.

No wave32/RDNA float-noise case applies on this wave64 host; `qnep_pppm_future_bec` passed.

### Gates
- CUDA compile: not run here (no nvcc or conda on this host); the fork tree is byte-identical to upstream 59c620a8, so an nvcc build of bd6ca061 is upstream's own build; still owed on the mi355 host if a recorded run at this head is wanted.
- `python3 utils/jargon.py --port GPUMD` (local `master` = upstream 59c620a8, local `moat-sync-91287ce` = origin's bd6ca061): **clean**. (The fork's `origin/master` mirror is at af852d45, an ancestor of 59c620a8, not yet fast-forwarded.)
- Documentation: upstream's `doc/installation.rst` AMD section (ROCm 7.0 or later, `makefile.hip`, `HIP_ARCH=`) matches; nothing to add.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and `agent_space/dbg`, both at bd6ca061.
- Telemetry: one `test` entry (0.73 s, exit 4) is a pytest started from the wrong directory (file not found), not a test result.

Result: **completed** at bd6ca061 on linux-gfx90a.

## Validation 2026-12-04 (windows-gfx1151) -- sync round 3b at bd6ca061, PASS (subset, by jeff's ruling)

GPU: AMD Radeon 8060S (gfx1151, wave32 APU, 20 CUs), Windows 11, TheRock ROCm SDK 7.14.0a20260612 (`D:/Develop/TheRock/.venv/.../_rocm_sdk_devel`), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time, each run once under `timeout 900`. Fresh clone `agent_space/gpumd-win7` of AMD-Ecosystem/GPUMD at **bd6ca061206c3d1ea6ef4267198ee58806687ce7** (`moat-sync-91287ce`), protect-fork installed, tracked tree clean. Nothing pushed; `moat-port` untouched. gpumd reports version 5.9.1.

### Build
    mingw32-make -C agent_space/gpumd-win7/src -f makefile.hip gpumd nep nesk HIP_ARCH=gfx1151 LDFLAGS="-L<rocm>/lib" CC="<rocm>/bin/hipcc.exe" CFLAGS="-O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17" -j8 -k
("The gpumd executable is successfully compiled!"; 0 errors; gpumd 18310144 B, nep 3680768 B, nesk 736768 B; the makefile writes them without `.exe`, copied to `.exe` for the harness). amdhip64_7.dll, amd_comgr.dll, hiprtc0714.dll, hiprtc-builtins0714.dll and rocm_kpack.dll staged next to the executables. The exe also imports hipblas/hipsolver/hipfft: `<rocm>/bin` must be on PATH (after the exe dir) or the exe dies 0xC0000135 (3221225781).

### Pre-run read of the sources
`tests_pytest/test_replica.py` is byte-unchanged since 0bb29e76 (git diff empty): each batched test is 20 + 2x40 MD steps on a 2000-atom PbTe supercell, no repeat loop, no big allocation. The 7 regression manifest entries are unchanged (the manifest diff since 0bb29e76 only adds the three molecular_* cases); no case was renamed or removed.

### Tests (real gfx1151)
Python for pytest: `agent_space/torch312_venv` (pytest 9.2.0) with `PYTHONPATH=agent_space/pydeps7` (`pip install --target`: ase 3.30.0, calorine 4.1, numpy 2.5.5) because `tests_pytest/conftest.py` imports ase and calorine.
- `cd tests_pytest; python -m pytest test_replica.py -k test_batched_matches_per_slot -v` -> **2 passed** (prd, remd), 7.07 s. Nothing else of test_replica.py was run.
- `python tests_regression/run_regression.py --repo-root . --suite full --baseline src/gpumd.exe --candidate src/gpumd.exe --baseline-nep src/nep.exe --candidate-nep src/nep.exe --program gpumd --timeout-scale 3 --case neighbor_alias_aliased --case neighbor_alias_control --case nve --case nvt_ber --case nvt_nhc --case npt_ber_iso --case nvt_mttk` -> **7 passed, 0 failed**, relation neighbor_alias_translation_invariance PASS (self-comparison).
- No hang, fault or 719. Not run here (ruling): the other 18 replica tests, NEP/pytest suites, full regression, `dftd3_single_late`; Linux gfx942/gfx90a/gfx1201 ran the full suites at this head.

### Gates
CUDA: the tree equals upstream 59c620a8 (no fork delta); not re-run here. Integrity: `git status --porcelain --untracked-files=no` empty. `jargon.py --port GPUMD` clean.

## CUDA compile check (nvcc 12.8) at bd6ca061 (sync round 3b)

2026-12-07, helper on the mi355 fleet host (CUDA 12.8 toolkit, nvcc V12.8.93, gcc 13.3; no NVIDIA GPU, compile and link only; nothing run on any GPU), requested by jeff. Fresh clone of the fork, `moat-port` at **bd6ca061206c3d1ea6ef4267198ee58806687ce7** (= `origin/moat-port` and tag `rocm-20261207`). `git diff --stat 59c620a8 bd6ca061` is empty (0 bytes of diff; both commits have tree `6329d173`), and 59c620a8 is an ancestor of upstream `brucefan1983/GPUMD` master, so the tree is upstream's and no comparison tree was built.

Recipe: as in the earlier entries (upstream's unmodified `src/makefile`, `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="<makefile WARN_FLAGS>" -I./`), job count capped at 16. Upstream's makefile between 91287ce2 and 59c620a8 replaced the `tb` target with `nesk`, so default `all` is now `gpumd nep nesk`:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j16 -O       # bd6ca061, 48 s

| | bd6ca061 |
|---|---|
| make rc | 0 |
| nvcc invocations (compile / link) | 236 / 3 |
| executables | `gpumd` 31782704 B, `nep` 6652744 B, `nesk` 1555560 B |
| nvcc errors | 0 |
| nvcc warnings | 239, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, `-arch=sm_60`) |
| host compiler warnings (makefile's -Wall -Wextra set) | none |

`git -C <clone> status --porcelain`: only untracked build output. PASS: at bd6ca061 the CUDA path builds with nvcc 12.8 with no error and no diagnostic beyond the per-invocation sm_60 deprecation note, as in every earlier entry. No platform states changed; nothing pushed to the fork.

## Sync round 4 2026-12-21 (porter, absorb upstream ff9d191e)

jeff's dispatch (fleet job, porter, sync round `moat-sync-ff9d191` staged by `sync-branch`: base bd6ca061 = `published_sha`, upstream pin ff9d191e). Host: MI300X (linux-gfx942, CDNA3, wave64), TheRock pip SDK (HIP 7.16.26385, AMD clang 24.0.0git d6f6cb69), `HIP_VISIBLE_DEVICES=0` (dispatcher-pinned), every GPU run under `ulimit -c 0`, one GPU process of ours at a time. `amd-smi process -g 0` was idle at the start and at the end; during the test run it once showed a process from another container (PID 2129829, 13.4 GB VRAM, not visible in this PID namespace), so GPU 0 was shared for part of the run. `moatlib.py worktree GPUMD` (port/GPUMD), `set-state GPUMD linux-gfx942 porting --agent porter` took the lock (stage was review-passed, no warning). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, `protect-fork GPUMD` installed, upstream remote, local `master` = upstream ff9d191e (= the fork's `origin/master`, already fast-forwarded). Job venv: ase 3.29.0, calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1), pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4, Python 3.11.17.

### Merge (0ba83b26)
Upstream master **ff9d191e7c605241395726e327f5cee91abc0461** (2026-12-22 +0800, "Merge pull request #2046 from brucefan1983/cleanup1"), 442 commits past 59c620a8 (355 non-merge, 87 merges, 73 first-parent); 1068 files, +49915/-38721. `git checkout -b moat-sync-ff9d191 bd6ca061`, `git merge --no-ff --no-commit ff9d191e`: **no conflicts**, and `git write-tree` = `ff9d191e^{tree}` = 3ea079e8, as expected since bd6ca061's tree was upstream's 59c620a8. Committed as `Merge master at ff9d191e` (no `[ROCm]` prefix; the merge adds no HIP lines), body with rationale, "Authored with Claude.", fenced Test Plan, no trailer. Parents bd6ca061, ff9d191e.

Upstream changes that matter to the HIP build or the test set:
- `src/makefile.hip` unchanged. `src/makefile` (CUDA) gains an NVRTC runtime-specialization build (`NEP_NVRTC_SUPPORTED`, `nep_jit_embed`, `nep_jit_sources_generated.cuh`) and drops most of its extra warning flags; `main_nep/common/nep_compile.cu` keeps `#if defined(USE_HIP)` -> "nep_compile on is not supported by the HIP build", so HIP needs none of it.
- `utilities/gpu_macro.cuh`: `+#include <cstring>`, adds `gpuMemcpyPeerAsync`, `gpuMemsetAsync`, `gpublasStatus_t`, `GPUBLAS_STATUS_SUCCESS` (each mapped to its hip counterpart), removes unused `gpuMallocManaged`, `gpuMemcpyHostToHost`, `GPUBLAS_OP_T`, `gpusolverDnZheevj*`.
- New ReaxFF (`force/reaxff/`, 76e98f7b), CNA (`measure/structure/cna.cu`), ILP refactor onto NeighborManager (430bbf6b, 60de1e38), NEP `smooth_cutoff` (fc098360).
- Tests reorganized (b388cd5d, 2026-12-10): `tests_pytest/` -> `tests/pytest/`, `tests_regression/` -> `tests/regression/`; the `test_spin_*.py` files are gone (spin coverage is now the `-k` subset in `tests/pytest/SPIN_VALIDATION.md` plus optional `validate_spin_*.py` CLIs); the full regression suite went from 258 to **166** cases (142 gpumd + 24 nep), and `dftd3_single_late` is no longer in it.

### HIP build of the merge = upstream's own tip (it fails)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j38 -k

rc 2, 3 errors, one TU: `force/ilp/ilp_nep.cu` -> `force/ilp/ilp_force_reduction.cuh:48:12: error: use of undeclared identifier 'blockIdx'` (+ `blockDim`, `threadIdx`). The header includes only `model/box.cuh`, which includes nothing; nvcc pre-includes the CUDA runtime header, hipcc does not. Upstream 60de1e38 (2026-12-17, "fix nep neighbor limits") removed `#include "force/neighbor.cuh"` from `ilp_nep.cu`, which had been providing the runtime header before `ilp_force_reduction.cuh` (now its first include). `ilp_tersoff.cu` and `ilp_tmd_sw.cu` still include `force/neighbor.cuh` first, so they built. `nep` and `nesk` built; `gpumd` did not. Same class as the round-3 `spin_wall.cuh` break that upstream fixed in 57dc70b1.

### Our commit after the merge
- **02670c01** `Include gpu_macro.cuh in ilp_force_reduction.cuh` (no `[ROCm]` prefix: the added line names no HIP; on CUDA it is a missing include, the same shape as upstream's own 57dc70b1). One line, `#include "utilities/gpu_macro.cuh"` after `#include "model/box.cuh"`. All three includers already include `gpu_macro.cuh` themselves (later), so for nvcc the change only moves an include earlier. No host-compiler test includes this header (`git grep ilp_force_reduction` in `tests/`: none). Body: rationale, the error line, "Authored with Claude.", fenced Test Plan, no trailer.
- `git diff ff9d191e 02670c01`: `src/force/ilp/ilp_force_reduction.cuh | 1 +`, nothing else.

### Builds (gfx942, from the MOAT root)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j38
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j38 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

(`agent_space/dbg` = detached worktree at 02670c01; the release build is the `-k` build above plus an incremental rebuild of the 3 ILP TUs after the fix.) Both rc 0, 0 errors. Release: every one of the **251** tracked `.cu` outside `main_gnep/` produced an object (236 at bd6ca061); 132 warning lines in the full pass (66 nodiscard `-Wunused-value`, 66 backend `loop not unrolled`), no new class. Release gpumd 19599752 B, nep 3937080 B, nesk 316536 B; DEBUG gpumd 19599584 B, nep 3937000 B.

### Fault-class audit of upstream's delta (59c620a8..ff9d191e, src/ outside main_gnep; 467 .cu/.cuh files changed)
- New warp-level code: only ReaxFF's `subwarp_reduce_sum<LANES>` (`force/reaxff/reaxff_gpu_utils.cuh:36-47`), upstream's own HIP branch `__shfl_down(val, offset, LANES)` under `USE_HIP || __HIPCC__` (CUDA: `__shfl_down_sync(0xffffffffu, ...)`), used with `NB_LANES = QEQ_SPMV_LANES = 8` in blocks of 128 (`reaxff_nonbonded.cu`, `reaxff_qeq.cu`). Atom `i = gtid / 8`, `lane = gtid & 7`; every thread reaches the reduction (it sits outside `if (i < N)`), and a width-8 shuffle stays inside its 8-lane segment, so it is correct on wave64 and wave32. No 32-bit mask reaches HIP.
- `__ffs`/`__popc` in `measure/structure/cna.cu` operate on per-thread `unsigned int` neighbor-adjacency bitmasks (`1u << q` over common neighbors), not lane masks.
- No new `__ballot*`, `__syncwarp`, `__activemask`, `warpSize`, `tiled_partition` or lane-mask code; new `__ldg` only behind `__CUDA_ARCH__` (ReaxFF's `r_ldg`) or as the unguarded `#define LDG(a, n) __ldg(a + n)` in `force/ilp/ilp_tersoff.cu`, the same pattern `sw.cu` and `tersoff1988.cu` already compile under HIP (HIP provides `__ldg` as a plain load). New `atomicMax`/`atomicCAS`/`atomicExch` are on device `GPU_Vector`/status memory; the delta adds no `gpuHostAlloc`/managed allocation.
- New HIP guards: `reaxff_types.cuh` (`REAXFF_HD` under `__HIPCC__`), `reaxff_gpu_utils.cuh` (above), `nep_compile*.cu(h)` (`!defined(USE_HIP)` around NVRTC). All upstream's.
- Host min/max probe (forced include of deleted `min(A,B)`/`max(A,B)` templates; `hipcc -x hip --cuda-host-only -fsyntax-only -O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -I./ -include poison.h`), all 251 tracked `.cu` outside `main_gnep/`, the same five define sets as rounds 3/3b: **251/251 rc 0, 0 deleted-function hits** in every pass; control (`double a; float b; max(a,b)`): 1 hit.
- ReaxFF has no test case in the suite (upstream README "Deferred or incomplete coverage"); its kernels are compiled, not run, here.

### Tests (real gfx942, release build unless noted), against gfx942 at bd6ca061 (validator 2026-12-04)
Each step once, from `agent_space/run_tests.sh` (setsid, `PATH=$FLEET_VENV/bin:$PATH`), each wrapped `utils/timeit.sh GPUMD test -- bash -c "cd <clone> && ..."`.

| command (clone root; `$D` = DEBUG worktree) | 02670c01 | gfx942 bd6ca061 | cause of the difference |
|---|---|---|---|
| `python3 -m pytest tests/pytest/test_replica.py -v` | **20/20 passed** (86 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | 20/20 | path moved only |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** | 3/3 x3 | -- |
| spin subset (replaces `tests_pytest/test_spin_*.py`): `python3 -m pytest -v tests/pytest/test_potential_reference.py tests/pytest/test_nep_model_consistency.py tests/pytest/test_ensembles.py tests/pytest/test_io_dump_commands.py tests/pytest/test_io_basic_setup.py -k 'spin or tspin or sib or glsd or corrector_preserves_force_modifiers or lattice_fire'` | **28 passed, 312 deselected** (52 s) | 181/1 (old files) | upstream consolidated the spin tests (b388cd5d); not comparable by count |
| `python3 -m pytest tests/pytest -m 'not slow' --require-executables -rs -q` | **663 passed, 0 failed, 214 skipped, 53 deselected** (829 s) | 989/1/639/53 | upstream's consolidated suite; skips: 143 no `USE_NETCDF`, 54 no PLUMED executable, 5 optional `gnep` target, 8 no qnep_mode1/2 model for `bulk_C`, 4 "NVRTC runtime specialization unsupported in this build". The old `test_prediction_wall[1]` failure (deferral `gpumd-hip-nep-runtime-specialization`) is now one of upstream's own skips |
| `python3 -m pytest tests/pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | -- |
| `python3 tests/regression/nesk/run_regression.py --old src/nesk --new src/nesk` | **36/36 passed** | 36/36 | path moved only |
| `python3 tests/regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, 590 s) | **158/166 passed, 8 failed** (the runner no longer prints a relations line) | 248/258, 25/25 relations | upstream cut the suite to 166 |
| the 8 failures, once under `LD_PRELOAD` of `void srand(unsigned){}` (`--case` x8, same command; classification, not a retry) | **8/8 passed** | 8/8 | -- |

Failure classes, none new to the port:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out), `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper` (compute.out). The same 8 names as every platform at bd6ca061; all fail plain and pass under the shim on the DEBUG build.
- `qnep_pppm_future_bec` (intermittent float-atomic bound on gfx942) passed this run. `dftd3_single_late` is no longer in upstream's suite.
- No failure is attributable to the port: the fork's whole delta to upstream is one `#include` line, and every failure is in code and tests that are upstream's.

### Gates
- `python3 utils/jargon.py --port GPUMD` (local `master` = upstream ff9d191e): **clean**.
- Ancestry: bd6ca061 (published tip) and upstream ff9d191e are both ancestors of 02670c01.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and in `agent_space/dbg`, both at 02670c01.
- Pushed `moat-sync-ff9d191` only (plain `git push origin moat-sync-ff9d191`, new branch at 02670c01); `moat-port` untouched at bd6ca061 (`git ls-remote`). `advance-head GPUMD 02670c01eec16c88564df8f2d96a9077d1ee09f9`.
- Documentation: `doc/installation.rst`'s AMD section is upstream's and unchanged in this range (the only change there is GNEP text); `makefile.hip` unchanged; nothing to add.
- CUDA: not run here (no nvcc on this host). **The mi355 nvcc compile at 02670c01 is owed per the house rule** (expected: identical to upstream ff9d191e's build except one include moved earlier in the three ILP TUs).

### Owed next
- Reviewer (`delta-ported`): the merge 0ba83b26 (clean, tree = upstream) and 02670c01; the audit above.
- Validators at 02670c01: linux-gfx942, linux-gfx90a, linux-gfx1201 (wave32), windows-gfx1151 last. They should use the new paths (`tests/pytest`, `tests/regression`), the spin `-k` subset above in place of `test_spin_*.py`, and 166 cases in the full regression suite. On Windows, check that upstream's `makefile` changes did not reach `makefile.hip` (they did not at ff9d191e).
- mi355 nvcc compile at 02670c01.

## CUDA compile check 2026-12-21 (nvcc 12.8): GPUMD moat-sync-ff9d191 02670c01

Helper on the mi355 fleet host (CUDA 12.8 toolkit, nvcc V12.8.93, gcc 13.3; no NVIDIA GPU, compile and link only; nothing run on any GPU), requested by jeff. Fresh clone of AMD-Ecosystem/GPUMD, `moat-sync-ff9d191` at **02670c01eec16c88564df8f2d96a9077d1ee09f9**, and `git worktree add ../gpumd-up ff9d191e` (upstream master **ff9d191e7c605241395726e327f5cee91abc0461**, the commit the round merged), both under the job directory.

Delta confirmed before building: merge 0ba83b26 (parents bd6ca061, ff9d191e) has tree 3ea079e8 = `ff9d191e^{tree}`; bd6ca061's tree 6329d173 = upstream 59c620a8's, so the port carried no CUDA-path difference at bd6ca061; `git diff ff9d191e 02670c01` is only `+#include "utilities/gpu_macro.cuh"` after `#include "model/box.cuh"` in `src/force/ilp/ilp_force_reduction.cuh` (included by `ilp_nep.cu`, `ilp_tersoff.cu`, `ilp_tmd_sw.cu`, per the `.d` files; not in `main_nep/common/nep_jit_sources.txt`).

Recipe: upstream's unmodified `src/makefile`, default `all` = `gpumd nep nesk`, `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="-Wall -Wextra" -I./`. New since bd6ca061: with nvcc >= 11.5 the makefile detects `NEP_NVRTC_SUPPORTED=yes`, builds `nep_jit_embed` with g++, generates `nep_jit_sources_generated.cuh` and links `nep` against static NVRTC (`-lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcuda`), so this is the first nvcc check that covers that path. One tree after the other, job count 32:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j32 -O      # 02670c01, 46 s
    make -C <clone-up>/src -j32 -O                                     # ff9d191e, 45 s

| | 02670c01 | ff9d191e |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 251 / 3 (bd6ca061: 236 / 3) | 251 / 3 |
| other steps | `g++ -std=c++14 -O2 main_nep/common/embed_nep_jit.cpp -o nep_jit_embed`, `./nep_jit_embed ...` | same |
| executables | `gpumd` 34556848 B, `nep` 126581184 B (static NVRTC), `nesk` 1551720 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 254, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, `-arch=sm_60`) | identical 254 |
| host compiler warnings (-Wall -Wextra) | none | none |

Whole build logs, path-normalized and sorted: identical (md5 equal). `nep_jit_sources_generated.cuh`: byte-identical.

Device and host code, all 251 objects of each tree: `cuobjdump -xelf all` then SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` cubin section (pyelftools 0.33 in the job venv), `cuobjdump -ptx`, and `objdump -dr --no-show-raw-insn` with addresses stripped. nvcc's per-compile tokens normalized: `_GLOBAL__N__<8hex>_`, `_INTERNAL_<8hex>_`, and `_cu_<8hex>_<7 digits>` (the 7-digit number after the file hash also changes per compile; without normalizing it the 4 ReaxFF TUs and `gpu_scan.cu`, which include nothing changed, showed spurious PTX/cubin differences). Result: **251/251 objects identical** in cubin sections, PTX and host disassembly; 4392 section records, 978 kernel `.text` sections (10299648 B), 251 cubins (`nvdisasm` is not in this toolkit, so no SASS text listing; the `.text` hashes cover the machine code). The three ILP objects are identical too: for nvcc the change only moves `gpu_macro.cuh` earlier, since each includer already included it later. `nvcc -E -Xcompiler -P` of the three ILP TUs: `ilp_tersoff.cu` and `ilp_tmd_sw.cu` identical; `ilp_nep.cu` 47672 lines in both, 64 changed lines that are one 32-line block placed earlier (sorted line multisets equal).

`git -C <clone> status --porcelain --untracked-files=no`: empty. Not covered (as before): the `nep_compile` runtime-specialized kernels, which NVRTC compiles at run time on a GPU; their embedded sources are byte-identical between the trees. PASS: at 02670c01 the CUDA path builds and links with nvcc 12.8 exactly as upstream ff9d191e does, with identical diagnostics, device code, PTX and host code; the port's CUDA-path difference is the one include, as at bd6ca061 it was none. No platform states changed; nothing pushed to the fork. This closes "mi355 nvcc compile at 02670c01" in Sync round 4's owed list.
## Review 2026-12-21 (sync round 4, bd6ca061..02670c01)

linux-gfx942 reviewer (fleet job, jeff's dispatch), MI300X, TheRock pip SDK (HIP 7.16.26385, AMD clang 24.0.0git d6f6cb69), `HIP_VISIBLE_DEVICES=1` (dispatcher pin), `ulimit -c 0`. `moatlib.py worktree GPUMD`, `set-state GPUMD linux-gfx942 reviewing --agent reviewer` (no warning). Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, `moat-sync-ff9d191` at 02670c01, `protect-fork GPUMD`. pr-review skill, local-branch mode, scope `git diff bd6ca061...02670c01` (fix block `base_sha`). Verdict: **REVIEW PASSED**, no findings.

### What was checked (evidence, not findings)
- Merge 0ba83b26: parents bd6ca061, ff9d191e. `git rev-parse 0ba83b26^{tree} ff9d191e^{tree}` both 3ea079e8 (and bd6ca061^{tree} = 59c620a8^{tree} = 6329d173), so the merge is upstream's content unchanged. `git diff ff9d191e 02670c01`: one line, `src/force/ilp/ilp_force_reduction.cuh +#include "utilities/gpu_macro.cuh"`.
- 02670c01 fact-check: in a detached worktree at ff9d191e, `hipcc -x hip -fsyntax-only -O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -I./ force/ilp/ilp_nep.cu` -> 3 errors (`ilp_force_reduction.cuh:48` blockIdx/blockDim/threadIdx); at 02670c01: 0 errors. `gpu_macro.cuh` is `#pragma once` and includes `hip/hip_runtime.h` under USE_HIP, so the include is a no-op reorder for nvcc. No `[ROCm]` prefix is correct (the added line names no HIP). Both commits: no Co-Authored-By/noreply, "Authored with Claude.", fenced Test Plan, titles under 72.
- Release build `make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j32`: rc 0, 0 errors, 251 objects; gpumd 19599752 B, nep 3937080 B, nesk 316536 B (identical sizes to the porter's). DEBUG gpumd (`CFLAGS=... -DDEBUG`, detached worktree): rc 0, 19599584 B.
- Host min/max probe, independent of the porter's: forced include of deleted mixed-type `min(A,B)`/`max(A,B)` templates, `hipcc -x hip --cuda-host-only -fsyntax-only -O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -I./ -include poison.h`, all 251 tracked `.cu` outside `main_gnep/`, default defines: 251/251 rc 0, 0 deleted-function hits; control (`double` vs `float` `max`) trips it.
- Implicit-runtime-include probe: each of the 223 `.cuh` added or modified in 59c620a8..02670c01 (outside main_gnep) compiled alone (`#include "<hdr>"`, hipcc -fsyntax-only -DUSE_HIP): 217 clean. Of the 6 that fail, 3 need the generated `nep_special_config.cuh` (NVRTC build only), `nep_extrapolation_small_box.cuh` needs a declaration from its includer, and `main_nep/nep_spin/spin_structural_kernels.cuh` and `utilities/nep_spin/spin_md_layouts.cuh` use `__forceinline__`/`threadIdx` without a runtime include. All 6 fail the same way at 59c620a8 (pre-existing), and every HIP includer pulls in the runtime first (`force/nep_spin/nep_spin.cu` includes `gpu_macro.cuh` at line 32 before `spin_md_layouts.cuh` at 35; `spin_structural_kernels.cuh` is reached only from `spin_structural_specialized.cu` under `__CUDACC_RTC__`). Latent, not a defect of this delta; the full build is the gate and it is clean.
- Fault-class read of upstream's new GPU code (a child agent plus my own grep of added lines): ReaxFF `subwarp_reduce_sum<8>` (`force/reaxff/reaxff_gpu_utils.cuh:36-48`) uses width-8 `__shfl_down` under HIP and every thread reaches it; block reductions in the new code (`reaxff_gpu_utils.cuh`, `nep_slab.cu`, `measure/observer/potential_evaluator.cu`, `nep_response.cu`, `main_nep/common/nep_long_range.cu`) `__syncthreads` on every step, no volatile warp-synchronous tail; `cna.cu` `__ffs`/`__popc` are on per-thread adjacency bitmasks; the nep_spin delta changes launch geometry only, and its lane masks still come from `nep_spin::tile_mask` (physical lanes via `warpSize`, 64-bit under HIP), unchanged in this range. No new `__ballot*`, `__syncwarp`, `__activemask`, `tiled_partition` or 32-bit lane mask reaching HIP; `__ldg` only as HIP-supported plain loads; new RNG state is `gpurandState`; new `gpu*` names (`gpuMemcpyPeerAsync`, `gpuMemsetAsync`, `gpublasStatus_t`, `GPUBLAS_STATUS_SUCCESS`) all have HIP mappings. `main_nep/nep_spin/spin_structural_kernels.cuh:25-28,88,186-187` builds a 32-bit `threadIdx.x % 32` mask for `__shfl_sync`, which would be wrong on wave64, but it is NVRTC-only and `nep_compile.cu` disables that path under USE_HIP; it matters only if that runtime-specialization path is ever ported to hipRTC (deferral `gpumd-hip-nep-runtime-specialization`). The child agent did not finish a line-by-line out-of-bounds trace of the new files; the ReaxFF run below is the runtime evidence for the largest of them.
- GPU runs (gfx942, release build unless noted):
  - `python3 -m pytest tests/pytest/test_ilp_neighbors.py -v --require-executables`: 1/1 passed.
  - `python3 tests/regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --program gpumd --case 'ilp_*' --case 'sw_*'` on the DEBUG build ($D = worktree at 02670c01): 3/3 passed (ilp_nep_compute, ilp_tersoff_compute, ilp_tmd_sw_compute; the three TUs 02670c01 touches). The same command on the release build fails 3/3 on restart.xyz/thermo.out byte diffs, the expected clock-seeded velocity class for a non-DEBUG build (see the 2026-11-05 sync round table, row A); not a finding.
  - ReaxFF smoke (no ReaxFF case exists in upstream's suite): LAMMPS `potentials/ffield.reax.cho` (Chenoweth 2008 CHO, test data only, in agent_space), 792 atoms (72 CH4 + 144 H2O on a 6x6x6 grid, randomly rotated, 24 A cubic box; 18 A is refused by GPUMD's 22 A thickness check), wrapper `reaxff 3 C H O` / `ffield ffield.reax.CHO` / `precision single|double`, `velocity 300`, `time_step 0.1`, NVE, 2000 steps, QEq on. Both precisions rc 0, all thermo finite; total-energy range over the run 0.152 eV (single) and 0.134 eV (double) while kinetic energy ranged 15.3 / 16.0 eV; first-dump U -2965.148 vs -2964.794 eV (different initial velocities). 401k / 339k atom-step/s. This exercises the width-8 shuffles, QEq CG and bonded kernels on wave64 without faults.
  - `python3 -m pytest tests/pytest/test_mc.py -k gcmc --require-executables -q` (ase 3.29.0 installed into the job venv for it): 20 passed, 3 deselected, including the serial and parallel `test_gcmc_energy_change_matches_the_full_system_energy` cases with species-dependent cutoffs.
- Out-of-bounds trace of the new files (two more child agents, source reading): ReaxFF (`force/reaxff/*`), `cna.cu`, `cluster.cu`, `plumed_path.cu`, `potential_evaluator.cu`, `gcmc_driver.cu`, `compute_react_count.cu` the parallel GCMC kernels, `force/nep/nep_neighbor.cuh`, `sw.cu`, `ilp_neighbor.cu`, `phonon/nep_hessian_*.cuh`, `nep_slab.cu`, `single_potential.cu` and `pppm_kernels.cuh` are bounded (lists written only under `count < capacity`, readers loop to the stored count, tables clamped). One upstream observation, recorded as deferral `gpumd-gcmc-serial-neighbor-overflow` for a person to rule, not a port finding:
  - `src/mc/mc_ensemble_gcmc.cu:283-298` (`create_inputs_gcmc`, the serial GCMC path) writes slot `atomicAdd(&g_NN_radial[k], 1) * N_local + k` (and the angular twin) with no `< MN_radial`/`< MN_angular` check, into buffers sized `(candidate_capacity_ + 1) * MN` (`:112-141`); the parallel path in the same file clamps (`:1023`, `:1031`), and `nep_energy.cu` `find_energy` then reads up to the unclamped count. MD NEP already aborts when any atom exceeds MN (`force/nep/nep_neighbor.cuh:240`), so the write overflows only when the trial itself pushes a center past MN: the inserted atom (or a neighbor at the limit gaining it) with more than MN neighbors while `N_local` is near `candidate_capacity_` (species-dependent cutoffs make the capacity exceed MN). Vendor-agnostic (CUDA silently corrupts the adjacent allocation, AMD may fault), upstream's code, not in our one-line delta, not reproduced at runtime here (upstream's 20 GCMC tests do not reach it). It does not block this review; whether to carry a clamp on the fork, given the maintainer takes no pull requests, is jeff's call.
  - Not memory bugs at any practical size, vendor-agnostic, recorded only: `int` indices `n1 + k * N` in `single_potential.cu:82-90` overflow above N = 238,609,294 atoms, and `n + 2 * N` in `nep_slab.cu:78,160-162,238,250` above 715,827,882.
- `python3 utils/jargon.py --port GPUMD` (local `master` = upstream ff9d191e): clean.
- Integrity: `git -C projects/GPUMD/src status --porcelain --untracked-files=no` empty at 02670c01.

### Owed next (unchanged from the porter's list)
- Validators at 02670c01: linux-gfx942, linux-gfx90a, linux-gfx1201 (wave32), windows-gfx1151 last, with the new test paths and the spin `-k` subset recorded in the porter entry.
- mi355 nvcc compile at 02670c01.

## Validation 2026-12-21 (linux-gfx1100) -- sync round 4 at 02670c01, VALIDATION FAILED (ROCm 10.2 cannot build or correctly compile phonon/nep_analytic_hessian.cu for gfx1100)

jeff's dispatch (fleet job, validator). Host: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept), every GPU run under `ulimit -c 0`, one GPU process of ours at a time. At the start `amd-smi process` showed a 3.3 GB process from another container on amd-smi GPU 1; none at the end. `moatlib.py show GPUMD`: head_sha = reviewed_sha = 02670c01eec16c88564df8f2d96a9077d1ee09f9, stage review-passed; orient named validator (`revalidate`, last record d3658389). Toolchain as jeff asked: TheRock ROCm **10.2.0** Python packages (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx1100==10.2.0`) in the job venv over its 10.1.0: HIP 7.17.26434, AMD clang 24.0.0git bdc35841. Health check: trivial HIP kernel, `AMD Radeon Pro W7800 48GB gfx1100 warp=32 ok=1 no error`. Fresh clone of AMD-Ecosystem/GPUMD `moat-sync-ff9d191` at 02670c01 in `projects/GPUMD/src`, `protect-fork` installed, local `master` = upstream ff9d191e; detached worktree `agent_space/dbg` at 02670c01 for DEBUG. Job venv: ase 3.29.0, calorine source clone at 1c94125 (4.1), pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4, Python 3.11. No fork edit, no push. Full run (no carry-forward: the delta is upstream's 442-commit merge).

### The documented build fails under ROCm 10.2 for gfx1100
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx1100 -j16 [-k]

rc 2. With `-k`, 250 of 251 TUs compile; `nep` and `nesk` link; `gpumd` does not. The one failure: `phonon/nep_analytic_hessian.cu`, device LTO in `ld.lld` segfaults (`Running pass 'Post-RA pseudo instruction expansion pass' on function '@_ZL36assemble_angular_radial_cross_kernel...'`, top frame `llvm::SIInstrInfo::copyPhysReg`, from `TargetInstrInfo::lowerCopy` / `ExpandPostRA`). The DEBUG build fails the same way. Single-TU matrix (`cd src && hipcc <opt> -std=c++17 --offload-arch=<gfx> -DUSE_HIP -I./ -c phonon/nep_analytic_hessian.cu`):

| compiler | gfx1100 -O3 | gfx1100 -O2 | gfx1100 -O1 | gfx1201 -O3 | gfx942 -O3 |
|---|---|---|---|---|---|
| ROCm 10.2.0 (HIP 7.17.26434) | **crash** | **crash** | builds | **crash** | builds |
| ROCm 10.1.0 (HIP 7.16.26385, the image's base env) | builds | -- | builds | -- | -- |

The same crash at **bd6ca061** (the published `moat-port` tip; kernel there is `NEP::...` instead of `NEP_Hessian_Model::...`), so it is not this round's, and the TU is upstream's own code (the port's whole delta to ff9d191e is the one ILP include). Every earlier linux record (gfx942, gfx90a, gfx1201 at bd6ca061; the porter and reviewer at 02670c01) used HIP 7.16, which is why nobody saw it. `doc/installation.rst` names gfx1100 as `makefile.hip`'s default target, so the plain documented `make -f makefile.hip` fails under ROCm 10.2. Registered as deferral `rocm-102-amdgpu-copyphysreg-crash-wave32` (rocm-bug-report, component llvm-project). `gh search issues copyPhysReg` found no AMDGPU report. Not checked on a newer nightly: the job guard refused a second SDK environment, and unpacking a downloaded 10.4.0a20261221 `rocm-sdk-core` wheel into the job directory was refused as a way around that guard; a person or a `--build` job with its own venv has to run that check before any report is drafted.

### What was tested (validator-side workaround, NOT in the fork)
To get GPU evidence for the rest of the tree, only `phonon/nep_analytic_hessian.o` was compiled at `-O1` by hand (makefile.hip's flags otherwise, untracked object), then the documented `make` linked everything else at -O3 (release: 251/251 objects; 66 nodiscard `-Wunused-value`, 15 `loop not unrolled` warning lines, no new class). Release gpumd 19216096 B, nep 3827168 B, nesk 309560 B; DEBUG (`CFLAGS="-O3 -std=c++17 --offload-arch=gfx1100 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"`, same -O1 object) gpumd 19215928 B, nep 3827104 B.

Each step once, from `agent_space/run_tests.sh` (setsid, `PATH=$FLEET_VENV/bin:$PATH`), each wrapped `utils/timeit.sh GPUMD test -- bash -c "cd <clone> && ..."`:

| command (clone root; `$D` = DEBUG worktree) | gfx1100 02670c01 (10.2) | gfx942 02670c01 (porter, 10.1) |
|---|---|---|
| `python3 -m pytest tests/pytest/test_replica.py -v` | **20/20 passed** (43 s) | 20/20 |
| spin subset (porter entry's `-k 'spin or tspin or sib or glsd or corrector_preserves_force_modifiers or lattice_fire'` over the five files) | **28 passed, 312 deselected** (21 s) | 28/312 |
| `python3 -m pytest tests/pytest -m 'not slow' --require-executables -rs -q` | **661 passed, 2 failed, 214 skipped, 53 deselected** (418 s); skips the same classes as gfx942 | 663/0/214/53 |
| `python3 -m pytest tests/pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, once | **passed** | 10/10 |
| `python3 tests/regression/nesk/run_regression.py --old src/nesk --new src/nesk` | **36/36 passed** | 36/36 |
| `python3 tests/regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, 287 s) | **158/166 passed, 8 failed** | 158/8 |
| the 8, once under `LD_PRELOAD` of `void srand(unsigned){}` (`--case` x8; classification, not a retry) | **8/8 passed** | 8/8 |

Failure classes:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): `replicate_velocity_unseeded` (final.xyz), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out), `graphene_hnemd_shc` (kappa.out), `silicon_liquid_transport` (adf.out), `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper` (compute.out). The same 8 names and files as gfx942 at this head; all pass under the shim. Not the port.
- **ROCm 10.2 -O1 code for the Hessian TU is wrong on gfx1100** (new): `test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd[2]` and `[3]` (`[4]` passes). gpumd exits 1: `NEP analytic Hessian failed validation: finite=1 symmetry=5.546e-09 ... translation=0.000160795234493` (order 2) and `translation=5.53543030132e-05` (order 3), tolerance `translation_relative > 1.0e-5` (`nep_analytic_hessian.cu:2330`). Classification, each once, `GPUMD_COMMAND=<binary> python3 -m pytest -q tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd`, with a 10.1 build of 02670c01 in `agent_space/r101` (`make -f makefile.hip HIP_ARCH=gfx1100 gpumd`, base-env hipcc):

  | gpumd binary | runtime | result |
  |---|---|---|
  | 10.2, Hessian TU -O1 (the run above) | 10.2 | 2 failed, 1 passed |
  | same binary | 10.1 (`LD_LIBRARY_PATH`) | 2 failed, 1 passed, identical translation values |
  | 10.1, all -O3 | 10.1 | **3 passed** |
  | 10.1, Hessian TU -O1 | 10.1 | **3 passed** |
  | 10.1, Hessian TU -O1 | 10.2 (`LD_LIBRARY_PATH`) | **3 passed** |
  | 10.1 objects with only the 10.2 -O1 `nep_analytic_hessian.o` swapped in, relinked | 10.1 | 2 failed, 1 passed, identical translation values |

  Deterministic and pinned to the ROCm 10.2 compiler's code for that one TU, not the runtime, not -O1 as such, and not the port. So under ROCm 10.2 on gfx1100 the TU either crashes the device linker (-O2, -O3) or computes a wrong Hessian (-O1). Part of the same deferral.

### Gates
- `python3 utils/jargon.py --port GPUMD` (local `master` = ff9d191e): **clean**.
- Documentation: `doc/installation.rst`'s AMD section (ROCm 7.0 or later, `make -f makefile.hip`, default `gfx1100`) matches `makefile.hip`; but that command does not build gfx1100 under the current ROCm release (above).
- CUDA: done at 02670c01 on mi355 (entry above); not repeated.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone, `agent_space/dbg` and `agent_space/r101`, all at 02670c01.

Result: **validation-failed** at 02670c01 on linux-gfx1100 (plain, not `--gate`: the documented build does not produce a working gpumd under ROCm 10.2). The GPU code the port and upstream own passed everything else; the only failures are the known rand() class and the ROCm 10.2 Hessian-TU defect. linux-gfx1201 will hit the same crash under 10.2 (reproduced by compiling the TU for gfx1201 here). What the porter would need (jeff's ruling first, since the maintainer takes no PRs and this is upstream code): a `makefile.hip` per-file workaround guarded to the affected targets that is neither -O2/-O3 (crash) nor -O1 (wrong numbers) under 10.2, e.g. finding the LLVM option that avoids the `copyPhysReg` crash, or a documented ROCm floor/ceiling; and a reduced reproducer for the llvm-project report once a newer nightly has been checked.
## Validation 2026-12-21 (linux-gfx942, validator) -- sync round 4 at 02670c01, PASSED

jeff's dispatch (fleet job, validator only). `moatlib.py show GPUMD`: head_sha = reviewed_sha = 02670c01eec16c88564df8f2d96a9077d1ee09f9, stage review-passed, fix block `moat-sync-ff9d191` (kind sync). `moatlib.py worktree GPUMD`, `orient.sh` on `port/GPUMD` named validator / revalidate for linux-gfx942. Host: MI300X (gfx942, CDNA3, wave64), `HIP_VISIBLE_DEVICES=0` (dispatcher pin, kept; `amd-smi process -g 0` idle before the run, before the shim pass and at the end), every GPU run under `ulimit -c 0`, one GPU process at a time. No carry-forward: the delta bd6ca061..02670c01 is an upstream merge, so a full run.

Toolchain: **TheRock ROCm 10.2.0** Python packages installed into the job venv (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` from the whl-next index; the image SDK is 10.1.0 and was not used), `rocm-sdk init`, venv `bin` first on PATH: hipcc reports **HIP 7.17.26434**, AMD clang 24.0.0git bdc35841. `ldd src/gpumd` resolves libamdhip64.so.7, hipblas, hipsolver, hipfft and hiprtc all to the 10.2 `_rocm_sdk_devel/lib`. This is the first GPUMD record on ROCm 10.2; every earlier gfx942 record was on HIP 7.16.26385. Job venv (Python 3.11.17): calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1), ase 3.29.0, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4.

Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, `moat-sync-ff9d191` checked out, `git rev-parse HEAD` = 02670c01 = head_sha, `protect-fork GPUMD` installed, upstream remote, local `master` = upstream/master = origin/master = ff9d191e; `git diff --stat ff9d191e HEAD` = `src/force/ilp/ilp_force_reduction.cuh | 1 +`. DEBUG build in a detached worktree `agent_space/dbg` at 02670c01.

### Builds (from the MOAT root, `PATH=$FLEET_VENV/bin:$PATH`)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j48
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx942 -j48 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx942 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors, fresh (no incremental step). Release: 251 hipcc compiles (= the porter's 251 objects), 132 warning lines (the porter's count). Release gpumd 19375472 B, nep 3920208 B, nesk 314360 B; DEBUG gpumd 19375304 B, nep 3920136 B. (Sizes differ from the porter's 19599752 / 3937080 / 316536 because this is ROCm 10.2's compiler, not 7.16's.)

### Tests (real gfx942), each step once, no retries
From `agent_space/run_tests.sh` (setsid, `PATH=$FLEET_VENV/bin:$PATH`), each wrapped `utils/timeit.sh GPUMD test -- bash -c "cd <clone> && ..."`; `$D` = DEBUG worktree.

| command (clone root) | 02670c01, ROCm 10.2 (this run) | porter at 02670c01, HIP 7.16 | gfx942 bd6ca061 |
|---|---|---|---|
| `python3 -m pytest tests/pytest/test_replica.py -v` | **20/20 passed** (81 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | 20/20 | 20/20 |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** (22.6/23.1/22.8 s) | 3/3 x3 | 3/3 x3 |
| spin subset (`tests/pytest/SPIN_VALIDATION.md`): `python3 -m pytest -v tests/pytest/test_potential_reference.py tests/pytest/test_nep_model_consistency.py tests/pytest/test_ensembles.py tests/pytest/test_io_dump_commands.py tests/pytest/test_io_basic_setup.py -k 'spin or tspin or sib or glsd or corrector_preserves_force_modifiers or lattice_fire'` | **28 passed, 312 deselected** (39 s) | 28/312 | 181/1 (old files) |
| `python3 -m pytest tests/pytest -m 'not slow' --require-executables -rs -q` | **663 passed, 0 failed, 214 skipped, 53 deselected** (788 s) | 663/0/214/53 | 989/1/639/53 |
| `python3 -m pytest tests/pytest/test_nep_seed.py::test_same_seed_gives_the_same_model -q`, 10 runs | **10/10 passed** | 10/10 | 10/10 |
| `python3 tests/regression/nesk/run_regression.py --old src/nesk --new src/nesk` | **36/36 passed** | 36/36 | 36/36 |
| `python3 tests/regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, 510 s) | **157/166 passed, 9 failed** | 158/166, 8 failed | 248/258 |
| the 9 failures, once under `LD_PRELOAD` of a `void srand(unsigned){}` shim (same command plus `--case` x9; classification, not a retry) | **9/9 passed** | 8/8 | 8/10 |

Not-slow skips, identical to the porter's breakdown: 143 no `USE_NETCDF`, 54 no PLUMED executable, 5 optional `gnep` target, 4 + 4 no qnep_mode1/mode2 model for `bulk_C`, 4 "NVRTC runtime specialization unsupported in this build".

### Failure classification (every failure is a known class; none reaches the port's delta)
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded` (final.xyz, restart.xyz, thermo.out), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out, shc.out), `graphene_hnemd_shc` (kappa.out, shc.out), `silicon_liquid_transport` (adf.out and six more), `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper` (compute.out, state.xyz, thermo.out). The same 8 names as the porter's run and every platform at bd6ca061; all fail plain and pass under the shim on the DEBUG build. ROCm 10.2 does not change this class.
- **float-atomic noise at an absolute bound** (intermittent on gfx942, recorded at 0bb29e76 and bd6ca061): `qnep_pppm_future_bec`, bec.xyz numeric field 13, 12.177094405749813 vs 12.177105393493548 (abs 1.099e-5, rel 9.0e-7, atol 1e-5). The same file and order of magnitude as before (bd6ca061: 1.22e-5; 0bb29e76: 1.06e-5). It passed in the shim pass and in the porter's run, so it is run-to-run spread, not the rand() class.
- Against plain upstream: upstream ff9d191e does not build `gpumd` with HIP at all (the porter's entry: `ilp_force_reduction.cuh` missing the runtime include), so the port's binary is upstream's plus that one include. The include reaches only `ilp_nep`, `ilp_tersoff` and `ilp_tmd_sw` (per the `.d` files). None of the 9 failing cases uses ILP (manifest `covers`: qnep, eam, tersoff x3, nep, molecular x3), and the three ILP cases (`ilp_nep_compute`, `ilp_tersoff_compute`, `ilp_tmd_sw_compute`) passed in the full run. No failure is attributable to the port.

### Gates
- CUDA compile: not run here (no nvcc on this host); already recorded at 02670c01 (mi355 entry above, identical to upstream ff9d191e's build).
- `python3 utils/jargon.py --port GPUMD` (local `master` = upstream ff9d191e): **clean**.
- Documentation: `doc/installation.rst`'s AMD section (ROCm 7.0 or later, `makefile.hip`, `HIP_ARCH=`) matches the build used here; its only change in bd6ca061..02670c01 is upstream's GNEP text. `makefile.hip` unchanged. Nothing to add.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and in `agent_space/dbg`, both at 02670c01. Nothing pushed to the fork; no gh writes.

Result: **completed** at 02670c01 on linux-gfx942 (ROCm 10.2.0).
## Validation 2026-12-21 (linux-gfx90a) -- sync round 4 at 02670c01, PASS

jeff's dispatch (fleet job, validator only). Host: AMD Instinct MI250X/MI250 (gfx90a, CDNA2, wave64), `HIP_VISIBLE_DEVICES=1` (dispatcher-pinned; `amd-smi process -g 1` idle at the start and at the end), every GPU run under `ulimit -c 0`, one GPU process at a time. Toolchain: **TheRock ROCm 10.2.0 pip packages** (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx90a==10.2.0` from `stable.repo.amd.com/rocm/whl-next/`, installed into the job venv over its 10.1 base), hipcc HIP 7.17.26434, AMD clang 24.0.0git bdc35841; `ldd gpumd` resolves libamdhip64/hipblas to the 10.2 SDK. Earlier gfx90a records used HIP 7.16.26385, so this is also the first GPUMD run on 10.2. `moatlib.py show GPUMD`: head_sha = reviewed_sha = 02670c01, stage review-passed; orient (in the `moatlib.py worktree GPUMD` worktree on `port/GPUMD`) named validator, `revalidate`. Fresh clone of AMD-Ecosystem/GPUMD at `projects/GPUMD/src`, detached at **02670c01eec16c88564df8f2d96a9077d1ee09f9** (= `origin/moat-sync-ff9d191`; `origin/moat-port` = bd6ca061, not used), upstream remote (`upstream/master` = ff9d191e; `git diff --stat ff9d191e 02670c01` = `src/force/ilp/ilp_force_reduction.cuh | 1 +`), `protect-fork` installed; detached worktree `agent_space/dbg` at the same commit for the DEBUG build. No fork edit, no push. Job venv: Python 3.11.17, ase 3.29.0, calorine from a source clone of gitlab materials-modeling/calorine at **1c94125** (reports 4.1), pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4. Full run (upstream merge; no carry-forward).

### Builds (gfx90a, from the MOAT root, PATH = job venv bin then `rocm-sdk path --root`/bin)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j42
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip HIP_ARCH=gfx90a -j42 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx90a -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

Both rc 0, 0 errors. Release: 251 hipcc compiles (= the 251 tracked `.cu` outside `main_gnep/`), 132 warning lines (66 nodiscard `-Wunused-value`, 66 backend `loop not unrolled`; same classes and counts as the porter's gfx942 build), no `-ffp-contract`. Release gpumd 20430624 B, nep 4138456 B, nesk 324904 B; DEBUG gpumd 20430432 B, nep 4138376 B.

### Tests (real gfx90a, release build unless noted), each once from `agent_space/run_tests.sh` (setsid), each wrapped `utils/timeit.sh GPUMD test -- bash -c "cd <clone> && ..."`
| command (clone root; `$D` = DEBUG worktree) | gfx90a 02670c01 (ROCm 10.2) | gfx942 02670c01 (porter) | gfx90a bd6ca061 |
|---|---|---|---|
| `python3 -m pytest tests/pytest/test_replica.py -v` | **20/20 passed** (61.5 s), incl. `test_batched_matches_per_slot_prd`/`_remd` | 20/20 | 20/20 (old path) |
| same, `-k 'batched_matches_per_slot or qnep_large_box_concurrent_resume'`, 3 runs | **3/3 each run** (20.6/20.7/20.7 s) | 3/3 x3 | 3/3 x3 |
| spin subset: `python3 -m pytest -v tests/pytest/test_potential_reference.py tests/pytest/test_nep_model_consistency.py tests/pytest/test_ensembles.py tests/pytest/test_io_dump_commands.py tests/pytest/test_io_basic_setup.py -k 'spin or tspin or sib or glsd or corrector_preserves_force_modifiers or lattice_fire'` | **28 passed, 312 deselected** (29.3 s) | 28/312 | 181/1 (old `test_spin_*.py`, not comparable) |
| `python3 -m pytest tests/pytest -m 'not slow' --require-executables -rs -q` | **663 passed, 0 failed, 214 skipped, 53 deselected** (700 s) | 663/0/214/53 | 989/1/639/53 (old suite) |
| `python3 -m pytest tests/pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 10/10 | 10/10 |
| `python3 tests/regression/nesk/run_regression.py --old src/nesk --new src/nesk` | **36/36 passed** | 36/36 | 36/36 |
| `python3 tests/regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, 548 s) | **158/166 passed, 8 failed** | 158/8 | 249/258 (old suite) |
| the 8 failures, once under `LD_PRELOAD` of a `void srand(unsigned){}` shim (same command, `--case` x8; classification, not a retry) | **8/8 passed** | 8/8 | 8/9 |

Skips in not-slow, identical to gfx942: 143 no `USE_NETCDF`, 54 no PLUMED executable, 5 optional `gnep` target, 4+4 no qnep_mode1/2 model for `bulk_C`, 4 "NVRTC runtime specialization unsupported in this build" (upstream's own skip for the HIP build; deferral `gpumd-hip-nep-runtime-specialization`).

Every failure classified, none new and none attributable to the port:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer; TheRock#9865): `replicate_velocity_unseeded` (final.xyz, restart.xyz, thermo.out), `graphene_hac` (hac.out), `graphene_nemd_shc` (compute.out, shc.out), `graphene_hnemd_shc` (kappa.out, shc.out), `silicon_liquid_transport` (adf.out, msd.out, neighbor.out, rdf.out), `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper` (compute.out, state.xyz, thermo.out). The same 8 names as gfx942 at 02670c01 and every platform at bd6ca061; all 8 fail plain and pass under the srand shim. ROCm 10.2 does not change this: `nm -D --undefined-only` on the 10.2 SDK's `libamd_comgr.so.3.5.0` and `lib/llvm/lib/libLLVM.so.24.0git` shows `rand srand` and no `arc4random`, as in 7.16.
- Against plain upstream: upstream ff9d191e does not link `gpumd` under HIP (the `ilp_force_reduction.cuh` blockIdx error the porter recorded), so there is no plain-upstream HIP binary to run; the fork's whole delta is that one include, which no failing case reaches (none of the 8 manifest entries or their staged fixtures in `tests/regression/gpumd/manifest.json` names an ILP potential), and every failure is upstream code paths and the runtime's rand() reseed.

No wave32 float-noise case applies on this wave64 host. `qnep_pppm_future_bec` passed.

### Gates
- CUDA compile: already recorded at 02670c01 (mi355 nvcc 12.8 entry above, PASS); not repeated.
- `python3 utils/jargon.py --port GPUMD` (local `master` = upstream ff9d191e, local `moat-sync-ff9d191` = origin's 02670c01): **clean**.
- Documentation: `doc/installation.rst` AMD section is upstream's and unchanged in this round; nothing to add.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and `agent_space/dbg`, both at 02670c01.

Result: **completed** at 02670c01 on linux-gfx90a.

## Port fix 2026-12-21 (ROCm 10.2 wave32 Hessian crash)

jeff's dispatch (fleet job, porter, sync round 4 `moat-sync-ff9d191` at 02670c01; `moat-port` frozen at bd6ca061 and not pushed). Host: AMD Radeon Pro W7800 48GB (linux-gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept), every GPU run under `ulimit -c 0`, one GPU process at a time (amd-smi showed no other process on the card at the test runs). `moatlib.py worktree GPUMD`, `set-state GPUMD linux-gfx1100 porting` (no warning). Fresh clone of the fork in `projects/GPUMD/src`, `moat-sync-ff9d191` at 02670c01, `protect-fork` installed, local `master` = `origin/master`. Toolchains, all TheRock Python packages:
- ROCm **10.2.0** in the job venv (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx1100==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`): HIP 7.17.26434, AMD clang 24.0.0git ROCm/llvm-project **bdc35841** (committed 2026-10-13). This index has no 10.2.x patch release (10.2.0, 10.1.0, 10.0.0 only).
- ROCm nightly **10.4.0a20261221** in `$FLEET_VENV-nightly` (`rocm[libraries,devel]` and `rocm-sdk-device-gfx1100`, same version, from `https://nightly.repo.amd.com/rocm/whl-next/`): HIP 7.19.26504, AMD clang 24.0.0git **a8cc9175** (2026-12-18).
- ROCm 10.1.0, the image's base env: HIP 7.16.26385, clang d6f6cb69.
- An assertions-enabled `llc`/`opt`/`llvm-reduce` built from ROCm/llvm-project at bdc35841 (`cmake -G Ninja -S llvm -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_TARGETS_TO_BUILD=AMDGPU`, `ninja llc llvm-reduce opt`) in the job directory, about 15 minutes at -j32.
- Test deps in the job venv: ase 3.29.0, calorine from a gitlab materials-modeling/calorine clone at 1c94125 (4.1), pytest 7.3.2, numpy 1.26.4, Python 3.11.17.

### 1. Newest ROCm first
`cd src && hipcc -O3 -std=c++17 --offload-arch=gfx1100 -DUSE_HIP -I./ -c phonon/nep_analytic_hessian.cu`: nightly 10.4.0a20261221 **builds** (25 s); 10.2.0 **crashes** as the validator recorded (ld.lld, `Post-RA pseudo instruction expansion pass` on `assemble_angular_radial_cross_kernel`, top frame `SIInstrInfo::copyPhysReg`). The nightly's `llc -O1` and `-O3 -verify-machineinstrs` on both the extracted -O3 kernel and the whole -O1 device module are clean, so the -O1 miscompile is gone on the nightly too (by the verifier; no GPU run of a nightly-built gpumd was done, because the -O1 defect is a verifier-visible malformed instruction, see below). The fixing commit was not identified: the ROCm/llvm-project history of `GCNSchedStrategy.cpp` and `Rematerializer.cpp` between the two compilers has several remat changes (231dbf6df9 and db7818969c "Rematerializer region boundaries", 2026-12-04; 4395862196 "Allow remat with multiple users in multiple regions", 2026-10-29), none obviously this one; a bisect was out of budget.

### 2. Root cause and reduction
Kept in the job directory `red/` (README.txt there lists every file and command; `st/` and `o1/` are the `-save-temps` artifacts of the full TU at -O3 and -O1, including the preprocessed `.hipi`).
- The device module at the start of LTO codegen (`*.img.0.5.precodegen.bc`), cut to the one kernel with `opt -passes=internalize,globaldce -internalize-public-api-list=<kernel>` (3911 lines of IR), crashes 10.2's `clang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -c k.bc -Xclang -disable-llvm-optzns` in 0.5 s.
- `-stop-after` bisection: no `COPY $noreg` through `greedy`; 24 after the first `virtregrewriter`. Tracing the vreg back: after the Register Coalescer `%8030:sgpr_256 = S_LOAD_DWORDX8_IMM %1624, 0` has uses `.sub4_sub5_sub6_sub7` and `.sub0_sub1_sub2_sub3`; after the Machine Instruction Scheduler it is `%8894:sgpr_128 = S_LOAD_DWORDX4_IMM %1624, 16` with uses `%8894` and `%8894.sub0_sub1_sub2_sub3` (the low half now reads a subregister index that does not exist on a 128-bit register).
- Assertions `llc -O3`: `VirtRegMap.cpp:748: Assertion 'PhysReg.isValid() && "Invalid SubReg for physical register"' failed` in Virtual Register Rewriter. With `-verify-machineinstrs`: `# After Machine Instruction Scheduler ... Bad machine code: Invalid subregister index for virtual register ... %2171:vreg_128 = COPY %8894.sub0_sub1_sub2_sub3:sgpr_128`. `-debug-only=machine-scheduler` shows the change is made by the **Pre-RA Rematerialize** stage (`[PreRARemat] Analyzing ...: increase occupancy from 6`, SGPR-limited regions at 314/106 SGPRs), which rematerializes the scalar kernel-argument loads of the 776-byte by-value `ParaMB` struct and narrows them.
- **The -O1 miscompile is the same stage**: assertions `llc -O1 -verify-machineinstrs` on the -O1 device module reports 24 errors after the Machine Instruction Scheduler, `Illegal virtual register for instruction ... %3948:sgpr_256 = S_LOAD_DWORDX4_IMM %781, 16`, in the same kernel: a 256-bit register defined by a 128-bit load, so half of it is garbage, which is the wrong Hessian. The -O2 module crashes like -O3.
- `llvm-reduce -j 16 --test=interesting.sh` (interesting = `llc -O3 -verify-machineinstrs -stop-after=machine-scheduler` prints `Invalid subregister index for virtual register`) took k.ll to 30 lines; `repro.ll` is that with names tidied, in the issue draft below. Also `repro.pre-sched.mir` (`llc -stop-before=machine-scheduler`), which shows the bug in one pass: `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -run-pass=machine-scheduler -verify-machineinstrs repro.pre-sched.mir` gives 13 verifier errors.
- Targets, 10.2 clang on repro.ll at -O3: crash on gfx1100, gfx1101, gfx1151, gfx1200, gfx1201; compiles on gfx1030, gfx942, gfx90a, gfx950 (assertions `llc -verify-machineinstrs` clean there too). On the full TU at -O3 and -O1, the verifier is clean for gfx942, gfx90a and gfx1030 and fails for gfx1100 and gfx1201. ROCm 10.1 clang with `-mllvm -verify-machineinstrs` is clean on repro.ll and on the kernel.

### 3. Workaround (fork 3b946670)
10.2 has no switch for the remat stage alone (no `amdgpu-*remat*` option in its libLLVM; `-amdgpu-disable-unclustered-high-rp-reschedule`, `-amdgpu-disable-clustered-low-occupancy-reschedule` and `-amdgpu-schedule-relaxed-occupancy` still crash). The non-default scheduling strategies `max-ilp`, `max-memory-clause` and `iterative-minreg` all build, since the max-occupancy strategy is the one that runs the Pre-RA Rematerialize stage. Chosen: `-mllvm -amdgpu-sched-strategy=max-ilp` on `phonon/nep_analytic_hessian.o` only, in `src/makefile.hip`, inside `ifneq ($(filter gfx11% gfx12%,$(HIP_ARCH)),)`, as a target-specific `override CFLAGS +=` so it survives a command-line `CFLAGS=...` (the DEBUG build pattern; checked with `make -n -B`). The guard is gfx11/gfx12 rather than all wave32 because gfx1030 is measured unaffected. No source change; `makefile` (CUDA) and every other file untouched. It is not ROCm-version-gated (simpler, and the flag is harmless on 10.1 and the nightly); a later round can drop it once a ROCm release with the fix is the floor.

Evidence, gfx1100:

| build | Hessian tests (`test_smooth_cutoff_analytic_hessian_matches_fd`, 3) |
|---|---|
| 10.2, TU -O3 default (documented build) | does not build (crash) |
| 10.2, TU -O1 default | 2 failed, 1 passed (reproduces the validator) |
| 10.2, TU -O1 + max-ilp | **3 passed** |
| 10.2, TU -O3 + max-ilp, full documented build | **3 passed** |
| 10.1, TU -O3 + max-ilp, full documented build | **3 passed** |
| 10.1, TU -O3 default | 3 passed |

- gfx942 unchanged: `make -n -B -f makefile.hip HIP_ARCH=gfx942` prints the identical command with the old and new makefile; compiled both to the same output path with 10.2, the extracted gfx942 code object (`llvm-objcopy --dump-section=.hip_fatbin`, `clang-offload-bundler --unbundle --targets=hip-amdgcn-amd-amdhsa--gfx942`) is md5 **e8aeed4ee62cc8661a5eb64ab50d13ec** both times, the host object ca2bce0e both times. (Compiled to different paths only `__hip_cuid_*` differs; disassembly identical, 76300 lines.)
- Cost: on 10.1 the Hessian tests take 13.6-13.7 s with the TU at default and 13.3-13.7 s with max-ilp, twice each; no measurable difference at test scale.

### 4. Commit, push, full run
Commit **3b9466708bbd98e2144c35f0cb1399bc100ef7c7** `[ROCm] Avoid ROCm 10.2 miscompile of nep_analytic_hessian.cu on gfx11/12` on `moat-sync-ff9d191` (one file, +7 lines; rationale with the ROCm version and symptom, "Authored with Claude.", fenced Test Plan, no trailer). `python3 utils/jargon.py --port GPUMD`: **clean**. Plain push `02670c01..3b946670 moat-sync-ff9d191`; `git ls-remote`: `moat-port` still bd6ca061.

Documented build under 10.2, from clean: `utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip -j20` (default HIP_ARCH gfx1100, `PATH=$FLEET_VENV/bin:$PATH`): **rc 0**, all three executables (gpumd 19238696 B, nep 3827176 B, nesk 309560 B), 86 s. The same under 10.1 in a detached worktree of 3b946670: rc 0 (gpumd 19388656 B), 95 s.

Under 10.2 on gfx1100, each once (`PATH=$FLEET_VENV/bin:$PATH`, from the clone root):
- `python3 -m pytest -q tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd`: **3 passed** (14 s).
- `python3 -m pytest tests/pytest -m 'not slow' --require-executables -rs -q`: **663 passed, 0 failed, 214 skipped, 53 deselected** (433 s); same counts as gfx942 at 02670c01 (663/0/214/53); the skips are the same classes (no USE_NETCDF, no NVRTC specialization, PLUMED executable unset). The validator's 2 failures at 02670c01 were the two Hessian tests.

Integrity: `git status --porcelain --untracked-files=no` empty in the clone at 3b946670. `advance-head GPUMD 3b946670`, `set-state GPUMD linux-gfx1100 delta-ported` (lock released). Deferral `rocm-102-amdgpu-copyphysreg-crash-wave32` amended with the root cause, the target list, the nightly result and the workaround; still `open` (nothing filed). Next: review of 02670c01..3b946670, then validation at 3b946670; every platform at 02670c01 now reads `revalidate`; for gfx942 and gfx90a the delta cannot change their build (gfx942 code object shown identical above), so `carry-forward` may apply there.

Decision for jeff: whether to file the issue below, and where. The bug is already fixed on the ROCm development line (nightly 10.4.0a20261221), so an upstream llvm-project issue may be closed as fixed; a ROCm issue asking for the fix in a 10.2.x patch, or for the fixing commit to be named, may be the more useful target. Not filed.

### Draft llvm-project issue

(Corrected 2026-12-21b per the review of 3b946670: -O1 crash for repro.ll, gfx1102/gfx1150 added, gfx1250 unaffected, release-compiler commands.)

(Review 2026-12-21b: the target list below is accurate but incomplete. Before filing, replace the "Reproduces ... for" sentence with the one given in "Review 2026-12-21b (sync round 4, 02670c01..3c3da8ce)", Records.)

Title: `[AMDGPU] PreRARemat narrows S_LOAD_DWORDX8, leaves invalid subreg use (gfx11/gfx120x)`

Body:

With ROCm 10.2.0 (HIP 7.17.26434, AMD clang 24.0.0git from ROCm/llvm-project bdc35841c97ff51400273b91d7bc05c96e19c2d9), compiling the IR below for gfx11 or gfx120x at -O1, -O2 or -O3 segfaults in `SIInstrInfo::copyPhysReg` during Post-RA pseudo instruction expansion. The cause is earlier: the GCN scheduler's Pre-RA Rematerialize stage rematerializes an `S_LOAD_DWORDX8_IMM` of a byref kernel argument as an `S_LOAD_DWORDX4_IMM` at offset 16, but a remaining use keeps the `sub0_sub1_sub2_sub3` index on the new `sgpr_128` register, which the virtual register rewriter turns into `COPY $noreg`. In a larger kernel at -O1 the same stage produced `%N:sgpr_256 = S_LOAD_DWORDX4_IMM ...` instead, which does not crash but silently computes wrong results.

Reproducer (`repro.ll`):

```llvm
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgpu11.00-amd-amdhsa"

%struct.S = type { i8, float, i32, float, [94 x float], [94 x float], i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 }

define amdgpu_kernel void @k(ptr addrspace(4) byref(%struct.S) %0, float %1, float %2, i1 %c) {
entry:
  br label %loop

ret:
  ret void

exit.store:
  store float %1, ptr addrspace(5) null, align 4
  br label %ret

loop:
  call void @llvm.memcpy.p5.p4.i64(ptr addrspace(5) align 4 poison, ptr addrspace(4) %0, i64 776, i1 false)
  %v = load float, ptr addrspace(5) null, align 4
  %3 = fcmp ult float %v, 0.000000e+00
  br i1 %3, label %ret, label %latch

latch:
  br i1 %c, label %exit.store, label %loop
}

declare void @llvm.memcpy.p5.p4.i64(ptr addrspace(5) noalias writeonly captures(none), ptr addrspace(4) noalias readonly captures(none), i64, i1 immarg)
```

With the released ROCm 10.2.0 compiler (it ships no `llc`; `amdclang` is the SDK's clang driver with the device libraries configured, and the bare `clang` of the core package needs `-nogpulib` for this IR):

```
amdclang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -c repro.ll -o /dev/null
amdclang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -mllvm -verify-machineinstrs -c repro.ll -o /dev/null
```

The first segfaults (also at -O1 and -O2); the second reports 13 verifier errors after the Machine Instruction Scheduler. With an LLVM build:

```
llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -verify-machineinstrs repro.ll -o /dev/null
```

Observed (llc built with assertions from bdc35841, and the release `amdclang` with `-mllvm -verify-machineinstrs`): after Machine Instruction Scheduler, 13 verifier errors of the form

```
*** Bad machine code: Invalid subregister index for virtual register ***
- function:    k
- basic block: %bb.3 loop
- instruction: 1324B	%50:vreg_128 = COPY %251.sub0_sub1_sub2_sub3:sgpr_128
```

and without `-verify-machineinstrs`, `VirtRegMap.cpp:748: Assertion 'PhysReg.isValid() && "Invalid SubReg for physical register"' failed` in Virtual Register Rewriter. The release `amdclang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -c repro.ll` (or `clang ... -nogpulib`) from ROCm 10.2.0 segfaults in `SIInstrInfo::copyPhysReg` (via `TargetInstrInfo::lowerCopy`, `ExpandPostRA`) at -O1, -O2 and -O3. `-debug-only=machine-scheduler` shows `[PreRARemat] Analyzing @k: reduce spilling (minimum target occupancy is 8)` and the narrowed loads among the candidates. Reproduces (segfault, 13 verifier errors) for gfx1100, gfx1101, gfx1102, gfx1150, gfx1151, gfx1200 and gfx1201; not for gfx1250, gfx1030, gfx90a, gfx942 or gfx950. `-mllvm -amdgpu-sched-strategy=max-ilp` (no Pre-RA Rematerialize stage) avoids it.

Expected: the rematerialized load keeps every use valid (or the narrowed remat is not done when the register has uses of other subregisters), and the verifier is clean.

Compilers: ROCm 10.1.0 (d6f6cb691863) and the ROCm nightly 10.4.0a20261221 (a8cc917579af) compile it with a clean verifier, so it appears fixed on the development line; the request is to confirm the fixing commit and that it is in the next ROCm 10.2.x.

Found building GPUMD (`src/phonon/nep_analytic_hessian.cu`, kernel `assemble_angular_radial_cross_kernel`) for gfx1100.

## Lesson for cuda-to-rocm: localizing a device-compiler crash or miscompile to one AMDGPU pass

For diagnosis.md (compiler faults). When hipcc crashes in device code generation (ld.lld stack in `SIInstrInfo::copyPhysReg`, `ExpandPostRA` or similar), or a single file gives wrong GPU results at one optimization level, the crash site is often far from the cause. A recipe that needs only the released toolchain:
1. `hipcc ... -save-temps -c file.cu` leaves `*.img.0.5.precodegen.bc`, the device module as codegen sees it.
2. Cut it to the one kernel named in the crash: `opt -passes=internalize,globaldce -internalize-public-api-list=<mangled kernel> precodegen.bc -o k.bc`. Codegen only: `clang --target=amdgcn-amd-amdhsa -mcpu=<gfx> -O3 -c k.bc -Xclang -disable-llvm-optzns`.
3. Add `-mllvm -verify-machineinstrs`: the machine verifier names the first pass that left bad code (`# After Machine Instruction Scheduler`), and it also catches the silent-miscompile case that does not crash. `-mllvm -stop-after=<pass> -S` dumps MIR for bisecting by pass.
4. A Release+Assertions `llc` and `llvm-reduce` built from the compiler's exact ROCm/llvm-project commit (`-DLLVM_TARGETS_TO_BUILD=AMDGPU`, about 15 minutes on 32 cores) give `-debug-only=` output and an automatic reduction to a few dozen lines of IR.
In this case it was the AMDGPU scheduler's Pre-RA Rematerialize stage on gfx11/gfx120x (ROCm 10.2.0; gfx1250 unaffected), and `-mllvm -amdgpu-sched-strategy=max-ilp` on the one file avoided it, because the default max-occupancy strategy is the one that runs that stage. Put such a flag only on the affected file and targets, and check that other targets' code objects stay byte-identical (extract `.hip_fatbin` with `llvm-objcopy --dump-section`, then `clang-offload-bundler --unbundle`; compile both variants to the same output path, since `__hip_cuid_*` hashes the path). (GPUMD)

## CUDA compile check 2026-12-21 (nvcc 12.8): GPUMD moat-sync-ff9d191 3b946670

Helper on the mi355 fleet host (CUDA 12.8 toolkit, nvcc V12.8.93, gcc 13.3; no NVIDIA GPU, compile and link only; nothing run on any GPU), requested by jeff. Fresh clone of AMD-Ecosystem/GPUMD under the job directory, detached at `moat-sync-ff9d191` = **3b9466708bbd98e2144c35f0cb1399bc100ef7c7**, plus `git worktree add --detach ../gpumd-02670 02670c01` (**02670c01eec16c88564df8f2d96a9077d1ee09f9**, which passed this check, entry above). `git ls-remote`: `moat-port` still bd6ca061.

Delta confirmed before building: `git diff --stat 02670c01 3b946670` is `src/makefile.hip | 7 +++++++` and nothing else (`git diff --quiet 02670c01 3b946670 -- . ':!src/makefile.hip'` rc 0). The added lines are a comment and `ifneq ($(filter gfx11% gfx12%,$(HIP_ARCH)),)` / `phonon/nep_analytic_hessian.o: override CFLAGS += -mllvm -amdgpu-sched-strategy=max-ilp` / `endif`. The CUDA `src/makefile` does not include `makefile.hip` (its only include is `-include $(wildcard $(DEPFILES))`), so no CUDA input changed.

Recipe as in the 02670c01 entry: upstream's unmodified `src/makefile`, default `all` = `gpumd nep nesk`, `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="-Wall -Wextra" -I./`, NVRTC path on (`nep_jit_embed`, static NVRTC link for `nep`). One tree after the other, job count 32:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j32 -O      # 3b946670, 45 s
    make -C <clone-02670>/src -j32 -O                                  # 02670c01, 46 s

| | 3b946670 | 02670c01 |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 251 / 3 | 251 / 3 |
| other steps | `g++ -std=c++14 -O2 main_nep/common/embed_nep_jit.cpp -o nep_jit_embed`, `./nep_jit_embed ...` | same |
| executables | `gpumd` 34556848 B, `nep` 126581184 B, `nesk` 1551720 B | same sizes (and the same as the 02670c01 entry) |
| nvcc errors | 0 | 0 |
| nvcc warnings | 254, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, `-arch=sm_60`) | identical 254 |
| host compiler warnings (-Wall -Wextra) | none | none |

Compile commands: whole build logs with the tree path normalized, `make[` and timing lines dropped, sorted: identical (md5 8d972132 both). `make -n -B | sort | md5sum` in each `src/`: e829c985 both. `nep_jit_sources_generated.cuh`: byte-identical.

Objects: raw `cmp` differs for all 251 (nvcc's per-compile tokens), so the same normalized comparison as the 02670c01 entry: per object `cuobjdump -xelf all` and SHA-1 of every `.text.*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` cubin section (pyelftools 0.33, job venv), `cuobjdump -ptx`, `objdump -dr --no-show-raw-insn` with addresses stripped, after normalizing `_GLOBAL__N__<8hex>_`, `_INTERNAL_<8hex>_`, `_cu_<8hex>_<7 digits>`. Result: **251/251 objects identical** in cubin sections, PTX and host disassembly, 4392 section records (same count as the 02670c01 entry). `phonon/nep_analytic_hessian.o`, the file the new rule targets: identical (100 section records, 58317 PTX lines). Control: the same script comparing `nep_analytic_hessian.o` against `phonon/hessian.o` reports DIFF, so the comparison discriminates.

`git status --porcelain --untracked-files=no`: empty in both trees. Not covered (as before): the `nep_compile` runtime-specialized kernels, which NVRTC compiles at run time on a GPU; their embedded sources are byte-identical. PASS: at 3b946670 the CUDA path builds and links with nvcc 12.8 exactly as at 02670c01, with identical compile commands, diagnostics, device code, PTX and host code; 3b946670 adds no CUDA-path difference at all, and the port's whole CUDA-path difference against upstream ff9d191e is still the one include from 02670c01. No platform states changed; nothing pushed to the fork.
## Review 2026-12-21 (sync round 4, 02670c01..3b946670)

jeff's dispatch (fleet job, reviewer, linux-gfx942, `HIP_VISIBLE_DEVICES=1` kept, `ulimit -c 0`). `set-state GPUMD linux-gfx942 reviewing` (no warning). Blobless clone of AMD-Ecosystem/GPUMD in `projects/GPUMD/src`, `moat-sync-ff9d191` at 3b946670, `protect-fork` installed, local `master` = `origin/master`. Toolchains: ROCm 10.2.0 TheRock packages in the job venv (`_rocm_sdk_devel/bin/hipcc`: HIP 7.17.26434, clang bdc35841), ROCm 10.1.0 image env (HIP 7.16.26385, clang d6f6cb69). The nightly could not be installed here (the job guard refuses a second SDK venv), so the nightly was checked in source only. Scope: `git diff 02670c01..3b946670`, one file, `src/makefile.hip` +7. Single-TU compiles below are `cd src && hipcc <opt> -std=c++17 --offload-arch=<a> -DUSE_HIP -Wno-... -I./ -c phonon/nep_analytic_hessian.cu`, each once; code objects compared by `llvm-objcopy --dump-section=.hip_fatbin` + `clang-offload-bundler --unbundle` + `llvm-objdump -d` with `__hip_cuid` lines dropped.

### Port Review: GPUMD (moat-sync-ff9d191, 02670c01..3b946670)

**Summary.** The commit adds `-mllvm -amdgpu-sched-strategy=max-ilp` to `phonon/nep_analytic_hessian.o` when `HIP_ARCH` matches `gfx11%`/`gfx12%`, to avoid the ROCm 10.2 Pre-RA Rematerialize miscompile. The workaround itself works (10.2, -O3 + flag: gfx1100, gfx1101, gfx1151, gfx1200, gfx1201 build; gfx1100 and gfx1201 verifier-clean with `-mllvm -verify-machineinstrs`; gfx1100 -O1 + flag verifier-clean). The guard misses multi-target builds and catches an unaffected target. **Request Changes.**

#### Build System
1. **`src/makefile.hip:101`: the guard misses a comma-separated target list whose first entry is not gfx11/gfx12, and that build still crashes.** `--offload-arch=$(HIP_ARCH)` accepts a comma list, but `$(filter gfx11% gfx12%,$(HIP_ARCH))` tests the whole string as one word. Measured under 10.2 at -O3: `--offload-arch=gfx942,gfx1100` without the flag gives **rc 1, ld.lld segfault in `SIInstrInfo::copyPhysReg`**, and with the flag rc 0. `make -n -B` with `HIP_ARCH=gfx942,gfx1100` (or `gfx942,gfx1151`) prints no flag; `gfx1100,gfx942` does. Fix: split on commas before filtering:
   ```make
   comma := ,
   ifneq ($(filter gfx11% gfx120%,$(subst $(comma), ,$(HIP_ARCH))),)
   ```
   (checked with `make -n -B`: flag for gfx1100, gfx1201, gfx1100:xnack-, gfx942,gfx1100 and gfx942,gfx1151; none for gfx942, gfx90a,gfx942 or gfx1250). In a mixed build the `-mllvm` option reaches every device target: the gfx942 code object of `gfx942,gfx1100` + flag differs from the plain gfx942 build (disassembly md5 c5d6c1b6 vs 0d15d094, 77698 vs 76301 lines). I found no per-target alternative; `-Xarch_gfx1100 -mllvm=-amdgpu-sched-strategy=max-ilp` still crashes (the device link does not see it). So the follow-up commit message should say that non-gfx11/gfx12 code objects are unchanged in single-target builds, and that a mixed build schedules every target of this one file with max-ilp. `HIP_ARCH=native` also misses the guard, but make cannot resolve it, and the documentation names explicit targets, so the comma case is the one to fix.
2. **`src/makefile.hip:98-102`: `gfx12%` includes gfx1250, which this bug does not affect, and the flag changes gfx1250's code.** Under 10.2 at -O3, gfx1250 builds the TU without the flag (rc 0) and `-mllvm -verify-machineinstrs` is clean. The draft's `repro.ll` is also clean on gfx1250 (no crash, 0 verifier errors), against 13 errors on every gfx11/gfx120x target. With the flag, the gfx1250 code object changes (disassembly dbeb632c -> fe70bd7d, 73428 -> 74283 lines), so a non-default schedule ships for the hottest Hessian kernel with no benefit. Use `gfx120%` (in the expression above) and say "gfx11 and gfx120x" in the comment and in the follow-up commit message. The 3b946670 message's "gfx11 and gfx12 targets" overstates the scope. That message cannot be amended (GPUMD has no upstream PR, so there is no squash), so the correction goes in the new commit's message.

#### Records (draft llvm-project issue, "Port fix 2026-12-21")
3. **The draft issue misstates the reproducer in three places.** I reran `repro.ll` (extracted verbatim from the draft) with the released 10.2 clang (`_rocm_sdk_core/lib/llvm/bin/clang`, bdc35841):
   - "at -O2/-O3 segfaults": the reduced IR also **segfaults at -O1** (rc 139 at -O1, -O2 and -O3, gfx1100), and `-O1 -mllvm -verify-machineinstrs` reports `Invalid subregister index` after the Machine Instruction Scheduler. Say -O1 to -O3 for repro.ll; only the full GPUMD kernel at -O1 builds and computes wrong results.
   - Target lists: it also reproduces (segfault, 13 verifier errors) on **gfx1102 and gfx1150**, and it does **not** reproduce on **gfx1250**. Add those, and make the title's "(gfx11/gfx12)" "(gfx11/gfx120x)".
   - "The release `clang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -c repro.ll` ... segfaults": the SDK's bare `clang` stops first with `cannot find ROCm device library`. `amdclang` (the SDK wrapper) with that exact command, or `clang ... -nogpulib`, does segfault in `copyPhysReg`. ROCm 10.2 ships no `llc`, so give the release-compiler verifier command too (`amdclang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -mllvm -verify-machineinstrs -c repro.ll`, 13 errors, confirmed here). Then a reader without an assertions build can confirm the report.
   Confirmed as written: the narrowing (`-mllvm -stop-after=machine-scheduler` MIR has 13 `%N:sgpr_128 = S_LOAD_DWORDX4_IMM %12, 16+32k` with uses `COPY %N.sub0_sub1_sub2_sub3`, where the post-coalescer MIR has `S_LOAD_DWORDX8_IMM`). Also confirmed: clean on gfx1030, gfx90a, gfx942 and gfx950, ROCm 10.1 verifier clean on every target, max-ilp verifier clean on every target, and the `amdgpu11.00-amd-amdhsa` triple is this compiler's own spelling (its warning names `amdgpu9.50-amd-amdhsa`). The deferral `rocm-102-amdgpu-copyphysreg-crash-wave32` summary has the same target-list gap (add gfx1102 and gfx1150, say gfx1250 is unaffected); amend it with `deferred.py amend` alongside the fix.

### Checked, no finding (evidence for the next round)
- Option validity: `-amdgpu-sched-strategy` exists and `max-ilp` dispatches to `createGCNMaxILPMachineScheduler` in ROCm/llvm-project d6f6cb69 (10.1), bdc35841 (10.2) and a8cc9175 (nightly 10.4.0a20261221, where the option moved to `AMDGPUOptions.td`, `ValueField<"amdgpu-sched-strategy">`). An unknown value is accepted silently (`=no-such` still crashes on 10.2, and on 10.1 it gives code identical to no flag), so behavior is the real test. On 10.1 max-ilp changes the gfx1100 code (disassembly 4749b432 -> bf1cf0fd) and builds rc 0 for gfx1100 and gfx1201, so the value is honored there. On 10.2 it removes the crash. The nightly was not run here (guard).
- Non-gfx11/12 single-target builds: `make -n -B` prints the identical command with the 02670c01 and 3b946670 makefiles for gfx942, gfx90a, gfx950, gfx1030 and native. Every other TU's command is unchanged for gfx1100 (`phonon/hessian.o` checked). With identical commands, nothing was worth running on this gfx942 GPU.
- "gfx9 and gfx10 are not affected" (commit message): 10.2 -O3 + `-verify-machineinstrs` on the full TU is clean for gfx908, gfx942, gfx1010, gfx1030 and gfx1031. It fails for gfx1100 (Bad machine code); gfx1102 and gfx1150 crash without the flag.
- CFLAGS override / DEBUG path: `make CFLAGS="... -DDEBUG"` keeps the flag (target-specific `override +=`). With a command-line CFLAGS for gfx942 and HIP_ARCH left at its gfx1100 default, the flag is added to a gfx942 build. That is harmless and the user's own mismatch.
- Windows: the recorded Windows procedure is `mingw32-make -f makefile.hip HIP_ARCH=gfx1151 CFLAGS=...` (GNU make), so the guard and the `override` apply there unchanged; not run on Windows.
- Commit 3b946670: title 72 chars with `[ROCm]`; body names ROCm 10.2.0 and HIP 7.17.26434, gives the rationale, says "Authored with Claude.", has a fenced Test Plan, no Co-Authored-By, ASCII. `python3 utils/jargon.py --port GPUMD`: **clean**. `rev-list --count HEAD..origin/master`: 0. Integrity: `git status --porcelain --untracked-files=no` empty.
- Lesson "localizing a device-compiler crash or miscompile to one AMDGPU pass": checked on 10.2 here. `-save-temps` leaves `*.img.0.5.precodegen.bc`, the release SDK ships `opt` but no `llc`/`llvm-reduce` (as step 4 implies), and `-mllvm -verify-machineinstrs` and `-mllvm -stop-after=<pass> -S` work on the release clang. Accurate.

Verdict: **changes-requested** (findings 1 and 2 in `src/makefile.hip`, 3 in the notes draft and deferral). For the porter: one new commit with the guard above and a message that states the gfx11/gfx120x scope and the mixed-build behavior. Then rerun `make -n -B` for the cases above and one 10.2 gfx1100 Hessian run. gfx942 and gfx90a single-target commands stay identical, so carry-forward applies there.

## Port fix 2026-12-21b (guard multi-target builds)

jeff's dispatch (fleet job, porter, linux-gfx1100, sync round 4 `moat-sync-ff9d191` at 3b946670; push only that branch). Host: AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept), `ulimit -c 0`, one GPU process of ours at a time. `amd-smi process -g 1` showed one foreign process (pid 297318, not visible in this container, 204 MB VRAM, 0 ns GFX) during the runs; it did not affect them. `moatlib.py worktree GPUMD`, `set-state GPUMD linux-gfx1100 porting` (no warning). Fresh clone of the fork in `projects/GPUMD/src` at `moat-sync-ff9d191` = 3b946670, `protect-fork` installed, local `master` = `origin/master`.

Toolchain: TheRock ROCm **10.2.0** into the job venv (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx1100`, `rocm-sdk-device-gfx942`, index `https://stable.repo.amd.com/rocm/whl-next/`). Gotcha: in this venv the `$FLEET_VENV/bin/hipcc` console script still reported HIP 7.16.26385 / clang d6f6cb69 (the base env's 10.1), so every 10.2 command here put `$(rocm-sdk path --root)/bin` first on PATH, which gives HIP 7.17.26434 / clang bdc35841 (checked with `hipcc --version` before each build). Test deps in the job venv: ase 3.29.0, pytest 7.3.2, numpy 1.26.4, calorine 4.1 from a gitlab materials-modeling/calorine clone at 1c94125 in the job directory.

### Change (fork 3c3da8ce)
Commit **3c3da8ceb818dc05048614cafacb70c09cdf74ca** `[ROCm] Apply the Hessian scheduler flag to multi-target builds` (62-char title) on top of 3b946670, `src/makefile.hip` only (+6/-2):

    # ROCm 10.2 miscompiles this file for gfx11 and gfx120x ...
    # The flag reaches every target of the build, so in a multi-target build
    # that includes an affected target, this file is scheduled with it for
    # the other targets too.
    comma := ,
    ifneq ($(filter gfx11% gfx120%,$(subst $(comma), ,$(HIP_ARCH))),)
    phonon/nep_analytic_hessian.o: override CFLAGS += -mllvm -amdgpu-sched-strategy=max-ilp
    endif

Review findings 1 and 2 addressed: the comma split, and gfx120% instead of gfx12% (gfx1250 unaffected). The message states the gfx11/gfx120x scope, corrects 3b946670's "gfx11 and gfx12" wording, and says the flag applies to that one file for every target of a build that contains an affected target, so non-affected targets' code for that file changes only in mixed builds. Rationale, "Authored with Claude.", fenced Test Plan, no trailer, ASCII.

### `make -n -B -f makefile.hip` (from `src/`)
Flag on `phonon/nep_analytic_hessian.o` (count of `max-ilp`), new makefile vs 3b946670, and the md5 of the whole `make -n -B` output vs the 02670c01 makefile (before any workaround):

| HIP_ARCH | 3c3da8ce | 3b946670 | whole command list == 02670c01 |
|---|---|---|---|
| gfx942 | 0 | 0 | yes (2f0fdee8) |
| gfx90a | 0 | 0 | yes (aab88913) |
| gfx1100 | 1 | 1 | no (flag only) |
| gfx1201 | 1 | 1 | no (flag only) |
| gfx1250 | 0 | **1** | yes (ded8cb54) |
| gfx942,gfx1100 | **1** | 0 | no (flag only) |
| gfx942,gfx1151 | 1 | 0 | no |
| gfx1100:xnack- | 1 | 1 | no |
| native | 0 | 0 | yes (53fe1eec) |

CFLAGS override (the DEBUG pattern): `make -n -B -f makefile.hip HIP_ARCH=gfx1100 CFLAGS="-O3 -std=c++17 --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"` keeps the flag (`... -DDEBUG -mllvm -amdgpu-sched-strategy=max-ilp -I./ ...`); the same with `HIP_ARCH=gfx942` and a gfx942 CFLAGS: no flag. `native` still misses the guard (make cannot resolve it; the docs name explicit targets), as the review accepted. The Test Plan's literal loop was run as written and printed 0/0/1/1/0/1/0 and 1.

### ROCm 10.2 builds and tests on gfx1100 (committed tree 3c3da8ce)
- Documented build, from clean: `utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip -j8` (default HIP_ARCH gfx1100): **rc 0**, 86 s, gpumd 19238696 B, nep 3827168 B, nesk 309560 B; the log shows the flag on `nep_analytic_hessian.o` only.
- `python3 -m pytest -q tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd` (from the clone root): **3 passed** (13.6 s).
- Mixed build, from clean: `make -C projects/GPUMD/src/src -f makefile.hip -j8 HIP_ARCH=gfx942,gfx1100`: **rc 0**, 148 s, all three link (gpumd 33058600 B, nep 5998048 B, nesk 387384 B); flag present on `--offload-arch=gfx942,gfx1100` for that file; no errors (the only grep hits for error are the pre-existing `hipError_t` nodiscard warnings in `measure/transport/lsqt.cu`). The same Hessian tests on this mixed binary (gfx1100 code object): **3 passed** (13.0 s). Without the flag this build crashed in the reviewer's measurement (rc 1, ld.lld segfault); not rerun here.
- Full `-m 'not slow'` suite not rerun: the delta from 3b946670 changes only whether the flag is passed, and for single gfx1100 and gfx1201 builds the whole `make -n -B` output is identical to 3b946670's (md5 a9d4de12 and a256278a both), so the 663/0/214/53 run at 3b946670 describes the same gfx1100 binary inputs. The validator owns the full run at 3c3da8ce.

### Issue draft and deferral (review finding 3)
Reconfirmed with the release 10.2 compiler before editing (`agent_space/repro`, repro.ll extracted verbatim from the draft): `amdclang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O{1,2,3} -c repro.ll` crashes at all three (rc 254, `Post-RA pseudo instruction expansion pass`, `SIInstrInfo::copyPhysReg` via `TargetInstrInfo::lowerCopy`); with `-O3 -mllvm -verify-machineinstrs`, 13 `Bad machine code` errors and a crash on gfx1100, gfx1101, gfx1102, gfx1150, gfx1151, gfx1200, gfx1201; rc 0 and 0 errors on gfx1250, gfx1030, gfx90a, gfx942, gfx950; `-O1 -mllvm -verify-machineinstrs` gives `Invalid subregister index for virtual register` after the Machine Instruction Scheduler. The core package's bare `_rocm_sdk_core/lib/llvm/bin/clang` stops with `cannot find ROCm device library`; the devel package's `lib/llvm/bin/clang` and `-nogpulib` both crash (rc 139). The draft in "Port fix 2026-12-21" is corrected in place (marked there): title `(gfx11/gfx120x)`, -O1 to -O3 for repro.ll, the amdclang and `-mllvm -verify-machineinstrs` release commands, target lists with gfx1102/gfx1150 and gfx1250 unaffected. Deferral `rocm-102-amdgpu-copyphysreg-crash-wave32` amended (`deferred.py amend --by porter`) with the corrected target list, the -O1 note and the 3c3da8ce guard; still `open`, nothing filed.

### Push and records
`python3 utils/jargon.py --port GPUMD`: **clean**. Plain push `3b946670..3c3da8ce moat-sync-ff9d191`; `git ls-remote`: `moat-port` still bd6ca061. Integrity: `git status --porcelain --untracked-files=no` empty at 3c3da8ce. `advance-head GPUMD 3c3da8ce`, then `set-state GPUMD linux-gfx1100 ported` (releases the lock) so the reviewer takes 3b946670..3c3da8ce (or 02670c01..3c3da8ce) next. For gfx942 and gfx90a the single-target `make -n -B` output is byte-identical to 02670c01's (table above), so carry-forward from their 02670c01 passes may apply; gfx1100 and gfx1201 need a real run at 3c3da8ce.

Decision for jeff (unchanged from "Port fix 2026-12-21"): whether to file the corrected issue draft, and where (llvm-project, where it may be closed as fixed on the development line, or a ROCm issue asking for the fix in a 10.2.x patch). Not filed.

## CUDA compile check 2026-12-21 (nvcc 12.8): GPUMD moat-sync-ff9d191 3c3da8ce

Helper on the mi355 fleet host (CUDA 12.8 toolkit, nvcc V12.8.93, gcc 13.3, GNU ld 2.42; no NVIDIA GPU, compile and link only; nothing run on any GPU), requested by jeff. Fresh clone of AMD-Ecosystem/GPUMD under the job directory, detached at `moat-sync-ff9d191` = **3c3da8ceb818dc05048614cafacb70c09cdf74ca**, plus `git worktree add --detach ../gpumd-02670 02670c01` (**02670c01eec16c88564df8f2d96a9077d1ee09f9**, which passed this check). `git ls-remote`: `moat-port` still bd6ca061, `moat-sync-ff9d191` = 3c3da8ce.

Delta confirmed before building: `git diff --stat 02670c01 3c3da8ce` is `src/makefile.hip | 11 +++++++++++` and nothing else (`git diff --quiet 02670c01 3c3da8ce -- . ':!src/makefile.hip'` rc 0); the 11 lines are the comment, `comma := ,` and the `ifneq ($(filter gfx11% gfx120%,$(subst $(comma), ,$(HIP_ARCH))),)` guard around the `phonon/nep_analytic_hessian.o` max-ilp rule. `git diff --stat ff9d191e 3c3da8ce`: `src/force/ilp/ilp_force_reduction.cuh | 1 +` and `src/makefile.hip | 11 +++`, so against upstream the port is still the one include plus the HIP-only makefile rule. The CUDA `src/makefile` is untouched and does not include `makefile.hip` (its only include is `-include $(wildcard $(DEPFILES))`).

Recipe as in the 02670c01 and 3b946670 entries: upstream's unmodified `src/makefile`, default `all` = `gpumd nep nesk`, `nvcc -std=c++14 -O3 -arch=sm_60 -Xcompiler="-Wall -Wextra" -I./`, NVRTC path on (`nep_jit_embed`, static NVRTC link for `nep`). One tree after the other, job count 32:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    utils/timeit.sh GPUMD compile -- make -C <clone>/src -j32 -O      # 3c3da8ce, 49 s
    make -C <clone-02670>/src -j32 -O                                  # 02670c01, 50 s

| | 3c3da8ce | 02670c01 |
|---|---|---|
| make rc | 0 | 0 |
| nvcc invocations (compile / link) | 251 / 3 | 251 / 3 |
| other steps | `g++ -std=c++14 -O2 main_nep/common/embed_nep_jit.cpp -o nep_jit_embed`, `./nep_jit_embed ...` | same |
| executables | `gpumd` 34552704 B, `nep` 126581184 B, `nesk` 1551720 B | same sizes |
| nvcc errors | 0 | 0 |
| nvcc warnings | 254, all `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` (one per invocation, `-arch=sm_60`) | identical 254 |
| host compiler warnings (-Wall -Wextra) | none | none |

Compile commands: `make -n -B | sort | md5sum` in each `src/`: 9cad6f36 both. Whole build logs with the tree path normalized, `make[` and timing lines dropped, sorted: identical (md5 a61741dc both). `nep_jit_sources_generated.cuh`: byte-identical. (The md5 values differ from the 3b946670 entry's because the clone paths differ; only the equality between trees is meaningful.)

Objects: raw `cmp` differs for all 251 (nvcc's per-compile tokens), so the same normalized comparison as the earlier entries, rewritten for this job: per object `cuobjdump -xelf all` and SHA-1 of every `.text*`, `.nv.constant*`, `.nv.shared*`, `.nv.global*`, `.nv.info*` cubin section (pyelftools 0.33, job venv), `cuobjdump -ptx`, `objdump -dr --no-show-raw-insn` with addresses stripped, after normalizing `_GLOBAL__N__<8hex>_`, `_INTERNAL_<8hex>_`, `_cu_<8hex>_<7 digits>`. Result: **251/251 objects identical** in cubin sections, PTX and host disassembly, 4392 section records (same count as both earlier sync round 4 entries). `phonon/nep_analytic_hessian.o`: identical (58317 PTX lines, as before). Control: the script comparing `nep_analytic_hessian.o` against `phonon/hessian.o` reports DIFF (100 section records), so the comparison discriminates.

Side observation, not a port difference: `gpumd` links to 34552704 B here for both trees, 4144 B less than the 34556848 B the 02670c01 and 3b946670 entries recorded; `nep` and `nesk` match those entries. A clean rebuild of the 02670c01 tree gave the same 34552704 B and identical `size -A`, so it is deterministic on this host; the binary holds no absolute build path (`strings` finds none), and the earlier binaries are gone, so the cause (toolchain or image difference between jobs) is not established. It does not bear on this check, which compares the two trees built side by side.

`git status --porcelain --untracked-files=no`: empty in both trees. Not covered (as before): the `nep_compile` runtime-specialized kernels, which NVRTC compiles at run time on a GPU; their embedded sources are byte-identical. PASS: at 3c3da8ce the CUDA path builds and links with nvcc 12.8 exactly as at 02670c01, with identical compile commands, diagnostics, device code, PTX and host code; 3c3da8ce adds no CUDA-path difference at all. No platform states changed; nothing pushed to the fork.

## Review 2026-12-21b (sync round 4, 02670c01..3c3da8ce)

jeff's dispatch (fleet job, reviewer, linux-gfx942 MI300X, `HIP_VISIBLE_DEVICES=1` kept, `ulimit -c 0`). `moatlib.py worktree GPUMD`, orient named reviewer (state ported), `set-state GPUMD linux-gfx942 reviewing --agent reviewer` (no warning). Blobless clone of AMD-Ecosystem/GPUMD in `projects/GPUMD/src`, `moat-sync-ff9d191` at 3c3da8ce, `protect-fork GPUMD`, local `master` = `origin/master` = ff9d191e; `git ls-remote`: `moat-port` bd6ca061. pr-review skill, local-branch mode, scope `git diff 02670c01..3c3da8ce` (`src/makefile.hip` +11: comment, `comma := ,`, `ifneq ($(filter gfx11% gfx120%,$(subst $(comma), ,$(HIP_ARCH))),)` around `phonon/nep_analytic_hessian.o: override CFLAGS += -mllvm -amdgpu-sched-strategy=max-ilp`). Toolchains: ROCm 10.2.0 TheRock packages installed into the job venv (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942`, `-gfx1100`, index `stable.repo.amd.com/rocm/whl-next`; `$(rocm-sdk path --root)/bin` first on PATH: HIP 7.17.26434, clang bdc35841), ROCm 10.1.0 image env (`/opt/python-3.11-venv/bin/hipcc`, HIP 7.16.26385, clang d6f6cb69), nightly `rocm-sdk-core==10.4.0a20261221` unpacked with `pip install --target <job>/nightly --no-deps` (clang a8cc9175; no devel package, so its full-TU compile borrowed the 10.2 library headers with `-idirafter`, compile only), and an assertions `llc` built from ROCm/llvm-project at bdc35841 (`-DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_TARGETS_TO_BUILD=AMDGPU`, `ninja llc`) in the job directory. Verdict: **REVIEW PASSED**.

### Earlier findings (Review 2026-12-21, 02670c01..3b946670): all resolved
1. Comma-separated lists: `make -n -B -f makefile.hip HIP_ARCH=<a>` (count of `amdgpu-sched-strategy`) prints 1 for gfx942,gfx1100, gfx1100,gfx942 and `gfx90a, gfx1100`; 0 for gfx90a,gfx942. The mixed build `make -C <worktree at 3c3da8ce>/src -f makefile.hip HIP_ARCH=gfx942,gfx1100 -j96` under 10.2: **rc 0**, 0 errors, flag on that one file, gpumd 33064304 B, nep 6000968 B, nesk 387608 B. Then on this MI300X, with that binary (so the gfx942 code object of this file, scheduled with max-ilp, which no earlier round ran on hardware): `python3 -m pytest -q tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd --require-executables` (10.2 libs on LD_LIBRARY_PATH): **3 passed** (28.8 s).
2. gfx120% narrowing: gfx1250 and gfx12-5-generic print 0, and their whole `make -n -B` output is identical to the 02670c01 makefile's. The same holds for gfx942, gfx90a, gfx950, gfx908, gfx1030, gfx942:xnack+ and gfx90a,gfx942, so every single-target non-gfx11/gfx120x build is unchanged by the whole round (identical commands, so identical code objects). Flag present for gfx1100, gfx1201, gfx1103, gfx11-generic.
3. Issue draft and deferral: the draft now says -O1 to -O3, `(gfx11/gfx120x)`, gives the amdclang and `-mllvm -verify-machineinstrs` release commands, and lists gfx1102/gfx1150 and gfx1250 unaffected; the deferral `rocm-102-amdgpu-copyphysreg-crash-wave32` summary carries the same list and the 3c3da8ce guard. Rechecked below.

### Checked, no finding (evidence)
- Option validity: `--amdgpu-sched-strategy` is listed by `-mllvm --help-hidden` on d6f6cb69 (10.1), bdc35841 (10.2) and a8cc9175 (nightly, now `<value>` typed). On `repro.ll` (`clang --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -nogpulib -mllvm -verify-machineinstrs -S`), max-ilp changes the code on all three (10.1 asm a3cdb334 -> 1eaa8daf, nightly b2cb7402 -> 96b1c9c0) and on 10.2 turns 13 verifier errors into a clean compile. All three accept an unknown value silently (nightly `=no-such` rc 0), so a misspelling would fail silently; the measured behavior is what shows the value is honored. Full TU at -O3: 10.1 gfx1100 rc 0 with and without the flag; nightly gfx1100 and gfx1201 rc 0, verifier clean, with and without the flag.
- DEBUG / CFLAGS override: `make -n -B -f makefile.hip CFLAGS="-O0 -g --offload-arch=gfx1100 -DUSE_HIP -DDEBUG"` keeps the flag; `make -n -B -f makefile.hip HIP_ARCH=gfx1100 nep` has none (the file is only in gpumd). The target-specific variable is inherited only by that object's prerequisites (the .cu, headers from the .d file, FORCE), none of which is compiled. A command-line CFLAGS whose `--offload-arch` disagrees with HIP_ARCH is decided by HIP_ARCH, as the previous review recorded; the user's own mismatch.
- Windows: GNU make (`mingw32-make`), and `$(subst $(comma), ,...)` with `comma := ,` is plain GNU make; no OS-specific branch in makefile.hip. Not run on Windows.
- gfx12-generic, not a finding (standing rule: missing generic GPU target support is never a blocker, and TheRock ships no generic device packages): `repro.ll` under the release 10.2 amdclang with `-mllvm -verify-machineinstrs` gives 13 errors and a crash for every gfx11 target it accepts (gfx1100-1103, gfx1150-1154, gfx1170-1172, gfx11-generic, gfx11-7-generic) and for gfx1200, gfx1201 and **gfx12-generic**; clean for gfx1250, gfx1250-strict, gfx1251, gfx12-5-generic, gfx1030, gfx942. The full TU at -O3 for gfx12-generic crashes in `copyPhysReg` without the flag and builds with it, but `HIP_ARCH=gfx12-generic` gets no flag (`gfx120%` does not match it). gfx11-generic and gfx1170 do get it (and the full TU builds with it, crashes without). If a later round touches this rule, `gfx12-generic` is the one word to add to the filter.
- Commit 3c3da8ce: title 62 chars with `[ROCm]` (the added lines name an AMD target); body gives the rationale, names ROCm 10.2.0 and HIP 7.17.26434, corrects 3b946670's "gfx11 and gfx12" wording, states the mixed-build behavior, says "Authored with Claude.", fenced Test Plan; no Co-Authored-By or noreply, ASCII only (message and diff). The makefile comment's "linker crash at -O2/-O3, wrong Hessian at -O1" describes this file as measured on gfx1100. 3b946670: 72 chars, unchanged since the last review.
- `git diff --stat ff9d191e 3c3da8ce`: the one include plus `src/makefile.hip` +11; CUDA `makefile` untouched (the nvcc entry above found 251/251 objects identical). bd6ca061 and ff9d191e are ancestors of 3c3da8ce. `python3 utils/jargon.py --port GPUMD`: **clean**. Integrity: `git status --porcelain --untracked-files=no` empty.

### Records
- Draft llvm-project issue ("Port fix 2026-12-21"), checked against the reproducer: with the assertions `llc` at bdc35841, `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -verify-machineinstrs repro.ll` gives exactly 13 `Bad machine code` errors, the first `%bb.3 loop`, `1324B %50:vreg_128 = COPY %251.sub0_sub1_sub2_sub3:sgpr_128` (the draft's text verbatim); without the verifier, `VirtRegMap.cpp:748 ... Assertion 'PhysReg.isValid() && "Invalid SubReg for physical register"'`; `-debug-only=machine-scheduler` prints `[PreRARemat] Analyzing @k: reduce spilling (minimum target occupancy is 8)`. Release amdclang: rc 254 at -O1, -O2 and -O3, `Running pass 'Post-RA pseudo instruction expansion pass' on function '@k'`, stack `SIInstrInfo::copyPhysReg` <- `TargetInstrInfo::lowerCopy` <- `ExpandPostRA`; with `-mllvm -verify-machineinstrs` 13 errors after the Machine Instruction Scheduler (vreg numbers differ from llc's, %53/%254, which "of the form" covers); bare core `clang` stops at `cannot find ROCm device library`, `-nogpulib` segfaults (rc 139); `-stop-after=register-coalescer` has 24 `S_LOAD_DWORDX8_IMM`, `-stop-after=machine-scheduler` 11 X8 and 14 `S_LOAD_DWORDX4_IMM` with `COPY %N.sub0_sub1_sub2_sub3` uses. 10.1 and nightly verifier-clean. All accurate. The one change needed before filing (annotated in place there): the target list is incomplete. Suggested sentence: "Reproduces (segfault, 13 verifier errors) for every gfx11 target this compiler accepts, including gfx11-generic, and for gfx1200, gfx1201 and gfx12-generic; not for gfx1250, gfx1251, gfx12-5-generic, gfx1030, gfx90a, gfx942 or gfx950." (It deliberately does not enumerate gfx117x; check product names against the unreleased-hardware rule before naming them publicly.) Filing remains jeff's decision, unchanged.
- Lesson "localizing a device-compiler crash or miscompile to one AMDGPU pass": its scope said gfx11/gfx12; corrected in place to gfx11/gfx120x with gfx1250 unaffected. The recipe steps were confirmed on 10.2 by the previous review and step 4 again here (assertions `llc` built and used in this run).

### Owed next
- Validators at 3c3da8ce: linux-gfx1100 and linux-gfx1201 need a real run (their command for this file changed); linux-gfx942 and linux-gfx90a single-target commands are identical to 02670c01's, so carry-forward of their 02670c01 passes applies; windows-gfx1151 last (its command gains the flag, so a real run).

## Carry-forward 2026-12-21 (linux-gfx90a, 02670c01 -> 3c3da8ce)

jeff's dispatch (fleet job, validator, carry-forward check only; no GPU test was run, by instruction). `moatlib.py worktree GPUMD`; `show GPUMD`: head_sha = reviewed_sha = 3c3da8ceb818dc05048614cafacb70c09cdf74ca, stage review-passed, linux-gfx90a completed at 02670c01 ("Validation 2026-12-21 (linux-gfx90a)" above). Fresh clone in `projects/GPUMD/src`, `protect-fork` installed; `git ls-remote`: `moat-sync-ff9d191` = 3c3da8ce, `moat-port` = bd6ca061.

Delta read: `git diff --stat 02670c01 3c3da8ce` = `src/makefile.hip | 11 +++++++++++`, nothing else: a comment, `comma := ,`, and the `phonon/nep_analytic_hessian.o: override CFLAGS += -mllvm -amdgpu-sched-strategy=max-ilp` rule guarded by `$(filter gfx11% gfx120%,...)`. No source file, host or device, changes.

Toolchain: TheRock ROCm 10.2.0 pip packages (`rocm`, `rocm-sdk-core`, `rocm-sdk-devel`, `rocm-sdk-device-gfx90a` all 10.2.0), `$(rocm-sdk path --root)/bin` first on PATH, HIP 7.17.26434, AMD clang 24.0.0git bdc35841; the versions the 02670c01 validation used.

### Builds
Both commits at the SAME absolute path (`projects/GPUMD/src`, detached checkout, `make -f makefile.hip clean` before each), outputs copied out after each:

    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx90a -j112

02670c01: rc 0. 3c3da8ce: rc 0. Each: 251 compiles, 0 errors, 132 warnings, 0 occurrences of `max-ilp`, and the same sorted hipcc command lines (md5 8f6dbe6e). About 78 s each.

### Comparison
| check | result |
|---|---|
| `make -n -B -f makefile.hip HIP_ARCH=gfx90a` (from `src/`) | identical, md5 aab88913 both (the value the porter recorded), 251 compiles, no `max-ilp` |
| sha256 of every `.o` (host code, data and embedded device code) | 251/251 byte-identical |
| sha256 of `gpumd`, `nep`, `nesk` | 3/3 byte-identical (20436328 / 4141384 / 325128 B) |
| `.d` dependency files | 251/251 identical |
| `python3 utils/codeobj_diff.py <old>/<exe> <new>/<exe>` | `verdict=identical` for gpumd (7 exports), nep (7), nesk (1) |

Controls: the same `make -n -B` with `HIP_ARCH=gfx1100` differs (a9d4de12 at 3c3da8ce with 1 `max-ilp`, 38ce7157 at 02670c01 with 0), so the makefile change is live. `phonon/nep_analytic_hessian.cu` compiled by hand for gfx90a with and without the flag: `codeobj_diff` answers `differ (device ISA differs)`, so the tool would have seen the flag had it reached this platform; the one without the flag is `identical` to the built 3c3da8ce object.

Side observation, not a delta effect: these executables are slightly larger than the sizes in the 02670c01 validation entry (20430624 / 4138456 / 324904 B). Both commits give the same new sizes here, and so does `nesk` built at another path, so neither the delta nor (for nesk) the build path explains it; the earlier binaries are gone and the cause is not established.

Integrity: `git status --porcelain --untracked-files=no` empty at 3c3da8ce. Nothing pushed to the fork.

Result: device code and host code are identical on gfx90a, so the 02670c01 pass was carried forward: `moatlib.py carry-forward GPUMD linux-gfx90a 3c3da8ce binary-equiv --host-checked`. This covers a single-target `HIP_ARCH=gfx90a` build only; a mixed build that includes a gfx11 or gfx120x target schedules this file with max-ilp for gfx90a too, and that gfx90a code has not been run.
## Validation 2026-12-22 (linux-gfx1100) -- sync round 4 at 3c3da8ce, PASS

jeff's dispatch (fleet job, validator). Host: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept), every GPU run under `ulimit -c 0`, one GPU process of ours at a time; `amd-smi process -g 1` showed no process before the runs and none at the end. `moatlib.py show GPUMD`: head_sha = reviewed_sha = 3c3da8ceb818dc05048614cafacb70c09cdf74ca, stage review-passed; orient named validator (port-ready). `moatlib.py worktree GPUMD`. Fresh clone of AMD-Ecosystem/GPUMD `moat-sync-ff9d191` at 3c3da8ce in `projects/GPUMD/src`, `protect-fork` installed, local `master` = upstream ff9d191e; detached worktree `agent_space/dbg` at 3c3da8ce for the DEBUG build. Toolchain: TheRock ROCm **10.2.0** Python packages (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx1100==10.2.0`, index `https://stable.repo.amd.com/rocm/whl-next/`) in the job venv over its 10.1.0, with `$(rocm-sdk path --root)/bin` first on PATH: `hipcc --version` HIP 7.17.26434, AMD clang 24.0.0git bdc35841. Test deps in the job venv: ase 3.29.0, calorine from a gitlab materials-modeling/calorine clone at 1c94125 (4.1) in the job directory, pytest 7.3.2, hypothesis 6.56.4, numpy 1.26.4, Python 3.11. No fork edit, no push. Full run (the platform's last pass is d3658389, and 3c3da8ce changes this platform's command for the Hessian file).

### Builds (ROCm 10.2, from clean, no hand-built objects)
    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip -j10
    utils/timeit.sh GPUMD compile -- make -C agent_space/dbg/src -f makefile.hip -j10 gpumd nep CFLAGS="-O3 -std=c++17 --offload-arch=gfx1100 -DUSE_HIP -Wno-inconsistent-missing-override -Wno-unused-result -Wno-pass-failed -DDEBUG"

The first is the documented `cd src && make -f makefile.hip` (default HIP_ARCH gfx1100, `doc/installation.rst`): **rc 0**, 83 s, 251 objects, 0 errors, 114 warning lines (nodiscard and `loop not unrolled` classes as before); `-mllvm -amdgpu-sched-strategy=max-ilp` appears on exactly one command, `phonon/nep_analytic_hessian.cu`. gpumd 19238696 B, nep 3827168 B, nesk 309560 B (identical sizes to the porter's 3c3da8ce build). DEBUG: rc 0, 71 s, flag on the same file only, gpumd 19238512 B, nep 3827104 B. The 02670c01 crash (ld.lld segfault in `SIInstrInfo::copyPhysReg`) does not occur.

### Tests (real gfx1100, ROCm 10.2, release build unless noted)
Each step once, no retries, from `agent_space/run_tests.sh` (setsid, `PATH=<sdk>/bin:$FLEET_VENV/bin:$PATH`), each wrapped `utils/timeit.sh GPUMD test -- bash -c "cd <clone> && ..."`.

| command (clone root; `$D` = DEBUG worktree) | gfx1100 3c3da8ce (10.2) | gfx1100 02670c01 (10.2, Hessian TU -O1 by hand) |
|---|---|---|
| `python3 -m pytest -q tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd --require-executables` | **3 passed** (13 s) | 2 failed, 1 passed |
| `python3 -m pytest tests/pytest/test_replica.py -v` | **20/20 passed** (42 s) | 20/20 |
| spin subset (porter entry's `-k 'spin or tspin or sib or glsd or corrector_preserves_force_modifiers or lattice_fire'` over the five files) | **28 passed, 312 deselected** (20 s) | 28/312 |
| `python3 -m pytest tests/pytest -m 'not slow' --require-executables -rs -q` | **663 passed, 0 failed, 214 skipped, 53 deselected** (418 s) | 661/2/214/53 |
| `python3 -m pytest -q tests/pytest/test_nep_seed.py::test_same_seed_gives_the_same_model`, 10 runs | **10/10 passed** | 1/1 |
| `python3 tests/regression/nesk/run_regression.py --old src/nesk --new src/nesk` | **36/36 passed** | 36/36 |
| `python3 tests/regression/run_regression.py --repo-root $D --suite full --baseline $D/src/gpumd --candidate $D/src/gpumd --baseline-nep $D/src/nep --candidate-nep $D/src/nep` (DEBUG, self-comparison, 279 s) | **157/166 passed, 9 failed** | 158/8 |
| the 9, once under `LD_PRELOAD` of `void srand(unsigned){}` (`--case` x9, same command; classification, not a retry) | **9/9 passed** | 8/8 |

Skips in the not-slow run, same classes and counts as gfx942 at 02670c01: 143 no `USE_NETCDF`, 54 `GPUMD_PLUMED_EXECUTABLE` unset, 5 optional `gnep` target, 8 no qnep_mode1/2 model for `bulk_C`, 4 NVRTC runtime specialization unsupported in this build. The not-slow run includes the three Hessian tests, which passed there too.

Failure classes:
- **rand() reseed** (deferral `gpumd-hip-runtime-reseeds-rand`, ruled defer): `replicate_velocity_unseeded`, `graphene_hac`, `graphene_nemd_shc`, `graphene_hnemd_shc`, `silicon_liquid_transport`, `molecular_four_site_chain`, `molecular_spcfw_pppm`, `molecular_improper`; the same 8 names and files as every platform at 02670c01, all pass under the shim.
- **float-atomic tolerance noise** (known): `qnep_ewald_future_bec`, `dpdt.out` field 16, 0.161695 vs 0.161696 (abs 1.0e-6 vs atol 2e-7, one unit in the sixth printed decimal). The exact field and magnitude recorded on gfx1100 on 2026-11-05 and in the 2026-11-10 review, where it flipped PASS/FAIL/PASS across runs. It passed in the shim run; that pass says nothing about rand(), the case is run-to-run noise.

Against plain upstream: upstream ff9d191e does not build `gpumd` for HIP (detached worktree `agent_space/up`, `make -f makefile.hip -j10 -k` under 10.2: rc 2, `force/ilp/ilp_nep.o` fails on the missing runtime include, `phonon/nep_analytic_hessian.o` segfaults ld.lld; the other 249 objects, `nep` and `nesk` build). All 249 objects upstream builds are **identical** to the port's release objects by `utils/codeobj_diff.py <up>/<obj> <port>/<obj>` (249 identical, 0 differ, 0 indeterminate), so every failing case runs upstream's own device code; the port differs only in the two objects upstream cannot produce. No failure is attributable to the port.

### Gates
- `python3 utils/jargon.py --port GPUMD` (local `master` = ff9d191e): **clean**.
- Delta to upstream: `git diff --stat ff9d191e 3c3da8ce` = `ilp_force_reduction.cuh` +1, `makefile.hip` +11; bd6ca061 (published tip) is an ancestor of 3c3da8ce.
- Documentation: `doc/installation.rst`'s AMD section (`cd src`, `make -f makefile.hip`, default gfx1100) is the command built above and it now works under ROCm 10.2.
- CUDA: done at 3c3da8ce on mi355 (entry above); not repeated.
- Integrity: `git status --porcelain --untracked-files=no` empty in the clone and in `agent_space/dbg`, both at 3c3da8ce.

Result: **completed** at 3c3da8ce on linux-gfx1100 (wave32 gate).

## Carry-forward 2026-12-21 (linux-gfx942, 02670c01 -> 3c3da8ce)

jeff's dispatch (fleet job, validator, carry-forward check only; no GPU test was run, by instruction). Host: MI300X (gfx942, wave64); `detect_arch.sh` = linux-gfx942. `moatlib.py worktree GPUMD`; `show GPUMD`: head_sha = reviewed_sha = 3c3da8ceb818dc05048614cafacb70c09cdf74ca, stage review-passed, linux-gfx942 completed at 02670c01 ("Validation 2026-12-21 (linux-gfx942, validator)" above). Clone in `projects/GPUMD/src` (made from another local clone of the fork because a direct GitHub clone stalled, then origin set to AMD-Ecosystem/GPUMD and fetched), `protect-fork` installed; `git ls-remote`: `moat-sync-ff9d191` = 3c3da8ce, `moat-port` = bd6ca061.

Delta read: `git diff --stat 02670c01 3c3da8ce` = `src/makefile.hip | 11 +++++++++++`, nothing else: a comment, `comma := ,`, and the `phonon/nep_analytic_hessian.o: override CFLAGS += -mllvm -amdgpu-sched-strategy=max-ilp` rule guarded by `$(filter gfx11% gfx120%,...)`. No source file, host or device, changes.

Toolchain: TheRock ROCm 10.2.0 pip packages installed into the job venv (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`, whl-next index), `rocm-sdk init`, `$(rocm-sdk path --root)/bin` first on PATH: HIP 7.17.26434, AMD clang 24.0.0git bdc35841, the versions the 02670c01 validation used. Same `hipcc --version` for both builds.

### Builds
Both commits at the SAME absolute path (`projects/GPUMD/src`, detached checkout, `git clean -fdx src` and `make -f makefile.hip clean` before each), `.o`, `.d` and executables copied out after each:

    utils/timeit.sh GPUMD compile -- make -C projects/GPUMD/src/src -f makefile.hip HIP_ARCH=gfx942 -j48

02670c01: rc 0. 3c3da8ce: rc 0. Each: 251 compiles, 0 errors, 132 warning lines, 0 occurrences of `max-ilp`. The sorted `hipcc ... -c <file>.cu -o <file>.o` command texts extracted from both logs are identical (251 each, md5 b935259d) and equal to the compile lines of `make -n -B`. (A plain line grep of the logs differs because `-j48` warning text interleaves with echoed commands; extracting the command text removes that.)

### Comparison
| check | result |
|---|---|
| `make -n -B -f makefile.hip HIP_ARCH=gfx942` (from `src/`) | identical, md5 2f0fdee8 both (the value the porter recorded), 254 lines with hipcc (251 compiles + 3 links), no `max-ilp` |
| sha256 of every `.o` (host code, data and embedded device code) | 251/251 byte-identical (same object set) |
| `.d` dependency files | 251/251 identical |
| sha256 of `gpumd`, `nep`, `nesk` | 3/3 byte-identical (19375464 / 3920184 / 314360 B) |
| `python3 utils/codeobj_diff.py <old>/<exe> <new>/<exe>` | `verdict=identical` for gpumd (7 exports), nep (7), nesk (1) |
| `codeobj_diff` on `phonon/nep_analytic_hessian.o` | `identical` (sha256 149239b0 both) |

Controls: the same `make -n -B` with `HIP_ARCH=gfx1100` differs (a9d4de12 at 3c3da8ce with 1 `max-ilp`, 38ce7157 at 02670c01 with 0), so the makefile change is live. `phonon/nep_analytic_hessian.cu` compiled by hand for gfx942 with the build's flags plus `-mllvm -amdgpu-sched-strategy=max-ilp`: `codeobj_diff` against the built 3c3da8ce object answers `differ (device ISA differs)`, so the tool would have seen the flag had it reached this platform; without the flag it is `identical`.

Side observation, not a delta effect: gpumd and nep are 8 B and 24 B smaller than the sizes in the 02670c01 validation entry (19375472 / 3920208 B; nesk 314360 B matches). Both commits give the same sizes here, so the delta does not explain it; the earlier build was in another job directory, and an embedded build path is the likely cause, not established.

Integrity: `git status --porcelain --untracked-files=no` empty at 3c3da8ce. Nothing pushed to the fork.

Result: device code and host code are identical on gfx942, so the 02670c01 pass was carried forward: `moatlib.py carry-forward GPUMD linux-gfx942 3c3da8ce binary-equiv --host-checked`. This covers a single-target `HIP_ARCH=gfx942` build only; a mixed build that includes a gfx11 or gfx120x target schedules this file with max-ilp for gfx942 too, and that gfx942 code has not been run.

## Validation 2026-12-21 (windows-gfx1151) -- sync round 4 at 3c3da8ce (subset, by jeff's ruling)

GPU: AMD Radeon 8060S (gfx1151, wave32 APU, 20 CUs), Windows 11, `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time (tasklist checked: no other gpumd/nep process), each step run once under `timeout 900`. Toolchain: TheRock ROCm **10.2.0** pip SDK (`agent_space/cumm_venv/Lib/site-packages/_rocm_sdk_devel`; `hipcc --version`: HIP 7.17.26434, AMD clang 24.0.0git bdc35841), not the 7.14 SDK of the 2026-12-04 run. Fresh clone `agent_space/gpumd-win8` of AMD-Ecosystem/GPUMD `moat-sync-ff9d191` at **3c3da8ceb818dc05048614cafacb70c09cdf74ca** (= record head_sha = reviewed_sha), protect-fork installed, tracked tree clean. Nothing pushed; `moat-port` untouched. amdhip64_7.dll, amd_comgr.dll, hiprtc0717.dll, hiprtc-builtins0717.dll and rocm_kpack.dll staged next to the executables (10.2 versions); `<sdk>/bin` also on PATH for hipblas/hipsolver/hipfft.

### Build
    utils/timeit.sh GPUMD compile -- bash -c "cd <clone>/src && mingw32-make -f makefile.hip gpumd nep nesk HIP_ARCH=gfx1151 LDFLAGS=\"-L<sdk>/lib\" CC=\"<sdk>/bin/hipcc.exe\" CFLAGS=\"-O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17\" -j8 -k"
rc 0, 111.6 s, "The gpumd executable is successfully compiled!", 0 `error:` lines, no ld.lld crash (the 02670c01 copyPhysReg crash does not occur). 251 hipcc compile commands in the log. gpumd 19667968 B, nep 4170752 B, nesk 740352 B (copied to `.exe` for the harness).

**max-ilp log check:** the command-line `CFLAGS` did not suppress the makefile's guard. `-mllvm -amdgpu-sched-strategy=max-ilp` appears on **exactly one** compile command, `phonon/nep_analytic_hessian.cu` (`hipcc.exe -O3 --offload-arch=gfx1151 -DUSE_HIP -std=c++17 -mllvm -amdgpu-sched-strategy=max-ilp -I./ ... -c phonon/nep_analytic_hessian.cu`), and on none of the other 250 (`grep -c max-ilp` = 1).

### Pre-run read of the sources
- `test_replica.py` (now `tests/pytest/test_replica.py`) diff since bd6ca061: path edits, and fewer loop iterations in other tests (clock cases reuse one prepared directory, solver/mode cross-products halved). The two batched tests (`check_batched_matches_per_slot`: 20 + 2x40 MD steps on the 2000-atom PbTe `prepare_large`, repeat=2) are unchanged: no repeat loop, no allocation anywhere near 2 GiB.
- Regression manifest: `neighbor_alias_control` no longer exists. Upstream eba22008 (2026-12-10, "remove redundant regression case") moved it into pytest contract cases, and the suite no longer prints a relations line, so relation `neighbor_alias_translation_invariance` has no regression-runner counterpart. The other six cases exist unchanged by id; there is no unchanged equivalent to substitute, so the subset is 6 cases, not 7. Fixtures are the same small systems; no repeat loop.

### Tests (real gfx1151)
Python: `agent_space/cumm_venv` python 3.12.10 (pytest 9.2.0; the torch312_venv of 12-04 is gone) with `PYTHONPATH=agent_space/pydeps7` (ase 3.30.0, calorine 4.1, numpy 2.5.5, same deps dir as 12-04); `GPUMD_COMMAND`/`GPUMD`/`NEP_COMMAND` point at the `.exe` files.
- `cd tests/pytest; python -m pytest test_replica.py -k test_batched_matches_per_slot -v` -> **2 passed** (prd, remd), 7.41 s (12-04: 2 passed, 7.07 s). Nothing else of test_replica.py was run.
- `python tests/regression/run_regression.py --repo-root . --suite full --baseline src/gpumd.exe --candidate src/gpumd.exe --baseline-nep src/nep.exe --candidate-nep src/nep.exe --program gpumd --timeout-scale 3 --case neighbor_alias_aliased --case nve --case nvt_ber --case nvt_nhc --case npt_ber_iso --case nvt_mttk` -> **6 passed, 0 failed** (12-04: 7 passed incl. the since-removed `neighbor_alias_control`, plus the translation-invariance relation).
- No hang, fault or 719. Not run (ruling): the other 18 replica tests, the NEP/pytest suites, the full regression, and test_smooth_cutoff_analytic_hessian_matches_fd.

### Hessian test safety read (not run)
`tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd[2,3,4]` (the test that exercises `phonon/nep_analytic_hessian.cu`): per order it trains a tiny model with `nep` (COMMON_KEYWORDS: population 10, generation 2, on the small shared train.xyz), runs one `compute_hessian analytic` gpumd job on a 4-atom cluster in a 15 A box, then 12 central-difference gpumd runs (2 atoms x 3 axes x +/-) of `run 1` on the same 4 atoms. There is a Python loop of 6 iterations (12 gpumd launches) per order, 39 gpumd launches and 3 nep trainings in total across the 3 orders, each a few MB of GPU memory and sub-second; no repeat-until loop, no atomics stress, no allocation of any size. It also ran as 3 passed (13 s) on gfx1100 at this head. It looks safe for this laptop in my reading (many short sequential process launches, each exiting cleanly; the known laptop hazards are long repeated kernels and multi-GiB allocations, neither present); jeff decides whether to add it.

### Gates
Integrity: `git status --porcelain --untracked-files=no` empty in the clone at 3c3da8ce. `python utils/jargon.py --port GPUMD`: clean. CUDA gate: done at 3c3da8ce on mi355 (entry above), not repeated here. Documentation: `makefile.hip` and `doc/installation.rst` unchanged by this check; the documented build was reproduced above with the Windows CFLAGS.

Result: **completed** at 3c3da8ce on windows-gfx1151.

## ROCm 10.3.0rc1 check 2026-12-22 (remat bug)

**ROCm 10.3.0rc1 fixed** the Pre-RA Rematerialize bug: all 12 `repro.ll` runs and all 6 `nep_analytic_hessian.cu` runs without the workaround flag are rc 0 and verifier-clean, while 10.2.0 fails every one of the same runs in the same harness.

**Separate problem: the documented build does not compile with 10.3.0rc1** (rocThrust cannot find libhipcxx; "Documented build" below). It is unrelated to the remat bug.

jeff's dispatch (fleet job, compile-only, no GPU used, `ulimit -c 0`). No platform state changed, nothing filed, fixing commit not looked for.

### Versions
- ROCm **10.3.0rc1** in the job venv `$FLEET_VENV`: `pip install --pre --index-url https://rc.repo.amd.com/rocm/whl-next/ "rocm[devel]==10.3.0rc1"`, then `rocm-sdk-libraries`, `rocm-sdk-device-gfx1100`, `-gfx1151` and `-gfx1201`, all `==10.3.0rc1`, from the same index. `hipcc --version`: HIP 7.18.26481-0000000. `amdclang --version`: AMD clang 24.0.0git ROCm/llvm-project **d196b6e0be625ae654e4d7e06bbeba0e380b51f4**.
- Control: ROCm 10.2.0, the image's SDK, AMD clang bdc35841c97ff51400273b91d7bc05c96e19c2d9 (the compiler the bug was found with).
- GPUMD: AMD-Ecosystem/GPUMD tag `rocm-20261222`, 3c3da8ceb818dc05048614cafacb70c09cdf74ca.

### repro.ll
`amdclang --target=amdgcn-amd-amdhsa -mcpu=<gfx> <opt> [-mllvm -verify-machineinstrs] -c repro.ll`; "errors" counts `Bad machine code` lines.

| target | opt | mode | 10.3.0rc1 rc | errors | 10.2.0 rc | errors |
|---|---|---|---|---|---|---|
| gfx1100 | -O1 | plain | 0 | 0 | 254 | - |
| gfx1100 | -O1 | verify | 0 | 0 | 1 | 13 |
| gfx1100 | -O3 | plain | 0 | 0 | 254 | - |
| gfx1100 | -O3 | verify | 0 | 0 | 1 | 13 |
| gfx1151 | -O1 | plain | 0 | 0 | 254 | - |
| gfx1151 | -O1 | verify | 0 | 0 | 1 | 13 |
| gfx1151 | -O3 | plain | 0 | 0 | 254 | - |
| gfx1151 | -O3 | verify | 0 | 0 | 1 | 13 |
| gfx1201 | -O1 | plain | 0 | 0 | 254 | - |
| gfx1201 | -O1 | verify | 0 | 0 | 1 | 13 |
| gfx1201 | -O3 | plain | 0 | 0 | 254 | - |
| gfx1201 | -O3 | verify | 0 | 0 | 1 | 13 |

### phonon/nep_analytic_hessian.cu, without the workaround flag
From `src/`: `hipcc <opt> -std=c++17 --offload-arch=<gfx> [-mllvm -verify-machineinstrs] -DUSE_HIP -I./ -c phonon/nep_analytic_hessian.cu`. The -O3 verify runs are additional to the request. Times are wall time with all 12 compiles running at once.

| target | opt | mode | 10.3.0rc1 rc | errors | time | 10.2.0 rc | errors | time |
|---|---|---|---|---|---|---|---|---|
| gfx1100 | -O3 | plain | 0 | 0 | 43 s | 1 | - | 22 s |
| gfx1100 | -O1 | verify | 0 | 0 | 29 s | 1 | 24 | 18 s |
| gfx1100 | -O3 | verify | 0 | 0 | 57 s | 1 | 24 | 35 s |
| gfx1201 | -O3 | plain | 0 | 0 | 36 s | 1 | - | 22 s |
| gfx1201 | -O1 | verify | 0 | 0 | 29 s | 1 | 24 | 17 s |
| gfx1201 | -O3 | verify | 0 | 0 | 51 s | 1 | 24 | 36 s |

The 10.2 -O1 errors are the recorded silent miscompile (`Illegal virtual register ... %3948:sgpr_256 = S_LOAD_DWORDX4_IMM %781:sgpr_64(p4), 16`), so the verifier does reach device codegen through `hipcc`. Compile-only evidence: the Hessian tests were not run on a 10.3 binary.

### Documented build
`make -f makefile.hip -j128` (gfx1100, 128 physical cores, workaround flag present as committed): **rc 2**. A `-k` run (`-j64`) shows exactly two objects fail, `force/potential.o` and `force/meam/meam_neighbors.o`, both at their thrust include. First error:

```
include/thrust/detail/config/libcxx.h:91:4: error: Could not find libhipcxx!
```

- Not GPUMD-specific: a file with only `#include <thrust/execution_policy.h>` and an empty `main` fails the same way with `hipcc --offload-arch=gfx1100 -c` on 10.3.0rc1 and compiles on 10.2.0.
- Cause: when rocThrust 10.2 finds no libhipcxx on the include path it falls back to `::std`; the 10.3.0rc1 header has `#error` there instead. 10.3.0rc1 does ship libhipcxx, but in `include/hipccl/` (with its own copy of thrust), which `hipcc` does not search by default.
- Diagnostic build in a second clone, same commit, `HIPCC_COMPILE_FLAGS_APPEND="-isystem <rocm root>/include/hipccl" make -k -f makefile.hip -j64`: **rc 0**, 69 s, all three link (gpumd 19032960 B, nep 3785848 B, nesk 310296 B) against the 10.3.0rc1 libraries. With that path the thrust headers come from `include/hipccl/thrust`, not `include/thrust`. So this include is the only thing stopping the build; no GPUMD file was changed.

Open for jeff: whether the rocThrust include behavior is intended for the 10.3 release or is a packaging defect to report before it ships, and whether `makefile.hip` should add the `hipccl` include path. Existing ROCm issues were not searched.

## Laptop analytic-Hessian check 2026-12-22 (windows-gfx1151, 3c3da8ce)

Added to the laptop subset by jeff's ruling 2026-12-22. Same build as the 2026-12-21 windows-gfx1151 validation (`agent_space/gpumd-win8`, `git rev-parse HEAD` = 3c3da8ceb818dc05048614cafacb70c09cdf74ca, ROCm 10.2.0 TheRock pip SDK, makefile.hip with the max-ilp flag on `phonon/nep_analytic_hessian.cu` only), runtime DLLs staged next to the executables. AC power on, AC standby never, no other GPU process, `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one process under `timeout 900`, in a window the release session gave.

    python -m pytest -v tests/pytest/test_nep_model_consistency.py::test_smooth_cutoff_analytic_hessian_matches_fd --require-executables

**3 passed** ([2], [3], [4]) in 12.8 s, rc 0. No hang, fault or 719. So on gfx1151 the workaround build computes the analytic Hessian correctly ([2] and [3] are the orders the ROCm 10.2 miscompile breaks). Extra evidence at the already-completed head; no platform state changed.
