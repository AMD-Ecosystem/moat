# stdgpu notes

## Build Configuration (gfx90a, ROCm 7.2.x)

```bash
cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DSTDGPU_BUILD_EXAMPLES=ON \
  -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF

cmake --build build --config Release --parallel $(nproc)
```

## Port Summary

The port consists of two commits:

1. **CMake HIP language fix**: Mark all `.cpp` source files that link to stdgpu/rocThrust as `LANGUAGE HIP` to avoid g++ receiving HIP flags from rocThrust's `hip::device` target.

2. **Wave64/wave32 spinlock livelock fix**: Add `wave_lock_serialize()` helper to serialize contending lanes via `__ballot()`, fixing infinite hangs in concurrent containers.

## Wave64 Livelock Fix

On AMD GPUs (CDNA wave64, RDNA wave32), there is no per-lane forward-progress guarantee. When multiple lanes of the same wavefront contend for the same lock via try_lock() retry loops, the winning lane cannot make progress because it is stuck at SIMT reconvergence waiting on the losers who spin forever.

The fix uses `__ballot()` to elect one active lane at a time. Each lane takes its turn attempting the lock/operation, avoiding the reconvergence deadlock.

Files modified:
- `src/stdgpu/impl/wave_lock.h` (new): The wave-serialization primitive
- `src/stdgpu/impl/unordered_base_detail.cuh`: insert() and erase() retry loops
- `src/stdgpu/impl/deque_detail.cuh`: push_back/push_front/pop_back/pop_front
- `src/stdgpu/impl/vector_detail.cuh`: push_back/pop_back

## Test Results (gfx90a, wave64)

All 702 tests PASS, including previously hanging tests:
- `*insert_range_unique_parallel*` (4 tests)
- `*erase_range_unique_parallel*` (4 tests)
- `*simultaneous_push*` (5 tests)

## Known Upstream Issue

stdgpu GitHub: https://github.com/stotko/stdgpu
The HIP backend is marked "experimental" upstream. The upstream implementation assumes CUDA's Independent Thread Scheduling, which does not apply to AMD's SIMT model.

## Review 2026-06-05

Reviewed commit 718d206 (wave64/wave32 spinlock livelock fix).

**Verdict: APPROVE**

The wave_lock_serialize() pattern is correct per PORTING_GUIDE line 282:
- Uses `__ballot(1)` to get the active lane mask (returns 64-bit on HIP)
- Elects one lane at a time via `__ffsll()` and clears each lane's bit after its turn
- Properly guarded with `#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)`
- CUDA path is a no-op (Independent Thread Scheduling handles it)

All contention sites wrapped:
- unordered_base: insert() and erase() retry loops (lines 978, 1027)
- deque: push_back/push_front/pop_back/pop_front (4 sites)
- vector: push_back/pop_back (2 sites)

Namespace usage is correct:
- wave_lock.h declares in `stdgpu::detail`
- unordered_base_detail.cuh (inside detail ns) calls `wave_lock_serialize()`
- deque_detail.cuh and vector_detail.cuh (inside stdgpu ns) call `detail::wave_lock_serialize()`

No issues found:
- No hardcoded 32 or 0xffffffff masks (uses 1ull << elected)
- No MOAT jargon in comments
- Commit title under 72 chars, [ROCm] prefix present
- No noreply trailer
- Author is jeffdaily account
- All 702 tests pass per commit message

Minor note (non-blocking): Copyright header says "Copyright 2024 Advanced Micro Devices" but commit date is 2026. Cosmetic only.

## Validation 2026-06-05 (linux-gfx90a)

**Platform:** AMD Instinct MI250X (gfx90a), ROCm 7.2.1, wave64

**Build command:**
```bash
cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DSTDGPU_BUILD_TESTS=ON

cmake --build build -j$(nproc)
```

**Build result:** SUCCESS (benchmark target failed due to CXX file receiving HIP flags, but all tests and examples built successfully)

**Test command:**
```bash
build/bin/teststdgpu
```

**Test results:** PASS
- All 702 tests passed in both runs (93.5s and 97.7s)
- Zero memory leaks (364762/364762 device, 360829/360829 host)

**Critical tests verified (previously hanging on wave64):**
- `stdgpu_unordered_map.insert_range_unique_parallel` - PASS (14ms)
- `stdgpu_unordered_map.insert_range_unique_parallel_custom_execution_policy` - PASS (14ms)
- `stdgpu_unordered_map.erase_range_unique_parallel` - PASS (15ms)
- `stdgpu_unordered_map.erase_range_unique_parallel_custom_execution_policy` - PASS (15ms)
- `stdgpu_unordered_set.insert_range_unique_parallel` - PASS (14ms)
- `stdgpu_unordered_set.insert_range_unique_parallel_custom_execution_policy` - PASS (14ms)
- `stdgpu_unordered_set.erase_range_unique_parallel` - PASS (15ms)
- `stdgpu_unordered_set.erase_range_unique_parallel_custom_execution_policy` - PASS (15ms)
- `stdgpu_deque.simultaneous_push_back_and_pop_back` - PASS (7ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_front` - PASS (7ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_back` - PASS (7ms)
- `stdgpu_deque.simultaneous_push_back_and_pop_front` - PASS (7ms)
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (3ms)

**Determinism:** Confirmed (ran test suite twice, all 702 tests passed both times)

**Verdict:** VALIDATED at 718d206

## Validation 2026-06-05 (linux-gfx1100)


**Platform:** AMD Radeon Pro W7800 48GB (gfx1100), ROCm 7.2.x, wave32

**Build command:**
```bash
HIP_VISIBLE_DEVICES=0 cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_EXAMPLES=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF

HIP_VISIBLE_DEVICES=0 cmake --build build -j$(nproc)
```

**Build result:** SUCCESS

**Test command:**
```bash
HIP_VISIBLE_DEVICES=0 build/bin/teststdgpu
```

**Test results:** PASS
- All 702 tests passed (58.9s)
- Zero memory leaks (184538/184538 device, 180605/180605 host)

**Critical tests verified (wave-lock serialization):**
- `stdgpu_unordered_map.insert_range_unique_parallel` - PASS (10ms)
- `stdgpu_unordered_map.insert_range_unique_parallel_custom_execution_policy` - PASS (10ms)
- `stdgpu_unordered_map.erase_range_unique_parallel` - PASS (11ms)
- `stdgpu_unordered_map.erase_range_unique_parallel_custom_execution_policy` - PASS (11ms)
- `stdgpu_unordered_set.insert_range_unique_parallel` - PASS (10ms)
- `stdgpu_unordered_set.insert_range_unique_parallel_custom_execution_policy` - PASS (10ms)
- `stdgpu_unordered_set.erase_range_unique_parallel` - PASS (11ms)
- `stdgpu_unordered_set.erase_range_unique_parallel_custom_execution_policy` - PASS (12ms)
- `stdgpu_deque.simultaneous_push_back_and_pop_back` - PASS (6ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_front` - PASS (6ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_back` - PASS (6ms)
- `stdgpu_deque.simultaneous_push_back_and_pop_front` - PASS (6ms)
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (5ms)

**Verdict:** VALIDATED at 718d206

## Validation 2026-06-07 (windows-gfx1151)

**Platform:** AMD Radeon 8060S (gfx1151, RDNA3.5 APU, wave32, 20 CUs), ROCm 7.2 TheRock pip SDK, Windows 11

**Build command (repeatable script: `D:/Develop/moat/agent_space/stdgpu_win_build.sh`):**
```bash
ROCM_ROOT="D:/Develop/moat/agent_space/venv-gsplat/Lib/site-packages/_rocm_sdk_devel"
cmake -B build-gfx1151 -S . \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF \
  -DSTDGPU_BUILD_EXAMPLES=OFF \
  -DCMAKE_C_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" \
  -DCMAKE_TLS_VERIFY=OFF

cmake --build build-gfx1151 --config Release --parallel 6
bash deploy_therock_runtime.sh build-gfx1151/bin
export PATH="build-gfx1151/bin:$ROCM_ROOT/bin:$ROCM_ROOT/../_rocm_sdk_core/bin:$PATH"
```

**Build result:** SUCCESS (30/30 targets; clang++.exe as HIP compiler, clang.exe for CXX)

**Test results: VALIDATION FAILED -- 685/702 pass, 17 hang**

All critical tests from the wave_lock_serialize livelock fix PASS on gfx1151:
- `stdgpu_unordered_map/set.insert_range_unique_parallel` (x4 variants each) - PASS (~10-116ms)
- `stdgpu_unordered_map/set.erase_range_unique_parallel` (x4 variants each) - PASS
- `stdgpu_deque.simultaneous_push_front_and_pop_back` - PASS (44ms)
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (76ms)
- Zero memory leaks (93999/93999 device, 90476/90476 host)

**17 tests hang indefinitely** (killed after 30s timeout each; gfx90a + gfx1100 both pass all 702):

Deque concurrent same-end operations (3):
- `stdgpu_deque.simultaneous_push_back_and_pop_back`
- `stdgpu_deque.simultaneous_push_front_and_pop_front`
- `stdgpu_deque.simultaneous_push_back_and_pop_front`

Unordered_map extreme-contention inserts into full/excess-empty table (7):
- `insert_while_full`, `insert_multiple_while_full`, `insert_while_excess_empty`
- `insert_parallel_while_one_free`, `insert_parallel_while_excess_empty`
- `emplace_parallel_while_one_free`, `emplace_parallel_while_excess_empty`

Unordered_set same 7 tests.

**Root cause:** gfx1151 RDNA3.5 APU has 20 CUs (vs 60 on W7800 gfx1100). The `wave_lock_serialize` fix prevents within-wavefront deadlock and works correctly on gfx1151 (verified: `__ballot(1)` returns correct 0xffffffff mask, all 32 lanes serialize in order). The 17 hanging tests all involve N=100000 threads competing for 1-2 free slots (~3125 wavefronts, only ~160 run simultaneously on 20 CUs). Under this extreme cross-wavefront contention, the hardware scheduler does not preempt fast enough to prevent cross-wavefront forward-progress starvation. gfx1100 (60 CUs, 3x more simultaneous wavefronts) avoids the starvation.

The tests that pass on gfx1151 (`insert_range_unique_parallel`, etc.) have each thread operating on a unique slot -- no cross-wavefront contention.

**Verdict:** VALIDATION FAILED at 718d206 -- delta-port needed to fix 17 hanging tests on gfx1151 RDNA3.5 APU

## Validation 2026-06-07 (windows-gfx1151) -- backoff fix (commit 3bf77cb)

**Platform:** AMD Radeon 8060S (gfx1151, RDNA3.5 APU, wave32, 20 CUs), ROCm 7.2 TheRock pip SDK, Windows 11

**Commit under test:** 3bf77cb [ROCm] Add wavefront backoff to concurrent-container spinlocks

**Build command (incremental from existing build-gfx1151 dir):**
```
cmake --build build-gfx1151 --config Release --parallel 6
```
Rebuilt 5 targets: vector.hip.obj, deque.hip.obj, unordered_map.hip.obj, unordered_set.hip.obj, teststdgpu.exe.
`__builtin_amdgcn_s_sleep` compiled without error. Build: SUCCESS.

**Test command:**
```
# 685 non-hanging tests (excluding the 17 known hangers):
timeout 600 build-gfx1151/bin/teststdgpu.exe "--gtest_filter=-<17 excluded>" 2>&1

# Each of the 17 previously-hanging tests individually (20s timeout each):
timeout 20 build-gfx1151/bin/teststdgpu.exe --gtest_filter="<test>" 2>&1
```

**Test results: VALIDATION FAILED -- 685/702 pass, 17 still hang**

The 685 previously-passing tests all PASS (22.8s wall-clock). Zero regressions from the backoff fix.
Zero memory leaks (93999/93999 device, 90476/90476 host).

**All 17 previously-hanging tests still hang** (killed at 20s timeout, same as before):

Deque concurrent same-end operations (3):
- `stdgpu_deque.simultaneous_push_back_and_pop_back` -- HANG
- `stdgpu_deque.simultaneous_push_front_and_pop_front` -- HANG
- `stdgpu_deque.simultaneous_push_back_and_pop_front` -- HANG

Unordered_map extreme-contention tests (7):
- `insert_while_full`, `insert_multiple_while_full`, `insert_while_excess_empty` -- HANG
- `insert_parallel_while_one_free`, `insert_parallel_while_excess_empty` -- HANG
- `emplace_parallel_while_one_free`, `emplace_parallel_while_excess_empty` -- HANG

Unordered_set same 7 tests -- all HANG.

**Analysis of why the backoff fix is insufficient:**

`wave_backoff()` issues `s_sleep` (via `__builtin_amdgcn_s_sleep`) on contended retries inside the `wave_lock_serialize` body. This correctly deschedules the CURRENT lane's execution but cannot reschedule the lock holder if that holder's wavefront is non-resident. The fundamental problem is that `s_sleep` operates at wavefront granularity: even if only one lane is running (elected by `wave_lock_serialize`), the other 31 inactive lanes of the same wavefront are still "alive" from the scheduler's perspective, so the wavefront cannot be fully evicted by `s_sleep` alone on this hardware.

Additionally, `insert_while_full` (single N=1 thread insert into an already-full 1-slot table) hangs, which rules out cross-wavefront starvation as the cause for that case. The root cause for the full/excess-empty tests appears to be a livelock within `wave_lock_serialize` itself on gfx1151 RDNA3.5, likely triggered by a subtle divergence or ballot behavior issue in the capacity-constrained path. The 20s timeout on a single-thread operation confirms this is a true hang, not just slowness.

The backoff approach addresses the right symptom (yield to let a blocked holder run) but the mechanism (`s_sleep` inside a diverged warp with 31 inactive lanes waiting at reconvergence) does not produce the desired effect on gfx1151 RDNA3.5. A fundamentally different strategy is needed -- for example, a wavefront-level fallback to a non-spinning wait (e.g., polling with `__builtin_amdgcn_s_barrier` or using a different synchronization primitive that cooperates with the hardware scheduler).

**No host instability observed** during this test run.

**Verdict:** VALIDATION FAILED at 3bf77cb -- backoff fix insufficient; 0/17 previously-hanging tests now pass; 685/685 non-hanging tests still pass (no regression)

## Root-cause investigation 2026-06-07 (windows-gfx1151) -- GPU debug session, evidence-based

A bounded-loop-escape debug session (instrument each spin loop with an iteration cap + diagnostic printf, which flushes because breaking lets the kernel complete -- a printf in a never-returning kernel does not) replaced the earlier speculation. The throwaway instrumentation was reverted; moat-port stays at 718d206. Findings overturn the "starvation" hypothesis. There are TWO distinct causes, and crucially gfx90a (wave64) AND gfx1100 (wave32, RDNA3) BOTH pass all 17 -- only gfx1151 (RDNA3.5 APU) fails -- so this is a gfx1151/RDNA3.5-APU platform issue, not a port defect.

STEP 1 isolation (60s timeout each): insert_while_full (single-thread N=1) HANG; insert_while_excess_empty (single-thread) HANG; insert_multiple_while_full (N=100000) HANG; deque.simultaneous_push_back_and_pop_back HANG; baseline insert_range_unique_parallel PASS (2s). The single-thread hang proves the unordered case is structural, NOT contention.

Cause A -- unordered_map/set (14 tests), structural, reproduces single-threaded. Device-side full() returns false and _excess_list_positions.empty() returns false even though the host asserted full()==true before the kernel (diagnostic: "insert ENTER full=0 excess_empty=0"). full() == (size()==total_count()), size()==_occupied_count.load(). The failing insert kernel sees a STALE/fresh view of occupancy state written by the prior fill kernel, so the !full() break guard does not fire; insert() wrongly proceeds into try_insert -> linked-list path -> nested _excess_list_positions.pop_back() (wave_lock_serialize nested inside wave_lock_serialize). The thread acquires the inner vector lock (try_lock=1) and never returns from the critical section (hangs at the atomic bitset op). wave_lock_serialize itself is healthy (ballot masks correct, while(active) never exceeded its cap). This is a cross-kernel device-memory coherence problem on the gfx1151 APU (HUMA/integrated cache), consistent with the known gfx1151 APU runtime gaps.

Cause B -- deque/vector same-end concurrent push+pop (3 tests), true livelock. Diagnostic: pop_back BAIL iter=5000001 occupied=0; push_back BAIL iter=5000001 occupied=1. push_back's while(!pushed) only completes when occupied(pos)==0; pop_back's while(!popped.second) only completes when occupied(pos)==1. The _begin/_end index atomics advance independently of the _occupied bitset, so each loop waits for the OTHER wavefront to flip the bit -- which needs cross-wavefront forward progress AMD does not guarantee. Ballot is healthy here too (active0=0xffffffff). gfx90a/gfx1100 happen to make progress (higher occupancy / different scheduler); gfx1151's ~20 CUs do not.

Verdict: both causes are gfx1151/RDNA3.5-APU-specific (cross-kernel coherence + cross-wavefront forward progress); the port is correct on all four other targets. Not a quick port fix. Build/run note: launch test exes via a native Windows shell (agent_space/run.bat), not MSYS bash, which mangles the Windows apiset DLL loader (unrelated api-ms-win-crt-*.dll errors). No host instability across 5 incremental -j6 builds + serialized GPU runs.

## Correction 2026-06-07 (windows-gfx1151) -- Cause-A coherence hypothesis DISPROVEN; APU runtime fault

A follow-up fix-experiment session overturned the "Cause A = stale cross-kernel occupancy read" conclusion above: that evidence was an INSTRUMENTATION ARTIFACT (a diagnostic `return` had disabled the fill inserts). With non-destructive instrumentation the true picture is:
- The three `insert_key` calls are three separate device kernels with proper host<->device sync; the unordered_base is captured by value but its atomic/bitset/vector members hold shared DEVICE POINTERS, so all kernels address the same global memory.
- Device-side `_occupied_count` reads are CORRECT (0, then 1, then 2) under both the original volatile atomic_load and a SYSTEM-scope `__hip_atomic_load`. `total_count()` is correct. So there is NO stale-read / coherence bug.
- Fill kernels #1 and #2 COMPLETE successfully (including the nested vector::pop_back critical section and its atomics) -- so the nested-wave_lock_serialize/atomic theory is also wrong.
- The hang is in kernel #3 (single-thread insert into the now-full table): its very first printf at insert() ENTRY never flushes, even with a bounded outer-loop bail that forces an immediate break+return. A full table should make `!full()` false and return trivially. No output under forced return => kernel #3 does not make progress at/before the per-launch path -- i.e. a gfx1151/RDNA3.5-APU runtime/driver fault for this create-1/fill-2/launch-3rd sequence, NOT a stdgpu device-code defect.

Fixes attempted and REJECTED (none worked; all reverted): `__threadfence()` at insert entry; AGENT- and SYSTEM-scope `__hip_atomic_load`/store in src/stdgpu/hip/impl/atomic_detail.h; `__builtin_amdgcn_buffer_wbinvl1` (crashes the gfx1151 compiler backend -- not a valid RDNA3.5 builtin); a `static __thread` reentrancy guard (AMDGPU has no TLS: "Cannot select GlobalTLSAddress"); a single-active-lane shortcut in wave_lock_serialize. The coherence fixes changed nothing because reads were never stale.

Conclusion: both failure classes are gfx1151/RDNA3.5-APU platform faults (Cause A = a runtime/launch-path hang on this specific sequence, consistent with the known APU runtime gaps; Cause B = cross-wavefront forward progress). Neither is fixable in the port's device code; the port is correct and validated on gfx90a/gfx1100 (and carries forward to gfx1101/gfx1201). windows-gfx1151 marked blocked (non-viable). moat-port stays at 718d206; working tree clean; no host instability across the session.

## VERIFIED 2026-06-08 (windows-gfx1151) -- ITS reconvergence hazard, reproduced + ISA-confirmed

A standalone sentinel-based reproducer (no printf; hipHostMallocCoherent progress buffer polled live by the host so a true hang still yields a progress fingerprint) pinned the CONTENDED failure class to a no-ITS reconvergence hazard. Reproducer in agent_space/gfx1151-repro (gitignored): t3.cpp.

Minimal repro = a wave32 wavefront (launch <<<1,32>>>) where all lanes contend for ONE atomic-bitset spinlock (atomicOr acquire / atomicAnd release), the exact stdgpu mutex_array idiom, with NO wave-serialization:
- T3-ii (32 lanes, no election): HANG, deterministic (3/3 runs), fingerprint = all 32 lanes pinned pre-acquire (phase 1), none reaches "acquired".
- T3-iii (same, wrapped in stdgpu wave_lock_serialize ballot/__ffsll election): PASSES. The election is the fix.
- T3-i (1 uncontended lane), T1 (trivial), T2 (3 sequential kernels sharing a buffer): all PASS -- rules out the earlier "3rd-kernel-launch-path" guess.

ISA proof (clang++ -x hip --cuda-device-only -O2 -S, gfx1151 vs gfx1100): the spinlock loop's control-flow/EXEC structure is IDENTICAL across the two arches (verified by instruction-level diff; only register allocation + dual-issue scheduling differ). The hazard: the compiler lowers the loop so the critical section + unlock sit in a reconverged block gated by `s_cbranch_execz` -- it runs only after `exec_lo` reaches 0, i.e. after EVERY lane clears its EXEC bit via `s_and_not1_b32 exec_lo,exec_lo,<done-mask>`; a lane clears its bit only by WINNING the lock. The winner holds the lock, so losers never win, never clear EXEC, exec_lo never hits 0, and the winner is pinned at the reconvergence backedge and can never reach its own unlock. On CUDA Volta+ ITS the winner progresses to unlock while losers spin; AMD has no such per-lane forward-progress guarantee.

Component verdict (answers compiler-vs-runtime): NOT a gfx1151 compiler regression -- the device ISA is structurally identical to gfx1100, which passes. The differentiator between hang (gfx1151/RDNA3.5) and pass (gfx1100/RDNA3) is the hardware wave scheduler / runtime forward-progress behavior, with identical code. The deeper root is the no-ITS-unsafe spinlock idiom (invalid on ALL AMD; gfx1100 passing is fortuitous scheduler behavior, not a guarantee) combined with LLVM's structured-CFG reconvergence lowering. Actionable software fix = source-side wave serialization (stdgpu's wave_lock_serialize, confirmed working). The real stdgpu insert_single gfx1151 kernel disasm shows the same election + save-atomic-restore micro-structure, tying the repro to the port.

OPEN CAVEAT: this repro covers the CONTENDED tests (insert_parallel_while_one_free, emplace_parallel_while_one_free, deque same-end push/pop = the cross-wavefront cases). It does NOT reproduce the SINGLE-THREAD insert_while_full hang (the 1-lane mirror T3-full passes), so that specific test's reported hang has a distinct, still-unconfirmed proximate trigger (possibly earlier-session measurement artifact). gfx1151 stays blocked regardless; the port is correct + validated on gfx90a/gfx1100 and carries to gfx1101/gfx1201.

## Single-thread gap CLOSED 2026-06-08 (windows-gfx1151) -- distinct from the ITS hazard

Reliably resolved with coherent-host sentinels (no printf), run on the REAL stdgpu code in isolation (not a mirror):
- insert_while_full genuinely HANGS in isolation, DETERMINISTIC (unordered_map 4/4, unordered_set 2/2). Harness sanity confirmed in the same setup: insert_range_unique_parallel PASSES, insert_parallel_while_one_free HANGS. So the earlier "cross-test artifact" hypothesis is REJECTED -- it is a real hang, as the only test in the process.
- Launch shape: insert_key -> stdgpu for_each_index(device, 1, ...) -> rocThrust thrust::for_each, which launches a FULL 256-thread block (8 wave32 wavefronts) bound-guarded by `i < 1` so only global lane 0 runs insert(); the other 255 lanes (incl. 31 in lane 0's wavefront) are masked BEFORE insert(). Not <<<1,1>>>.
- Sentinel fingerprint (phase markers in the real unordered_base::insert(): p1=entry, p2=elected body w/ full()/size/excess values, ... p5=full-table break, p7=done): the SECOND fill insert reaches p7 normally (size 1->2). The THIRD insert (into the now-full table) writes NO marker at all -- it never reaches even p1 at insert() entry. Host passed EXPECT_TRUE(full())/size()==2 silently, so host full()==true and the third for_each_index kernel WAS launched; the device functor body for lane 0 simply never executes.
- Mechanism: NOT stdgpu device logic (never enters insert(): not wave_lock_serialize, not the !full() guard, not try_insert, not a nested lock; the printf-era "stale occupancy" and "nested-lock deadlock" guesses are both ruled out -- the function is never entered). The active lane of the THIRD kernel in the create-cap-1 / fill-to-full(2) / insert-3rd-into-full sequence stalls at/before device-function entry. A gfx1151/RDNA3.5-APU runtime/launch-path stall for this specific sequence (consistent with the known APU runtime gaps), now reliably confirmed via coherent sentinels rather than printf.
- This is a SECOND, DISTINCT gfx1151 phenomenon, separate from the contended ITS reconvergence hazard (that one enters insert(), reaches p1/p2 with a full ballot mask, and deadlocks INSIDE the spinlock at reconvergence; here only lane 0 is active, there is no contention, and device code is never entered). Residual uncertainty: the exact pre-entry locus (kernel dispatch vs rocThrust functor prologue before the first sentinel) is not pinned -- would need a sentinel at the rocThrust functor's first instruction and/or stripping stdgpu+rocThrust to a standalone repro; does not change the conclusion. Unlike the ITS hazard, this single-thread case has no clean standalone (stdgpu/rocThrust-free) reproducer yet, so it is the weaker issue-filing candidate.

## Validation 2026-06-20 (windows-gfx1101)

**Platform:** AMD Radeon PRO V710 (gfx1101, RDNA3, wave32, 27 CUs), ROCm 7.14 (TheRock), Windows 11

**GPU verified:** `HIP_VISIBLE_DEVICES=1 hipInfo.exe` reports gcnArchName=gfx1101, AMD Radeon PRO V710, 25.48 GiB. GPU health checked before and after test run -- healthy, no wedge.

**Commit under test:** c563696e [ROCm] Fix the experimental HIP backend for ROCm 7.x on AMD GPUs (PR-prep squash of 9a0fb1c + 718d206 + 4db4d21)

**Build command:**
```
ROCM_ROOT="B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel"
cmake -B build-gfx1101 -S . -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_BENCHMARKS=OFF -DSTDGPU_BUILD_EXAMPLES=OFF \
  -DCMAKE_C_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" -DCMAKE_TLS_VERIFY=OFF
cmake --build build-gfx1101 --config Release --parallel 64
# Deploy TheRock runtime DLLs into bin/ (beats System32 amdhip64_7.dll in loader order)
cp _rocm_sdk_core/bin/{amdhip64_7,amd_comgr,rocm_kpack,hiprtc0714,hiprtc-builtins0714}.dll build-gfx1101/bin/
```

**Build result:** SUCCESS (30/30 targets; benign `--rtlib=compiler-rt` unused warning only)

**Test command:**
```
cd build-gfx1101/bin && HIP_VISIBLE_DEVICES=1 ./teststdgpu.exe
```

**Test results: ALL 702 PASS**, zero memory leaks (184538/184538 device, 180605/180605 host), ~25.2s

**Critical tests verified (wave_lock_serialize + alt-reduce fix):**
- `stdgpu_deque.simultaneous_push_back_and_pop_back` - PASS (7ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_front` - PASS (7ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_back` - PASS (7ms)
- `stdgpu_deque.simultaneous_push_back_and_pop_front` - PASS (7ms)
- `stdgpu_unordered_map.insert_while_full` - PASS (4ms)
- `stdgpu_unordered_map.insert_multiple_while_full` - PASS (3ms)
- `stdgpu_unordered_map.insert_while_excess_empty` - PASS (3ms)
- `stdgpu_unordered_map.insert_parallel_while_one_free` - PASS (4ms)
- `stdgpu_unordered_map.insert_parallel_while_excess_empty` - PASS (3ms)
- `stdgpu_unordered_map.emplace_parallel_while_one_free` - PASS (4ms)
- `stdgpu_unordered_map.emplace_parallel_while_excess_empty` - PASS (3ms)
- `stdgpu_unordered_map.insert_range_unique_parallel` - PASS (12ms)
- `stdgpu_unordered_map.insert_range_unique_parallel_custom_execution_policy` - PASS (12ms)
- `stdgpu_unordered_map.erase_range_unique_parallel` - PASS (14ms)
- `stdgpu_unordered_map.erase_range_unique_parallel_custom_execution_policy` - PASS (14ms)
- `stdgpu_unordered_set.*` (same tests) - all PASS
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (5ms)

No TDR, no GPU wedge, no hangs. gfx1101 (RDNA3 discrete, 27 CUs) behaves like gfx1100 (RDNA3 discrete) -- the rocThrust/rocPRIM single-block-reduce wedge that affected gfx1201 RDNA4 and the gfx1151 APU does NOT occur on gfx1101 RDNA3 discrete. All three fixes (CMake HIP propagation, wave_lock_serialize, alt-reduce in numeric_detail.h) are exercised and pass.

**Verdict:** VALIDATED at c563696e -- windows-gfx1101 marked completed. Purely additive (optional platform); does not affect PR head_sha or other platforms.

## B refined 2026-06-08 -- real locus is valid()'s thrust::transform_reduce; no stdgpu-free repro

A reduction pass moved B's locus earlier (corroborated by the test source: insert_while_full line 1386 `EXPECT_TRUE(valid())` runs AFTER the two fills and BEFORE the 3rd insert at line 1393). Coherent sentinels in valid() + the device functor:
- Both fills complete (insert() s0+s1 reached, return normal).
- The hang is INSIDE `EXPECT_TRUE(tiny.valid())`, before the 3rd insert. valid()'s first sub-check is `transform_reduce_index(device, total_count()=2, logical_and, offset_inside_range(base))` = a `thrust::transform_reduce` over counting[0,2). The reduce's DEVICE functor runs (sentinel s2=1) but the host transform_reduce call NEVER returns (watchdog fires). Deterministic 5/5 (map+set). So the prior "3rd insert never reaches device entry" was just the test never getting past valid().
- Caveat: s2=1 proves the reduce functor's first instruction ran; it does NOT prove the device reduce kernel completed -- the stall could be the device reduce kernel itself not finishing (its internal block-reduce/sync) rather than purely host-side completion. Either way it is a rocThrust-reduce / runtime-layer phenomenon on the gfx1151 APU, not stdgpu container logic and not device codegen (ISA structurally == gfx1100 which passes).

NO standalone reproducer found (failure class B does NOT reduce to stdgpu-free). Tried (all PASS, >=20 runs each, in agent_space/gfx1151-repro): t6 raw-HIP reduction-like kernel <<<1,256>>> bound to lane 0 after 2 fill kernels (+ manylaunch/nosync variants); t5 rocThrust `thrust::transform_reduce(counting[0,2), logical_and, fn)` matching the exact hung call shape, incl. a `bigfunc` variant capturing a large by-value struct (8 device ptrs + 6 ints, mimicking unordered_base) and a `lockseq` variant running the real wave_lock_serialize+atomicOr/atomicAnd mutex in the 2 prior launches. None reproduce. Irreducible ingredient = the genuine `unordered_base` device object from `createDeviceObject(1)` (its real multi-sub-buffer allocator layout: _values/_offsets/_occupied bitset/_locks mutex_array/_excess_list_positions vector/_occupied_count atomic) in the exact post-2-fill state, captured by value into the reduce functor. A struct-of-pointers stand-in does not trigger it. => B is the WEAKER issue-filing candidate (no clean repro); A (the ITS reconvergence hazard) remains the strong one.

## Validation 2026-06-08 (linux-gfx90a) -- REVALIDATE at 4db4d21

**Platform:** AMD Instinct MI250X / MI250 (gfx90a), ROCm 7.2.1 (HIP 7.2.53211), wave64
**GPU pinned:** HIP_VISIBLE_DEVICES=0 (104 CUs, 63.9 GiB VRAM, idle at validation time)
**Commit under test:** 4db4d21 [ROCm] Use a plain device reduction in valid() to avoid RDNA hang

**Build command:**
```bash
HIP_VISIBLE_DEVICES=0 cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_EXAMPLES=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF

HIP_VISIBLE_DEVICES=0 cmake --build build -j16
```

**Build result:** SUCCESS (100% / 100% targets)

**Test command:**
```bash
HIP_VISIBLE_DEVICES=0 /var/lib/jenkins/moat/projects/stdgpu/src/build/bin/teststdgpu
```

**Test results:** ALL 702 PASS, zero memory leaks (364762/364762 device, 360829/360829 host), 76.0s

**The 14 previously-failing valid()-reduction tests (fixed by 4db4d21) PASS on gfx90a:**
- `stdgpu_unordered_map.insert_while_full` - PASS (1ms)
- `stdgpu_unordered_map.insert_multiple_while_full` - PASS (1ms)
- `stdgpu_unordered_map.insert_while_excess_empty` - PASS (1ms)
- `stdgpu_unordered_map.insert_parallel_while_one_free` - PASS (6ms)
- `stdgpu_unordered_map.emplace_parallel_while_one_free` - PASS (5ms)
- `stdgpu_unordered_map.emplace_parallel_while_excess_empty` - PASS (1ms)
- `stdgpu_unordered_set.insert_while_full` - PASS (1ms)
- `stdgpu_unordered_set.insert_multiple_while_full` - PASS (1ms)
- `stdgpu_unordered_set.insert_while_excess_empty` - PASS (1ms)
- `stdgpu_unordered_set.insert_parallel_while_one_free` - PASS (5ms)
- `stdgpu_unordered_set.emplace_parallel_while_one_free` - PASS (5ms)
- `stdgpu_unordered_set.emplace_parallel_while_excess_empty` - PASS (1ms)
- (insert_parallel_while_excess_empty also passes)

**wave_lock_serialize tests (original fix, unchanged) still PASS:**
All 13 previously-verified parallel insert/erase/simultaneous-push tests pass as before.

**No regression** versus 718d206: all 702 tests pass (identical count); logic-equivalent reduction path.

**Verdict:** VALIDATED at 4db4d21 -- linux-gfx90a revalidate -> completed.

## B status 2026-06-08 (FINAL this session) -- prior B conclusions SUPERSEDED; standalone harness unreliable on this host

IMPORTANT META-FINDING: standalone HIP programs that LINK stdgpu hang spuriously on this gfx1151 host even on trivial cases (a fresh empty createDeviceObject(8) + valid() hangs in a standalone built like the test, but the SAME ops pass inside the real teststdgpu.exe). So all standalone-vs-standalone B reasoning earlier today is UNRELIABLE, and the "thrust reduce + device printf deadlocks host-side" standalone (b3/b4) is most likely such an artifact, NOT the real bug. The earlier B conclusions in this file -- "stale occupancy read", "3rd-kernel launch-path stall", and "valid() transform_reduce host-side deadlock from device printf" -- are ALL SUPERSEDED/UNTRUSTWORTHY. (Class A, the contended ITS reconvergence hazard, used a RAW-HIP standalone with an internal differential -- T3-ii hangs while T1/T2/T3-iii pass -- and ISA analysis, so it is NOT undermined by this stdgpu-linked-standalone unreliability; A still stands.)

ONLY trustworthy B finding (localized INSIDE the real teststdgpu.exe, deterministic 5/5): insert_while_full hangs in the FIRST valid() call. Within valid(): offset_range_valid PASSES (returns true -> NO out-of-range offset; the corrupt-offset hypothesis is refuted and offset_inside_range's conditional printf never fires), loop_free PASSES, and **values_reachable HANGS**. Controls in the same binary: valid() over a populated 100k table (hash_inside_range path) passes in 78ms; empty_container passes -- so valid()/transform_reduce do NOT universally hang (consistent with 62 valid()-calling tests, 685/702 passing). values_reachable's functor calls device contains() -> find_impl(), a linked-list walk `while (_offsets[key_index] != 0) key_index += _offsets[key_index];` over the cap-1 full collision table. WHERE is established (values_reachable); WHY is NOT confirmed (could not wire a coherent buffer into the multi-TU gtest -- a __device__ global won't link across non-RDC HIP objects). Hypothesis (unconfirmed): a gfx1151-specific wedge/infinite-traversal in find_impl on the full cap-1 excess-list entry; gfx90a/gfx1100 pass insert_while_full so it is gfx1151-specific.

CONCLUSION: B has NO trustworthy standalone reproducer on this host; its mechanism is not confidently isolated, and the host's standalone-debug environment is too noisy to nail it here. gfx1151 stays blocked (correct regardless; port validated on gfx90a/gfx1100). The strong, fileable artifact remains Class A. Further B isolation needs a more reliable environment / different host. Stopped here to avoid more reversals on a retired/unstable host.

## Validation 2026-06-08 (windows-gfx1201) -- VALIDATION FAILED

**Platform:** AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32, 32 CUs), ROCm 7.14.0a20260604 (TheRock), Windows 11

**GPU verified:** `hipInfo.exe` reports gcnArchName=gfx1201 at HIP_VISIBLE_DEVICES=0

**Build command:**
```
cmake -B build-gfx1201 -S . -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_BENCHMARKS=OFF -DSTDGPU_BUILD_EXAMPLES=OFF \
  -DCMAKE_C_COMPILER=".../clang.exe" -DCMAKE_CXX_COMPILER=".../clang++.exe" \
  -DCMAKE_HIP_COMPILER=".../clang++.exe" -DCMAKE_PREFIX_PATH=_rocm_sdk_devel \
  -DCMAKE_TLS_VERIFY=OFF

cmake --build build-gfx1201 --config Release --parallel 24
```

**Build result:** SUCCESS (30/30 targets)

**Test command:**
```
HIP_VISIBLE_DEVICES=0 build-gfx1201/bin/teststdgpu.exe
```

**Test results: VALIDATION FAILED -- 688/702 PASS, 14 HANG/CRASH**

All 13 critical wave_lock_serialize tests PASS (the primary motivation for the port fix):
- `stdgpu_unordered_map/set.insert_range_unique_parallel` (x2 variants each) - PASS (~49ms/16ms)
- `stdgpu_unordered_map/set.erase_range_unique_parallel` (x2 variants each) - PASS (~19-20ms)
- All 4 `stdgpu_deque.simultaneous_push_*` tests - PASS (7-40ms)
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (11ms)
- Zero memory leaks (184156/184156 device, 180591/180591 host)

**14 tests hang or crash** (all run in isolated single-test processes; same 14 as gfx1151 minus the 3 deque tests):

Unordered_map extreme-contention inserts (7):
- `insert_while_full` -- hipErrorLaunchFailure (kernel crash/GPU watchdog)
- `insert_multiple_while_full` -- HANG (timeout)
- `insert_while_excess_empty` -- HANG
- `insert_parallel_while_one_free` -- hipErrorLaunchFailure + valid()=false
- `insert_parallel_while_excess_empty` -- FAIL (exit 1)
- `emplace_parallel_while_one_free` -- HANG
- `emplace_parallel_while_excess_empty` -- HANG

Unordered_set same 7 tests -- same failures.

**Comparison with other platforms:**
- gfx90a (linux): ALL 702 PASS
- gfx1100 (linux, RDNA3 discrete): ALL 702 PASS (ROCm 7.2.x, same 718d206 commit)
- gfx1201 (windows, RDNA4 discrete): 688/702 PASS, 14 FAIL (ROCm 7.14.0a TheRock)
- gfx1151 (windows APU, RDNA3.5): 685/702 PASS, 17 FAIL (same 14 + 3 deque)

**Root cause analysis:**
The 14 failing tests all involve extreme contention: N=100000 threads competing for 1-2 free slots in a capacity-1 table. The `insert_while_full` crash (hipErrorLaunchFailure) indicates a GPU hardware watchdog kill. The hangs indicate GPU kernels that never terminate.

The wave_lock_serialize fix serializes within-wavefront contention (proven to work on all arches), but these tests additionally require cross-wavefront forward progress with ~3125 simultaneous wavefronts and only 1-2 available slots. On gfx1100 (RDNA3) the hardware scheduler makes progress; on gfx1201 (RDNA4) it does not.

A confounding factor: gfx1201 uses TheRock ROCm 7.14.0a (rocThrust 4.4.0) while gfx1100 used ROCm 7.2.x. The `insert_parallel_while_one_free` crash includes the message "parallel_for: failed to synchronize: hipErrorLaunchFailure" from rocThrust's for_each path, suggesting a rocThrust version/behavior difference may also be involved. Cannot rule out rocThrust 4.4.0 on gfx1201 vs older rocThrust on gfx1100 as a contributing factor.

**Verdict:** VALIDATION FAILED at 718d206 -- 14/702 tests hang/crash on gfx1201 RDNA4. Port fix for the within-wavefront livelock is validated (all 13 core tests PASS). The 14 failures are cross-wavefront forward-progress / rocThrust behavior under extreme single-slot contention. Porter needs to investigate whether a fix is feasible for gfx1201 or if these tests should be skipped for gfx1201 similar to gfx1151.

## stdgpu contention-hang root-cause + rocPRIM #1981 relation (DIAGNOSTIC 2026-06-08, windows-gfx1201)

Diagnostic-only session (no fork commit, no status.json change; gfx1201 stays validation-failed). Reused build-gfx1201 (AOT gfx1201, 718d206), no rebuild. Host state note: at session time only ONE GPU was visible to ROCm -- HIP_VISIBLE_DEVICES=0 mapped to the RX 9070 XT gfx1201 (hipInfo gcnArchName=gfx1201 confirmed), device 1 reported "no ROCm-capable device" (gfx1101 absent, likely the concurrent validator / RDP-detach). So all runs below ran on gfx1201 at device 0. SDK: rocThrust 4.4.0 / rocPRIM 4.4.0 (ROCTHRUST_VERSION 400400, ROCPRIM_VERSION 400400), TheRock ROCm 7.14.0a.

### WHICH KERNEL HANGS (HIP API trace, AMD_LOG_LEVEL=3)

Ran `stdgpu_unordered_map.insert_parallel_while_one_free` and `insert_while_full` in isolation, 40s timeout. The trace is unambiguous and OVERTURNS the "stdgpu insert/spinlock kernel hangs" hypothesis:

- stdgpu's OWN insert kernel COMPLETES. For one_free the trace shows `__parallel_for ... insert_single<unordered_map...>` launched {1,1,1}x{256,1,1}, `hipLaunchKernel: Returned hipSuccess ... duration: 31105 us`, then `hipStreamSynchronize` returns, then the insert-result `hipMemcpy` D2H completes. So the wave_lock_serialize / try_insert / spinlock path RUNS TO COMPLETION (31 ms). It does NOT hang.
- The hang is in the SUBSEQUENT `valid()` verification. The LAST kernel launched is a rocPRIM `reduce` (demangled: `rocprim::detail::trampoline_kernel<... reduce_impl<... thrust::transform_iterator<stdgpu::detail::offset_inside_range<...>, counting_iterator<int>>, bool*, logical_and<void>> ... target_arch 1201>`). This is the `thrust::transform_reduce` behind stdgpu `valid()`'s first sub-check (offset_range_valid / offset_inside_range). The reduce kernel launch returns hipSuccess, then the `hipMemcpyWithStream` copying the reduce's bool result D2H NEVER completes: repeated `PAL fence isn't ready! result:3` until the GPU watchdog fires (hang, or hipErrorLaunchFailure on a TDR kill -- the two reported outcomes are the same wedge).
- `insert_while_full` (single-thread insert, N=1) hangs at the IDENTICAL locus: last kernel = the same single-block `offset_inside_range` rocPRIM reduce, same `PAL fence isn't ready` on the result copy.

Both hung reduce kernels are SINGLE-BLOCK: grid `{1,1,1}`, block `{256,1,1}` (reduce over counting[0, total_count()) where total_count() is 2 for a cap-1 full table -> one block). This is decisive for the #1981 question (below). The locus matches the gfx1151 "B refined" finding (valid()'s transform_reduce / values_reachable over the cap-1 full collision table).

### rocPRIM #1981 / ROCPRIM_USE_ATOMIC_BLOCK_ID WORKAROUND -- TESTED, NO EFFECT

This TheRock 7.14 rocPRIM 4.4.0 ALREADY contains the #1981 fix: `include/rocprim/device/detail/ordered_block_id.hpp` defines `check_if_using_atomic_block_id()` reading `getenv("ROCPRIM_USE_ATOMIC_BLOCK_ID")` (0=never, 1=hotfix[default], 2=always). Read of the code: the `hotfix` default enables the atomic-block-id scheme ONLY for `arch == gfx942 || arch == gfx950`; for gfx1201 `needs_hotfix=false`, so the lookback atomic scheme is ALREADY DISABLED by default on gfx1201.

Tested on the two failing tests (map + set), 35-40s timeout each:
- `ROCPRIM_USE_ATOMIC_BLOCK_ID=0` (force scheme off): map.insert_parallel_while_one_free HANG (exit 124); set.insert_while_full HANG. No change.
- `ROCPRIM_USE_ATOMIC_BLOCK_ID=2` (force scheme on): map.insert_parallel_while_one_free HANG; set.insert_while_full HANG. No change.
- Default (unset): HANG (same).

The env var has NO effect in either direction. This is consistent with the trace: the hung kernel is a SINGLE-BLOCK reduce, which uses no inter-block decoupled-lookback / ordered_block_id machinery at all -- that path only engages for MULTI-block scans/reduces. #1981 toggles exactly the machinery that this 2-element reduce never touches.

### VERDICT ON PR #1981: NOT APPLICABLE -- different mechanism

PR #1981 fixes hangs in the rocThrust/rocPRIM MULTI-block decoupled-lookback scan/sort primitives (stable_sort, device_scan, scan_by_key, reduce_by_key, radix_sort, partition, run_length_encode, batch_memcpy) on gfx942/gfx950 via an inter-block atomic-block-id forward-progress scheme. The stdgpu gfx1201 hang is a DIFFERENT class: a single-block `transform_reduce` (no lookback scheme) inside `valid()`, wedging on the cap-1 full/excess-empty collision-table state, on gfx1201 (not a #1981 arch). The env-var workaround is empirically inert here. PR #1981 is NOT related and offers no workaround for stdgpu.

### REMAINING ROOT-CAUSE PICTURE

The 14 failing tests share the degenerate-table state (capacity-1 table, full or excess-empty, after inserts that build a collision chain). Controls confirm the reduce path itself is healthy on gfx1201: `empty_container` (reduce over 0) PASSES, `insert_range_unique_parallel` (reduce over a 100k-element MULTI-block table) PASSES in 60 ms. Only the cap-1 full/collision-chain state wedges the single-block reduce. The proximate trigger is the reduce's per-element functor (`offset_inside_range`, and downstream valid() sub-checks like values_reachable -> contains -> find_impl's linked-list walk `while (_offsets[k] != 0) k += _offsets[k];`) over the degenerate full collision chain -- a gfx1201/RDNA4 wedge while traversing that structure, NOT stdgpu's spinlock and NOT a lookback-scan primitive. gfx90a/gfx1100 traverse the same structure fine; gfx1201 (and gfx1151) wedge.

NOT a hypothesis change vs gfx1151: this is the SAME failure class as the gfx1151 "B / valid()" findings, now confirmed on gfx1201 RDNA4 discrete with a clean HIP-API kernel trace (no printf artifacts). The 3 deque same-end push/pop tests that ALSO failed on gfx1151 do NOT fail on gfx1201 (the cross-wavefront deque livelock, gfx1151 Cause B, is absent on gfx1201's 32-CU RDNA4 scheduler), so gfx1201's 14 failures are exactly the unordered_map/set valid()-over-degenerate-table class.

### RECOMMENDATION

Mirror the gfx1151 determination: these 14 are a gfx1201/RDNA4 + rocThrust-4.4.0 platform fault (a single-block reduce/traversal wedge over the degenerate cap-1 full-table state), NOT a port defect. The port's actual contribution (wave_lock_serialize within-wavefront livelock fix) is fully validated -- all 13 core contention tests PASS on gfx1201, plus the real insert_single kernel runs to completion (31 ms) before the valid()-reduce wedge. The env-var workaround (ROCPRIM_USE_ATOMIC_BLOCK_ID) does NOT help. No code fix is indicated in the port's device code (the hang is in the rocPRIM reduce / its result copy, outside stdgpu's modified spinlock paths). Recommend blocking windows-gfx1201 as a platform fault mirroring gfx1151 (the PR claim is already scoped to gfx90a/gfx1100), rather than further fix attempts. PR #1981 is a dead end for this port.

(Diagnostic session only; no commit, no status.json edit -- gfx1201 left at validation-failed per instructions. GPU healthy/not-wedged at end; build dir untouched, no rebuild. Logs: agent_space/stdgpu_log_default.txt, stdgpu_full.txt -- gitignored.)

## valid()-reduce alternative-implementation experiment 2026-06-08 (windows-gfx1201) -- ALTERNATIVE FOUND, all 702 PASS

Experiment-only session (no fork commit, no status.json change; gfx1201 stays validation-failed per instructions). GPU verified gfx1201 (hipInfo gcnArchName=gfx1201, RX 9070 XT, 32 CUs) at HIP_VISIBLE_DEVICES=0. Build dir reused: projects/stdgpu/src/build-gfx1201 (AOT gfx1201, base 718d206). Working tree reverted clean at end; binary rebuilt back to the unmodified (validation-failed) thrust version.

### The exact wedging call (confirmed)

valid() -> unordered_base::valid(execution::device) (impl/unordered_base_detail.cuh:1202) is a short-circuit AND of six sub-checks. The FIRST, offset_range_valid (line 248), calls stdgpu::transform_reduce_index (impl/numeric_detail.h:74), which is a thin wrapper over `thrust::transform_reduce(policy, counting_iterator(0), counting_iterator(total_count()=2), offset_inside_range, true, logical_and<>())`. On the degenerate cap-1 full / excess-empty table this lowers to a SINGLE-BLOCK rocPRIM reduce (grid {1,1,1}, block {256}); the reduce kernel launch returns hipSuccess but the `hipMemcpyWithStream` of the bool result never completes (PAL fence isn't ready -> watchdog). All six valid() sub-checks (offset_range_valid, loop_free, values_reachable, unique, plus bitset::count) route through the SAME transform_reduce_index, so patching that one wrapper covers the whole class.

### Alternatives tried (env-gated experimental rewrite of transform_reduce_index; each measured under a 30-400s timeout)

Substitution: replaced the body of `transform_reduce_index` for the DEVICE execution policy only with a hand-written HIP reduction: one `__global__` kernel doing a grid-stride apply-functor + shared-memory tree reduce with the same BinaryFunction, writing the per-block T result to a reusable device scratch buffer, then a PLAIN `hipMemcpy` D2H (NOT hipMemcpyWithStream) + host-side fold. Host execution policy falls through to the original thrust path unchanged (dispatched by `std::is_same<remove_cvref_t<ExecutionPolicy>, execution::device_policy>`). Selected at runtime by env STDGPU_ALT_REDUCE so the same binary runs both ways.

- mode 0 (default thrust, CONTROL): insert_while_full HANG (exit 124); insert_parallel_while_one_free HANG. Baseline reproduced.
- mode 1 (SINGLE-block custom kernel + plain hipMemcpy): ALL 14 previously-failing tests PASS -- unordered_map AND unordered_set x {insert_while_full, insert_multiple_while_full, insert_while_excess_empty, insert_parallel_while_one_free, insert_parallel_while_excess_empty, emplace_parallel_while_one_free, emplace_parallel_while_excess_empty}. FULL SUITE 702/702 PASS, zero memory leaks (184538/184538 device), 22.4s; deterministic (702/702 on a 2nd full run).
- mode 2 (forced 32-block multi-block launch + plain hipMemcpy): the 2 spot-checked targets PASS. Confirms the alternative also works multi-block, but is not required.

Decisive sub-finding: a SINGLE-BLOCK custom kernel (mode 1) already passes. So the wedge is NOT the single-block launch shape per se -- it is specifically thrust/rocPRIM's reduce primitive together with its internal `hipMemcpyWithStream` result-copy on this degenerate state on gfx1201. Replacing that primitive+copy with a plain kernel + plain `hipMemcpy` dodges it entirely.

Process notes (false leads, now resolved): a naive GLOBAL replacement (all policies) crashed the memory suite ("unspecified launch failure" in copyHost2HostArray_empty). Root cause = the experiment initially ignored the execution policy and launched a DEVICE kernel for HOST-policy reductions (memory.inc equal_range/equal_value reduce over host pointers, ~49k calls), so the device kernel dereferenced host memory. Gating the alternative to the device policy only (host policy keeps thrust) fixed it: memory suite 94/94, then full 702/702. Per-call hipMalloc churn was also ruled out (a cached static scratch buffer alone did not fix the host-policy crash; the policy gate did). So the alternative is correct and regression-free when applied device-policy-only.

### VERDICT + RECOMMENDATION

An alternative implementation DOES avoid the gfx1201 wedge. Apply as a porter fix:
- WHERE: `src/stdgpu/impl/numeric_detail.h`, function `transform_reduce_index` (the single wrapper behind every valid() sub-check and bitset::count).
- WHAT: for the device execution policy, replace `thrust::transform_reduce` with a small hand-written reduction kernel (grid-stride apply + shared-mem tree reduce over the same BinaryFunction/init) writing to device memory, then a plain `hipMemcpy` D2H (avoid the thrust `hipMemcpyWithStream` result-copy). Keep the existing `thrust::transform_reduce` path for the host policy (dispatch via `is_same<..., execution::device_policy>`). On a non-AMD build the device branch should stay thrust (gate the custom kernel behind the HIP backend).
- BEHAVIOR-PRESERVING: yes -- same logical result (transform each index, fold with the binary op from init). Validated 702/702 on gfx1201. It computes the identical reduction, so gfx90a/gfx1100 keep passing (would need a confirmatory run there; logically equivalent). Empty/zero-size short-circuits to init.
- UPSTREAMABLE vs MOAT-local: borderline-upstreamable but most naturally a HIP-backend-scoped workaround. It belongs in stdgpu library code (numeric_detail.h is library, not test), but it works around a TheRock-7.14 rocThrust/rocPRIM reduce+WithStream-copy fault on RDNA4, so frame it as a HIP-backend reduction path (guarded by STDGPU_BACKEND_HIP) rather than changing the CUDA path. A cleaner upstream framing: file the rocThrust/rocPRIM single-block-reduce + hipMemcpyWithStream wedge on gfx1201/degenerate input as the real bug; the stdgpu-side kernel is the pragmatic unblock.

This SUPERSEDES the prior "platform fault, mirror gfx1151, no code fix" recommendation FOR gfx1201: there is a clean, behavior-preserving, regression-free port-side change that makes all 702 pass on gfx1201. Recommend handing this to the porter as a reviewed fix (device-policy alt-reduce in numeric_detail.h) to unblock windows-gfx1201, rather than blocking it. (Note: gfx1151 was a different/retired host with additional deque cross-wavefront failures; this experiment was not run there. The gfx1151 block stands on its own record.)

(Experiment session only; no commit, no status.json edit -- gfx1201 left at validation-failed per instructions. Working tree reverted clean (git status shows no tracked changes); build-gfx1201 binary rebuilt back to the original thrust version. Backup of the original header kept at agent_space/stdgpu-altreduce/numeric_detail.h.orig -- gitignored. GPU healthy at end.)

## Validation 2026-06-08 (windows-gfx1201) -- FIX APPLIED + VALIDATED, all 702 PASS

**Platform:** AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32, 32 CUs), ROCm 7.14 (TheRock), Windows 11. HIP_VISIBLE_DEVICES=0; hipInfo.exe confirms gcnArchName=gfx1201.

**Commit under test:** 4db4d21 [ROCm] Use a plain device reduction in valid() to avoid RDNA hang -- a NEW commit on top of the real fork HEAD 718d206 (the gfx1151 backoff commit 3bf77cb referenced in status.json was never actually pushed; remote and local moat-port were both at 718d206, so the fix sits directly on 718d206).

**The fix:** in `src/stdgpu/impl/numeric_detail.h`, `transform_reduce_index` now dispatches on the execution policy. For `execution::device_policy` under `STDGPU_BACKEND == STDGPU_BACKEND_HIP`, it calls a new `detail::transform_reduce_index_device`: a hand-written `transform_reduce_index_kernel` (grid-stride apply of the same UnaryFunction + 256-wide shared-memory tree reduce with the same BinaryFunction and init), capped at 64 blocks, writing per-block partials to a hipMalloc'd buffer, then a PLAIN `hipMemcpy` D2H + host-side fold. The HOST policy and the CUDA backend keep the original `thrust::transform_reduce` path unchanged (the host-policy gotcha from the experiment: a device kernel must never run on host-pointer reductions). size<=0 short-circuits to init.

**Build command:**
```
cmake --build build-gfx1201 --config Release --parallel 24
```
Build result: SUCCESS (11/11 incremental targets; only a benign `--rtlib=compiler-rt unused` warning).

**Test command:**
```
HIP_VISIBLE_DEVICES=0 build-gfx1201/bin/teststdgpu.exe
```

**Test results: ALL 702 PASS, zero memory leaks (184538/184538 device, 180605/180605 host), ~26.8s.** Deterministic: 702/702 on two separate full runs (post-fix and post namespace-cleanup rebuild).

**The 14 previously hanging/crashing tests now PASS** (verified in an isolated filtered run, map+set each):
insert_while_full, insert_multiple_while_full, insert_while_excess_empty, insert_parallel_while_one_free, insert_parallel_while_excess_empty, emplace_parallel_while_one_free, emplace_parallel_while_excess_empty.

**No regression:** all 4 deque `simultaneous_push_*` + vector simultaneous push/pop (the wave_lock_serialize spinlock tests) still PASS; the memory suite passes with zero leaks (the device/host-policy dispatch is correct).

**Note for followers:** 4db4d21 is a FUNCTIONAL change (new device-policy code path), so `advance_head` correctly flipped linux-gfx90a and linux-gfx1100 from completed to revalidate; they re-run the new sha on their own hosts. The reduction is logically identical (same init, same associative binary op) so they are expected to pass.

**Verdict:** VALIDATED at 4db4d21 -- windows-gfx1201 unblocked and marked completed. This supersedes the earlier "mirror gfx1151 platform fault" determination for gfx1201.

## Validation 2026-06-08 (linux-gfx1100) -- REVALIDATE at 4db4d21

**Platform:** AMD Radeon Pro W7800 48GB (gfx1100), ROCm 7.2.x, wave32
**GPU pinned:** HIP_VISIBLE_DEVICES=0

**Commit under test:** 4db4d21 [ROCm] Use a plain device reduction in valid() to avoid RDNA hang

**Context:** Revalidation triggered by 4db4d21 functional change (new device-policy reduction path in numeric_detail.h). Delta from validated_sha 718d206: only `src/stdgpu/impl/numeric_detail.h` modified -- adds a hand-written device-policy `transform_reduce_index_device` path that avoids the rocThrust/rocPRIM single-block reduce + hipMemcpyWithStream wedge observed on gfx1201/gfx1151.

**Build command (incremental from existing gfx1100 build dir):**
```bash
export HIP_VISIBLE_DEVICES=0
cmake --build /var/lib/jenkins/moat/projects/stdgpu/src/build -j$(nproc)
```

**Build result:** SUCCESS (incremental; rebuilt numeric_detail.h-affected targets)

**Test command:**
```bash
export HIP_VISIBLE_DEVICES=0
/var/lib/jenkins/moat/projects/stdgpu/src/build/bin/teststdgpu
```

**Test results:** ALL 702 PASS, zero memory leaks (184538/184538 device, 180605/180605 host), 60.8s

**Critical tests verified (new fix path + original wave_lock_serialize):**
- `stdgpu_unordered_map.insert_while_full` - PASS
- `stdgpu_unordered_map.insert_multiple_while_full` - PASS
- `stdgpu_unordered_map.insert_while_excess_empty` - PASS
- `stdgpu_unordered_map.insert_parallel_while_one_free` - PASS
- `stdgpu_unordered_map.insert_parallel_while_excess_empty` - PASS
- `stdgpu_unordered_map.emplace_parallel_while_one_free` - PASS
- `stdgpu_unordered_map.emplace_parallel_while_excess_empty` - PASS
- `stdgpu_unordered_set.*` (same 7 tests) - all PASS
- All 4 `stdgpu_deque.simultaneous_push_*` - PASS
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS
- All 8 `insert_range_unique_parallel` / `erase_range_unique_parallel` variants - PASS

**No regression** versus 718d206: identical 702/702 pass count, identical leak count.

**Verdict:** VALIDATED at 4db4d21 -- linux-gfx1100 revalidate -> completed.

## CI on PR #484 (2026-06-22)

Failing checks triaged:
- Clang-Format / Check Lint (REAL, ours): the wave-lock reformatted regions in
  deque/vector/unordered_base detail headers were not clang-format-18 clean.
  Fixed in 22fcf7f by running clang-format 18.1.3 (matches CI's clang-format-18)
  on the four touched headers. Diff is frontend-only (line-wrap + one printf
  string split into adjacent literals); codeobj_diff on gfx90a teststdgpu shows
  device ISA + 19 exports identical to c563696, so all AMD platforms carried
  forward (binary-equiv), no GPU re-run.
- windows-2025 build + Check Tests (NOT ours, environmental): fails at CMake
  Configure in cmake/Findthrust.cmake -> thrust version parses ERROR.ERROR.ERROR
  ("Could NOT find thrust: unsuitable version"). Findthrust.cmake is upstream and
  untouched by this PR. Upstream master at our exact base (0bebd1f5) had all 16
  Windows configs green on 2026-04-10; it regressed since (newer CUDA toolkit on
  the windows runner relocated thrust into CCCL + CMake 4.3). Out of scope.
- codecov/patch, codecov/project: coverage info, non-blocking; HIP-only device
  paths are not exercised by the OpenMP/CUDA coverage runner.

## Maintainer review (stotko, CHANGES_REQUESTED 2026-06-20)

stotko: "Some of the fixes appear to be workarounds and I would be happy if you
can comment on how this can potentially be fixed upstream in ROCm/HIP as I try to
keep workarounds and backend-specific code at a minimum." Reply drafted (pending
Jeff approval) explaining each change and its upstream-fixability.

## TODO (gfx1201 Windows host): retry rocThrust reproducer

We told stotko on PR #484 we are pursuing the rocThrust `transform_reduce`
result-copy hang upstream, but we still have NO standalone reproducer (prior
attempts on the retired gfx1151 host all passed; the bug needs the genuine
`unordered_base` device object). It only manifests on RDNA4 (gfx1201) and the
RDNA3.5 APU, so the reproducer work must run on the gfx1201 Windows host -- it
cannot be done on a gfx90a host.

Deferred-registry id: rocthrust-transform-reduce-rdna4-hang
(`python3 utils/deferred.py list` / show that id for the full plan).

When on the gfx1201 host: capture the real `createDeviceObject(1)` unordered_base
in its exact post-2-fill state into a minimal reduce functor and strip the
stdgpu/rocThrust scaffolding incrementally until it either reduces to a clean
standalone case (then file against rocThrust with the repro) or is proven
irreducible (then file a description-only report citing this PR). This does not
change PR #484; the workaround stays until rocThrust is fixed.

## Review change #7: host-fold small reductions (86013a7, 2026-06-22)

Addresses stotko inline comment on numeric_detail.h:81 (custom kernel
unnecessary if the hang is small-size-only; also it ignored the policy stream).
Replaced the hand-written block-reduction kernel + transform_reduce_index_device
with: for the HIP device policy and size <= transform_reduce_index_host_threshold
(4096), materialize f(i) with a plain thrust::transform and fold on the host;
larger sizes keep thrust::transform_reduce. Removes ~75 lines and the stream-0
behavior; reduction semantics identical.

VALIDATED on gfx90a (this host): all 702 tests pass at 86013a7. gfx90a never
hung, so this only confirms CORRECTNESS.

>>> REQUIRED on the gfx1201 Windows host (RDNA4) <<<
This is a functional change; advance_head flipped linux-gfx1100, windows-gfx1201,
windows-gfx1101 to revalidate. gfx1201 is the arch that actually hung at 718d206,
so its revalidation is the real test of this fix: confirm all 702 pass AND that
the chosen host threshold (4096) actually avoids the single-block transform_reduce
hang. If a mid-size (a few thousand) degenerate reduction still hangs on gfx1201,
raise transform_reduce_index_host_threshold (it must exceed rocThrust's single-
block cutoff). Only the cap-1 degenerate case was ever observed hanging, so 4096
is generous, but only a gfx1201 run can confirm.

## Validation 2026-06-22 (windows-gfx1201) -- FULL GPU PASS at 86013a7

**Platform:** AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32, 32 CUs), ROCm 7.14 (TheRock), Windows 11

**GPU verified:** `HIP_VISIBLE_DEVICES=0 hipInfo.exe` reports gcnArchName=gfx1201, RX 9070 XT (only GPU present; gfx1101 absent from this host).

**Commit under test:** 86013a7 [ROCm] Fold small device reductions on the host instead of a custom kernel

**Context:** Revalidation triggered by 86013a7 functional change vs validated_sha 22fcf7f. The delta (numeric_detail.h: classify=mixed, arch_independent=False) replaces the hand-written block-reduction kernel with thrust::transform + host-fold for sizes <= 4096. Full GPU revalidation required.

**Build command:**
```
ROCM_ROOT="B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel"
cmake -B build-gfx1201-86013a7 -S . -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_BENCHMARKS=OFF -DSTDGPU_BUILD_EXAMPLES=OFF \
  -DCMAKE_C_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" -DCMAKE_TLS_VERIFY=OFF
cmake --build build-gfx1201-86013a7 --config Release --parallel 64
cp _rocm_sdk_core/bin/{amdhip64_7,amd_comgr,rocm_kpack,hiprtc0714,hiprtc-builtins0714}.dll build-gfx1201-86013a7/bin/
```

**Build result:** SUCCESS (30/30 targets; benign `--rtlib=compiler-rt` unused warning)

**Test command:**
```
HIP_VISIBLE_DEVICES=0 build-gfx1201-86013a7/bin/teststdgpu.exe
```

**Test results: ALL 702 PASS**, zero memory leaks (184538/184538 device, 180605/180605 host), 31.6s

**The 14 previously hanging/crashing tests (insert_while_full etc.) ALL PASS:**
- `stdgpu_unordered_map.insert_while_full` - PASS (6ms)
- `stdgpu_unordered_map.insert_multiple_while_full` - PASS (9ms)
- `stdgpu_unordered_map.insert_while_excess_empty` - PASS (4ms)
- `stdgpu_unordered_map.insert_parallel_while_one_free` - PASS (8ms)
- `stdgpu_unordered_map.insert_parallel_while_excess_empty` - PASS (7ms)
- `stdgpu_unordered_map.emplace_parallel_while_one_free` - PASS (8ms)
- `stdgpu_unordered_map.emplace_parallel_while_excess_empty` - PASS (7ms)
- `stdgpu_unordered_set.*` (same 7 tests) - all PASS

**Critical wave_lock_serialize tests still PASS:**
- All 4 `stdgpu_deque.simultaneous_push_*` - PASS (7-12ms)
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (7ms)
- All 8 `insert_range_unique_parallel`/`erase_range_unique_parallel` variants - PASS

The host-threshold of 4096 (threshold for folding on host vs thrust::transform_reduce) fully avoids the single-block reduce hang -- the cap-1 degenerate-table case that previously wedged (size=2) is well below 4096 and now uses thrust::transform + host-fold, bypassing the hung path entirely.

**Verdict:** VALIDATED at 86013a7 -- windows-gfx1201 revalidate -> completed.

## rocPRIM single-block cutoff measured; host-fold threshold made principled (91324fa, 2026-06-22)

The host-fold threshold (transform_reduce_index_host_threshold = 4096) was a round
guess "above" rocPRIM's single-block cutoff, not a measured value. Measured the actual
cutoff on the gfx1201 host so the constant is derived, not magic (answers stotko's
workaround/magic-number review note).

rocPRIM's reduce (include/rocprim/device/device_reduce.hpp:89-97) runs the single-block
path exactly when number_of_blocks = ceil(size / items_per_block) == 1, i.e.
size <= items_per_block = block_size * items_per_thread from
reduce_config_selector<input_type>. items_per_block is the single-block -> multi-block
boundary and depends only on input_type + target arch, not the reduce operator.

Probe (agent_space/rocprim_cutoff/probe.cpp, gitignored): calls rocprim::reduce with
debug_synchronous=true, which prints block_size / items_per_block, for the two element
types valid() reduces -- bool (the logical_and validity checks) and int/index_t
(bitset::count). On gfx1201 (RX 9070 XT, ROCm 7.14 / rocPRIM 4.4.0):

```
input_type=bool: block_size 256, items_per_block 4096, number of blocks 1
input_type=int : block_size 256, items_per_block 4096, number of blocks 1
```

So items_per_block = 256 * 16 = 4096 for both types -> the single-block path is taken
for size <= 4096 and multi-block for size >= 4097. The existing 4096 lands EXACTLY on
the cutoff: host-fold (size <= 4096) covers precisely the single-block sizes and never
folds a larger reduction. The guess was correct, now it is derived.

Change 91324fa is COMMENT-ONLY (value unchanged at 4096; comment now cites the
measurement). moatlib classify = comment-only / arch_independent / inert; advance-head
86013a7 -> 91324fa carried windows-gfx1201 forward (completed, validated_sha 91324fa),
no GPU re-run. linux-gfx1100 / windows-gfx1101 stay at revalidate (validated_sha
22fcf7f) -- they still owe the FUNCTIONAL host-fold (86013a7) revalidation on their own
hosts; the comment delta does not satisfy that. Pushed to fork moat-port (fast-forward
86013a7..91324fa); updates open PR #484.

Note (cross-arch): the constant is shared across HIP arches but only the HANGING arch
needs covering (gfx1201 here; gfx1151 retired). gfx90a/gfx1100 do not hang, so on those
builds host-folding sizes <= 4096 is merely a harmless small-size CPU fold. If a future
rocPRIM bumps the reduce config's items_per_thread above 16 for these types, re-measure
and raise the threshold.
## Review items #1-#6 pushed (5fe849b, 2026-06-23)

Addressed stotko's inline comments on PR #484, on top of #7:
- e1465f1 (#1-#3): wave_lock.h -> execution_detail.h; wave_lock_serialize ->
  warp_convergent_execute; backend impl moved into stdgpu::hip/cuda/openmp with
  STDGPU_BACKEND_NAMESPACE dispatch (mirrors atomic/memory); registered the
  renamed header in the install set (was unregistered). Behavior-preserving.
- 832479c (#4/#5): __ballot(1) -> __activemask() (identical on HIP: activemask
  is defined as __ballot(true)); __lane_id() -> linear threadIdx % warpSize
  (value-identical). Functional codegen change.
- 5fe849b (#6): corrected the LANGUAGE HIP markings' comments. The real reason is
  that these TUs include rocThrust/rocPRIM headers needing the HIP compiler
  (__builtin_amdgcn_wavefrontsize), NOT the -x hip propagation -- proven by an
  experiment: stripping -x hip still fails under g++. Kept the markings (standard
  host-CXX + LANGUAGE HIP pattern, like PyTorch). Comment-only.

gfx90a (wave64): refactor + #4/#5 validated together, 702/702 pass.

>>> gfx1201 (RDNA4, wave32) must revalidate 5fe849b <<<
Functional change (#4/#5) flipped linux-gfx1100, windows-gfx1201, windows-gfx1101
to revalidate. gfx1201 is the wave32 confirmation of the new lane/ballot path.
Refactor and #6 are behavior-preserving; #4/#5 is the part that needs the GPU run.

Inline replies to the 7 stotko threads are drafted but held (pending Jeff).

## Validation 2026-06-23 (windows-gfx1201) -- FULL GPU PASS at 5fe849b

**Platform:** AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32, 32 CUs), ROCm 7.14 (TheRock), Windows 11

**GPU verified:** `HIP_VISIBLE_DEVICES=0 hipInfo.exe` reports gcnArchName=gfx1201, RX 9070 XT (only GPU present; gfx1101 absent from this host at session time).

**Commit under test:** 5fe849b [ROCm] Correct the rationale for the HIP language source markings (head of moat-port; includes 832479c which is the functional __activemask/__threadIdx lane-election change)

**Context:** Revalidation triggered by the 91324fa->5fe849b delta: e1465f1 (wave_lock.h refactor -> execution_detail.h, warp_convergent_execute rename, backend-namespace dispatch), 832479c (__ballot(1) -> __activemask(); __lane_id() -> threadIdx % warpSize), 5fe849b (comment-only). 832479c is the functional codegen change on the wave32 lane-election path, specifically needing gfx1201 RDNA4 confirmation.

**Build command:**
```
ROCM_ROOT="B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel"
cmake -B build-gfx1201-5fe849b -S . -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_BENCHMARKS=OFF -DSTDGPU_BUILD_EXAMPLES=OFF \
  -DCMAKE_C_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++.exe" \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" -DCMAKE_TLS_VERIFY=OFF
cmake --build build-gfx1201-5fe849b --config Release --parallel 64
cp _rocm_sdk_core/bin/{amdhip64_7,amd_comgr,rocm_kpack,hiprtc0714,hiprtc-builtins0714}.dll build-gfx1201-5fe849b/bin/
```

**Build result:** SUCCESS (30/30 targets; benign `--rtlib=compiler-rt` unused warning)

**Test command:**
```
HIP_VISIBLE_DEVICES=0 build-gfx1201-5fe849b/bin/teststdgpu.exe
```

**Test results: ALL 702 PASS**, zero memory leaks (184538/184538 device, 180605/180605 host), 29.4s

**Wave32 lane-election path confirmed (the __activemask/threadIdx change in 832479c):**
- `stdgpu_deque.simultaneous_push_back_and_pop_back` - PASS (8ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_front` - PASS (8ms)
- `stdgpu_deque.simultaneous_push_front_and_pop_back` - PASS (8ms)
- `stdgpu_deque.simultaneous_push_back_and_pop_front` - PASS (8ms)
- `stdgpu_unordered_map.insert_while_full` - PASS (5ms)
- `stdgpu_unordered_map.insert_multiple_while_full` - PASS (8ms)
- `stdgpu_unordered_map.insert_while_excess_empty` - PASS (5ms)
- `stdgpu_unordered_map.insert_parallel_while_one_free` - PASS (9ms)
- `stdgpu_unordered_map.insert_parallel_while_excess_empty` - PASS (8ms)
- `stdgpu_unordered_map.emplace_parallel_while_one_free` - PASS (10ms)
- `stdgpu_unordered_map.emplace_parallel_while_excess_empty` - PASS (9ms)
- `stdgpu_unordered_map.insert_range_unique_parallel` - PASS (17ms)
- `stdgpu_unordered_map.insert_range_unique_parallel_custom_execution_policy` - PASS (16ms)
- `stdgpu_unordered_map.erase_range_unique_parallel` - PASS (20ms)
- `stdgpu_unordered_map.erase_range_unique_parallel_custom_execution_policy` - PASS (20ms)
- `stdgpu_unordered_set.*` (same tests) - all PASS
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (7ms)

No TDR, no GPU wedge, no hangs. __activemask() and threadIdx % warpSize are value-identical to __ballot(1) and __lane_id() on RDNA4/wave32: warp size = 32, __activemask() = 0xffffffff for a full wavefront, consistent with previous behavior.

**Verdict:** VALIDATED at 5fe849b -- windows-gfx1201 revalidate -> completed. Wave32 lane-election path with __activemask/threadIdx confirmed correct on RDNA4 gfx1201.

## Review replies posted + gfx1201 validated (2026-06-23)

All 7 of stotko's inline comments on PR #484 answered (discussion_r3457085990
through r3457086351), each pointing at the implementing commit. gfx1201 (wave32)
validated 5fe849b -> completed.

linux-gfx1100 and windows-gfx1201 both validated at 5fe849b -> completed.
windows-gfx1101 (gone GPU, optional) still at revalidate; not blocking.
gfx90a lead pr-open; gfx1151 blocked.

## Validation 2026-06-23 (linux-gfx1100) -- FULL GPU PASS at 5fe849b

**Platform:** AMD Radeon Pro W7800 48GB (gfx1100), ROCm 7.2.1, wave32
**GPU pinned:** HIP_VISIBLE_DEVICES=0 (35 CUs, 44.984 GiB VRAM)

**Commit under test:** 5fe849b [ROCm] Correct the rationale for the HIP language source markings

**Context:** Revalidation triggered by 22fcf7f->5fe849b delta: classify=mixed, arch_independent=False, inert=False. Delta includes 86013a7 (host-fold for small reductions), 91324fa (comment-only threshold derivation), e1465f1 (wave_lock.h -> execution_detail.h refactor; warp_convergent_execute rename; backend-namespace dispatch), 832479c (__ballot(1)->__activemask(); __lane_id()->threadIdx%warpSize; functional codegen change), and 5fe849b (comment-only LANGUAGE HIP rationale fix). Full GPU revalidation required for the functional codegen change (#4/#5) and host-fold (#86013a7).

**Build command:**
```bash
HIP_VISIBLE_DEVICES=0 cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_EXAMPLES=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF

HIP_VISIBLE_DEVICES=0 cmake --build build -j$(nproc)
```

**Build result:** SUCCESS (100% / 100% targets; clean rebuild from scratch)

**Test command:**
```bash
HIP_VISIBLE_DEVICES=0 /var/lib/jenkins/moat/projects/stdgpu/src/build/bin/teststdgpu
```

**Test results:** ALL 702 PASS, zero memory leaks (184538/184538 device, 180605/180605 host), 62.5s

**Critical tests verified (host-fold fix + __activemask lane-election + original wave_lock_serialize):**
- `stdgpu_unordered_map.insert_while_full` - PASS (3ms)
- `stdgpu_unordered_map.insert_multiple_while_full` - PASS (3ms)
- `stdgpu_unordered_map.insert_while_excess_empty` - PASS (3ms)
- `stdgpu_unordered_map.insert_parallel_while_one_free` - PASS (5ms)
- `stdgpu_unordered_map.insert_parallel_while_excess_empty` - PASS (3ms)
- `stdgpu_unordered_map.emplace_parallel_while_one_free` - PASS (5ms)
- `stdgpu_unordered_map.emplace_parallel_while_excess_empty` - PASS (3ms)
- `stdgpu_unordered_map.insert_range_unique_parallel` - PASS (10ms)
- `stdgpu_unordered_map.insert_range_unique_parallel_custom_execution_policy` - PASS (10ms)
- `stdgpu_unordered_map.erase_range_unique_parallel` - PASS (12ms)
- `stdgpu_unordered_map.erase_range_unique_parallel_custom_execution_policy` - PASS (12ms)
- `stdgpu_unordered_set.*` (same tests) - all PASS
- All 4 `stdgpu_deque.simultaneous_push_*` - PASS (6ms each)
- `stdgpu_vector.simultaneous_push_back_and_pop_back` - PASS (4ms)

**No regression** versus prior validated state: identical 702/702 pass count, identical leak count.

**Verdict:** VALIDATED at 5fe849b -- linux-gfx1100 revalidate -> completed.

## Revalidation attempt 2026-06-24 (windows-gfx1101) -- NOT binary-equivalent, needs GPU run

**Platform:** windows-gfx1101 (AMD Radeon PRO V710, gfx1101, RDNA3, wave32)

**State:** revalidate (validated_sha=22fcf7f, head_sha=5fe849b)

**Binary-equivalence check:** Built 5fe849b fresh for gfx1101 (build-gfx1101-5fe849b, 30/30 targets) and compared `.hip_fat` / `.hipFatB` PE sections against the c563696 build (binary-equiv to 22fcf7f per prior carry-forward record):

| Section | c563696 (=22fcf7f) sha256 | 5fe849b sha256 |
|---------|--------------------------|----------------|
| .hip_fat  | 5f1527d5a1a6df44843a2bd7273ceb99e6b71a731eb35775a99f3410e988b367 | d6d86e74737e1269431a9cb9d4cb71def04254358e79ce16e40516c70a1b8b8f |
| .hipFatB  | 1467b9c681adb7e1856f28c008e86bb69294b65c059b51ddfc088602acab0775 | daaf27d530b3c9645531e0dc514fb73d91630358e2cc6aa2486345d7519f9691 |

**Verdict: NOT binary-equivalent.** The delta 22fcf7f->5fe849b includes functional codegen changes: `__ballot(1)` -> `__activemask()` (832479c), `__lane_id()` -> `threadIdx % warpSize` (832479c), and the host-fold path in numeric_detail.h (86013a7). These produce different device ISA on gfx1101 even though the values are semantically identical on wave32 hardware. A real gfx1101 GPU run is required to carry forward.

**Action needed:** Serialize a real GPU run on the gfx1101 PRO V710 to confirm all 702 tests pass. The build-gfx1101-5fe849b dir and the TheRock DLLs need to be deployed before running. See prior gfx1101 validation recipe (Validation 2026-06-20) for the full procedure.

## PR #484 review fix-round 2026-07-02 (linux-gfx90a) -- stylistic follow-ups, 72687fe

Maintainer stotko approved the direction and left a second batch of review threads (mostly stylistic). Prior session had already implemented threads 0-6 (execution_detail.h rename, backend-namespace dispatch via STDGPU_BACKEND_NAMESPACE, warp_convergent_execute rename, __activemask, lane from threadIdx/warpSize, and the small-reduction host-fold) in commits e1465f1/832479c/86013a7/91324fa/5fe849b. This round addressed the remaining threads 7-18 in one new commit on top (72687fe), no amend.

Changes in 72687fe (5 files, +5/-19):
- Include layering (threads 16-18): deque_detail.cuh / unordered_base_detail.cuh / vector_detail.cuh now `#include <stdgpu/execution.h>` instead of `#include <stdgpu/impl/execution_detail.h>`; execution.h gains `#include <stdgpu/impl/execution_detail.h>` at the bottom (mirrors atomic.cuh/memory.h so the detail header is reached only through its user-facing header).
- Dropped the inline "Wave-serialize to avoid livelock..." comments at all warp_convergent_execute call sites (threads 7-10 deque, 12-13 unordered_base, 14-15 vector).
- Dropped the backend-specific explanation paragraph from the execution_detail.h wrapper doxygen (thread 11); rationale stays in the per-backend hip/cuda/openmp execution headers.

Thread 5 (configure_hip.sh / hip::device flag propagation): stotko accepted the LANGUAGE HIP approach ("fine with me") and asked that the rocThrust host-only/mixed-compiler limitation be raised with the rocThrust team. No code change; replied and registered a MOAT deferral (`deferred.py` id rocthrust-host-mixed-compiler). Thread 5 left UNRESOLVED (open discussion / follow-up owed to the rocThrust team). All other threads (0-4, 6, 7-18) resolved.

Validation on this host (gfx90a, ROCm 7.2.1, wave64):
- HIP backend: rm -rf build; cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DCMAKE_HIP_ARCHITECTURES=gfx90a -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON; cmake --build build -j$(nproc); build/bin/teststdgpu -> 702/702 PASS, 0 leaks (364762/364762 device, 360829/360829 host), 81s.
- OpenMP backend (verifies the new openmp/execution.h + execution_detail dispatch): needed CCCL thrust (host thrust; the only thrust on the host is rocThrust which is HIP-only). Cloned NVIDIA/cccl v2.6.1 to agent_space/cccl (gitignored) and pointed -DTHRUST_INCLUDE_DIR/-DCUB_INCLUDE_DIR/-DLIBCUDACXX_INCLUDE_DIR at it. cmake -B build-omp ... -DSTDGPU_BACKEND=STDGPU_BACKEND_OPENMP -DSTDGPU_BUILD_TESTS=ON; build; build-omp/bin/teststdgpu -> 608/608 PASS, 0 leaks.
- CUDA backend: NOT compile-checked (no nvcc on this host). cuda/execution.cuh is the trivial no-op wrapper mirroring the openmp path that did build/pass.

Re-request review: could NOT be done via API -- the fork author (jeffdaily) has pull-only permission on stotko/stdgpu (permissions.push=false), so POST pulls/484/requested_reviewers returns 404. The inline replies + thread resolutions notify stotko instead.

advance-head 72687fe reclassified linux-gfx1100 and windows-gfx1201 completed->revalidate and left windows-gfx1101 at revalidate (validated_sha 22fcf7f); linux-gfx90a stays pr-open. Device code is byte-identical (only include paths + comments changed), so a codeobj_diff binary-equivalence carry-forward should confirm the followers without a GPU re-run.

## CUDA compile-check 2026-07-02 (linux-gfx90a, nvcc 12.6, compile-only)

**nvcc:** `/opt/conda/envs/cuda/bin/nvcc` (CUDA 12.6.85, V12.6.85)
**Thrust:** CUDA 12.6 toolkit Thrust 2.5.0 at `/opt/conda/envs/cuda/targets/x86_64-linux/include/thrust/`
**Host compiler:** gcc-13 (Ubuntu 13.3.0)
**Arch:** `-DCMAKE_CUDA_ARCHITECTURES=80` (Ampere; no NVIDIA GPU on this host, compile-only)

### CUDA regression found (72687fe) and fixed (9f1c6ef)

Commit 72687fe ("Include user-facing execution.h; drop redundant comments") added an
unconditional `#include <stdgpu/impl/execution_detail.h>` at the bottom of
`src/stdgpu/execution.h`. This introduced a CUDA backend regression: in the CUDA
build, plain `.cpp` files compiled by g++ (not nvcc) transitively include
`execution_detail.h` through the chain `memory.h -> execution.h -> execution_detail.h`.
`execution_detail.h` and `cuda/execution.cuh` (which it includes for the CUDA backend)
both declare functions with `STDGPU_DEVICE_ONLY`, which expands to
`STDGPU_CUDA_DEVICE_ONLY`. That macro is intentionally undefined in g++ context (only
defined by nvcc/clang-cuda). Build failure:

```
error: 'STDGPU_CUDA_DEVICE_ONLY' does not name a type
   84 | #define STDGPU_DEVICE_ONLY STDGPU_DETAIL_CAT3(STDGPU_, STDGPU_BACKEND_MACRO_NAMESPACE, _DEVICE_ONLY)
note: in expansion of macro 'STDGPU_DEVICE_ONLY'
   37 | STDGPU_DEVICE_ONLY void      // execution_detail.h
note: in expansion of macro 'STDGPU_DEVICE_ONLY'
   34 | STDGPU_DEVICE_ONLY void      // cuda/execution.cuh
```

**Fix (9f1c6ef):** Added `#include <stdgpu/platform.h>` to `execution.h` (so that
`STDGPU_BACKEND_OPENMP`'s numeric value 101 is defined before the guard is evaluated)
and changed the unconditional include to a conditional one:

```cpp
#if defined(__CUDACC__) || defined(__HIP__) || STDGPU_BACKEND == STDGPU_BACKEND_OPENMP
    #include <stdgpu/impl/execution_detail.h>
#endif
```

This ensures `execution_detail.h` (and hence `cuda/execution.cuh`) is only pulled in
by device compilers (nvcc / clang-cuda / clang++/HIP) or the OpenMP backend (which has
no device-only qualifiers). CXX files in the CUDA build compiled by g++ no longer see
the device-only declarations. The OpenMP backend is explicitly included because it uses
no device qualifiers and compiles with g++.

### CUDA build result (9f1c6ef)

```bash
cmake -B build-cuda -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_CUDA \
  -DCMAKE_CUDA_COMPILER=/opt/conda/envs/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DSTDGPU_BUILD_TESTS=ON \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/gcc-13

cmake --build build-cuda --parallel $(nproc)
```

**Configure:** Found Thrust 2.5.0 from CUDA toolkit; CUDAToolkit 12.6.85;
user-provided arch 80 accepted.

**Build result: SUCCESS** -- all targets including `teststdgpu` built and linked.

```
[100%] Linking CXX executable ../../bin/teststdgpu
[100%] Built target teststdgpu
```

CUDA `.cu` files compiled cleanly: `cuda/bitset.cu`, `cuda/atomic.cu`, `cuda/memory.cu`,
`cuda/deque.cu`, `cuda/mutex.cu`, `cuda/unordered_set.cu`, `cuda/vector.cu`,
`cuda/unordered_map.cu`. teststdgpu linked (not run -- no NVIDIA GPU).

**CUDA gate verdict: PASS** -- CUDA backend compiles clean with the fix.

Port-specific changes verified on the CUDA side:
- `cuda/execution.cuh` (new file, no-op ITS wrapper): compiles with nvcc, visible to
  CUDA `.cu` TUs, correctly invisible to g++-compiled `.cpp` TUs via the guard.
- `execution_detail.h` STDGPU_BACKEND_NAMESPACE dispatch: included and compiled by nvcc.
- `execution.h` include layering: guarded correctly -- nvcc (CUDA TUs) gets it, g++
  (CXX TUs) does not.

### HIP binary-equivalence check

After confirming CUDA builds, restored HIP build and ran codeobj_diff for the full
5fe849b -> 9f1c6ef range (both 72687fe include-layering and 9f1c6ef guard fix):

```
codeobj_diff build-5fe849b/bin/teststdgpu  build/bin/teststdgpu
-> verdict=identical (exported symbols + device ISA identical, 21 exports)
```

HIP device code is byte-identical before and after both commits. The fix touches only
the include structure of `execution.h`; HIP builds see `execution_detail.h` unchanged
(the guard evaluates TRUE for HIP via `__HIP__`).

linux-gfx1100, windows-gfx1201, windows-gfx1101 carried forward to 9f1c6ef
(binary-equiv, no GPU re-run needed). linux-gfx90a stays pr-open.

## PR #484 review fix-round 2026-07-06 (linux-gfx90a) -- IS_DEVICE_COMPILED guard + .cuh rename, a0c404b

stotko left a COMMENTED review with 3 unresolved threads (final cleanup before the PR is ready; he will handle the unrelated Windows build failures himself). Addressed all three in one new commit on top, a0c404b (no amend):

- Thread PRRT_kwDODBUnW86OQXQ9 (comment 3521365608, execution.h:101): replaced our hand-rolled guard `#if defined(__CUDACC__) || defined(__HIP__) || STDGPU_BACKEND == STDGPU_BACKEND_OPENMP` with the existing `#if STDGPU_DETAIL_IS_DEVICE_COMPILED` helper from platform.h. Confirmed it covers all backends: platform.h expands it to `STDGPU_<NS>_IS_DEVICE_COMPILED`, which is 1 only under the device compiler for CUDA/HIP (nvcc/cudaclang, hipclang) and ALWAYS 1 for OpenMP (openmp/platform.h line 50). So OpenMP CXX TUs still pull the detail header, exactly as before.
- Thread PRRT_kwDODBUnW86OQZdk (comment 3521377559, execution.h:102): git mv impl/execution_detail.h -> impl/execution_detail.cuh (include-guard STDGPU_EXECUTION_DETAIL_H kept, matching sibling .cuh convention), updated the include in execution.h and the FILE_SET entry in src/stdgpu/CMakeLists.txt, and shortened the explanatory comment above the conditional include.
- Thread PRRT_kwDODBUnW86LA7Zh (configure_hip.sh / hip::device, examples/CMakeLists.txt:24): already answered by jeffdaily on 2026-07-02 (comment 3515395106); stotko had said "fine with me" in his 06-30 comment and only asked that the rocThrust host-only/mixed-compiler limitation be raised upstream. Registered as MOAT deferral `rocthrust-host-mixed-compiler`. No code change this round.

Also fixed a clang-format include-sort in unordered_base_detail.cuh (the `#include <stdgpu/execution.h>` added last round needed to sort before functional.h). clang-format clean across all PR-touched files (AMD clang-format 22.0.0, stdgpu .clang-format).

Validation on this host (gfx90a, ROCm 7.2.1, wave64), all three with `-DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON`:
- HIP gfx90a: rm -rf build; cmake -B build ... -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DCMAKE_HIP_ARCHITECTURES=gfx90a -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON; build; build/bin/teststdgpu -> 702/702 PASS, 0 leaks (364762/364762 device, 360829/360829 host), 80s.
- CUDA (nvcc 12.6, compile-only): cmake -B build-cuda ... -DSTDGPU_BACKEND=STDGPU_BACKEND_CUDA -DCMAKE_CUDA_COMPILER=/opt/conda/envs/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=70; build -> 100% builds+links, including the g++-compiled host CXX TUs (memory.cpp, iterator.cpp, numeric.cpp, ranges.cpp, contract.cpp) that the guard/rename touch. CUDA path preserved.
- OpenMP: cmake -B build-omp ... -DSTDGPU_BACKEND=STDGPU_BACKEND_OPENMP (CCCL thrust from agent_space/cccl); build -> 100%; build-omp/bin/teststdgpu -> 608/608 PASS, 0 leaks.

Binary-equivalence carry-forward: built 9f1c6ef in a worktree and ran `codeobj_diff .../9f1c6ef/build/bin/teststdgpu build/bin/teststdgpu` -> verdict=identical (exported symbols + device ISA identical, 21 exports). The guard swap + file rename are compile-front-end only; device ISA is byte-identical. advance-head a0c404b flipped linux-gfx1100/windows-gfx1201/windows-gfx1101 completed->revalidate; carried all three forward to a0c404b (binary-equiv, no GPU re-run). linux-gfx90a stays pr-open; windows-gfx1151 stays blocked (platform fault).

Upstream posting DEFERRED to Jeff (orchestrator constraint: no upstream-visible actions this round). Did NOT post the 3 inline replies, did NOT resolve threads, did NOT re-request review. Draft reply text returned to the orchestrator for Jeff to review/post. Re-request review would 404 as before (jeffdaily has pull-only permission on stotko/stdgpu).

## Validation 2026-08-09 (linux-gfx90a) -- REVALIDATE, PR #484 already merged upstream

**Platform:** AMD Instinct MI250X (gfx90a), ROCm 7.2.1 (HIP 7.2.53211), wave64
**GPU pinned:** `HIP_VISIBLE_DEVICES=3` (confirmed via a small hipGetDeviceProperties probe: exactly one device visible, `gcnArchName=gfx90a:sramecc+:xnack-`, AMD Instinct MI250X / MI250)

**Context / head_sha discrepancy found:** `status.json` recorded `validated_sha=c563696e805cdfff1ce92e851061a1eee877e54c` and `head_sha=a0c404b71a19872c4d175f931378b74a682e3f09`. Neither sha resolves to any git object in a fresh clone of the fork (`AMD-Ecosystem/stdgpu`, all branches fetched), nor in upstream `stotko/stdgpu` (also fetched). `moatlib.py classify` reported `class=mixed arch_independent=False` via its safe fallback after `git diff` failed with `fatal: bad object c563696e...`.

Root cause (established, not guessed): upstream PR #484 was merged 2026-07-08 (`pr_state: merged`, `pr_merged_at: 2026-08-06` in this record -- note the PR itself actually merged 2026-07-08 per `gh api repos/stotko/stdgpu/pulls/484`, well before this record's `pr_merged_at` timestamp was written; that field is stale too). `gh api repos/stotko/stdgpu/pulls/484 --jq '.head.sha'` returns `5e660960902821dbcb3b370b3e0cd2c66959bdea`, which IS present in the fork clone as the actual current tip of `moat-port`, with commit message `[ROCm] Use IS_DEVICE_COMPILED guard; rename execution_detail.cuh` -- word-for-word the commit notes.md called "a0c404b" in the 2026-07-06 fix-round entry above. The branch was evidently rebased onto an updated `master` (upstream picked up new commits like `General: Add support for CUDA 13.1`, `cmake: Update support for CMake 4.2`, etc. in between) after that session wrote its local hash into notes.md, and `advance_head` was never re-run with the real pushed sha -- so `head_sha` (and, going further back, `validated_sha`) in `status.json` are phantom values from before that rebase. This affects `linux-gfx1100`, `windows-gfx1201`, and `windows-gfx1101` too (all recorded `completed` at the same phantom `a0c404b`) -- flagged here, not fixed project-wide (see below). Promoted this fault class to the `cuda-to-rocm` skill (`references/validation.md`, "A recorded head_sha that resolves to no git object anywhere").

**Action taken:** validated against the actual, real, resolvable fork tip `5e66096` (content-identical to what the record calls `a0c404b`), rather than trying to `git checkout` a sha that does not exist. Did NOT run `moatlib.py advance-head` (that would reclassify every other `completed` platform's delta against the same unresolvable old sha and could flip `linux-gfx1100`/`windows-gfx1201`/`windows-gfx1101` to `revalidate` on a bookkeeping bug rather than a real behavior change -- out of scope for a single-arch validator; left for a maintainer/later session to decide).

**Build command:**
```bash
git clone --branch moat-port https://github.com/AMD-Ecosystem/stdgpu projects/stdgpu/src
cd projects/stdgpu/src   # HEAD = 5e66096 (real tip; status.json head_sha a0c404b is phantom, see above)
HIP_VISIBLE_DEVICES=3 cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DSTDGPU_BUILD_EXAMPLES=ON \
  -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF
HIP_VISIBLE_DEVICES=3 cmake --build build --config Release --parallel $(nproc)
```
**Build result:** SUCCESS, 100% targets (`libstdgpu.a`, all 9 examples, `teststdgpu`).

**Test command:**
```bash
HIP_VISIBLE_DEVICES=3 build/bin/teststdgpu
```
**Test results:** ALL 702 tests PASS on two separate full runs (71.4s and 80.0s), zero memory leaks both times (364762/364762 device, 360829/360829 host). Deterministic.

Spot-checked the historically-fragile classes (wave_lock_serialize contention + the valid()-reduction fix), all PASS: `stdgpu_deque.simultaneous_push_{back_and_pop_back,front_and_pop_front,front_and_pop_back,back_and_pop_front}`, `stdgpu_vector.simultaneous_push_back_and_pop_back`, `stdgpu_unordered_{map,set}.{insert_while_full,insert_multiple_while_full,insert_while_excess_empty,insert_parallel_while_one_free,insert_parallel_while_excess_empty,emplace_parallel_while_one_free,emplace_parallel_while_excess_empty,insert_range_unique_parallel(_custom_execution_policy),erase_range_unique_parallel(_custom_execution_policy)}`.

**CUDA no-regression gate:** last recorded 2026-07-02 at commit `9f1c6ef` (pre-`a0c404b`/`5e66096`); the current head touches `execution.h`/`execution_detail.h` again (the exact files involved in that prior CUDA regression), so re-ran at the current real tip.
```bash
cmake -B build-cuda -S . -DCMAKE_BUILD_TYPE=Release \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_CUDA \
  -DCMAKE_CUDA_COMPILER=/opt/conda/envs/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DSTDGPU_BUILD_TESTS=ON \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/gcc-13
cmake --build build-cuda --parallel $(nproc)
```
**Result:** SUCCESS, 100% targets including `teststdgpu` linked (nvcc 12.8.93, gcc-13, `-DCMAKE_CUDA_ARCHITECTURES=80` pinned since this host has no NVIDIA GPU; compile+link only, not run). No regression from the IS_DEVICE_COMPILED guard / `.cuh` rename change.

**Jargon:** `python3 utils/jargon.py --port stdgpu` -> clean (needed a local `master` branch tracking `origin/master` in the fresh clone first, since the tool diffs local branch names).

**Documentation:** ROCm/HIP build already documented in the project's own house style at `docs/getting_started/building_from_source.md` (HIP tab alongside the CUDA tab, README backend list) -- not new this round, confirmed present.

**Working tree:** clean (only untracked `build/`, `build-cuda/`; no tracked modifications) -- integrity gate satisfied.

**Verdict:** VALIDATED at the real fork tip 5e66096 -- linux-gfx90a revalidate -> completed. `set-state` will stamp `validated_sha` from the current (phantom) `head_sha` field for consistency with the other already-`completed` platforms' records; see the head_sha discrepancy section above for what to fix and how, next time anyone touches this project's `status.json`.

Wall-clock: HIP build ~2 min, test suite 2x ~76s, CUDA compile-check build ~2 min. Well under budget.

## Record correction 2026-12-01 (checkup session, jeff's ruling)

head_sha was a0c404b71a19, a pre-rebase copy of the same 10 ROCm commits; the branch was rebased onto newer master as 5e660960 (same commit series, two more upstream commits underneath), which is what stotko/stdgpu#484 shipped and what moat-port holds. jeff ruled to correct the record: `advance-head stdgpu 5e660960...`. Upstream squash-merged #484 as 22599cfd, whose tree equals 5e660960's (c1f863d13b56); `accept-squash` recorded it as published_sha. No follow-up work exists. Platforms owe revalidation at 5e660960 because the old head cannot be classified against.

## Review 2026-12-01 (linux-gfx90a, delta-ported after the record correction)

Scope: the old head a0c404b7 does not exist in any clone, so `git diff <reviewed_sha>...HEAD` is impossible. Reviewed instead what changed between the series as recorded and as shipped, plus a full fault-class sweep of the ROCm diff at 5e660960.

```bash
git -C projects/stdgpu/src fetch upstream   # https://github.com/stotko/stdgpu
git rev-parse 5e660960^{tree} 22599cfd^{tree}   # both c1f863d13b560243600b6636eea8c4ce0e6f50c6
git log --format='%h %p %s' -1 22599cfd         # parent be34e483 (squash of #484)
git log --oneline 0bebd1f5..5e660960            # 2 upstream commits + 10 [ROCm] commits
git diff --name-only 0bebd1f5 be34e483 | sort > up; git diff --name-only be34e483 5e660960 | sort > rocm; comm -12 up rocm   # empty
python3 utils/jargon.py --port stdgpu           # clean
```

- Tree identity: 5e660960 and upstream squash 22599cfd have the same tree (c1f863d1), and 22599cfd's parent is be34e483, so `git diff be34e483 5e660960` is exactly what upstream merged (15 files, +494/-136).
- The two upstream commits under the rebase touch nothing the port depends on: be34e483 (dependabot) bumps actions/checkout and codecov-action 6->7 in `.github/workflows/{coverage,docs,lint,tests}.yml`; 2bfbc513 makes `-Dthrust_ROOT` absolute in six `tools/backend/*openmp*.sh` scripts. The file sets of the upstream range and the ROCm series are disjoint, and the port uses neither file group (the HIP build and tests go through CMake directly).
- Fault-class sweep of the ROCm diff, no findings: `hip/execution.h` `warp_convergent_execute` uses the 64-bit `__activemask()`, `__ffsll` and `1ull << elected`, correct on wave32 and wave64, and derives the lane from the linear thread id modulo `warpSize` (no literal 32); the CUDA and OpenMP backends are passthroughs; `execution.h` includes `execution_detail.cuh` only under `STDGPU_DETAIL_IS_DEVICE_COMPILED`, which is 0 for g++ TUs in the CUDA build and always 1 for OpenMP, so the CUDA host-TU regression fixed in the 2026-07-02 round stays fixed; the `numeric_detail.h` host fold is `STDGPU_BACKEND_HIP`-guarded and device-policy-only, and its `device_vector` is fully written by `thrust::transform` before it is read; `LANGUAGE HIP` markings are guarded on `STDGPU_BACKEND_HIP`.
- Commit hygiene (not actionable): two intermediate titles exceed 72 chars (178879c, 74; 07529ae, 73). Upstream squash-merged the series as 22599cfd (71 chars), so neither title reached upstream history, and the PR is merged with moat-port frozen.

Verdict: review-passed at 5e660960.

## Validation 2026-12-01 (linux-gfx90a) -- REVALIDATE at 5e660960 after the record correction

**Platform:** AMD Instinct MI250X / MI250, `gfx90a:sramecc+:xnack-`, warp size 64, 104 CUs (from teststdgpu's device banner). `HIP_VISIBLE_DEVICES=3` (dispatcher pin, kept); `amd-smi process -g 3` showed no other process before the runs.
**Toolchain:** ROCm 10.1.0 from the pip-installed SDK in the image venv (`rocm-sdk path --root` = `.../site-packages/_rocm_sdk_devel`; there is no `/opt/rocm` on this host), HIP 7.16.26385, HIP compiler Clang 24.0.0, CMake 3.31.6. Earlier gfx90a entries were on ROCm 7.2.1; this is the first stdgpu run on ROCm 10.1.
**Source:** fresh clone of `AMD-Ecosystem/stdgpu`, detached at `5e660960902821dbcb3b370b3e0cd2c66959bdea` (= head_sha); `git status --porcelain` empty after the build.

```bash
export ROCM_PATH=$(rocm-sdk path --root)
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DSTDGPU_BUILD_EXAMPLES=ON -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF -DCMAKE_PREFIX_PATH=$ROCM_PATH
cmake --build build --config Release --parallel 64
ulimit -c 0
build/bin/teststdgpu    # run twice
```

**Build:** SUCCESS, all targets (libstdgpu.a, 11 examples, teststdgpu), 758 s wall. Nearly all of it is the device LTO link (`ld.lld --lto-CGO3`) of the unordered_set / unordered_map TUs, about 10 minutes each under Clang 24. The ROCm 7.2.1 builds took about 2 minutes, so this is a compile-time regression in the newer toolchain, not a port defect.
**Tests:** 702/702 PASS on both runs (84.0 s and 82.2 s), 0 FAILED, 0 leaks on both (device 364762/364762, host 360829/360829). The 13 contention tests that used to hang (`simultaneous_push*`, `insert_range_unique_parallel*`, `erase_range_unique_parallel*`) all report OK.
**CUDA compile gate:** not run. This host has no nvcc (`which nvcc` finds nothing, and there is no `/opt/conda`). The last CUDA compile at this exact tree is the 2026-08-09 entry (nvcc 12.8.93, arch 80, built at 5e66096), so the gate is already recorded at this head.
**Jargon:** `python3 utils/jargon.py --port stdgpu` clean. **Docs:** the HIP build is documented in `docs/getting_started/building_from_source.md` (shipped upstream).

**Verdict:** linux-gfx90a completed at 5e660960. This satisfies the wave64 gate.

### Still owed at 5e660960

- **wave32: linux-gfx1100.** Its completion is at the old head a0c404b7 (carried forward), so it needs a real run at 5e660960. That run is the only way to satisfy wave32.
- **windows gate.** windows-gfx1101 and windows-gfx1201 are completed only at the old head, and both are listed `[offline]` in `config/arches.toml`. Offline status only excuses a revalidation while the gates they carry are satisfied by an online platform at head. Nothing online satisfies the windows gate at 5e660960, so it stays unproven. The only Windows hardware online is the gfx1151 laptop, and stdgpu's contention tests hang there: that is the known low-CU starvation fault (see the windows-gfx1151 entries and `gfx1151-spinlock-its-analysis.md`). Two ways forward, and jeff has to pick one: (a) a laptop run that excludes the contention tests (`--gtest_filter=-*simultaneous_push*:*_parallel*:*while_full*:*while_one_free*:*while_excess_empty*`, with the exact list confirmed on the laptop) and records the excluded set, or (b) a windows waiver ruling. An agent may not waive the gate.

## Validation 2026-12-01 (linux-gfx1100) -- VALIDATION FAILED at 5e660960: wave32 livelock in one contention test

**Platform:** AMD Radeon Pro W7800 48GB, gfx1100, warp size 32, 35 CUs. `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept). Note: HIP device index 1 under this pin is PCI `0000:46:00.0`, which `amd-smi` numbers GPU 3 (checked with `hipDeviceGetPCIBusId` against `amd-smi list`). The HIP and amd-smi orderings differ, so check the amd-smi index by BDF before reading its metrics.
**Toolchain:** ROCm 10.1.0 (pip-installed SDK, `rocm-sdk path --root`), HIP 7.16.26385, HIP compiler Clang 24.0.0, GNU 13.3.0 host, CMake 3.31.6. The earlier gfx1100 passes (2026-06-08, 2026-06-23 at 5fe849b) were on ROCm 7.2.1.
**Source:** fresh clone of `AMD-Ecosystem/stdgpu` at `projects/stdgpu/src`, detached at `5e660960902821dbcb3b370b3e0cd2c66959bdea` (= head_sha); no tracked modifications.

```bash
export ROCM_PATH=$(rocm-sdk path --root)
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTDGPU_BUILD_EXAMPLES=ON -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF -DCMAKE_PREFIX_PATH=$ROCM_PATH
cmake --build build --config Release --parallel 32
ulimit -c 0
timeout --signal=TERM --kill-after=30 900 build/bin/teststdgpu                     # full suite, runs 1 and 2
timeout --signal=TERM --kill-after=30 300 build/bin/teststdgpu --gtest_filter=stdgpu_vector.simultaneous_push_back_and_pop_back
timeout --signal=TERM --kill-after=30 900 build/bin/teststdgpu --gtest_filter=-stdgpu_vector.simultaneous_push_back_and_pop_back
```

**Build:** SUCCESS, all targets, 191 s (no 10-minute LTO link on gfx1100, unlike gfx90a under the same toolchain).

**Tests:**
- Full run 1: timeout (exit 124) at 900 s. 684 tests OK, 0 failed, then `[ RUN ] stdgpu_vector.simultaneous_push_back_and_pop_back` never returned.
- Full run 2: same, 684 OK, stuck in the same test. This run was stopped when the harness shell expired, about a minute into the hang, so it reproduces the hang but was not timed to 900 s.
- That test alone: hangs until the 300 s timeout (exit 124). The hang is deterministic and needs no other test.
- Every other test (`--gtest_filter=-stdgpu_vector.simultaneous_push_back_and_pop_back`): **701/701 PASS**, 47.3 s, 0 leaks (device 184529/184529, host 180604/180604). All other contention tests pass, including `stdgpu_deque.simultaneous_push_*` (4), `stdgpu_unordered_{map,set}.*_parallel*` and `*while_full*`.

**Not contention:** while the test hung, the pinned card (BDF 46:00.0) showed 100% GFX activity, exactly one KFD process (about 252 MB VRAM, CU occupancy 8; the only process in this container with `/dev/kfd` open was our `teststdgpu`), and the host thread spinning at about 112% CPU in the synchronize wait. A device-side livelock, alone on the GPU.

**Reading:** the same source passed this test on gfx1100 under ROCm 7.2.1 (5fe849b, 4 ms; a0c404b was binary-identical to 9f1c6ef on gfx90a, and 5e660960 has the same tree content as a0c404b), and the same commit passes on gfx90a (wave64) under ROCm 10.1. So the hang is wave32 + the newer toolchain. The test runs `vector::push_back` then `vector::pop_back` on every thread (N=100000). `pop_back` spins inside `warp_convergent_execute` (`src/stdgpu/impl/vector_detail.cuh:259`) until its slot is occupied, which depends on a `push_back` from another lane or wave. This is the class the gfx1151 ITS analysis describes (`gfx1151-spinlock-its-analysis.md`): lane serialization that depends on how the compiler structures the reconvergence of the `while (active)` election loop in `src/stdgpu/hip/execution.h`. A Clang 24 codegen change on gfx11 could plausibly break it again. Not root-caused here (validator stop discipline). The porter's next steps: dump the gfx1100 ISA of the `for_each_index` kernel for this functor under ROCm 10.1 and compare the election loop with a ROCm 7.x build. Also check whether the hang follows the toolchain or the code by building with an older ROCm.

**Toolchain discriminator not run:** the AMD gfx110X wheel index (`https://repo.amd.com/rocm/whl/gfx110X-all/`) offers `rocm` 7.11.0 through 7.13.0 (no 7.2.1). Installing 7.11.0 into a private venv under the job directory was refused by the host's fleet guard, which judged it a change to the shared Python environment because the venv was created from the image Python. A job with its own build venv, or a host with ROCm 7.x installed, can run this.

**Jargon:** `python3 utils/jargon.py --port stdgpu` clean. **Docs:** HIP build documented in `docs/getting_started/building_from_source.md`. **CUDA gate:** not rerun (already recorded at this tree, 2026-08-09).

**Verdict:** linux-gfx1100 validation-failed at 5e660960. The wave32 gate stays unsatisfied. Upstream PR #484 is merged and moat-port is frozen, so a fix needs a person's decision on how to deliver it (a follow-up upstream PR or a fork-only change).

## Diagnosis 2026-12-01 (linux-gfx1100): vector push/pop livelock

Requested by jeff after the 2026-12-01 linux-gfx1100 validation failure. Diagnosis only: no platform state changed, nothing pushed to the fork, nothing committed in the fork clone. AMD Radeon Pro W7800 48GB, gfx1100, wave32, 35 CUs, `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept). Every GPU run used `ulimit -c 0` and a `timeout`, one GPU process at a time. Source: fork clone at `5e660960902821dbcb3b370b3e0cd2c66959bdea` (= head_sha).

### Summary

- **The hang follows the compiler, not the runtime.** At 5e660960 the test passes when built with ROCm 7.11.0 (AMD clang 22) and hangs when built with the 10.1.0a20260822 nightly (clang 23) or ROCm 10.1.0 (clang 24). That holds on either HIP runtime.
- **It is not a compiler defect.** The vector/deque push and pop retry loops depend on forward-progress properties that HIP does not guarantee. A standalone kernel with the same protocol livelocks under all three compilers, clang 22 included. The newer compilers only change timing enough to make stdgpu's own kernel hang every time.
- **Two separate hazards, and both need fixing.**
  - (a) Lock starvation: a thread whose slot is not ready still takes the slot lock to check it, then releases and re-takes it back to back, which can shut out the one thread that would make the slot ready.
  - (b) Lane serialization: `warp_convergent_execute` runs each lane's whole retry loop to completion before the next lane starts, so a lane waiting on another thread blocks every later lane of its wavefront.
- **Fix B passes; fix A does not.**
  - Fix A (test-before-lock only) still hangs 3/3 under clang 24.
  - Fix B (test-before-lock plus one attempt per lane per iteration, with a wavefront-uniform loop exit) passes under clang 24: the full teststdgpu 702/702 twice and the test 20/20.
  - Fix B's cost: clang 24 build time goes from 183 s to 1710 s (see below).
- **No ROCm compiler issue draft (task 4).** The evidence does not show a compiler defect. The compile-time blowup might deserve one once reduced; that reduction was not done.

### Toolchains (installed under the job directory, not the image)

Installed with `"$FLEET_VENV/bin/pip" install --target <jobdir>/tc/<name> --index-url <index> 'rocm[libraries,devel]==<ver>'` (plus `rocm-sdk-device-gfx1100==<ver>` for the multi-arch nightly index), then `PYTHONPATH=<target> python3 -S -m rocm_sdk init` to expand the devel tree. The ROCm 10.1.0 release is the image's own SDK.

| Name | Index | ROCm | HIP runtime | Compiler |
|---|---|---|---|---|
| r7.11 | `https://repo.amd.com/rocm/whl/gfx110X-all/` (oldest 7.x there; no 7.2.x on any gfx110X index) | 7.11.0 | 7.2.53150 | AMD clang 22.0.0git (llvm-project 4adeabb0862e) |
| r10.1n | `https://rocm.nightlies.amd.com/whl-multi-arch/` (newest nightly on any index; the gfx110X-all nightly index stops at 7.14.0a20260612) | 10.1.0a20260822 | 7.16.26332 | AMD clang 23.0.0git (0bace1908348) |
| r10.1 | image SDK | 10.1.0 | 7.16.26385 | AMD clang 24.0.0git (d6f6cb691863) |

Build (teststdgpu target only). For the pip-target toolchains, CMake's `hip-config.cmake` fails with `Unexpected HIP_PLATFORM:` unless `HIP_PLATFORM=amd` is exported:

```bash
export HIP_PLATFORM=amd ROCM_PATH=<root> PATH=<root>/bin:<root>/lib/llvm/bin:$PATH LD_LIBRARY_PATH=<root>/lib
cmake -B <bld> -S src -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTDGPU_BUILD_EXAMPLES=OFF -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF -DCMAKE_PREFIX_PATH=<root> -DCMAKE_HIP_COMPILER=<root>/lib/llvm/bin/clang++
cmake --build <bld> --parallel 16 --target teststdgpu
ulimit -c 0
LD_LIBRARY_PATH=<runtime root>/lib timeout --signal=TERM --kill-after=15 120 <bld>/bin/teststdgpu \
  --gtest_filter=stdgpu_vector.simultaneous_push_back_and_pop_back
```

Build times: r7.11 141 s, r10.1n 186 s, r10.1 184 s.

### Task 1: toolchain bisect at 5e660960 (one test, 120 s timeout)

| Binary built with | Runtime | Result |
|---|---|---|
| r7.11 (clang 22) | 7.11.0 | PASS, 70 ms; then 10/10 more runs PASS (66-70 ms) |
| r7.11 (clang 22) | 10.1.0 | PASS, 66 ms |
| r10.1n (clang 23) | 10.1.0a20260822 | HANG (exit 124 at 120 s) |
| r10.1 (clang 24) | 10.1.0 | HANG (exit 124 at 120 s) |
| r10.1 (clang 24) | 7.11.0 | HANG (exit 124 at 120 s) |

The compiler decides: a clang 22 binary passes on the 10.1 runtime, and a clang 24 binary hangs on the 7.11 runtime. The rocThrust/rocPRIM headers also differ between the SDKs (Thrust 200805_400200 vs 400700), so "compiler" here means the compiler plus its bundled headers. The kernel ISA comparison below is what points at the compiler side.

### Task 2: device ISA and live hang state

Device assembly of `tests/stdgpu/hip/vector.hip` came from each build's exact compile command, with `-o ... -c` replaced by `--cuda-device-only -S`. The kernel is `thrust::...::__parallel_for::kernel<256u, for_each_f<counting_iterator<int>, wrapped_function<simultaneous_push_back_and_pop_back_vector<int>>>>`. It is about 49k lines because every stdgpu `printf` is inlined as hostcall code.

- **Election loop** (`warp_convergent_execute`, src/stdgpu/hip/execution.h): structurally identical in clang 22 and clang 24. `active` starts as `exec`. The loop header is `s_ctz_i32_b64` + `v_cmp_eq_u32 elected, lane` + `s_and_saveexec`, and the latch is `s_and_not1_b64 active, active, 1<<elected` / `s_cmp_eq_u64 active, 0`. Both compilers also keep a mask of lanes already elected (`s_or_b32 sN, vcc_lo, sN` / `s_xor_b32 s, sN, -1`), which equals the source semantics. **No change in reconvergence or loop structure.**
- **Pop retry loop** (vector_detail.cuh:259 path): same in both compilers. The elected lane runs `global_atomic_or_b32 ... glc` (try_lock), an occupancy `flat_load_b32 ... glc dlc`, and `global_atomic_and_b32` (unlock) **inside** the loop, so the unlock is not sunk past the loop exit.
- **Push retry loop**: clang 22 moves the successful critical section (store, `_occupied.set`, unlock) after the inner retry-loop exit, as in `gfx1151-spinlock-its-analysis.md`. That is harmless here because only the elected lane is active. No difference in the election loop explains the hang.

**Live hang state (rocgdb, ROCm 10.1 SDK).** I ran the clang 24 test under `rocgdb -batch`, sent SIGINT after 20 s, and listed waves. `ptrace_scope=1` rules out attaching, so the test has to start under rocgdb.
- About 186-260 waves remain of the 391 workgroups x 8 waves. All are in workgroups 136-390, and every one has **exactly one active lane** (`$exec` has a single bit set), so all of them are inside a serialized election body.
- They split between the push retry loop and the pop retry loop.
- In one probe (lock base inferred from the two bitset pointers the waves hold): every one of about 104 push waves was spinning on a slot whose lock bit read set, and the about 127 pop waves were spread across the occupancy check and the critical section.
- I did not finish mapping every PC to registers, so I can't name which lane holds those locks. The probe script is not kept (container-local).

### Standalone reproducer (no stdgpu, source below)

Each thread pushes one value (`p = atomicAdd(size, 1)`) and pops one (`q = atomicSub(size, 1) - 1`). The pop spins until slot q is occupied, and slot locks and occupancy live in 32-bit bitsets, as in stdgpu. n = 100000, 256 threads per block, 15 s or 10 s watchdog per kernel, `-O3 --offload-arch=gfx1100`. Variants:
- **v0:** the stdgpu HIP helper (lane-serialized whole retry loop).
- **v1:** a plain per-lane retry loop (the upstream CUDA shape).
- **v2:** one attempt per lane per iteration, `while (__any(!done))`.
- **TTAS:** checks occupancy before `try_lock`.

| Variant | clang 22 | clang 23 | clang 24 |
|---|---|---|---|
| v0 | HANG at rep 19 | HANG at rep 130 | 300/300 PASS (hung at rep 0 in an earlier 1-rep run) |
| v1 | HANG at rep 0 | HANG at rep 0 | HANG at rep 0 |
| v2 | HANG at rep 76 | 300/300 PASS (hung at rep 40 in an earlier run) | 300/300 PASS (hung at rep 15 in an earlier run) |
| v0 + TTAS | 300/300 PASS | 300/300 PASS | 300/300 PASS |
| v1 + TTAS | HANG at rep 0 | HANG at rep 0 | HANG at rep 0 |
| v2 + TTAS | 300/300 PASS | 300/300 PASS | 300/300 PASS |

- v0 + TTAS and v2 + TTAS (clang 24) also pass 200/200 with 0, 16, 32 and 64 KiB of dynamic LDS per block (lower occupancy).
- At n = 1000 and n = 10000, v2 passes 200/200.
- The plain variants hang intermittently on every compiler, so the protocol itself is fragile on all of them.

**v2 hang, traced** (per-thread phase and slot numbers in host-coherent memory):
- 96 threads were stuck pushing and 96 stuck popping, on **the same 96 slots** (three 32-bit lock/occupancy words, three wavefronts on each side).
- A push needs its slot empty and a pop needs it full, so both cannot be truly waiting. The waiting side keeps taking the lock to look and starves the other. That is hazard (a).
- Reading the occupancy bit before `try_lock` means a waiting thread never holds the lock, which removes it in the reproducer.
- v1 (no serialization) still hangs, because the compiler moves the critical section past the per-lane loop exit (the gfx1151 class A mechanism).

### Task 3: fixes tried in stdgpu (clang 24, ROCm 10.1.0, gfx1100)

- **Fix A, test-before-lock only:** 6 one-line changes in vector_detail.cuh and deque_detail.cuh, e.g. `if (occupied(pop_position) && _locks[pop_position].try_lock())`. Built in 192 s. The test **still hangs: 3/3 runs exit 124 at 120 s.** Hazard (a) alone does not explain stdgpu's hang.
- **Fix B (proposed), diff below.** A new `warp_convergent_retry(attempt)` helper in each backend. HIP: `bool done = false; while (__any(!done)) { if (!done) done = attempt(); }`. CUDA and OpenMP: `while (!attempt()) {}`. The six vector/deque retry loops become single attempts that return their success flag, plus test-before-lock. Whitespace-insensitive size: 6 files, +80/-30. The unordered_map/unordered_set `insert`/`erase` loops keep `warp_convergent_execute`: their retry waits only on a lock held for one critical section, never on another thread's future push or pop. They still use the vector push/pop for their excess list, so they get the fix through it.
  - Build: 1710 s against 183 s for unmodified 5e660960 on the same host. The unordered_map/unordered_set test TUs (which instantiate vector push/pop for the excess list) each took about 25 minutes of single-threaded clang; the cause is not investigated.
  - `stdgpu_vector.simultaneous_push_back_and_pop_back` x20: **20/20 PASS**, 56-59 ms each (0.17 s wall).
  - Full `teststdgpu` x2: **702/702 PASS both runs** (43 s, 44 s), 0 leaks (device 184538/184538, host 180605/180605). All 54 `simultaneous*` / `*parallel*` tests OK.

Why fix B is correct by the HIP model on both wave widths:
- HIP gives lanes of one wavefront no independent forward progress, and atomics give no fairness. The only property relied on is that resident wavefronts keep making progress relative to each other, which the upstream CUDA design already needs between warps.
- With one attempt per lane per iteration and a uniform exit, a lane that waits never blocks another lane of its wavefront, so every wait-for edge points to a different wavefront.
- On each slot, push and pop claims alternate (they come from crossings of `_size`). So an incomplete operation is always enabled: the next push when the slot is empty, the next pop when it is full. Every claimed operation belongs to a thread already past its `_size` update, so there is no cycle.
- Test-before-lock means the only lock takers are threads whose condition currently holds, and each finishes in one critical section, so a waiter cannot starve the thread it waits for.
- Nothing depends on the wavefront width (`__any` covers the whole wavefront on wave32 and wave64), and CUDA and OpenMP keep their plain loops.

The current helper (v0) is not correct by that model. A lane that waits on a push or pop from another wavefront blocks all later lanes of its own wavefront, and those lanes can be the ones other wavefronts wait for. Whether a cycle forms is a matter of timing, which is why the result depends on the compiler.

Not done for fix B, all owed before it could ship:
- CUDA compile with real nvcc (mi355 host).
- A wave64 run (linux-gfx90a).
- A clang 22 (ROCm 7.x) build and run.
- An OpenMP backend compile.
- A look at the compile-time regression (`-ftime-report` on unordered_map.hip).
- A clang-format pass; the reindented printf continuation lines may not match upstream style.

How to deliver it (a follow-up upstream PR, since stotko/stdgpu#484 is merged, or a fork-only change) is jeff's decision.

### Next steps

1. jeff: decide whether to pursue fix B and how to deliver it. Until then linux-gfx1100 stays validation-failed at 5e660960 and the wave32 gate is unsatisfied.
2. If pursued: the checks in the not-done list above, on the fix branch.
3. Optional: finish the rocgdb lock-holder mapping on the unmodified clang 24 binary to name the exact cycle (ISA offsets 0x6bd0-0x6ce8 push loop, 0xe100-0xe210 pop loop in the kernel symbol). Also reduce the fix B compile-time blowup and file it if it reproduces outside stdgpu.

### Fix B diff (against 5e660960; built and tested only in a local checkout, not committed or pushed)

```diff
diff --git a/src/stdgpu/cuda/execution.cuh b/src/stdgpu/cuda/execution.cuh
index c4eb674..2388590 100644
--- a/src/stdgpu/cuda/execution.cuh
+++ b/src/stdgpu/cuda/execution.cuh
@@ -37,6 +37,19 @@ warp_convergent_execute(F&& body)
     body();
 }
 
+/**
+ * \brief Retries an attempt until it succeeds
+ * \param[in] attempt The callable to retry, returning true once it has succeeded
+ */
+template <typename F>
+STDGPU_DEVICE_ONLY void
+warp_convergent_retry(F&& attempt)
+{
+    while (!attempt())
+    {
+    }
+}
+
 } // namespace stdgpu::cuda
 
 #endif // STDGPU_CUDA_EXECUTION_H
diff --git a/src/stdgpu/hip/execution.h b/src/stdgpu/hip/execution.h
index 9880ceb..5ecc253 100644
--- a/src/stdgpu/hip/execution.h
+++ b/src/stdgpu/hip/execution.h
@@ -53,6 +53,29 @@ warp_convergent_execute(F&& body)
     }
 }
 
+/**
+ * \brief Retries an attempt until it succeeds in every active lane
+ * \param[in] attempt The callable to retry, returning true once it has succeeded
+ *
+ * Every lane that has not yet succeeded makes one attempt per iteration and the
+ * loop exits for the whole wavefront at once. A lane that waits on another
+ * thread therefore never blocks the other lanes of its wavefront, so progress
+ * only requires that wavefronts make progress relative to each other.
+ */
+template <typename F>
+STDGPU_DEVICE_ONLY void
+warp_convergent_retry(F&& attempt)
+{
+    bool done = false;
+    while (__any(!done))
+    {
+        if (!done)
+        {
+            done = attempt();
+        }
+    }
+}
+
 } // namespace stdgpu::hip
 
 #endif // STDGPU_HIP_EXECUTION_H
diff --git a/src/stdgpu/impl/deque_detail.cuh b/src/stdgpu/impl/deque_detail.cuh
index 657c25f..721cedf 100644
--- a/src/stdgpu/impl/deque_detail.cuh
+++ b/src/stdgpu/impl/deque_detail.cuh
@@ -219,34 +219,33 @@ deque<T, Allocator>::push_back(const T& element)
     {
         index_t push_position = static_cast<index_t>(_end.fetch_inc_mod(static_cast<unsigned int>(capacity())));
 
-        detail::warp_convergent_execute(
+        detail::warp_convergent_retry(
                 [&]()
                 {
-                    while (!pushed)
+                    if (!occupied(push_position) && _locks[push_position].try_lock())
                     {
-                        if (_locks[push_position].try_lock())
+                        // START --- critical section --- START
+
+                        if (!occupied(push_position))
                         {
-                            // START --- critical section --- START
+                            allocator_traits<allocator_type>::construct(_allocator,
+                                                                        &(_data[push_position]),
+                                                                        element);
+                            bool was_occupied = _occupied.set(push_position);
+                            pushed = true;
 
-                            if (!occupied(push_position))
+                            if (was_occupied)
                             {
-                                allocator_traits<allocator_type>::construct(_allocator,
-                                                                            &(_data[push_position]),
-                                                                            element);
-                                bool was_occupied = _occupied.set(push_position);
-                                pushed = true;
-
-                                if (was_occupied)
-                                {
-                                    printf("stdgpu::deque::push_back : Expected entry to be not occupied but actually "
-                                           "was\n");
-                                }
+                                printf("stdgpu::deque::push_back : Expected entry to be not occupied but actually "
+                                       "was\n");
                             }
-
-                            //  END  --- critical section ---  END
-                            _locks[push_position].unlock();
                         }
+
+                        //  END  --- critical section ---  END
+                        _locks[push_position].unlock();
                     }
+
+                    return pushed;
                 });
     }
     else
@@ -279,35 +278,34 @@ deque<T, Allocator>::pop_back()
         index_t pop_position = static_cast<index_t>(_end.fetch_dec_mod(static_cast<unsigned int>(capacity())));
         pop_position = (pop_position == 0) ? capacity() - 1 : pop_position - 1; // Manually reconstruct stored value
 
-        detail::warp_convergent_execute(
+        detail::warp_convergent_retry(
                 [&]()
                 {
-                    while (!popped.second)
+                    if (occupied(pop_position) && _locks[pop_position].try_lock())
                     {
-                        if (_locks[pop_position].try_lock())
-                        {
-                            // START --- critical section --- START
+                        // START --- critical section --- START
 
-                            if (occupied(pop_position))
+                        if (occupied(pop_position))
+                        {
+                            bool was_occupied = _occupied.reset(pop_position);
+                            allocator_traits<allocator_type>::construct(_allocator,
+                                                                        &popped,
+                                                                        _data[pop_position],
+                                                                        true);
+                            allocator_traits<allocator_type>::destroy(_allocator, &(_data[pop_position]));
+
+                            if (!was_occupied)
                             {
-                                bool was_occupied = _occupied.reset(pop_position);
-                                allocator_traits<allocator_type>::construct(_allocator,
-                                                                            &popped,
-                                                                            _data[pop_position],
-                                                                            true);
-                                allocator_traits<allocator_type>::destroy(_allocator, &(_data[pop_position]));
-
-                                if (!was_occupied)
-                                {
-                                    printf("stdgpu::deque::pop_back : Expected entry to be occupied but actually was "
-                                           "not\n");
-                                }
+                                printf("stdgpu::deque::pop_back : Expected entry to be occupied but actually was "
+                                       "not\n");
                             }
-
-                            //  END  --- critical section ---  END
-                            _locks[pop_position].unlock();
                         }
+
+                        //  END  --- critical section ---  END
+                        _locks[pop_position].unlock();
                     }
+
+                    return popped.second;
                 });
     }
     else
@@ -347,34 +345,33 @@ deque<T, Allocator>::push_front(const T& element)
         index_t push_position = static_cast<index_t>(_begin.fetch_dec_mod(static_cast<unsigned int>(capacity())));
         push_position = (push_position == 0) ? capacity() - 1 : push_position - 1; // Manually reconstruct stored value
 
-        detail::warp_convergent_execute(
+        detail::warp_convergent_retry(
                 [&]()
                 {
-                    while (!pushed)
+                    if (!occupied(push_position) && _locks[push_position].try_lock())
                     {
-                        if (_locks[push_position].try_lock())
+                        // START --- critical section --- START
+
+                        if (!occupied(push_position))
                         {
-                            // START --- critical section --- START
+                            allocator_traits<allocator_type>::construct(_allocator,
+                                                                        &(_data[push_position]),
+                                                                        element);
+                            bool was_occupied = _occupied.set(push_position);
+                            pushed = true;
 
-                            if (!occupied(push_position))
+                            if (was_occupied)
                             {
-                                allocator_traits<allocator_type>::construct(_allocator,
-                                                                            &(_data[push_position]),
-                                                                            element);
-                                bool was_occupied = _occupied.set(push_position);
-                                pushed = true;
-
-                                if (was_occupied)
-                                {
-                                    printf("stdgpu::deque::push_front : Expected entry to be not occupied but actually "
-                                           "was\n");
-                                }
+                                printf("stdgpu::deque::push_front : Expected entry to be not occupied but actually "
+                                       "was\n");
                             }
-
-                            //  END  --- critical section ---  END
-                            _locks[push_position].unlock();
                         }
+
+                        //  END  --- critical section ---  END
+                        _locks[push_position].unlock();
                     }
+
+                    return pushed;
                 });
     }
     else
@@ -406,35 +403,34 @@ deque<T, Allocator>::pop_front()
     {
         index_t pop_position = static_cast<index_t>(_begin.fetch_inc_mod(static_cast<unsigned int>(capacity())));
 
-        detail::warp_convergent_execute(
+        detail::warp_convergent_retry(
                 [&]()
                 {
-                    while (!popped.second)
+                    if (occupied(pop_position) && _locks[pop_position].try_lock())
                     {
-                        if (_locks[pop_position].try_lock())
-                        {
-                            // START --- critical section --- START
+                        // START --- critical section --- START
 
-                            if (occupied(pop_position))
+                        if (occupied(pop_position))
+                        {
+                            bool was_occupied = _occupied.reset(pop_position);
+                            allocator_traits<allocator_type>::construct(_allocator,
+                                                                        &popped,
+                                                                        _data[pop_position],
+                                                                        true);
+                            allocator_traits<allocator_type>::destroy(_allocator, &(_data[pop_position]));
+
+                            if (!was_occupied)
                             {
-                                bool was_occupied = _occupied.reset(pop_position);
-                                allocator_traits<allocator_type>::construct(_allocator,
-                                                                            &popped,
-                                                                            _data[pop_position],
-                                                                            true);
-                                allocator_traits<allocator_type>::destroy(_allocator, &(_data[pop_position]));
-
-                                if (!was_occupied)
-                                {
-                                    printf("stdgpu::deque::pop_front : Expected entry to be occupied but actually was "
-                                           "not\n");
-                                }
+                                printf("stdgpu::deque::pop_front : Expected entry to be occupied but actually was "
+                                       "not\n");
                             }
-
-                            //  END  --- critical section ---  END
-                            _locks[pop_position].unlock();
                         }
+
+                        //  END  --- critical section ---  END
+                        _locks[pop_position].unlock();
                     }
+
+                    return popped.second;
                 });
     }
     else
diff --git a/src/stdgpu/impl/execution_detail.cuh b/src/stdgpu/impl/execution_detail.cuh
index 590bdfc..23346da 100644
--- a/src/stdgpu/impl/execution_detail.cuh
+++ b/src/stdgpu/impl/execution_detail.cuh
@@ -40,6 +40,13 @@ warp_convergent_execute(F&& body)
     stdgpu::STDGPU_BACKEND_NAMESPACE::warp_convergent_execute(stdgpu::forward<F>(body));
 }
 
+template <typename F>
+STDGPU_DEVICE_ONLY void
+warp_convergent_retry(F&& attempt)
+{
+    stdgpu::STDGPU_BACKEND_NAMESPACE::warp_convergent_retry(stdgpu::forward<F>(attempt));
+}
+
 } // namespace stdgpu::detail
 
 #endif // STDGPU_EXECUTION_DETAIL_H
diff --git a/src/stdgpu/impl/vector_detail.cuh b/src/stdgpu/impl/vector_detail.cuh
index 0f78b8c..00c2350 100644
--- a/src/stdgpu/impl/vector_detail.cuh
+++ b/src/stdgpu/impl/vector_detail.cuh
@@ -196,34 +196,33 @@ vector<T, Allocator>::push_back(const T& element)
     // Check position
     if (0 <= push_position && push_position < capacity())
     {
-        detail::warp_convergent_execute(
+        detail::warp_convergent_retry(
                 [&]()
                 {
-                    while (!pushed)
+                    if (!occupied(push_position) && _locks[push_position].try_lock())
                     {
-                        if (_locks[push_position].try_lock())
+                        // START --- critical section --- START
+
+                        if (!occupied(push_position))
                         {
-                            // START --- critical section --- START
+                            allocator_traits<allocator_type>::construct(_allocator,
+                                                                        &(_data[push_position]),
+                                                                        element);
+                            bool was_occupied = _occupied.set(push_position);
+                            pushed = true;
 
-                            if (!occupied(push_position))
+                            if (was_occupied)
                             {
-                                allocator_traits<allocator_type>::construct(_allocator,
-                                                                            &(_data[push_position]),
-                                                                            element);
-                                bool was_occupied = _occupied.set(push_position);
-                                pushed = true;
-
-                                if (was_occupied)
-                                {
-                                    printf("stdgpu::vector::push_back : Expected entry to be not occupied but actually "
-                                           "was\n");
-                                }
+                                printf("stdgpu::vector::push_back : Expected entry to be not occupied but actually "
+                                       "was\n");
                             }
-
-                            //  END  --- critical section ---  END
-                            _locks[push_position].unlock();
                         }
+
+                        //  END  --- critical section ---  END
+                        _locks[push_position].unlock();
                     }
+
+                    return pushed;
                 });
     }
     else
@@ -256,35 +255,34 @@ vector<T, Allocator>::pop_back()
     // Check position
     if (0 <= pop_position && pop_position < capacity())
     {
-        detail::warp_convergent_execute(
+        detail::warp_convergent_retry(
                 [&]()
                 {
-                    while (!popped.second)
+                    if (occupied(pop_position) && _locks[pop_position].try_lock())
                     {
-                        if (_locks[pop_position].try_lock())
-                        {
-                            // START --- critical section --- START
+                        // START --- critical section --- START
 
-                            if (occupied(pop_position))
+                        if (occupied(pop_position))
+                        {
+                            bool was_occupied = _occupied.reset(pop_position);
+                            allocator_traits<allocator_type>::construct(_allocator,
+                                                                        &popped,
+                                                                        _data[pop_position],
+                                                                        true);
+                            allocator_traits<allocator_type>::destroy(_allocator, &(_data[pop_position]));
+
+                            if (!was_occupied)
                             {
-                                bool was_occupied = _occupied.reset(pop_position);
-                                allocator_traits<allocator_type>::construct(_allocator,
-                                                                            &popped,
-                                                                            _data[pop_position],
-                                                                            true);
-                                allocator_traits<allocator_type>::destroy(_allocator, &(_data[pop_position]));
-
-                                if (!was_occupied)
-                                {
-                                    printf("stdgpu::vector::pop_back : Expected entry to be occupied but actually was "
-                                           "not\n");
-                                }
+                                printf("stdgpu::vector::pop_back : Expected entry to be occupied but actually was "
+                                       "not\n");
                             }
-
-                            //  END  --- critical section ---  END
-                            _locks[pop_position].unlock();
                         }
+
+                        //  END  --- critical section ---  END
+                        _locks[pop_position].unlock();
                     }
+
+                    return popped.second;
                 });
     }
     else
diff --git a/src/stdgpu/openmp/execution.h b/src/stdgpu/openmp/execution.h
index 473c8c1..1769750 100644
--- a/src/stdgpu/openmp/execution.h
+++ b/src/stdgpu/openmp/execution.h
@@ -36,6 +36,19 @@ warp_convergent_execute(F&& body)
     body();
 }
 
+/**
+ * \brief Retries an attempt until it succeeds
+ * \param[in] attempt The callable to retry, returning true once it has succeeded
+ */
+template <typename F>
+STDGPU_DEVICE_ONLY void
+warp_convergent_retry(F&& attempt)
+{
+    while (!attempt())
+    {
+    }
+}
+
 } // namespace stdgpu::openmp
 
 #endif // STDGPU_OPENMP_EXECUTION_H
```

### Standalone reproducer (vpp.hip)

Build and run: `clang++ -x hip --offload-arch=gfx1100 -O3 -DVARIANT=<0|1|2> [-DTTAS] vpp.hip -o vpp`, then `./vpp <n=100000> <block=256> <reps> <timeout_s> [lds_bytes]`. It prints `PASS`, `WRONG`, or `HANG` with a per-thread phase dump.

```cpp
// Standalone reduction of stdgpu::vector simultaneous push_back + pop_back.
// Each thread pushes one value (slot = size++) and then pops one (slot = --size);
// a pop spins until its slot is occupied, i.e. until another thread's push lands.
// VARIANT 0: whole retry loop per lane, lanes serialized by ballot election (stdgpu HIP helper)
// VARIANT 1: plain per-lane retry loop (upstream CUDA shape, relies on independent thread scheduling)
// VARIANT 2: one attempt per lane per iteration, wave-uniform loop exit
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <unistd.h>
#ifndef VARIANT
#define VARIANT 0
#endif
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e_)); exit(3); } } while (0)

struct Vec {
    int* phase; int* pslot; int* qslot;
    int* data; int* size; unsigned* locks; unsigned* occ; int cap;
};

__device__ inline bool bit_set(unsigned* a, int n) { return (atomicOr(&a[n / 32], 1u << (n % 32)) >> (n % 32)) & 1u; }
__device__ inline bool bit_reset(unsigned* a, int n) { return (atomicAnd(&a[n / 32], ~(1u << (n % 32))) >> (n % 32)) & 1u; }
__device__ inline bool bit_get(unsigned* a, int n) { return (__hip_atomic_load(&a[n / 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >> (n % 32)) & 1u; }

template <typename F> __device__ void serialized(F&& body) {
    const int lane = (int)(threadIdx.x % warpSize);
    unsigned long long active = __activemask();
    while (active) {
        int elected = __ffsll((long long)active) - 1;
        if (lane == elected) body();
        active &= ~(1ull << elected);
    }
}

template <typename F> __device__ void retry_uniform(F&& attempt) {
    bool done = false;
    while (__any(!done)) {
        if (!done) done = attempt();
    }
}

__device__ bool push_attempt(Vec v, int p, int x) {
    bool pushed = false;
#ifdef TTAS
    if (bit_get(v.occ, p)) return false;
#endif
    if (!bit_set(v.locks, p)) {
        __threadfence();
        if (!bit_get(v.occ, p)) { __hip_atomic_store(&v.data[p], x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __threadfence(); bit_set(v.occ, p); pushed = true; }
        __threadfence();
        bit_reset(v.locks, p);
    }
    return pushed;
}
__device__ bool pop_attempt(Vec v, int p, int* out) {
    bool popped = false;
#ifdef TTAS
    if (!bit_get(v.occ, p)) return false;
#endif
    if (!bit_set(v.locks, p)) {
        __threadfence();
        if (bit_get(v.occ, p)) { *out = __hip_atomic_load(&v.data[p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); bit_reset(v.occ, p); popped = true; }
        __threadfence();
        bit_reset(v.locks, p);
    }
    return popped;
}

__device__ void push(Vec v, int x, int i) {
    int p = atomicAdd(v.size, 1);
    v.pslot[i] = p; __hip_atomic_store(&v.phase[i], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#if VARIANT == 0
    serialized([&] { while (!push_attempt(v, p, x)) {} });
#elif VARIANT == 1
    while (!push_attempt(v, p, x)) {}
#else
    retry_uniform([&] { return push_attempt(v, p, x); });
#endif
}
__device__ int pop(Vec v, int i) {
    __hip_atomic_store(&v.phase[i], 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    int p = atomicSub(v.size, 1) - 1;
    v.qslot[i] = p; __hip_atomic_store(&v.phase[i], 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    int out = 0;
#if VARIANT == 0
    serialized([&] { while (!pop_attempt(v, p, &out)) {} });
#elif VARIANT == 1
    while (!pop_attempt(v, p, &out)) {}
#else
    retry_uniform([&] { return pop_attempt(v, p, &out); });
#endif
    return out;
}

__global__ void k(Vec v, int n, unsigned long long* sum) {
    extern __shared__ int pad[]; if (n < 0) pad[threadIdx.x] = 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    push(v, i + 1, i);
    int x = pop(v, i);
    __hip_atomic_store(&v.phase[i], 4, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    atomicAdd(sum, (unsigned long long)x);
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 100000;
    int bs = argc > 2 ? atoi(argv[2]) : 256;
    int reps = argc > 3 ? atoi(argv[3]) : 1;
    double tmo = argc > 4 ? atof(argv[4]) : 20.0;
    int lds = argc > 5 ? atoi(argv[5]) : 0;
    hipDeviceProp_t prop; CHECK(hipGetDeviceProperties(&prop, 0));
    printf("variant %d device %s warpSize %d n %d block %d\n", VARIANT, prop.gcnArchName, prop.warpSize, n, bs);
    Vec v; v.cap = n; int words = n / 32 + 1;
    CHECK(hipMalloc(&v.data, n * sizeof(int))); CHECK(hipMalloc(&v.size, sizeof(int)));
    CHECK(hipMalloc(&v.locks, words * 4)); CHECK(hipMalloc(&v.occ, words * 4));
    unsigned long long* sum; CHECK(hipMalloc(&sum, 8));
    CHECK(hipHostMalloc(&v.phase, n * 4, hipHostMallocCoherent)); CHECK(hipHostMalloc(&v.pslot, n * 4, hipHostMallocCoherent)); CHECK(hipHostMalloc(&v.qslot, n * 4, hipHostMallocCoherent));
    hipStream_t ks, cs; CHECK(hipStreamCreateWithFlags(&ks, hipStreamNonBlocking)); CHECK(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking));
    unsigned* hl; unsigned* ho; CHECK(hipHostMalloc(&hl, words * 4)); CHECK(hipHostMalloc(&ho, words * 4));
    for (int r = 0; r < reps; ++r) {
        CHECK(hipMemset(v.size, 0, 4)); CHECK(hipMemset(v.locks, 0, words * 4)); CHECK(hipMemset(v.occ, 0, words * 4)); CHECK(hipMemset(sum, 0, 8)); memset(v.phase, 0, n * 4);
        CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        hipLaunchKernelGGL(k, dim3((n + bs - 1) / bs), dim3(bs), lds, ks, v, n, sum);
        while (hipStreamQuery(ks) == hipErrorNotReady) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > tmo) {
                printf("rep %d HANG (> %.0f s)\n", r, tmo);
                int cnt[5] = {0};
                for (int t = 0; t < n; ++t) cnt[v.phase[t]]++;
                printf("phase counts: unstarted %d pushing %d pushed %d popping %d done %d\n", cnt[0], cnt[1], cnt[2], cnt[3], cnt[4]);
                int shown = 0;
                for (int t = 0; t < n && shown < 400; ++t) if (v.phase[t] == 1 || v.phase[t] == 3) {
                    printf("  thread %d (wave %d lane %d) phase %d pushslot %d popslot %d\n", t, t / prop.warpSize, t % prop.warpSize, v.phase[t], v.pslot[t], v.phase[t] == 3 ? v.qslot[t] : -1); ++shown; }
                CHECK(hipMemcpyAsync(hl, v.locks, words * 4, hipMemcpyDeviceToHost, cs)); CHECK(hipMemcpyAsync(ho, v.occ, words * 4, hipMemcpyDeviceToHost, cs)); CHECK(hipStreamSynchronize(cs));
                for (int t = 0; t < n; ++t) if (v.phase[t] == 1) { int w = v.pslot[t] / 32; printf("  word %d (slots %d-%d): locks %08x occ %08x\n", w, w * 32, w * 32 + 31, hl[w], ho[w]); t += 31; }
                fflush(stdout); _exit(2);
            }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        unsigned long long s; int sz; CHECK(hipMemcpy(&s, sum, 8, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(&sz, v.size, 4, hipMemcpyDeviceToHost));
        unsigned long long want = (unsigned long long)n * (n + 1) / 2;
        if (s != want || sz != 0) { printf("rep %d WRONG sum %llu want %llu size %d\n", r, s, want, sz); return 1; }
        if (r == 0 || r == reps - 1) printf("rep %d ok %.2f ms\n", r, ms);
    }
    printf("PASS\n");
    return 0;
}
```

## Lesson for cuda-to-rocm: lane-serialized spin loops that wait on another thread

Serializing a wavefront's lanes around a spin-wait (elect one lane with `__ffsll(__activemask())`, run its whole retry loop, then the next lane) is the usual fix for lanes contending for one lock. It is wrong when a lane waits for work that another thread has not done yet (a pop waiting for a push into its slot): the waiting lane blocks every later lane of its wavefront, and those lanes can be the ones other wavefronts wait on, so whether it hangs depends on timing and changes with the compiler. stdgpu's vector push/pop passed with clang 22 and hung every run with clang 23 and 24 at the same source. Use one attempt per lane per iteration with a wavefront-uniform exit (`bool done = false; while (__any(!done)) { if (!done) done = attempt(); }`), and test the condition before taking the lock so a waiter never holds the lock its producer needs. (stdgpu, gfx1100, ROCm 10.1.)

## Follow-up fix round 2026-12-02 (linux-gfx1100, porter): vector/deque push/pop livelock, d92c099

jeff ruled on 2026-12-02 that the fix goes upstream as a follow-up PR to stotko/stdgpu, after #484 (squash-merged as 22599cfd, accepted as the baseline). `pr-state stdgpu` = `merged`, so `moat-port` is not frozen. It was pushed plainly as a fast-forward of `5e660960..d92c0998`.

**Host/toolchain:** AMD Radeon Pro W7800 48GB, gfx1100, wave32. `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept). ROCm 10.1.0 from the image's pip SDK (`rocm-sdk path --root`), AMD clang 24.0.0git (d6f6cb691863), CMake 3.31.6, Ninja, GNU 13.3.0. Every GPU run used `ulimit -c 0` and `timeout`.

**Commits on moat-port:**
- `aa72730` Merge upstream master: merges upstream `503c63a` (#487, an MSVC-only `/Zc:preprocessor` option in `cmake/Findthrust.cmake`) on top of 22599cfd. The resulting tree equals `upstream/master` (empty `git diff upstream/master aa72730`). A first local merge message named the branch, and `jargon.py` flagged it, so the merge was redone locally before any push, with the same tree.
- `d92c099` "Avoid livelock in concurrent vector and deque push and pop": fix B from the 2026-12-01 diagnosis, unchanged in logic. Changes beyond it: clang-format 18 reflowed the `construct(...)` calls onto one line (they fit after the dedent), and `detail::warp_convergent_retry` in `execution_detail.cuh` got a doc comment like its sibling. No `[ROCm]` prefix: the test-before-lock change applies to every backend. 6 files, +156/-117 (+86/-51 ignoring whitespace).

**Build recipe** (test and examples, from the fork clone):
```bash
export ROCM_PATH=$(rocm-sdk path --root); export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTDGPU_BUILD_EXAMPLES=ON -DSTDGPU_BUILD_TESTS=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF -DCMAKE_PREFIX_PATH=$ROCM_PATH
cmake --build build --parallel 32
awk 'NR>1{printf "%7.1f %s\n", ($2-$1)/1000, $4}' build/.ninja_log | sort -rn | head   # per-TU seconds
```

**Step 1, starting point at the merge (aa72730 tree):** build 180 s wall. Per TU: unordered_set 177.4 s, unordered_map 177.4 s, deque 29.3 s, vector 16.7 s, memory.cpp 12.8 s. `teststdgpu --gtest_filter=-stdgpu_vector.simultaneous_push_back_and_pop_back`: 701/701 PASS, 0 leaks (device 184529/184529, host 180604/180604). The test alone: HANG, exit 124 at the 120 s timeout. That matches the 2026-12-01 failure.

**Step 3, compile-time blowup: did not reproduce.** The diagnosis reported 1710 s for fix B against 183 s for the base, with unordered_map/unordered_set at about 25 minutes each. Measured here on the same host type and compiler:

| Build | Wall | unordered_map | unordered_set | deque | vector |
|---|---|---|---|---|---|
| base (merge), examples on, -j32 | 180 s | 177.4 s | 177.4 s | 29.3 s | 16.7 s |
| fix B, examples on, -j32 | 181 s | 179.6 s | 175.6 s | 29.4 s | 16.7 s |
| fix B, the diagnosis's exact configure (examples off, `-DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++`, `--parallel 16 --target teststdgpu`) | 184 s | 179.4 s | 177.8 s | 28.8 s | -- |
| fix B, `-ftime-trace`, 3 TUs only | 176 s | 175.7 s | -- | 29.4 s | 17.0 s |
| final d92c099 tree, examples on, -j32 | 182 s | 175.6 s | 179.5 s | 29.2 s | 16.9 s |

- Fix B costs nothing measurable in compile time, so the helper needed no change.
- The 1710 s figure was probably host contention or a stale build tree in the diagnosis session. That is a guess; nothing here reproduces it.
- Where the 177 s of each unordered TU goes: base `-ftime-trace` puts only about 29 s in the device front end/optimizer and 8 s in the host compile. The rest is the device LTO codegen in `clang-linker-wrapper` (the `-flto=full` bitcode is code-generated at the per-TU offload link; `-save-temps` shows a 113 MB `.img.lto.s`, about 5 min wall under `-save-temps`). That is the base cost under clang 24, unrelated to this fix (gfx90a's 10-minute LTO link in the 2026-12-01 gfx90a entry is the same phase).

**Step 4, validation at the final tree (commit 6098584 before the merge-message redo, same tree as d92c099):**
- `stdgpu_vector.simultaneous_push_back_and_pop_back` x20, `timeout 120` each: **20/20 PASS**, 53-58 ms. A fix B build before the formatting commit: also 20/20, 53-60 ms.
- Full `teststdgpu` x2 (`timeout 900`): **702/702 PASS both** (49.4 s, 48.8 s), 0 leaks (device 184538/184538, host 180605/180605).
- OpenMP backend on the CPU, thrust from NVIDIA/cccl tag v2.2.0 as `tools/dev/download_thrust.sh` uses. Command: `cmake -B omp -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_OPENMP -DSTDGPU_COMPILE_WARNING_AS_ERROR=ON -Dthrust_ROOT=<cccl>/thrust -DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON -DCMAKE_CXX_COMPILER=g++`. Built clean with warnings as errors; `OMP_NUM_THREADS=32 omp/bin/teststdgpu`: **608/608 PASS**, 0 leaks (device 94392/94392, host 90459/90459), 54 s.
- Code style: clang-format 18.1.8 (pip `clang-format==18.1.8` into the job venv, upstream's lint uses clang-format-18). `cmake --build omp --target check_code_style` exit 0. Each touched file also passes `clang-format --dry-run --Werror`.
- `python3 utils/jargon.py --port stdgpu` clean; `utils/prose.py` on the commit body clean.

**State:** `advance-head stdgpu d92c0998...`, then `set-state stdgpu linux-gfx1100 delta-ported` (lock released). No review or validation pass recorded for any platform.

**Still owed at d92c099:**
- Review (delta-ported).
- linux-gfx1100 validation as a recorded pass (the evidence above is the porter's).
- gfx90a wave64 validation.
- nvcc compile on mi355; fix B's CUDA side is a plain `while (!attempt()) {}` and was not compiled with nvcc here.
- The windows gate (see the 2026-12-01 gfx90a entry).
- A clang 22 (ROCm 7.x) run of fix B, from the diagnosis's not-done list, was not repeated here.

## Review 2026-12-02 (linux-gfx950, reviewer): follow-up fix round at d92c099

Scope: `22599cfd..d92c099` on `moat-port`. The merge `aa72730` is upstream-only: `git diff upstream/master aa72730` is empty (its only non-#484 content is upstream `503c63a`, #487). The reviewed delta is therefore the single commit `d92c099` (6 files, +86/-51 ignoring whitespace).

No findings. What was checked, so the next reader does not redo it:

- **Semantics preserved.** `_size++` / `--_size` (vector) and `_end`/`_begin` `fetch_*_mod` with the position reconstruction (deque) stay outside the helper, so size accounting is unchanged. Each attempt returns `pushed` / `popped.second`, captured by reference, and the functions return the same variables, so `push_back`, `pop_back`, `emplace_back` (forwards to `push_back`), `push_front` and `pop_front` return exactly what they did. A lock taken while the condition changed still re-checks under the lock and retries, as the old `while (!pushed)` loop did. Pre-#484 upstream (`be34e48`) is the same loop without the occupancy pre-check, so the CUDA/OpenMP behavior is upstream's plus test-before-lock.
- **The pre-check cannot be hoisted.** `occupied()` reads `bitset::reference::operator bool`, an `atomic_ref::load` (seq_cst fences plus a `volatile` load on CUDA and HIP, `omp critical` on OpenMP), so a spin on it re-reads memory every attempt on every backend.
- **CUDA.** `warp_convergent_retry` is a plain per-thread `while (!attempt()) {}`; no vote or `__activemask` is involved, so there are no sync-mask semantics to get wrong. Each iteration takes and releases the slot lock inside one attempt, so no thread holds a lock across iterations; with independent thread scheduling (sm_70+) this is starvation-free as before, and pre-Volta it is no worse than upstream's loop.
- **HIP, both wave widths.** `__any(int)` is `__ockl_wfany_i32` over the active lanes (wave32 or wave64), so nothing assumes a width, and it is the same `while (__any(!done))` idiom HIP's own `amd_warp_sync_functions.h` uses (not deprecated in ROCm 10.1). Lanes of one wavefront contending for one slot lock (a push and a pop on the same slot in one wave) cannot deadlock, because no lane keeps the lock past its attempt. A call from an already-divergent region covers only the active lanes, which is correct.
- **Nested use from unordered_map/unordered_set.** `try_insert`/`try_erase` call the excess-list `pop_back`/`push_back` inside `warp_convergent_execute` while holding bucket locks, so there `__any` sees one lane and the retry is a plain loop. That is safe: the excess-list `_size` claim happens inside the serialized body, so at most one lane per wavefront has a claimed, unfinished push/pop and no later lane of its wavefront can be the one it waits on; and the vector ops take only their own slot lock (test-before-lock), so held bucket locks never feed back into the wait. The commit message's account of these loops is accurate.
- **Forward progress.** The diagnosis's argument holds for the code as committed: claims on a slot alternate push/pop, every claimed op belongs to a thread past its `_size` update, and only a thread whose condition holds takes the slot lock.
- **Hygiene.** Title 58 chars, no `[ROCm]` (the vector/deque change applies to every backend; correct), AI-agent disclosure, Test Plan with literal commands, no `Co-Authored-By`/noreply trailer. `python3 utils/jargon.py --port stdgpu`: clean (needed a local `master` branch in the fork clone to resolve the range). The `## Lesson for cuda-to-rocm: lane-serialized spin loops ...` section is accurate (clang 23's "every run" is a single run, which did hang).

Compile evidence from this host (no GPU run; validators own that): see the CUDA compile-check and HIP -Werror entries below.

## CUDA compile-check 2026-12-02 (linux-gfx950 host, nvcc 12.8, compile-only) at d92c099 -- PASS

No NVIDIA GPU on this host; compile and link only. nvcc `/usr/local/cuda-12.8/bin/nvcc` (CUDA 12.8, V12.8.93), host compiler GNU 13.3.0, Thrust 2.7.0 from the CUDA 12.8 toolkit, CMake 3.31.6, Ninja. Flags follow upstream's `tools/backend/configure_cuda.sh` (warnings as errors, header-set verification), plus tests, examples and benchmarks on and two arches:

```bash
cmake -B build-cuda -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_CUDA \
  -DSTDGPU_COMPILE_WARNING_AS_ERROR=ON -DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON \
  -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON -DSTDGPU_BUILD_BENCHMARKS=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc '-DCMAKE_CUDA_ARCHITECTURES=80;90'
cmake --build build-cuda --parallel 64
cmake --build build-cuda --parallel 64 --target all_verify_interface_header_sets
```

- Result: **84/84 build steps, exit 0, 0 warnings** (`-Werror all-warnings` plus `-Xcompiler=-Wall,-Wextra,-Wshadow,-Wsign-compare,-Wconversion,-Wfloat-equal`), 63 s wall. All 23 `.cu` TUs compiled, including `tests/stdgpu/cuda/{vector,deque,unordered_map,unordered_set}.cu` and the benchmark/example TUs that instantiate the changed push/pop. `teststdgpu`, `benchmarkstdgpu` and all examples linked. `cuobjdump --list-elf bin/teststdgpu`: 8 sm_80 and 8 sm_90 cubins.
- `all_verify_interface_header_sets`: 16/16, exit 0.
- The fix's CUDA side (`stdgpu::cuda::warp_convergent_retry`, a plain retry loop) compiles clean with real nvcc. No CUDA finding.

## HIP compile-check with upstream's -Werror configure 2026-12-02 (linux-gfx950, wave64, compile-only) at d92c099 -- PASS

The porter's recipe omitted `-DSTDGPU_COMPILE_WARNING_AS_ERROR=ON`, which upstream's `tools/backend/configure_hip.sh` sets, so this checks the fix under it. ROCm 10.1.0 image SDK (`rocm-sdk path --root`), AMD clang 24.0.0:

```bash
cmake -B build-hip -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DSTDGPU_COMPILE_WARNING_AS_ERROR=ON -DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON -DCMAKE_CXX_COMPILER=hipcc \
  -DCMAKE_HIP_ARCHITECTURES=gfx950 -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON -DCMAKE_PREFIX_PATH=$ROCM_PATH
cmake --build build-hip --parallel 64
cmake --build build-hip --parallel 64 --target all_verify_interface_header_sets
```

- Result: **84/84, exit 0, 0 warnings**, 4 min 3 s wall; header sets 16/16. Not run on the GPU (this job was compile/review only; the gfx950 or gfx90a validator owns the wave64 run).

**Review verdict: review-passed at d92c099.** Still owed: linux-gfx1100 recorded validation, a wave64 validation, the windows gate, and the clang 22 run from the diagnosis's not-done list.

## Validation 2026-12-02 (linux-gfx1100) -- FULL GPU PASS at d92c099

**Platform:** AMD Radeon Pro W7800 48GB, gfx1100, wave32. `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept).
**Toolchain:** ROCm 10.1.0 (image pip SDK, `rocm-sdk path --root`), HIP 7.16.26385, AMD clang 24.0.0git (d6f6cb691863), hipcc as the CXX compiler, CMake 3.31.6, Ninja, GNU 13.3.0 host. amdgpu driver 7.1.9.
**Source:** fresh clone of `AMD-Ecosystem/stdgpu` at `projects/stdgpu/src`, detached at `d92c0998dafa7e424b1974175878e924b73314e9` (= head_sha); `git status --porcelain` empty.

Configure follows upstream's `tools/backend/configure_hip.sh` (warnings as errors, header-set verification), plus the arch, tests and examples:

```bash
export ROCM_PATH=$(rocm-sdk path --root); export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=bin \
  -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP -DSTDGPU_COMPILE_WARNING_AS_ERROR=ON \
  -DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON -DCMAKE_CXX_COMPILER=hipcc \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON \
  -DSTDGPU_BUILD_BENCHMARKS=OFF -DCMAKE_PREFIX_PATH=$ROCM_PATH
cmake --build build --parallel 32 --target all_verify_interface_header_sets
cmake --build build --parallel 32
ulimit -c 0
timeout --signal=TERM --kill-after=30 900 build/bin/teststdgpu        # runs 1 and 2
for i in $(seq 20); do timeout --signal=TERM --kill-after=30 120 \
  build/bin/teststdgpu --gtest_filter=stdgpu_vector.simultaneous_push_back_and_pop_back; done
```

- **Build:** header sets 16/16, exit 0. Full build 54/54, exit 0, **0 warnings** under `-Werror`, 178 s wall.
- **Full suite run 1:** **702/702 PASS**, gtest 48.5 s (48.8 s wall), 0 leaks (device 184538/184538, host 180605/180605).
- **Full suite run 2:** **702/702 PASS**, gtest 49.5 s (49.7 s wall), same leak counts, 0 leaks.
- `stdgpu_vector.simultaneous_push_back_and_pop_back` inside the full runs: 5 ms each; `stdgpu_deque.simultaneous_push_back_and_pop_back`: 5 ms each.
- **`stdgpu_vector.simultaneous_push_back_and_pop_back` x20 in a row** (`timeout 120` each): **20/20 PASS**, every exit 0, 53-57 ms per test. At 5e660960 this test hung on every run on this platform and toolchain (2026-12-01 entry).
- **Jargon:** `python3 utils/jargon.py --port stdgpu` clean. **Docs:** HIP build documented in `docs/getting_started/building_from_source.md` (unchanged). **CUDA gate:** not rerun; recorded at d92c099 on 2026-12-02 (nvcc 12.8, PASS).

**Verdict:** linux-gfx1100 completed at d92c099. This satisfies the wave32 gate at the new head.
## Validation 2026-12-02 (linux-gfx90a) -- REVALIDATE at d92c099, follow-up fix round -- PASS

**Platform:** AMD Instinct MI250X / MI250, `gfx90a:sramecc+:xnack-`, warp size 64, 104 CUs (teststdgpu banner). `HIP_VISIBLE_DEVICES=2` (dispatcher pin, kept); `amd-smi process -g 2` showed no other process before the runs.
**Toolchain:** ROCm 10.1.0 image pip SDK (`rocm-sdk path --root` = `.../site-packages/_rocm_sdk_devel`), HIP 7.16.26385, AMD clang 24.0.0git (d6f6cb691863), hipcc from the SDK, CMake 3.31.6, Ninja.
**Source:** fresh clone of `AMD-Ecosystem/stdgpu` at `projects/stdgpu/src`, detached at `d92c0998dafa7e424b1974175878e924b73314e9` (= head_sha); `git status --porcelain` empty after build and tests.

Configure follows upstream's `tools/backend/configure_hip.sh` (warnings as errors, header-set verification), plus gfx90a, tests and examples:

```bash
export ROCM_PATH=$(rocm-sdk path --root); export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=bin -DSTDGPU_BACKEND=STDGPU_BACKEND_HIP \
  -DSTDGPU_COMPILE_WARNING_AS_ERROR=ON -DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON -DCMAKE_CXX_COMPILER=hipcc \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DSTDGPU_BUILD_TESTS=ON -DSTDGPU_BUILD_EXAMPLES=ON -DSTDGPU_BUILD_BENCHMARKS=OFF \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH
cmake --build build --parallel 64
cmake --build build --parallel 64 --target all_verify_interface_header_sets
ulimit -c 0
timeout 900 build/bin/teststdgpu                     # twice
for i in $(seq 1 20); do timeout 120 build/bin/teststdgpu --gtest_filter=stdgpu_vector.simultaneous_push_back_and_pop_back; done
```

- **Build:** 54/54, exit 0, 0 warnings under `-Werror`, 10 min 58 s wall (user 27 min). Per TU: unordered_map 658 s, unordered_set 657 s (device LTO link, same clang 24 cost as the 2026-12-01 gfx90a entry), deque 48 s, vector 25 s. Header sets: 16/16, exit 0.
- **Full teststdgpu x2:** **702/702 PASS both**, exit 0, 87.0 s and 86.8 s wall (gtest 86.8 s / 86.6 s). 0 leaks both (device 364762/364762, host 360829/360829). The allocate/deallocate error lines in the log are the expected output of the negative-size tests.
- **`stdgpu_vector.simultaneous_push_back_and_pop_back` x20:** **20/20 PASS**, exit 0 each, 72-80 ms each (no run near the 120 s timeout).
- **CUDA compile gate:** not rerun; already recorded at d92c099 (2026-12-02 linux-gfx950 host entry, nvcc 12.8, PASS). This host has no nvcc.
- **Jargon:** `python3 utils/jargon.py --port stdgpu` clean (after `git fetch origin master:master` in the fork clone). **Docs:** HIP build documented in `docs/getting_started/building_from_source.md`.

**Verdict:** linux-gfx90a completed at d92c099. Satisfies the wave64 gate at this head.
