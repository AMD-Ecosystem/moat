---
name: moat-porting
description: MOAT's workflow layer over the cuda-to-rocm skill. Where porting findings are recorded, how gates, fork commits, carry-forward and revalidation interact, MOAT-specific dispositions and dependencies, traps in MOAT's own tools, and fleet build recipes. Use together with cuda-to-rocm in every MOAT role (intake, planner, porter, reviewer, validator).
---

# MOAT porting practice

`cuda-to-rocm` is the general porting guide and is published outside this repository, so it
names no MOAT tool, record or state. This skill carries everything that only makes sense
inside MOAT. Load both: `cuda-to-rocm` for the engineering, this file for how the result is
recorded and gated here. Section names below mirror the `cuda-to-rocm` file each one
extends.

## Where a lesson goes

- A fact about one port: `projects/<name>/notes.md`. Fault-class entries in `cuda-to-rocm`
  name the project they were learned on; the full incident lives in that project's notes.
- A lesson that would help someone porting a DIFFERENT project, with no MOAT tooling in it:
  `cuda-to-rocm`, in the file its reader would open. The "Where to look" table in its
  `SKILL.md` names the file for each kind of problem: `faults-*.md` for runtime faults,
  `build-*.md` and `windows.md` for build and link problems, `libraries.md`,
  `platform-limits.md`, `diagnosis.md`, `validation.md`. Write it for a reader who has never
  heard of MOAT: no `moatlib`, `notes.md`, gates, roles, states or fleet hosts. Say "your
  port plan" or "your porting notes" instead of naming our files.
- A lesson about MOAT's pipeline, records, tools or hosts: this skill.

Both skills are trunk files, one organized copy each, and a port branch may not edit them
(the pre-push `branch-scope` gate). Write the lesson in the project's `notes.md` under
`## Lesson for cuda-to-rocm: <title>` or `## Lesson for moat-porting: <title>`, with the
reference file it belongs in. The reviewer reads it with the port. After review, a trunk
session promotes it: it puts the lesson where its reader would look, merges it with what
is already there instead of appending, and adds `Promoted to <file> in <sha>.` under the
heading. An entry is a bold lead sentence or a `###` heading, followed by symptom, cause,
fix and where it was seen (project in parentheses, ROCm version or date where the workaround
may expire). After promoting, run `python3 utils/gen_skill_index.py`: the index in
`references/index.md` and each file's contents list are generated, and `check.py skills` fails when
they are stale. `python3 utils/moatlib.py lessons` lists lessons awaiting promotion.

When a project's `notes.md` nears the 1 MB file check (`check.py`), move its old dated
round sections verbatim into `projects/<name>/notes-archive.md` in one commit on the port
branch (`moatlib.py commit-project` stages every `notes-*.md` beside `notes.md`), and
leave a pointer line under the title. Keep in `notes.md` the reference sections
(architecture, build and test recipes), the latest validation baseline for each platform,
everything from the current round, and every `## Lesson for` section, since `lessons`
reads only `notes.md`. An archive merges by union like `notes.md` (`.gitattributes`).

`python3 utils/check.py skills` enforces the boundary: it fails on MOAT vocabulary inside
`.claude/skills/cuda-to-rocm/` (tool, record, state, branch and role names, deferral ids,
`projects/<name>` paths, a host named as a fixture; `tests/test_skill_vocabulary.py` shows
what passes and what does not).

## Assessing existing support (extends `assess-existing-support.md`)

- The planner records the authoritativeness call in `plan.md` with the URL of any existing
  AMD effort and a one-line authoritative-vs-community judgment, and records the
  mechanical-port versus AMD-native-rewrite decision for performance-critical kernels.
- Mature ROCm/HIP support upstream, or a mature separate AMD project, is the
  `already-supported` disposition. An authoritative but incomplete AMD port means pointing
  MOAT at it: validate and improve, do not re-port.
- MOAT's history behind the examples: llm.c (a linked fork missed, one full wasted
  pipeline), gsplat (MOAT opened a fourth competing AMD PR, #970), gRASPA (a third-party
  HIP backend merged while our port was in flight, found only at PR prep), colmap#4420
  (opened by a third party, half its commits ours).
- Pushing a branch cut from a maintainer's branch can be refused for lack of `workflow`
  token scope. Granting that scope is a person's decision; never rewrite the branch to
  dodge it.

## Dispositions and dependencies (extends `no-hip-equivalent.md`)

- `cant-port` means "no AMD-native target exists", not "hipify will not do it". When the
  blocker is CUTLASS or CuTe, the intake recommendation names the reimplementation target
  and a rough cost, and a person decides.
- NATTEN and mirage are recorded `cant-port` on CUTLASS/CuTe grounds from before FlyDSL was
  available. Revisiting them is a person's call, not an agent's. (This line used to name
  FlashKDA and spconv too, which was never their disposition. Read
  `data/dispositions.json`, not a list in prose.)
- MOAT ported OpenCV's CUDA modules (opencv/opencv_contrib#4147). A project blocked on
  "OpenCV CUDA has no ROCm build" records `depends_on: [opencv_contrib]` rather than a
  decline.
- A dependency that already has a ROCm port (`spconv-triton`, pyg-rocm-build wheels,
  `amd_gsplat`) is consumed through the `_deps/` mechanism as environment, not adopted as a
  deliverable. `ZJLi2013/spconv_rocm` is not in that list on purpose: its default branch
  is an unmodified spconv mirror and the work is on branch `rocm` (as is its cumm
  counterpart `ZJLi2013/cumm-rocm`), a FlyDSL rewrite for gfx942 inference, not a ROCm
  build of spconv as published. It can serve as environment where that is enough; it does
  not make spconv or cumm `already-supported`, and MOAT's own cumm and spconv ports
  proceed independently of it (recorded in the cumm notes). The repository that is empty
  is the unrelated `jiaqiwang969/spconv-rocm`. `cuda-to-rocm`'s strategy-b-torch.md has
  the details.
- Generated CUDA belongs to its generator. colmap vendors Caspar kernels that SymForce
  generates; a colmap deferral placed the fix in colmap's `caspar_generate.py`, which
  contains no CUDA, while the templates and runtime were already ported in MOAT's own
  `symforce` project. When a deferral or plan names generated code, find the generator's
  owner and check `moatlib.py show <owner>` before scoping. Do not port the output a
  second time: record in the deferral or plan what the work waits on (here, the symforce
  PR merging). `depends_on` is for hard build dependencies, which an optional backend
  is not.

## Gates, fork commits and carry-forward (extends `validation.md` and `diagnosis.md`)

- Coverage is the required gates in `config/arches.toml` (currently `wave64`, `wave32`,
  `windows`). A platform is `<os>-<gfx>`; its gates follow from its name. An unknown
  architecture family is refused until its wavefront width is added under `[wave]`.
  Records made against a platform no longer in service still satisfy gates; a platform
  under `[offline]` owes no revalidation while its gates are satisfied. A platform
  recorded `blocked` satisfies no gate, whatever else its record says: `completed` and
  `carry-forward` are refused on it until `set-blocked <name> <platform> --clear`.
- Review is a gate too. `pr-ready` and `fix-ready` need stage `review-passed` with
  `reviewed_sha` (stamped when the review passes) at `head_sha`, and `completed` is
  refused before `review-passed`. `advance-head` carries `reviewed_sha` across a delta
  that cannot change compiled output; any other head move at `review-passed` sends the
  project back to the reviewer before a platform validates.
- No platform leads: whichever host picks the project up ports it, and the others validate
  the same `head_sha` independently and in parallel.
- Never amend a commit any platform has validated. Amending orphans its `validated_sha`,
  `classify` can no longer judge the delta, and every passed platform drops to a full
  revalidation. Add a new commit instead: `advance-head` carries validation forward for
  documentation-only, comment/format-only and CI-config deltas, and a `codeobj_diff`
  binary-equivalence check can carry forward the rest. `carry-forward` classifies the
  delta itself: `source-class` only for a delta the classifier calls arch-independent,
  and `binary-equiv` over a `mixed` delta only with `--host-checked`, your statement
  that you read the delta and its host-side code and data are unchanged (the build
  comparison sees exported symbols and device code only). `codeobj_diff` compares ELF
  only, and that is open work, not a setting: a Windows (PE/COFF) binary (`.pyd`, `.dll`,
  `.exe`) answers `indeterminate`, so no windows platform can get a binary-equivalence
  verdict and a Windows `revalidate` after a mixed delta always needs a real run. A
  cheap partial check that does run there, as supporting evidence and not a verdict:
  compare the object outputs of `ninja -t commands all` for both shas (relative `/Fo`
  paths) to show the compiled source set is unchanged (h2o4gpu). On Linux it runs on a
  pip-SDK host with no `/opt/rocm` and on a whole CMake build tree (it finds the LLVM
  tools from `ROCM_PATH`, the pip SDK root, `/opt/rocm`, then PATH, reads `.hip_fatbin`
  itself and skips `CMakeFiles/`); a compressed offload bundle is `indeterminate`.
  It compares normalized device ISA,
  so its two builds may sit in different directories; the manual `.hip_fatbin` hash
  comparison may not (`cuda-to-rocm`'s validation.md, "Proving two builds carry the same
  device code"), and is the fallback only where the tool cannot run.
  For a host-only binary (one that carries no device code) the tool has nothing but
  the exported symbols to compare, and since it does not read host code, `identical`
  there says only that the exports match. (Before 2026-11-16 such a binary answered
  `indeterminate`, which made every CMake build tree indeterminate.) Compare a
  host-only library with `sha256sum` as well (CV-CUDA's `libnvcv_types.so`).
  Build both commits for a `codeobj_diff` at the SAME absolute source path: check out
  the old sha in place, build into its own build directory, check out the new sha in
  the same tree, build into a second one, and compare the two. A second worktree or
  clone at another path can read `differ` with nothing changed, because a path the
  compiler embeds can reach an exported symbol: CuMesh fed `__FILE__` through a check
  macro into a template argument (`torchCheckMsgImpl<char[N], ...>`), so the mangled
  name carried the LENGTH of the build path. Demangle a differing symbol (`c++filt`);
  if the only difference is a `char[N]` length, rebuild at one path. (The
  per-translation-unit `__hip_cuid_*` symbols, which also follow the path, are already
  ignored by the tool.) (CuMesh, alien, k2)
- A Windows-labeled delta is not inert elsewhere. When it flips a passed platform to
  `revalidate`, rebuild rather than carrying forward on "it is Windows-gated" reasoning;
  a binary-equivalence carry-forward builds, which is how the aihwkit and MMseqs2
  regressions were caught.
- A failed GPU run is carried across an inert delta, because such a delta cannot have
  fixed it. A failure that is about content (a missing ROCm build document, a jargon
  hit) is recorded with `set-state <name> <platform> validation-failed --gate docs`
  (or `jargon`), and any head move retires it, since its fix is an inert delta. `--gate`
  also keeps the GPU pass of that run, so after an inert fix the validator checks the
  gap is closed and completes the platform with `carry-forward`, without a second GPU
  run.
- Fork GitHub Actions stay disabled. A CI-config commit does not force revalidation (the
  regression guard classifies it as inert); the rule exists because CPU-only workflows gate
  nothing.
- A third-party defect found during validation (HIP Windows stream serialization,
  `hip-win-stream-serialization`) is registered with `utils/deferred.py` against the project
  that found it; `deferred.py list` finds it across refs. Check that a registered defect is
  still believed before citing it: the `.CRT$XCU` diagnosis filed as
  `therock-windows-lld-link-crt-xcu` was later retracted (`cuda-to-rocm`'s windows.md, the
  `torch_hip.dll` import entry). A
  wrongly recorded summary is corrected with `deferred.py amend`; closing an item as
  superseded or not applicable (`deferred.py close`) is a person's ruling. The `/ALTERNATENAME` workaround's
  reproducer sits in the local `findings/` area; the owning project's `deferred.json`
  records whether it was filed. A failure caused by such a defect is never grounds to
  suggest a gate waiver: LichtFeld-Studio got a wrongly-suggested windows waiver that way.
- `cuda-to-rocm` describes third-party defects without naming our ids for them. The ids:
  `hip-event-query-destroyed-stream-uaf` (event query after its stream is destroyed),
  `hip-vmheap-unmap-threshold-lost-or-overtrimmed` (formerly
  `hip-mempool-release-threshold-ignored`; the HIP mempool release threshold),
  `rocjpeg-no-scan-jpeg-hangs-vcn`, `rocdecode-h264-high444-420-silent-miscode`,
  `rocdecode-vp9-av1-signal-description-missing`,
  `rocdecode-sdk-va-driver-gfx90a-wrong-frames`, and
  `pytorch-windows-torch-hip-include-symbol` (ROCm LibTorch lacks the `/INCLUDE` interface
  option on `torch_hip`).
- A Windows host with an RDNA card satisfies the `wave32` and `windows` gates in one run.
- A failure that `cuda-to-rocm` classes as environment (a half-expanded TheRock SDK, a DLL
  the loader took from System32, a poisoned card) is not evidence about the port. A
  `validation-failed` recorded against one says nothing about the code: repair the host,
  re-run, and only then record. Header scaffolding built to get past such a failure (the
  sparse `rocm-libraries` checkout in `cuda-to-rocm`'s windows.md) is validator-side and
  never part of the fork commit.
- When validation finds that a compat header's alias list fell behind a torch bump
  (`cuda-to-rocm`, build-headers-macros.md), do not pin an older torch on the host. Send it
  back to the porter with the exact symbol list and the confirmed HIP counterparts.

### `classify` needs the fork cloned at `projects/<name>/src`

`moatlib.py classify <name> <old_sha> <new_sha>` diffs the fork's git history, so it reads
`projects/<name>/src` as a checkout. In a fresh worktree (the usual case for a dispatched
revalidation) that path does not exist and the tool fails closed --
`class=unknown arch_independent=False (classification failed -> revalidate)` -- which looks
exactly like a genuine indeterminate verdict. Clone the fork's port branch there first, then
classify; never read `unknown` as evidence the delta is functional before checking the clone
exists. (SCAMP)

### How far a validator takes a crash inside a vendored JIT (extends `diagnosis.md`)

`cuda-to-rocm`'s forced-throw method is the validator's whole toolkit for a crash that
bottoms out in a dependency's runtime JIT. A debugger or a minidump is porter and
investigation scope, not a validator's. Two hypotheses fit one 30-minute retry budget: an
environment-variable toggle and the forced throw. "Both falsified, same relative offset both
times" is a complete, honest retry outcome and not a reason to escalate inside the validator
role. Before deriving a diagnosis from scratch, check host-global scratch (a prior session's
`upstream-issues` drafts) for one on the same dependency, and verify it against the current
patched source. (diff-surfel-tracing)

## The CUDA no-regression compile on the fleet (extends `validation.md`)

- Run it on a fleet host that has nvcc. On a GPU-less Linux host the dedicated env is
  `/opt/conda/envs/cuda-12.8/bin/nvcc`, created with the `conda create` line in
  `cuda-to-rocm`'s `validation.md` ("The CUDA no-regression compile").
- When the check cannot run for reasons outside the port (a ROCm-only PyTorch on the host
  for a torch extension; legacy `FindCUDA` under CMP0146), record
  `cuda-not-validated: <the exact error>` instead of failing the gate. Fleet hosts carry a
  ROCm dev build of PyTorch (`/var/lib/jenkins/pytorch`), which is why torch-extension
  ports hit the header wall described in `cuda-to-rocm`.
- "notes.md says the CUDA path is preserved" is not a compile. Record the nvcc command and
  its result in `notes.md`.

## Upstream-visible text (extends `naming.md` and the write-up section of `SKILL.md`)

Run `python3 utils/jargon.py --port <name>` before pushing; it scans the whole branch,
one commit message and one file at a time. Fenced code blocks and command lines are
scanned as well, for the `[fenced]` table only: our tool names, record files,
`agent_space`, `/var/lib/jenkins` and home-directory paths. So a Test Plan gives the
commands a maintainer can run in their own checkout, not ours. A drafted body is
checked on stdin (`python3 utils/jargon.py - < body.md`).
Terms and their replacements are in `config/jargon.toml`. In-house words that must never
reach an upstream reader include "lead"/"follower", "head_sha", "curated commit",
"validated_sha", "revalidate", and any define or identifier named after MOAT
(`-DTORCH_HIPIFY_V2`, never a moat-named macro). The checker matches a fixed list, so also
grep new comments for the names of other projects MOAT has ported (arrayfire carried five
such references the checker missed).

### `jargon.py --port` picks the range; do not type one

`--port` reads the range from the project's record: the base is `fork_default_branch` and
the tip is the branch upstream will see, which is the staging branch while a fix or sync
round is in flight and the port branch otherwise. It refuses a range it cannot resolve or
one with no commits, instead of reporting clean. So never hand-type a `--commits`/`--diff`
range for a port: that is how a round's commits went unscanned while the frozen branch
read clean. (mahout)

What it needs from the clone is the base branch as a LOCAL ref. A shallow single-branch
clone has only the remote-tracking one, and `--port` then stops with "cannot resolve".
Fetch it first (`git fetch --depth 50 origin <default>:<default>`).

The opposite false alarm happens after an upstream sync: the scan's base is the clone's
local default branch, and if that branch still points at the old mirror tip, every
upstream commit the merge brought in is scanned as if it were the port's, and upstream's
own wording ("Strategy B", "revalidate", "COLMAP model") is reported. Fast-forward the local
default branch to the fetched upstream (`git branch -f master origin/master`) before
scanning. (LichtFeld-Studio)

### A rate-limited host can still get a usable fork clone: filter the blobs, sparse the tree

Some hosts have GitHub blob traffic throttled hard enough that a full clone of a large repo is not survivable inside a stop-discipline budget (measured at roughly 1-3 MB/min for a ~110 MB repo, so more than half an hour before anything is readable). A lazy promisor checkout of the whole tree is no better -- it re-fetches per file and stalls part way through. But history and trees are cheap: a blob-filtered clone with the working tree narrowed to the files you actually need is seconds, not minutes.

```
git clone --filter=blob:none --no-checkout --branch <port-branch> <fork> <dest>
git -C <dest> sparse-checkout init --no-cone
git -C <dest> sparse-checkout set '/docs/*.md' '/*.md'    # the paths this round edits
git -C <dest> checkout <port-branch>
git -C <dest> branch master origin/master                 # or the fork's default branch
```

Why each line matters:

- `--filter=blob:none` fetches every commit and tree but no file contents, so the diff, log, and `git ls-tree` all work immediately. `git show <ref>:<path>` then pulls single blobs on demand -- enough to read a handful of build files without ever checking them out.
- Files outside the sparse set carry `skip-worktree`, so `git status --porcelain` stays clean and the integrity gate reads correctly rather than reporting the rest of the tree as deleted.
- The last line is not optional for MOAT tooling: `jargon.py --port` resolves `<default>..<port-branch>` and fails with "cannot resolve" on a clone that has only the remote-tracking ref.

This is a docs, diff, and review checkout, not a build checkout -- a compile needs the whole tree and there is no way around paying for it. Use it for a documentation-only porter round, a reviewer reading a delta, or a validator verifying that a delta is confined to another platform's guards. (LichtFeld-Studio)

## Traps in MOAT's own tools

- A tool run on a port branch is the trunk's copy, not the branch's (`utils/trunk.py`).
  `MOAT_LOCAL_TOOLS=1` runs the checkout's own and says so on stderr; it is for
  testing a tooling change (CONTRIBUTING.md), never for porting work.
- Commands are documented as `python3`. On a host where that name is not MOAT's
  interpreter (the Windows laptop), type `python`; the shell entry points, the hooks
  and the `gh` launcher resolve it themselves, and `MOAT_PYTHON` names one outright.
- `orient.sh` is not read-only: it installs hooks, pulls, merges the trunk into a port
  branch and pushes that, and releases forks. It exits 2 on `main` without
  `MOAT_ALLOW_TRUNK=1`, and 3 when `gh` on PATH is not the guard launcher (put
  `~/.local/bin` first) or no Python can import the tooling's dependencies.
- Only the work lock's holder can leave `planning`, `porting` or `reviewing`. When you
  resume a stage, run `set-state <name> <platform> <stage>` first; if another host or
  job of this platform took the lock it is re-stamped to you with a WARNING. A person
  clears a lock nobody holds with `moatlib.py port-lock <name> --release`, or moves
  it with `--take <platform>`.
- `ported` has no way back to `porting`: `set-state <name> <platform> porting` refuses
  (`ported` -> `reviewing` is the only transition), so another porter round asked for
  before any review has no direct command. The legal route is the reviewer's: a
  reviewer enters `reviewing`, records `changes-requested`, and the selector then hands
  the project to the porter. A porter never takes the lock with `port-lock --take`
  itself; that is a person's command. (warp-1.15)
- A follow-up round on a project whose upstream PR merged, and whose folder is on
  `main` with no `port/<name>`, has no command that re-homes the folder before the
  porter takes the lock. `set-state <name> <platform> porting` on `main` commits the
  lock to the trunk, `fix-branch` refuses without an open PR, `sync-branch` refuses
  without a maintained ruling, and `advance-head` (which does re-home) belongs inside
  `porting`. cuBQL's round called `moatlib.ensure_port_branch(<name>)` from Python,
  checked out the new branch and took the lock there. Still open as of 2026-11-19:
  `set_state` does not call `ensure_port_branch`. (cuBQL)
- The gh guard judges every `gh` call made inside a checkout. Pass `--repo` on every
  write, and in a `gh api graphql` call write the repository's owner and name
  literally in the query: a write whose target it cannot read is refused, and so are
  gh aliases and extensions. `python3 utils/gh_guard.py --explain -- <gh arguments>`
  says how a call would be judged without making it.
- `git lfs install --local` in a fork clone stops with "Hook already exists: pre-push"
  once `protect-fork` has installed the freeze hook, and a submodule update that needs LFS
  then leaves pointer files. Run `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init ...`,
  then inside the LFS submodule `git lfs install --local --skip-repo && git lfs pull`.
  Never `git lfs update --force`, which replaces the freeze hook. (oidn)
- A `moatlib.py` refusal is one line starting `moatlib:` and exit 1. It is an answer,
  not a crash; `MOAT_TRACEBACK=1` shows the traceback when it is one.
- `timeit.sh` and `session.sh` refuse a `projects/<name>` that does not exist (exit
  2, and `timeit.sh` then runs nothing), so a mistyped name is caught, not recorded.
- `timeit.sh` changes to the repository root before it runs the wrapped command, so
  `timeit.sh <name> test -- python3 tests/run.py` typed in a project clone fails with exit
  127 or 2 and still records a phase entry in `stats.jsonl`. Name every script and path
  absolutely. (colabfold-cuda)
- `codeobj_diff.py` reports one verdict per binary. To say which targets changed, split
  its device-ISA extraction by target and keep a LIST per target: a fat binary's offload
  bundle carries one code object per translation unit for each gfx target (three each in
  colabfold-cuda's), and a per-target dictionary that kept the last one reported every
  target identical while the binary differed. (colabfold-cuda)
- `notes.md` merges by union, so two hosts that append sections at the same time can
  interleave them. Two validations committed in the same hour left one card's result and
  wall-time tables inside the other card's section; a later round quoted the wrong card's
  247.9 s, which became a porter brief about "a 7.6x gap between two cards", and another
  validator compared its card against the other card's table and reported a run-to-run
  change that never happened. When validators for several platforms run at once, each
  writes its section as one contiguous append at the very end after a fresh pull, and
  every table names its card in a column or caption. Before quoting a number from another
  platform's section, check that the heading and the text agree (the baseline file it
  names, the card in its scope line); `git log -S'<the number>' --
  projects/<name>/notes.md` names the commit, and so the host, that wrote it.
  (colabfold-cuda)
- Platform detection is `bash utils/detect_arch.sh`. `MOAT_PLATFORM=<os>-<gfx>`
  bypasses it, `MOAT_OS` overrides only the operating system, `MOAT_HIPINFO` names
  the Windows `hipInfo` binary, and a gitignored `.moat.local` in the repository root
  (or the file `MOAT_LOCAL_ENV` names) is sourced first for host-local settings.

## Fleet hosts

- A fleet worker's background shell command is stopped at 2 hours, whatever `timeout` it
  asked for. A cold Triton run was killed that way at 120 of its 150 allowed minutes. For
  a GPU run that may go longer, start it with `setsid nohup <wrapper> &`, have the wrapper
  write an exit marker, and wait on the marker in foreground polls of under 10 minutes.
  Keep whatever makes the work resumable outside the process (there, a persistent
  `TRITON_CACHE_DIR`, so the killed run's compiles were not lost). (Pointcept)
  A test runner with a process pool (`multiprocessing`, `pytest -n`, `python -m
  warp.tests`) leaves its workers running when only the parent is killed or the harness
  stops it at its time limit. Orphans kept a hung kernel on a job's pinned GPU for over
  an hour, and every later run there stalled in module load, which looked like a port
  regression. `setsid` also gives such a run its own process group: record its id, stop
  the run with `kill -- -<pgid>`, and afterwards confirm with `amd-smi process -g <gpu>`
  that nothing of yours still holds the GPU. (warp-1.15)
  Do not take that id from `$!`: after `setsid nohup ./driver.sh &` in a non-interactive
  shell `$!` is the `setsid` wrapper's pid, which forks the real leader, so `kill -- -$!`
  kills nothing and a relaunch runs two drivers on one GPU. Read the group from `ps -o
  pid,pgid` on the driver's own command line, or start it with `setsid -w` or `setsid
  --fork` deliberately and record the child's pgid. (colabfold-cuda)
- A build script that writes its log or a pid marker at a fixed `/tmp` path (colabfold-cuda's
  `build.sh`) collides between two builds of the project on one host, such as a
  validator's hipcc build and a CUDA no-regression compile in another worktree: each
  overwrites the other's log, and a warning or error count taken from it describes neither.
  Grep the build script for fixed `/tmp` paths before running two builds at once; give each
  a private `/tmp` (`bwrap --dev-bind / / --tmpfs /tmp ...`) or run them one after the
  other, and take counts from each build's own captured stdout. (colabfold-cuda)
- Do not overwrite a job script under a running job. bash reads a script incrementally: a
  staged `steps.sh` replaced by `scp` while its job still had it open ended in a syntax
  error after every step had completed, and the batch state read FAILED. Stage a new
  directory, or wait for the job to leave the queue. (colabfold-cuda)
- Installing TheRock wheels into a job: the ROCm 10.x releases are on
  `https://stable.repo.amd.com/rocm/whl-next/`, installed into `$FLEET_VENV` only
  (`$FLEET_VENV/bin/python -m pip install --index-url ... "rocm[libraries,devel]==10.2.0"
  "rocm-sdk-device-<gfx>==10.2.0"`). The job guard refuses an install outside it, and any
  command whose text merely contains the two words of a pip install, even in a grep pattern
  or a heredoc of notes; write notes with the editor tool. (koboldcpp, wenet)
- Job venvs reach the base env's `amdsmi` through the base links, so after newer TheRock
  wheels go into `$FLEET_VENV` (10.2 over a 10.1 base) `torch.cuda.device_count()` reads 0:
  add a `.pth` putting `$(rocm-sdk path --root)/share/amd_smi` first (cuda-to-rocm
  diagnosis.md has the general case), and put the venv's and the SDK's `bin` first on PATH,
  or `cpp_extension.ROCM_HOME` resolves to the base env's SDK. (ColossalAI)
- Run a project's tests with `PATH=$FLEET_VENV/bin:$PATH`: a test that `pip install`s a missing
  module through `os.system` (wenet's tokenizer test) otherwise writes into the shared base env.
  Pre-install what tests install for themselves. (wenet)
- `pkill -f <pattern>` kills the worker's own shell, whose command line contains the whole
  command text (exit 144, nothing reported). Collect PIDs with `ps -eo pid,args | grep
  <pattern> | grep -v grep` into a file in one call and kill them in the next. (HierarchicalKV)
- ROS 2 without root (the container blocks user-namespace mounts): a private apt
  (`APT_CONFIG` with lists and cache in the job directory, `Dir::State::status
  "/var/lib/dpkg/status"`, `Debug::NoLocking`), `apt-get install --download-only`,
  `dpkg-deb -x` into `<job>/root`, then rewrite `/opt/ros/<distro>` and job-only `/usr/...`
  paths (including `PACKAGE_PREFIX_DIR` in CMakePackageConfigHelpers configs and Qt5's
  `"/usr/lib/x86_64-linux-gnu/../../"`), repoint dangling dev symlinks, and symlink in missing
  host entries, but not the host's top-level `include/*.h` or
  `c++`/`sys`/`linux`/`asm-generic` (FindCUDA turns them into `-I` ahead of libstdc++'s
  wrappers) and not the host's Ubuntu ROCm runtime (`libhsa-runtime64.so.1`,
  `libamdhip64.so.5`), and put `$ROCM_SDK/lib` first in `LD_LIBRARY_PATH`. Delete released packages the build replaces
  from source when their headers are unscoped. colcon hangs with `CMAKE_VERBOSE_MAKEFILE=ON`
  (one output line exceeds asyncio's 64 KiB reader limit). Fast DDS drops best-effort messages
  over about 500 KB on localhost (512 KB shared-memory segment): give it a profile with a
  64 MiB SHM `segment_size`. The cppcheck deb cannot run relocated. (autoware_universe)
- Host and toolchain diagnostics specific to MOAT's machines (the gfx1151 laptop's System32
  runtime, TheRock layouts per host) belong in project notes or memory, not in
  `cuda-to-rocm`. Its `windows.md`, `linux-host-setup.md` and `platform-limits.md` are
  written host-neutral: they describe a kind of machine (an integrated APU, a host with
  several identical cards), never one of ours, and the skills gate refuses "the gfx<n> host".
- `hip_link_win.py` and `HipCxx23Shim.cmake` have their canonical copies in
  `cuda-to-rocm/assets/`. Fix bugs there first, then re-copy into each fork that vendors
  them, so the copies do not drift and the next Windows CMake HIP port does not reinvent
  them. Each fork MUST vendor its own copy (conventionally `cmake/hip_link_win.py`), copied
  in and never symlinked or downloaded, because the work is meant to be upstreamed and a
  pull request cannot depend on a file that lives only in this repository. The asset's own
  docstring says none of this, since the vendored copy ships upstream. The only fork that
  carries `hip_link_win.py` is AMD-Ecosystem/alien (its origin): it is needed only with a
  clang-cl host and `-fgpu-rdc`, not by a port that uses the GNU-style clang++ throughout.
