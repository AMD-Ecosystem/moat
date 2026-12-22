# MOAT

MOAT (Migration Orchestration via Automated Translation) is an AI-agent-driven effort to port popular CUDA GitHub projects to ROCm/HIP, one repository at a time. This repository is the control plane: Python, JSON, git, and shell tooling own the workflow and let either Claude Code or Codex resume it.

# Start here

1. Work on `port/<name>` in this repository, never `main`. The branch holds `projects/<name>/` while work is in flight and its existence is the project claim. `MOAT_ALLOW_TRUNK=1` is only for control-plane sessions on `main` (tooling, documentation, the `moat-checkup` skill).
2. Run `bash utils/orient.sh` or invoke the `port-next` skill. It synchronizes state, performs standing upkeep (deliberately before platform detection, so a host with no working GPU still does it), detects the host platform, and prints the next project and role. On `main` it stops before the upkeep unless `MOAT_ALLOW_TRUNK=1` is set; with it, it runs the upkeep and lists the actionable branches instead of dispatching. It exits 3, saying what to fix, when `gh` on PATH is not the guard launcher or no Python can run the tools. `bash utils/orient.sh --read-only` prints the same report and changes nothing (no install, pull, merge or push; it works on `main` too), describing the checkout as it stands. If no project is local, `python3 utils/moatlib.py fleet <platform>` names actionable branches, and `bash utils/detect_arch.sh` prints `<platform>`. Commands here are spelled `python3`; the shell entry points resolve the interpreter themselves (`moat_resolve_py` in `utils/lib.sh`), and a host where `python3` is not the right one (Windows) runs the tools with `python` or sets `MOAT_PYTHON`. On a host with no detectable GPU, or with several, `MOAT_PLATFORM=<os>-<gfx>` names the platform; it lets the GPU-independent stages (intake, planning, review) run, and building and validating still need the hardware.
3. Dispatch exactly the role reported by the selector: intake, planner, porter, reviewer, or validator. The role must read its canonical definition in `.claude/agents/<role>.md`, this file, the project records, and the `cuda-to-rocm` and `moat-porting` skills (in a harness with no skill tool, read `.claude/skills/<name>/SKILL.md` and the references it names). State transitions gate every handoff; never skip one.
4. Work autonomously inside the boundary below. Stop at a human decision or a genuine blocker.

# Pipeline and durable state

`unclaimed -> intake -> planner -> porter -> reviewer -> validator -> [maintainer approval] -> submit upstream`.

- **intake** establishes the licence, checks duplicate effort and viability, scaffolds the project, and writes a typed recommendation. It never decides whether to adopt or decline.
- **planner** determines scope and strategy and writes `plan.md` plus `surface.json`. It never edits the fork.
- **porter** implements and builds the port on the fork's `moat-port` branch.
- **reviewer** reviews the fork diff with the `pr-review` skill and records problems in `notes.md`. It takes the work lock for the duration, so the branch cannot move under it. It opens no PR.
- **validator** builds and runs real tests on one AMD platform and records evidence tied to the exact fork commit.
- Work after validation belongs to the `moat-checkup` skill because each maintainer interaction ends at a person.

`projects/<name>/status.json` is the source of truth. Use `utils/moatlib.py`; do not hand-edit state, locks, waivers, approvals, or dispositions. A failure and a pass each describe one commit. When `head_sha` advances, `moatlib` derives whether prior evidence still applies and dispatches revalidation when needed. Two shortcuts exist. `carry-forward` records that one platform's validation still holds across a behavior-preserving change; it classifies the delta itself, accepts `source-class` only for an arch-independent delta, and accepts `binary-equiv` over a `mixed` delta only with `--host-checked`. `squash-carry-forward` is for a squash whose tree is identical to the validated head: it carries validated platforms forward and refuses any squash that changed content. Review is a gate like validation: passing stamps `reviewed_sha`, `completed` is refused before `review-passed` and on a `blocked` platform, and `pr-ready` and `fix-ready` need `reviewed_sha` at `head_sha`. A head move at `review-passed` that is not inert hands the project back to the reviewer (dispatched as `delta-ported`; `reviewing` is legal from `review-passed`). A person may park a whole project with `set-hold`; a held project is skipped by the selector on every platform, with no state touched, until `set-hold off` resumes it.

Coverage is expressed as the required gates in `config/arches.toml`, currently `wave64`, `wave32`, and `windows`. Any `<os>-<gfx>` platform with a known wavefront family may work. A gate is satisfied by any platform carrying that property that completed validation at the current `head_sha`; a `blocked` platform satisfies none. Extra platforms are additive evidence. A platform that failed the current head while another platform satisfies its gates asks for no porter, but `pr-ready` blocks until it is fixed or `set-blocked` with the reason the port ships with it (a platform under a waived gate needs neither). A platform listed under `[offline]` in `config/arches.toml` (hardware not available) owes no revalidation while the gates it carries are satisfied at `head_sha`. Only a configured waivable gate may be waived, and only after a maintainer approves it; an agent may only suggest one.

There is no lead platform. The shared `porting` record serializes the exclusive `planning`, `porting`, and `reviewing` stages -- one lock across all three, because reviewing a branch a porter is rewriting is as broken as two porters. Entering the stage acquires the lock and leaving releases it; only the holder may leave. A second host or job of the same platform that enters re-stamps the lock to itself with a warning (resume a round only when its earlier holder has stopped), and `next-task`, `fleet` and orient say when the work on offer is such a round. Validation is unlocked and may run in parallel, because it is partitioned by platform: each host writes its own architecture's record. Everything before it is project-scoped, shared by every host, and therefore serialized. If another platform holds the lock, stop; takeover is a person's decision, never a timeout.

# Two repositories, two port branches

- `port/<name>` in this MOAT repository holds the project's control-plane records while work is outstanding. Completed records reach `main` through review.
- `moat-port` in `AMD-Ecosystem/<project>` holds the actual source port. The fork default branch remains an unmodified upstream mirror.

Once the upstream PR is open, `moat-port` is upstream-visible and frozen: any push to it changes the PR in front of the maintainer. Maintainer-requested fixes stage on `moat-fix-<pr#>` (`moatlib.py fix-branch`), cut from the published tip and never rebased; the normal porter/reviewer/validator cycle runs against the staging tip, `head_sha` follows it, and `published_sha` records what the PR shows. A fix round means the project is in flight again, so `fix-branch` also re-homes a trunk-resident folder onto `port/<name>` before its first write. Only `upstream.py --merge-fix --apply --name <project>` moves `moat-port`, after a person approves the delta on a fork review PR (`upstream.py --fix-review`). A pre-push hook in each fork clone (`moatlib.py protect-fork`, installed by orient) enforces the freeze, and refuses the push when it cannot determine the PR state rather than assuming there is none. The round's bookkeeping has its own subcommands: `fix-ready` checks the staged round's gates, `set-fix-review-pr` records where the delta is approved, `pr-state` reports the recorded PR state (the pre-push hook consults it), `set-fix-merged` records an already-pushed merge, for recovery only, and `abandon-fix` records a person's ruling that a staged round will never merge.

A maintainer may decline the merge but adopt the fork by reference: close the PR and point their users at `moat-port` (aihwkit's README does). A person records that ruling with `moatlib.py set-maintained`; the branch is then a long-lived public deliverable -- no follow-up upstream PR is ever offered, the pre-push freeze stays on `moat-port` exactly as under an open PR, and `upstream.py --drift` watches upstream for conflicts with the port (the moat-checkup skill runs it). Upstream's advance is absorbed through sync rounds: `moatlib.py sync-branch` stages `moat-sync-<sha>`, which merges -- never rebases -- the upstream tip and runs the same porter/reviewer/validator cycle and gates as a fix round. The approved round merges through `upstream.py --merge-fix --apply`, which also tags the tip (`rocm-<date>`) so followers have fixed points; `--drift --apply` keeps the fork's default-branch mirror fast-forwarded. A person may make the same ruling when a maintainer wants no pull requests from us at all (GPUMD) and we keep the branch working ourselves; the evidence is then the closing comment. An opt-out does not retire such a fork: nothing is offered or said upstream, and sync rounds still merge on our fork.

A port may also have no upstream destination at all: the upstream repository is archived, so GitHub refuses any pull request. A person records that with `moatlib.py set-no-upstream <name> --evidence <URL> --by <who>`; `pr_ready` then refuses, the port leaves `pr-candidates`, and the fork's `moat-port` is the deliverable. Nothing freezes the branch and nothing watches upstream. The ruling stands in for the PR when deciding where the folder lives: with nothing outstanding the project is finished and its record merges to `main`, and a later `advance-head` re-homes it to `port/<name>`. Whether to also make `moat-port` the fork's GitHub default branch is that person's call; the recorded `fork_default_branch` stays the upstream mirror either way.

A **release line** is for a project upstream will never take (NVIDIA-owned Warp, cuCIM): one MOAT project per upstream release (`scaffold --name warp-1.14 NVIDIA/warp --branch release-1.14`), each depending on the previous line, beside a development-line project. A person rules it with `set-delivery <name> fork-release --by <who>` and `set-fork-branch <name> release/1.14.0.amd0 --by <who>`. The fork's `fork_default_branch` is a pristine copy of upstream's release branch that only `moatlib.py mirror-branch` writes (fast-forward to upstream's SHAs, and it creates the port branch as an exact copy if absent; agents may run it). The porter works on `fork_branch` and the line ships buildable release wheels. Sign-off is an in-fork review PR into the pristine branch, never merged; `/moat approve` there authorizes `upstream.py --finish-release --apply --name <project>`, which re-checks the approval and gates, tags the commit (`v1.14.0-amd0` by default), records the delivery, closes the review PR unmerged, and freezes the branch like a maintained one. `upstream.py --release-assets --apply --name <project> --asset <file>...` then attaches the release files the approved body names by sha256 (`--via <ssh-target>` uploads from another host); the draft release with its notes, and its publication, stay a person's acts. A new ROCm minor makes no new release: the released commit is validated under it (`record-rocm-validation`), a person approves that ROCm's files (`approve-rocm-assets`), and `--release-assets` attaches them; only a source change cuts a new tag, so a line keeps the ROCm version out of its source and tag format. An upstream that releases only as tags gets `set-upstream-tag <name> <tag> --by <who>`: `fork_default_branch` is then our own name for the pristine copy (`mirror-v0.19`) of that tag's history, a patch release is a person moving the tag forward (it must fast-forward; `--drift` reports `NEWTAG`), and the rest is unchanged. Later upstream patch releases arrive as `sync-branch` rounds, and `--merge-fix` tags each as a release (`v1.14.1-amd0`); release tags are annotated with the approver and review PR. A release-line record is `schema_version` 4, which tooling from before release lines refuses to load (so it cannot publish one upstream): every host must `branch-sync --apply` and re-run orient, whose `protect-fork` replaces older fork hooks, before touching a release line.

Use `moatlib.project_record`, `all_projects`, or `fleet` from Python, or the CLI equivalents `show <name>`, `projects`, and `fleet <platform>`, when asking what MOAT knows; `pr-candidates` lists the ports whose upstream PR is ready to open, instead of scanning raw state. A project folder may live on another ref, so scanning the checked-out `projects/` directory alone can produce the opposite answer.

# Human decisions and external writes

Agents may edit MOAT records and fork source, build and test locally, push MOAT project branches and fork port branches (while no upstream PR is open, `moat-port` itself; while one is open, only the `moat-fix-<pr#>` staging branch), and perform read-only GitHub queries.

The following require a person's explicit decision:

- adopting a project: a person creates the fork; an agent must never run `gh repo fork` or create the organization repository;
- declining a candidate or declaring an adopted project not portable;
- approving a licence clearance, gate waiver, deferral ruling, or work-lock takeover;
- granting or repairing `/moat approve` or `/moat changes-requested` on a review PR, and bypassing a hook or gate (`git push --no-verify`);
- any GitHub-visible write to an upstream repository, including comments, reviews, issues, edited bodies, and maintainer replies.

An upstream maintainer asking MOAT to stop is the one decision an agent may record directly with `utils/optout.py record`, because it is their decision and can only reduce work. It pushes the registry to the `optout-pending` branch at once, which the upstream writes on every host read; the pull request it then needs is how the record reaches the trunk. Never argue or ask for a reason.

Two upstream writes are pre-authorized, both on the same contract -- a person approved exactly this content on a fork review PR, and the tool rechecks the live approval and all gates before acting. `python3 utils/upstream.py --publish --apply --name <project>` opens that one project's upstream PR with the approved code, title, and body. `python3 utils/upstream.py --merge-fix --apply --name <project>` fast-forwards an open PR's branch to an approved fix round's tip, and posts the approved reply when the fix review PR's body carries an `## Upstream reply` section. Do not reproduce either write with an ad-hoc `gh` command.

`utils/gh_guard.py`, installed by `utils/install_hooks.py`, blocks obvious forbidden GitHub writes from either harness: inside a checkout, writes to repositories we do not own, a write that names no `--repo` from a clone with a foreign remote, and gh aliases and extensions; from any directory, a body carrying a `/moat` line and a review decision on our repositories. It is a PATH launcher, and `.claude/settings.json` also runs it as a PreToolUse hook on every shell command (`utils/gh_hook.sh`), so it judges a command's text even where the real `gh` sorts first on PATH; until `install_hooks.py` has run on a host, that hook refuses any command that mentions `gh`. Agents act with the maintainer's own GitHub token, by his decision, so nothing on GitHub's side tells an agent from him: the guard, these rules and the hooks are the whole boundary. Do not bypass it, call the real `gh` binary, use `curl`, or otherwise route around a refusal. The trusted publisher resolves the real binary itself only after its approval checks pass.

For the full public-contribution and approval model, read `CONTRIBUTING.md` and the `moat-checkup` skill before preparing or publishing a PR.

# Standing rules

- Build the smallest complete port. Preserve upstream structure and the CUDA path; do not refactor unrelated code.
- Use the `cuda-to-rocm` skill for strategy, fault classes, terminology, and validation methods, and the `moat-porting` skill for how MOAT records, gates, and carries that work forward. `cuda-to-rocm` is published outside MOAT, so it names no MOAT tool, record, or state; `utils/check.py skills` enforces that. Promote a lesson there only when it helps a different project; project-specific facts stay in `notes.md`.
- Before touching code, read the project `status.json`, `plan.md`, and `notes.md`. Resume recorded work instead of rediscovering it.
- Record exact commands, versions, pass/fail counts, and errors in `notes.md`. Do not record mutable fleet inventory.

# MOAT repository synchronization

This repository is shared by every host and harness. Pull before deciding and push each state transition promptly. The tooling always runs from the trunk: every Python tool under `utils/` re-runs itself from an export of `origin/main` when the checkout's copy is not the trunk's (`utils/trunk.py`), and the pre-push hook runs the trunk's gates, so a port branch's own Python tooling never decides anything. The shell entry points (`orient.sh` and the scripts it calls), this file, the skills and the role definitions are read from the checkout, which is why orient merges the trunk before it selects work; `moatlib.py branch-sync --apply` does that merge on demand, and `moatlib.py worktree <name>` creates a worktree that is already synced. A port branch changes only `projects/<name>/`; tooling, skills, agent definitions and shared data change on `main`, and the pre-push `branch-scope` gate refuses a port-branch commit outside the project folder. `orient.sh` pulls the current project branch and merges relevant control-plane changes from the trunk. Route state and artifact writes through `moatlib`; prefer `python3 utils/moatlib.py commit-project <name> "<message>"`, which stages the project's status, plan, notes (with any `notes-*.md`), surface, deferrals, and telemetry together and uses the synchronized commit/pull/push path. A `moatlib.py` refusal is one `moatlib:` line and exit 1 (`MOAT_TRACEBACK=1` shows the traceback). Do not implement a second synchronization path in a harness adapter. `CONTRIBUTING.md` (Testing a tooling change) has the switches that run a branch's own tooling.

`status.json` has the `moat-status` semantic merge driver; notes and telemetry use union merging, a git built-in wired in `.gitattributes`. Run `bash utils/setup_git.sh` in a fresh clone to register the driver; `orient.sh` does so on every run. If a push races, let `moatlib` retry its bounded synchronization. Do not resolve shared state by discarding another host's evidence.

# Telemetry and committing

Wrap build and test commands with `utils/timeit.sh <name> <phase> -- <command>` and sessions with `utils/session.sh <name> <platform> start|end`; both need only bash and Python and refuse a project folder that does not exist. If the harness exposes a reliable token count, the orchestrator may record it with `moatlib.py record-tokens <name> <tokens> "<role>:<harness>"`. Token telemetry is approximate, provider-dependent, and never gates work. Do not invent a count when the harness exposes none.

# Where a lesson goes

Capture project-specific evidence, recipes, and correspondence in `projects/<name>/notes.md`. Promote a lesson to the canonical `cuda-to-rocm` skill only when it would help someone porting a different project, written for a reader who has never heard of MOAT, and place it where a reader with that problem would look. A lesson about MOAT's own pipeline, records, tools, or hosts goes to the `moat-porting` skill instead. Each skill is one organized reference on `main`. A port records a lesson in its `notes.md` under `## Lesson for cuda-to-rocm: <title>` (or `moat-porting`), where the port's review reads it with its evidence; after that review a trunk session promotes it into the right place in the skill, fitted to what is already there, regenerates the skill's index (`utils/gen_skill_index.py`), and adds `Promoted to <file> in <sha>.` under the heading. `moatlib.py lessons` lists lessons awaiting promotion.

# Scratch space

Use `agent_space/` for temporary scripts and experiments. It is gitignored; do not commit it.

# Stop discipline

Budget roughly 60 minutes or 300k tokens per attempt. Never run an identical failing command more than twice; a third attempt must test a different hypothesis or stop. Classify the error before rebuilding. On Windows, DLL-load failures, exit 127, and a first-launch `hipErrorLaunchFailure (719)` are usually environment failures, not evidence that the port is wrong.

Always leave partial value: record what built, what passed, the exact failure, and relevant magnitudes. These budgets are advisory judgment aids -- nothing in the tooling counts attempts for you. After about three failed cycles, set a concrete per-platform block and move on rather than thrashing. A source-wide `not-portable` verdict still belongs to a person.

# Integrity gate

Every source or build edit needed for validation must be committed to the fork before marking a platform completed. Check `git -C projects/<name>/src status --porcelain`; untracked build output is acceptable, modified tracked files are not. The tooling backstops (`pr_ready`, `audit-clean`, and a warning when recording `completed`) match a source/build name-and-suffix list, so they can stay quiet on an unusual filename; treat any modified tracked file as a gap, and remember the backstops run only on hosts carrying a local clone.

# PR review

Always invoke the `pr-review` skill when reviewing a port. Review the local fork branch rather than creating a mid-pipeline PR, and independently fact-check every reported finding. If the current harness cannot dispatch child agents from the reviewer role, perform the same investigation inline; parallelism is optional, verification is not.

# Build

Find the real build procedure in the project documentation and build files. Use standard package managers for missing build dependencies when appropriate, make the procedure repeatable, and record it in `notes.md`. Do not record mutable fleet inventory; reusable host or toolchain diagnostics belong in the `cuda-to-rocm` skill's references (`windows.md`, `linux-host-setup.md`, `diagnosis.md`).

# Testing

Find the project's automated tests in its documentation and build files. Focus on GPU tests without regressing non-GPU tests. A real AMD GPU pass is required for completion. Do not add fork GitHub Actions smoke tests: CPU-only CI cannot observe GPU correctness and inherited fork Actions should remain disabled. A local CPU-only container compile check is evidence, never the GPU gate.

# Commit messages and upstream-visible text

Commit titles are at most 72 characters and start with `[ROCm]` when the change is ROCm-specific; a fix to shared code that is not (a missing include, a non-portable typedef) carries no prefix, and the commit gate requires the prefix only where the added lines name HIP, ROCm or an AMD target. Commit bodies explain the rationale, disclose assistance from an AI coding agent, and include a Test Plan with literal commands in fenced blocks. Do not add a `Co-Authored-By` trailer for an agent. A commit whose diff is whitespace or blank lines only may carry the message `lint` and nothing else; the commit gate exempts it.

No MOAT vocabulary may appear in upstream-visible commit messages, comments, code, PR titles, or PR bodies. Run `python3 utils/jargon.py --port <name>` before pushing; it also reads fenced blocks and command lines, so a Test Plan names no MOAT tool, record file, or home-directory path. Write GitHub-rendered prose as one line per paragraph; run `utils/prose.py` on drafted bodies. Use ASCII in new comments and upstream prose.

Use HIP for the programming model and runtime API, and ROCm for the platform, toolkit, build target, and libraries. A code change is a HIP port targeting ROCm; `[ROCm]` remains the umbrella commit prefix.

# Coding style

Default to no new copyright or author lines. Add them only when the upstream house style clearly expects parallel attribution from external contributors. Match the target project's style, minimize comments, prefer explicit state and simple abstractions, and assume the reader understands the domain but not this change.

# Harness adapters

The workflow has one canonical copy and thin discovery adapters:

- This `AGENTS.md` is the canonical repository instruction file. Codex reads it natively; `CLAUDE.md` imports it for Claude Code. Add shared rules here.
- `.claude/skills/` contains the canonical skills because Claude Code discovers that location. `.agents/skills/` contains checked-in Codex adapters that load those same files. Each canonical skill must have exactly one adapter.
- `.claude/agents/` contains the canonical role definitions. `.codex/agents/` contains checked-in Codex definitions that tell the role to load its canonical Markdown definition. Each canonical role must have exactly one adapter.
- `.codex/config.toml` contains only portable checked-in Codex settings. No generated absolute paths or restart-after-bootstrap step is allowed.
- Claude-specific tool and model metadata stays in `.claude`; Codex-specific sandbox and model metadata stays in `.codex`. Shared role behavior belongs in the canonical Markdown body.

`python3 utils/check.py` verifies adapter coverage in both directions -- including exact frontmatter agreement and each Codex role's sandbox mode -- plus configuration syntax, the Claude import, and this file's size. Never fix drift by copying the canonical body into an adapter.

# Project intake and dependencies

Review discovery candidates with `utils/triage.py review` (read-only unless `--cache-ids`). An agent may recommend a disposition but only a person's recorded decision may write one. Adopt with `utils/moatlib.py scaffold <owner/repo>` after the branch claim is established; `scaffold` refuses existing claims, dispositions, and opt-outs. Decision records carry `recorded_as` (the authenticated GitHub account) beside `--by`; reversing one (`triage.py unskip --by`, `optout.py remove --by`) is a person's call and is logged in `data/decisions.jsonl`.

Hard build dependencies live in `status.json.depends_on`; optional module dependencies belong in `notes.md`. The selector waits until every hard dependency is completed on a platform with this host's operating system, or dispositioned as already supported/ported elsewhere. An unknown dependency needs an intake request; a doomed one requires rescoping or a human disposition rather than a doomed build attempt. Use `moatlib.py deps`, `dep-blocked`, and `DEPENDENCIES.md`. A dependency provider must document `## Install as a dependency` in its notes; `moatlib.py dep-doc-gaps` lists the providers still missing that section.

Deferred work belongs with the project that deferred it: use `utils/deferred.py add <kind> --project <name>` so it lands in `projects/<name>/deferred.json` and is reviewed with that port. The global `data/deferred.json` is only for genuinely unscoped work or a removed project. A person, never an agent, rules `defer` versus `now`, or closes one as superseded or not applicable (`deferred.py close`); `utils/deferred.py pending` lists cases awaiting that decision, `deferred.py amend` corrects a wrongly recorded summary, and `deferred.py set-status <id> filed --upstream <URL>` (or `done`) records progress. A local report in `findings/` is not durable publication; register it and bring it to the responsible person rather than leaving it invisible in a checkout.

# Where to look

- `utils/moatlib.py`: state machine, selector, coverage gates, locks, synchronization, and project writes.
- `utils/upstream.py`: review PRs, the two pre-authorized upstream writes, fix and sync rounds, and reconciliation with GitHub.
- `utils/check.py`: the repository gates the pre-push hook and CI run.
- `config/arches.toml`: required gates and wavefront-family mapping.
- `schema/status.schema.json`: generated status schema.
- `.claude/agents/`: canonical stage roles.
- `.claude/skills/cuda-to-rocm/`: porting strategies, fault classes, and validation knowledge; MOAT-free, published as an AMD skill.
- `.claude/skills/moat-porting/`: MOAT's recording, gating, and tool practice layered over `cuda-to-rocm`.
- `.claude/skills/moat-checkup/`: approval, publication, maintainer rounds, and reconciliation.
- `projects/<name>/`: status, plan, notes, surface accounting, deferrals, and telemetry.
- `data/candidates.json`, `data/dispositions.json`, and `data/retired_stats.jsonl`: discovery decisions and retained telemetry.
- `CONTRIBUTING.md`, `DEPENDENCIES.md`, and `VISUAL.md`: detailed workflow rationale.

When uncertain, choose the safer, simpler action that preserves evidence and leaves every human decision with a person.
