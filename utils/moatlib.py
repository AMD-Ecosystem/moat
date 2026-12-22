#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""MOAT control-plane library: schema, per-platform state machine, cross-platform
gating + regression guard, validated status.json writes, and the single
git-sync write path. Also a small CLI used by orient.sh and the agents.

status.json is the source of truth. The three AMD targets share one fork branch,
so any HEAD advance re-validates the platforms that already passed (see
advance_head). State transitions are validated; illegal jumps raise."""

import os
import argparse
import atexit
import collections
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

# The checkout this acts on. MOAT_REPO is set when the trunk's copy of the tools runs
# against another checkout (see trunk.py); config and schema come from TOOLS_ROOT.
TOOLS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ["MOAT_REPO"]).resolve() if os.environ.get("MOAT_REPO") else TOOLS_ROOT
PROJECTS = REPO_ROOT / "projects"
# The interpreter's name, for a command a message tells someone to run. It was
# spelled `python3`, which a Windows host does not have (or has as something else).
PY = Path(sys.executable).stem if sys.executable else "python3"
SCHEMA_VERSION = 3
# Records are migrated in place, one ref at a time, so a checkout must not refuse the
# ones the migration has not reached yet -- load_status validates, and a hard bump
# makes every record unreadable the moment it lands. The window is one version wide
# and closes when the migration finishes.
#
# 3 is a real break rather than an addition: `revalidate` became a `completed` block
# whose validated_sha is not the head, so a version-2 reader would see that block and
# conclude the arch is up to date on code it has never run.
#
# 4 marks a RELEASE LINE record (set_delivery writes it, and only there): such a
# project must never be offered upstream, and tooling from before release lines
# ignores the `delivery` field it does not know -- its --publish would open a real
# upstream PR on the line's approval. Its load_status rejects version 4, and every
# publish route snapshots the approval through load_status before it opens
# anything, so old tooling fails closed on these records instead. Ordinary records
# stay at SCHEMA_VERSION; nothing migrates them.
RELEASE_SCHEMA_VERSION = 4
READABLE_SCHEMA_VERSIONS = (2, 3, 4)

def _load_arches():
    """config/arches.toml is the single source of truth for gates.

    It defines RULES, not a roster: which gates are required, which may be waived,
    and how a wavefront width follows from an architecture family."""
    with open(TOOLS_ROOT / "config" / "arches.toml", "rb") as f:
        cfg = tomllib.load(f)
    waves = {fam: gate for gate, fams in cfg["wave"].items() for fam in fams}
    return (waves, cfg["gates"]["required"], set(cfg["gates"].get("waivable", [])),
            set((cfg.get("offline") or {}).get("platforms", [])))


WAVE_BY_FAMILY, REQUIRED_GATES, WAIVABLE_GATES, OFFLINE_PLATFORMS = _load_arches()

# A platform is an architecture on an operating system. Any host that reports a GPU
# has one, so this validates the FORM rather than checking membership of a list --
# a new GPU must not need a config edit, a schema change, or a release to be usable.
PLATFORM_RE = re.compile(r"^(linux|windows)-(gfx[0-9a-f]+)$")


def parse_platform(platform):
    """(os, gfx) for a well-formed platform, else (None, None)."""
    m = PLATFORM_RE.match(platform or "")
    return (m.group(1), m.group(2)) if m else (None, None)


def wave_of(gfx):
    """The wave gate for an architecture, or None if its family is unknown.

    Longest prefix wins, so gfx11xx matches the RDNA family rather than the gfx1
    that is a prefix of it."""
    for fam in sorted(WAVE_BY_FAMILY, key=len, reverse=True):
        if gfx.startswith(fam):
            return WAVE_BY_FAMILY[fam]
    return None


def gates_for(platform):
    """The gates a platform satisfies: its wavefront width, plus its OS."""
    os_name, gfx = parse_platform(platform)
    if not os_name:
        return set()
    w = wave_of(gfx)
    return ({w} if w else set()) | {os_name}


def platform_problem(platform):
    """Why this platform string is unusable, or None if it is fine.

    An unknown architecture family is reported rather than assumed: guessing a
    wavefront width wrong under-allocates shared memory and corrupts device
    memory silently, which is far worse than refusing until someone adds a line."""
    os_name, gfx = parse_platform(platform)
    if not os_name:
        return (f"{platform!r} is not a platform: expected <os>-<gfx>, "
                f"e.g. linux-gfx90a or windows-gfx1201")
    if wave_of(gfx) is None:
        return (f"{platform}: no wavefront width known for {gfx}. Add its family to "
                f"[wave] in config/arches.toml -- do not guess, a wrong width "
                f"mis-sizes shared memory without failing")
    return None


def validations(obj):
    """Per-arch validation records -- status.json's `platforms` map."""
    return obj.get("platforms") or {}


PORT_BRANCH = "moat-port"  # the topic branch that holds the port on each fork


def upstream_visible_branch(obj):
    """The fork branch whose commit messages the maintainer will actually read.

    Normally `moat-port`. But while a fix round is staged, it is the round's staging
    branch: `upstream.py --merge-fix` fast-forwards the open pull request's branch to
    exactly that tip, so the round's commits become the published ones. Judging
    `moat-port` during a round inspects only the tip that is already published and
    silently passes the very commits the round is adding -- a gate that reports clean
    while looking at the wrong branch is worse than no gate.

    `fix` is cleared when a round merges (see set_fix_merged), so this falls back to
    the port branch on its own once the round is over.
    """
    fix = obj.get("fix") or {}
    return fix.get("branch") or obj.get("fork_branch") or PORT_BRANCH


# How a finished port is delivered when it is not an upstream pull request. The one
# mode so far is a RELEASE LINE: upstream will never take the port (NVIDIA-owned
# projects such as Warp and cuCIM), so each upstream release gets its own MOAT
# project whose deliverable is a branch MOAT owns in the fork. The fork carries a
# pristine copy of upstream's release branch under upstream's name and SHAs (the
# recorded fork_default_branch, which is also the review base), the port branch
# (fork_branch, e.g. `release/1.14.0.amd0`) starts as an exact copy of it, and a
# person's `/moat approve` on the in-fork review PR leads to a tag and a freeze
# instead of an upstream publish (`upstream.py --finish-release`).
DELIVERY_MODES = ("fork-release",)
# `release/1.14.0.amd0` -> version 1.14.0, revision 0 -> tag v1.14.0-amd0. The
# format is per project (set-delivery --tag-format) because naming is the release
# owner's call; the default is the convention the first release lines were given.
DEFAULT_RELEASE_TAG_FORMAT = "v{version}-amd{rev}"
_RELEASE_BRANCH_RE = re.compile(r"(\d+(?:\.\d+)*)\.amd(\d+)$")
_TAG_FIELDS = ("version", "rev", "name", "branch")


def release_line(obj):
    """Is this project a release line (delivered as a tagged fork branch, never an
    upstream PR)?"""
    return ((obj or {}).get("delivery") or {}).get("mode") == "fork-release"


def upstream_source(obj):
    """(refname, label) of what a release line's pristine mirror copies upstream.

    Normally upstream's branch of the same name as `fork_default_branch` (Warp
    cuts release-1.14). Many upstreams cut a release only as a TAG on their main
    branch (CV-CUDA, aihwkit, cuSZ); for those `upstream_tag` names it, and the
    fork's `fork_default_branch` is our own name for the pristine copy of that
    tag's history. The mirror invariant is unchanged: it holds upstream's commits
    and nothing else, written only by fast-forward. Fetch the refname into a
    local ref and peel it with `^{commit}`, because a tag may be annotated."""
    tag = (obj or {}).get("upstream_tag")
    if tag:
        return (f"refs/tags/{tag}", f"tag {tag}")
    base = (obj or {}).get("fork_default_branch") or "main"
    return (f"refs/heads/{base}", base)


def upstream_source_tip(obj):
    """The commit upstream's source ref names right now, read with ls-remote
    (peeled, so an annotated tag answers with its commit), or ''."""
    ref, _label = upstream_source(obj)
    r = subprocess.run(["git", "ls-remote", obj["upstream_url"], ref, f"{ref}^{{}}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    if r.returncode:
        return ""
    rows = {n: sha for sha, n in (line.split("\t", 1) for line in r.stdout.splitlines()
                                  if "\t" in line)}
    return rows.get(f"{ref}^{{}}") or rows.get(ref) or ""


def release_delivered(obj):
    """Has this release line been signed off, tagged and frozen? From then on its
    port branch is a public fixed point exactly like a maintained branch: it moves
    only through sync rounds (sync_branch) and the approved merge."""
    return bool(release_line(obj) and (obj or {}).get("release"))


def tag_format_fields(fmt):
    """The fields a tag format names, or ValueError. Parsed with the same
    machinery str.format uses, so what passes here cannot raise there: only bare
    fields from _TAG_FIELDS, no conversion, format spec, attribute or index, and
    no stray brace."""
    import string
    used = set()
    try:
        parsed = list(string.Formatter().parse(fmt))
    except ValueError as e:
        raise ValueError(f"tag format {fmt!r} does not parse: {e}")
    for _lit, field, spec, conv in parsed:
        if field is None:
            continue
        if field not in _TAG_FIELDS or spec or conv:
            raise ValueError(f"tag format {fmt!r}: {{{field}"
                             + (f"!{conv}" if conv else "")
                             + (f":{spec}" if spec else "")
                             + f"}} is not one of the plain fields "
                               f"{', '.join('{' + f + '}' for f in _TAG_FIELDS)}")
        used.add(field)
    return used


def branch_release_version(obj):
    """(version, rev) from a fork_branch ending in <version>.amd<rev>, or None."""
    m = _RELEASE_BRANCH_RE.search(obj.get("fork_branch") or "")
    return (m.group(1), int(m.group(2))) if m else None


def release_tag(obj, tag_format=None, version=None, rev=None):
    """The tag a release line's approved commit gets. Raises ValueError when the
    format names a field the record cannot supply, so a bad format is refused when
    a person records it rather than when the approved release is being finished.
    `version`/`rev` override what the port branch name says: a patch sync names
    the upstream version it absorbed (release_sync_tag)."""
    fmt = tag_format or (obj.get("delivery") or {}).get("tag_format") \
        or DEFAULT_RELEASE_TAG_FORMAT
    used = tag_format_fields(fmt)
    branch = obj.get("fork_branch") or ""
    fields = {"name": obj.get("name") or "", "branch": branch}
    if used & {"version", "rev"}:
        derived = branch_release_version(obj)
        if not derived and (version is None or rev is None):
            raise ValueError(
                f"tag format {fmt!r} derives {{version}}/{{rev}} from fork_branch, "
                f"and {branch or '(unset)'!r} does not end in <version>.amd<rev> "
                f"(e.g. release/1.14.0.amd0) -- record the port branch first "
                f"(set-fork-branch), or give a format without those fields")
        fields.update(version=version if version is not None else derived[0],
                      rev=str(rev if rev is not None else derived[1]))
    tag = fmt.format(**fields)
    if not valid_ref_name(f"refs/tags/{tag}"):
        raise ValueError(f"tag {tag!r} (from {fmt!r}) is not a valid git tag name")
    return tag


def valid_ref_name(ref):
    """git's own answer to whether `ref` is a legal ref name. Asked of git rather
    than re-implemented, because the rules (no `..`, no `@{`, no trailing `.lock`,
    ...) are git's and a home-grown subset is how a branch nobody can push gets
    recorded."""
    r = subprocess.run(["git", "check-ref-format", ref], capture_output=True)
    return r.returncode == 0


def default_fork_slug(obj, org="AMD-Ecosystem"):
    """`owner/repo` of the fork when none is recorded: the organization's fork
    carries the UPSTREAM repository's name, not the project's. They used to be
    assumed equal, which a release line breaks by construction -- `warp-1.14` is a
    project against NVIDIA/warp whose fork is AMD-Ecosystem/warp."""
    url = (obj.get("upstream_url") or "").rstrip("/").removesuffix(".git")
    repo = url.rsplit("/", 1)[-1] if "/" in url else ""
    return f"{org}/{repo or obj.get('name')}"

# Where the PORT is. One fork, one answer, so this is a property of the project and
# never of an architecture -- there is no such thing as "screened on gfx90a".
#
# The upstream PR is NOT in here. It is one fact about the project too, but an
# orthogonal one: opening it changes nothing any arch validated, and parking it on an
# arch's record overwrote that arch's real state (a merged PR rendered as an unknown
# status in the README because `upstream-landed` had displaced `completed`). It lives
# in `pr_state` -- see PR_STATES.
STAGE_TRANSITIONS = {
    # awaiting-fork is reachable from unclaimed because that is what intake does: it
    # screens an unadopted project and parks it for the fork decision, in one step.
    # Requiring screened first made the documented instruction illegal, and agents
    # compensated by transitioning twice -- which worked, and hid the contradiction.
    "unclaimed": {"screened", "awaiting-fork"},
    "screened": {"awaiting-fork", "planning"},
    # `planning` exists to be ACQUIRED. A planner writes plan.md, which is one shared
    # artifact on a shared branch, and two of them produce two different strategies
    # that no merge can reconcile -- plan.md has no merge driver, so the second push
    # hard-conflicts and one analysis is stranded. The porter had this solved and the
    # planner did not, on the reasoning that only the fork needs serialising.
    #
    # unclaimed and screened had direct `-> planned` edges from before the lock
    # existed, and they survived its introduction -- a planner taking either one wrote
    # plan.md having never entered the stage that serialises writing it. Removed:
    # any route that is about to WRITE a plan goes through `planning`. The stages
    # that RESTORE an already-written plan (awaiting-fork, awaiting-upstream,
    # not-portable below) keep their direct edge, because re-entering `planned`
    # there records a fact about an existing plan.md, not a new analysis.
    "planning": {"planned", "screened"},
    "awaiting-fork": {"screened", "planned", "porting"},
    "awaiting-upstream": {"planned", "porting", "unclaimed"},
    # The porter reaches awaiting-fork when it finds no fork to push to, which
    # porter.md has always instructed and the table has always refused.
    "planned": {"porting", "awaiting-upstream", "awaiting-fork"},
    # `delta-ported` is reached THROUGH `porting`, not around it. It used to be a
    # direct hop from changes-requested/validation-failed, which meant a fix could
    # be written to the fork without ever entering the one state that takes the
    # fork-write lock -- so two archs recovering from the same failed validation
    # could both write it. No project has ever been in delta-ported, so routing it
    # this way costs nothing and closes the hole.
    "porting": {"ported", "delta-ported"},
    # `reviewing` exists to be ACQUIRED, for the same reason `planning` does. A review
    # reads one shared branch and writes one shared verdict, and the verdict is the
    # part that races: `ported` has two legal exits and whichever reviewer writes
    # second wins, so a second reviewer finding nothing can overwrite a first one's
    # changes-requested and send a port with recorded findings on to validation.
    #
    # The sharper failure needs no race at all. The porter's lock only excludes other
    # LOCK HOLDERS, and a reviewer held nothing, so a porter could legally take the
    # lock and rewrite the branch mid-review -- which is exactly what happened to
    # HEonGPU: a review of 5d99b8f..4ceabb2 was overtaken by two porter commits and
    # its analysis was stale before it could be recorded. Reviewing under the same
    # lock the porter takes is what makes the branch hold still.
    #
    # Reviewing is the last project-scoped stage. Validation stays unlocked because it
    # is partitioned by platform -- each host writes its own arch's record and no two
    # want the same one -- while review has no such partition, which is why it is the
    # stage that collides.
    "ported": {"reviewing"},
    "delta-ported": {"reviewing"},
    # Both origins are exits, so releasing a review without a verdict puts the project
    # back where it came from rather than inventing one, the way planning -> screened
    # does. A review that reached a conclusion leaves by the conclusion.
    "reviewing": {"review-passed", "changes-requested", "ported", "delta-ported"},
    "changes-requested": {"porting"},
    # review-passed has no exit to `completed`: completing is an ARCH's fact now, and
    # a project stays review-passed while its architectures validate independently --
    # including when one of them FAILS. `validation-failed` used to be a stage here as
    # well as an arch state, and being in both machines is what broke it: set_state
    # resolves the collision by checking STAGE_STATES first, so a validator recording
    # one arch's failure moved the whole project out of review-passed and left the
    # arch's own record untouched. Leaving review-passed switches off the per-arch
    # derivation in arch_task, so every arch -- including ones completed at head --
    # routed to the porter, and the only edge back was through a port. A waiver being
    # approved or a sibling arch satisfying the gate could not move it, so four
    # projects sat advertising porter work that did not exist. It is an arch state
    # only now, and the porter is reached from review-passed directly.
    #
    # `reviewing` is reachable from here as well, for the one case where a passed
    # review no longer covers the branch: head_sha moved past `reviewed_sha` by a
    # change that is not inert (see review_stale). The reviewer takes the lock and
    # reviews the delta without a porter having to pretend to port something.
    "review-passed": {"porting", "reviewing"},
    # A person may revive a project judged unportable -- ROCm gains a library, an
    # upstream rewrite lands. Nothing else leads out.
    "not-portable": {"planned", "porting"},
}
# Any stage may end here, which is why `not-portable` is not in the table above: the
# judgement can be reached from a planner's analysis, from a porter failing over and
# over, or from a validator. Only a person may record it (see set_not_portable).
STAGE_STATES = set(STAGE_TRANSITIONS) | {s for v in STAGE_TRANSITIONS.values() for s in v}

# What an ARCHITECTURE knows, which is only whether it ran the tests on this code.
# `blocked` is orthogonal and set separately: it means "this arch cannot run it, here
# is why", and after the split that is the only thing it may mean -- a verdict on the
# codebase is `not-portable` and a verdict on the OS is a gate waiver.
ARCH_TRANSITIONS = {
    None: {"completed", "validation-failed"},
    "completed": {"validation-failed"},
    "validation-failed": {"completed"},
}
ARCH_STATES = {s for s in ARCH_TRANSITIONS if s} | \
              {s for v in ARCH_TRANSITIONS.values() for s in v}

# Never stored. `port-ready` and `revalidate` were conclusions about (stage,
# validated_sha, head_sha) that a sweep wrote into the file, and a stored conclusion
# is a thing that goes stale; arch_task computes them instead. They remain in the
# vocabulary because agents and the selector still speak them.
DERIVED_ARCH_STATES = {"port-ready", "revalidate"}

STATES = STAGE_STATES | ARCH_STATES | DERIVED_ARCH_STATES

# Project-level upstream PR lifecycle, orthogonal to every arch's state. A port can
# be validated everywhere with no PR, or carry a merged PR while an arch is
# revalidating a later commit; neither fact constrains the other.
PR_STATES = ("open", "merged", "closed")

# Which agent handles each state, and selection priority (lower = sooner).
# Resume-before-start: drain work in flight before opening new fronts.
#
# Everything up to review is the PROJECT's work and one agent does it once. From
# review-passed on it is each architecture's, which is why the two derived states are
# here alongside the stages: what arch_task hands back is one or the other.
STAGE_FOR_STATE = {
    "unclaimed": "intake",
    "screened": "planner",
    "planning": "planner",
    "planned": "porter",
    "porting": "porter",
    "changes-requested": "porter",
    "validation-failed": "porter",
    "ported": "reviewer",
    "delta-ported": "reviewer",
    "reviewing": "reviewer",
    "review-passed": "validator",
    "port-ready": "validator",
    "revalidate": "validator",
}
# Nothing here covers the upstream PR: that work runs from `pr_state`, not from an arch
# state, and never through next_task. Shepherd work is EVENT-driven -- a maintainer
# comments, an upstream PR merges, a landed port goes stale -- so polling every open
# PR on every selection would be wrong. The moat-checkup skill covers it instead.
SELECT_RANK = {
    "revalidate": 0,
    "validation-failed": 1,
    "changes-requested": 2,
    "porting": 3,
    "delta-ported": 4,
    "planning": 4,
    "reviewing": 4,
    "planned": 5,
    "ported": 6,
    "review-passed": 7,
    "port-ready": 8,
    "screened": 9,
    "unclaimed": 10,
}
# Stages that take no agent action: gated on a human, or waiting on something outside
# our control. `awaiting-fork` waits on an org admin to create the fork -- creating one
# is a deliberate act by someone who can, so its existence carries the decision and
# nothing else needs to record one. `awaiting-upstream` waits on an external event (a
# third party's PR landing, say) and is viable-but-parked rather than dead.
#
# `not-portable` is the judgement that this codebase cannot be ported at all: reached
# when a planner's analysis says so, or a porter has failed repeatedly, and recorded
# only by a person. It is deliberately NOT a disposition -- a dispositioned project is
# one that left the pipeline before anyone worked it, and every `cant-port`
# disposition in this repo is a project that was never adopted. These have a folder, a
# plan, notes and often weeks of porter work, and a negative outcome is a deliverable.
# Stages whose work writes content the whole project shares, so exactly one
# architecture may hold them: the fork's port branch for `porting`, plan.md for
# `planning`, the review verdict for `reviewing`. Entering one acquires the lock and
# leaving releases it, rather than an agent being told to set a field by hand -- which
# is what the porter's lock was before it had a mechanism, and no project ever carried
# one.
#
# One lock, not three. The stages do not merely conflict with themselves, they conflict
# with each other: reviewing a branch a porter is rewriting is the collision that cost
# the most, and two separate locks would have permitted it.
EXCLUSIVE_STAGES = {"porting", "planning", "reviewing"}
EXCLUSIVE_AGENTS = {"porter", "planner", "reviewer"}

INERT_STAGES = {"awaiting-fork", "awaiting-upstream", "not-portable"}
INERT = INERT_STAGES | {"completed"}


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def same_commit(a, b):
    """True when two recorded shas name the same commit.

    Shas arrive at whatever length whoever wrote them used -- `git rev-parse HEAD`
    gives 40, `--short` gives 7 or more, a person pasting from GitHub gives 8 -- and
    every staleness test used to be an equality. Five projects held a validated_sha
    that WAS the head commit at a different abbreviation and so read as stale
    forever; two of them blocked their upstream PR behind a line that said
    `linux-gfx90a=completed`, which is not a legible reason to be blocked.

    Compare on the shorter of the two, which is what git does for an abbreviated
    rev. Below 7 hex chars, or on anything that is not hex, fall back to equality
    rather than guessing -- a 4-character prefix is not evidence of identity."""
    if not a or not b:
        return False
    a, b = a.strip().lower(), b.strip().lower()
    n = min(len(a), len(b))
    if n < 7 or any(c not in "0123456789abcdef" for c in a[:n] + b[:n]):
        return a == b
    return a[:n] == b[:n]


def full_sha(sha, repo=None):
    """Expand an abbreviated sha to its full 40 using the fork clone, so the record
    stops accumulating mixed lengths. Returns sha unchanged when there is no clone
    to ask -- the record is still readable, because same_commit tolerates it."""
    if not sha or not repo or len(sha) >= 40:
        return sha
    r = subprocess.run(["git", "rev-parse", f"{sha}^{{commit}}"], cwd=str(repo),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) == 40 else sha


def _empty_stats():
    return {
        "tokens_total": 0,
        "tokens_approx": True,
        "wall_seconds": {"thinking": 0, "compile": 0, "test": 0, "misc": 0},
        "session_count": 0,
        "first_session_at": None,
        "last_session_at": None,
    }


def _platform_block(initial_state):
    """A fresh arch record. `state` is OMITTED rather than set to null when there is
    none: absent means "this architecture has recorded nothing", and null is a value
    the schema's enum has no member for. A stage transition creates the row to hang
    `last_agent` and timestamps on, and wrote a null into it that the schema gate then
    rejected -- on a project the transition had just successfully recorded."""
    block = {
        "state": initial_state,
        "blocked": False,
        "blocked_reason": None,
        "validated_sha": None,
        "failed_sha": None,
        "started_at": None,
        "completed_at": None,
        "updated_at": now_iso(),
        "stats": _empty_stats(),
    }
    if initial_state is None:
        del block["state"]
    return block


# How many earlier validated commits a block remembers (see _set_validated).
VALIDATED_PRIOR_KEPT = 4
# A validation-failed that is about CONTENT the build does not compile, recorded
# with `set-state ... validation-failed --gate <which>`: the port's documentation
# is missing, or the jargon check found workflow vocabulary in it.
CONTENT_GATES = ("docs", "jargon")


def _set_validated(blk, sha):
    """Point a block's validated_sha at `sha`, remembering the commit it leaves.

    A block holds one validated_sha, so revalidating at a fix round's staging tip
    used to forget that the platform had validated the base: when the round was
    abandoned and the head returned there, the platform was asked to validate a
    commit it had already proven. The last few commits it validated are kept in
    `validated_prior` (newest last), and _move_head restores from them."""
    old = blk.get("validated_sha")
    if old and not same_commit(old, sha):
        prior = [p for p in (blk.get("validated_prior") or [])
                 if not same_commit(p, old) and not same_commit(p, sha)]
        blk["validated_prior"] = (prior + [old])[-VALIDATED_PRIOR_KEPT:]
    elif blk.get("validated_prior"):
        blk["validated_prior"] = [p for p in blk["validated_prior"]
                                  if not same_commit(p, sha)]
    blk["validated_sha"] = sha


def _validated_before(blk, sha):
    """Has this block's platform validated exactly `sha` at some point?"""
    return any(same_commit(p, sha) for p in
               [blk.get("validated_sha"), *(blk.get("validated_prior") or [])])


def status_path(name):
    return PROJECTS / name / "status.json"


def load_status(name):
    """A project's record, resolved in project_record's order: the project's own
    branch, then the working tree, then the trunk.

    The fallback beyond the working tree exists because 29 call sites take a project
    name and expect a record, and after the migration an in-flight project's folder
    is on its own branch rather than in this checkout. Making each caller resolve
    separately is how a few of them silently answer "not adopted" instead.

    The branch wins over the working tree AND the trunk for project_record's colmap
    reason: an in-flight project is worked on its branch, a re-home cannot delete the
    copy the protected trunk still carries, and any checkout cut from the trunk
    carries that stale copy as a perfectly ordinary local file. Reading local-or-
    trunk first is how popsift's merge-fix saw a record with no fix round in it and
    refused an approval that was standing -- the round listing (project_record) said
    READY while this function said there was nothing to approve. Being ON the
    project's branch is not a special case: the working tree IS the branch then, so
    the local read is both correct and cheaper."""
    p = status_path(name)
    if current_branch() != f"port/{name}":
        branch = port_branch_of(name)
        if branch:
            raw = _ref_read(f"origin/{branch}", f"projects/{name}/status.json")
            if raw:
                obj = json.loads(raw)
                validate_status(obj)
                return obj
    if p.exists():
        with open(p) as f:
            obj = json.load(f)
        validate_status(obj)
        return obj
    raw = _ref_read("origin/main", f"projects/{name}/status.json")
    if raw:
        obj = json.loads(raw)
        validate_status(obj)
        return obj
    raise FileNotFoundError(str(p))


def adopted_repo_ids():
    """{repo id: project name} for every adopted project that records one.

    Adoption used to be matched on a name -- the basename in one place and the full
    owner/repo in another, so one conflated foo/bar with baz/bar and the other missed
    every transfer. Neither survives a repository moving, which happens: FlashRT went
    from LiangSu8899 to the flashrt-project org and came back through discovery as a
    fresh candidate."""
    out = {}
    for n in all_projects():
        obj, _ = project_record(n)
        rid = (obj or {}).get("upstream_repo_id")
        if rid:
            out[int(rid)] = n
    return out


def upstream_full_name(name):
    """The upstream repo as `owner/repo`, from the URL status.json already holds.
    This is the key dispositions.json is written under, so it is how a project record
    finds its own disposition."""
    obj, _where = project_record(name)
    if obj is None:
        return None          # not adopted anywhere; callers treat that as "no record"
    url = (obj.get("upstream_url") or "").rstrip("/")
    tail = url.replace("https://github.com/", "")
    return tail if tail.count("/") == 1 else None


def save_status(name, obj):
    # Writing a project whose record lives on another branch would create a second
    # copy here and diverge from the one being worked. Say where it lives instead.
    # The port-branch check does not care whether this checkout carries a local copy:
    # a checkout cut from the trunk carries the pre-re-home file as an ordinary
    # stale local, and writing it is how a work-lock commit for one project ends up
    # stranded on another project's branch. port_branch_of also catches a branch
    # whose spelling differs in case, which the literal used to miss.
    if current_branch() != f"port/{name}":
        branch = port_branch_of(name)
        if branch and _ref_read(f"origin/{branch}", f"projects/{name}/status.json"):
            raise RuntimeError(
                f"{name}'s record is being worked on origin/{branch}"
                + ("" if not status_path(name).exists() else
                   f", and this checkout's projects/{name} is a stale pre-re-home copy")
                + ". Check out that branch to write it.")
    if not status_path(name).exists():
        if _ref_read("origin/main", f"projects/{name}/status.json"):
            raise RuntimeError(
                f"{name} is not in this checkout -- its record is on origin/main. "
                f"Check out the trunk to write it.")
    validate_status(obj)
    stale = check_against_trunk(obj)
    if stale:
        raise ValueError(
            f"{obj.get('name')}: this checkout would write {'; '.join(stale)}, which the "
            f"TRUNK's schema does not accept -- your tooling predates it. check.py judges "
            f"every ref, so writing it blocks pushes for every project from every host. "
            f"Run `{PY} utils/moatlib.py branch-sync --apply`, then redo this.")
    obj["updated_at"] = now_iso()
    p = status_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target and renamed over it: a process killed mid-write
    # used to leave a truncated record, which then read as "no such project".
    tmp = p.with_name(p.name + ".tmp")
    # LF whatever the host. Text mode on Windows writes CRLF, and a clone without
    # core.autocrlf=true then commits it: one record on the trunk is stored that
    # way, and every later edit of such a file is a whole-file diff.
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, p)


_TRUNK_VOCAB = None


def trunk_vocabulary(base_ref="origin/main"):
    """The value sets the TRUNK's schema accepts, or None if it cannot be read.

    Read from `schema/status.schema.json`, which is generated FROM moatlib, so it is
    the trunk's own answer rather than a guess parsed out of its source. Cached: this
    is consulted on every write and it is one git call.

    Two limits, both deliberate, and both worth knowing because they bound how much
    this guard is worth. `origin/main` is a LOCAL ref and nothing here fetches, so the
    check is only as current as the last fetch -- and a checkout stale enough to hold
    old tooling may hold an old trunk ref too, in which case this reads a schema that
    AGREES with the stale code and passes. Fetching from a path consulted on every
    write would cost more than it returns, so orient.sh's fetch is what keeps it
    honest. The cache then lives for the process, so a long session that outlives a
    trunk change keeps the old answer.

    Both fail in the same direction: a value the trunk has dropped can slip through,
    never a good one refused. That is the right direction for a guard that sits in
    front of every write, but it means this narrows the window rather than closing
    it -- starting from a synced worktree is still what actually prevents the case."""
    global _TRUNK_VOCAB
    if _TRUNK_VOCAB is None:
        raw = _ref_read(base_ref, "schema/status.schema.json")
        try:
            d = json.loads(raw) if raw else None
            _TRUNK_VOCAB = {
                "schema_version": d["properties"]["schema_version"].get("enum"),
                "stage": d["properties"]["stage"].get("enum"),
                "archstate": d["$defs"]["archstate"].get("enum"),
            } if d else False
        except (KeyError, TypeError, json.JSONDecodeError):
            _TRUNK_VOCAB = False
    return _TRUNK_VOCAB or None


def check_against_trunk(obj):
    """Reasons this record would be rejected by the TRUNK's schema, not just by ours.

    A worktree runs whatever tooling its branch last merged, so an agent can hold a
    vocabulary the trunk has moved past and write a value that no longer exists. That
    is not caught by validating against the local schema -- the local schema agrees
    with the local code, which is the problem. It surfaces later as a repo-wide gate
    failure, and because check.py judges every ref it blocks pushes for every project
    from every host, not just the one that wrote it. That happened today.

    Read-only and advisory about the TRUNK: it never rejects a value the trunk knows
    and we do not, since that direction is just a branch being behind on a value it is
    not using."""
    vocab = trunk_vocabulary()
    if not vocab:
        return []
    bad = []
    sv, stage = obj.get("schema_version"), obj.get("stage")
    if vocab["schema_version"] and sv is not None and sv not in vocab["schema_version"]:
        bad.append(f"schema_version {sv} (trunk accepts {vocab['schema_version']})")
    if vocab["stage"] and stage is not None and stage not in vocab["stage"]:
        bad.append(f"stage {stage!r}")
    if vocab["archstate"]:
        for plat, blk in (obj.get("platforms") or {}).items():
            st = blk.get("state")
            if st is not None and st not in vocab["archstate"]:
                bad.append(f"{plat} state {st!r}")
    return bad


def save_record(name, obj, message):
    """Persist a project's record wherever it lives -- this checkout, or its own branch.

    `save_status` refuses a record that is not in this tree, and that is right for
    anything that WORKS a project: a second copy here would diverge from the one being
    worked. A few callers do something else entirely -- they record a FACT about the
    project and never open its files: a fork appearing, an approval snapshot, the
    upstream PR opening or closing. Refusing those buys nothing and costs the fact.

    It cost the whole route upstream. Every publishable project is branch-resident by
    construction (`belongs_on_branch` is true while `pr_state` is unset), so
    `upstream.py --publish --apply` -- the one documented submission command -- could
    only ever run from the project's own branch, and anywhere else reported the refusal
    as a failure to record an approval and moved on.

    Same shape as `release_awaiting_fork`, which had this right first: advancing a
    record is safe to write to a branch, handing an agent a project whose files are
    absent is not. Returns the branch sha when it wrote to a branch, else None."""
    _cur, where = project_record(name)
    # Recording a fact must not smuggle in a stage move the transition table refuses.
    # set_state guards the table on the worked-checkout path; this is the only other
    # path a stage change can travel, so it holds the same line. `not-portable` is
    # deliberately reachable from anywhere (see STAGE_TRANSITIONS' trailing comment).
    if _cur is not None:
        old_stage, new_stage = _cur.get("stage"), obj.get("stage")
        if (new_stage != old_stage and new_stage != "not-portable"
                and new_stage not in STAGE_TRANSITIONS.get(old_stage or "unclaimed", set())):
            raise ValueError(f"{name}: illegal stage move "
                             f"{old_stage or 'unclaimed'} -> {new_stage}")
    if status_path(name).exists() and writable_here(name, where):
        save_status(name, obj)
        return None
    branch = port_branch_of(name)
    if branch is None:
        raise RuntimeError(
            f"{name}: its record is on the trunk and this checkout is on "
            f"{current_branch()}, which may not write it. `main` is protected, so that "
            f"record reaches it by pull request: check out `main` (or a branch off it) "
            f"and record it there.")
    obj["updated_at"] = now_iso()
    validate_status(obj)
    # The branch path skips save_status, so it would skip its trunk check too. A stale
    # checkout recording a fact onto someone else's branch is exactly the case that
    # check cannot afford to miss: the record it writes is judged by every ref sweep,
    # and validate_status above only asks whether THIS checkout's vocabulary is happy.
    stale = check_against_trunk(obj)
    if stale:
        raise ValueError(
            f"{name}: this checkout would write {'; '.join(stale)} to {branch}, which "
            f"the TRUNK's schema does not accept -- your tooling predates it. Run "
            f"`{PY} utils/moatlib.py branch-sync --apply`, then redo this.")
    return commit_to_branch(
        branch, {f"projects/{name}/status.json": json.dumps(obj, indent=2) + "\n"},
        message)


def validate_status(obj):
    """Light hand-rolled validation (no jsonschema dependency). Raises ValueError."""
    for k in ("schema_version", "name", "upstream_url", "fork_default_branch",
              "priority", "ext_type", "platforms"):
        if k not in obj:
            raise ValueError(f"status.json missing required key: {k}")
    if obj["schema_version"] not in READABLE_SCHEMA_VERSIONS:
        raise ValueError(f"unsupported schema_version: {obj['schema_version']}")
    # The pairing is the point of version 4 (see RELEASE_SCHEMA_VERSION): a
    # release-line record readable by tooling that would publish it is the hazard.
    if obj.get("delivery") and obj["schema_version"] != RELEASE_SCHEMA_VERSION:
        raise ValueError(f"a record with a delivery ruling must be schema_version "
                         f"{RELEASE_SCHEMA_VERSION}, not {obj['schema_version']}")
    if obj["schema_version"] == RELEASE_SCHEMA_VERSION and not obj.get("delivery"):
        raise ValueError(f"schema_version {RELEASE_SCHEMA_VERSION} is only for "
                         f"release-line records (a delivery ruling)")
    if "stage" in obj and obj["stage"] not in STAGE_STATES:
        raise ValueError(f"invalid stage: {obj['stage']!r}")
    # A verdict nobody signed satisfies nothing, so the stage cannot stand without one.
    if obj.get("stage") == "not-portable" and not (obj.get("not_portable") or {}).get("by"):
        raise ValueError("stage is not-portable but not_portable.by is missing -- "
                         "an agent cannot self-certify a project unportable")
    unknown = {p for p in obj["platforms"] if platform_problem(p)}
    if unknown:
        raise ValueError(f"unknown arch(es) {sorted(unknown)}; add them to config/arches.toml")
    for plat, blk in obj["platforms"].items():
        # A migrated block may carry no state at all: what survives the split is what
        # an arch can know, and for an arch that never validated, that is only
        # `blocked` and its reason. Absent is a value here, not a missing field.
        # Only what an architecture can record. This accepted any of STATES, so a
        # stage (`porting`) or a derived word (`revalidate`) in a block loaded
        # cleanly here and failed the generated schema, which has always allowed
        # ARCH_STATES alone, on the next ref sweep.
        if blk.get("state") is not None and blk["state"] not in ARCH_STATES:
            raise ValueError(
                f"{plat}: invalid state {blk.get('state')!r} -- a platform block "
                f"records only {sorted(ARCH_STATES)}; the project's progress is "
                f"`stage`, and port-ready/revalidate are derived, never stored")
        if not isinstance(blk.get("blocked"), bool):
            raise ValueError(f"{plat}: blocked must be boolean")


# ---- state machine ---------------------------------------------------------

def _release_lock(obj):
    """Clear the fork-write lock, leaving an explicit release marker.

    The marker names the exact acquisition it ends (arch + since), which is what
    lets the merge driver tell a RELEASE apart from a record that never carried
    the lock. It used to infer that from timestamps -- a lock-less record newer
    than the lock's `since` read as a release -- and a record written
    concurrently with an acquisition satisfied that test without meaning it: the
    inference erased two live locks on 2026-08-13 (rmcl, LC-framework) and two
    hosts ran the same round. Every release goes through here so no release is
    ever just a missing field. The marker outlives the release harmlessly: a
    later acquisition carries a new `since` no old marker matches."""
    held = obj.get("porting")
    if held:
        obj["porting_released"] = {"arch": held.get("arch"),
                                   "since": held.get("since"),
                                   "at": now_iso()}
    obj["porting"] = None


def lock_holder():
    """An opaque id for whoever is taking the work lock from this process.

    The lock used to name only the platform, so two hosts with the same GPU -- or
    two jobs on one host -- each read the other's lock as their own. This tells
    them apart. It is a digest because the record is public and neither a hostname
    nor a job id belongs in it; nothing needs to read it back, only compare it."""
    import socket
    who = f"{socket.gethostname()}/{os.environ.get('FLEET_JOB', '')}"
    return hashlib.sha256(who.encode("utf-8")).hexdigest()[:12]


def _publish_lock(name, arch):
    """Push a just-taken work lock and verify it survived the merge.

    An acquisition that stays local serializes nothing. The merge driver's
    first-acquire-wins rule (merge_status._merge_lock) can only arbitrate
    acquisitions that reach origin, and the loser only backs off if it re-reads
    after pushing. Both halves of that protocol lived in role prose -- porter.md
    told porters to push and re-read -- and on 2026-08-13 a reviewer took the
    lock with set-state and did not commit until its verdict, so a second host
    saw `porting: null` on origin, was granted the same stage, and two rounds
    ran the same project at once. The transition now performs its own protocol.

    commit_and_push pulls --rebase before pushing, so a concurrent acquisition
    already on origin is merged here and the driver picks the deterministic
    winner; re-reading afterwards therefore answers WHO WON, not what this host
    wrote. Losing raises, exactly like finding the lock held up front. There is
    nothing to roll back on loss: both hosts wrote the same stage, and the
    merged record already carries the winner's lock.

    A push that fails (offline, retries exhausted) leaves the acquisition
    committed but unpublished. Warn rather than refuse: a host that cannot push
    cannot see anyone else's acquisition either, so refusing would not close
    the window, and the pre-fix behavior -- never pushing at all -- was strictly
    worse than a loud local commit."""
    pushed = commit_and_push(f"projects/{name}/status.json",
                             f"{name}: {arch} takes the work lock")
    obj = load_status(name)
    held = obj.get("porting") or {}
    # Same platform is not same holder: when the merged lock carries another
    # holder's id, a second host with this GPU acquired at the same moment and won.
    other = bool(held.get("holder")) and held.get("holder") != lock_holder()
    if held.get("arch") != arch or other:
        raise ValueError(
            f"{name}: a concurrent acquisition won the work lock -- it is held "
            f"by {held.get('arch') or 'nobody'}"
            + (" (another host or job on the same platform)" if other else "")
            + f" since {held.get('since')}. Back "
            f"off and let that one run; takeover is a person's decision "
            f"(`moatlib.py port-lock {name} --take {arch}`)")
    if not pushed:
        sys.stderr.write(
            f"{name}: work lock for {arch} committed but NOT pushed -- no other "
            f"host can see it, so nothing is serialized until a push lands\n")
    return obj


def _clone_head(name):
    """The commit the local fork clone has checked out, or None with no clone."""
    repo = _fork_repo(name)
    if not Path(repo, ".git").exists():
        return None
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) == 40 else None


def verdict_sha_problem(name, obj, platform, new_state, sha=None):
    """Why a `completed` or `validation-failed` verdict may not be recorded now.

    Both stamp the record's head_sha as the commit the verdict is about, and nothing
    used to tie that to what was built: a host whose clone sat on an older commit, or
    whose record had moved on mid-run, recorded a pass for code it never ran -- the
    dead-sha trap, and the one that fakes a satisfied gate. The commit that was
    built is `sha` when the caller names it (a build in a separate worktree or
    directory), otherwise the local clone's HEAD. A host with no clone and no `sha`
    has nothing to compare and is let through, as before."""
    head = obj.get("head_sha")
    if not head:
        return (f"{name}/{platform}: the record has no head_sha, so {new_state} "
                f"would describe no commit")
    built, what = (sha, "--sha") if sha else (_clone_head(name), "the fork clone's HEAD")
    if built and not same_commit(built, head):
        return (f"{name}/{platform}: {what} is {built[:12]} but the recorded head_sha "
                f"is {head[:12]} -- {new_state} would be stamped on a commit that was "
                f"not the one built. Check out and build {head[:12]}, or pass "
                f"`--sha {head[:12]}` if that IS what ran (a build outside the clone)")
    return None


def set_state(name, platform, new_state, agent=None, save=True, sha=None, gate=None):
    """Validate and apply a transition with its side effects.

    One entry point for two machines, routed on which the state belongs to: a stage
    moves the PROJECT and every arch sees it, an arch state records what THIS GPU
    proved. Agents say `set-state <name> <arch> <state>` for both, and pass the arch
    either way -- for a stage it says who is doing the work, not whose fact it is.

    A platform's record is created on first use rather than pre-seeded, so a host
    whose GPU nothing has recorded before simply starts working and its record
    appears. The platform still has to be well-formed and its wavefront width
    known.

    `gate` goes with `validation-failed` only, and says the failure is not about
    what the GPU ran: the run was fine and the port's documentation (`docs`) or its
    upstream-visible wording (`jargon`) is what sends it back. See _move_head for
    why that has to be recorded: the fix for such a failure is a delta that cannot
    change compiled output, which is exactly the delta a failure is carried
    across."""
    problem = platform_problem(platform)
    if problem:
        raise ValueError(problem)
    if gate is not None and (new_state != "validation-failed"
                             or gate not in CONTENT_GATES):
        raise ValueError(
            f"{name}/{platform}: --gate is one of {', '.join(CONTENT_GATES)} and "
            f"goes with validation-failed only (got {gate!r} with {new_state})")
    if new_state == "not-portable":
        raise ValueError(
            f"{name}: `not-portable` is a person's verdict on the codebase, not a "
            f"transition -- an agent may write the case but never the judgement. "
            f"`moatlib.py set-not-portable {name} --reason '<why>' --by <who>`")
    if new_state in DERIVED_ARCH_STATES:
        raise ValueError(
            f"{name}/{platform}: {new_state} is derived from (stage, validated_sha, "
            f"head_sha) and is never stored -- see arch_task")
    obj = load_status(name)
    is_stage = new_state in STAGE_STATES
    if new_state in ("completed", "validation-failed"):
        problem = verdict_sha_problem(name, obj, platform, new_state, sha)
        if problem:
            raise ValueError(problem)
    if new_state == "completed" and (project_stage(obj) or "unclaimed") != "review-passed":
        # Validation comes after review, and nothing used to hold it there: an arch
        # verdict was accepted in any stage, the gates read only the verdicts, and a
        # port could reach "ready" with a review still open or changes requested.
        # A failure is still recorded in any stage -- it is evidence, and it can
        # only hold a port back.
        raise ValueError(
            f"{name}/{platform}: the project is at stage "
            f"{project_stage(obj) or 'unclaimed'}, and `completed` is recorded only "
            f"once the review has passed (stage review-passed). If the run was of "
            f"the current head, record it when the stage returns there; "
            f"`--sha` names the commit that was built")
    if new_state == "completed" and (obj["platforms"].get(platform) or {}).get("blocked"):
        raise ValueError(
            f"{name}/{platform}: this platform is recorded BLOCKED "
            f"({(obj['platforms'][platform].get('blocked_reason') or 'no reason')[:120]}"
            f"), which says it cannot run the project. A pass here means the block "
            f"is over: clear it first (`moatlib.py set-blocked {name} {platform} "
            f"--clear`), then record the verdict")
    cur = project_stage(obj) or "unclaimed" if is_stage else \
        (obj["platforms"].get(platform) or {}).get("state")
    # Exclusivity is checked BEFORE the no-op short-circuit, because "the project is
    # already in this stage" does not mean "you are the one holding it". `cur` is the
    # PROJECT's stage now, shared by every arch, so a second host entering the stage a
    # first host already entered would short-circuit out and never reach the lock --
    # which is how the split silently reopened the hole the lock was built to close.
    if new_state in EXCLUSIVE_STAGES:
        held = obj.get("porting")
        if held and held.get("arch") != platform:
            raise ValueError(
                f"{name}: the work lock is held by {held['arch']} since "
                f"{held.get('since')}. Takeover is a person's decision, not a "
                f"timeout -- ask, then `moatlib.py port-lock {name} --take {platform}`")
    # A `completed` arch revalidating a NEWER head is the one same-state call that is
    # not a no-op. `revalidate` is DERIVED from validated_sha lagging head_sha (see
    # arch_task), so the stored word stays `completed` while the fact being recorded --
    # this GPU proved THIS code -- is new. Short-circuiting it sent both validators
    # that hit it off to write validated_sha their own way, one of them tagging a full
    # GPU rerun as a carry_forward, which is the opposite of what that field means.
    revalidated = (not is_stage and new_state == cur == "completed"
                   and not same_commit(
                       (obj["platforms"].get(platform) or {}).get("validated_sha"),
                       obj.get("head_sha")))
    # Its mirror: a `validation-failed` arch failing a NEWER head. failure_stands reads
    # an old failed_sha as stale and derives `port-ready`, so short-circuiting here left
    # the new failure unrecorded and sent the next validator to the same head again.
    refailed = (not is_stage and new_state == cur == "validation-failed"
                and (not same_commit(
                    (obj["platforms"].get(platform) or {}).get("failed_sha"),
                    obj.get("head_sha"))
                     # The same head failing for a different recorded reason: a
                     # docs gap found after a test failure, or the reverse.
                     or (obj["platforms"].get(platform) or {}).get("failed_gate")
                     != gate))
    # The other same-state call that is not a no-op: entering an exclusive stage the
    # project is ALREADY in while holding no lock. That is the ordinary case of picking
    # up work another host put down, and it is the half the exclusivity check above does
    # not close -- that refuses when someone ELSE holds the lock, and a FREE lock fell
    # through to the short-circuit and returned before the acquisition below, leaving
    # the project in an exclusive stage nobody held while reporting success. A GooFit
    # porter hit exactly that and reached for `port-lock --take` against a free lock.
    #
    # "Same value" is not "nothing happened", and that has now been wrong three distinct
    # ways: a second host entering a stage the first holds, an arch revalidating a newer
    # head, and this. Ask what is left to RECORD, not whether a token matches.
    acquires = (new_state in EXCLUSIVE_STAGES
                and (obj.get("porting") or {}).get("arch") != platform)
    # And a fourth: entering an exclusive stage whose lock names this PLATFORM but
    # another HOLDER -- a second host with the same GPU, or a second job on this
    # one. Same arch, so not refused above; same stage, so the short-circuit
    # returned success, and the warning and the publish further down, which the
    # comments there promised for exactly this case, were never reached: the
    # second host silently joined the first one's round. A lock from before
    # holders were recorded has none to compare and is treated the same way.
    rejoins = (new_state in EXCLUSIVE_STAGES
               and (obj.get("porting") or {}).get("arch") == platform
               and (obj.get("porting") or {}).get("holder") != lock_holder())
    same = new_state == cur
    if same and not (revalidated or refailed or acquires or rejoins):
        return obj
    table = STAGE_TRANSITIONS if is_stage else ARCH_TRANSITIONS
    # Reached only when the state really changes, or when one of the cases above
    # deliberately fell through -- neither has a self-edge in the table to satisfy.
    if not same and new_state not in table.get(cur, set()):
        kind = "stage" if is_stage else f"{platform}"
        raise ValueError(f"{name}/{kind}: illegal transition {cur} -> {new_state}")
    if platform not in obj["platforms"]:
        obj["platforms"][platform] = _platform_block(None)
    blk = obj["platforms"][platform]
    # The fork-write lock, taken and released by the transition rather than by an
    # agent remembering to. porter.md has told porters to set `porting` by hand
    # since the field existed and no project has ever carried one, which is what a
    # protocol with no mechanism gets you.
    #
    # Only `porting` acquires. `validation-failed` and `changes-requested` are
    # porter-stage too, but ENTERING them is recording that a run failed, and two
    # archs can legitimately fail the same head at once -- refusing to record that
    # would be a worse bug than the one this prevents. Serialising the porter's
    # DISPATCH is `actionable`'s job, and its guard already reads this field.
    if new_state in EXCLUSIVE_STAGES:          # refused above if another arch holds it
        prev = obj.get("porting") or {}
        if prev and prev.get("holder") != lock_holder():
            # Picking up a round another host of this platform put down is ordinary
            # and cannot be told from that host still running, so say it rather than
            # refuse it. The lock is re-stamped to this holder and published below,
            # so two hosts picking it up at once are arbitrated by _publish_lock,
            # and the previous holder, if it is still running, is refused when it
            # tries to leave the stage (see the exit branch).
            who = ("a DIFFERENT host or job" if prev.get("holder")
                   else "a host that recorded no holder id")
            sys.stderr.write(
                f"WARNING {name}: the {platform} work lock was taken "
                f"{prev.get('since')} by {who}. Re-stamping it to this one and "
                f"continuing as a resume; if that other one is still running, "
                f"stop here -- two writers on one branch is what the lock "
                f"exists to prevent\n")
        obj["porting"] = {"arch": platform, "since": now_iso(),
                          "holder": lock_holder()}
    elif cur in EXCLUSIVE_STAGES and obj.get("porting"):
        # Leaving an exclusive stage ends what the lock protected, and only its
        # holder may end it. This used to let ANY arch record the exit, because a
        # lock could then be left held forever when another arch drove
        # porting -> ported. But that also meant a holder displaced by a person's
        # `port-lock --take`, or by a second host resuming the stage, could still
        # record the exit: it released the NEW holder's lock and moved the stage
        # under it. Entering the stage is how a host becomes the holder (it
        # re-stamps a same-platform lock, with a warning), so a resumer loses
        # nothing by being asked to enter first, and another platform was never
        # allowed in. A lock from before holders were recorded is the platform's.
        held = obj["porting"]
        if held.get("arch") != platform:
            raise ValueError(
                f"{name}: {cur} -> {new_state} would release the work lock, which "
                f"{held.get('arch')} has held since {held.get('since')}, not "
                f"{platform}. Only the holder leaves the stage; takeover is a "
                f"person's decision (`moatlib.py port-lock {name} --take {platform}`)")
        if held.get("holder") and held.get("holder") != lock_holder():
            raise ValueError(
                f"{name}: {cur} -> {new_state} would release the {platform} work "
                f"lock, which another host or job has held since "
                f"{held.get('since')}. If you are resuming this stage, enter it "
                f"first (`moatlib.py set-state {name} {platform} {cur}`), which "
                f"re-stamps the lock to you and says so; if that other one is still "
                f"running, stop")
        _release_lock(obj)
    ts = now_iso()
    if is_stage:
        obj["stage"] = new_state
        if new_state == "review-passed":
            # WHICH commit the review passed, the way a validation names the commit
            # it ran. Without it "review-passed" described whatever the branch held
            # at the time, and went on describing whatever it holds now.
            if obj.get("head_sha"):
                obj["reviewed_sha"] = obj["head_sha"]
            else:
                obj.pop("reviewed_sha", None)
    else:
        blk["state"] = new_state
    blk["updated_at"] = ts
    if agent:
        blk["last_agent"] = agent  # informational; not in strict schema
    if new_state in ("porting", "delta-ported") and not blk.get("started_at"):
        blk["started_at"] = ts
    if new_state == "completed":
        blk["completed_at"] = ts
        _set_validated(blk, obj.get("head_sha"))
        blk.pop("failed_gate", None)
        blk.pop("gpu_passed_sha", None)
        # A real-GPU validation supersedes any prior carry-forward tag; drop the
        # stale annotation so the metadata reflects how this completion was reached.
        blk.pop("carry_forward", None)
        # Integrity backstop: completing while the fork has uncommitted source/build
        # edits means the validated content may not be in the branch. Warn loudly
        # (the validator must commit it first); pr_ready hard-blocks on the same.
        dirty = uncommitted_source_files(name)
        if dirty:
            sys.stderr.write(
                f"WARNING {name}: marking {platform} completed but the fork has "
                f"{len(dirty)} UNCOMMITTED source/build file(s) -- validated content "
                f"may not be in the branch (integrity gap). Commit or discard: "
                f"{', '.join(p for _, p in dirty[:6])}\n")
    if new_state == "validation-failed":
        # WHICH commit failed, so a failure reads the way a validation does: evidence
        # about one commit, not a permanent property of the arch. See failure_stands.
        blk["failed_sha"] = obj.get("head_sha")
        if gate:
            # `--gate` says the build and the GPU run PASSED at this commit and only
            # the named content check failed. Keep that pass: when the fix turns
            # out to be a change that cannot alter compiled output, carry-forward
            # can complete the platform from it instead of repeating the GPU run.
            blk["failed_gate"] = gate
            blk["gpu_passed_sha"] = obj.get("head_sha")
        else:
            blk.pop("failed_gate", None)
            blk.pop("gpu_passed_sha", None)
    obj["platforms"][platform] = blk
    if save:
        save_status(name, obj)
        # Entering an exclusive stage must publish the acquisition, or the lock
        # exists only in this checkout; see _publish_lock. Leaving one is not
        # symmetric: an unpushed RELEASE fails closed (other hosts wait on a
        # lock that is already over), and the verdict that ends the stage is
        # committed with its artifacts by commit-project moments later.
        if new_state in EXCLUSIVE_STAGES:
            obj = _publish_lock(name, platform)
    return obj


def set_not_portable(name, reason, by, clear=False):
    """Record, or lift, the judgement that this codebase cannot be ported.

    A PROJECT-level verdict, because that is the shape the evidence has: the reasons
    that reach it -- the compute core is CUTLASS/CuTe with no ROCm path, it needs
    NVSHMEM, it wants a ground-up Composable Kernel rewrite -- are facts about the
    source, true on every architecture at once. They were being recorded as a `blocked`
    flag on whichever arch happened to look, which reads as "this GPU cannot run it"
    and left every other arch free to be sent at the same wall.

    Two OTHER things look like this and are not:

      an OS that will not take the port -- ZhiLight's host runtime is POSIX to the
      bone -- is a GATE WAIVER on `windows`, which already exists and already needs
      maintainer approval;
      a toolchain or library defect on one platform -- a Triton codegen bug on
      gfx1100, rocBLAS picking a generic kernel on one Windows arch -- is genuinely
      per-arch and stays a `blocked` flag, with the report registered against that
      project (projects/<name>/deferred.json, via `deferred.py add --project`).

    `by` is required and never defaulted: an agent may assemble the case and must not
    return the verdict, exactly as with a licence clearance or a gate waiver."""
    obj = load_status(name)
    if clear:
        # Lifting a verdict that is not there used to reset whatever stage the
        # project WAS in to `planned`: a mistyped name sent a review-passed port
        # back to the porter with no transition checked.
        if project_stage(obj) != "not-portable":
            raise ValueError(
                f"{name}: stage is {project_stage(obj) or 'unclaimed'}, not "
                f"not-portable -- there is no verdict to lift")
        obj.pop("not_portable", None)
        obj["stage"] = "planned"
    else:
        if not (by or "").strip():
            raise ValueError(
                f"{name}: --by is required. Judging a project unportable is a person's "
                f"call; an agent recording its own verdict would satisfy nothing")
        if not (reason or "").strip():
            raise ValueError(f"{name}: --reason is required")
        obj["not_portable"] = {"reason": reason, "by": by, "at": now_iso()}
        obj["stage"] = "not-portable"
        # The verdict can land while a porter or reviewer holds the stage. Nobody
        # works an unportable project, so the lock ends with it; left held, a
        # later revive on any other platform was refused until a person released
        # a lock nobody had.
        if obj.get("porting"):
            _release_lock(obj)
    obj["updated_at"] = now_iso()
    save_status(name, obj)
    return obj


def set_blocked(name, platform, blocked, reason=None):
    obj = load_status(name)
    if platform not in obj["platforms"]:
        # An absent record means this arch has recorded nothing, which is exactly the
        # arch most likely to discover it cannot run the project at all -- so blocking
        # one has to be able to create the row, the way a stage transition does. Only
        # blocking creates it: writing a row that says "not blocked" would record an
        # intention to validate somewhere, which is fleet state and not a fact about
        # the port.
        if not blocked:
            raise ValueError(f"{name}: {platform} has recorded nothing; nothing to clear")
        obj["platforms"][platform] = _platform_block(None)
    blk = obj["platforms"][platform]
    blk["blocked"] = bool(blocked)
    blk["blocked_reason"] = reason if blocked else None
    blk["updated_at"] = now_iso()
    # An arch that gave up is not writing the fork. Without this the lock outlives
    # the only state machine path that releases it, and the next arch needs a human
    # takeover to work a project nobody is working.
    if blocked and (obj.get("porting") or {}).get("arch") == platform:
        _release_lock(obj)
    save_status(name, obj)
    return obj


def port_lock(name, take=None, release=False):
    """Show, take over, or release the fork-write lock. Returns the lock or None.

    Takeover is deliberately a command a person runs and never a timeout: an agent
    that stops mid-port leaves a held lock, and the difference between that and an
    agent still working is not visible from here."""
    if take:
        # A typo here wrote a lock no platform matches, which nothing could enter
        # and which failed the schema's platform pattern on every ref sweep.
        problem = platform_problem(take)
        if problem:
            raise ValueError(f"{name}: cannot take the lock for {take!r} -- {problem}")
    obj = load_status(name)
    if release or take:
        held = obj.get("porting")
        _release_lock(obj)                    # marker for the outgoing holder, if any
        if take:
            obj["porting"] = {"arch": take, "since": now_iso(),
                              "holder": lock_holder()}
        save_status(name, obj)
        what = f"taken by {take}" if take else "released"
        prev = f" (was {held['arch']} since {held.get('since')})" if held else ""
        sys.stderr.write(f"{name}: fork-write lock {what}{prev}\n")
        # A takeover or release the fleet cannot see decides nothing, and the
        # person who ran this command has no later commit-project to carry it.
        commit_and_push(f"projects/{name}/status.json",
                        f"{name}: fork-write lock {what}")
    return obj.get("porting")


def set_ext_type(name, ext_type):
    """Record what the project's build IS (cmake, torch-extension, meson, ...).

    The planner establishes it, and the only writer used to be `scaffold --ext`, so
    planner.md told the planner to edit status.json by hand -- the one thing every
    other instruction forbids. Free-form like the schema: the canonical values
    drive strategy selection, and reality has more build systems than a list."""
    ext_type = (ext_type or "").strip()
    if not ext_type or any(c.isspace() for c in ext_type):
        raise ValueError(f"{name}: ext_type must be one non-empty word "
                         f"(cmake, torch-extension, meson, makefile, ...)")
    obj = load_status(name)
    if obj.get("ext_type") == ext_type:
        return obj
    obj["ext_type"] = ext_type
    save_status(name, obj)
    return obj


def set_hold(name, on_hold, reason=None):
    """Project-wide postponement. A held project is skipped by the selector on
    every platform (actionable() returns False) without touching any platform
    state, so the hold is reversible and leaves resume points intact. Used to
    park a whole stack that we are deliberately not working yet."""
    obj = load_status(name)
    if on_hold:
        obj["on_hold"] = True
        obj["on_hold_reason"] = reason
    else:
        obj.pop("on_hold", None)
        obj.pop("on_hold_reason", None)
    obj["updated_at"] = now_iso()
    save_status(name, obj)
    return obj


def _clean_pr_url(raw):
    """Extract the http(s) URL from a pr_url argument. Guards against a caller
    capturing extra stdout (e.g. a `Warning: N uncommitted changes` line) into
    the value via command substitution -- store only the URL, never the noise."""
    m = re.search(r"https?://\S+", raw or "")
    if not m:
        raise ValueError(f"set-pr-open: no http(s) URL found in pr_url {raw!r}")
    return m.group(0)


def _gh_json(*args):
    """`gh` returning parsed JSON, or None if the call fails. Callers decide what a
    failure means; a network problem must never read as 'not approved'."""
    # utf-8, said out loud: gh prints UTF-8, and the platform default on Windows is
    # cp1252, where a single curly quote in a commit message made the reader thread
    # raise and left stdout as None.
    r = subprocess.run(["gh", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0 or r.stdout is None:
        return None
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return None


def _parse_json_pages(text):
    """The items of every page `gh api --paginate` printed, or None if any of it is
    not a JSON array. gh prints one array per page back to back (`[...][...]`), and
    newer versions can merge them; decoding value by value reads both."""
    dec, out, i, n = json.JSONDecoder(), [], 0, len(text)
    while True:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            return out
        try:
            page, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            return None
        if not isinstance(page, list):
            return None
        out.extend(page)


def _gh_json_pages(path):
    """Every item of a paginated REST list, or None if the call fails.

    GitHub returns 30 items per page by default. A decision is the LATEST event per
    author, so reading only the first page honours an early approval and never sees
    the objection that came after it on a long review PR."""
    sep = "&" if "?" in path else "?"
    r = subprocess.run(["gh", "api", "--paginate", f"{path}{sep}per_page=100"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        return None
    return _parse_json_pages(r.stdout)


def _pr_ref(url):
    """(owner/repo, number) from a PR URL."""
    m = re.search(r"github\.com/([^/]+/[^/]+)/pull/(\d+)", url or "")
    return (m.group(1), m.group(2)) if m else (None, None)


def fetch_review_pr(url):
    """Everything the approval gate needs about the review PR on our own fork.

    `lastEditedAt` and each review's `commit_id` are the load-bearing fields, and
    neither is available from `gh pr view` alone -- see pr_approval_valid for why
    they, rather than anything we record ourselves, are what the gate rests on."""
    pr = _gh_json("pr", "view", url, "--json",
                  "title,body,headRefOid,headRefName,baseRefName,state,"
                  "reviewDecision,url")
    if pr is None:
        return None
    slug, num = _pr_ref(pr.get("url") or url)
    if not slug:
        return None
    raw = _gh_json_pages(f"repos/{slug}/pulls/{num}/reviews")
    if raw is None:
        return None
    pr["review_list"] = [{"login": (r.get("user") or {}).get("login"),
                          "state": r.get("state"),
                          "at": r.get("submitted_at"),
                          "commit": r.get("commit_id"),
                          "body": r.get("body") or "",
                          "assoc": r.get("author_association"),
                          "id": r.get("id")} for r in raw]
    # Ordinary conversation comments count too, so the approver can just type in the
    # box GitHub puts in front of them. See _approving_review for what that costs.
    # A comments fetch that failed is not a PR with no comments: the objection this
    # gate exists to honour may be in the page that did not arrive.
    raw_c = _gh_json_pages(f"repos/{slug}/issues/{num}/comments")
    if raw_c is None:
        return None
    pr["comment_list"] = [{"login": (c.get("user") or {}).get("login"),
                           "state": "ISSUE_COMMENT",
                           "at": c.get("created_at"),
                           "commit": None,
                           "body": c.get("body") or "",
                           "assoc": c.get("author_association")} for c in raw_c]
    # When an approval carries no commit of its own, this is what it is compared
    # against. GitHub does not expose the time of an ordinary push, so the tip's
    # COMMITTER date stands in for it, joined below by the last force-push event: a
    # new, rebased or force-pushed commit trips the comparison, but an older commit
    # fast-forwarded in after the approval still slips past. The review form's commit
    # binding has no such gap, which is one more reason it is the preferred box.
    head = _gh_json("api", f"repos/{slug}/commits/{pr.get('headRefOid')}")
    pr["head_at"] = (((head or {}).get("commit") or {}).get("committer") or {}).get("date")
    pr["slug"], pr["number"] = slug, num
    owner, repo = slug.split("/", 1)
    # lastEditedAt tracks BODY edits only; a title rename is a RenamedTitleEvent on
    # the timeline and does not move it, so both are fetched.
    q = ('{repository(owner:"%s",name:"%s"){pullRequest(number:%s){lastEditedAt '
         'renames:timelineItems(itemTypes:RENAMED_TITLE_EVENT,last:1){nodes{'
         '... on RenamedTitleEvent{createdAt}}} '
         'forced:timelineItems(itemTypes:HEAD_REF_FORCE_PUSHED_EVENT,last:1){nodes{'
         '... on HeadRefForcePushedEvent{createdAt}}}}}}'
         % (owner, repo, num))
    g = _gh_json("api", "graphql", "-f", f"query={q}")
    if g is None:
        # The REST fetches above refuse on failure and this must too: an edit clock
        # nobody could read is not "never edited". Returning the PR with both clocks
        # None would let approval_currency skip the edit checks and pass an approval
        # whose title or body may have been rewritten -- the one incident on record
        # is the GraphQL endpoint timing out while REST kept working.
        return None
    node = ((((g or {}).get("data") or {}).get("repository") or {})
            .get("pullRequest") or {})
    pr["lastEditedAt"] = node.get("lastEditedAt")
    renames = (node.get("renames") or {}).get("nodes") or []
    pr["titleRenamedAt"] = (renames[0] or {}).get("createdAt") if renames else None
    # A force-push is the one push GitHub does timestamp. The committer date alone
    # misses a rewritten branch whose commits keep their old dates, which is exactly
    # what a history rebuild produces, so the later of the two clocks is the tip's.
    forced = (node.get("forced") or {}).get("nodes") or []
    pr["head_at"] = later_of(pr.get("head_at"),
                             (forced[0] or {}).get("createdAt") if forced else None)
    return pr


def later_of(a, b):
    """The later of two ISO-8601 UTC timestamps, either of which may be missing."""
    return max((t for t in (a, b) if t), default=None)


# The approval command. GitHub will not let a pull request's author approve it, and
# MOAT is authored and reviewed by the same person: agents run on the maintainer's
# credentials, so every review PR is self-authored and the APPROVED button is greyed
# out. A separate bot identity would fix that and is not available.
#
# So the signal is a comment carrying this exact line, in either place GitHub offers:
# a review comment or the ordinary conversation box. The review form is stronger,
# because GitHub stamps it with `commit_id` and the gate can compare that against the
# branch tip directly. A conversation comment carries no commit, so it is judged by
# time instead -- an approval is stale if anything was pushed after it was written.
# Both are accepted because the box a reviewer is actually looking at is the
# conversation box, and a gate people have to be told twice about is a gate people
# route around. Requiring the line to stand alone keeps "/moat approve is premature
# here" from reading as consent.
APPROVE_COMMAND = "/moat approve"
# The author's Request Changes button is greyed out for the same reason Approve is,
# so an objection needs a command form exactly as consent does. It supersedes the
# same author's earlier approval and blocks anyone else's until they approve again.
CHANGES_COMMAND = "/moat changes-requested"
# GitHub's own button is labelled "Request changes", so people type the command
# both ways; treating the imperative spelling as a typo would turn a clear
# objection into an "unrecognized command" blocker a person then has to clean up.
CHANGES_ALIAS = "/moat request-changes"
CHANGES_COMMANDS = (CHANGES_COMMAND, CHANGES_ALIAS)
MOAT_COMMANDS = (APPROVE_COMMAND, CHANGES_COMMAND, CHANGES_ALIAS)
# Who may give it. Anyone can comment; these are the associations GitHub reports for
# someone with write access to the repository.
APPROVE_ASSOC = ("OWNER", "MEMBER", "COLLABORATOR")
# A conversation comment carries no commit, and GitHub does not say when an ordinary
# push happened, so "nothing landed after this comment" was judged by the tip's
# committer date -- which a commit made BEFORE the approval and pushed AFTER it
# passes. A comment-form approval therefore names the commit it approves,
# `/moat approve <sha>` (a prefix of 7 or more hex digits), and is current only while
# that is the review PR's head. Approvals written before this date predate the rule
# and the instructions that state it, so they are still judged by time, exactly as
# they were; nothing a record or an agent can write moves an approval across the line,
# because the date is GitHub's own timestamp on the comment.
SHA_REQUIRED_FROM = "2026-11-19T00:00:00Z"
_APPROVE_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _moat_command(line):
    """(canonical command, approved sha or None) for one stand-alone `/moat` line.
    The canonical command is the line itself when it matches no known form."""
    words = line.split()
    if words[:2] == APPROVE_COMMAND.split() and len(words) == 3 \
            and _APPROVE_SHA_RE.match(words[2]):
        return (APPROVE_COMMAND, words[2].lower())
    return (" ".join(words), None)


def approved_sha(review):
    """The commit a `/moat approve <sha>` event names, or None when it names none.
    Two approve lines naming different commits name none: which one was meant is
    the approver's to say."""
    shas = {sha for cmd, sha in map(_moat_command, _moat_command_lines(
        review.get("body"))) if cmd == APPROVE_COMMAND}
    return next(iter(shas)) if len(shas) == 1 and None not in shas else None


def _moat_command_lines(body):
    """Stand-alone `/moat ...` lines in a body, with fenced code blocks skipped.

    The fence rule is load-bearing: every review PR opens with an instructions
    comment that QUOTES the approval line inside a fence, and before this rule the
    gate matched that quotation and read its own instructions as the maintainer's
    standing approval (marian-dev went upstream over an explicit rejection)."""
    fenced = False
    for ln in (body or "").splitlines():
        s = ln.strip()
        if s.startswith("```"):
            fenced = not fenced
            continue
        if not fenced and s.startswith("/moat"):
            yield s


def _command_of(review):
    """The decision this event's body carries: 'approve', 'changes-requested',
    None for chatter, or 'unknown' for a /moat line matching no known command.
    Unknown fails closed downstream -- a maintainer's typo must read as an
    unanswered question, never as chatter to publish over. A body carrying both
    commands is an objection: the ambiguity is theirs to resolve, not ours."""
    cmds = {_moat_command(ln)[0] for ln in _moat_command_lines(review.get("body"))}
    if not cmds:
        return None
    if cmds - set(MOAT_COMMANDS):
        return "unknown"
    if cmds & set(CHANGES_COMMANDS):
        return "changes-requested"
    return "approve"


def _is_approval_comment(review):
    # A DISMISSED review keeps its body, so one that said `/moat approve` would
    # otherwise go on approving after somebody dismissed it.
    return (review.get("assoc") in APPROVE_ASSOC
            and review.get("state") != "DISMISSED"
            and _command_of(review) == "approve")


def review_pr_binding_problems(obj, pr):
    """Why this fetched review PR is not a review of this project's validated port.

    An approval says "publish what this page shows". The gates say "the recorded
    head_sha passed". Nothing else ties the two together, so they are compared here:
    the PR must be on this project's fork, from its port branch into its mirror
    branch, with the branch tip equal to the commit the gates were satisfied at.
    Without this, another project's approved review PR authorises this one, and a
    commit pushed without `advance-head` ships under gates that never saw it."""
    probs = []
    fork = (obj.get("fork_url") or "").split("github.com/", 1)[-1].strip("/")
    fork = fork.removesuffix(".git")
    slug = pr.get("slug") or ""
    if not fork:
        probs.append("the record has no fork_url to check the review PR against")
    elif slug.lower() != fork.lower():
        probs.append(f"the review PR is on {slug or '?'}, not this project's fork "
                     f"{fork}")
    want_head = obj.get("fork_branch") or PORT_BRANCH
    if pr.get("headRefName") != want_head:
        probs.append(f"the review PR's head branch is {pr.get('headRefName') or '?'}, "
                     f"not the port branch {want_head}")
    want_base = obj.get("fork_default_branch") or "main"
    if pr.get("baseRefName") != want_base:
        probs.append(f"the review PR's base branch is {pr.get('baseRefName') or '?'}, "
                     f"not the upstream mirror {want_base}")
    tip, head = pr.get("headRefOid"), obj.get("head_sha")
    if not tip or not head:
        probs.append("cannot compare the review PR's tip with the recorded head_sha "
                     "(one of them is missing)")
    elif not same_commit(tip, head):
        probs.append(f"the review PR's tip {tip[:12]} is not the recorded head_sha "
                     f"{head[:12]} -- the gates were satisfied at a different commit; "
                     f"record the push with advance-head and revalidate")
    return probs


def _decision_events(pr):
    """The latest decision-carrying event per author, oldest input first.

    Chatter -- a comment or COMMENTED review with no /moat command -- neither is a
    decision nor undoes one; a /moat command in either box is a decision and
    supersedes the same author's earlier one."""
    latest = {}
    events = sorted((pr.get("review_list") or []) + (pr.get("comment_list") or []),
                    key=lambda r: r.get("at") or "")
    for r in events:
        if not r.get("login") or r.get("state") == "PENDING":
            continue
        if r.get("state") in ("COMMENTED", "ISSUE_COMMENT") \
                and _command_of(r) is None:
            continue          # ordinary chatter is not a decision, and does not undo one
        latest[r["login"]] = r
    return latest


def _approving_review(pr):
    """A standing approval on the review PR, or None.

    Only the latest decision per author counts: someone who approves and then
    requests changes -- by review or by `/moat changes-requested` -- has withdrawn
    the approval, and honouring the earlier event would publish over an objection.
    An outstanding objection from ANYONE with write access blocks, even alongside
    somebody else's approval, and so does an unrecognized /moat command from them:
    publishing while a reviewer may still be objecting is what this prevents."""
    latest = _decision_events(pr)
    if any(r.get("state") == "CHANGES_REQUESTED" for r in latest.values()):
        return None
    if pr.get("reviewDecision") == "CHANGES_REQUESTED":
        return None
    if any(_command_of(r) in ("changes-requested", "unknown")
           for r in latest.values() if r.get("assoc") in APPROVE_ASSOC):
        return None
    # An APPROVED review passes the same write-access test as the comment form:
    # on a public fork ANYONE can submit an approving review, and a drive-by
    # approval from an outsider must not open the gate.
    return next((r for r in latest.values()
                 if (r.get("state") == "APPROVED"
                     and r.get("assoc") in APPROVE_ASSOC)
                 or _is_approval_comment(r)), None)


def moat_command_audit(pr):
    """(blockers, notes) -- every /moat command on the review PR, judged.

    Run before anything opens upstream, so a command the gate did not understand
    surfaces to a person by name instead of being read as chatter. Blockers are
    standing objections and unrecognized commands from someone with write access,
    judged on each author's LATEST decision so a superseded typo does not block
    forever. Notes list commands from authors without write access -- they decide
    nothing, but a person should know someone tried."""
    blockers, notes = [], []
    for r in _decision_events(pr).values():
        cmd = _command_of(r)
        if cmd is None:
            continue
        who = f"{r.get('login')} at {r.get('at')}"
        if r.get("assoc") not in APPROVE_ASSOC:
            notes.append(f"{cmd!r} from {who}, who has no write access -- ignored")
        elif cmd == "unknown":
            bad = [c for c in _moat_command_lines(r.get("body"))
                   if _moat_command(c)[0] not in MOAT_COMMANDS]
            blockers.append(f"unrecognized command {', '.join(map(repr, bad))} from "
                            f"{who} -- known: {', '.join(MOAT_COMMANDS)}")
        elif cmd == "changes-requested":
            blockers.append(f"changes requested by {who} ({CHANGES_COMMAND}) -- "
                            f"standing until they post {APPROVE_COMMAND}")
    return blockers, notes


def _content_digest(pr):
    """Hash of exactly what a reviewer read: the title and the body together."""
    payload = f"{pr.get('title') or ''}\n\n{pr.get('body') or ''}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_pr_approval(name, review_pr=None):
    """Snapshot the approval that already exists on the review PR.

    The approval is the maintainer's APPROVED review on our own fork's PR -- one
    action, in one place, on the page that showed them the code, the title and the
    body. Nothing here asks anyone to approve anything a second time; it records
    what they approved so an unattended job can later prove that what it is about to
    publish upstream is that same thing."""
    obj = load_status(name)
    # A fix round's approval lives on the fix review PR; the original review_pr
    # already did its job when the upstream PR opened.
    fix_url = (obj.get("fix") or {}).get("review_pr")
    url = review_pr or fix_url or obj.get("review_pr")
    if not url:
        raise ValueError(f"{name}: no review_pr recorded; pass --review-pr <url>")
    pr = fetch_review_pr(url)
    if pr is None:
        raise ValueError(f"{name}: could not read the review PR at {url}")
    if pr.get("state") and pr.get("state") != "OPEN":
        # Raise like the other refusals here: the old ("closed", msg) tuple return
        # crashed the CLI, which indexed it as a snapshot dict.
        raise ValueError(
            f"{name}: the review PR is {str(pr['state']).lower()} -- reopen it to "
            f"submit, or the approval on it is not a live decision")
    blockers, _notes = moat_command_audit(pr)
    if blockers:
        raise ValueError(f"{name}: " + "; ".join(blockers))
    review = _approving_review(pr)
    if review is None:
        raise ValueError(f"{name}: no standing approval on {url}")
    # The same currency check every route that acts on an approval runs. Without it
    # this recorded an approval the branch had already moved past, and the publish
    # that follows a snapshot had one fewer chance to notice the push in between.
    code, why = approval_currency(pr)
    if code != "ok":
        raise ValueError(f"{name}: the approval on {url} does not cover what the "
                         f"review PR shows now ({code}): {why}")
    resolved = pr.get("url") or url
    if fix_url and resolved.rstrip("/") == fix_url.rstrip("/"):
        obj["fix"]["review_pr"] = resolved      # keep the original review_pr intact
    else:
        obj["review_pr"] = resolved
    obj["pr_approval"] = {
        "approved_by": review.get("login"),
        "at": review.get("at") or now_iso(),
        # The commit the review was actually attached to, not the branch tip: if
        # anything was pushed between the approval and this snapshot, those differ,
        # and the approved one is the truth.
        "head_sha": review.get("commit") or pr.get("headRefOid"),
        "content_sha256": _content_digest(pr),
        "review_pr": resolved,
    }
    save_record(name, obj,
                f"{name}: snapshot the approval standing on the review PR\n\n"
                f"Approved by {obj['pr_approval']['approved_by']} for "
                f"{(obj['pr_approval'].get('head_sha') or '?')[:12]}.")
    return obj["pr_approval"]


# Why an approval does not cover what we would publish. Callers act on these very
# differently -- `stale-commits` and `stale-content` mean the approval was overtaken
# and the reviewer should be asked again, while `withdrawn` means that already
# happened and nobody should be pinged a second time -- so the verdict is a code
# rather than prose to be pattern-matched.
APPROVAL_CODES = ("ok", "none", "withdrawn", "closed", "stale-commits",
                  "stale-content", "record-mismatch", "unverifiable", "unreachable",
                  "bad-command", "unbound")


def pr_approval_valid(name, live=True):
    """Does a standing approval still cover what we would publish right now?

    The checks that matter compare two GitHub facts against each other and consult
    nothing we wrote: the commit a review was attached to versus the branch's current
    tip, and when the title/body was last edited versus when the approval was given.
    That ordering is deliberate. Our own `pr_approval` snapshot lives in status.json
    on the project branch, which agents write to freely -- so anything that trusted
    the snapshot alone could be defeated by editing the file to match whatever the
    port now says. It is provenance (who approved, and when), cross-checked last.

    What this does NOT stop: someone with write access to the FORK force-pushing a
    different tree under the same sha, or GitHub itself lying. Both are outside the
    threat this addresses, which is an ordinary push landing after an approval and
    quietly riding out with it.

    Returns (ok, reason); see pr_approval_status for the machine-readable verdict.
    `live=False` checks only the snapshot, for callers with no network; it is weaker
    by construction, so say so rather than implying otherwise. An agent may neither
    grant an approval nor repair a stale one."""
    code, why = pr_approval_status(name, live=live)
    return (code == "ok", why)


def approval_currency(pr):
    """Is the approval on this fetched PR current, judging by the PR alone?

    Deliberately needs nothing we recorded, so it answers for a port whose approval
    has only just been clicked and never snapshotted -- the case that matters, since
    the click is the entire signal that a port may be submitted."""
    if pr.get("state") and pr.get("state") != "OPEN":
        return ("closed", f"the review PR is {str(pr['state']).lower()} -- reopen it to "
                          f"submit, or the approval on it is not a live decision")
    blockers, _notes = moat_command_audit(pr)
    if blockers:
        # Say WHICH command blocks rather than the generic "no standing approval":
        # a typo'd /moat line and a standing objection both need a person, and they
        # need to be told what to look at.
        return ("bad-command", "; ".join(blockers))
    review = _approving_review(pr)
    if review is None:
        # Withdrawn, dismissed, or overridden by a changes-requested review. Whoever
        # needs to act has been told; do not ping them again.
        return ("withdrawn", "no standing approval")

    # Was anything pushed after the approval? A review carries the commit it was
    # given against; compare it to where the branch is NOW.
    tip = pr.get("headRefOid")
    if review.get("commit") and tip and review["commit"] != tip:
        return ("stale-commits", f"approved {review['commit'][:8]} but the branch is now "
                                 f"at {tip[:8]} -- commits landed after the approval")
    # A commit named in the command binds the approval to it, in either box. This is
    # what closes the gap the time comparison below cannot: a commit made before the
    # approval and pushed after it has an old date and a different sha.
    named = approved_sha(review)
    if named:
        if not tip:
            return ("unverifiable", f"the approval names {named[:12]} and the review "
                                    f"PR's head could not be read")
        if not tip.lower().startswith(named):
            return ("stale-commits", f"approved {named[:12]} but the branch is now at "
                                     f"{tip[:12]} -- the approval names a different "
                                     f"commit")
    # An approval given in the conversation box carries no commit of GitHub's. From
    # SHA_REQUIRED_FROM on it must name one itself; an older one is judged by time,
    # as it always was: anything dated after it is content nobody approved.
    head_at, at = pr.get("head_at"), review.get("at")
    if not review.get("commit") and not named:
        if _command_of(review) == "approve" and (at or "") >= SHA_REQUIRED_FROM:
            return ("unbound", f"the approval is a conversation comment that names no "
                               f"commit, so it cannot be tied to what the branch "
                               f"holds now -- post `{APPROVE_COMMAND} "
                               f"{(tip or '<sha>')[:12]}` (the head you reviewed), or "
                               f"approve from the review form")
        if not head_at or not at:
            # Cannot tell whether anything landed after the approval. That is not the
            # same as "nothing did", and the precedent here is that an unreachable
            # review PR refuses rather than passing.
            return ("unverifiable", "no commit on the approval and the branch tip's "
                                    "date could not be read -- cannot show that "
                                    "nothing landed after it")
        if head_at > at:
            return ("stale-commits", f"approved at {at} but the branch tip dates from "
                                     f"{head_at} -- commits landed after the approval")

    # Was the title or body rewritten after the approval? GitHub leaves an approval
    # standing through an edit, so this is the only thing that catches it. Body and
    # title move different clocks (lastEditedAt vs the rename event), so both are
    # checked -- either one edited after the approval is content nobody approved.
    edited, at = pr.get("lastEditedAt"), review.get("at")
    if edited and at and edited > at:
        return ("stale-content", f"the body was edited at {edited}, after the "
                                 f"approval at {at}")
    renamed = pr.get("titleRenamedAt")
    if renamed and at and renamed > at:
        return ("stale-content", f"the title was renamed at {renamed}, after the "
                                 f"approval at {at}")
    return ("ok", f"approved by {review['login']} at {at}")


def pr_approval_status(name, live=True):
    """(code, detail) -- see APPROVAL_CODES. The logic pr_approval_valid describes."""
    obj = load_status(name)
    a = obj.get("pr_approval")
    if not a:
        return ("none", "no recorded approval")
    if not a.get("approved_by"):
        return ("none", "approval record has no approved_by")
    if not live:
        head = obj.get("head_sha")
        if head and not same_commit(a.get("head_sha"), head):
            return ("stale-commits", f"approved {(a.get('head_sha') or '?')[:8]}, fork is "
                                     f"now at {head[:8]} -- the code changed")
        return ("ok", f"recorded approval by {a['approved_by']} at {a['at']} "
                      f"(snapshot only, not re-checked against GitHub)")

    url = a.get("review_pr") or obj.get("review_pr")
    if not url:
        return ("none", "approval snapshot names no review PR to re-check")
    pr = fetch_review_pr(url)
    if pr is None:
        # Unreachable is not disproof. Refuse, but say which it is, so nobody reads
        # a network outage as a withdrawn approval.
        return ("unreachable", f"could not reach the review PR at {url}")

    code, why = approval_currency(pr)
    if code != "ok":
        return (code, why)
    review = _approving_review(pr)

    # 3. Provenance: does what we recorded still describe reality? A mismatch here
    #    means the record was edited, not that the port changed.
    if _content_digest(pr) != a.get("content_sha256"):
        return ("record-mismatch", "the recorded approval does not match the review PR's "
                                   "current title/body")
    if review.get("commit") and not same_commit(a.get("head_sha"), review["commit"]):
        return ("record-mismatch",
                f"the recorded approval names {(a.get('head_sha') or '?')[:8]}, but the "
                f"approval on GitHub is against {review['commit'][:8]}")

    return ("ok", f"approved by {review['login']} at {review.get('at')} on {url}, "
                  f"still standing at {(pr.get('headRefOid') or '?')[:8]}")


def license_tier(name, obj=None):
    """The project's licence tier, from utils/licenses.py. Unknown is tier 4.

    Resolves the record branch-first via project_record, like every other "what do
    we know about X" question -- load_status prefers the working tree, which let a
    stale trunk-era copy shadow a licence recorded on the project's own branch.
    Pass `obj` when the caller already holds the record, so both judge the same one."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import licenses
    if obj is None:
        obj, _where = project_record(name)
        if obj is None:
            raise FileNotFoundError(str(status_path(name)))
    return licenses.tier_of(obj.get("license_spdx"))


def license_gate(name, obj=None):
    """(ok, reason) -- may this port be offered upstream on licence grounds?

    Tiers 1 and 2 are cleared to contribute and pass. Tier 3 and tier 4 ALWAYS wait
    for a person, every time, and a clearance covers one project rather than setting a
    precedent for its tier. An agent may record a clearance only by carrying someone's
    decision into the file; it may not decide, which is why a record with no
    `approved_by` satisfies nothing -- the same rule as a gate waiver.

    A licence nobody recorded is reported separately from one that is genuinely
    restrictive. Both block -- publishing on an unverified licence is exactly the
    mistake worth preventing -- but the remedies are different, and conflating them
    would put a hundred unread licences in front of a person as though each were a
    judgement call. Reading a repo's licence establishes a FACT and any agent may do
    it; deciding to contribute under a restrictive one is a decision and never is."""
    if obj is None:
        obj, _where = project_record(name)
        if obj is None:
            raise FileNotFoundError(str(status_path(name)))
    spdx = obj.get("license_spdx")
    tier = license_tier(name, obj)
    if tier <= 2:
        return (True, f"tier {tier} ({spdx})")
    c = obj.get("license_clearance") or {}
    if c.get("approved_by"):
        return (True, f"tier {tier}, cleared by {c['approved_by']} at {c.get('at')}")
    if c:
        return (False, f"tier {tier}: a clearance is recorded but nobody approved it")
    if not spdx:
        return (False, "licence not recorded -- read the repo's licence and record it "
                       "in status.json.license_spdx; do not assume")
    return (False, f"tier {tier} ({spdx}): needs approval before it can be offered upstream")


# Intake's verdict, as data. The write-up in notes.md is the argument; this is the
# row in the queue a person reads. It is a RECOMMENDATION and never a decision --
# `verdict: decline` records what intake would choose, and only a person turns that
# into a disposition (see the autonomy boundary).
INTAKE_VERDICTS = ("fork", "decline")


def set_intake(name, verdict, summary, reason=None, duplicate=None, viable=None):
    """Record intake's recommendation on the project."""
    if verdict not in INTAKE_VERDICTS:
        raise ValueError(f"verdict must be one of {INTAKE_VERDICTS}")
    if verdict == "decline" and reason not in SKIP_REASONS:
        raise ValueError(f"a decline must name a reason from {SKIP_REASONS}")
    obj = load_status(name)
    obj["intake"] = {"verdict": verdict, "reason": reason,
                     "duplicate_effort": duplicate, "viable": viable,
                     "summary": summary, "at": now_iso()}
    save_status(name, obj)
    return obj["intake"]


def suggest_waiver(name, gate, reason):
    """Record an agent's CASE for waiving a gate. Satisfies nothing by itself.

    Written at the moment the evidence is in hand, which is the point of it. The
    obstacle a waiver answers is found mid-port, often by an unattended run with
    nobody to ask, and a finding with nowhere to go is one the next porter rediscovers
    -- ZhiLight and LichtFeld-Studio each had their Windows determination made once and
    then hand-copied onto the second Windows arch, "carried from windows-gfx1101
    determination", because this field had no writer.

    An unapproved waiver BLOCKS `pr_ready` rather than clearing anything, so recording
    a suggestion can never let a port out early. It only makes the case findable."""
    if gate not in WAIVABLE_GATES:
        raise ValueError(f"{gate!r} is not waivable (config/arches.toml waivable = "
                         f"{sorted(WAIVABLE_GATES)}). A gate nobody may waive is a gate "
                         f"that has to be satisfied or the port scoped around it")
    if not (reason or "").strip():
        raise ValueError(f"{name}: --reason is required; the case IS the record")
    obj = load_status(name)
    existing = (obj.get("waivers") or {}).get(gate) or {}
    if existing.get("approved_by"):
        raise ValueError(
            f"{name}: {gate} is already waived by {existing['approved_by']}. Overwriting "
            f"an approval with a suggestion would quietly un-approve it")
    obj.setdefault("waivers", {})[gate] = {"reason": reason, "suggested_at": now_iso()}
    save_status(name, obj)
    return obj["waivers"][gate]


def approve_waiver(name, gate, by, reason=None):
    """A maintainer's approval of a gate waiver, which is what makes it satisfy.

    Approves a specific CASE: without a suggestion on file, a reason must be given
    here, so the record always says what was waived and why rather than only that
    something was."""
    if gate not in WAIVABLE_GATES:
        raise ValueError(f"{gate!r} is not waivable (config/arches.toml waivable = "
                         f"{sorted(WAIVABLE_GATES)})")
    if not (by or "").strip():
        raise ValueError(
            f"{name}: --by is required. A waiver without it satisfies nothing, which is "
            f"what stops an agent certifying its own way past the one escapable gate")
    obj = load_status(name)
    w = dict((obj.get("waivers") or {}).get(gate) or {})
    if reason:
        w["reason"] = reason
    if not w.get("reason"):
        raise ValueError(f"{name}: no waiver suggested for {gate}; pass --reason to "
                         f"record what is being waived")
    w["approved_by"] = by
    w["at"] = now_iso()
    obj.setdefault("waivers", {})[gate] = w
    save_record(name, obj, f"{name}: {gate} waiver approved by {by}")
    return w


def refuse_waiver(name, gate, by, note):
    """A person declining a suggested waiver, with what they want done instead.

    The answer has to be recordable in BOTH directions or the queue only empties one
    way: an unanswered suggestion is reprinted by every orient forever, and the only
    way to silence it is approving it or hand-editing the file -- which is pressure in
    exactly the wrong direction, on the one gate that may be escaped at all.

    The refusal stays in the record rather than deleting the suggestion, because the
    next agent to hit the same wall needs to know it was asked and answered, and what
    to investigate instead. The gate stays unsatisfied either way."""
    if not (by or "").strip():
        raise ValueError(f"{name}: --by is required; a refusal is a person's answer too")
    if not (note or "").strip():
        raise ValueError(
            f"{name}: --note is required. A refusal without one leaves the next agent "
            f"exactly where the last one was, and it will suggest the same waiver again")
    obj = load_status(name)
    w = dict((obj.get("waivers") or {}).get(gate) or {})
    if not w:
        raise ValueError(f"{name}: no waiver suggested for {gate}")
    if w.get("approved_by"):
        raise ValueError(f"{name}: {gate} is already approved by {w['approved_by']}; "
                         f"withdrawing an approval is that person's call, not a refusal")
    w.update({"refused_by": by, "refused_at": now_iso(), "refused_note": note})
    obj.setdefault("waivers", {})[gate] = w
    save_record(name, obj, f"{name}: {gate} waiver refused by {by}")
    return w


def pending_waivers():
    """Every waiver awaiting an answer, across all refs. These BLOCK their project's
    PR, and the only thing that resolves one is a person. A refused one is answered and
    so is not here -- it still blocks, and the block is now a known quantity."""
    out = []
    for name, obj, _where in project_records():
        for gate, w in (obj.get("waivers") or {}).items():
            if not w.get("approved_by") and not w.get("refused_by"):
                out.append((name, gate, w.get("reason") or "", w.get("suggested_at") or ""))
    return sorted(out)


def set_license_spdx(name, spdx, evidence):
    """Record or correct the project's licence as a fact read from the repository.

    Reading a licence is a fact any agent may establish (see license_gate); until now
    the only way to change it after intake was a hand edit, which AGENTS.md forbids.
    TornadoVM was recorded with a stale identifier. A change of tier can loosen the
    licence gate, so the record keeps the previous value and the evidence URL, and a
    tier 3/4 result still needs a person's clearance exactly as before."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not evidence or not evidence.startswith("https://"):
        raise ValueError(f"{name}: --evidence must be a URL to the licence file")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    old = obj.get("license_spdx")
    obj["license_spdx"] = spdx
    obj.setdefault("license_spdx_history", []).append(
        {"from": old, "to": spdx, "evidence": evidence, "at": now_iso()})
    save_record(name, obj, f"{name}: licence {old} -> {spdx} ({evidence})")
    return old


def record_license_clearance(name, approved_by, note=None):
    """Record a person's decision to allow a tier 3/4 project upstream."""
    obj = load_status(name)
    obj["license_clearance"] = {"approved_by": approved_by, "at": now_iso(),
                                "tier": license_tier(name, obj),
                                **({"note": note} if note else {})}
    save_record(name, obj, f"{name}: licence clearance recorded, approved by {approved_by}")
    return obj["license_clearance"]


def set_review_pr(name, url):
    """Record the review PR on our own fork -- where the port gets approved.

    REFUSED while a required gate is unsatisfied. Approving that PR is what opens the
    upstream one, so recording it for an unfinished port puts that decision in front of
    a person early, asserting the work is ready when it is not.

    `upstream.py --review --apply` already refuses to OPEN one before the gates pass.
    This refuses to RECORD one, which is the half that closes the route around it: the
    instruction not to reach for `gh pr create` is what three reviewers broke in a
    single session, each in a different way, and an instruction is the weakest thing to
    put in front of a behaviour that has already failed three times.

    Clearing is always allowed. Undoing a mistake must not require the gates to pass --
    the two PRs opened this way had to be retracted before anything could be fixed."""
    obj = load_status(name)
    if url:
        unmet = sorted(unsatisfied_gates(obj))
        if unmet:
            raise ValueError(
                f"{name}: cannot record a review PR while {', '.join(unmet)} "
                f"{'is' if len(unmet) == 1 else 'are'} unsatisfied. The review PR is "
                f"where a person approves the FINISHED port, and their approval on it "
                f"opens the upstream PR. Finish the gates, then "
                f"`upstream.py --review --apply --name {name}` opens and records it.")
    if url:
        obj["review_pr"] = url
    else:
        # Absent, not null: the schema types this field as a string and the
        # status merge driver drops a null sticky field anyway.
        obj.pop("review_pr", None)
    save_record(name, obj, f"{name}: review PR "
                           + (f"recorded -- {url}" if url else "cleared"))
    return obj


# The PR lifecycle is recorded through save_record rather than save_status: each of
# these states a fact about a project without touching its files, and the project is
# branch-resident at exactly the moment they are called. Opening one from a session
# standing anywhere else used to fail, which is how the documented submission command
# could not submit.
def set_pr_open(name, pr_url, pr_number, published_sha=None):
    """Record the upstream PR. Project-level: it changes nothing an arch validated.

    Refuses to overwrite a DIFFERENT PR already recorded: an open one is the
    one-PR-at-a-time rule, and a finished one is history a follow-up archives
    (archive_pr), never clobbers. Re-recording the same number is idempotent
    recovery and allowed.

    `published_sha` is the head the new PR was SEEN to show, when the caller read
    it back. It is recorded as given, even when it is not head_sha: a PR that
    opened on a commit nobody approved must not be recorded as showing the
    approved one, and the disagreement between the two fields is what the
    reconciler reports as a moved head."""
    obj = load_status(name)
    cur_state, cur_num = obj.get("pr_state"), obj.get("pr_number")
    if cur_state and cur_num and int(pr_number) != int(cur_num):
        raise ValueError(
            f"{name}: PR #{cur_num} is already recorded as {cur_state} -- "
            + ("one open PR at a time; an open PR changes through the fix flow"
               if cur_state == "open" else
               f"archive it first (`moatlib.py archive-pr {name}`) so the finished "
               f"round becomes history instead of being overwritten"))
    obj["pr_url"] = _clean_pr_url(pr_url)
    obj["pr_number"] = int(pr_number)
    obj["pr_opened_at"] = now_iso()
    obj["pr_state"] = "open"
    # What the open PR shows. From here on, head_sha may run ahead of this on a
    # staging branch (see fix_branch); the PR branch itself moves only through
    # `upstream.py --merge-fix`, which is what advances this field.
    obj["published_sha"] = published_sha or obj.get("head_sha")
    save_record(name, obj, f"{name}: upstream PR opened -- {obj['pr_url']}"
                + ("" if same_commit(obj["published_sha"], obj.get("head_sha")) else
                   f"\n\nThe PR shows {str(obj['published_sha'])[:12]}, which is NOT "
                   f"the recorded head_sha {str(obj.get('head_sha'))[:12]}."))
    return obj


def _warn_staged_round(name, obj, how):
    """A PR that finished with a fix round still staged leaves a round that can
    never merge (fix_ready needs the PR open). Recording the finish is still right
    -- it is a fact about GitHub -- but the round has to be ruled on, so say so."""
    fix = obj.get("fix")
    if fix and fix.get("kind") != "sync":
        sys.stderr.write(
            f"WARNING {name}: the upstream PR {how} with the fix round on "
            f"{fix.get('branch')} still staged. That round cannot merge into a "
            f"finished PR: a person abandons it (`moatlib.py abandon-fix {name} "
            f"--by <who> --reason ...`), and its commits go out as a follow-up\n")


def set_pr_merged(name):
    """Record that the upstream PR merged. Recording it twice changes nothing: the
    first merge time stands."""
    obj = load_status(name)
    if "pr_url" not in obj:
        raise ValueError(f"{name}: no PR recorded, cannot mark as merged")
    if obj.get("pr_state") == "merged":
        return obj
    _warn_staged_round(name, obj, "merged")
    obj["pr_merged_at"] = now_iso()
    obj["pr_state"] = "merged"
    save_record(name, obj, f"{name}: upstream PR merged -- {obj['pr_url']}")
    return obj


def set_pr_closed(name, note=None):
    """Record that the upstream PR closed without merging. Refused for a PR
    recorded merged (a merged PR cannot close unmerged; if its work landed through
    another PR that is set-pr-landed-via). Recording it twice keeps the first
    close time."""
    obj = load_status(name)
    if "pr_url" not in obj:
        raise ValueError(f"{name}: no PR recorded, cannot mark as closed")
    if obj.get("pr_state") == "merged":
        raise ValueError(
            f"{name}: the upstream PR is recorded MERGED"
            + (f" at {obj.get('pr_merged_at')}" if obj.get("pr_merged_at") else "")
            + " -- a merged PR cannot close without merging. If the record is "
              "wrong, a person corrects it; this command will not overwrite a merge")
    if obj.get("pr_state") == "closed" and (not note
                                            or note == obj.get("pr_closed_note")):
        return obj
    if obj.get("pr_state") != "closed":
        _warn_staged_round(name, obj, "closed")
        obj["pr_closed_at"] = now_iso()
    obj["pr_state"] = "closed"
    if note:
        obj["pr_closed_note"] = note
    save_record(name, obj, f"{name}: upstream PR closed without merging -- "
                           f"{note or obj['pr_url']}")
    return obj


def set_maintained(name, evidence, by, note=None, clear=False):
    """Record a person's ruling that upstream adopted the fork BY REFERENCE: the
    maintainer declined to merge the port but points their users at the fork's
    port branch instead (aihwkit is the origin case -- IBM closed #770 and added
    a README section naming the fork's branch as the way to run on AMD GPUs).
    That makes the branch a public long-lived deliverable rather than a closed
    PR's leftovers, and the ruling changes three behaviors at once: pr_ready
    refuses, so no follow-up PR re-offers what a maintainer declined; the fork
    pre-push hook keeps refusing direct pushes to the branch exactly as it does
    under an open PR, because a branch people are told to clone is just as
    upstream-visible; and the drift sweep (`upstream.py --drift`) starts watching
    upstream for conflicts with the port. Later work lands through SYNC rounds
    (sync_branch), which ride the fix-round machinery end to end.

    A person's ruling, like a waiver or a clearance: `by` is required and never
    defaulted, and `evidence` names where upstream says so (the README section,
    the closing comment). If the record still calls the PR open, the live PR is
    consulted rather than trusted: the maintainer who closed it and pointed at
    the fork did both on GitHub, so their closure is recorded with the ruling --
    one decision, one command -- instead of demanding a second write first.
    --clear withdraws the ruling (upstream merged the port after all, or changed
    their mind)."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if clear:
        if not obj.get("maintained"):
            raise ValueError(f"{name}: no maintained ruling recorded")
        ok, why = record_writable_here(name)
        if not ok:
            raise ValueError(why)
        obj.pop("maintained", None)
        save_record(name, obj, f"{name}: maintained-fork ruling cleared by {by}")
        return obj
    if not evidence:
        raise ValueError(f"{name}: evidence is required -- name where upstream "
                         f"points at the fork (README section, closing comment)")
    if obj.get("fix"):
        raise ValueError(f"{name}: a round is still recorded on "
                         f"{obj['fix'].get('branch')!r} -- a person sorts that "
                         f"out before ruling the fork maintained")
    # In flight again, indefinitely: the same re-home rule as fix_branch, for the
    # same reason -- sync rounds write records, and a post-PR record is usually
    # trunk-resident.
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
        obj, _where = project_record(name)
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    st = obj.get("pr_state")
    if st == "open":
        # The ruling implies the PR ended; ask GitHub rather than a stale record.
        repo, num = _pr_ref(obj.get("pr_url"))
        if not repo:
            raise ValueError(f"{name}: pr_state is open and there is no usable "
                             f"pr_url to verify against")
        live = _gh_json("pr", "view", num, "--repo", repo,
                        "--json", "state,closedAt")
        if not live or not live.get("state"):
            raise ValueError(f"{name}: cannot read {repo}#{num} to confirm the "
                             f"PR ended -- an outage is not a closure; retry "
                             f"when GitHub is reachable")
        if live["state"] == "MERGED":
            raise ValueError(f"{name}: {repo}#{num} MERGED -- record that "
                             f"(set-pr-merged) instead; maintained-by-reference "
                             f"is for a port upstream declined to merge")
        if live["state"] != "CLOSED":
            raise ValueError(f"{name}: {repo}#{num} is still open on GitHub -- "
                             f"a maintained ruling contradicts a live PR; the "
                             f"normal PR flow covers it")
        obj["pr_state"] = "closed"
        obj["pr_closed_at"] = live.get("closedAt") or now_iso()
        obj["pr_closed_note"] = (note or "upstream adopted the fork by "
                                         f"reference: {evidence}")
    elif st == "merged":
        raise ValueError(f"{name}: the upstream PR merged -- the port lives "
                         f"upstream and the fork is not the source of support")
    elif st != "closed":
        raise ValueError(f"{name}: no finished upstream PR recorded "
                         f"(pr_state={st!r}) -- the ruling records how a PR "
                         f"ended, and none did")
    obj["maintained"] = {"evidence": evidence, "by": by, "at": now_iso()}
    if note:
        obj["maintained"]["note"] = note
    save_record(name, obj,
                f"{name}: fork ruled MAINTAINED by {by} -- upstream points at "
                f"{obj.get('fork_branch') or PORT_BRANCH} ({evidence})")
    return obj


def set_no_upstream(name, evidence, by, note=None, clear=False):
    """Record a person's ruling that this port has NO UPSTREAM DESTINATION: the
    upstream repository is archived (read-only) or otherwise cannot take a pull
    request, so the fork's port branch is the deliverable and stays one. dietgpu
    is the origin case -- facebookresearch/dietgpu was archived after the port
    was validated, and the port sat on the ready-to-open list for a PR GitHub
    would refuse.

    The ruling does one thing: pr_ready refuses, which takes the project off
    every list that offers an upstream PR (pr-candidates, the review-PR sweep,
    the publish step). It is not `set-maintained`: nobody upstream points users
    at the fork, nothing freezes the port branch, and there is no drift to
    watch on a repository that cannot move. It is not a disposition either: the
    port is finished, validated work, not a candidate set aside.

    A person's ruling, like a waiver: `by` is required and never defaulted, and
    `evidence` names where it can be checked (the upstream repository URL
    showing the archive banner). A PR that already exists is a contradiction a
    person sorts out first -- an open one is live, and a finished one already
    says how the round ended. --clear withdraws the ruling (upstream was
    unarchived, or moved somewhere that takes pull requests)."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if clear:
        if not obj.get("no_upstream"):
            raise ValueError(f"{name}: no no-upstream ruling recorded")
        ok, why = record_writable_here(name)
        if not ok:
            raise ValueError(why)
        obj.pop("no_upstream", None)
        save_record(name, obj, f"{name}: no-upstream ruling cleared by {by}")
        return obj
    if not evidence:
        raise ValueError(f"{name}: evidence is required -- name where the missing "
                         f"destination can be checked (the archived upstream's URL)")
    if obj.get("pr_state") or obj.get("pr_url"):
        raise ValueError(f"{name}: an upstream PR is recorded "
                         f"(pr_state={obj.get('pr_state')!r}) -- that PR already "
                         f"says where this port went; a no-upstream ruling is for "
                         f"a port that never had anywhere to go")
    if obj.get("maintained"):
        raise ValueError(f"{name}: the fork is already ruled maintained, which "
                         f"settles the PR question on its own")
    if obj.get("review_pr"):
        raise ValueError(f"{name}: a fork review PR is still recorded "
                         f"({obj['review_pr']}) -- approving it would publish to a "
                         f"repository that cannot take the PR; close it and "
                         f"`set-review-pr {name} --clear` first")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["no_upstream"] = {"evidence": evidence, "by": by, "at": now_iso()}
    if note:
        obj["no_upstream"]["note"] = note
    save_record(name, obj,
                f"{name}: ruled NO UPSTREAM DESTINATION by {by} ({evidence})")
    return obj


def set_fork_url(name, url, by, reason=None):
    """Record a person's ruling that the port lives in a repository other than the
    organization fork that intake assumes. cupy is the origin case: AMD already keeps
    ROCm/cupy as the staging fork for upstream CuPy PRs, so a second fork would be
    duplication. The port branch must already exist there (a read-only ls-remote
    checks it), because that branch is what every later stage clones and pushes.
    An open upstream PR already has its head repository, so that refuses."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if obj.get("pr_state") == "open":
        raise ValueError(f"{name}: an upstream PR is open -- its head repository "
                         f"is set on GitHub, not here")
    url = url.rstrip("/").removesuffix(".git")
    if not url.startswith("https://github.com/") or url.count("/") != 4:
        raise ValueError(f"{name}: expected https://github.com/<owner>/<repo>, got {url!r}")
    branch = obj.get("fork_branch") or PORT_BRANCH
    if release_line(obj):
        # A release line's two branches are copies of upstream's release branch,
        # which `mirror-branch` creates once the fork is recorded -- so only the
        # repository has to be reachable here, or the ruling could never be made.
        r = subprocess.run(["git", "ls-remote", "--heads", url],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        if r.returncode:
            raise ValueError(f"{name}: cannot reach {url} -- "
                             f"{(r.stderr or r.stdout).strip()[:120]}")
    else:
        r = subprocess.run(["git", "ls-remote", url, f"refs/heads/{branch}"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        if r.returncode or not r.stdout.strip():
            raise ValueError(f"{name}: no branch {branch!r} on {url} -- create it "
                             f"there from upstream's "
                             f"{obj.get('fork_default_branch')} first")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    old = obj.get("fork_url")
    obj["fork_url"] = url
    obj["fork_url_ruling"] = {"url": url, "previous": old, "by": by, "at": now_iso()}
    if reason:
        obj["fork_url_ruling"]["reason"] = reason
    save_record(name, obj, f"{name}: fork {old} -> {url}, ruled by {by}")
    return obj


def _repoint_pr_urls(obj, old, new):
    """Rewrite the pull-request links recorded under the repository's old address.
    Returns how many changed. Pull requests travel with a transferred repository
    and keep their numbers, and the old address is only a redirect until someone
    reuses the name (ffpa-attn's was reused within the day, and every lookup of
    our merged PR then failed)."""
    if not old or not new or old.lower() == new.lower():
        return 0
    prefix = old.rstrip("/") + "/"

    def moved(u):
        return (new.rstrip("/") + "/" + u[len(prefix):]
                if isinstance(u, str) and u.lower().startswith(prefix.lower()) else u)
    n = 0
    holders = [obj] + [h for h in obj.get("pr_history") or [] if isinstance(h, dict)]
    for h in holders:
        if moved(h.get("pr_url")) != h.get("pr_url"):
            h["pr_url"] = moved(h["pr_url"])
            n += 1
        via = h.get("landed_via")
        if isinstance(via, dict) and moved(via.get("url")) != via.get("url"):
            via["url"] = moved(via["url"])
            n += 1
    return n


def set_upstream_url(name, url, by, reason=None):
    """Record a person's ruling that the upstream repository now lives at `url`.

    Repositories move: HEonGPU went from Alisah-Ozcan to the enCRYPTON-labs
    organization while its port was in review. GitHub redirects the old name, but
    only until someone reuses it, and the recorded URL is what the fork-lineage
    check, the fetches and the dispositions key are derived from.

    This follows a rename and nothing else. The record's `upstream_repo_id` is the
    identity; the new URL must be the canonical name of the repository with that
    id, as GitHub reports it now. A record with no id, an unreachable GitHub, a
    different repository, or a name that merely redirects to the canonical one
    are all refused, so the command can never repoint a project at other code."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    url = url.rstrip("/").removesuffix(".git")
    if not url.startswith("https://github.com/") or url.count("/") != 4:
        raise ValueError(f"{name}: expected https://github.com/<owner>/<repo>, got {url!r}")
    old = (obj.get("upstream_url") or "").rstrip("/").removesuffix(".git")
    if url == old:
        # Already ruled, by tooling that left the PR links on the old address:
        # finish that, and refuse only when there is nothing left to do.
        prev = (obj.get("upstream_url_ruling") or {}).get("previous")
        ok, why = record_writable_here(name)
        if prev and ok and _repoint_pr_urls(obj, prev, url):
            save_record(name, obj, f"{name}: pull-request links follow the "
                                   f"upstream to {url}")
            return obj
        raise ValueError(f"{name}: upstream_url is already {url}")
    rid = obj.get("upstream_repo_id")
    if not rid:
        raise ValueError(f"{name}: the record has no upstream_repo_id, so nothing "
                         f"can show {url} is the same repository")
    slug = url.split("github.com/", 1)[1]
    live = _gh_json("api", f"repos/{slug}")
    if not live or "id" not in live:
        raise ValueError(f"{name}: cannot read {slug} from GitHub -- not verified, "
                         f"nothing written")
    if int(live["id"]) != int(rid):
        raise ValueError(f"{name}: {slug} is repository {live['id']}, not the "
                         f"recorded upstream {rid} -- a different repository, "
                         f"not a rename")
    canon = (live.get("full_name") or "")
    if canon.lower() != slug.lower():
        raise ValueError(f"{name}: {slug} redirects to {canon}; give the canonical "
                         f"https://github.com/{canon}")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    url = f"https://github.com/{canon}"
    obj["upstream_url"] = url
    _repoint_pr_urls(obj, old, url)
    obj["upstream_url_ruling"] = {"url": url, "previous": old or None,
                                  "by": by, "at": now_iso()}
    if reason:
        obj["upstream_url_ruling"]["reason"] = reason
    save_record(name, obj, f"{name}: upstream {old} -> {url}, ruled by {by}")
    return obj


def set_pr_landed_via(name, url, by, note=None, content_differs=False):
    """Record a person's ruling that the recorded upstream PR closed unmerged
    because its work landed through another PR, `url`, in the same repository.

    colmap is the origin case: the maintainer closed our #4635 and merged his own
    #4795, which carried our commits plus his. GitHub reports ours CLOSED, so the
    reconciler read a record saying "merged" as drift, and a record saying
    "closed" would have said the port was declined. The truth is a third thing:
    `pr_url` stays the PR we opened, `pr_state` is "merged" with the superseding
    PR's merge time, and `landed_via` names where it landed.

    Everything is read live and anything unverifiable is refused: our PR must be
    closed and unmerged, the other must be merged in the same repository, and
    every commit of ours must be among its commits. A maintainer who rewrote the
    work instead of carrying the commits is recorded only with `content_differs`,
    which a person asserts after reading both."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    ours = _pr_ref(obj.get("pr_url"))
    if not ours[0]:
        raise ValueError(f"{name}: no upstream PR recorded, nothing to supersede")
    commit = re.fullmatch(r"https://github\.com/([^/]+/[^/]+)/commit/([0-9a-f]{7,40})/?",
                          url or "")
    if commit:
        return _landed_via_commit(name, obj, ours, commit.group(1), commit.group(2),
                                  by, note, content_differs)
    theirs = _pr_ref(url)
    if not theirs[0] or not url.startswith("https://github.com/"):
        raise ValueError(f"{name}: expected https://github.com/<owner>/<repo>/pull/<n> "
                         f"or .../commit/<sha>, got {url!r}")
    if theirs[0].lower() != ours[0].lower():
        raise ValueError(f"{name}: {url} is not in {ours[0]}, the repository of the "
                         f"recorded PR")
    if theirs[1] == ours[1]:
        raise ValueError(f"{name}: {url} is the recorded PR itself")
    fields = "state,mergedAt,mergeCommit,commits,url"
    mine = _gh_json("pr", "view", ours[1], "--repo", ours[0], "--json", fields)
    other = _gh_json("pr", "view", theirs[1], "--repo", theirs[0], "--json", fields)
    if not mine or not other:
        raise ValueError(f"{name}: cannot read both pull requests from GitHub -- "
                         f"not verified, nothing written")
    if mine.get("state") != "CLOSED" or mine.get("mergedAt"):
        raise ValueError(f"{name}: recorded PR #{ours[1]} is {mine.get('state')}, not "
                         f"closed unmerged -- nothing superseded it")
    if other.get("state") != "MERGED" or not other.get("mergedAt"):
        raise ValueError(f"{name}: #{theirs[1]} is {other.get('state')}, not merged")
    have = {c.get("oid") for c in other.get("commits") or []}
    missing = [c.get("oid") for c in mine.get("commits") or [] if c.get("oid") not in have]
    if not mine.get("commits"):
        missing = ["(the recorded PR lists no commits)"]
    if missing and not content_differs:
        raise ValueError(f"{name}: #{theirs[1]} does not carry {len(missing)} commit(s) "
                         f"of #{ours[1]} ({', '.join(str(m)[:9] for m in missing[:5])}); "
                         f"if the work landed rewritten, a person says so with "
                         f"--content-differs")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["landed_via"] = {"url": other.get("url") or url, "number": int(theirs[1]),
                         "merged_at": other["mergedAt"],
                         "carried": "content-differs" if missing else "commits",
                         "by": by, "at": now_iso()}
    mc = (other.get("mergeCommit") or {}).get("oid")
    if mc:
        obj["landed_via"]["merge_commit"] = mc
    if note:
        obj["landed_via"]["note"] = note
    obj["pr_state"] = "merged"
    obj["pr_merged_at"] = other["mergedAt"]
    save_record(name, obj, f"{name}: PR #{ours[1]} landed via #{theirs[1]}, "
                           f"ruled by {by}")
    return obj


def _landed_via_commit(name, obj, ours, repo, sha, by, note, content_differs):
    """set_pr_landed_via for work that landed as a COMMIT with no pull request.

    MMseqs2 is the origin case: the maintainer closed our #1174, took the changes
    into the project's own source repository and synced them to the public one in
    a commit. There is no merged PR to name and the commit is not one of ours, so
    this is always a rewrite a person asserts (`content_differs`). What is
    verified live: our PR is closed unmerged, and the commit exists in the same
    repository and is on its default branch."""
    if repo.lower() != ours[0].lower():
        raise ValueError(f"{name}: that commit is not in {ours[0]}, the repository "
                         f"of the recorded PR")
    if not content_differs:
        raise ValueError(f"{name}: a commit outside any pull request does not carry "
                         f"our commits; a person who compared the two says the work "
                         f"landed with --content-differs")
    mine = _gh_json("pr", "view", ours[1], "--repo", ours[0], "--json",
                    "state,mergedAt")
    c = _gh_json("api", f"repos/{repo}/commits/{sha}")
    info = _gh_json("api", f"repos/{repo}")
    if not mine or not c or not c.get("sha") or not info:
        raise ValueError(f"{name}: cannot read the pull request and the commit from "
                         f"GitHub -- not verified, nothing written")
    if mine.get("state") != "CLOSED" or mine.get("mergedAt"):
        raise ValueError(f"{name}: recorded PR #{ours[1]} is {mine.get('state')}, not "
                         f"closed unmerged -- nothing superseded it")
    default = info.get("default_branch") or ""
    cmp = _gh_json("api", f"repos/{repo}/compare/{c['sha']}...{default}")
    if not cmp or cmp.get("status") not in ("ahead", "identical"):
        raise ValueError(f"{name}: {c['sha'][:12]} is not on {repo}'s default branch "
                         f"({default or 'unknown'}) -- the work has not landed there")
    when = ((c.get("commit") or {}).get("committer") or {}).get("date")
    if not when:
        raise ValueError(f"{name}: {c['sha'][:12]} carries no commit date")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["landed_via"] = {"url": c.get("html_url")
                         or f"https://github.com/{repo}/commit/{c['sha']}",
                         "commit": c["sha"], "merged_at": when,
                         "carried": "content-differs", "by": by, "at": now_iso()}
    if note:
        obj["landed_via"]["note"] = note
    obj["pr_state"] = "merged"
    obj["pr_merged_at"] = when
    save_record(name, obj, f"{name}: PR #{ours[1]} landed via commit "
                           f"{c['sha'][:12]}, ruled by {by}")
    return obj


def set_landed_split(name, urls, by, note=None):
    """Record a person's ruling that the port reached upstream as several pull
    requests rather than one, all merged.

    gpu4pyscf is the origin case: the maintainers asked for the port in pieces
    (#1009, #1055-#1061, #1069, #1075), tracked in an issue, and the fork's port
    branch ended up with upstream's own tree. No single PR was ever recorded, so the
    project sat at review-passed and pr-candidates kept offering it.

    Verified live: every URL is a merged pull request in the upstream repository.
    That the split PRs carry the whole port is the person's assertion (`by`), made
    after comparing the port branch with upstream. The latest-merged PR becomes
    `pr_url` so every reader of the single-PR fields (README, the sweep, archive_pr)
    keeps working; `pr_split` lists them all; `published_sha` is the current head,
    so the port has nothing outstanding until a later head moves past it."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    if obj.get("pr_url"):
        raise ValueError(f"{name}: an upstream PR is already recorded "
                         f"({obj['pr_url']}); for a PR that landed through another "
                         f"one use set-pr-landed-via")
    if obj.get("fix"):
        raise ValueError(f"{name}: a round is staged on {obj['fix'].get('branch')!r} "
                         f"-- finish or abandon it first")
    if not obj.get("head_sha"):
        raise ValueError(f"{name}: no head_sha recorded")
    repo = re.sub(r"^https://github\.com/", "", (obj.get("upstream_url") or "")
                  .rstrip("/")).removesuffix(".git")
    if len(urls) < 2:
        raise ValueError(f"{name}: a split delivery names at least two pull requests")
    refs = []
    for url in urls:
        r, num = _pr_ref(url)
        if not r or not url.startswith("https://github.com/"):
            raise ValueError(f"{name}: expected https://github.com/<owner>/<repo>/pull/"
                             f"<n>, got {url!r}")
        if r.lower() != repo.lower():
            raise ValueError(f"{name}: {url} is not in {repo}, the upstream repository")
        if num in (n for _, n, _ in refs):
            raise ValueError(f"{name}: #{num} is listed twice")
        refs.append((r, num, url))
    rows = []
    for r, num, url in refs:
        pr = _gh_json("pr", "view", num, "--repo", r, "--json", "state,mergedAt,url")
        if not pr:
            raise ValueError(f"{name}: cannot read #{num} from GitHub -- not verified, "
                             f"nothing written")
        if pr.get("state") != "MERGED" or not pr.get("mergedAt"):
            raise ValueError(f"{name}: #{num} is {pr.get('state')}, not merged")
        rows.append({"url": pr.get("url") or url, "number": int(num),
                     "merged_at": pr["mergedAt"]})
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    rows.sort(key=lambda x: x["merged_at"])
    last = rows[-1]
    obj["pr_split"] = {"prs": rows, "by": by, "at": now_iso()}
    if note:
        obj["pr_split"]["note"] = note
    obj["pr_url"], obj["pr_number"] = last["url"], last["number"]
    obj["pr_state"], obj["pr_merged_at"] = "merged", last["merged_at"]
    obj["published_sha"] = obj["head_sha"]
    save_record(name, obj, f"{name}: delivered upstream as {len(rows)} split PRs "
                           f"(last #{last['number']}), ruled by {by}")
    return obj


def set_base_branch(name, branch, by, reason=None):
    """Record a person's ruling that the upstream PR targets `branch` rather than
    the default branch recorded at scaffold. GOMC is the origin case: upstream's
    CONTRIBUTING.md asks for pull requests against `development`, not `main`.

    `fork_default_branch` is both the PR base and the fork branch kept as a clean
    mirror of upstream's, so the branch must already exist on the fork -- a
    person mirrors it there first, and this checks with a read-only ls-remote.
    An open upstream PR already has its base, and a recorded approval was given
    on a diff against the old one, so both refuse."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if obj.get("pr_state") == "open":
        raise ValueError(f"{name}: an upstream PR is open -- its base is set on "
                         f"GitHub, not here")
    if obj.get("pr_approval"):
        raise ValueError(f"{name}: a PR approval is recorded against the diff from "
                         f"{obj.get('fork_default_branch')!r}; a new base needs a "
                         f"new approval -- clear it first")
    fork = obj.get("fork_url")
    if not fork:
        raise ValueError(f"{name}: no fork recorded -- the base must exist on it")
    r = subprocess.run(["git", "ls-remote", fork, f"refs/heads/{branch}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    if r.returncode or not r.stdout.strip():
        raise ValueError(f"{name}: no branch {branch!r} on {fork} -- mirror "
                         f"upstream's {branch} to the fork first")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    old = obj.get("fork_default_branch")
    obj["fork_default_branch"] = branch
    obj["base_branch_ruling"] = {"branch": branch, "previous": old,
                                 "by": by, "at": now_iso()}
    if reason:
        obj["base_branch_ruling"]["reason"] = reason
    save_record(name, obj, f"{name}: PR base {old} -> {branch}, ruled by {by}")
    return obj


def set_upstream_tag(name, tag, by, reason=None):
    """Record a person's ruling that a release line follows upstream TAG rather
    than an upstream branch named like `fork_default_branch` (see
    upstream_source). The origin case is every upstream that cuts releases only
    as tags on its main branch: CV-CUDA v0.19.0, aihwkit v1.2.0, cuSZ v0.19.1.

    Only a release line has a pristine mirror to seed, so anything else refuses.
    The tag must exist upstream. Moving an already-recorded tag is how a later
    upstream patch release reaches the line (v0.19.0 -> v0.19.1, then a sync
    round absorbs it), so the new tag's commit must descend from the old one's:
    the mirror is only ever fast-forwarded, and a tag cut on a diverged branch is
    a new line, not a patch. Refused while a round is staged, or a review PR or
    approval describes the diff against the old base."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    if not release_line(obj):
        raise ValueError(f"{name}: not a release line (set-delivery fork-release "
                         f"first) -- only a release line mirrors an upstream tag")
    if not tag or tag.startswith("-") or not valid_ref_name(f"refs/tags/{tag}"):
        raise ValueError(f"{name}: {tag!r} is not a valid tag name")
    if obj.get("fix"):
        raise ValueError(f"{name}: a round is staged on {obj['fix'].get('branch')!r} "
                         f"against the current base -- finish or abandon it first")
    if obj.get("review_pr") or obj.get("pr_approval"):
        raise ValueError(f"{name}: a review PR or approval is recorded against the "
                         f"diff from the current base; clear it first")
    new_tip = upstream_source_tip({**obj, "upstream_tag": tag})
    if not new_tip:
        raise ValueError(f"{name}: no tag {tag!r} on {obj['upstream_url']}")
    old = obj.get("upstream_tag")
    if old and old != tag:
        repo = _mirror_repo(name, obj)

        def git(*a):
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=3600)

        f = git("fetch", "-q", "upstream", f"+refs/tags/{old}:refs/mirror/oldtag",
                f"+refs/tags/{tag}:refs/mirror/newtag")
        if f.returncode:
            raise ValueError(f"{name}: cannot fetch {old} and {tag} from upstream: "
                             f"{(f.stderr or f.stdout).strip()[:160]}")
        if git("merge-base", "--is-ancestor", "refs/mirror/oldtag",
               "refs/mirror/newtag").returncode:
            raise ValueError(f"{name}: {tag} does not descend from {old} -- the "
                             f"mirror only fast-forwards; a release cut from "
                             f"diverged history is a new release line")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["upstream_tag"] = tag
    obj["upstream_tag_ruling"] = {"tag": tag, "previous": old, "by": by,
                                  "at": now_iso()}
    if reason:
        obj["upstream_tag_ruling"]["reason"] = reason
    save_record(name, obj, f"{name}: mirror follows upstream tag {tag} "
                           f"(was {old or 'a branch'}), ruled by {by}")
    return obj


def set_fork_branch(name, branch, by, reason=None):
    """Record a person's ruling that the port lives on fork branch `branch` rather
    than `moat-port`. A release line is the origin case: `warp-1.14`'s port is
    `release/1.14.0.amd0`, named after the release it ships, beside the pristine
    `release-1.14` that mirrors upstream. Everything downstream already reads
    `fork_branch` (the hook, the review PR, the merge path); this is the one place
    that writes it.

    Refused while the current branch is upstream-visible or carries a decision:
    an open PR has its head on GitHub, a maintained or delivered branch is what
    people were told to clone, a staged round targets the current branch, and a
    review PR or recorded approval was given on the old branch's diff. A recorded
    head_sha is accepted only when the new branch's tip on the fork IS that
    commit -- a rename that keeps the validated content -- because otherwise every
    validation would silently describe a branch nobody ships."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    if obj.get("pr_state") == "open":
        raise ValueError(f"{name}: an upstream PR is open -- its head branch is set "
                         f"on GitHub, not here")
    if obj.get("maintained") or release_delivered(obj):
        raise ValueError(f"{name}: {obj.get('fork_branch') or PORT_BRANCH} is a "
                         f"public fixed point (maintained or a delivered release); "
                         f"it is never renamed")
    if obj.get("fix"):
        raise ValueError(f"{name}: a round is staged against the current branch on "
                         f"{obj['fix'].get('branch')!r} -- finish or abandon it first")
    if obj.get("review_pr") or obj.get("pr_approval"):
        raise ValueError(f"{name}: a review PR or approval is recorded against the "
                         f"current branch's diff; close it and `set-review-pr {name} "
                         f"--clear` first")
    base = obj.get("fork_default_branch") or "main"
    if not branch or branch.startswith("-") \
            or not valid_ref_name(f"refs/heads/{branch}"):
        raise ValueError(f"{name}: {branch!r} is not a valid branch name")
    if branch == base:
        raise ValueError(f"{name}: {branch!r} is the upstream mirror and review base "
                         f"-- the port needs its own branch beside it")
    if branch.startswith(("moat-fix-", "moat-sync-")):
        raise ValueError(f"{name}: {branch!r} is in the staging-branch namespace "
                         f"that fix and sync rounds own")
    if release_line(obj):
        release_tag({**obj, "fork_branch": branch})   # raises on an underivable tag
    head = obj.get("head_sha")
    if head:
        tip = ""
        if obj.get("fork_url"):
            r = subprocess.run(["git", "ls-remote", obj["fork_url"],
                                f"refs/heads/{branch}"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            tip = (r.stdout.split() or [""])[0]
        if not same_commit(tip, head):
            raise ValueError(f"{name}: head_sha is {head[:12]} but {branch!r} on the "
                             f"fork is at {tip[:12] or '(absent)'} -- the recorded "
                             f"validations describe the old branch's content")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    old = obj.get("fork_branch")
    obj["fork_branch"] = branch
    obj["fork_branch_ruling"] = {"branch": branch, "previous": old,
                                 "by": by, "at": now_iso()}
    if reason:
        obj["fork_branch_ruling"]["reason"] = reason
    save_record(name, obj, f"{name}: port branch {old or PORT_BRANCH} -> {branch}, "
                           f"ruled by {by}")
    _reprotect(name)
    return obj


def set_delivery(name, mode, by, tag_format=None, reason=None, clear=False):
    """Record a person's ruling on how this port is DELIVERED when it is not an
    upstream pull request. `fork-release` makes the project a release line:
    upstream will never take it (NVIDIA-owned Warp and cuCIM are the origin
    cases), so the deliverable is the fork's port branch, signed off on an in-fork
    review PR into the pristine release branch and then tagged and frozen.

    It changes what a person's approval MEANS, which is why it is a ruling and
    why a recorded review PR refuses: that PR was opened as an upstream
    submission, and approving it under the new mode would tag a release instead.
    pr_ready still gates the review PR exactly as before (every required gate,
    licence, a clean fork); `upstream.py --publish` skips the line and
    `upstream.py --finish-release` finishes it. Not `set-no-upstream`, which
    refuses a review PR and finishes without anyone's approval.

    `tag_format` names the tag (default DEFAULT_RELEASE_TAG_FORMAT) from the
    fields in _TAG_FIELDS; it is validated here, against fork_branch when one is
    recorded, so a format that cannot produce a tag is refused now and not at
    finish time. --clear withdraws the ruling, but never after delivery: a pushed
    tag is a fact, not a setting."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    if clear:
        if not obj.get("delivery"):
            raise ValueError(f"{name}: no delivery ruling recorded")
        if obj.get("release"):
            raise ValueError(f"{name}: the line was delivered as "
                             f"{obj['release'].get('tag')} -- that tag is public; "
                             f"the ruling stays")
        if obj.get("review_pr"):
            raise ValueError(f"{name}: a review PR is recorded under the release "
                             f"contract ({obj['review_pr']}); close it and "
                             f"`set-review-pr {name} --clear` first")
        ok, why = record_writable_here(name)
        if not ok:
            raise ValueError(why)
        obj.pop("delivery", None)
        obj["schema_version"] = SCHEMA_VERSION
        save_record(name, obj, f"{name}: delivery ruling cleared by {by}")
        return obj
    if mode not in DELIVERY_MODES:
        raise ValueError(f"{name}: unknown delivery mode {mode!r}; known: "
                         f"{', '.join(DELIVERY_MODES)}")
    if obj.get("pr_state") or obj.get("pr_url"):
        raise ValueError(f"{name}: an upstream PR is recorded "
                         f"(pr_state={obj.get('pr_state')!r}) -- that PR already says "
                         f"where this port went")
    if obj.get("maintained") or obj.get("no_upstream"):
        raise ValueError(f"{name}: a maintained or no-upstream ruling already settles "
                         f"how this port is delivered")
    if obj.get("review_pr") and not release_line(obj):
        raise ValueError(f"{name}: a review PR was opened as an upstream submission "
                         f"({obj['review_pr']}); approving it under this ruling would "
                         f"tag a release instead -- close it and `set-review-pr "
                         f"{name} --clear` first")
    rec = {"mode": mode, "by": by, "at": now_iso()}
    if tag_format:
        rec["tag_format"] = tag_format
    fmt = tag_format or DEFAULT_RELEASE_TAG_FORMAT
    missing = {"version", "rev"} - tag_format_fields(fmt)   # raises on a bad format
    if missing:
        # Patch syncs are numbered by release_sync_tag: a new upstream version
        # resets the revision to 0, and a sync without one bumps the revision.
        # Each field alone repeats a tag (no {rev}: two syncs of one version;
        # no {version}: rev 0 of every version), and a repeated tag is refused
        # at push time, leaving that sync untagged.
        raise ValueError(f"tag format {fmt!r} lacks {', '.join('{' + f + '}' for f in sorted(missing))}: "
                         f"release tags must name both the upstream version and "
                         f"the revision, because patch syncs reset the revision "
                         f"on a new upstream version and bump it otherwise, so "
                         f"either field alone repeats an earlier tag")
    if obj.get("fork_branch"):
        release_tag({**obj, "delivery": rec})          # raises with the reason
    if reason:
        rec["reason"] = reason
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["delivery"] = rec
    obj["schema_version"] = RELEASE_SCHEMA_VERSION
    save_record(name, obj, f"{name}: delivery ruled {mode} by {by} (tag format "
                           f"{fmt})")
    _reprotect(name)
    return obj


def _reprotect(name):
    """Re-render a local fork clone's pre-push hook after a ruling changes what it
    guards (the port branch's name, or a release line's mirror and tags). A clone
    elsewhere picks the change up the next time orient runs protect-fork."""
    level, msg = protect_fork(name)
    if level == "warn":
        print(msg, file=sys.stderr)


def set_release_delivered(name, tag, sha, review_pr):
    """Record that a release line was signed off and tagged. Called by
    `upstream.py --finish-release --apply` AFTER the tag is on the fork, so the
    record never claims a tag that does not exist; it authorises nothing and
    re-checks that the approval snapshot covers exactly `sha`.

    `published_sha` becomes the tagged commit: from here the port branch is a
    public fixed point and later upstream patch releases arrive as sync rounds,
    which stage from, and fast-forward away from, exactly this field. The review
    PR and its approval stay recorded -- they are the sign-off -- and the
    listings that look for unpublished review PRs skip a delivered line."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not release_line(obj):
        raise ValueError(f"{name}: not a release line (set-delivery fork-release)")
    cur = obj.get("release")
    if cur:
        if cur.get("tag") == tag and same_commit(cur.get("sha"), sha):
            return obj
        raise ValueError(f"{name}: already delivered as {cur.get('tag')} at "
                         f"{(cur.get('sha') or '?')[:12]}")
    if obj.get("fix"):
        raise ValueError(f"{name}: a round is staged on {obj['fix'].get('branch')!r} "
                         f"-- a first release has none")
    if not same_commit(obj.get("head_sha"), sha):
        raise ValueError(f"{name}: {sha[:12]} is not head_sha "
                         f"{(obj.get('head_sha') or '?')[:12]}")
    a = obj.get("pr_approval") or {}
    if not a.get("approved_by") or not same_commit(a.get("head_sha"), sha):
        raise ValueError(f"{name}: no approval snapshot covers {sha[:12]} -- "
                         f"`record-pr-approval {name}` first")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    ver = branch_release_version(obj)
    obj["release"] = {"tag": tag, "sha": sha, "review_pr": review_pr,
                      "approved_by": a["approved_by"], "at": now_iso()}
    if ver:
        obj["release"].update(version=ver[0], rev=ver[1])
    obj["published_sha"] = sha
    save_record(name, obj, f"{name}: release {tag} delivered at {sha[:12]} "
                           f"(approved by {a['approved_by']} on {review_pr}); "
                           f"{obj.get('fork_branch') or PORT_BRANCH} is now frozen")
    return obj


def set_release_review_closed(name):
    """Record that the delivered release's review PR was closed unmerged, the last
    step of --finish-release. Until this is recorded, the finishing sweep keeps the
    line in view so an interrupted run is completed rather than forgotten."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    rel = obj.get("release") or {}
    if not rel or rel.get("review_closed_at"):
        return obj
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["release"] = {**rel, "review_closed_at": now_iso()}
    save_record(name, obj, f"{name}: review PR for {rel.get('tag')} closed unmerged")
    return obj


# A delivered release line is not re-released for a new ROCm minor (ruled by Jeff
# Daily, 2026-12-04): its released commit is validated again on that ROCm, and on
# a pass the person approves that ROCm's release files, which upstream.py
# --release-assets then attaches to the existing release. Only a source change
# makes a new release. Both records live under release["rocm_builds"][<X.Y>],
# keyed by the ROCm minor so a pass on one ROCm never stands for another.

ROCM_MINOR_RE = re.compile(r"\d+\.\d+")
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _released(name):
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    rel = obj.get("release") or {}
    if not release_line(obj) or not rel.get("tag"):
        raise ValueError(f"{name}: not a delivered release line -- a ROCm build is "
                         f"recorded against a released commit")
    return obj, rel


def _rocm_minor(rocm):
    if not ROCM_MINOR_RE.fullmatch(rocm or ""):
        raise ValueError(f"ROCm version {rocm!r} must be a minor release like 10.3")
    return rocm


def record_rocm_validation(name, platform, rocm, sha, evidence):
    """Record that the released commit passed validation on `platform` under ROCm
    `rocm`. Evidence like any validation: the exact commit, and where the
    commands and counts are written down."""
    obj, rel = _released(name)
    _rocm_minor(rocm)
    bad = platform_problem(platform)
    if bad:
        raise ValueError(bad)
    if not same_commit(sha, rel.get("sha")):
        raise ValueError(f"{name}: {sha[:12]} is not the released commit "
                         f"{(rel.get('sha') or '?')[:12]} of {rel['tag']} -- a "
                         f"changed commit is a fix round, not a ROCm build")
    if not evidence:
        raise ValueError(f"{name}: --evidence is required (the notes section with "
                         f"the commands and counts)")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    builds = rel.setdefault("rocm_builds", {})
    b = builds.setdefault(rocm, {})
    b.setdefault("validations", {})[platform] = {
        "sha": rel["sha"], "at": now_iso(), "evidence": evidence}
    obj["release"] = rel
    save_record(name, obj, f"{name}: {rel['tag']} validated on {platform} under "
                           f"ROCm {rocm}")
    return obj


def rocm_build_gaps(obj, rocm):
    """Required gates not yet met by validations of the released commit under
    ROCm `rocm`. A gate the project has a maintainer-approved waiver for counts
    as met, as it does for the release itself."""
    rel = obj.get("release") or {}
    vals = ((rel.get("rocm_builds") or {}).get(rocm) or {}).get("validations") or {}
    met = set()
    for platform, v in vals.items():
        if same_commit(v.get("sha"), rel.get("sha")):
            met |= gates_for(platform)
    for g, w in (obj.get("waivers") or {}).items():
        if w.get("approved_by") and g in WAIVABLE_GATES:
            met.add(g)
    return sorted(set(REQUIRED_GATES) - met)


def approved_rocm_assets(obj):
    """{file name: sha256} from every approved ROCm build of the release."""
    out = {}
    for b in ((obj.get("release") or {}).get("rocm_builds") or {}).values():
        if b.get("approved_by"):
            out.update(b.get("assets") or {})
    return out


def approve_rocm_assets(name, rocm, assets, by):
    """A person's approval of the release files built from the released commit for
    ROCm `rocm`: exact file names and sha256s, as the review PR body names the
    first release's files. Refused until every required gate has a validation of
    the released commit under that ROCm."""
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's "
                         f"approval")
    obj, rel = _released(name)
    _rocm_minor(rocm)
    if not assets:
        raise ValueError(f"{name}: no assets given")
    for fname, sha in assets.items():
        if not fname or "/" in fname or "\\" in fname:
            raise ValueError(f"{name}: {fname!r} is not a file name")
        if not SHA256_RE.fullmatch(sha or ""):
            raise ValueError(f"{name}: {fname}: {sha!r} is not a sha256")
    gaps = rocm_build_gaps(obj, rocm)
    if gaps:
        raise ValueError(f"{name}: {rel['tag']} has no validation under ROCm {rocm} "
                         f"for {', '.join(gaps)} -- record-rocm-validation first")
    have = approved_rocm_assets(obj)
    clash = [f for f, s in assets.items() if f in have and have[f] != s]
    if clash:
        raise ValueError(f"{name}: already approved with a different sha256: "
                         f"{', '.join(clash)}")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    b = rel.setdefault("rocm_builds", {}).setdefault(rocm, {})
    b["assets"] = {**(b.get("assets") or {}), **assets}
    b.update(approved_by=by, approved_at=now_iso())
    try:
        sys.path.insert(0, str(TOOLS_ROOT / "utils"))
        import identity
        identity.stamp(b)
    except Exception:                           # noqa: BLE001 - provenance only
        pass
    obj["release"] = rel
    save_record(name, obj, f"{name}: ROCm {rocm} files for {rel['tag']} approved "
                           f"by {by}: {', '.join(sorted(assets))}")
    return obj


def release_sync_tag(name, obj, upstream_sha):
    """(tag, version, rev) for an approved sync round on a delivered release line.

    The version is upstream's newest version tag (`v1.14.1`, `1.14.1`) whose commit
    the round absorbed, so a patch release becomes `v1.14.1-amd0` under the
    default format; a sync that brings no new upstream version bumps the revision
    instead (`v1.14.0-amd1`). Read from upstream's tags in the scratch repo, so it
    holds on any host; falls back to the line's current version when upstream tags
    nothing in reach."""
    rel = obj.get("release") or {}
    cur = branch_release_version(obj)
    prev_version = rel.get("version") or (cur[0] if cur else None)
    prev_rev = rel.get("rev") if rel.get("rev") is not None else (cur[1] if cur else 0)
    repo = _mirror_repo(name, obj)

    def git(*a, timeout=3600):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)

    src, _label = upstream_source(obj)
    git("fetch", "-q", "upstream", f"+{src}:refs/mirror/upstream",
        "+refs/tags/*:refs/uptags/*")
    best = None
    rows = git("for-each-ref", "refs/uptags",
               "--format=%(refname:strip=2) %(objectname) %(*objectname)").stdout
    for line in rows.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        m = re.fullmatch(r"v?(\d+(?:\.\d+)*)", parts[0])
        if not m:
            continue
        commit = parts[2] if len(parts) > 2 else parts[1]
        if git("merge-base", "--is-ancestor", commit, upstream_sha).returncode:
            continue
        key = tuple(int(x) for x in m.group(1).split("."))
        if best is None or key > best[0]:
            best = (key, m.group(1))
    version = best[1] if best else prev_version
    rev = (int(prev_rev) + 1) if version == prev_version else 0
    return (release_tag(obj, version=version, rev=rev), version, rev)


def set_release_tagged(name, tag, sha, review_pr, approved_by, version=None,
                       rev=None):
    """Record a release tag pushed for an approved sync round on a delivered line.
    The previous release moves into `release.history`; the new one is what the
    next patch release is numbered from. Called by `upstream.py --merge-fix` after
    the fast-forward and the tag push; it authorises nothing."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    rel = obj.get("release")
    if not release_delivered(obj):
        raise ValueError(f"{name}: not a delivered release line")
    if rel.get("tag") == tag and same_commit(rel.get("sha"), sha):
        return obj
    if not same_commit(obj.get("published_sha"), sha):
        raise ValueError(f"{name}: {sha[:12]} is not the published tip "
                         f"{(obj.get('published_sha') or '?')[:12]}")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    prior = {k: v for k, v in rel.items() if k != "history"}
    new = {"tag": tag, "sha": sha, "review_pr": review_pr,
           "approved_by": approved_by, "at": now_iso(),
           "review_closed_at": now_iso(),
           "history": (rel.get("history") or []) + [prior]}
    if version is not None:
        new.update(version=version, rev=rev)
    obj["release"] = new
    save_record(name, obj, f"{name}: release {tag} tagged at {sha[:12]} "
                           f"(sync round approved by {approved_by})")
    return obj


# Scratch clone for the fork writes a release line needs that copy existing commits
# (the upstream mirror, the port branch's first tip, the release tag). Gitignored,
# per project, reused across runs. A bare repo. What it may push is decided by the
# checks in mirror_branch and push_fork_tag; it carries the fork pre-push hook as
# well, because it has a `fork` remote like any other clone of the fork, and a
# push made from it by hand must meet the same freeze.
MIRROR_CACHE = REPO_ROOT / "agent_space" / "mirror-cache"


def _mirror_repo(name, obj):
    d = MIRROR_CACHE / name
    if not (d / "HEAD").exists():
        d.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["git", "init", "-q", "--bare", str(d)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise ValueError(f"{name}: cannot create {d}: {r.stderr.strip()}")
    for remote, url in (("upstream", obj.get("upstream_url")),
                        ("fork", obj.get("fork_url"))):
        if not url:
            continue
        if subprocess.run(["git", "-C", str(d), "remote", "set-url", remote, url],
                          capture_output=True).returncode:
            subprocess.run(["git", "-C", str(d), "remote", "add", remote, url],
                           capture_output=True)
    level, msg = protect_fork(name, repo=d)
    if level == "warn":
        print(f"moatlib: WARNING {msg}", file=sys.stderr)
    return d


def _push_named(repo, sha, ref, timeout=3600):
    """Push `sha` to `ref` on the cache's `fork` remote, announced to the pre-push
    hook by a one-shot token naming exactly that update (as `upstream.py
    --merge-fix` does for its own push). The caller has already proved the update
    is one this tool may make; the hook refuses anything else pushed from here."""
    token = write_publish_token(repo, [(sha, ref)])
    try:
        return subprocess.run(["git", "-C", str(repo), "push", "-q", "fork",
                               f"{sha}:{ref}"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    finally:
        # The hook deletes the token when it reads it; a push that never reached
        # the hook must not leave one behind for the next push to find.
        try:
            token.unlink()
        except OSError:
            pass


def _remote_ref(repo, remote, ref):
    """(readable, sha) of `ref` on `remote`; a tag answers with its COMMIT.

    The peeled `<ref>^{}` pattern is asked for explicitly: ls-remote given only
    the ref name returns an annotated tag's own object id, which never equals
    the commit it tags -- and every release tag is annotated, so the idempotence
    checks in push_fork_tag and release_fork_problems would call a tag that is
    exactly where it should be "already exists elsewhere"."""
    r = subprocess.run(["git", "-C", str(repo), "ls-remote", remote, ref,
                        f"{ref}^{{}}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if r.returncode:
        return (False, "")
    rows = {name: sha for sha, name in (line.split("\t", 1)
                                        for line in r.stdout.splitlines()
                                        if "\t" in line)}
    return (True, rows.get(f"{ref}^{{}}") or rows.get(ref) or "")


def mirror_branch(name, dry_run=False):
    """Create or fast-forward the fork's pristine copy of upstream's branch, and
    create the port branch from it if the fork lacks one. Returns a list of what
    was (or, dry, would be) done.

    `fork_default_branch` names both upstream's branch and the fork's mirror of
    it, and the mirror carries upstream's own SHAs and nothing else -- for a
    release line it is the review base, and anything else on it would show up in
    nobody's diff. So the only write allowed is a fast-forward to a commit
    upstream published: refused outright when the fork's branch is not an
    ancestor of upstream's (a person sorts out how it diverged), and pushed
    without force so git refuses a non-fast-forward too. The port branch is only
    ever CREATED here, as an exact copy of the mirror tip; an existing one is
    never moved. Neither write carries anything an agent authored, which is why
    this needs no person: it copies upstream's commits to our own fork."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not obj.get("fork_url"):
        raise ValueError(f"{name}: no fork recorded (set-fork-url, or wait for "
                         f"release-forks)")
    base = obj.get("fork_default_branch") or "main"
    port = obj.get("fork_branch") or PORT_BRANCH
    if port == base:
        raise ValueError(f"{name}: the port branch and the mirror are both "
                         f"{base!r}")
    repo = _mirror_repo(name, obj)

    def git(*a, timeout=120):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)

    src, label = upstream_source(obj)
    f = git("fetch", "-q", "upstream", f"+{src}:refs/mirror/upstream",
            timeout=3600)
    if f.returncode:
        raise ValueError(f"{name}: cannot fetch {label} from {obj['upstream_url']}: "
                         f"{(f.stderr or f.stdout).strip()[:160]}")
    up_tip = git("rev-parse", "refs/mirror/upstream^{commit}").stdout.strip()
    ok, fork_tip = _remote_ref(repo, "fork", f"refs/heads/{base}")
    if not ok:
        raise ValueError(f"{name}: cannot read {obj['fork_url']} -- an unreadable "
                         f"fork is not an empty one")
    would = "would " if dry_run else ""
    done = []
    if fork_tip == up_tip:
        done.append(f"{base}: in step with upstream at {up_tip[:12]}")
    else:
        if fork_tip:
            if git("cat-file", "-e", f"{fork_tip}^{{commit}}").returncode:
                git("fetch", "-q", "fork", f"+refs/heads/{base}:refs/mirror/fork",
                    timeout=3600)
            if git("merge-base", "--is-ancestor", fork_tip, up_tip).returncode:
                raise ValueError(
                    f"{name}: the fork's {base} ({fork_tip[:12]}) is not an "
                    f"ancestor of upstream's ({up_tip[:12]}) -- it carries commits "
                    f"upstream never published, or upstream rewrote the branch. "
                    f"Refusing; a person sorts out the divergence")
            what = f"fast-forward {fork_tip[:12]} -> {up_tip[:12]}"
        else:
            what = f"create at upstream's {up_tip[:12]}"
        if not dry_run:
            # On a release line the hook guards the mirror; this is upstream's own
            # commit and a fast-forward (checked above), so it is named to it.
            p = _push_named(repo, up_tip, f"refs/heads/{base}")
            if p.returncode:
                raise ValueError(f"{name}: could not {what} on the fork: "
                                 f"{(p.stderr or p.stdout).strip()[:160]}")
        done.append(f"{base}: {would}{what}")
    ok, port_tip = _remote_ref(repo, "fork", f"refs/heads/{port}")
    if not ok:
        raise ValueError(f"{name}: cannot read {obj['fork_url']}")
    if port_tip:
        done.append(f"{port}: exists at {port_tip[:12]}; left alone (only ever "
                    f"created here)")
    else:
        if not dry_run:
            # Creating a branch the fork does not have, as a copy of upstream's tip:
            # nothing upstream-visible moves, so the hook's freeze has no say.
            p = _push_named(repo, up_tip, f"refs/heads/{port}")
            if p.returncode:
                raise ValueError(f"{name}: could not create {port} on the fork: "
                                 f"{(p.stderr or p.stdout).strip()[:160]}")
        done.append(f"{port}: {would}create as an exact copy of {base} at "
                    f"{up_tip[:12]}")
    return done


def release_fork_problems(name, obj, tip, tag=None):
    """What the fork itself says against finishing a release at `tip`, read with
    git so it holds on a host with no clone: the port branch must still be at the
    approved commit, the review base must still be pristine (upstream's own
    commits and nothing else, or the reviewed diff was against something upstream
    never shipped), and the release tag must be free or already name `tip`."""
    base = obj.get("fork_default_branch") or "main"
    port = obj.get("fork_branch") or PORT_BRANCH
    try:
        repo = _mirror_repo(name, obj)
    except ValueError as e:
        return [str(e)]
    bad = []
    ok, port_tip = _remote_ref(repo, "fork", f"refs/heads/{port}")
    if not ok:
        return [f"cannot read {obj.get('fork_url')}"]
    if not same_commit(port_tip, tip):
        bad.append(f"the fork's {port} is at {port_tip[:12] or '(absent)'}, not the "
                   f"approved {tip[:12]}")
    ok, fork_base = _remote_ref(repo, "fork", f"refs/heads/{base}")

    def git(*a, timeout=3600):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)

    if not fork_base:
        bad.append(f"the fork has no {base} -- the review base is gone")
    elif git("fetch", "-q", "upstream",
             f"+{upstream_source(obj)[0]}:refs/mirror/upstream").returncode:
        bad.append(f"cannot fetch upstream's {upstream_source(obj)[1]} to check the "
                   f"mirror is pristine")
    else:
        if git("cat-file", "-e", f"{fork_base}^{{commit}}").returncode:
            git("fetch", "-q", "fork", f"+refs/heads/{base}:refs/mirror/fork")
        if git("merge-base", "--is-ancestor", fork_base,
               "refs/mirror/upstream").returncode:
            bad.append(f"the fork's {base} ({fork_base[:12]}) is not upstream's own "
                       f"history -- the review base carries commits upstream never "
                       f"published (was the review PR merged?)")
    if tag:
        ok, cur = _remote_ref(repo, "fork", f"refs/tags/{tag}")
        if cur and not same_commit(cur, tip):
            bad.append(f"tag {tag} already exists at {cur[:12]}")
    return bad


def push_fork_tag(name, sha, tag, message):
    """Push ANNOTATED tag `tag` at `sha` to the fork, carrying `message` (who
    approved, and where). Idempotent when the tag already names `sha`; refused
    when it names anything else, because a release tag that moved is worse than
    one that failed. Only the trusted paths (`upstream.py --finish-release` and
    `--merge-fix` on a delivered line) call this, after their checks."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    repo = _mirror_repo(name, obj)
    ok, cur = _remote_ref(repo, "fork", f"refs/tags/{tag}")
    if not ok:
        raise ValueError(f"{name}: cannot read tags on {obj.get('fork_url')}")
    if cur:
        if same_commit(cur, sha):
            return f"{tag} already at {sha[:12]}"
        raise ValueError(f"{name}: tag {tag} already exists at {cur[:12]}, not "
                         f"{sha[:12]}")

    def git(*a, timeout=120):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)

    if git("cat-file", "-e", f"{sha}^{{commit}}").returncode:
        port = obj.get("fork_branch") or PORT_BRANCH
        git("fetch", "-q", "fork", f"+refs/heads/{port}:refs/mirror/port",
            timeout=3600)
    if git("cat-file", "-e", f"{sha}^{{commit}}").returncode:
        raise ValueError(f"{name}: {sha[:12]} is not on the fork's port branch")
    t = git("tag", "-f", "-a", "-m", message, tag, sha)
    if t.returncode:
        raise ValueError(f"{name}: could not create the annotated tag {tag}: "
                         f"{(t.stderr or t.stdout).strip()[:160]}")
    p = git("push", "-q", "fork", f"refs/tags/{tag}:refs/tags/{tag}", timeout=600)
    if p.returncode:
        raise ValueError(f"{name}: could not push {tag}: "
                         f"{(p.stderr or p.stdout).strip()[:160]}")
    return f"pushed {tag} at {sha[:12]}"


def archive_pr(name):
    """Move a finished (merged or closed) upstream PR into pr_history, freeing the
    pr_* fields for a follow-up round.

    A merged PR used to be a terminal state: pr_ready refused on it even when the
    port branch carried new reviewed, revalidated commits (TurboFNO, 2026-08-24).
    The follow-up flow treats it as history instead -- this is the transition, run
    by `upstream.py --review --apply` when it opens a follow-up's review PR, and
    exposed as `archive-pr` for recovery. It records facts and grants nothing: the
    follow-up still faces every gate, the one-approval contract, and the same
    pre-authorized publish as a first PR.

    Refuses unless there is something to follow up with (head_sha past what the
    finished PR shipped), and refuses to guess that baseline: published_sha must
    be recorded first (the reconciler backfills it from the live PR). Bumping
    pr_round is what tells the merge driver the whole PR block changed rounds --
    see merge_status.py. Like fix_branch, a follow-up means the project is in
    flight again, so a trunk-resident folder is re-homed onto port/<name>
    first."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    st = obj.get("pr_state")
    if st not in ("merged", "closed"):
        raise ValueError(f"{name}: pr_state is {st!r} -- only a finished (merged or "
                         f"closed) PR is archived; an open PR moves through the fix "
                         f"flow, and no PR needs no archive")
    if obj.get("maintained"):
        raise ValueError(f"{name}: the fork is ruled maintained -- the finished PR "
                         f"is the standing reference upstream points at, no "
                         f"follow-up PR will be opened, and later work lands "
                         f"through sync rounds; there is nothing to archive")
    if obj.get("fix"):
        raise ValueError(f"{name}: a fix round is still recorded on "
                         f"{obj['fix'].get('branch')!r} -- a finished PR should "
                         f"carry none; a person sorts that record out first")
    if obj.get("pr_url") and not obj.get("pr_number"):
        # Records from before pr_number existed carry only the URL. The number is
        # IN the URL, so derive it rather than refusing: without this, the
        # follow-up review flow opened a review PR while skipping this archive
        # (cubvh, 2026-08-26).
        _, num = _pr_ref(obj["pr_url"])
        if num:
            obj["pr_number"] = int(num)
    if not obj.get("pr_url") or not obj.get("pr_number"):
        raise ValueError(f"{name}: the finished PR has no pr_url/pr_number recorded")
    shipped = obj.get("published_sha")
    if not shipped:
        raise ValueError(f"{name}: no published_sha records what the {st} PR "
                         f"shipped -- `utils/upstream.py --apply` backfills it from "
                         f"the live PR; the follow-up delta cannot be judged "
                         f"without it")
    if same_commit(obj.get("head_sha"), shipped):
        raise ValueError(f"{name}: head_sha equals what the {st} PR shipped "
                         f"({shipped[:12]}) -- there is nothing a follow-up would "
                         f"carry, so the finished PR stays current")
    if any(e.get("pr_number") == obj["pr_number"]
           for e in obj.get("pr_history") or []):
        raise ValueError(f"{name}: PR #{obj['pr_number']} is already in pr_history")
    # In flight again: same re-home rule as fix_branch, for the same reason.
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
        # Write on top of exactly what the new branch holds -- the trunk's copy --
        # and re-run the guards on it: this checkout's copy may have been older.
        obj, _where = project_record(name)
        st, shipped = obj.get("pr_state"), obj.get("published_sha")
        if st not in ("merged", "closed") or not shipped \
                or same_commit(obj.get("head_sha"), shipped):
            raise ValueError(f"{name}: the branch copy cut from the trunk does not "
                             f"show an archivable finished PR (pr_state={st!r}) -- "
                             f"resolve the record first")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    entry = {k: obj[k] for k in ("pr_url", "pr_number", "pr_state", "pr_opened_at",
                                 "pr_merged_at", "pr_closed_at", "pr_closed_note",
                                 "published_sha", "review_pr", "landed_via", "pr_split")
             if obj.get(k) is not None}
    if obj.get("fix_abandoned"):
        entry["fix_abandoned"] = obj["fix_abandoned"]
    entry["archived_at"] = now_iso()
    for k in ("pr_url", "pr_number", "pr_state", "pr_opened_at", "pr_merged_at",
              "pr_closed_at", "pr_closed_note", "published_sha", "review_pr",
              "pr_approval", "fix", "fix_merged_at", "fix_abandoned", "landed_via",
              "pr_split"):
        obj.pop(k, None)
    obj["pr_history"] = (obj.get("pr_history") or []) + [entry]
    obj["pr_round"] = (obj.get("pr_round") or 1) + 1
    save_record(name, obj,
                f"{name}: PR #{entry['pr_number']} ({entry['pr_state']}) archived "
                f"-- round {obj['pr_round']} open for a follow-up past {shipped[:12]}")
    return entry


def _fork_repo(name):
    return PROJECTS / name / "src"


# AGENTS.md states the commit-message rules; until this, nothing ran them. jargon.py
# scans the same range but only for in-house vocabulary, and pr_intent.py checks the
# PULL REQUEST title rather than the commit titles. So a body missing its disclosure or
# its Test Plan reached upstream unremarked -- Quest c1d7fff did, through three porter
# rounds, a full review and every gate.
COMMIT_TITLE_MAX = 72
# Disclosure wording is not standardised -- the fleet uses at least ten phrasings,
# from "Assistance from an AI coding agent was used" to "Authored with the assistance
# of Claude, an AI assistant by Anthropic". Match the naming rather than one sentence
# shape, so the gate does not fail commits that comply in different words.
_DISCLOSURE_TOKENS = ("ai coding agent", "ai agent", "ai assistant",
                      "claude", "anthropic")
_UNIT_SEP = chr(31)
_REC_SEP = chr(30)

# What makes a change ROCm-specific as far as a diff can show: its added lines
# name HIP, ROCm, an AMD library or an AMD GPU target. Word-bounded, so "ship" and
# "relationship" do not count, and CUDA-only identifiers never do.
_ROCM_SPECIFIC = re.compile(
    r"\b(?:hip(?:cc|cub|ify|blas|fft|rand|solver|sparse|tensor)?|hip[A-Z_]\w*"
    r"|HIP\w*|__HIP\w*|rocm\w*|ROCm\w*|ROCM\w*|\w*_ROCM\w*|\w*_HIP\w*"
    r"|roc[A-Z]\w+|rocprim|rocthrust|MIOpen\w*|amdgcn\w*|AMD\w*|gfx\d\w*)\b")


def _rocm_specific_lines(repo, sha):
    """The lines a commit adds that name something ROCm-specific, or None when the
    diff cannot be read (the caller then cannot excuse a missing prefix)."""
    r = subprocess.run(["git", "show", "--format=", "--unified=0", "--no-color", sha],
                       cwd=str(repo), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return None
    return [ln[1:].strip() for ln in r.stdout.split("\n")
            if ln.startswith("+") and not ln.startswith("+++")
            and _ROCM_SPECIFIC.search(ln)]


def _published_tips(obj, repo):
    """The commits this project's pull requests have shown upstream, current and
    archived, that the local clone holds. A tip the clone lacks is left out, so the
    commits behind it are judged rather than silently passed."""
    shas = [obj.get("published_sha")]
    shas += [e.get("published_sha") for e in obj.get("pr_history") or []]
    tips = []
    for sha in shas:
        if not sha or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha) or sha in tips:
            continue
        r = subprocess.run(["git", "cat-file", "-e", sha + "^{commit}"],
                           cwd=str(repo), capture_output=True)
        if r.returncode == 0:
            tips.append(sha)
    return tips


def _is_lint_commit(repo, sha, title, body):
    """A formatting-only commit in the maintainer's own form: the whole message is
    `lint`, and the diff against its parent is whitespace or blank lines only.

    Such a commit carries no disclosure or Test Plan by the maintainer's rule, and the
    diff check keeps the exemption from covering any change a compiler could see."""
    if title.strip() != "lint" or body.strip():
        return False
    r = subprocess.run(["git", "diff", "--quiet", "-w", "--ignore-blank-lines",
                        sha + "~1", sha], cwd=str(repo), capture_output=True)
    return r.returncode == 0


def commit_message_problems(name, obj=None):
    """What the fork branch's commits get wrong, one string per offence.

    Judged over the WHOLE branch rather than the newest commit, because publication
    sends the branch as it stands: `upstream.py --publish` opens the pull request with
    `--head <fork>:<branch>`, and squashing first is supported but not enforced. Merges
    are skipped, since a trunk merge carries upstream's message rather than ours.

    Commits a pull request has already shown upstream are skipped: they are frozen,
    since rewording one means rewriting a branch a maintainer is reading, so an offence
    there can never be fixed and would only block every later push of the record. What
    is judged is everything past the published tips -- the whole branch before the first
    publication, a fix or sync round's own commits after it.

    Returns None when this host holds no clone of the fork -- the check did not run,
    which is not the same as passing, the same distinction audit-clean draws.
    """
    obj = obj or load_status(name)
    repo = _fork_repo(name)
    if not repo.is_dir():
        return None
    base = obj.get("fork_default_branch") or "main"
    branch = upstream_visible_branch(obj)
    fmt = "%H" + _UNIT_SEP + "%s" + _UNIT_SEP + "%b" + _REC_SEP
    skip = ["^" + sha for sha in _published_tips(obj, repo)]
    out = None
    for cand in (f"origin/{base}..{branch}", f"{base}..{branch}"):
        r = subprocess.run(["git", "log", "--no-merges", "--format=" + fmt, cand] + skip,
                           cwd=str(repo), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode == 0:
            out = r.stdout
            break
    if out is None:
        return [f"{name}: cannot resolve {base}..{branch} in the local clone"]

    records = [r for r in (x.strip(chr(10)) for x in out.split(_REC_SEP)) if r]
    titles = [r.split(_UNIT_SEP)[1] for r in records if len(r.split(_UNIT_SEP)) > 1]
    # Ours carry the prefix or, for a change to shared code that is not
    # ROCm-specific, at least the AI disclosure every commit of ours has.
    ours = [r for r in records if len(r.split(_UNIT_SEP)) > 1
            and (r.split(_UNIT_SEP)[1].startswith("[ROCm]")
                 or any(t in r.lower() for t in _DISCLOSURE_TOKENS)
                 or r.split(_UNIT_SEP)[1].strip() == "lint")]
    # The fork default is meant to be an unmodified upstream mirror. When it falls behind,
    # base..moat-port stops describing our work and fills up with upstream's own commits,
    # which of course do not follow our rules. Reporting each of those as an offence buries
    # the real finding, which is that the mirror needs fast-forwarding before anyone reads
    # a diff against it.
    if titles and len(ours) * 2 < len(titles):
        return [f"{name}: {len(titles) - len(ours)} of {len(titles)} commits in "
                f"{base}..{branch} are not ours -- the fork default branch is behind "
                f"upstream; fast-forward it before judging commit messages or diffs"]

    problems = []
    for rec in records:
        rec = rec.strip("\n")
        if not rec:
            continue
        parts = rec.split(_UNIT_SEP)
        if len(parts) < 2:
            continue
        sha, title = parts[0][:7], parts[1]
        body = parts[2] if len(parts) > 2 else ""
        if _is_lint_commit(repo, parts[0], title, body):
            continue
        if not title.startswith("[ROCm]"):
            # The prefix marks a ROCm-specific commit. A fix to shared code that
            # CUDA builds compile too (a missing include, a glibc-only typedef)
            # must not claim it, so it is required only where the diff itself
            # shows the change is ROCm-specific. Whether a prefixed commit
            # deserves the prefix is the reviewer's call; a diff cannot show it.
            hits = _rocm_specific_lines(repo, parts[0])
            if hits is None:
                problems.append(f"{name} {sha}: title does not start with [ROCm] and "
                                f"the diff could not be read -- {title[:50]}")
            elif hits:
                problems.append(f"{name} {sha}: title does not start with [ROCm] but "
                                f"the change is ROCm-specific ({len(hits)} added "
                                f"line(s), first: {hits[0][:60]}) -- {title[:50]}")
        if len(title) > COMMIT_TITLE_MAX:
            problems.append(f"{name} {sha}: title is {len(title)} chars, over {COMMIT_TITLE_MAX}")
        low = body.lower()
        if not any(t in low for t in _DISCLOSURE_TOKENS):
            problems.append(f"{name} {sha}: body does not disclose AI-agent assistance")
        if "test plan" not in low:
            # A Test Plan is a claim about running something, so it is only meaningful
            # where the commit could change what runs. Reuse the regression guard's own
            # classifier rather than inventing a second idea of "does not affect the
            # build": a delta it calls inert cannot alter any target's compiled output.
            verdict = _classify_safe(repo, parts[0] + "~1", parts[0])
            if verdict is None or not getattr(verdict, "inert", False):
                problems.append(f"{name} {sha}: body has no Test Plan")
        elif "```" not in body:
            problems.append(f"{name} {sha}: Test Plan has no fenced command block")
        if "co-authored-by" in low:
            problems.append(f"{name} {sha}: carries a Co-Authored-By trailer")
    return problems


# ---- fix rounds on an open upstream PR -------------------------------------
#
# Once an upstream PR is open, its head branch is upstream-visible: any push to it
# lands in front of the maintainer immediately, before review, revalidation, or a
# person's approval. So a maintainer-requested fix is staged on `moat-fix-<pr#>`,
# cut from the published tip, and the pipeline (porter -> reviewer -> validators)
# runs against that staging tip. head_sha follows the staging tip -- it keeps
# meaning "fork port tip under evaluation", so revalidate/pr-gate derivation is
# unchanged -- while `published_sha` records what the open PR shows. The one thing
# that may move the PR branch is `upstream.py --merge-fix --apply`, after a person
# approves the delta on a fork review PR (see set_fix_merged).

def record_writable_here(name):
    """Can this checkout write this project's record at all? (ok, why).

    save_record's own precedence, asked in advance. A trunk-resident record with no
    `port/<name>` branch is writable only from a checkout of the protected trunk, so
    every fix-round command would raise -- and the merge path would raise AFTER it
    had already moved the upstream PR. Asking first turns that into a refusal with a
    remedy."""
    obj, where = project_record(name)
    if obj is None:
        return (False, f"{name}: no record on any ref")
    if status_path(name).exists() and writable_here(name, where):
        return (True, "in this working tree")
    branch = port_branch_of(name)
    if branch:
        return (True, f"on {branch}")
    return (False,
            f"{name}: its record is on the trunk and this checkout is on "
            f"{current_branch()}, which may not write it. Work in flight belongs on "
            f"`port/{name}`: `{PY} utils/moatlib.py fix-branch {name}` re-homes "
            f"the folder there before its first write")


def ensure_port_branch(name):
    """Put a trunk-resident project's folder back on `port/<name>`. (moved, message).

    A maintainer asking for a code change makes a finished project unfinished again,
    and belongs_on_branch says its folder has to go back -- but that predicate only
    flips once head_sha moves, which cannot happen until a fix round is recorded,
    which cannot be written while the record sits on the protected trunk. Something
    has to break the circle, and the fix round is the event that means "in flight
    again", so it breaks it: cut the claim from the trunk, where the folder already
    is, and every later write lands on the branch through save_record.

    Not a human decision -- the project was adopted long ago and this creates no
    fork, no PR and no upstream contact. Idempotent; a project that already has a
    branch is left exactly alone."""
    if port_branch_of(name):
        return (False, f"{name}: already on port/{name}")
    main_ref = _git("rev-parse", "--verify", "-q", "origin/main",
                    check=False).stdout.strip()
    if not main_ref:
        raise ValueError(f"{name}: cannot read origin/main to cut port/{name} from")
    if not _ref_read("origin/main", f"projects/{name}/status.json"):
        raise ValueError(f"{name}: its record is not on origin/main either -- there "
                         f"is nothing to re-home; find where it lives first")
    r = _git("push", "-q", "origin", f"{main_ref}:refs/heads/port/{name}", check=False)
    if r.returncode:
        raise ValueError(f"{name}: could not create port/{name}: "
                         f"{(r.stderr or r.stdout).strip()}")
    # Do not wait for a fetch to make the new branch visible: port_branch_of reads
    # remote-tracking refs, and save_record is about to ask.
    _git("update-ref", f"refs/remotes/origin/port/{name}", main_ref, check=False)
    _PORT_BRANCH_MAP.clear()
    # And drop what this process already read THROUGH the ref that did not exist:
    # a cached miss for origin/port/<name> makes project_record fall back to the
    # working-tree copy, and save_record then writes the fact to the wrong place --
    # a checkout-local edit instead of the branch this just created.
    forget_ref(f"origin/port/{name}")
    return (True, f"{name}: re-homed onto port/{name} (cut from origin/main at "
                  f"{main_ref[:12]}) -- work in flight lives on its own branch")


def _verified_published_sha(obj, name):
    """What the open PR actually shows right now, for a record written before
    published_sha existed.

    The backfilled value becomes the ancestry baseline the merge fast-forward is
    checked against AND the baseline --dry-run calls a maintainer push, so it is the
    last field in this flow that should be assumed. head_sha is the right guess --
    nothing was supposed to have moved the PR branch -- but the entire point of this
    flow is that "supposed to" is not evidence, so ask GitHub and only accept the
    guess when it agrees."""
    repo, num = _pr_ref(obj.get("pr_url"))
    if not repo:
        raise ValueError(f"{name}: no usable pr_url to verify the published tip against")
    live = _gh_json("pr", "view", num, "--repo", repo, "--json", "headRefOid")
    if not live or not live.get("headRefOid"):
        raise ValueError(
            f"{name}: cannot read {repo}#{num} to confirm what the open PR shows, and "
            f"the published tip is the baseline every later check rests on -- retry "
            f"when GitHub is reachable rather than recording a guess")
    head = live["headRefOid"]
    if not same_commit(head, obj.get("head_sha")):
        raise ValueError(
            f"{name}: the open PR is at {head[:12]} but the record says head_sha "
            f"{(obj.get('head_sha') or '?')[:12]}. The published tip cannot be "
            f"inferred from a record that disagrees with the PR -- this is the "
            f"HEAD-MOVED case (`upstream.py --dry-run`): read what landed and let a "
            f"person rule on it before staging a fix round")
    return head


def accept_pr_head(name, by, note=None):
    """Record a person's ruling that a push to the open PR's branch made outside
    this flow is accepted: `published_sha` becomes what the PR shows now.

    The HEAD-MOVED case (`upstream.py --dry-run`): a maintainer edited our branch,
    usually by merging their default branch into it. The sweep reports it and
    nothing absorbs it, and until now nothing could: fix_branch bases a round on
    `published_sha`, and a round based on the old tip can never fast-forward a
    branch that has moved past it. A person reads what landed and rules; this
    records that, so the next fix round is cut from the tip the maintainer left.

    Verified live: the PR is open, its head differs from `published_sha`, and it
    descends from it (a rewritten branch is not an edit to accept; that one stays
    with a person). `head_sha` is left alone: validation was gathered at the old
    tip, and the round that follows advances it and revalidates."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    if obj.get("pr_state") != "open":
        raise ValueError(f"{name}: no open upstream PR, so no PR head to accept")
    if obj.get("fix"):
        raise ValueError(f"{name}: a round is in flight on "
                         f"{obj['fix'].get('branch')!r}; merge or abandon it first")
    old = obj.get("published_sha")
    if not old:
        raise ValueError(f"{name}: no published_sha recorded -- there is no "
                         f"baseline to say the head moved from")
    repo, num = _pr_ref(obj.get("pr_url"))
    live = _gh_json("pr", "view", num, "--repo", repo, "--json",
                    "headRefOid,state") if repo else None
    if not live or not live.get("headRefOid"):
        raise ValueError(f"{name}: cannot read the open PR from GitHub -- not "
                         f"verified, nothing written")
    if live.get("state") != "OPEN":
        raise ValueError(f"{name}: {repo}#{num} is {live.get('state')} on GitHub, "
                         f"not open")
    new = live["headRefOid"]
    if same_commit(new, old):
        raise ValueError(f"{name}: the PR head is the published tip "
                         f"{old[:12]}; nothing moved")
    # Both commits are on the fork's branch; the upstream repository only reaches
    # them through the pull request.
    fork = (obj.get("fork_url") or "").split("github.com/", 1)[-1].strip("/")
    fork = fork[:-4] if fork.endswith(".git") else fork
    cmp = _gh_json("api", f"repos/{fork or repo}/compare/{old}...{new}")
    if not cmp or cmp.get("status") != "ahead":
        raise ValueError(f"{name}: {new[:12]} does not descend from the published "
                         f"tip {old[:12]} -- the branch was rewritten, not added "
                         f"to; a person sorts that out by hand")
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
        obj, _where = project_record(name)
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    obj["published_sha"] = new
    obj["pr_head_accepted"] = {"from": old, "to": new, "by": by, "at": now_iso()}
    if note:
        obj["pr_head_accepted"]["note"] = note
    save_record(name, obj, f"{name}: PR head {new[:12]} accepted by {by} "
                           f"(was {old[:12]})")
    return obj


def accept_squash(name, sha, by, note=None):
    """Record a person's ruling that upstream squash-merged the finished PR: the
    squash commit `sha` on upstream's base branch becomes `published_sha`, the
    baseline a follow-up round is judged against.

    A follow-up review PR needs the fork's mirror to contain what the finished PR
    shipped. After a squash merge upstream holds a commit of its own, not ours, so
    no fast-forward of the mirror can ever contain the old `published_sha` and the
    follow-up is refused forever (Pointcept #604, stdgpu #484). The squash commit is
    the honest baseline only when it shipped exactly what we published, so this
    verifies, live, that the recorded PR merged, that `sha` is on upstream's base
    branch, and that its tree is identical to the published tip's. Anything else
    (upstream edited the change while squashing) stays with a person by hand."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not by:
        raise ValueError(f"{name}: --by is required -- this records a person's ruling")
    if obj.get("pr_state") != "merged":
        raise ValueError(f"{name}: the recorded PR is {obj.get('pr_state')!r}, not "
                         f"merged; a squash baseline only follows a merged PR")
    old = obj.get("published_sha")
    if not old:
        raise ValueError(f"{name}: no published_sha recorded -- nothing to compare "
                         f"the squash commit with")
    if same_commit(sha, old):
        raise ValueError(f"{name}: {sha[:12]} is already the published tip")
    repo, num = _pr_ref(obj.get("pr_url"))
    live = _gh_json("pr", "view", num, "--repo", repo, "--json",
                    "state,baseRefName") if repo else None
    if not live or live.get("state") != "MERGED":
        raise ValueError(f"{name}: cannot confirm {repo}#{num} is merged on GitHub "
                         f"-- not verified, nothing written")
    base = live.get("baseRefName") or obj.get("fork_default_branch") or "main"
    on_base = _gh_json("api", f"repos/{repo}/compare/{sha}...{base}")
    if not on_base or on_base.get("status") not in ("ahead", "identical"):
        raise ValueError(f"{name}: {sha[:12]} is not on {repo}'s {base}")
    fork = (obj.get("fork_url") or "").split("github.com/", 1)[-1].strip("/")
    fork = fork[:-4] if fork.endswith(".git") else fork
    new_c = _gh_json("api", f"repos/{repo}/commits/{sha}")
    old_c = _gh_json("api", f"repos/{fork or repo}/commits/{old}")
    new_tree = ((new_c or {}).get("commit") or {}).get("tree", {}).get("sha")
    old_tree = ((old_c or {}).get("commit") or {}).get("tree", {}).get("sha")
    if not new_tree or not old_tree:
        raise ValueError(f"{name}: cannot read both trees from GitHub -- not "
                         f"verified, nothing written")
    if new_tree != old_tree:
        raise ValueError(f"{name}: {sha[:12]}'s tree {new_tree[:12]} differs from "
                         f"the published tip's {old_tree[:12]} -- upstream changed "
                         f"the work while squashing; a person sorts that out by hand")
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
        obj, _where = project_record(name)
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    full = (new_c or {}).get("sha") or sha
    obj["published_sha"] = full
    obj["pr_squash_accepted"] = {"from": old, "to": full, "tree": new_tree,
                                 "by": by, "at": now_iso()}
    if note:
        obj["pr_squash_accepted"]["note"] = note
    save_record(name, obj, f"{name}: squash commit {full[:12]} accepted by {by} as "
                           f"the published baseline (was {old[:12]}, same tree)")
    return obj


def fix_branch(name):
    """Establish (or report) the staging branch for a fix round.

    Record-only: the branch itself is the porter's git work; this names it so no
    porter invents a name, and pins the base so descent from the published tip can
    be checked at merge time. Idempotent for the recorded branch; refuses to open a
    second round while one is in flight. A record from before published_sha existed
    is backfilled from what the PR actually shows, confirmed against GitHub."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if obj.get("pr_state") != "open":
        raise ValueError(f"{name}: no open upstream PR -- fixes stage only while "
                         f"one is open; otherwise the port branch is still private "
                         f"and the porter pushes it directly")
    if not obj.get("pr_number"):
        raise ValueError(f"{name}: pr_state is open but no pr_number is recorded")
    branch = f"moat-fix-{obj['pr_number']}"
    fix = obj.get("fix")
    if fix:
        if fix.get("branch") != branch:
            raise ValueError(f"{name}: a fix round is already in flight on "
                             f"{fix.get('branch')!r} -- one staging branch at a "
                             f"time; merge or abandon it first")
        return fix
    # Before the first write, not after it fails: most open-PR records are on the
    # trunk, and every command in this flow writes the record.
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
        # Write on top of exactly what the new branch holds, which is the trunk's
        # copy -- this checkout's copy of somebody else's folder may be older.
        obj, _where = project_record(name)
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    if not obj.get("published_sha"):
        obj["published_sha"] = _verified_published_sha(obj, name)
    obj["fix"] = {"branch": branch, "base_sha": obj["published_sha"],
                  "review_pr": None, "opened_at": now_iso()}
    save_record(name, obj, f"{name}: fix round staged on {branch} "
                           f"(base {obj['published_sha'][:12]})")
    return obj["fix"]


def sync_branch(name):
    """Establish (or report) the staging branch for a SYNC round on a maintained
    fork: absorbing upstream's advance into the long-lived port branch.

    The counterpart of fix_branch, for a branch that outlived its PR. Upstream
    adopted the fork by reference (set_maintained), so the port branch is public
    API -- people clone it by name -- and it goes stale as upstream moves. A
    sync round stages `git merge <upstream tip>` on `moat-sync-<sha7>`, cut from
    the published tip; the porter resolves and builds there, head_sha follows
    the staging tip (flipping validated platforms to revalidate, exactly as a
    fix round does), the reviewer reviews the delta, and the trusted merge path
    (`upstream.py --merge-fix --apply`) fast-forwards the port branch once a
    person approves the round on a fork review PR -- which also tags the merged
    tip so followers have a fixed point. MERGE upstream in, never rebase onto
    it: a rebase rewrites the commits upstream's README tells people to clone.

    Record-only, like fix_branch: it names the branch and pins the base and the
    upstream tip being absorbed, so the round has one target that does not move
    under it. Idempotent for the recorded branch; refuses a second round while
    one is in flight."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not (obj.get("maintained") or release_delivered(obj)):
        raise ValueError(f"{name}: not a maintained fork or a delivered release "
                         f"line -- sync rounds exist for a frozen public port "
                         f"branch (set-maintained, or upstream.py "
                         f"--finish-release); while an upstream PR is open, "
                         f"changes stage through fix-branch")
    # A sync round already in flight is reported as it stands. Its branch is named
    # after the upstream tip it was staged against, and deriving the name again
    # from TODAY's tip made this command an error ("a round is already in flight")
    # the moment upstream moved, which on an active project is always.
    fix = obj.get("fix")
    if fix and fix.get("kind") == "sync":
        return fix
    base_branch = upstream_source(obj)[1]
    tip = upstream_source_tip(obj)
    if not tip:
        raise ValueError(f"{name}: cannot read {base_branch} on "
                         f"{obj['upstream_url']} -- the round absorbs a named "
                         f"upstream tip, so it cannot start without one")
    branch = f"moat-sync-{tip[:7]}"
    if fix:
        raise ValueError(f"{name}: a round is already in flight on "
                         f"{fix.get('branch')!r} -- one staging branch at a "
                         f"time; merge or abandon it first")
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
        obj, _where = project_record(name)
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    if not obj.get("published_sha"):
        raise ValueError(f"{name}: no published_sha records the port branch's "
                         f"public tip -- `utils/upstream.py --apply` backfills "
                         f"it from the finished PR first")
    obj["fix"] = {"branch": branch, "base_sha": obj["published_sha"],
                  "review_pr": None, "opened_at": now_iso(),
                  "kind": "sync", "upstream_sha": tip}
    save_record(name, obj,
                f"{name}: sync round staged on {branch} -- absorb upstream "
                f"{base_branch} at {tip[:12]} into the maintained port branch "
                f"(base {obj['published_sha'][:12]})")
    return obj["fix"]


def fix_review_binding_problems(obj, pr):
    """Why this pull request is not the review of this project's staged round.

    The fix-round counterpart of review_pr_binding_problems. An approval on the
    recorded PR is what moves an open upstream PR, so the PR has to be the one that
    shows the staged delta: on this project's own fork, from the staging branch,
    into the port branch. Without this any approved pull request anywhere --
    another project's, or one opened from a scratch branch -- could be recorded
    as the round's review and its approval spent on a delta nobody was shown.
    `pr` needs `slug` (or `url`), `headRefName` and `baseRefName`."""
    probs = []
    fix = obj.get("fix") or {}
    fork = (obj.get("fork_url") or "").split("github.com/", 1)[-1].strip("/")
    fork = fork.removesuffix(".git")
    slug = pr.get("slug") or _pr_ref(pr.get("url"))[0] or ""
    if not fork:
        probs.append("the record has no fork_url to check the fix review PR against")
    elif slug.lower() != fork.lower():
        probs.append(f"the fix review PR is on {slug or '?'}, not this project's "
                     f"fork {fork}")
    if not fix.get("branch"):
        probs.append("the record has no staged round to check the fix review PR "
                     "against")
    elif pr.get("headRefName") != fix["branch"]:
        probs.append(f"the fix review PR's head branch is "
                     f"{pr.get('headRefName') or '?'}, not the staging branch "
                     f"{fix['branch']}")
    want_base = obj.get("fork_branch") or PORT_BRANCH
    if pr.get("baseRefName") != want_base:
        probs.append(f"the fix review PR's base branch is "
                     f"{pr.get('baseRefName') or '?'}, not the port branch "
                     f"{want_base}")
    return probs


def set_fix_review_pr(name, url):
    """Record the fork review PR where a person approves the staged delta.

    Mirrors set_review_pr's refusal: recording one asserts the delta is finished,
    so every required gate must hold at the staging tip first. The URL must also be
    the round's own review (fix_review_binding_problems), read from GitHub: a URL
    nobody could read is refused, not trusted. Clearing is always allowed -- undoing
    a mistake must not require the gates to pass."""
    # project_record, not load_status: the freshest record rather than the nearest.
    # A port branch carries a copy of every folder the trunk had when it was cut, so
    # reading the working tree here would edit a stale copy and save_record would
    # then write it over the branch's real one.
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    if not obj.get("fix"):
        raise ValueError(f"{name}: no fix round in flight (moatlib.py fix-branch "
                         f"establishes one)")
    if url:
        ready, blocking, _ = fix_ready(name)
        if not ready:
            listed = ", ".join(f"{p}={s}" for p, s in blocking)
            raise ValueError(
                f"{name}: cannot record a fix review PR while blocked: {listed}. "
                f"The fix review PR is where a person approves the FINISHED delta; "
                f"`upstream.py --fix-review --apply --name {name}` opens and "
                f"records it once the gates pass.")
        if not _pr_ref(url)[0]:
            raise ValueError(f"{name}: {url!r} is not a GitHub pull request URL")
        pr = _gh_json("pr", "view", url, "--json",
                      "url,headRefName,baseRefName,state")
        if pr is None:
            raise ValueError(
                f"{name}: could not read {url}, so it cannot be shown to be this "
                f"round's review PR -- a URL nobody could check is not recorded")
        probs = fix_review_binding_problems(obj, {**pr, "url": pr.get("url") or url})
        if probs:
            raise ValueError(f"{name}: cannot record {url} as the fix review PR: "
                             + "; ".join(probs))
        url = pr.get("url") or url
    obj["fix"]["review_pr"] = url or None
    save_record(name, obj, f"{name}: fix review PR "
                           + (f"recorded -- {url}" if url else "cleared"))
    return obj


def set_fix_merged(name, new_published_sha):
    """The approved staging tip is now what the open PR shows.

    Called by the trusted merge path after the fast-forward push succeeds; the
    approval checks live there, not here. Clears the fix block -- the round is
    over, and the next one starts from the new published tip."""
    obj, _where = project_record(name)          # freshest, not nearest; see above
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    fix = obj.get("fix")
    if not fix:
        raise ValueError(f"{name}: no fix round in flight")
    new_published_sha = full_sha(new_published_sha, _fork_repo(name))
    # The merged tip is the staging tip, and head_sha follows the staging tip
    # through the round (the merge path checks exactly this before it pushes).
    # Any other sha here is a typo or a different commit, and published_sha is
    # the baseline every later ancestry check rests on.
    if not same_commit(new_published_sha, obj.get("head_sha")):
        raise ValueError(
            f"{name}: {str(new_published_sha)[:12]} is not the recorded head_sha "
            f"{str(obj.get('head_sha'))[:12]}, which is the staging tip the round "
            f"was validated and approved at. Record the commit the PR branch was "
            f"actually fast-forwarded to; if that is not head_sha, the record and "
            f"the PR disagree and a person sorts it out")
    obj["published_sha"] = new_published_sha
    obj["fix"] = None
    obj["fix_merged_at"] = now_iso()
    save_record(name, obj,
                f"{name}: fix round merged -- {fix.get('branch')} fast-forwarded "
                f"the PR branch to {new_published_sha[:12]}")
    return obj


def abandon_fix(name, by, reason):
    """A person's ruling that the staged round will never merge: upstream fixed the
    problem itself (lc0 #2454 landed the fix our moat-fix-2420 round carried), the
    maintainer withdrew the request, or the PR finished with the round still staged.

    Clears the fix block and returns head_sha to the round's base -- the tip the PR
    shows or shipped -- through the same platform pass as advance_head, so evidence
    gathered on the discarded staging tip stops counting, and a platform that had
    validated the base before the round reads validated there again (see
    _set_validated; a block keeps the last few commits it validated). The staging branch is left
    on the fork as evidence. The ruling is appended to fix_abandoned so the record
    still says what was staged and why it was dropped. Like a waiver: `by` is
    required and never defaulted."""
    if not by:
        raise ValueError(f"{name}: --by is required -- abandoning a round is a "
                         f"person's decision")
    if not reason:
        raise ValueError(f"{name}: --reason is required")
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    fix = obj.get("fix")
    if not fix:
        raise ValueError(f"{name}: no fix round in flight")
    ok, why = record_writable_here(name)
    if not ok:
        raise ValueError(why)
    tip, base = obj.get("head_sha"), fix["base_sha"]
    if not same_commit(tip, base):
        repo = _fork_repo(name)
        _move_head(obj, full_sha(base, repo), repo)
        # The base is the published tip: reviewed, approved by a person and
        # shipped. A review recorded at the discarded staging tip does not make it
        # unreviewed.
        if obj.get("reviewed_sha"):
            obj["reviewed_sha"] = obj["head_sha"]
    entry = {k: fix[k] for k in ("branch", "base_sha", "review_pr", "kind")
             if fix.get(k) is not None}
    entry.update({"tip_sha": tip, "by": by, "reason": reason, "at": now_iso()})
    obj["fix"] = None
    obj["fix_abandoned"] = (obj.get("fix_abandoned") or []) + [entry]
    save_record(name, obj,
                f"{name}: fix round {fix.get('branch')} abandoned by {by}; "
                f"head_sha back to {base[:12]}")
    return obj


def set_published_sha(name, sha):
    """Stamp what the upstream PR shows (open) or shipped (merged/closed), on a
    record from before the field existed.

    The caller (the upstream.py reconciler) has already verified `sha` against the
    live PR head; this only guards the record's own consistency. For an OPEN PR
    the value must agree with head_sha -- a record whose head disagrees with the
    PR is the HEAD-MOVED case and needs a person, not a stamp. For a finished PR
    the head may legitimately be AHEAD (follow-up commits landed after the merge),
    so the guard is ancestry instead, judged where a clone holds both commits: the
    shipped tip must be an ancestor of head_sha. Either way an existing different
    value is never silently replaced (only the trusted merge path advances one),
    and the stamp is idempotent on a match."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    st = obj.get("pr_state")
    if st not in ("open", "merged", "closed"):
        raise ValueError(f"{name}: pr_state is {st!r} -- published_sha describes a "
                         f"recorded upstream PR")
    if st == "open":
        if not same_commit(sha, obj.get("head_sha")):
            raise ValueError(f"{name}: {sha[:12]} does not match head_sha "
                             f"{(obj.get('head_sha') or '?')[:12]} -- a record that "
                             f"disagrees with the PR is a person's to sort out")
    elif not same_commit(sha, obj.get("head_sha")):
        repo = _fork_repo(name)
        if (repo / ".git").exists() and obj.get("head_sha"):
            have = all(subprocess.run(["git", "rev-parse", "--verify", "--quiet",
                                       f"{c}^{{commit}}"], cwd=str(repo),
                                      capture_output=True).returncode == 0
                       for c in (sha, obj["head_sha"]))
            if have and subprocess.run(["git", "merge-base", "--is-ancestor", sha,
                                        obj["head_sha"]], cwd=str(repo),
                                       capture_output=True).returncode != 0:
                raise ValueError(
                    f"{name}: the {st} PR's tip {sha[:12]} is not an ancestor of "
                    f"head_sha {obj['head_sha'][:12]} -- the branch was rewritten "
                    f"after the PR finished; a person sorts that out")
    cur = obj.get("published_sha")
    if cur and not same_commit(cur, sha):
        raise ValueError(f"{name}: published_sha is already {cur[:12]}; only the "
                         f"trusted merge path may advance it")
    if cur:
        return obj
    obj["published_sha"] = sha
    save_record(name, obj, f"{name}: published_sha backfilled -- the {st} PR "
                           f"{'shows' if st == 'open' else 'shipped'} {sha[:12]} "
                           f"(verified against the live PR head)")
    return obj


def pr_state_of(name, refresh=False):
    """(pr_state, where) resolved from wherever the record lives, or (None, why).

    The distinction the fork pre-push hook is built on: None means the state could
    not be READ, which is not the same answer as "no PR". `refresh` re-fetches the
    project's refs first, because the question is about a write another host made --
    a remote-tracking ref that predates the PR opening would answer "not open" about
    a PR that is open.

    A standing maintained ruling answers "maintained" regardless of how the PR
    ended, because the question every caller is asking is whether the port branch
    is upstream-visible -- and a branch upstream's README tells people to clone
    is, PR or no PR."""
    if refresh:
        # A fetch that failed leaves the refs as old as the last one that worked,
        # and an old ref answers "no PR" about a PR that has since opened -- so a
        # failed refresh is "cannot tell", never the stale answer. The project
        # branch not existing is not a failure: a finished project has none.
        port = _git("fetch", "--quiet", "origin",
                    f"+refs/heads/port/{name}:refs/remotes/origin/port/{name}",
                    check=False)
        trunk = _git("fetch", "--quiet", "origin",
                     "+refs/heads/main:refs/remotes/origin/main", check=False)
        _PORT_BRANCH_MAP.clear()
        gone = "couldn't find remote ref" in (port.stderr or "")
        if trunk.returncode != 0 or (port.returncode != 0 and not gone):
            why = (trunk.stderr if trunk.returncode else port.stderr or "").strip()
            return (None, f"could not refresh {name}'s record from origin "
                          f"({why.splitlines()[-1][:120] if why else 'fetch failed'})")
    obj, where = project_record(name)
    if obj is None:
        return (None, f"no record for {name} on any ref")
    if obj.get("maintained"):
        return ("maintained", where)
    if release_delivered(obj):
        return ("delivered", where)
    return (obj.get("pr_state") or "none", where)


# Installed into a fork clone's .git/hooks/pre-push by protect_fork. It asks moatlib
# for the state rather than reading a path, because the record usually is NOT a file
# in the MOAT working tree: an in-flight project's folder lives on its own branch,
# and `projects/<name>/status.json` is absent from every checkout standing anywhere
# else. Reading the path directly made the hook exit 0 on exactly the hosts and
# exactly the projects it exists to protect.
#
# The trusted merge path is let through by a one-shot token, not by its environment.
# The hook used to exit 0 on MOAT_PUBLISH=1, and an environment variable is ambient:
# every process started from a shell that had it set -- by a wrapper script, a debug
# session, a copied command line -- inherited the exemption for every branch and
# tag. The token is a file under the clone's git directory that names the exact
# commit and ref about to be pushed and expires; the hook reads it, deletes it, and
# lets through only that update. Nothing a stray environment holds can satisfy it.
FORK_HOOK_MARKER = "# moat-fork-hook"
PUBLISH_TOKEN = "moat-publish-token"
PUBLISH_TOKEN_TTL = 600
_FORK_HOOK = """#!/usr/bin/env bash
{marker} v6
# Refuses pushes to the port branch while it is upstream-visible or frozen: the
# head of an open upstream PR, a maintained branch upstream points its users at,
# or a delivered (tagged) release line. Only states known to leave the branch
# private let a push through, so a state added after this version refuses too
# (an older hook, v3 and before, does not -- re-run protect-fork to replace it).
# On a release line it also refuses pushes to the pristine mirror and any push
# that moves or deletes an existing tag: release tags are fixed points.
# Installed by `moatlib.py protect-fork {name}`; see AGENTS.md on fix rounds.
set -u

# The approved merge announces the exact update it is about to push in a one-shot
# file (moatlib.write_publish_token). Read it, delete it, and exempt only the
# updates it names: one push, one commit, one ref.
token=""
token_file=$(git rev-parse --git-path {token} 2>/dev/null)
if [ -n "$token_file" ] && [ -f "$token_file" ]; then
  expires=$(sed -n 's/^expires //p' "$token_file" | head -n 1)
  case "$expires" in
    ''|*[!0-9]*) ;;
    *) [ "$(date +%s)" -le "$expires" ] && token=$(cat "$token_file") ;;
  esac
  rm -f "$token_file"
fi
authorised() {{
  [ -n "$token" ] && printf '%s\\n' "$token" | grep -qxF "$1 $2"
}}

# Only the port branch (and, on a release line, its pristine mirror) is guarded,
# so the staging branch and any scratch branch push normally -- and the lookup
# below is paid for only on the one push that could reach a maintainer.
targets=0
mirror=0
while read -r _local lsha remote rsha; do
  authorised "$lsha" "$remote" && continue
  [ "$remote" = "refs/heads/{branch}" ] && targets=1
  {mirror_test}
done
if [ "$mirror" = 1 ]; then
  echo >&2 "moat: {mirror} is the pristine copy of upstream's branch for {name}; only"
  echo >&2 "moat: upstream's own commits go there, through:"
  echo >&2 "moat:   {py} utils/moatlib.py mirror-branch {name}"
  exit 1
fi
[ "$targets" = 1 ] || exit 0

# The interpreter that installed this hook: `python3` on PATH is not everywhere the
# Python MOAT runs under (on one host it is an unrelated virtual environment with
# none of the tooling's dependencies, and the lookup below then failed with a
# misleading message). If it has gone, probe; with nothing usable the lookup fails
# and the push is refused below, which is the safe direction.
py="{python}"
if ! "$py" -c 'import jsonschema, tomllib' >/dev/null 2>&1; then
  for py in python3 python; do
    "$py" -c 'import jsonschema, tomllib' >/dev/null 2>&1 && break
  done
fi

# stdout only, so nothing a warning or a git message writes to stderr can be read
# as the answer; the exit status is what says whether there IS an answer.
state=$("$py" "{moatlib}" pr-state "{name}" --refresh 2>/dev/null)
if [ $? -ne 0 ]; then
  # A guard that cannot tell must not be the reason an unreviewed commit reached a
  # maintainer. Refuse, and say what to run to find out why.
  echo >&2 "moat: cannot tell whether {name} has an open upstream PR, so this push"
  echo >&2 "moat: to {branch} is refused rather than guessed at. Check with:"
  echo >&2 "moat:   $py {moatlib} pr-state {name} --refresh"
  "$py" "{moatlib}" pr-state "{name}" --refresh 2>&1 >/dev/null | sed >&2 's/^/moat:   /'
  exit 1
fi
case "$state" in
  none|merged|closed)
    exit 0 ;;
  open)
    echo >&2 "moat: {branch} is the head of an OPEN upstream PR -- a push to it is"
    echo >&2 "moat: upstream-visible before anyone reviewed or approved it."
    echo >&2 "moat: Stage the fix instead: {py} utils/moatlib.py fix-branch {name}" ;;
  maintained)
    echo >&2 "moat: {branch} is a MAINTAINED branch -- upstream points its users at"
    echo >&2 "moat: it, so a push to it is public before anyone reviewed or approved it."
    echo >&2 "moat: Stage the change instead: {py} utils/moatlib.py sync-branch {name}" ;;
  delivered)
    echo >&2 "moat: {branch} is a DELIVERED release line -- approved, tagged and frozen."
    echo >&2 "moat: Stage the change instead: {py} utils/moatlib.py sync-branch {name}" ;;
  *)
    echo >&2 "moat: {name} is in state '$state', which this hook does not know;"
    echo >&2 "moat: refusing the push to {branch}. Re-run: {py} utils/moatlib.py protect-fork {name}" ;;
esac
echo >&2 "moat: (the approved merge runs through: utils/upstream.py --merge-fix)"
exit 1
"""


def write_publish_token(repo, updates):
    """Authorise exactly these pushes from `repo` through the fork pre-push hook:
    `updates` is [(full commit sha, full ref name)]. Returns the token's path so the
    caller can remove it if the push never reached the hook. Only the trusted merge
    path calls this, after its approval checks pass."""
    r = subprocess.run(["git", "rev-parse", "--git-path", PUBLISH_TOKEN],
                       cwd=str(repo), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"cannot find the git directory of {repo}")
    path = Path(r.stdout.strip())
    path = path if path.is_absolute() else Path(repo) / path
    for sha, ref in updates:
        if not re.fullmatch(r"[0-9a-f]{40}", sha or "") or not ref.startswith("refs/"):
            raise ValueError(f"a publish token names a full sha and a full ref, "
                             f"not {sha!r} -> {ref!r}")
    now = int(datetime.now(timezone.utc).timestamp())
    path.write_text(f"expires {now + PUBLISH_TOKEN_TTL}\n"
                    + "".join(f"{sha} {ref}\n" for sha, ref in updates),
                    newline="\n")
    return path


def protect_fork(name, repo=None):
    """Install the pre-push hook that keeps an open PR's branch -- or a maintained
    or delivered one -- from moving.

    Returns (level, message) where level is "ok", "skip" or "warn"; the CLI sends
    "warn" to stderr so an unprotected clone is not indistinguishable from a
    protected one in orient's output. Idempotent; refuses to clobber a hook that is
    not ours (say so, loudly, rather than silently replacing whatever someone
    installed) but does replace an older moat hook. A missing clone installs nothing
    and says so -- absence of a clone is absence of the risk.

    `repo` names another clone of the same fork to protect instead of the
    project's own (a cache repository that carries a `fork` remote; it may be
    bare, as the mirror cache is)."""
    repo = Path(repo) if repo else _fork_repo(name)
    if not (repo / ".git").exists() and not (repo / "HEAD").is_file():
        return ("skip", f"{name}: no fork clone at {repo} -- nothing to protect")
    # Ask git where the hook goes instead of assuming .git/hooks: a clone whose git
    # dir lives elsewhere (a .git file) or that sets core.hooksPath runs its hooks
    # from somewhere else, and a hook written where git never looks protects nothing.
    r = subprocess.run(["git", "rev-parse", "--git-path", "hooks/pre-push"],
                       cwd=str(repo), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not r.stdout.strip():
        return ("warn", f"{name}: could not ask git where {repo} keeps its hooks "
                        f"-- UNPROTECTED")
    hook = Path(r.stdout.strip())
    hook = (hook if hook.is_absolute() else repo / hook).resolve()
    obj, _where = project_record(name)
    if obj is None:
        return ("warn", f"{name}: a fork clone exists but no record does; cannot tell "
                        f"which branch to protect")
    # A release line's mirror is the review base and must carry upstream's SHAs
    # only, so its clones refuse pushes to it as well. Other forks keep their
    # mirror unguarded: people fast-forward those from a clone, and nothing
    # reviews a diff against them.
    mirror = (obj.get("fork_default_branch") or "main") if release_line(obj) else ""
    # A remote sha that is not all zeros means the tag already exists there, so
    # the push would move or delete it.
    test = (f'[ "$remote" = "refs/heads/{mirror}" ] && mirror=1\n'
            f'  case "$remote" in refs/tags/*) case "$rsha" in *[!0]*) '
            f'echo >&2 "moat: $remote already exists on the fork; release tags are '
            f'never moved or deleted"; exit 1 ;; esac ;; esac'
            if mirror else ":")
    text = _FORK_HOOK.format(marker=FORK_HOOK_MARKER, name=name,
                             token=PUBLISH_TOKEN, py=PY,
                             python=Path(sys.executable).as_posix(),
                             moatlib=(REPO_ROOT / "utils" / "moatlib.py").as_posix(),
                             branch=obj.get("fork_branch") or PORT_BRANCH,
                             mirror=mirror or "(none)", mirror_test=test)
    if hook.exists():
        current = hook.read_text()
        if current == text:
            return ("ok", f"{name}: fork pre-push hook installed and current")
        if FORK_HOOK_MARKER not in current:
            return ("warn", f"{name}: a NON-moat pre-push hook is installed at {hook}; "
                            f"not touching it -- {obj.get('fork_branch') or PORT_BRANCH} "
                            f"is UNPROTECTED in this clone")
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(text, newline="\n")
    hook.chmod(hook.stat().st_mode | 0o111)
    return ("ok", f"{name}: fork pre-push hook installed")


# Tracked file kinds whose UNCOMMITTED modification in a fork is the integrity-gap
# fingerprint: a validation built against local source/build edits that were never
# committed, leaving the branch (and any PR off it) unbuildable. (Motivated by the
# baspacho/arrayfire 2026-06 gaps, incl. an arrayfire vcpkg.json -- so build
# MANIFESTS count, not just code.) Untracked files (build artifacts, scratch) do not.
_INTEGRITY_SUFFIXES = (
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".hip",
    ".inl", ".inc", ".py", ".go", ".rs", ".jl", ".java", ".f", ".f90", ".f95",
    ".cmake", ".toml", ".json", ".cfg", ".pri", ".pro",
)
_INTEGRITY_NAMES = (
    "cmakelists.txt", "makefile", "setup.py", "setup.cfg", "pyproject.toml",
    "meson.build", "conanfile.py", "conanfile.txt", "vcpkg.json", "package.json",
    "cargo.toml", "build.gradle",
)


def uncommitted_source_files(name):
    """Tracked source/build files modified-but-not-committed in a project's fork
    clone -- the integrity-gap fingerprint (a validation that built against local
    edits never committed, so the branch/PR will not build). Returns a list of
    (status_code, path); untracked files (build artifacts, scratch) and ignored
    files are excluded. Never raises: a missing clone or unavailable git yields []
    (absence of a clone is not an integrity claim)."""
    repo = _fork_repo(name)
    if not Path(repo).is_dir():
        return []
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo),
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except Exception:
        return []
    if r.returncode != 0:
        return []
    out = []
    for line in r.stdout.splitlines():
        if len(line) < 4:
            continue
        code, path = line[:2], line[3:]
        if code.strip() in ("??", "!!"):  # untracked / ignored -> not an integrity gap
            continue
        # The fingerprint is validated CONTENT not committed: modified/added/renamed/
        # copied. Pure deletions (a dirty checkout dropping dev/benchmark files) leave
        # the branch buildable -- not an integrity gap.
        if not any(c in code for c in ("M", "A", "R", "C")):
            continue
        p = path.split(" -> ")[-1].strip().strip('"')  # handle rename "old -> new"
        base = p.rsplit("/", 1)[-1].lower()
        if base in _INTEGRITY_NAMES or any(base.endswith(s) for s in _INTEGRITY_SUFFIXES):
            out.append((code.strip(), p))
    return out


def _classify_safe(repo, old_sha, new_sha):
    """Classify a fork delta, returning None on any failure so the caller falls
    back to revalidation. Conservative by construction: machinery missing, repo
    absent, or sha unreachable all yield None, never a false carry-forward."""
    if not old_sha or not Path(repo).is_dir():
        return None
    try:
        d = str(Path(__file__).resolve().parent)
        if d not in sys.path:
            sys.path.insert(0, d)
        import changeclass
        return changeclass.classify(str(repo), old_sha, new_sha)
    except Exception:
        return None


def advance_head(name, new_sha, repo=None):
    """A porter commit advanced the shared fork HEAD. Each platform that had
    passed at a different HEAD is re-examined against the source delta from its
    validated_sha to new_sha (the cross-platform regression guard):

      - arch-independent inert (documentation-only, or a comment/format change
        with no __LINE__ hazard) cannot alter any target's compiled output, so
        validation carries forward (validated_sha bumped, stays completed).
      - everything else flips to revalidate. Rename/refactor deltas are inert but
        not arch-independent (an exported-symbol rename changes behavior with an
        identical instruction stream), so the validator confirms them per-arch
        with a binary-equivalence check before re-running GPU tests; unbuildable
        arches simply revalidate.

    On any classification failure the platform revalidates -- the safe default.

    A platform that FAILED is re-examined the same way and for the same reason. Its
    failure is evidence about the commit it happened on, so a HEAD move normally
    retires it and sends the arch back to a validator (see failure_stands) -- but a
    delta that cannot change compiled output cannot be the fix, so the failure is
    carried forward to the new head instead.

    A head move puts a finished project back in flight, so a trunk-resident folder
    is re-homed to `port/<name>` before the write. Fix and sync rounds already do
    this for a project with an upstream PR; a no-upstream project has no rounds
    (its port branch is not frozen), so this is the only event it has."""
    moved, why = ensure_port_branch(name)
    if moved:
        print(why, file=sys.stderr)
    obj = load_status(name)
    repo = repo or _fork_repo(name)
    if Path(repo, ".git").exists():
        r = subprocess.run(["git", "cat-file", "-e", f"{new_sha}^{{commit}}"],
                           cwd=str(repo), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise ValueError(f"{name}: {new_sha} is not a commit in {repo}; "
                             "push the fork commit and fetch before advancing the head")
    elif not re.fullmatch(r"[0-9a-fA-F]{40}", new_sha or ""):
        # With no clone there is nothing to resolve an abbreviation against or to
        # catch a typo with, and a head nobody can find strands every platform.
        raise ValueError(f"{name}: no fork clone here to check {new_sha!r} against, so "
                         "the head must be given as a full 40-character commit id")
    new_sha = full_sha(new_sha, repo)
    _move_head(obj, new_sha, repo)
    if moved:
        # The folder is on a branch this checkout is not standing on.
        save_record(name, obj, f"{name}: head_sha -> {new_sha[:12]}")
    else:
        save_status(name, obj)
    return obj


def _move_head(obj, new_sha, repo):
    """advance_head's platform pass, on a record already in hand."""
    prev_head = obj.get("head_sha")
    obj["head_sha"] = new_sha
    # The review is evidence about one commit too. While the stage is
    # review-passed, an inert delta carries it forward exactly as it carries a
    # validation; anything else leaves reviewed_sha behind, which is what
    # review_stale reads. A record reviewed before the field existed is stamped
    # with the head being superseded -- the commit it was reviewed at, as far as
    # the record can say -- so it heals the first time the branch moves, the way
    # a failure without a failed_sha does below. In any other stage a review is
    # still to come and will stamp the field itself.
    if project_stage(obj) == "review-passed":
        reviewed = obj.get("reviewed_sha") or prev_head
        if reviewed and not same_commit(reviewed, new_sha):
            verdict = _classify_safe(repo, reviewed, new_sha)
            if verdict is not None and verdict.arch_independent:
                reviewed = new_sha
        if reviewed:
            obj["reviewed_sha"] = reviewed
    for plat in list(obj["platforms"]):
        blk = obj["platforms"][plat]
        state = blk.get("state")
        if state == "completed":
            old = blk.get("validated_sha")
            if same_commit(old, new_sha):
                continue
            # The head came BACK to a commit this arch validated (a fix round was
            # abandoned and head returned to its base): that evidence is about
            # exactly this commit and counts again.
            if _validated_before(blk, new_sha):
                _set_validated(blk, new_sha)
                blk["updated_at"] = now_iso()
                blk["carry_forward"] = {"from": old, "to": new_sha,
                                        "method": "prior-validation",
                                        "detail": "head returned to a commit this "
                                                  "platform had validated",
                                        "at": now_iso()}
                continue
            verdict = _classify_safe(repo, old, new_sha)
            if verdict is not None and verdict.arch_independent:
                _set_validated(blk, new_sha)
                blk["updated_at"] = now_iso()
                blk["carry_forward"] = {"from": old, "to": new_sha,
                                        "method": "source-class", "class": verdict.cls,
                                        "detail": verdict.detail[:200], "at": now_iso()}
            # No else. A block that cannot be carried forward keeps its `completed` and
            # its old validated_sha, which IS the record: this arch proved that commit
            # and has not proved this one. `revalidate` follows from the two shas
            # differing, so writing it down would only be a second copy that can go
            # stale.
        elif state == "validation-failed":
            # The same guard facing the other way. A HEAD move retires a failure (see
            # failure_stands), which is right when the commit was a fix and wrong when
            # it was a README edit -- a delta that cannot change any target's compiled
            # output cannot have fixed anything, so carry the FAILURE forward and let
            # the arch keep asking the porter for a real one.
            #
            # A block written before failures carried a sha is stamped with the head
            # being superseded, which is the head it failed against -- so a legacy
            # record heals itself the first time a porter advances the branch, rather
            # than needing five port branches migrated by hand.
            old = blk.get("failed_sha") or prev_head
            if not old or same_commit(old, new_sha):
                continue
            # The head came back to a commit this arch PASSED, and the failure is
            # about some other commit (the abandoned staging tip): the pass is the
            # evidence about this head.
            if _validated_before(blk, new_sha):
                if old != blk.get("failed_sha"):
                    blk["failed_sha"] = old
                was = blk.get("validated_sha")
                _set_validated(blk, new_sha)
                blk["state"] = "completed"
                blk["updated_at"] = now_iso()
                blk["carry_forward"] = {"from": was, "to": new_sha,
                                        "method": "prior-validation",
                                        "detail": "head returned to a commit this "
                                                  "platform had validated",
                                        "at": now_iso()}
                continue
            verdict = _classify_safe(repo, old, new_sha)
            # Inert: not the fix, so the failure moves up to the new head and goes on
            # standing. Anything else retires it -- and the sha is written down either
            # way, because a block that says only `validation-failed` cannot be judged
            # at all and would ask the porter for a fix it has already had.
            #
            # The exception is a failure recorded against a CONTENT gate
            # (`failed_gate`: the documentation, the jargon check). Its fix IS a
            # delta that cannot change compiled output -- a README build block, a
            # reworded comment -- so carrying it across one carried it across its
            # own fix, and the arch asked the porter for it again on every head
            # move, forever. Such a failure is retired by any head move, and the
            # validator sent back judges whether the gap is closed.
            carried = (verdict is not None and verdict.arch_independent
                       and not blk.get("failed_gate"))
            failed = new_sha if carried else old
            if failed != blk.get("failed_sha"):
                blk["failed_sha"] = failed
                blk["updated_at"] = now_iso()


def carry_forward(name, platform, new_sha, method, detail, host_checked=False):
    """Carry one platform's validation forward to new_sha without a GPU re-run,
    because the change was proven behavior-preserving. method is 'source-class'
    (doc/comment-only) or 'binary-equiv' (compiled code objects identical on this
    arch, dynamic symbol table included). The validator calls this on a revalidate
    delta whose compiled output is unchanged; advance_head handles the
    arch-independent source classes itself. Records provenance for audit.

    The claim is checked against the source classifier here, not taken on the
    caller's word. It used to be: any delta was accepted under either method, so
    `source-class` was recorded over code changes on a one-line argument, and
    `binary-equiv` rested on codeobj_diff alone, which compares exported symbols
    and the device instruction stream and nothing else -- a delta that changes only
    host C++ (launch dimensions, allocation sizes) or constant data reads
    `identical` there.

      source-class  the classifier must call validated_sha..new_sha
                    arch-independent (doc-only, or comment-only with no line
                    hazard). advance_head already carries those itself, so this is
                    for a host that advanced the head without a clone to classify
                    with; it is never an override of the classifier.
      binary-equiv  accepted as is over a delta the classifier calls inert
                    (comment-only with a line shift, rename-only): the source says
                    nothing changed and the build confirms it. Over a `mixed` or
                    unclassifiable delta the build comparison cannot see the host
                    side, so the caller must state that it was checked
                    (`host_checked`, `--host-checked`), and the record says that
                    the claim rests on that statement.
    """
    obj = load_status(name)
    blk = (obj.get("platforms") or {}).get(platform)
    # A content-gate failure (`validation-failed --gate docs|jargon`) recorded a GPU
    # pass with it, at gpu_passed_sha. Once the fix has moved the head, that pass is
    # carried exactly as a completed validation is, under the same classifier rules,
    # so a README fix does not cost the platform its GPU run a second time. The
    # validator calling this is the one who checks that the content gap is closed.
    from_gate = bool(blk and blk.get("state") == "validation-failed"
                     and blk.get("failed_gate") and blk.get("gpu_passed_sha"))
    if blk is None or (blk.get("state") != "completed" and not from_gate):
        raise ValueError(f"{name}/{platform}: carry_forward needs a completed validation "
                         f"to carry, not {(blk or {}).get('state')}")
    if blk.get("blocked"):
        raise ValueError(f"{name}/{platform}: this platform is recorded BLOCKED, which "
                         f"says it cannot run the project; there is no validation to "
                         f"carry until the block is cleared (`set-blocked --clear`)")
    new_sha = full_sha(new_sha, _fork_repo(name))
    # A validation carried to anything but the head satisfies no gate, and carried
    # to a commit that is not the head it reads as current evidence about code
    # nobody proved equivalent.
    if not same_commit(new_sha, obj.get("head_sha")):
        raise ValueError(f"{name}/{platform}: {str(new_sha)[:12]} is not the recorded "
                         f"head_sha {str(obj.get('head_sha'))[:12]} -- a validation is "
                         f"carried forward to the head; run advance-head first")
    old = blk.get("gpu_passed_sha") if from_gate else blk.get("validated_sha")
    if not old:
        raise ValueError(f"{name}/{platform}: the block records no validated_sha, so "
                         f"there is no validated commit to carry forward from")
    if same_commit(old, new_sha):
        if from_gate:
            raise ValueError(
                f"{name}/{platform}: the {blk['failed_gate']} check failed at this "
                f"head and the head has not moved, so nothing has fixed it yet")
        return obj                       # already validated at the head
    if method not in ("source-class", "binary-equiv"):
        raise ValueError(f"{name}/{platform}: unknown carry-forward method {method!r}")
    verdict = _classify_safe(_fork_repo(name), old, new_sha)
    cls = verdict.cls if verdict is not None else "unclassified"
    delta = f"{str(old)[:12]}..{str(new_sha)[:12]}"
    if method == "source-class" and not (verdict is not None
                                         and verdict.arch_independent):
        raise ValueError(
            f"{name}/{platform}: the source classifier calls {delta} `{cls}`"
            + ("" if verdict is not None else
               " (no fork clone here holds both commits)")
            + ", not an arch-independent documentation or comment change, so it "
              "cannot be carried forward as source-class. Build both commits and "
              "compare them (utils/codeobj_diff.py, then `binary-equiv`), or "
              "revalidate on the GPU")
    if method == "binary-equiv" and not (verdict is not None and verdict.inert) \
            and not host_checked:
        raise ValueError(
            f"{name}/{platform}: the source classifier calls {delta} `{cls}`, and "
            f"binary equivalence compares only exported symbols and device code: "
            f"a change to host (CPU-side) code or to data is invisible to it. "
            f"Read the delta. If nothing in it changes what this platform's host "
            f"side builds or does, say so with --host-checked and name what you "
            f"checked in the detail; otherwise revalidate on the GPU")
    ts = now_iso()
    blk["state"] = "completed"
    blk["completed_at"] = ts
    _set_validated(blk, new_sha)
    blk["updated_at"] = ts
    blk["carry_forward"] = {"from": old, "to": new_sha, "method": method,
                            "class": cls, "detail": detail[:200], "at": ts}
    if from_gate:
        blk["carry_forward"]["after_gate"] = blk.pop("failed_gate")
        blk.pop("gpu_passed_sha", None)
    if method == "binary-equiv" and not (verdict is not None and verdict.inert):
        blk["carry_forward"]["host_checked"] = True
    save_status(name, obj)
    return obj


# States that count as "this port is validated" for opening validation to other
# archs and for satisfying dependents. Just the one now that the PR lifecycle is
# project-level: an arch that validated stays `completed` whatever its PR does.
PORT_DONE_STATES = ("completed",)


def port_done(obj):
    """Has any arch validated this port? With no lead, any one is sufficient."""
    return any(b.get("state") in PORT_DONE_STATES for b in validations(obj).values())


# ---- where a project's record lives ---------------------------------------
#
# A project is in exactly one of three places and the difference matters:
#   local   -- projects/<name>/ in the working tree, whatever branch that is
#   trunk   -- on origin/main: it reached a terminal state
#   branch  -- on origin/port/<name>: adopted and in flight
# Absent from all three means genuinely not adopted.
#
# Reading only the working tree conflates "in flight elsewhere" with "nobody has
# looked at it", and those lead opposite ways: the first must not be re-screened,
# the second must be. The PhoenixOS migration canary proved it -- with the folder
# moved to its branch, `port_request check` said "a request would be new" and
# `triage review` re-listed a planned project as an un-adopted candidate.

_REF_CACHE = {}
_BRANCH = []          # one-element cache: the branch cannot change mid-process


def current_branch():
    """The checked-out branch, resolved once. project_record asks per project, and
    spawning `git rev-parse` 156 times per scan was slow enough to time out a
    `triage review`."""
    if not _BRANCH:
        _BRANCH.append(_git("rev-parse", "--abbrev-ref", "HEAD",
                            check=False).stdout.strip())
    return _BRANCH[0]


_CAT_FILE = []       # one long-lived `git cat-file --batch`, started on first read


def _cat_file_read(spec):
    """`git cat-file --batch` for one object: bytes, or None if it does not exist.

    A whole-repo scan reads one file per project per ref, and a `git show` per read
    cost 0.4 s of process start on a Windows host under endpoint scanning: 232 of
    them made the schema gate alone take minutes on every push. One process answers
    them all."""
    if _CAT_FILE and _CAT_FILE[0][0] != str(REPO_ROOT):
        _cat_file_close()
    if not _CAT_FILE:
        _CAT_FILE.append((str(REPO_ROOT), subprocess.Popen(
            ["git", "cat-file", "--batch"], cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)))
    p = _CAT_FILE[0][1]
    p.stdin.write(spec.encode() + b"\n")
    p.stdin.flush()
    header = p.stdout.readline()
    parts = header.split()
    if len(parts) != 3 or parts[1] != b"blob":
        # "<spec> missing", "<spec> ambiguous", or a tree/commit: none is a file.
        if len(parts) == 3:
            p.stdout.read(int(parts[2]) + 1)
        if not header:
            raise OSError("git cat-file --batch exited")
        return None
    data = p.stdout.read(int(parts[2]))
    p.stdout.read(1)                     # the newline after each object
    return data


def _cat_file_close():
    """Stop the batch reader; the next read starts a fresh one. It resolves each ref
    as it reads, but caches what it resolved, so a ref this process moved must not be
    read through the old reader."""
    while _CAT_FILE:
        _, p = _CAT_FILE.pop()
        try:
            p.stdin.close()
            p.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
            p.wait()
        p.stdout.close()


atexit.register(_cat_file_close)


def forget_ref(*refs):
    """Drop what this process read through `refs`, after it moved one of them."""
    for k in [k for k in _REF_CACHE if k[0] in refs]:
        del _REF_CACHE[k]
    _cat_file_close()


def _ref_read(ref, path):
    """A file's contents at a git ref, or None. Local object store, no network."""
    key = (ref, path)
    if key not in _REF_CACHE:
        try:
            data = _cat_file_read(f"{ref}:{path}")
            _REF_CACHE[key] = (None if data is None else
                               data.decode("utf-8", errors="replace").replace("\r\n", "\n"))
        except (OSError, ValueError):
            _cat_file_close()
            r = _git("show", f"{ref}:{path}", check=False)
            _REF_CACHE[key] = r.stdout if r.returncode == 0 else None
    return _REF_CACHE[key]


_PORT_BRANCH_MAP = []   # one-element cache, for the same reason as _BRANCH above


def port_branches():
    """{project name: ref} for every port/<name> branch the remote is known to have.

    Reads local remote-tracking refs, so it is only as fresh as the last fetch --
    orient.sh fetches before it asks. Resolved once per process: every project
    resolution asks for it, and a `for-each-ref` per project is what made a scan slow
    enough to time out."""
    if not _PORT_BRANCH_MAP:
        out = {}
        r = _git("for-each-ref", "--format=%(refname)", "refs/remotes/origin/port/",
                 check=False)
        for ref in r.stdout.splitlines():
            ref = ref.strip()
            if ref:
                out[ref.rsplit("/", 1)[-1]] = ref
        _PORT_BRANCH_MAP.append(out)
    return _PORT_BRANCH_MAP[0]


def port_branch_of(name):
    """`port/<name>` as the remote actually spells it, or None if there is none.

    The convention is exact, but a mismatch must fail loudly rather than silently drop
    the project: a branch cut as `port/hami-core` for the project `HAMi-core` resolved
    to nothing, and a finished screen went invisible to the queue and to every sweep."""
    branches = port_branches()
    if name in branches:
        return f"port/{name}"
    return next((f"port/{c}" for c in branches if c.lower() == name.lower()), None)


def project_record(name):
    """(status object, where) for a project, from wherever its record lives.

    `where` is "local", "trunk", "branch" or None.

    The project's OWN branch wins over the working tree, because an in-flight project
    is worked there and the trunk may still carry a copy that predates it. colmap hit
    this on the 2026-08-07 rerun: the screen was recorded on port/colmap while a
    scaffold stub of the same project sat on the trunk, and reading local-first made
    the queue see a project with no intake record. Being ON that branch is not a
    special case -- the working tree IS the branch then, so the local read is both
    correct and cheaper."""
    path = f"projects/{name}/status.json"
    on_branch = current_branch() == f"port/{name}"
    if not on_branch:
        ref = f"origin/{port_branch_of(name) or f'port/{name}'}"
        raw = _ref_read(ref, path)
        if raw:
            try:
                return (json.loads(raw), "branch")
            except json.JSONDecodeError as e:
                _unreadable(name, ref, e)
        # Standing on ANOTHER project's port branch, this checkout's copy of the
        # folder is only a snapshot of the trunk from the last time that branch
        # merged it: a port branch changes its own folder and nothing else. The
        # trunk is the record. Reading the snapshot made the optout gate refuse
        # every push from a branch that had not merged the trunk since GPUMD was
        # ruled a maintained fork (2026-11-19): the stale copy still said otherwise.
        if current_branch().startswith("port/"):
            raw = _ref_read("origin/main", path)
            if raw:
                try:
                    return (json.loads(raw), "trunk")
                except json.JSONDecodeError as e:
                    _unreadable(name, "origin/main", e)
    if status_path(name).exists():
        try:
            return (load_status(name), "local")
        except (ValueError, json.JSONDecodeError) as e:
            _unreadable(name, "this checkout", e)
            return (None, None)
    for ref, where in (("origin/main", "trunk"),
                       (f"origin/port/{name}", "branch")):
        raw = _ref_read(ref, path)
        if raw:
            try:
                return (json.loads(raw), where)
            except json.JSONDecodeError as e:
                _unreadable(name, ref, e)
    return (None, None)


_UNREADABLE = set()


def _unreadable(name, where, err):
    """Say, once per process, that a record exists and could not be read.

    Callers get None for it, the same answer as "no such project", so without this
    a record that failed to parse simply vanished from the selector and every gate:
    the project was skipped and nothing said why."""
    if (name, where) in _UNREADABLE:
        return
    _UNREADABLE.add((name, where))
    sys.stderr.write(f"WARNING {name}: the record on {where} is UNREADABLE and is "
                     f"being skipped -- {str(err)[:160]}. Fix or restore "
                     f"projects/{name}/status.json; until then this project is "
                     f"invisible to the selector and the gates\n")


def known_platforms():
    """Every platform any project records. Derived rather than configured: a platform
    exists because a host reported it, so the roster is whatever the records contain."""
    out = set()
    for name in all_projects():
        obj, _ = project_record(name)
        out |= set((obj or {}).get("platforms") or {})
    return out


def all_projects():
    """{name: where} for every project this repo knows about, across refs.

    `where` agrees with project_record: a project's own branch outranks a copy of it
    on the trunk or in this working tree, unless that branch is the one checked out.
    The two used to disagree for exactly one project -- colmap, the only one carrying
    both a branch and a trunk stub -- and the disagreement led opposite ways. The
    resolver said screened-on-a-branch; everything reading this map said
    unclaimed-and-local, so the "actionable elsewhere, go check it out" hint filtered
    it away while the selector offered to screen it a second time."""
    out = {}
    branches = port_branches()
    for ref in branches:
        out[ref] = "branch"

    def _shadowed(n):
        return n in branches and current_branch() != f"port/{n}"

    r = _git("ls-tree", "--name-only", "origin/main", "projects/", check=False)
    for line in r.stdout.splitlines():
        n = line.strip().rstrip("/").split("/")[-1]
        if n and n != "README.md" and not _shadowed(n):
            out[n] = "trunk"
    if PROJECTS.exists():
        for d in PROJECTS.iterdir():
            if (d / "status.json").exists() and not _shadowed(d.name):
                out[d.name] = "local"
    return out


def project_records():
    """(name, obj, where) for every project, resolved the way the rest of MOAT reads.

    The selector walked projects/ off disk while gen_readme, check.py, upstream.py and
    fleet all went through project_record, so the two answered differently for any
    project whose branch record differs from its copy on the trunk. Everything that
    asks "what is the state of every project" comes through here now."""
    for name, _where in sorted(all_projects().items()):
        obj, where = project_record(name)
        if obj is not None:
            yield name, obj, where


def writable_here(name, where):
    """May this checkout edit this project's record in place?

    A branch-resident project is READABLE from anywhere and writable only from its own
    branch -- you cannot edit files that are not in your tree. `commit_to_branch` is
    the exception and writes one without a checkout; the selector deliberately does
    not use it, because dispatching an agent at a project whose folder is absent would
    hand it a plan and notes it cannot open.

    A `port/<name>` branch owns exactly one project and may write only that one, even
    though it CARRIES every folder the trunk had when it was cut. Presence is not
    ownership: while the folder migration is in progress the trunk still holds dozens
    of in-flight projects, so a port branch is a full copy of them, every one reads
    `local`, and the selector would hand you somebody else's project and land its state
    on this branch. That is the canary bug that reverted the first migration attempt.
    Once the trunk holds only terminal projects the distinction stops mattering, since
    none of them is actionable -- but it matters for the whole of the migration."""
    branch = current_branch() or ""
    if branch.startswith("port/"):
        return branch == f"port/{name}"
    return where in ("local", "trunk")


def project_port_state(name):
    """Best per-arch state of another project, or None if it is not adopted.
    Resolved across refs, so an in-flight project on its own branch is not mistaken
    for one nobody has adopted."""
    obj, _where = project_record(name)
    if obj is None:
        return None
    try:
        states = {b.get("state") for b in validations(obj).values()}
    except (AttributeError, KeyError):
        return None
    for st in PORT_DONE_STATES:
        if st in states:
            return st
    return next(iter(states), None)


# What a dependency's disposition means for whatever depends on it. A disposition is
# not one answer: some of them say the dependency needs no port, and some say it will
# never have one. Treating them alike would release a dependent to fail at build time,
# which costs a whole porter attempt to rediscover what the disposition already
# recorded.
DEP_SATISFIED_BY_DISPOSITION = ("already-supported", "ported-elsewhere")
DEP_DOOMED_BY_DISPOSITION = ("cant-port", "license-blocked", "not-a-target",
                             "duplicate", "declined", "opted-out", "other")


def disposition_for_project(name):
    """A recorded decision about a project named by its MOAT short name.

    `depends_on` holds short names; dispositions are keyed by `owner/repo`. Normally
    the project's own status.json maps between them -- but a decided project has no
    folder on the trunk, which is exactly the case this has to answer, so fall back
    to matching the repo basename. An ambiguous match returns None rather than
    guessing: two owners can publish the same repo name, and silently picking one
    would apply somebody else's decision to this dependency."""
    full = upstream_full_name(name)
    if full:
        return get_disposition(full)
    hits = [v for k, v in load_dispositions().items()
            if k.rsplit("/", 1)[-1] == name.lower()]
    return hits[0] if len(hits) == 1 else None


def dep_status(dep, platform=None):
    """Where a dependency stands, for a project that needs it built.

    Returns (verdict, detail). Verdicts:
      ok        -- usable now: a port validated, or upstream needs no port
      waiting   -- adopted and in the pipeline; will clear on its own
      doomed    -- dispositioned in a way that means it will never be portable, so
                   whatever depends on it cannot be built either
      unknown   -- not adopted and not dispositioned; nobody has looked at it yet,
                   so it needs an intake request before anything can proceed

    With `platform`, "validated" means validated on that platform's operating
    system. A dependency proven only on Linux says nothing about whether it builds
    on Windows, and releasing a Windows dependent on it sent a host to build
    against a library nobody had built there. Without `platform` the question is
    the project-wide one (`moatlib.py deps`): validated anywhere.
    """
    state = project_port_state(dep)
    if state in PORT_DONE_STATES:
        os_name = parse_platform(platform)[0] if platform else None
        if os_name:
            dobj, _where = project_record(dep)
            if not any(b.get("state") in PORT_DONE_STATES
                       and parse_platform(a)[0] == os_name
                       for a, b in validations(dobj or {}).items()):
                return ("waiting", f"validated, but not on {os_name} yet")
        return ("ok", state)
    disp = disposition_for_project(dep) or {}
    reason = disp.get("reason") if disp.get("disposition") == "skip" else None
    if reason in DEP_SATISFIED_BY_DISPOSITION:
        return ("ok", reason)
    if reason in DEP_DOOMED_BY_DISPOSITION:
        return ("doomed", reason)
    if state is not None:
        return ("waiting", state)
    # Adopted, but with no per-arch record yet -- a project re-opened for a second
    # screen has `platforms: {}` until a host touches it. That is squarely "in the
    # pipeline", and calling it unknown sent the caller to file an intake request that
    # port_request.py then correctly refused as already adopted. The two disagreed
    # about the same project (spconv), and only one of them can be right.
    if project_record(dep)[0] is not None:
        return ("waiting", "adopted, no arch has started")
    return ("unknown", "not adopted")


def unmet_deps(obj, platform=None):
    """MOAT-internal projects this one depends_on that cannot be built against yet
    (on `platform`'s operating system, when one is given -- see dep_status).
    A project is not portable until these clear: its build links/uses the ported
    dependency. See DEPENDENCIES.md."""
    return [d for d in obj.get("depends_on", [])
            if dep_status(d, platform)[0] != "ok"]


def dep_report(obj, platform=None):
    """Every unmet dependency with its verdict, for explaining a block to a person.
    `unmet_deps` answers "may this be selected"; this answers "why not"."""
    rows = [(d, *dep_status(d, platform)) for d in obj.get("depends_on", [])]
    return [r for r in rows if r[1] != "ok"]


INSTALL_DEP_HEADING = re.compile(r"^## Install as a dependency\s*$", re.M)


def dep_doc_gaps():
    """Dependency providers whose notes.md lacks '## Install as a dependency'.

    DEPENDENCIES.md makes the section a MUST for any MOAT project another target's
    depends_on names: it is the recipe the dependent's porter follows into _deps/.
    Nothing verified it, so providers shipped without one and a porter following the
    documented workflow found nothing there. A dependency satisfied by disposition
    (already-supported upstream) has no MOAT record and needs no section, so only
    providers with a record are judged. Returns (provider, [dependents]) rows."""
    dependents = {}
    for name, obj, _where in project_records():
        for dep in obj.get("depends_on") or []:
            dependents.setdefault(dep, []).append(name)
    rows = []
    for dep, users in sorted(dependents.items()):
        obj, _where = project_record(dep)
        if obj is None:
            continue
        p = PROJECTS / dep / "notes.md"
        # UTF-8 said out loud: the locale code page on Windows cannot decode a
        # curly quote, and one in any provider's notes ended the whole report.
        notes = (p.read_text(encoding="utf-8", errors="replace")
                 if p.exists() else None)
        if notes is None:
            for ref in (f"origin/port/{dep}", "origin/main"):
                notes = _ref_read(ref, f"projects/{dep}/notes.md")
                if notes:
                    break
        if not notes or not INSTALL_DEP_HEADING.search(notes):
            rows.append((dep, sorted(users)))
    return rows


# States that describe the PROJECT and not an architecture. There is no such thing as
# "screened on gfx90a": a screen, a plan, and waiting on a fork are each one fact about
# one fork. They live in the per-arch map only because that is the only map there is,
# which is the last of the lead/follower model -- see `awaiting-port`, whose entire
# meaning is "a port exists and this arch has not been let in yet".
#
# That project-level field is `stage` (see STAGE_STATES), which is written but not yet
# read. Until the readers move to it, an arch with no record of its own reads the
# project's stage rather than defaulting to `unclaimed`. Without this, a project
# screened and parked on one arch was offered for a SECOND intake screen on every other
# arch -- cuda_voxelizer, h2o4gpu and tsne-cuda all did exactly that, and TornadoVM
# escaped only because someone hand-seeded five arch records, which is the wrong fix:
# copying a project-level fact N times is what you do when platforms are a fixed list.
#
# Ordered, unlike STAGE_STATES: this is read with max() to collapse N disagreeing arch
# records into the one answer, and furthest-along is the tie-break. That is the
# opposite of how the merge driver reconciles `stage` -- deliberately, because these
# are different questions. Here the copies are STALE, and the arch that got furthest
# is the one that was looked at last; there, two hosts wrote the same single field and
# the later write is the current one. `validation-failed` is absent because it is not
# lifted: it is evidence one arch produced, and stays in that arch's block.
STAGE_ORDER = ("unclaimed", "screened", "planned", "awaiting-fork", "awaiting-upstream",
               "porting", "ported", "delta-ported", "changes-requested", "review-passed")
assert set(STAGE_ORDER) <= STAGE_STATES, sorted(set(STAGE_ORDER) - STAGE_STATES)


def project_stage(obj):
    """The project's stage: the stored field, or the furthest along of the per-arch
    copies for a record the migration has not reached. Returns None if neither says.

    Furthest-along matters for the legacy path: one arch left at `unclaimed` must not
    drag a screened project backwards."""
    if obj.get("stage"):
        return obj["stage"]
    seen = [b.get("state") for b in validations(obj).values()
            if b.get("state") in STAGE_ORDER]
    return max(seen, key=STAGE_ORDER.index) if seen else None


def gate_satisfied(obj, gate):
    """Is this gate met -- by a validation of the CURRENT head on any arch carrying
    the attribute, or by a waiver a maintainer approved? The one definition; pr_ready
    asks the same question and must get the same answer."""
    # No recorded head means there is no current content for a validation to
    # prove, so a completed arch satisfies nothing -- only a waiver can.
    #
    # A BLOCKED arch satisfies nothing either. `blocked` says this card cannot run
    # the project, and a block that also reads `completed` at the head (a
    # carry-forward onto a blocked arch did that once) is two records that cannot
    # both be true. The cautious one wins, here and in squash_carry_forward, and
    # set_state/carry_forward no longer let the pair arise: clear the block first.
    head = obj.get("head_sha")
    if head and any(gate in gates_for(a) and b.get("state") == "completed"
                    and not b.get("blocked")
                    and same_commit(b.get("validated_sha"), head)
                    for a, b in validations(obj).items()):
        return True
    w = (obj.get("waivers") or {}).get(gate)
    return bool(w and w.get("approved_by") and gate in WAIVABLE_GATES)


def unsatisfied_gates(obj):
    return {g for g in REQUIRED_GATES if not gate_satisfied(obj, g)}


def settled(obj):
    """Nothing will be done with this project again, so nothing is owed.

    A `verify` disposition is NOT this: it flags a project for a closer look, which is
    the opposite of settled, and only a `skip` retires one. Reading any disposition as
    terminal put two projects on the wrong side of that.

    A HOLD is not this either. `set-hold on` parks a project and touches no state:
    the selector skips it (actionable, fleet, dep_blocked test `on_hold` themselves)
    and everything it owes is still owed. Counting a hold as settled made a held
    in-flight project read as finished -- `misplaced` said to merge its branch to
    main, and its lessons were listed as orphaned."""
    disp = disposition_for_project(obj.get("name") or "")
    return bool((disp and disp.get("disposition") == "skip")
                or obj.get("stage") == "not-portable")


def outstanding(obj):
    """Work this project still owes, as a list of (arch, state). Empty means done.

    "Done" is not "an upstream PR exists". A PR opens once every gate is satisfied at
    the head of the day, and then the fork moves: a follow-up commit advances head_sha,
    the architectures that revalidate catch up, and any that do not are left holding
    evidence for code that is no longer there. Thirty projects on the trunk are in
    exactly that position, all but one of them missing wave64, because gfx90a validated
    before a later commit and nothing said so -- `revalidate` was a stored word that
    only a sweep wrote, so a stale validation read as `completed` to every reader.

    A merged PR is not done either, and that is the direction that would hurt: leaving a
    shipped port alone on the assumption it is finished, when a gate it claims is
    actually unproven at the code that shipped."""
    if settled(obj):
        return []
    out = []
    for arch in sorted(validations(obj)) or []:
        t = arch_task(obj, arch)
        if t:
            out.append((arch, t[1]))
    # A project nothing has recorded still owes whatever its stage asks for.
    if not validations(obj):
        t = arch_task(obj, "linux-gfx90a")
        if t:
            out.append(("(any)", t[1]))
    return out


def project_file(name, filename):
    """The text of `projects/<name>/<filename>` from wherever the project's folder
    lives, or None when it is nowhere.

    Resolved the way project_record resolves the record, because every file in the
    folder rides with it: the project's own branch unless that branch is the one
    checked out, then the working tree, then the trunk. A gate that reads only the
    working tree judges a project by a folder that is absent from a trunk checkout
    (so nothing blocks) or by a stale pre-re-home copy of it."""
    path = f"projects/{name}/{filename}"
    raw = None
    if current_branch() != f"port/{name}":
        branch = port_branch_of(name)
        if branch:
            raw = _ref_read(f"origin/{branch}", path)
    if raw is None:
        p = PROJECTS / name / filename
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="replace")
    if raw is None:
        raw = _ref_read("origin/main", path)
    return raw


def now_deferrals(name):
    """Open deferral ids a person has ruled `now`: ported work the project owes.

    status.json cannot see these. A deferral lives in the project's deferred.json,
    and a `now` ruling turns it back into work in flight -- the gates all hold, the
    upstream PR may even be merged, and the project is still not finished. Only a
    `now` ruling counts: `defer` says exactly "not now", and an unruled item is a
    question waiting on a person, not work an agent owes.

    Resolved the way project_record resolves, because the deferral rides the same
    folder (see project_file)."""
    raw = project_file(name, "deferred.json")
    if not raw:
        return []
    try:
        items = json.loads(raw).get("items") or []
    except (json.JSONDecodeError, AttributeError):
        return []
    return [it.get("id", "?") for it in items
            if it.get("status") == "open"
            and (it.get("decided") or {}).get("choice") == "now"]


def belongs_on_branch(obj):
    """Should this project's folder live on `port/<name>` rather than on the trunk?

    The trunk holds what is finished; work in flight lives where the work is. This is a
    FUNCTION of current state and not a one-way door, which is the whole point: a
    maintainer asking for a rewrite after the upstream PR merged makes a finished
    project unfinished again, and its folder has to go back. Same for a fork commit
    that stales an architecture's evidence.

    Finished takes BOTH halves. A port with every gate proven and no upstream PR is not
    done -- nobody has offered it to anyone, and thirty of those were sitting in the
    review backlog when this was written. A port with a PR but a stale architecture is
    not done either. Only a verdict ends it outright, because there is nothing left to
    prove or to offer.

    A `now`-ruled deferral is the third way finished becomes unfinished, and the one
    status.json cannot see. Six branches read "nothing outstanding; merge to main" in
    the 2026-08-13 sweep while each carried a deferral a person had just ruled `now`
    -- work the project owes, recorded outside the state machine."""
    if settled(obj):
        return False
    # A recorded fix or sync round is work in flight by definition, whatever the
    # validations say: its staging branch is being ported, reviewed and validated,
    # and every step of the round writes this record.
    if obj.get("fix"):
        return True
    # A no-upstream ruling stands in for the PR: there is nobody to offer the port
    # to, so "not offered yet" can never become false and would pin the folder to
    # its branch forever. Such a project is finished on the other half alone.
    # A delivered release line is finished the same way: its tag is the
    # deliverable, and there is no PR to wait for.
    if not obj.get("pr_state") and not obj.get("no_upstream") \
            and not release_delivered(obj):
        return True
    if outstanding(obj):
        return True
    return bool(now_deferrals(obj.get("name") or ""))


def upstream_freshness(obj):
    """Reasons a gate-ready port is not ready to SEND, read live. A list of strings;
    empty means nothing found; None means GitHub could not be read.

    pr_ready answers "is our evidence complete at head_sha". It cannot see what
    happened outside the record after that evidence was gathered, and a port can
    sit ready for months. Six ports were prepared for their pull request in one
    day and none could be sent: upstream had moved under two (one had rewritten
    the ported plugin), one needed another port that upstream had not merged, and
    one upstream had been archived-in-all-but-name. These are the checks that
    would have said so. Advisory: they describe upstream today, not a gate."""
    up = (obj.get("upstream_url") or "").split("github.com/", 1)[-1].strip("/")
    fork = (obj.get("fork_url") or "").split("github.com/", 1)[-1].strip("/")
    if not up or not fork:
        return None
    base = obj.get("fork_default_branch") or "main"
    branch = obj.get("fork_branch") or PORT_BRANCH
    info = _gh_json("api", f"repos/{up}")
    cmp = _gh_json("api", f"repos/{up}/compare/{base}...{fork.split('/')[0]}:{branch}")
    if not info or not cmp:
        return None
    why = []
    if info.get("archived"):
        why.append("upstream is archived (set-no-upstream is the ruling for that)")
    behind = cmp.get("behind_by") or 0
    if behind:
        ours = {f.get("filename") for f in cmp.get("files") or []}
        mb = (cmp.get("merge_base_commit") or {}).get("sha")
        theirs = _gh_json("api", f"repos/{up}/compare/{mb}...{base}") if mb else None
        files = (theirs or {}).get("files") or []
        both = sorted(ours & {f.get("filename") for f in files})
        more = " or more" if len(files) >= 300 else ""
        # Upstream moving in files the port does not touch is not a reason to
        # hold: the pull request still merges and was tested on that code.
        if both:
            why.append(f"upstream {base} is {behind} commit(s) past the port's base "
                       f"and changed {len(both)}{more} of the port's {len(ours)} "
                       f"file(s) ({', '.join(both[:3])})")
        elif more:
            why.append(f"upstream {base} is {behind} commit(s) past the port's base, "
                       f"too many to compare file by file")
    if not cmp.get("ahead_by"):
        why.append("the port branch has nothing upstream lacks")
    for dep in obj.get("depends_on") or []:
        d, _w = project_record(dep)
        if d is None:
            continue
        disp = disposition_for_project(dep)
        if (d.get("pr_state") != "merged" and not d.get("no_upstream")
                and not (disp and disp.get("disposition") == "skip")):
            why.append(f"depends on {dep}, whose port is not merged upstream "
                       f"(pr_state={d.get('pr_state') or 'none'}): a maintainer "
                       f"cannot build this from merged sources")
    return why


def misplaced_folders():
    """Projects whose folder is not where their state says it should be.

    Both directions. A folder on the trunk with work outstanding is the one that
    matters under branch protection -- every status write it attracts becomes a pull
    request against a protected trunk. A branch with nothing outstanding is the other
    half: its pull request should merge and the branch should go."""
    out = []
    for name, obj, where in project_records():
        # A held project is parked where it stands. Nobody writes it while it is
        # held, so its folder is asked to move in neither direction: not to main
        # (it is not finished, see settled) and not to a branch (a project held
        # while its folder was on the trunk stays there). `set-hold off` brings it
        # back into this report.
        if obj.get("on_hold"):
            continue
        want_branch = belongs_on_branch(obj)
        # Whether a branch EXISTS, not where this checkout happens to resolve the
        # record from. Standing on `port/<name>`, that project's folder is in the
        # working tree and reads `local` -- correctly -- so asking `where` reports
        # every branch as misplaced from its own branch, which is every orient run a
        # porter makes.
        on_branch = bool(_git("rev-parse", "--verify", "-q",
                              f"origin/port/{name}", check=False).stdout.strip())
        if want_branch and not on_branch:
            out.append((name, "trunk", "should be on port/%s" % name, outstanding(obj)))
        elif on_branch and not want_branch:
            # Once the branch holds nothing the trunk lacks, the only step left is
            # deleting it, which nothing does on its own: name the command.
            _sha, why = branch_retirable(name)
            what = ("merged; delete it: moatlib.py retire-branch %s --apply" % name
                    if not why else
                    "nothing outstanding; merge port/%s to main" % name)
            out.append((name, "branch", what, []))
    return sorted(out)


def stalled(obj):
    """Every architecture that has a record here has given up, before review.

    Nobody is working the project and the last host that tried stopped, so the next
    move is a person's: continue on other hardware, or record `not-portable`. Not
    auto-dispatched either way, because the reasons that reach this state are usually
    facts about the SOURCE -- the compute core is CUTLASS/CuTe with no ROCm path, it
    wants NVSHMEM -- which were recorded as a `blocked` flag on whichever arch looked.
    Sending three more architectures at the same wall is the failure this prevents.

    `awaiting-port` used to prevent it by accident: an arch with no record read as
    "waiting for a port" and so was never picked. That was never what it meant, and it
    only worked while every such project happened to carry those records. This says
    the same thing on purpose, and reports it (`moatlib.py stalled`) instead of leaving
    a project silently unpickable."""
    stage = project_stage(obj) or "unclaimed"
    # Answered, or deliberately parked. A recorded verdict is the person's move having
    # been made, so the project stops asking for one. `settled` covers the verdicts
    # recorded as dispositions -- an opt-out retirement leaves the arch records in
    # place, and without this check the project would reappear here asking a person
    # for a decision that was already given.
    if stage == "review-passed" or stage in INERT_STAGES or settled(obj) \
            or obj.get("on_hold"):
        return False
    blocks = list(validations(obj).values())
    return bool(blocks) and all(b.get("blocked") for b in blocks)


def gate_gaps(obj, roster=None):
    """Required gates that nothing can currently be dispatched to satisfy, as
    [(gate, why)]. Empty for a project that is not review-passed.

    Past review a project advances only by a platform validating, and the selector
    offers that to whoever carries an unsatisfied gate. When every platform that
    carries one is blocked or offline, no task is produced anywhere, `stalled` is
    silent by design (it is about projects that gave up BEFORE review), and the
    project simply stops: only `pr-ready`, asked by name, shows it. The next move is
    a person's -- new hardware, clearing a block, or a waiver -- so it is reported.

    `roster` is every platform any record names (known_platforms()), which is the
    fleet as far as the records know it."""
    if project_stage(obj) != "review-passed" or settled(obj) or obj.get("on_hold"):
        return []
    vals = validations(obj)
    roster = set(known_platforms() if roster is None else roster) | set(vals)
    out = []
    for gate in sorted(unsatisfied_gates(obj)):
        carriers = sorted(p for p in roster if gate in gates_for(p))
        blocked = [p for p in carriers if (vals.get(p) or {}).get("blocked")]
        offline = [p for p in carriers if p in OFFLINE_PLATFORMS and p not in blocked]
        if len(blocked) + len(offline) < len(carriers):
            continue                     # someone can still be sent
        parts = []
        if blocked:
            parts.append(f"blocked: {', '.join(blocked)}")
        if offline:
            parts.append(f"offline: {', '.join(offline)}")
        if not carriers:
            parts.append("no platform in any record carries it")
        w = (obj.get("waivers") or {}).get(gate) or {}
        if w and not w.get("approved_by"):
            parts.append("waiver refused" if w.get("refused_by")
                         else "waiver suggested, awaiting a maintainer")
        out.append((gate, "; ".join(parts)))
    return out


def review_stale(obj):
    """Did the branch move past the commit the review passed, by more than an
    inert change?

    `review-passed` with reviewed_sha behind head_sha means exactly that: _move_head
    carries reviewed_sha across a delta that cannot change compiled output and
    leaves it behind otherwise (a porter pushed and ran advance-head without the
    stage ever leaving review-passed). A record with no reviewed_sha predates the
    field and cannot be judged, so it stands, as a failure without a failed_sha
    does -- inventing staleness for it would un-ready every finished port."""
    if project_stage(obj) != "review-passed":
        return False
    reviewed, head = obj.get("reviewed_sha"), obj.get("head_sha")
    return bool(reviewed and head and not same_commit(reviewed, head))


def failure_stands(obj, blk):
    """Does this arch's recorded failure still describe the code on the branch?

    A `validation-failed` block is evidence about ONE commit, exactly as a `completed`
    block is, and it stops describing the port the moment a fix advances head_sha.

    Nothing used to say so, and the cycle never closed: the arch went to the porter,
    the porter's fix moved head, the reviewer passed it, and the arch went to the
    porter again -- forever, because the only thing that clears the stored word is a
    validator recording `completed`, and the selector never sent one. It stayed latent
    only because every arch that had failed was also `blocked`, which arch_task bails
    on first.

    A record with no `failed_sha` predates this and cannot be judged, so it stands:
    inventing staleness for it would claim a fix that may never have happened."""
    if blk.get("state") != "validation-failed":
        return False
    failed = blk.get("failed_sha")
    return not failed or same_commit(failed, obj.get("head_sha"))


def arch_task(obj, platform):
    """What this architecture should do now, as (agent, state), or None.

    The whole state machine in one place. Up to review the answer is the project's
    stage and one agent does that work once; from `review-passed` on, every arch
    validates independently and the answer is derived from its own evidence:

      validated this exact head -> nothing to do
      validated an older head   -> revalidate
      never validated           -> port-ready

    Those two used to be STORED, flipped in by a sweep that ran on every orient
    (`unblock_all_followers`) and by `advance_head`. A stored conclusion is one that
    can disagree with the facts it was drawn from, and keeping it current is what the
    sweep was for. Computed here, it cannot be stale and there is no sweep."""
    stage = project_stage(obj) or "unclaimed"
    if stage in INERT_STAGES:
        return None
    blk = validations(obj).get(platform) or {}
    if blk.get("blocked") or stalled(obj):
        return None
    if stage != "review-passed":
        agent = STAGE_FOR_STATE.get(stage)
        return (agent, stage) if agent else None
    # The branch moved past what was reviewed. That is the project's work again,
    # not an arch's: a reviewer reads the delta (`reviewing` is legal from here),
    # and validating meanwhile would spend GPU time proving code that may yet be
    # sent back. Spelled `delta-ported` because that is what it is -- a port with a
    # delta awaiting review -- and it is a state every reader already knows.
    if review_stale(obj):
        return ("reviewer", "delta-ported")
    # This arch tried and failed at the code that is still on the branch. Only IT is
    # sent to the porter: a wave32 fault does not invalidate a wave64 arch's evidence,
    # and what actually keeps a broken port from being submitted is pr_ready, which
    # needs a `completed` arch at head_sha for every required gate -- a failed arch
    # leaves its gate unsatisfied on its own. The porter's fix advances head_sha, which
    # makes every other arch stale and route to revalidate, so the rest of the fleet
    # catches up without the stage broadcasting.
    #
    # That same advance is what releases THIS arch: the failure it recorded is about a
    # commit no longer at the head, so it falls through to the un-validated case below
    # and a validator is sent to judge the fix. Nothing rewrites the block to make that
    # happen -- the record keeps saying what it saw, and staleness follows from the two
    # shas, which is the same reason `revalidate` is not stored either.
    #
    # Asked only where a REQUIRED GATE still needs this arch, the same test the
    # un-validated case below applies. Once every gate it carries is satisfied -- a
    # maintainer approved the waiver, or a sibling validated the head -- there is
    # nothing a fix here would unblock, and the failure stays in the record as what
    # was seen. Without this the arch kept demanding a porter, ranked ahead of
    # nearly everything, until the head happened to move.
    if failure_stands(obj, blk):
        if not (gates_for(platform) & unsatisfied_gates(obj)):
            return None
        return ("porter", "validation-failed")
    if blk.get("state") == "completed":
        if same_commit(blk.get("validated_sha"), obj.get("head_sha")):
            return None                  # this arch has proved this code
        # Its hardware is gone for now (config/arches.toml [offline]) and every gate
        # it carries is proven at this head by someone else: the refresh would be
        # extra evidence nobody can produce, so it is not owed. With a gate it
        # carries still unproven the task stands, so the gap stays visible.
        if platform in OFFLINE_PLATFORMS \
                and not (gates_for(platform) & unsatisfied_gates(obj)):
            return None
        return ("validator", "revalidate")  # it proved an older one; refresh it
    # Nothing this arch has proved covers the current head: it never validated, or its
    # failure has been superseded by a fix. `port-ready` either way, which is the full
    # run -- an arch coming back from a failure has no standing claim to carry forward
    # from, even if an older `validated_sha` is still in its block.
    #
    # Offered only where a REQUIRED GATE still needs it. Coverage is gates, and an arch
    # beyond the one satisfying a gate is additive evidence that gates nothing --
    # welcome when someone asks for it, and not work the selector should invent.
    # Without this, every arch that has never touched any finished port becomes a
    # validation task: 315 of them here, ranked ahead of screening anything new.
    if gates_for(platform) & unsatisfied_gates(obj):
        return ("validator", "port-ready")
    return None


def covered_failures(obj):
    """Platforms whose failure of the current head no longer asks for a porter only
    because ANOTHER platform's validation satisfies the gates they carry, as
    [(platform, sorted gates so covered)].

    arch_task stops dispatching a porter for a standing failure once no required
    gate needs that platform. When a gate it carries was waived, a person ruled the
    platform out and there is nothing more to say. When a sibling passed instead, the
    failure is still evidence about hardware the port claims to support, and
    nothing would otherwise bring it in front of anyone before publication: the
    readiness gate asks for it to be fixed or explained (see _gate_blockers). A
    blocked platform has its explanation already."""
    head = obj.get("head_sha")
    vals = validations(obj)
    waivers = obj.get("waivers") or {}
    out = []
    for arch, blk in sorted(vals.items()):
        if blk.get("blocked") or not failure_stands(obj, blk):
            continue
        gates = gates_for(arch)
        if not gates or gates & unsatisfied_gates(obj):
            continue                    # still porter work; arch_task says so
        # A waiver on any gate this platform carries is a person's ruling about the
        # platform itself (a Windows host under a waived `windows` gate): its
        # failure needs no second explanation, even though a sibling covers the
        # other gates it carries.
        if any((waivers.get(g) or {}).get("approved_by") and g in WAIVABLE_GATES
               for g in gates):
            continue
        by_sibling = sorted(
            g for g in gates
            if any(g in gates_for(a) and b.get("state") == "completed"
                   and not b.get("blocked") and same_commit(b.get("validated_sha"), head)
                   for a, b in vals.items() if a != arch))
        if by_sibling:
            out.append((arch, by_sibling))
    return out


def platform_state(obj, platform):
    """The state this platform is IN, whether or not anything is to be done about it.

    `arch_task` answers "what now"; this answers "where is it", which the board needs
    for an arch that is finished or blocked. None means this architecture has recorded
    nothing and nothing is being asked of it -- which used to be spelled
    `awaiting-port`, a word that claimed a port was pending when often none was."""
    blk = validations(obj).get(platform) or {}
    if blk.get("state") == "completed":
        return ("completed" if same_commit(blk.get("validated_sha"), obj.get("head_sha"))
                else "revalidate")
    st = blk.get("state")
    # A failure a later commit has superseded is history, not where this arch is now.
    # Reported as whatever it is owed instead, so the board and the selector cannot
    # disagree -- one saying the arch is mid-fix while the other asks it to validate.
    if st == "validation-failed" and not failure_stands(obj, blk):
        st = None
    if st:
        return st
    task = arch_task(obj, platform)
    return task[1] if task else None


def lock_note(obj, platform, agent):
    """What a host must be told before it is handed exclusive work whose lock names
    its platform but not it, or None.

    `actionable` and `fleet` exclude a lock held by another PLATFORM. A lock held
    by another host or job of the SAME platform cannot be excluded: a round put
    down by a host that stopped looks exactly like one still running, and waiting
    it out would be a timeout takeover, which is a person's call. So the work is
    still offered, and this says what it is being offered into -- when the lock was
    taken is the one fact that helps the reader judge whether its holder is alive."""
    lock = obj.get("porting") or {}
    if (agent not in EXCLUSIVE_AGENTS or lock.get("arch") != platform
            or lock.get("holder") == lock_holder()):
        return None
    who = ("another host or job on this platform" if lock.get("holder")
           else "a host that recorded no holder id")
    return (f"work lock taken {lock.get('since')} by {who}; entering the stage "
            f"takes it over as a resume -- do not start if that one is still running")


def actionable(obj, platform):
    """Is this platform pickable by an agent on this host right now?"""
    if obj.get("on_hold"):  # project-wide postponement of a whole dependency stack
        return False
    # A decided project is not work, whatever its per-arch records say. Without this
    # a dispositioned project whose folder is still on the trunk gets offered for
    # intake again -- re-screening something already declined.
    disp = disposition_for_project(obj.get("name") or "")
    if disp and disp.get("disposition") == "skip":
        return False
    # An ABSENT record means "no host has touched this platform yet", which is what
    # `scaffold` documents ("one appears when a host first works the project"). Bailing
    # on that deadlocked every newly adopted project: the record is created by working
    # the project, and working it required the record. opencv, rmagine and the two
    # diff-surfel repos sat forked and unoffered from June because of it.
    task = arch_task(obj, platform)
    if task is None:
        return False
    # Only one arch at a time may do work that writes SHARED content -- the fork's port
    # branch for a porter, plan.md for a planner, the verdict for a reviewer. Validation
    # is exempt because it is read-only on code and writes only its own arch's record,
    # which merges -- and because it is partitioned by platform, so two hosts picking it
    # up want different records. Review has no such partition: every host reviewing a
    # project reviews the same branch and writes the same verdict.
    lock = obj.get("porting")
    if lock and lock.get("arch") != platform and task[0] in EXCLUSIVE_AGENTS:
        return False
    # deps-first ordering: wait until depended-on ports complete, on this OS
    if unmet_deps(obj, platform):
        return False
    return True


def dep_blocked(platform):
    """Projects this platform would otherwise work, held back only by a dependency.

    `next_task` returning NONE looks identical whether there is genuinely nothing to
    do or a project is waiting on a dependency nobody has adopted. That silence is
    the failure mode: deps-first ordering becomes deps-never and nothing says so."""
    out = []
    for name, obj, where in project_records():
        if obj.get("on_hold") or not writable_here(name, where):
            continue
        # Would it be pickable if the dependency cleared? Same test as actionable(),
        # minus the dependency check itself.
        disp = disposition_for_project(name)
        if disp and disp.get("disposition") == "skip":
            continue
        if arch_task(obj, platform) is None:
            continue
        report = dep_report(obj, platform)
        if report:
            out.append((name, report))
    return out


def fleet(platform):
    """Actionable work across every ref, not just this checkout.

    After a project's folder moves to its own branch, `next_task` cannot see it --
    correctly, since you cannot work a project whose files are not in your tree. But
    then nothing answers "what is out there", and work becomes invisible rather than
    merely elsewhere. This scans the refs and says which branch to check out.

    The question is about the remote, so fetch before answering it. The scan reads
    remote-tracking refs, which are only as fresh as the last fetch; orient fetches
    before it asks, but a direct `moatlib.py fleet` between orients answered from
    refs minutes stale, and on 2026-08-20 that offered faiss's review to a second
    host while linux-gfx90a's already-pushed lock acquisition sat unfetched. The
    lock protocol still refused the second entry -- this fetch narrows the window,
    it does not carry the exclusion. Offline the scan degrades to the old behavior:
    stale refs and a warning, which beats refusing to answer at all."""
    r = _git("fetch", "origin", "--prune", check=False)
    if r.returncode != 0:
        sys.stderr.write("fleet: fetch failed; answering from possibly stale "
                         "remote-tracking refs\n")
    out = []
    for name, where in sorted(all_projects().items()):
        obj, _ = project_record(name)
        if obj is None or obj.get("on_hold"):
            continue
        disp = disposition_for_project(name)
        if disp and disp.get("disposition") == "skip":
            continue
        task = arch_task(obj, platform)
        if task is None or unmet_deps(obj, platform):
            continue
        agent, state = task
        # The same exclusion `actionable` applies: porter/planner/reviewer work whose
        # lock another arch holds is not dispatchable anywhere, and naming its branch
        # here sends a checkout at a guaranteed `next: NONE`.
        lock = obj.get("porting")
        if lock and lock.get("arch") != platform and agent in EXCLUSIVE_AGENTS:
            continue
        # The branch as the remote actually spells it, so a caller can print a
        # checkout command that works even when the branch case-folds the name
        # (port/hami-core for HAMi-core). Reconstructing port/<project> does not.
        branch = (port_branch_of(name) or "") if where == "branch" else ""
        out.append({"project": name, "where": where, "state": state,
                    "stage": agent, "branch": branch,
                    "priority": float(obj.get("priority", 0)),
                    "lock": lock_note(obj, platform, agent) or ""})
    out.sort(key=lambda r: (SELECT_RANK.get(r["state"], 99), -r["priority"], r["project"]))
    return out


def next_task(platform):
    """Pick the single next project for this platform. Returns dict or None.

    Resolved, and restricted to what this checkout can actually edit. Reading the
    working tree directly offered a project its own branch had already moved past --
    colmap was screened and decided on `port/colmap` while the trunk stub still said
    unclaimed, so the trunk offered to screen it a second time and `fleet` said
    planner. Anything a branch owns is reported by `fleet` instead, with the branch
    to check out."""
    cands = []
    for name, obj, where in project_records():
        if not writable_here(name, where) or not actionable(obj, platform):
            continue
        agent, state = arch_task(obj, platform)
        cands.append((SELECT_RANK.get(state, 99), -float(obj.get("priority", 0)),
                      name, state, lock_note(obj, platform, agent)))
    if not cands:
        return None
    cands.sort(key=lambda c: c[:4])
    rank, negprio, name, state, note = cands[0]
    out = {"project": name, "state": state, "stage": STAGE_FOR_STATE[state],
           "priority": -negprio, "rank": rank}
    if note:
        out["lock"] = note
    return out


def fork_lineage_problem(obj, slug, tsv):
    """Why `slug` does not count as this project's fork, given gh's answer about it
    (`full_name<TAB>parent<TAB>source`), or None when it is a fork of the upstream."""
    want = (obj.get("upstream_url") or "").rstrip("/").split("github.com/", 1)[-1]
    want = want.removesuffix(".git").lower()
    parts = (tsv.strip("\n").split("\t") + ["", "", ""])[:3]
    lineage = {p.strip().lower() for p in parts[1:] if p.strip()}
    if not want:
        return f"the record has no upstream_url to check {slug} against"
    if not lineage:
        return f"{slug} exists but is not a GitHub fork of anything"
    if want not in lineage:
        return f"{slug} is a fork of {', '.join(sorted(lineage))}, not of {want}"
    return None


def release_awaiting_fork(org="AMD-Ecosystem", dry_run=False):
    """Advance projects whose fork has appeared.

    A project sits in `awaiting-fork` until someone with the rights creates the fork.
    That act IS the decision to take the project up -- nothing else records one, and
    nothing needs to: the fork either exists or it does not, which is checkable by
    anyone and cannot drift from whatever a document claims.

    Returns [(name, fork_url)] for the projects released.

    Resolved across refs and written across them too. Every project waiting on a fork
    now lives on its own branch, so walking the working tree reported "nothing waiting
    on a fork" while four waited -- a clean bill of health that was false, and the one
    report anyone would trust to tell them a fork had appeared. `save_record` writes the
    release without checking the branch out, which is safe here in a way it would not be
    for the selector: this advances a record, it does not hand an agent a project whose
    files are absent."""
    released = []
    for name, obj, _where in project_records():
        if project_stage(obj) != "awaiting-fork":
            continue
        fork = obj.get("fork_url") or \
            f"https://github.com/{default_fork_slug(obj, org)}"
        slug = fork.replace("https://github.com/", "")
        r = subprocess.run(
            ["gh", "api", f"repos/{slug}", "--jq",
             '[.full_name, (.parent.full_name // ""), (.source.full_name // "")] | @tsv'],
            capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace")
        if r.returncode:
            continue                       # still no fork; leave it waiting
        why = fork_lineage_problem(obj, slug, r.stdout)
        if why:
            # Creating the fork is the adoption decision, so only a fork of THIS
            # upstream may stand for it. A same-named repository made for any other
            # reason released the project for planning on nobody's decision.
            print(f"{name}: {why} -- not released; a person must confirm the fork",
                  file=sys.stderr)
            continue
        if dry_run:
            released.append((name, slug))
            continue
        # One project, one release. This used to flip N arch records to `screened`,
        # which is the same project-level fact written once per arch.
        obj["stage"] = "screened"
        obj["fork_url"] = f"https://github.com/{slug}"
        obj["updated_at"] = now_iso()
        save_record(name, obj,
                    f"{name}: fork exists, releasing for planning\n\n"
                    f"{slug} was created, which is the decision to take this "
                    f"project up.")
        released.append((name, slug))
    return released


# ---- dispositions (candidates we will NOT port, and why) -------------------

DISPOSITIONS = REPO_ROOT / "data" / "dispositions.json"
SKIP_REASONS = ["already-supported", "ported-elsewhere",
                "cant-port", "not-a-target", "duplicate",
                # licence dispositions, decided at intake (see config/licenses.toml)
                "license-blocked",   # licence bars the work outright
                # A deliberate no with no reason given. Distinct from "other", which
                # reads as a catch-all: this says the decision was made and the
                # reasoning was intentionally not recorded. The repo is public, so a
                # written reason is permanent and quotable, and a project can be
                # reconsidered later without anything to walk back.
                "declined",
                # The maintainer asked not to receive our pull requests. Their decision,
                # not ours, and the only skip reason an agent may record on its own --
                # see data/optout.json, which is the owner-scoped record this retires a
                # single adopted project against.
                "opted-out",
                "other"]
# already-supported: this upstream repo already supports ROCm/HIP, by any means
#   (CUDA path ported to HIP, or a native/designed-in backend); provenance is
#   irrelevant, what matters is that it runs on AMD.
# ported-elsewhere: AMD's ROCm/HIP support for this project (or an equivalent)
#   lives in a SEPARATE repo, fork, or effort; only use it with a found reference.


def github_repo_id(full_name):
    """GitHub's numeric repo id, which survives renames and owner transfers.
    None if the repo is unreachable -- caller must not read that as "no such repo"."""
    r = subprocess.run(["gh", "api", f"repos/{full_name}", "--jq", ".id"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    if r.returncode:
        return None
    try:
        return int(r.stdout.strip())
    except ValueError:
        return None


_TRUNK_FRESH = []      # one-element cache: did this process fetch origin/main?
_HEAD_HAS_TRUNK = []   # one-element cache: does HEAD contain origin/main?


def refresh_trunk_data():
    """Fetch origin/main once per process. True when it is current as of now.

    The opt-out and disposition registries are trunk files, and a request to stop
    reaches the trunk from whichever session recorded it. A caller about to write
    upstream must refuse when this returns False: it cannot show that the request it
    would be ignoring does not exist."""
    if not _TRUNK_FRESH:
        try:
            ok = subprocess.run(["git", "fetch", "-q", "origin", "main"],
                                cwd=str(REPO_ROOT), capture_output=True,
                                timeout=60).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        _TRUNK_FRESH.append(ok)
    return _TRUNK_FRESH[0]


def _shared_data(path):
    """Parsed contents of a trunk-owned registry under data/.

    A port branch may not change data/ and a trunk merge is not triggered by it
    (PORT_INERT), so the copy in a port-branch checkout is whatever the trunk held
    the last time the branch happened to merge -- possibly from before a maintainer
    asked us to stop. So the trunk's copy is read whenever HEAD does not already
    contain the trunk; a checkout on or ahead of the trunk reads its own file,
    which is where a new entry is written before it is pushed.

    Malformed JSON raises. Reading it as empty turned a conflict-marked file into
    "nobody opted out and nothing was declined", and the next write then replaced
    the whole registry with one entry."""
    if not _HEAD_HAS_TRUNK:
        _HEAD_HAS_TRUNK.append(subprocess.run(
            ["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"],
            cwd=str(REPO_ROOT), capture_output=True).returncode == 0)
    text = src = None
    if not _HEAD_HAS_TRUNK[0]:
        rel = path.relative_to(REPO_ROOT).as_posix()
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=str(REPO_ROOT),
                           capture_output=True)
        if r.returncode == 0:
            text, src = r.stdout.decode("utf-8"), f"origin/main:{rel}"
    if text is None:
        if not path.exists():
            return {}
        text, src = path.read_text(encoding="utf-8"), str(path)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{src} is not valid JSON ({e}); repair it before anything "
                         f"reads it as empty") from e


def load_dispositions():
    return _shared_data(DISPOSITIONS)


def save_dispositions(d):
    DISPOSITIONS.parent.mkdir(parents=True, exist_ok=True)
    with open(DISPOSITIONS, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=2, sort_keys=True)
        f.write("\n")


def get_disposition(full_name, repo_id=None):
    """A recorded decision about this repo, by name or by GitHub repo id.

    The id is what makes this survive a rename. `owner/repo` is not stable: lucebox
    was skipped in May as luce-org/lucebox-hub, was renamed, and came back through
    discovery under the new name because the key matched nothing. GitHub resolves an
    old name to the new one but not the reverse, so the only thing that closes it in
    both directions is the numeric id."""
    d = load_dispositions()
    hit = d.get(full_name.lower())
    if hit:
        return hit
    if repo_id is not None:
        for v in d.values():
            if v.get("repo_id") == repo_id:
                return v
    return None


def set_disposition(full_name, disposition, reason, note="", repo_id=None, by=None):
    if disposition == "skip" and reason not in SKIP_REASONS:
        raise ValueError(f"reason must be one of {SKIP_REASONS}")
    # Declining is a person's decision, exactly as creating the fork is. An agent
    # may carry that decision into the record, but a skip without a named decider
    # satisfies nothing -- the same rule set-not-portable and license clearances
    # already enforce.
    if disposition == "skip" and not by:
        raise ValueError(
            f"{full_name}: a skip needs --by <who decided>; an agent may write "
            f"the case but never the verdict")
    d = load_dispositions()
    if repo_id is None:
        repo_id = github_repo_id(full_name)      # best effort; None when offline
    d[full_name.lower()] = {"full_name": full_name, "disposition": disposition,
                            "reason": reason, "note": note, "decided": now_iso(),
                            "by": by, "repo_id": repo_id}
    save_dispositions(d)
    return d[full_name.lower()]


def clear_disposition(full_name):
    d = load_dispositions()
    if full_name.lower() in d:
        del d[full_name.lower()]
        save_dispositions(d)
        return True
    return False


# ---- opt-out (maintainers who asked not to receive our pull requests) -------

# Deliberately NOT a disposition, though both stop work on a repo. A disposition is
# our judgement about a project -- not a target, already supported, cannot be ported.
# An opt-out is somebody else's decision about us, and the two must not be filed under
# one word: a reader of dispositions.json is reading what we concluded, and an entry
# saying "declined" where a maintainer actually asked us to stop misreports whose
# decision it was. It is also scoped differently. A disposition is one repo, keyed by
# its numeric id; an opt-out is usually a whole owner and has to bind repos nobody has
# discovered yet, which an id cannot do.
OPTOUTS = REPO_ROOT / "data" / "optout.json"


def load_optouts():
    return _shared_data(OPTOUTS)


def save_optouts(d):
    OPTOUTS.parent.mkdir(parents=True, exist_ok=True)
    with open(OPTOUTS, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=2, sort_keys=True)
        f.write("\n")


def optout_for(full_name):
    """The opt-out covering `owner/repo`, or None.

    An owner-scoped entry covers every repo that owner has, including ones discovery
    has not reached, which is what "stop sending me these" actually means."""
    if not full_name:
        return None
    key = full_name.lower()
    d = load_optouts()
    return d.get(key) or d.get(key.split("/")[0])


def record_optout(who, source, note=""):
    """Record that `who` (an owner, or one owner/repo) asked not to receive our PRs.

    An agent MAY write this one, unlike a disposition or a licence clearance. Those
    are our judgement and need a person; this is carrying somebody else's decision
    into the record, and the only thing it can do is less work. `source` is required
    so the record says where the request was made and anyone can go read it."""
    if not source:
        raise ValueError("an opt-out needs a source: where the request was made")
    if who.count("/") > 1 or who.startswith("/") or who.endswith("/"):
        raise ValueError(f"expected an owner or owner/repo, got {who!r}")
    d = load_optouts()
    d[who.lower()] = {"who": who, "scope": "repo" if "/" in who else "owner",
                      "requested_at": now_iso(), "source": source, "note": note}
    save_optouts(d)
    return d[who.lower()]


def clear_optout(who, by):
    """Withdraw an opt-out. Requires `by`, and requires it HERE rather than only in
    optout.py, because this is the one direction that resumes contact with someone who
    asked us to stop. Every comparable control in this file refuses in the library --
    set_not_portable, approve_waiver, refuse_waiver -- so that a caller reaching past
    the command line cannot skip what the command line was enforcing. Recording an
    opt-out is the opposite and needs nobody: it can only ever cause less work."""
    if not (by or "").strip():
        raise ValueError(
            f"{who}: --by is required. Withdrawing an opt-out resumes contact with "
            f"someone who asked us to stop, so the record has to say who authorised it "
            f"-- an agent may carry that decision but never make it")
    d = load_optouts()
    if who.lower() in d:
        del d[who.lower()]
        save_optouts(d)
        return True
    return False


# ---- scaffolding -----------------------------------------------------------

def existing_claim(name):
    """Why this project is already taken, or None.

    The local working tree is not the whole picture: `port/<name>` on the remote IS
    the claim, and it is what another host has when it starts work. Checking only the
    local tree means two hosts handed the same candidate both do the full screen
    before either discovers the other.

    A remote we cannot reach returns a warning rather than None. An outage must not
    read as "nobody has this" -- that is the failure this exists to prevent."""
    if not _git("remote", check=False).stdout.strip():
        return None                       # local-only clone; nothing to contend with
    r = _git("ls-remote", "--heads", "origin", f"refs/heads/port/{name}", check=False)
    if r.returncode:
        return (f"UNVERIFIED -- could not reach the remote to check for port/{name}; "
                f"this is not a clean bill of health")
    if r.stdout.strip():
        return f"port/{name} exists on the remote"
    if _git("cat-file", "-e", f"origin/main:projects/{name}/status.json",
            check=False).returncode == 0:
        return f"projects/{name}/ already exists on the trunk"
    return None


PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def scaffold_project(full_name, upstream_url=None, default_branch="main",
                     ext_type="unknown", priority=0.0, force=False, depends_on=None,
                     name=None):
    """Adopt `owner/repo` as a MOAT project. The project is normally named after
    the repository, but `name` may differ: a release line is one project per
    upstream release (`warp-1.14`, `warp-1.15` beside the development line
    `warp`), all against the same NVIDIA/warp. Everything that needs the
    repository reads upstream_url, never the project name; the fork it guesses
    when none is recorded is the upstream repository's name in the organization
    (default_fork_slug), and a release line normally records fork_url outright."""
    # No `force` on this one. Everything else here is our own decision and a person
    # may overrule it; this is the maintainer's, and there is nobody on our side who
    # can overrule it.
    opt = optout_for(full_name)
    if opt:
        raise ValueError(
            f"{opt['who']} asked not to receive pull requests from this effort "
            f"({opt['source']}). Recorded in data/optout.json; not adoptable.")
    disp = get_disposition(full_name, github_repo_id(full_name))
    if disp and disp.get("disposition") == "skip" and not force:
        raise ValueError(
            f"{full_name} is marked skip ({disp.get('reason')}): {disp.get('note', '')}. "
            f"Use force=True / --force to adopt anyway.")
    name = name or full_name.split("/")[-1]
    if not PROJECT_NAME_RE.match(name) or name.endswith((".", ".lock")) \
            or ".." in name or not valid_ref_name(f"refs/heads/port/{name}"):
        raise ValueError(f"{name!r} cannot name a project: it has to be a path "
                         f"component and a valid `port/<name>` branch")
    if not force:
        held = existing_claim(name)
        if held:
            raise ValueError(f"{name} is already claimed: {held}. "
                             f"Use force=True / --force to adopt anyway.")
    pdir = PROJECTS / name
    pdir.mkdir(parents=True, exist_ok=True)
    if status_path(name).exists():
        raise FileExistsError(f"{status_path(name)} already exists")
    upstream_url = upstream_url or f"https://github.com/{full_name}"
    obj = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "upstream_url": upstream_url,
        "fork_url": None,
        "fork_default_branch": default_branch,
        "priority": float(priority),
        "ext_type": ext_type,
        "stage": "unclaimed",
        "adopted_at": now_iso(),
        "updated_at": now_iso(),
        "head_sha": None,
        "depends_on": list(depends_on or []),
        "porting": None,
        "waivers": {},
        # No records up front: one appears when a host first works the project.
        # An absent record already means "never validated here".
        "platforms": {},
    }
    save_status(name, obj)
    (pdir / "notes.md").write_text(f"# {name} notes\n", encoding="utf-8",
                                   newline="\n")
    return name


# ---- git sync --------------------------------------------------------------

def _git(*args, check=True, cwd=None):
    # Decoded as UTF-8 explicitly: `text=True` alone uses the locale code page, and
    # on Windows that turns a non-ASCII commit subject or path into an exception.
    return subprocess.run(["git", *args], cwd=str(cwd or REPO_ROOT),
                          capture_output=True, text=True, check=check,
                          encoding="utf-8", errors="replace")


# The merge driver command, as stored in the clone's git config. The config is
# shared by every worktree of a clone, so the command names no path: it used to be
# `python3 <absolute path of whichever checkout registered last>/utils/merge_status.py`,
# and removing that one worktree turned every status.json merge in the clone into a
# conflict. git runs a driver from the top of the working tree being merged, so
# this takes the trunk's launcher out of the object store (as the pre-push hook
# does) and lets it run the trunk's merge_status.py against that tree. It exits 1
# -- a conflict, never a silent "ours" -- when there is no trunk to read, and it
# finds `python` where a host has no `python3`.
MERGE_DRIVER = ("sh -c 'p=python3; command -v \"$p\" >/dev/null 2>&1 || p=python; "
                "t=$(git show origin/main:utils/trunk.py) || exit 1; "
                "exec \"$p\" -c \"$t\" run merge_status.py \"$@\"' "
                "moat-status %O %A %B %P")


def ensure_git_config():
    """Register the semantic status.json merge driver (idempotent). A fresh
    clone needs this for .gitattributes merge=moat-status to take effect."""
    _git("config", "merge.moat-status.name", "MOAT status.json semantic merge", check=False)
    _git("config", "merge.moat-status.driver", MERGE_DRIVER, check=False)


# Paths on the trunk whose change cannot alter how a port is done: the generated
# README, the discovery/disposition registries, and OTHER projects' records. A port
# branch may sit behind the trunk on all of these without any risk to the work.
#
# Deliberately a DENYLIST. Anything not listed here counts as substantive, so a path
# added to the repo later -- a new config file, a new skill directory -- defaults to
# "merge" rather than being silently skipped by a rule nobody remembered to update.
PORT_INERT = ("README.md", "data/")


def branch_drift(branch, base_ref="origin/main", cwd=None):
    """What has landed on the trunk that this port branch has not seen, split into
    the changes a port can feel and the ones it cannot.

    Returns (substantive, inert) as sorted path lists. Both empty means the branch
    already carries everything on the trunk."""
    base = _git("merge-base", "HEAD", base_ref, cwd=cwd, check=False).stdout.strip()
    if not base:
        return ([], [])
    out = _git("diff", "--name-only", base, base_ref, cwd=cwd, check=False).stdout
    substantive, inert = [], []
    for p in out.splitlines():
        p = p.strip()
        if not p:
            continue
        # The branch OWNS projects/<its-name>/ -- every host working this project
        # pushes to this branch, not to the trunk -- so a trunk change there is never
        # a reason to merge. It used to be classified substantive on the theory that
        # someone might push state via the trunk; the bam canary disproved that. Once
        # the project migrates, the trunk's version of that path is a DELETION, and
        # calling it substantive merged the deletion into the branch that owns it.
        if (p in PORT_INERT or p.startswith(PORT_INERT)
                or p.startswith("projects/")):
            inert.append(p)
        else:
            substantive.append(p)
    return (sorted(substantive), sorted(inert))


def branch_lessons(base_ref="origin/main"):
    """Global edits sitting on port branches: (name, paths, orphaned).

    A global edit is anything outside the branch's own `projects/<name>/` -- the
    `cuda-to-rocm` skill, an agent definition, a tool in utils/.

    On a LIVE port branch that is the CORRECT place for one. A lesson learned while
    porting is project-scoped until a person approves it, so it rides the branch and
    the port's own review is what publishes it. Lifting one to the trunk early is not
    a rescue, it is publishing an unreviewed claim to every agent: of four lessons
    written in one session, three were wrong in ways only review caught -- one
    reproduced verbatim the CMake defect it documented, one named a prebuilt rocPRIM
    library that does not exist, one stated the inverse of the rule it described.

    `orphaned` is the defect, and it is the only thing worth acting on. The port is
    FINISHED -- nothing outstanding, so its folder belongs back on the trunk and its
    branch is about to be deleted -- while a global edit on it is still absent from the
    trunk. No review is coming to carry it, so deleting the branch loses it.

    Superseded wording reads the same as new wording here, because both are lines the
    branch has and the trunk does not. Read the diff before concluding anything."""
    out = []
    for ref in _git("for-each-ref", "--format=%(refname:short)",
                    "refs/remotes/origin/port/", check=False).stdout.split():
        name = ref.split("port/", 1)[1]
        shared = _branch_shared_edits(name, ref, base_ref)
        if not shared:
            continue
        obj, _where = project_record(name)
        orphaned = obj is not None and not belongs_on_branch(obj)
        out.append((name, shared, orphaned))
    return sorted(out)


def _branch_shared_edits(name, ref, base_ref="origin/main"):
    """Paths outside `projects/<name>/` where `ref` has lines `base_ref` lacks."""
    base = _git("merge-base", ref, base_ref, check=False).stdout.strip()
    if not base:
        return []
    changed = _git("diff", "--name-only", base, ref, check=False).stdout.splitlines()
    cands = [c.strip() for c in changed
             if c.strip() and not c.startswith(f"projects/{name}/")
             and c.strip() not in ("README.md",)]
    shared = []
    for c in cands:
        d = _git("diff", base_ref, ref, "--", c, check=False).stdout.splitlines()
        if any(l.startswith("+") and not l.startswith("+++") for l in d):
            shared.append(c)
    return sorted(shared)


def branch_retirable(name, base_ref="origin/main"):
    """Whether `origin/port/<name>` holds nothing the trunk lacks: (sha, why_not).

    The branch existing is the project claim, so a finished project's branch has to
    go, and deleting it destroys whatever only it holds. Three things must be true of
    the refs as fetched: the record says nothing is outstanding, the project folder
    reached the trunk (the tip is an ancestor of it, or -- after a squash merge --
    the folder is identical on both), and the branch carries no edit to a shared
    file that the trunk does not have. `sha` is the tip that was judged, so the
    delete can be refused if the branch moved afterwards."""
    ref = f"origin/port/{name}"
    sha = _git("rev-parse", "--verify", "-q", ref, check=False).stdout.strip()
    if not sha:
        return ("", f"there is no port/{name} on the remote")
    obj, _where = project_record(name)
    if obj is None:
        return (sha, f"no record for {name} can be read")
    if obj.get("on_hold"):
        return (sha, "the project is on hold; it stays where it stands")
    if belongs_on_branch(obj):
        return (sha, "the project still has work outstanding, so the branch is its claim")
    merged = _git("merge-base", "--is-ancestor", sha, base_ref, check=False).returncode == 0
    if not merged:
        folder = f"projects/{name}"
        if not _git("ls-tree", "-d", "--name-only", base_ref, folder,
                    check=False).stdout.strip():
            return (sha, f"{folder} is not on {base_ref}: merge port/{name} first")
        if _git("diff", "--quiet", base_ref, sha, "--", folder, check=False).returncode:
            return (sha, f"{folder} differs between port/{name} and {base_ref}: "
                         f"merge port/{name} first")
        shared = _branch_shared_edits(name, sha, base_ref)
        if shared:
            return (sha, f"the branch carries edits to shared files the trunk does not "
                         f"have ({', '.join(shared[:4])}): land what is still true "
                         f"first (`moatlib.py lessons`)")
    return (sha, "")


def retire_branch(name, apply=False):
    """Delete a finished project's `port/<name>` from the remote. Message, or raises.

    Judged against a fresh fetch, and the delete is conditional on the tip that was
    judged, so a push that lands in between is not lost. Without `apply` it only
    reports."""
    r = _git("fetch", "-q", "origin", "--prune", check=False)
    if r.returncode:
        raise ValueError(f"{name}: cannot fetch origin, so cannot tell whether "
                         f"port/{name} is merged: {(r.stderr or r.stdout).strip()}")
    _PORT_BRANCH_MAP.clear()
    forget_ref(f"origin/port/{name}")
    sha, why = branch_retirable(name)
    if why:
        raise ValueError(f"{name}: port/{name} is not deleted: {why}")
    if not apply:
        return (f"{name}: port/{name} at {sha[:12]} holds nothing the trunk lacks; "
                f"`retire-branch {name} --apply` deletes it from the remote")
    r = _git("push", "-q", f"--force-with-lease=refs/heads/port/{name}:{sha}",
             "origin", f":refs/heads/port/{name}", check=False)
    if r.returncode:
        raise ValueError(f"{name}: could not delete port/{name}: "
                         f"{(r.stderr or r.stdout).strip()}")
    _git("update-ref", "-d", f"refs/remotes/origin/port/{name}", check=False)
    _PORT_BRANCH_MAP.clear()
    forget_ref(f"origin/port/{name}")
    return f"{name}: deleted port/{name} (was {sha[:12]}); its record is on the trunk"


LESSON_HEADING = re.compile(r"^## Lesson for (cuda-to-rocm|moat-porting): (.+?)\s*$", re.M)


def lesson_candidates():
    """Lessons recorded in project notes and not yet promoted: (name, skill, title).

    The skills are trunk files with one organized copy, and a port branch may not edit
    them (gate_branch_scope). A lesson learned on a port is written into that project's
    notes.md under `## Lesson for cuda-to-rocm: <title>` (or `moat-porting`), so the
    port's review reads it with the evidence beside it. A trunk session then promotes
    it into the reference where its reader would look, rewritten to fit what is already
    there, and records `Promoted to <file> in <sha>.` under the heading. That keeps the
    review that caught wrong lessons before, without each branch carrying its own copy
    of the skill."""
    out = []
    for name in sorted(all_projects()):
        path = f"projects/{name}/notes.md"
        raw = None
        if current_branch() != f"port/{name}":
            branch = port_branch_of(name)
            if branch:
                raw = _ref_read(f"origin/{branch}", path)
        if raw is None:
            p = PROJECTS / name / "notes.md"
            if p.exists():
                raw = p.read_text(encoding="utf-8", errors="replace")
        if raw is None:
            raw = _ref_read("origin/main", path)
        if not raw:
            continue
        for m in LESSON_HEADING.finditer(raw):
            end = raw.find("\n## ", m.end())
            body = raw[m.end():end if end != -1 else len(raw)]
            if "Promoted to " not in body:
                out.append((name, m.group(1), m.group(2)))
    return out


def _local_only_commits(local, ref):
    """Commits on the local branch whose CHANGE the remote ref does not have, as
    "<sha9> <subject>" strings. Empty when the local branch does not exist.

    Counted by patch-id (`git cherry`), not ancestry: a remote that was rebased,
    squashed or re-cut leaves the local ref on an old line whose shas are all absent
    from the remote while every change on it is already there."""
    if not _git("rev-parse", "--verify", "-q", f"refs/heads/{local}",
                check=False).stdout.strip():
        return []
    return [f"{sha[:9]} {subject[:60]}" for sha, _, subject in
            (ln[2:].strip().partition(" ") for ln in
             _git("cherry", "-v", ref, local, check=False).stdout.splitlines()
             if ln.startswith("+"))]


def make_worktree(name, path=None, base_ref="origin/main"):
    """Create a worktree on `port/<name>` and bring it up to the trunk. Returns the path.

    One command because the sync is the part that gets skipped. A worktree cut from a
    port branch runs whatever tooling that branch last merged, which can be days old,
    and the agent then writes records with old code against today's schema. Both of
    today's bad records came from exactly that: one wrote a stage the trunk had just
    stopped recognising, which failed the repo-wide gates and blocked every push from
    every host; the other recorded a full GPU rerun as a carry-forward because its copy
    of `set_state` still no-opped on a same-state call.

    Advice would not have prevented either -- it was advice, and I was the one skipping
    it. So there is no unsynced way to get a worktree."""
    path = Path(path) if path else (REPO_ROOT / "agent_space" / f"wt-{name}")
    if path.exists():
        raise ValueError(f"{path} already exists -- remove it or pass another --path")
    ref = f"origin/port/{name}"
    if not _git("rev-parse", "--verify", "-q", ref, check=False).stdout.strip():
        raise ValueError(f"{ref} does not exist; this project has no port branch")
    # The `-B` below force-resets an existing local port/<name> onto the remote, which
    # is what makes a worktree reproducible and is silent when the local branch holds
    # work the remote does not. That is not hypothetical: commit_and_push gives up
    # after three failed pushes and says so, leaving the work committed locally.
    #
    # Count by PATCH-ID rather than ancestry. A remote that was rebased, squashed or
    # re-cut leaves the local ref on an old line whose shas are all absent from the
    # remote while every CHANGE on it is already there; ancestry calls that 37 commits
    # at risk when the honest answer is none, and a check that cries wolf that loudly
    # is one people learn to skip. `git cherry` marks those `-` and only genuinely new
    # work `+`, and when everything is `-` the reset discards nothing and should just
    # proceed -- which is the common case.
    local = f"port/{name}"
    only_here = _local_only_commits(local, ref)
    if only_here:
        raise ValueError(
            f"{name}: {len(only_here)} commit(s) exist only on the local {local}, and "
            f"creating the worktree would reset it onto {ref} and discard them: "
            f"{'; '.join(only_here[:3])}. Push them first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    r = _git("worktree", "add", "-q", "-B", local, str(path), ref, check=False)
    if r.returncode:
        raise ValueError(f"could not create the worktree: {(r.stderr or r.stdout).strip()}")
    # Sync with THIS copy of the code, pointed at the new worktree. Running the
    # worktree's own moatlib is circular: the branch that most needs a sync is the one
    # whose syncer is too old to perform it.
    action, detail = branch_sync(apply=True, base_ref=base_ref, cwd=path)
    detail = f"{action} -- {detail}"
    # A worktree that did not sync is the thing this command exists to prevent, so it
    # is not handed back. Returning the path with a warning attached would be worse
    # than the hand-rolled version it replaces: a caller gets something that looks
    # ready, and the warning is one line above the path they are about to paste.
    if action not in ("merged", "current", "inert"):
        # Say which of the two happened. If the removal fails, "it was not created" is
        # false, the directory is still there, and the next run reports "already
        # exists" -- a different problem than the one that occurred.
        removed = _git("worktree", "remove", "--force", str(path), check=False)
        if removed.returncode:
            raise ValueError(
                f"{name}: the worktree at {path} did not sync ({detail}), and removing "
                f"it failed: {(removed.stderr or removed.stdout).strip()}. It is still "
                f"on disk and is NOT synced -- do not use it; remove it by hand.")
        raise ValueError(
            f"{name}: the worktree was not synced, so it was not created -- {detail}. "
            f"Resolve it on the branch first: `git checkout port/{name}` in a checkout "
            f"you own, merge origin/main by hand, push, then run this again.")
    return (str(path), detail)


def branch_sync(apply=False, base_ref="origin/main", cwd=None):
    """Bring a port branch up to the trunk's tooling, but only when that is worth a
    merge commit. Returns (action, detail) for the caller to print.

    Merging on every trunk push would put a merge commit on every port branch for a
    README regeneration. Merging on none of them means a port runs whatever skills
    and agent definitions existed the day its branch was cut. So: look first, and
    merge only when something a port can actually feel has moved.

    `cwd` runs this against ANOTHER checkout -- a fresh worktree -- while the merging
    is still done by THIS copy of the code. That distinction is the whole point: a
    worktree cut from a port branch carries that branch's tooling, and a branch old
    enough to need syncing is old enough that its own `branch_sync` cannot do it. The
    ffpa-attn branch predates the rule that a branch keeps its own project folder
    across a trunk merge, so its copy hit that conflict and gave up, reporting four
    files that had merged cleanly. Syncing a branch with the branch's own syncer is
    circular exactly when it matters."""
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", check=False, cwd=cwd).stdout.strip()
    if not branch.startswith("port/"):
        return ("skip", "not a port branch")
    # Only TRACKED modifications block the merge. An untracked file cannot be lost to
    # one: git refuses outright if a merge would overwrite it, and that refusal lands
    # in the conflict path below, which aborts cleanly. Treating ANY untracked file as
    # dirty instead deadlocks the case that matters most -- a file the trunk's
    # .gitignore covers but this branch's does not yet, because the merge that would
    # deliver that .gitignore entry is the merge being refused. `.moat.local` on
    # port/HEonGPU hit exactly that on 2026-08-18 and left the branch running tooling
    # from before the work-lock publish fix, so two hosts reviewed the same round.
    if _git("status", "--porcelain", "--untracked-files=no",
            check=False, cwd=cwd).stdout.strip():
        return ("dirty", "uncommitted tracked changes -- not merging; commit or stash first")
    _git("fetch", "-q", "origin", base_ref.split("/", 1)[-1], check=False, cwd=cwd)
    substantive, inert = branch_drift(branch, base_ref, cwd=cwd)
    if not substantive:
        if not inert:
            return ("current", "up to date with the trunk")
        return ("inert", f"trunk moved, nothing a port can see ({len(inert)} path(s))")
    if not apply:
        return ("would-merge", ", ".join(substantive[:4]))
    ensure_git_config()
    project = branch[len("port/"):]
    pre = _git("rev-parse", "HEAD", check=False, cwd=cwd).stdout.strip()
    own = f"projects/{project}/"
    r = _git("merge", "--no-edit", base_ref, check=False, cwd=cwd)
    if r.returncode:
        conflicted = [c.strip() for c in
                      _git("diff", "--name-only", "--diff-filter=U",
                           check=False, cwd=cwd).stdout.splitlines() if c.strip()]
        # A conflict confined to this branch's OWN project folder has a settled answer
        # and does not need a person: the branch owns that path. It happens on every
        # sync now rather than rarely -- the trunk deleted the folder when the project
        # moved here, so any branch that has edited its own state since collides with
        # that deletion. Aborting on it left five branches unable to take a trunk
        # merge at all, running tooling old enough that it could not read the very
        # records it was holding, and silently offering another project's work.
        # README.md is GENERATED, so a conflict there is not a disagreement: both
        # sides ran gen_readme against different sets of records. The trunk's board is
        # the published one and gate_readme does not judge a port branch, so the
        # trunk's version wins and the branch's own regeneration is simply dropped.
        # Left unhandled it collides on every branch that ever regenerated the board,
        # which is all of them.
        settled = [c for c in conflicted if c.startswith(own) or c == "README.md"]
        if conflicted and len(settled) == len(conflicted):
            if any(c.startswith(own) for c in conflicted):
                _git("checkout", pre, "--", own, check=False, cwd=cwd)
                _git("add", "--", own, check=False, cwd=cwd)
            if "README.md" in conflicted:
                _git("checkout", base_ref, "--", "README.md", check=False, cwd=cwd)
                _git("add", "--", "README.md", check=False, cwd=cwd)
            _git("commit", "--no-edit", "-q", check=False, cwd=cwd)
        else:
            _git("merge", "--abort", check=False, cwd=cwd)
            return ("conflict", f"merging {base_ref} conflicts outside "
                                f"{own} and README.md -- resolve by hand: "
                                f"{', '.join(conflicted[:4] or substantive[:4])}")
    # The trunk does not carry an in-flight project's folder, and a branch with no
    # commits of its own fast-forwards straight onto that absence -- which is how the
    # bam canary lost its own state to a routine sync. Whatever the merge did to this
    # branch's project, the branch's version wins.
    if _git("cat-file", "-e", f"{pre}:projects/{project}/status.json",
            check=False, cwd=cwd).returncode == 0:
        _git("checkout", pre, "--", own, check=False, cwd=cwd)
        if _git("diff", "--cached", "--name-only", check=False, cwd=cwd).stdout.strip():
            _git("commit", "-q", "-m",
                 f"{project}: keep this branch's project state across the trunk merge", cwd=cwd)
    # Push so a sibling host reuses this merge instead of making its own; the branch
    # is shared, and two independent merges of the same trunk diverge for no reason.
    #
    # Report the push rather than assuming it. A failure used to be swallowed by
    # check=False while this still returned "merged", so on 2026-08-18 a fleet sweep
    # merged 76 branches inside a throwaway worktree, had every push rejected by the
    # pre-push gates, deleted the worktree, and reported 76 successes. A merge nobody
    # else can see is not a sync, and saying otherwise is worse than failing.
    r = _git("push", "-q", "origin", branch, check=False, cwd=cwd)
    if r.returncode:
        why = (r.stderr or r.stdout or "").strip().splitlines()
        return ("unpushed", f"merged locally, push REJECTED: "
                            f"{why[-1][:120] if why else 'no output'}")
    return ("merged", ", ".join(substantive[:4]))


def branch_sync_all(apply=False, base_ref="origin/main", worktree=None):
    """Sync EVERY port branch to the trunk, not only the one checked out here.

    branch_sync is lazy and single-branch: it runs from orient, on whatever branch a
    host happens to be working. That is fine for a branch someone visits and useless
    for the eighty that nobody does, so a trunk fix reaches the fleet only as fast as
    the fleet happens to touch each branch. On 2026-08-18 that gap was measured: the
    work-lock publish fix had been on the trunk for days and 81 of 89 port branches
    still ran the tooling from before it, which is why two hosts could take the same
    review. A fleet-wide fix needs a fleet-wide sweep, run deliberately.

    One reused worktree rather than one per branch -- 89 worktree creations to change
    a few files each is a lot of disk for no isolation gain, and branch_sync already
    takes `cwd` precisely so THIS copy of the code does the merging while the checkout
    supplies the branch. A branch already checked out somewhere (this repo, another
    worktree) is reported and skipped: git will not check it out twice, and the host
    holding it syncs it through orient anyway.

    Returns a list of (branch, action, detail). Dry by default: `apply` is what
    merges and pushes."""
    _git("fetch", "-q", "origin", check=False)
    branches = []
    for line in _git("branch", "-r", "--list", "origin/port/*",
                     check=False).stdout.splitlines():
        b = line.strip()
        if not b or "->" in b:
            continue
        branches.append(b[len("origin/"):] if b.startswith("origin/") else b)

    held = set()
    for line in _git("worktree", "list", "--porcelain", check=False).stdout.splitlines():
        if line.startswith("branch "):
            held.add(line.split(None, 1)[1].strip().replace("refs/heads/", "", 1))

    wt = Path(worktree) if worktree else (REPO_ROOT / "agent_space" / "wt-branch-sync")
    made = False
    results = []
    try:
        for branch in sorted(branches):
            if branch in held:
                results.append((branch, "held", "checked out elsewhere; its host syncs it"))
                continue
            # The `-B` below resets the local branch onto the remote, in a dry run
            # too. commit_and_push leaves work committed locally when its pushes
            # fail, and a sweep then discarded it on every branch not checked out,
            # leaving it in the reflog alone. Same guard as make_worktree.
            only_here = _local_only_commits(branch, f"origin/{branch}")
            if only_here:
                results.append((branch, "local-work",
                                f"{len(only_here)} commit(s) only on the local branch "
                                f"({only_here[0]}); push them, then sweep again"))
                continue
            if not made:
                _git("worktree", "add", "--detach", "-f", str(wt), base_ref, check=False)
                made = True
            # -f because the reused worktree still has the previous branch's tree.
            r = _git("checkout", "-f", "-B", branch, f"origin/{branch}",
                     check=False, cwd=str(wt))
            if r.returncode:
                results.append((branch, "error", "could not check out"))
                continue
            try:
                results.append((branch, *branch_sync(apply=apply, base_ref=base_ref,
                                                     cwd=str(wt))))
            except Exception as e:                      # one bad branch must not end the sweep
                results.append((branch, "error", str(e).splitlines()[0][:120]))
    finally:
        if made:
            _git("worktree", "remove", "--force", str(wt), check=False)
    return results


def _onto_moved_branch(path, ours, base, theirs, branch):
    """The content to commit for `path` when the branch moved since it was read.

    `ours` was derived from `base`; the branch now holds `theirs`. A status.json
    goes through the same semantic merge a pull would give it, with ours as the
    record being written. Any other file that changed underneath has no merge
    here, and writing ours over it would drop the other host's edit."""
    def norm(text):
        return None if text is None else text.replace("\r\n", "\n")
    if norm(theirs) == norm(base) or norm(theirs) == norm(ours):
        return ours
    if path.endswith("/status.json") and theirs is not None:
        d = str(Path(__file__).resolve().parent)
        if d not in sys.path:
            sys.path.insert(0, d)
        import merge_status
        try:
            merged = merge_status.merge(json.loads(ours), json.loads(theirs),
                                        json.loads(base) if base else None)
        except (json.JSONDecodeError, TypeError, AttributeError, KeyError) as e:
            raise ValueError(f"{path}: origin/{branch} moved since it was read and "
                             f"the two records could not be merged ({e})")
        return json.dumps(merged, indent=2) + "\n"
    raise ValueError(f"{path}: origin/{branch} changed this file since it was read; "
                     f"fetch and redo the command so it starts from the current one")


def commit_to_branch(branch, files, message, retries=3):
    """Commit files onto a branch WITHOUT checking it out, and push. Returns the sha.

    Plumbing rather than checkout because the branch may be held by a worktree, and
    because switching the working tree to write one file is a large side effect for a
    small edit. This is also the shape the migration needs generally: an in-flight
    project's record lives on its own branch, and a decision recorded on the trunk has
    to reach it somehow.

    The parent used to be the local `origin/<branch>` ref as it stood, with one push
    and no retry: if another host had pushed since the last fetch the push was
    rejected and a CalledProcessError went up the stack -- for set_pr_open and
    set_fix_merged AFTER the upstream write they record had already happened, leaving
    the record behind reality. Now the branch is fetched first, the content is
    carried onto its current tip (see _onto_moved_branch), and a rejected push is
    retried a bounded number of times against the new tip."""
    import tempfile
    ref = f"origin/{branch}"

    def tip_of():
        return _git("rev-parse", "--verify", "-q", ref, check=False).stdout.strip()

    def blob(commit, path):
        r = subprocess.run(["git", "cat-file", "blob", f"{commit}:{path}"],
                           cwd=str(REPO_ROOT), capture_output=True)
        return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None

    seen = tip_of()             # what the caller's content was derived from
    if not seen:
        raise ValueError(f"{ref} does not exist")
    fd, idx = tempfile.mkstemp(prefix="moat-index-")
    os.close(fd)
    os.unlink(idx)
    env = {**os.environ, "GIT_INDEX_FILE": idx}

    def g(*args, stdin=None, check=True):
        # Bytes, not text mode: on Windows text mode turns every LF written to
        # hash-object into CRLF, so a one-line record edit rewrites the whole file.
        return subprocess.run(["git", *args], cwd=str(REPO_ROOT), env=env,
                              input=None if stdin is None else stdin.encode("utf-8"),
                              capture_output=True, check=check)

    def out(r):
        return r.stdout.decode("utf-8").strip()

    why = "no attempt was made"
    try:
        for _attempt in range(max(1, retries)):
            # Best effort: offline, the push below fails and says so.
            _git("fetch", "-q", "origin",
                 f"+refs/heads/{branch}:refs/remotes/origin/{branch}", check=False)
            tip = tip_of() or seen
            if os.path.exists(idx):
                os.unlink(idx)
            g("read-tree", tip)
            for path, content in files.items():
                if tip != seen:
                    content = _onto_moved_branch(path, content, blob(seen, path),
                                                 blob(tip, path), branch)
                h = out(g("hash-object", "-w", "--stdin", stdin=content))
                g("update-index", "--add", "--cacheinfo", f"100644,{h},{path}")
            tree = out(g("write-tree"))
            commit = out(g("commit-tree", tree, "-p", tip, "-m", message))
            r = g("push", "-q", "origin", f"{commit}:refs/heads/{branch}", check=False)
            # What this process read from the branch before the push is now history.
            # Left cached, a second record write in the same run started from the old
            # snapshot and committed it over the first: --publish recorded the
            # approval, then set_pr_open rewrote the record without it.
            forget_ref(branch, ref)
            if r.returncode == 0:
                return commit
            lines = r.stderr.decode("utf-8", "replace").strip().splitlines()
            why = lines[-1][:160] if lines else "no output"
        raise ValueError(
            f"could not push to {branch} after {max(1, retries)} attempt(s) ({why}). "
            f"NOTHING was recorded: {message!r} is not on the branch. Fix the push "
            f"(network, credentials, the pre-push gates) and run the command again")
    finally:
        if os.path.exists(idx):
            os.unlink(idx)


def _rebase_in_progress():
    for d in ("rebase-merge", "rebase-apply"):
        p = _git("rev-parse", "--git-path", d, check=False).stdout.strip()
        if p and (Path(p) if Path(p).is_absolute() else REPO_ROOT / p).exists():
            return True
    return False


def commit_and_push(paths, message, push=True, retries=3):
    """The single MOAT-repo write path: stage, commit-on-top, pull --rebase,
    push, bounded retry. Never amends, never force-pushes. No-op if none of
    `paths` changed; anything else staged in the tree is left staged."""
    ensure_git_config()
    rels = [str(Path(p)) for p in (paths if isinstance(paths, (list, tuple)) else [paths])]
    _git("add", "--", *rels)
    staged = _git("diff", "--cached", "--name-only", "--", *rels,
                  check=False).stdout.strip()
    if not staged:
        return False
    # Commit these paths and nothing else. The working tree is shared, and a bare
    # `git commit` took whatever another agent or the user had staged with it,
    # under a message about a work lock; on a port branch the branch-scope gate
    # then refused the push and the lock stayed unpublished.
    _git("commit", "-m", message, "--", *rels)
    if not push:
        return True
    # Name the remote and branch explicitly. A bare `git push` needs an upstream, and
    # a freshly created port/<name> has none -- so the first push of a new project
    # branch failed all three retries and returned False behind one stderr line, which
    # reads as a network problem rather than a branch that was never published.
    # Read fresh rather than via current_branch(), whose answer is cached for the
    # process and could predate a checkout. "HEAD" means detached, where there is no
    # branch to name and the bare push is the only sensible attempt.
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    if branch == "HEAD":
        branch = ""
    for _ in range(retries):
        # --autostash so a concurrent agent's unstaged files in the shared
        # working tree don't abort our rebase (multi-agent MOAT runs).
        # --rebase=merges keeps a local merge commit a merge. A plain rebase
        # flattens an unpushed trunk merge into a replay of every trunk commit on
        # top of the port branch, which is thousands of commits of conflicts.
        pulled = _git("pull", "--rebase=merges", "--autostash", check=False)
        if pulled.returncode != 0 and _rebase_in_progress():
            # A rebase left half done would be pushed from, or sat in, by the next
            # command. Put the branch back the way the commit left it and stop.
            _git("rebase", "--abort", check=False)
            sys.stderr.write(
                f"commit_and_push: pull --rebase of {branch or 'HEAD'} hit conflicts "
                f"and was aborted; left committed locally and NOT pushed. Merge "
                f"origin/{branch or '<branch>'} by hand, then push\n")
            return False
        r = (_git("push", "-u", "origin", branch, check=False) if branch
             else _git("push", check=False))
        if r.returncode == 0:
            return True
    sys.stderr.write(f"commit_and_push: push of {branch or 'HEAD'} failed after "
                     f"{retries} attempts; left committed locally\n")
    return False


def squash_carry_forward(name, new_sha, repo=None):
    """Advance head to a PR-prep squash, carrying every already-validated platform
    forward WITHOUT revalidation. Valid only when new_sha is a TREE-IDENTICAL
    collapse of the current validated head -- i.e. the squash combined
    already-validated commits and changed no content -- which is the case when the
    squash is done at PR-prep AFTER every platform is terminal (pr_ready). Then the
    squashed commit is known to work everywhere it already worked:
      - each platform `completed` AT THE OLD HEAD: validated_sha advanced to
        new_sha, stays completed. A completed platform whose validated_sha lags
        the old head validated some earlier tree, is owed a revalidation, and is
        reported as `stale` rather than carried;
      - each `blocked` (non-viable, e.g. Windows-unportable) platform: left UNTOUCHED
        -- never flipped from non-viable to passing, and never counted toward a
        gate, before the squash or after it (gate_satisfied ignores it too);
      - each platform whose `validation-failed` stands at the old head: the failure
        is carried to new_sha. The squash changed no content, so it fixed nothing;
        leaving failed_sha behind retired the failure and sent a validator, or
        nobody, at code that still fails there;
      - an arch left un-validated because a sibling already satisfies every gate it
        could satisfy (see pr_ready): reported as `optional`, not a problem;
      - any other (actionable) state: left as-is (you should not be squashing yet).
    REFUSES if new_sha's tree differs from the current head's tree (then the squash
    introduced unvalidated content; validate it first / use advance_head). The
    carry-forward is recorded in the shared status.json, so other hosts see the new
    sha as already-validated and do not re-run -- the force-push history rewrite is
    irrelevant to them. Returns (ok, info)."""
    obj = load_status(name)
    repo = repo or _fork_repo(name)
    new_sha = full_sha(new_sha, repo)
    old_head = obj.get("head_sha")

    def _tree(sha):
        if not sha:
            return None
        r = subprocess.run(["git", "rev-parse", f"{sha}^{{tree}}"], cwd=str(repo),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        return r.stdout.strip() if r.returncode == 0 else None

    t_old, t_new = _tree(old_head), _tree(new_sha)
    if not t_old or not t_new or t_old != t_new:
        return (False, f"not a tree-identical squash (old tree {str(t_old)[:8]} != new {str(t_new)[:8]}); "
                       f"validate the new content first / use advance_head")
    obj["head_sha"] = new_sha
    # Same tree, so the review of the old head is the review of this one.
    if same_commit(obj.get("reviewed_sha"), old_head):
        obj["reviewed_sha"] = new_sha
    vals = validations(obj)
    # Only an arch validated at the OLD HEAD proved the tree the squash preserved.
    # A completed arch whose validated_sha lags it was owed a revalidation before
    # the squash and still is -- promoting it would mark content it never ran as
    # proven -- so it neither carries forward nor counts toward a satisfied gate.
    current = {a for a, b in vals.items()
               if b.get("state") == "completed" and not b.get("blocked")
               and same_commit(b.get("validated_sha"), old_head)}
    # A gate already satisfied by some carried arch needs nothing more; an arch
    # that could only have satisfied such a gate is optional, not a blocker.
    satisfied = {g for a in current for g in gates_for(a)}
    carried, kept_blocked, skipped, optional, stale, failed = [], [], [], [], [], []
    ts = now_iso()
    for plat, blk in vals.items():
        if failure_stands({"head_sha": old_head}, blk):
            blk["failed_sha"] = new_sha
            blk["updated_at"] = ts
            failed.append(plat)
        if blk.get("blocked"):
            kept_blocked.append(plat)
        elif plat in failed:
            pass
        elif plat in current:
            _set_validated(blk, new_sha)
            blk["updated_at"] = ts
            blk["carry_forward"] = {"from": old_head, "to": new_sha, "method": "squash",
                                    "detail": "tree-identical squash of the validated "
                                              "head", "at": ts}
            carried.append(plat)
        elif blk.get("state") == "completed":
            stale.append((plat, (blk.get("validated_sha") or "?")[:8]))
        elif gates_for(plat) <= satisfied:
            optional.append((plat, blk.get("state")))
        else:
            skipped.append((plat, blk.get("state")))
    save_status(name, obj)
    return (True, {"carried": carried, "kept_blocked": kept_blocked,
                   "skipped": skipped, "optional": optional, "stale": stale,
                   "failed": failed})


def _adds_nothing_by_api(obj):
    """adds_nothing_to_upstream for a host with no fork clone, asked of GitHub.

    Most hosts that list PR candidates carry no clone, and without this every port
    whose pull request was squash-merged stayed listed as ready for a follow-up
    forever: its head is not the squash commit, so only a tree comparison shows
    the two are the same content (k2, stdgpu). True when the port branch has no
    commit upstream's default branch lacks (visionaray, whose follow-up had
    already merged), or when head_sha's tree is the tree of the commit the
    finished pull request shipped. Any failed read is False: stay listed."""
    up = (obj.get("upstream_url") or "").split("github.com/", 1)[-1].strip("/")
    fork = (obj.get("fork_url") or "").split("github.com/", 1)[-1].strip("/")
    sha, shipped = obj.get("head_sha"), obj.get("published_sha")
    if not up or not fork or not sha:
        return False
    base = obj.get("fork_default_branch") or "main"
    cmp = _gh_json("api", f"repos/{up}/compare/{base}...{fork.split('/')[0]}:{sha}")
    if cmp and cmp.get("ahead_by") == 0:
        return True
    if not shipped:
        return False
    ours = _gh_json("api", f"repos/{fork}/git/commits/{sha}")
    theirs = (_gh_json("api", f"repos/{up}/git/commits/{shipped}")
              or _gh_json("api", f"repos/{fork}/git/commits/{shipped}"))
    t1 = ((ours or {}).get("tree") or {}).get("sha")
    t2 = ((theirs or {}).get("tree") or {}).get("sha")
    return bool(t1) and t1 == t2


def adds_nothing_to_upstream(name, obj):
    """Does head_sha's tree already exist in upstream's history?

    After a merged PR the port branch can move to upstream itself: upstream lands
    its own fix for what a follow-up would have carried, and the branch is
    re-pointed by a merge whose tree is upstream's (lc0, 2026-10-20). head_sha
    then differs from published_sha while offering nothing, and only a tree
    comparison can tell. True when head_sha, or a parent with the same tree, is
    an ancestor of upstream's default branch tip.

    Needs the local fork clone and a reachable upstream; without either it
    returns False, so the follow-up stays listed rather than being hidden. A
    worktree from make_worktree has no clone of its own, so the main checkout's
    is used when this tree lacks one."""
    sha, url = obj.get("head_sha"), obj.get("upstream_url")
    repo = _fork_repo(name)
    if not (repo / ".git").exists():
        common = _git("rev-parse", "--path-format=absolute", "--git-common-dir",
                      check=False).stdout.strip()
        if common:
            repo = Path(common).parent / "projects" / name / "src"
    if not sha or not url:
        return False
    if not (repo / ".git").exists():
        return _adds_nothing_by_api(obj)
    branch = obj.get("fork_default_branch") or "main"

    def git(*args, timeout=60):
        try:
            return subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return None

    r = git("ls-remote", url, f"refs/heads/{branch}")
    tip = (r.stdout.split() or [""])[0] if r and not r.returncode else ""
    if not tip:
        return False
    have = git("cat-file", "-e", f"{tip}^{{commit}}")
    if not have or have.returncode:
        f = git("fetch", "--quiet", url, f"refs/heads/{branch}", timeout=300)
        have = git("cat-file", "-e", f"{tip}^{{commit}}")
        if not f or f.returncode or not have or have.returncode:
            return False
    trees = git("rev-parse", f"{sha}^{{tree}}")
    parents = git("rev-parse", f"{sha}^@")
    if not trees or trees.returncode or not parents or parents.returncode:
        return False
    tree = trees.stdout.strip()
    for c in [sha, *parents.stdout.split()]:
        t = git("rev-parse", f"{c}^{{tree}}")
        a = git("merge-base", "--is-ancestor", c, tip)
        if t and t.stdout.strip() == tree and a and a.returncode == 0:
            return True
    return False


def pr_ready(name):
    """Is a port ready for its next upstream PR?

    Readiness is expressed as GATES, not as a fixed platform list. Every gate in
    config/arches.toml `required` must be satisfied, and a gate is satisfied when
    ANY arch carrying that attribute is `completed` at the current head_sha. So
    gfx90a/Linux satisfies wave64, gfx1201/Windows satisfies wave32 and windows
    together, and validating gfx942 alongside gfx90a is additive evidence that
    gates nothing.

    A gate may also be satisfied by a recorded WAIVER, but only for gates listed
    `waivable` (in practice: windows) and only with maintainer approval. Agents may
    suggest a waiver; they cannot grant one, so a waiver missing `approved_by` does
    not satisfy anything.

    A gate with no completed arch and no waiver blocks. The blockers reported are
    the archs that could still satisfy it -- completing any ONE clears the gate.
    Archs documented non-viable (`blocked`) are reported separately so the PR body
    can scope its claim, and unscheduled archs (hardware gone) are never blockers.

    A finished (merged or closed) PR does not settle the question: with content
    past what it shipped, readiness describes the FOLLOW-UP -- same gates, same
    waiver rules, judged at the current head_sha (see archive_pr).

    Returns (ready, blocking, nonviable)."""
    # The freshest record, not the nearest: load_status prefers the working tree,
    # so a checkout carrying a stale trunk-era copy of this project's folder would
    # have the gate judge that copy while the enumeration around it read the
    # project's branch. project_record puts the project's own branch first.
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))

    # Checked here and not only at adoption, because an opt-out usually arrives after
    # we have already sent this owner a pull request -- that is what prompts it. This
    # is the last gate before anything reaches their repository and the one both routes
    # upstream pass through (the review PR and the publish step), so a request to stop
    # binds work already finished, not just work not yet started. `optout.py record`
    # also writes a disposition, which the next block would catch; this does not rely
    # on that having happened.
    refresh_trunk_data()      # best effort here; the publishing paths require it
    opt = optout_for(upstream_full_name(name) or "")
    if opt:
        return (False, [("opted-out",
                         f"{opt['who']} asked not to receive pull requests from this "
                         f"effort ({opt['source']})")], [])

    # A recorded disposition settles the PR question: the project was delivered as a
    # validation-only record, or set aside as already-supported / non-viable /
    # licence-blocked. Either way it is not an upstream contribution. This replaces the
    # old upstream.json `outcome` field -- both said "settled", and one file saying it
    # is enough.
    disp = get_disposition(upstream_full_name(name) or "")
    if disp and disp.get("disposition") == "skip":
        return (False, [("dispositioned",
                         f"{disp.get('reason')} (recorded in dispositions.json; "
                         f"not a PR candidate)")], [])

    # A maintained ruling settles the PR question the other way round: upstream
    # declined the merge and adopted the fork by reference, so no follow-up PR
    # re-offers what a maintainer already declined. Work continues on the port
    # branch through sync rounds (sync_branch), never a new upstream PR.
    m = obj.get("maintained")
    if m:
        return (False, [("maintained",
                         f"upstream adopted the fork by reference "
                         f"({m.get('evidence')}) -- work continues on the "
                         f"maintained port branch through sync rounds, not a "
                         f"new upstream PR")], [])

    # No upstream destination: the repository is archived or otherwise cannot
    # take a pull request. Refused here, at the gate both routes upstream pass
    # through, so the port leaves every ready-to-open list instead of waiting
    # on a PR GitHub would reject. The fork's port branch is the deliverable.
    nu = obj.get("no_upstream")
    if nu:
        return (False, [("no-upstream",
                         f"upstream cannot take a pull request "
                         f"({nu.get('evidence')}) -- the fork's port branch is "
                         f"the deliverable")], [])

    # A release line that was signed off and tagged is finished: nothing more is
    # offered on its review PR, and later upstream patch releases arrive as sync
    # rounds (fix_ready judges those). An undelivered release line falls through
    # to the ordinary gates below, which are what its in-fork review PR needs.
    rel = obj.get("release") if release_line(obj) else None
    if rel:
        return (False, [("delivered",
                         f"release {rel.get('tag')} was approved and tagged at "
                         f"{(rel.get('sha') or '?')[:12]} -- the port branch is "
                         f"frozen; later work lands through sync rounds")], [])

    pr_state = obj.get("pr_state")
    if pr_state == "open":
        return (False, [("pr-exists", "the upstream PR is already open")], [])
    if pr_state in ("merged", "closed"):
        # A finished PR is history, not a refusal: readiness then asks whether a
        # FOLLOW-UP is ready, which needs content past what the finished PR
        # shipped and a record of what that was. The finished PR itself moves
        # into pr_history when the follow-up's review PR opens (archive_pr).
        shipped = obj.get("published_sha")
        if not shipped:
            return (False, [("pr-exists",
                             f"the upstream PR is already {pr_state} and the record "
                             f"does not say what it shipped -- `utils/upstream.py "
                             f"--apply` backfills published_sha from the live PR, "
                             f"which is what makes a follow-up judgeable")], [])
        if same_commit(obj.get("head_sha"), shipped):
            return (False, [("pr-exists",
                             f"the upstream PR is already {pr_state} and the branch "
                             f"has nothing past what it shipped -- a follow-up "
                             f"starts when new reviewed commits land")], [])
        if adds_nothing_to_upstream(name, obj):
            return (False, [("pr-exists",
                             f"the upstream PR is already {pr_state} and head_sha "
                             f"{obj['head_sha'][:12]} carries upstream's own tree "
                             f"-- upstream absorbed the port, so a follow-up "
                             f"would offer nothing")], [])
        # A follow-up delta exists; the gates below judge it at head_sha exactly
        # as they judge a first PR.
    elif obj.get("pr_url"):
        return (False, [("pr-exists", "a PR is already recorded in status.json")], [])

    blocking, nonviable = _gate_blockers(name, obj)
    return (not blocking, blocking, nonviable)


def _gate_blockers(name, obj):
    """The gate core shared by pr_ready and fix_ready: the review, coverage gates,
    licence, owed surface and fork integrity, judged at the record's current
    head_sha. Returns (blocking, nonviable) with blockers deduped."""
    vals = validations(obj)
    blocking, nonviable = [], []
    waivers = obj.get("waivers") or {}

    # Review gate. The coverage gates below read only what each arch recorded, and
    # an arch verdict says nothing about review: with every gate satisfied, a port
    # whose reviewer had requested changes, or whose branch had moved since the
    # review, read as ready. Ready means reviewed, at this head.
    stage = project_stage(obj) or "unclaimed"
    if stage != "review-passed":
        blocking.append(("review", f"stage is {stage}, not review-passed -- the "
                                   f"reviewer has not passed this port"))
    elif review_stale(obj):
        blocking.append(("review",
                         f"the review passed at {obj['reviewed_sha'][:12]} and "
                         f"head_sha is {obj['head_sha'][:12]} -- the commits since "
                         f"are unreviewed (`set-state <name> <platform> reviewing`, "
                         f"then the verdict)"))

    for gate in REQUIRED_GATES:
        archs = [a for a in vals if gate in gates_for(a)]
        w = waivers.get(gate)
        # Satisfied by evidence at the current head, or by an approved waiver. One
        # definition, shared with arch_task, so the gate that dispatches a validation
        # and the gate that clears the PR cannot disagree.
        if gate_satisfied(obj, gate):
            if w and w.get("approved_by"):
                nonviable.append(f"{gate} (waived by {w['approved_by']})")
            else:
                nonviable.extend(a for a in archs
                                 if vals[a].get("state") != "completed" and vals[a].get("blocked"))
            continue
        if w and w.get("refused_by"):
            blocking.append((gate, f"waiver REFUSED by {w['refused_by']} -- "
                                   f"{(w.get('refused_note') or '')[:120]}"))
            continue
        if w and not w.get("approved_by"):
            blocking.append((gate, "waiver suggested but not approved by a maintainer"))
            continue
        candidates = [(a, vals[a].get("state")) for a in archs
                      if not vals[a].get("blocked")]
        if candidates:
            blocking.extend(candidates)   # completing any ONE clears the gate
        elif archs:
            # Every arch that tried has a documented reason it cannot: no evidence
            # can exist, so the correct move is a waiver request or a scoped claim.
            blocking.append((gate, "no viable arch can satisfy this gate"))
            nonviable.extend(a for a in archs if vals[a].get("blocked"))
        else:
            # Nothing has TRIED. That is not the same as "cannot": the remedy is a
            # validation on a host carrying the attribute, not a waiver.
            blocking.append((gate, "no arch has attempted this gate yet -- validate "
                                   f"on a host with the {gate} attribute"))

    # A failure of this head that a sibling platform's pass has covered. The selector
    # no longer sends a porter after it, so this is the one place it is put in front
    # of whoever is about to publish: fix it, or say why the port ships with it.
    for arch, gates in covered_failures(obj):
        blocking.append(
            ("standing-failure",
             f"{arch} failed this head and {', '.join(gates)} is satisfied by another "
             f"platform, so nothing is asking for a fix. Fix it, or record why the "
             f"port ships with it: `moatlib.py set-blocked {name} {arch} '<reason>'` "
             f"(it is then listed as non-viable for the PR body)"))

    # Licence gate. Here rather than only in the publisher so that EVERY route to an
    # upstream PR passes it, whoever is doing the opening. Judged on the same record
    # as the gates above, not re-resolved through load_status's working-tree-first
    # order, so a stale local copy cannot shadow a clearance recorded on the branch.
    lic_ok, lic_why = license_gate(name, obj)
    if not lic_ok:
        blocking.append(("license", lic_why))

    # Surface accounting: work recorded as owed (in scope, not yet done) blocks the
    # PR until it is covered or a person rules it out of scope. Read from wherever
    # the project's folder lives, like the record above: pr_ready is meant to run
    # from a trunk checkout, where an in-flight project's surface.json is not in
    # the tree, and reading only the tree made owed work block nothing there.
    try:
        sys.path.insert(0, str(TOOLS_ROOT / "utils"))
        import surface as _surface
        owed = _surface.owed_in(project_file(name, "surface.json"))
        for cid, why in owed.items():
            blocking.append(("surface-owed", f"{cid} is still owed: {(why or '')[:120]}"))
    except Exception as e:  # never let the accounting helper hide the real gates
        blocking.append(("surface-owed", f"could not read owed surface items: {e}"))

    # Integrity gate: the validated content must be COMMITTED. A fork with
    # uncommitted tracked source/build edits means a validation built against local
    # edits that are NOT in the branch -- the upstream PR would be unbuildable (the
    # baspacho/arrayfire 2026-06 gaps). Block the PR until the working tree is clean.
    dirty = uncommitted_source_files(name)
    if dirty:
        listed = ", ".join(p for _, p in dirty[:6]) + (" ..." if len(dirty) > 6 else "")
        blocking.append(("fork-uncommitted", f"{len(dirty)} uncommitted source/build file(s): {listed}"))

    # An arch that could satisfy several unsatisfied gates would otherwise be listed
    # once per gate; report each blocker once.
    seen, deduped = set(), []
    for item in blocking:
        if item not in seen:
            seen.add(item); deduped.append(item)
    return (deduped, sorted(set(nonviable)))


def fix_ready(name):
    """Is a staged fix or sync round ready for its fork review PR and merge?

    The same bar as pr_ready -- every required gate satisfied at the current
    head_sha (the staging tip, under a round), licence standing, fork clean --
    with the PR-existence check inverted: the round's precondition is an OPEN
    upstream PR (fix rounds) or a standing maintained ruling (sync rounds), not
    a blocker. For a fix round the opt-out check binds exactly as it does for a
    first submission: a fix push is a new arrival in someone's repository. A sync
    round writes only to our fork and says nothing upstream, so an opt-out does
    not hold it back: a maintainer who wants no pull requests from us (GPUMD)
    still gets a fork that keeps up with their main.

    Returns (ready, blocking, nonviable) like pr_ready."""
    obj, _where = project_record(name)
    if obj is None:
        raise FileNotFoundError(str(status_path(name)))
    refresh_trunk_data()      # best effort here; the publishing paths require it
    fix = obj.get("fix")
    sync = bool(fix and fix.get("kind") == "sync")
    opt = None if sync else optout_for(upstream_full_name(name) or "")
    if opt:
        return (False, [("opted-out",
                         f"{opt['who']} asked not to receive pull requests from this "
                         f"effort ({opt['source']})")], [])
    if sync:
        if not (obj.get("maintained") or release_delivered(obj)):
            return (False, [("not-maintained",
                             "a sync round needs a standing maintained ruling "
                             "(set-maintained) or a delivered release line; "
                             "this one has neither")], [])
    elif obj.get("pr_state") != "open":
        return (False, [("no-open-pr", "fix rounds exist only while an upstream PR "
                                       "is open; a maintained fork syncs through "
                                       "sync-branch")], [])
    if not fix:
        return (False, [("no-fix-round", "no staging branch recorded "
                                         "(moatlib.py fix-branch, or sync-branch "
                                         "for a maintained fork)")], [])
    if not obj.get("published_sha"):
        return (False, [("no-published-sha", "the record does not say what the open "
                                             "PR shows")], [])
    if same_commit(obj.get("head_sha"), obj.get("published_sha")):
        return (False, [("no-delta", f"head_sha equals published_sha "
                                     f"({(obj.get('head_sha') or '?')[:12]}) -- "
                                     f"nothing is staged")], [])
    blocking, nonviable = _gate_blockers(name, obj)
    return (not blocking, blocking, nonviable)


def record_tokens(name, tokens, source=None):
    """Append a token-usage record to projects/<name>/stats.jsonl. `tokens` is an
    agent output-token count for a unit of work when its harness reports one;
    `source` labels the role and harness that produced it. statlib sums these as the
    project's token total. Approximate by nature (output tokens, not full context) --
    statlib always reports tokens as approx=True."""
    rec = {"kind": "tokens", "ts": now_iso(), "tokens": int(tokens)}
    if source:
        rec["source"] = source
    p = PROJECTS / name / "stats.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def commit_project(name, message, extra_paths=()):
    """Commit a project's control-plane artifacts together: status.json,
    notes.md, plan.md, stats.jsonl, surface.json, deferred.json and any
    notes-*.md (whichever exist), plus any extra_paths. surface.json is here
    because it is judged by a gate: left uncommitted it fails the check on the next
    push, from whichever host makes it. notes-*.md is here because the moat-porting
    skill has agents move old rounds into notes-archive.md, and a file this command
    did not stage stayed uncommitted while notes.md lost the text.
    Agents call
    this for every state transition so the per-phase telemetry in stats.jsonl
    (compile/test wall-clock etc., written by timeit.sh -- provenance of the endeavor)
    is persisted WITH the transition and never accumulates uncommitted in the
    shared working tree. Prefer this over commit_and_push for project transitions."""
    paths = [f"projects/{name}/{fn}" for fn in
             ("status.json", "notes.md", "plan.md", "stats.jsonl", "surface.json",
              "deferred.json")
             if (PROJECTS / name / fn).exists()]
    paths.extend(f"projects/{name}/{p.name}"
                 for p in sorted((PROJECTS / name).glob("notes-*.md")) if p.is_file())
    paths.extend(str(p) for p in extra_paths)
    return commit_and_push(paths, message)


# ---- CLI -------------------------------------------------------------------

def _print_json(obj):
    json.dump(obj, sys.stdout, indent=2)
    sys.stdout.write("\n")


def main(argv=None):
    """Run the CLI. A refusal is an answer, not a crash.

    Every guard in this file refuses by raising, and with no handler each refusal
    reached the caller as a Python traceback whose last line was the message. An
    agent reading that sees a tool that broke, not a tool that said no. So the
    refusal is printed as one line and the exit status is 1; set MOAT_TRACEBACK=1
    to get the traceback when the refusal itself is what needs debugging."""
    try:
        return _main(argv)
    except (ValueError, RuntimeError, FileNotFoundError,
            subprocess.CalledProcessError) as e:
        if os.environ.get("MOAT_TRACEBACK"):
            raise
        if isinstance(e, FileNotFoundError):
            why = f"no such record or file: {e.filename or e}"
        elif isinstance(e, subprocess.CalledProcessError):
            err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) \
                else (e.stderr or "")
            cmd = " ".join(str(c) for c in e.cmd) if isinstance(e.cmd, (list, tuple)) \
                else str(e.cmd)
            why = f"`{cmd[:120]}` failed ({e.returncode}): {err.strip() or 'no output'}"
        else:
            why = str(e)
        print(f"moatlib: {' '.join(why.split())}", file=sys.stderr)
        return 1


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="moatlib")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scaffold", help="create projects/<name>/{status.json,notes.md}")
    s.add_argument("full_name")
    s.add_argument("--url")
    s.add_argument("--branch", default="main")
    # Free-form, matching the schema. The three canonical values drive Strategy A vs B,
    # but the field records what the build IS, and reality includes pccm-codegen,
    # rust-cc-cuda, cmake-cupy-plugin and makefile -- all already in use. The schema was
    # widened for exactly this and the flag was not, so scaffolding spconv failed on the
    # value its own analysis had recorded.
    s.add_argument("--ext", default="unknown", metavar="TYPE")
    s.add_argument("--priority", type=float, default=0.0)
    s.add_argument("--force", action="store_true", help="adopt even if marked skip")
    s.add_argument("--deps", nargs="*", default=[], help="MOAT project name(s) this depends on")
    s.add_argument("--name", help="project name when it differs from the repository "
                                  "name (a release line: --name warp-1.14 NVIDIA/warp)")

    s = sub.add_parser("next-task", help="print next actionable project for a platform")
    s.add_argument("platform", help="<os>-<gfx>, e.g. linux-gfx90a")

    s = sub.add_parser("set-state")
    s.add_argument("name")
    s.add_argument("platform", help="<os>-<gfx>, e.g. linux-gfx90a")
    s.add_argument("new_state")
    s.add_argument("--agent")
    s.add_argument("--sha", help="the fork commit that was built and run, when it was "
                                 "not built in projects/<name>/src; must be head_sha")
    s.add_argument("--gate", choices=list(CONTENT_GATES),
                   help="with validation-failed: the build and the GPU run "
                        "PASSED at this head and this content check is what failed "
                        "(missing ROCm build documentation, or a jargon hit). The "
                        "pass is kept: after a fix that cannot change compiled "
                        "output, check the gap is closed and `carry-forward` the "
                        "platform instead of rerunning the GPU. Never use it when "
                        "the GPU run did not pass")

    s = sub.add_parser("set-blocked",
                       help="record that an arch cannot run this, or clear that record")
    s.add_argument("name")
    s.add_argument("platform", help="<os>-<gfx>, e.g. linux-gfx90a")
    s.add_argument("reason", nargs="?")
    s.add_argument("--clear", action="store_true",
                   help="resume: this arch is not blocked after all")

    s = sub.add_parser("worktree",
                       help="create a worktree on a project's port branch, synced to the trunk")
    s.add_argument("name")
    s.add_argument("--path", help="where to put it (default agent_space/wt-<name>)")

    sub.add_parser("stalled", help="projects every architecture gave up on, before "
                                   "review, and reviewed projects with a gate nothing "
                                   "can be sent to satisfy")

    sub.add_parser("misplaced", help="projects whose folder is not where their state says")

    s = sub.add_parser("retire-branch",
                       help="delete a finished project's port/<name> from the remote, "
                            "only when it holds nothing the trunk lacks")
    s.add_argument("name")
    s.add_argument("--apply", action="store_true",
                   help="delete it (default: report whether it could be)")

    s = sub.add_parser("lessons",
                       help="lessons in project notes awaiting promotion to a skill, and "
                            "old skill edits stranded on finished port branches")
    s.add_argument("--pending", action="store_true",
                   help="also list old skill/tooling edits on live port branches")

    sub.add_parser("waivers", help="gate waivers suggested but not yet approved")

    s = sub.add_parser("suggest-waiver",
                       help="record the case for waiving a gate (an agent may; it satisfies nothing)")
    s.add_argument("name")
    s.add_argument("gate")
    s.add_argument("--reason", required=True, help="the obstacle, in checkable detail")

    s = sub.add_parser("refuse-waiver",
                       help="a maintainer declining a suggested waiver, saying what to do instead")
    s.add_argument("name")
    s.add_argument("gate")
    s.add_argument("--by", required=True, help="who decided; never an agent")
    s.add_argument("--note", required=True, help="what to investigate instead")

    s = sub.add_parser("approve-waiver",
                       help="a maintainer approving a suggested waiver, which is what makes it count")
    s.add_argument("name")
    s.add_argument("gate")
    s.add_argument("--by", required=True, help="who approved; never an agent")
    s.add_argument("--reason", help="required only when nothing was suggested first")

    s = sub.add_parser("set-not-portable",
                       help="record a person's verdict that this codebase cannot be ported")
    s.add_argument("name")
    s.add_argument("--reason", help="why, in a sentence someone else can check")
    s.add_argument("--by", help="who decided; required, and never an agent")
    s.add_argument("--clear", action="store_true",
                   help="lift the verdict and return the project to planned")

    s = sub.add_parser("port-lock", help="show, take over, or release a project's fork-write lock")
    s.add_argument("name")
    s.add_argument("--take", metavar="ARCH", help="take the lock for ARCH (a person's decision)")
    s.add_argument("--release", action="store_true", help="release it (e.g. an agent stopped mid-port)")

    s = sub.add_parser("set-hold", help="postpone a whole project (selector skips it on every platform); off resumes it")
    s.add_argument("name")
    s.add_argument("on_off", choices=["on", "off"])
    s.add_argument("--reason")

    s = sub.add_parser("set-ext-type",
                       help="record the project's build type (cmake, "
                            "torch-extension, meson, ...); the planner's finding")
    s.add_argument("name")
    s.add_argument("ext_type")

    s = sub.add_parser("advance-head")
    s.add_argument("name")
    s.add_argument("sha")

    s = sub.add_parser("carry-forward",
                       help="carry a platform's validation forward across a behavior-preserving change")
    s.add_argument("name")
    s.add_argument("platform")
    s.add_argument("sha")
    s.add_argument("method", choices=["source-class", "binary-equiv"])
    s.add_argument("detail")
    s.add_argument("--host-checked", action="store_true",
                   help="binary-equiv over a delta the classifier calls mixed: state "
                        "that you read it and its host-side code and data are "
                        "unchanged, or not built, on this platform")

    s = sub.add_parser("classify",
                       help="classify a fork delta: doc-only/comment-only/rename-only/mixed")
    s.add_argument("name")
    s.add_argument("old_sha")
    s.add_argument("new_sha")

    s = sub.add_parser("commit-project",
                       help="commit a project's status/notes/plan/stats together (telemetry-safe)")
    s.add_argument("name")
    s.add_argument("message")

    s = sub.add_parser("record-tokens", help="append a token-usage record to a project's stats.jsonl")
    s.add_argument("name")
    s.add_argument("tokens", type=int)
    s.add_argument("source", nargs="?", default=None)

    s = sub.add_parser("pr-ready", help="check PR readiness: every required gate satisfied by a completed arch or an approved waiver")
    s.add_argument("name")

    si = sub.add_parser("set-intake", help="record intake's recommendation (not a decision)")
    si.add_argument("name")
    si.add_argument("verdict", choices=list(INTAKE_VERDICTS))
    si.add_argument("--summary", required=True, help="one line for the queue table")
    si.add_argument("--reason", choices=SKIP_REASONS, help="required when declining")
    si.add_argument("--duplicate", help="existing AMD/ROCm effort, or 'none'")
    si.add_argument("--viable", choices=["yes", "no", "unknown"])
    s = sub.add_parser("record-license-clearance",
                       help="record a person's decision to allow a tier 3/4 project upstream")
    s.add_argument("name")
    s.add_argument("--by", required=True, help="who approved it (never an agent)")
    s.add_argument("--note", help="scope or conditions of the approval")

    s = sub.add_parser("set-license-spdx",
                       help="record or correct the project's licence (SPDX id) as read "
                            "from the repository, with the licence file as evidence")
    s.add_argument("name")
    s.add_argument("spdx")
    s.add_argument("--evidence", required=True, help="URL of the licence file")

    s = sub.add_parser("license-gate", help="may this port be offered upstream on licence grounds?")
    s.add_argument("name")

    s = sub.add_parser("set-review-pr", help="record the fork review PR where the port is approved")
    s.add_argument("name")
    s.add_argument("url", nargs="?")
    s.add_argument("--clear", action="store_true",
                   help="retract a recorded review PR; always allowed")

    s = sub.add_parser("record-pr-approval",
                       help="snapshot the approval standing on the fork review PR")
    s.add_argument("name")
    s.add_argument("--review-pr", help="review PR URL, if status.json has none yet")

    s = sub.add_parser("pr-approval", help="does a standing approval still cover what we would publish now?")
    s.add_argument("name")
    s.add_argument("--offline", action="store_true",
                   help="check the recorded snapshot only, without re-reading GitHub")

    s = sub.add_parser("pr-commands",
                       help="audit every /moat command on the review PR; nonzero if any blocks publishing")
    s.add_argument("name")

    s = sub.add_parser("pr-candidates",
                       help="list projects whose upstream PR is ready to open (honors recorded dispositions; "
                            "use this instead of scanning raw state==completed)")
    s.add_argument("--freshness", action="store_true",
                   help="also ask GitHub whether each can be sent as it stands: "
                        "upstream moved past the port's base, an unmerged "
                        "dependency port, an archived upstream (read-only, slower)")

    s = sub.add_parser("audit-commits", help="report fork commits that break the commit-message rules")
    s.add_argument("name", nargs="?")
    s = sub.add_parser("audit-clean", help="report forks with uncommitted tracked source/build edits (integrity-gap fingerprint)")
    s.add_argument("name", nargs="?", default=None, help="one project, or omit to scan every fork")

    s = sub.add_parser("set-pr-open",
                       help="record an upstream PR the record does not know (recovery "
                            "only: upstream.py --publish records the PR it opens)")
    s.add_argument("name")
    s.add_argument("pr_url")
    s.add_argument("pr_number", type=int)

    s = sub.add_parser("fix-branch",
                       help="establish or report the staging branch for a fix round "
                            "on an open upstream PR")
    s.add_argument("name")

    s = sub.add_parser("accept-pr-head",
                       help="record a person's ruling that a push to the open PR's "
                            "branch from outside this flow (a maintainer's merge) is "
                            "accepted; the next fix round starts from it")
    s.add_argument("name")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--note")

    s = sub.add_parser("accept-squash",
                       help="record a person's ruling that upstream squash-merged the "
                            "finished PR: the squash commit, verified tree-identical to "
                            "the published tip, becomes the follow-up baseline")
    s.add_argument("name")
    s.add_argument("sha", help="the squash commit on upstream's base branch")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--note")

    s = sub.add_parser("set-fix-review-pr",
                       help="record the fork review PR where the staged fix delta is approved")
    s.add_argument("name")
    s.add_argument("url", nargs="?")
    s.add_argument("--clear", action="store_true",
                   help="retract a recorded fix review PR; always allowed")

    s = sub.add_parser("fix-ready",
                       help="check a staged fix round: every required gate satisfied at the staging tip")
    s.add_argument("name")

    s = sub.add_parser("protect-fork",
                       help="install the fork pre-push hook that refuses pushes to an open PR's branch")
    s.add_argument("name", nargs="?", default=None,
                   help="one project, or omit to protect every local fork clone")

    s = sub.add_parser("set-fix-merged",
                       help="record a fix round the trusted merge path already pushed "
                            "(recovery only; it authorises nothing)")
    s.add_argument("name")
    s.add_argument("new_published_sha")

    s = sub.add_parser("abandon-fix",
                       help="a person's ruling that the staged fix round will never "
                            "merge: clear it and return head_sha to its base")
    s.add_argument("name")
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)

    s = sub.add_parser("archive-pr",
                       help="move a finished (merged/closed) upstream PR into "
                            "pr_history, opening the record for a follow-up round "
                            "(the follow-up review flow runs this; by hand it is "
                            "recovery)")
    s.add_argument("name")

    s = sub.add_parser("pr-state",
                       help="a project's recorded upstream PR state, from whichever ref holds it")
    s.add_argument("name")
    s.add_argument("--refresh", action="store_true",
                   help="fetch the project's refs first (the fork pre-push hook does)")

    s = sub.add_parser("set-maintained",
                       help="record a person's ruling that upstream adopted the fork "
                            "by reference: the PR closed unmerged and upstream points "
                            "its users at the port branch, which is now a long-lived "
                            "deliverable kept current through sync rounds")
    s.add_argument("name")
    s.add_argument("--evidence",
                   help="where upstream says so (README section, closing comment URL)")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--note")
    s.add_argument("--clear", action="store_true",
                   help="withdraw the ruling (upstream merged after all)")

    s = sub.add_parser("set-no-upstream",
                       help="record a person's ruling that upstream cannot take a "
                            "pull request (archived, read-only): pr_ready refuses "
                            "and the fork's port branch is the deliverable")
    s.add_argument("name")
    s.add_argument("--evidence",
                   help="where it can be checked (the archived upstream's URL)")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--note")
    s.add_argument("--clear", action="store_true",
                   help="withdraw the ruling (upstream takes pull requests again)")

    s = sub.add_parser("set-pr-landed-via",
                       help="record a person's ruling that the recorded upstream PR "
                            "closed unmerged because its work merged through "
                            "another PR (URL) in the same repository; verified live")
    s.add_argument("name")
    s.add_argument("url")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--note")
    s.add_argument("--content-differs", action="store_true",
                   help="the merged PR does not carry our commits as they were; a "
                        "person asserts the work landed rewritten")

    s = sub.add_parser("set-landed-split",
                       help="record a person's ruling that the port landed upstream "
                            "as several merged PRs (each verified live) and no "
                            "single PR of ours was recorded")
    s.add_argument("name")
    s.add_argument("urls", nargs="+")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--note")

    s = sub.add_parser("set-upstream-url",
                       help="record a person's ruling that the upstream repository "
                            "was renamed or transferred to URL; refused unless URL "
                            "is the canonical name of the recorded repository id")
    s.add_argument("name")
    s.add_argument("url")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--reason")

    s = sub.add_parser("set-fork-url",
                       help="record a person's ruling that the port lives in an "
                            "existing repository (URL) instead of an organization "
                            "fork; the port branch must already exist there")
    s.add_argument("name")
    s.add_argument("url")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--reason")

    s = sub.add_parser("set-upstream-tag",
                       help="record a person's ruling that a release line's pristine "
                            "mirror copies upstream TAG (for upstreams that release "
                            "only as tags); moving it later must fast-forward")
    s.add_argument("name")
    s.add_argument("tag")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--reason")

    s = sub.add_parser("set-base-branch",
                       help="record a person's ruling that the upstream PR targets "
                            "BRANCH (sets fork_default_branch; the branch must "
                            "already exist on the fork)")
    s.add_argument("name")
    s.add_argument("branch")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--reason")

    s = sub.add_parser("set-fork-branch",
                       help="record a person's ruling that the port lives on fork "
                            "branch BRANCH instead of moat-port (a release line's "
                            "release/<version>.amd<rev>)")
    s.add_argument("name")
    s.add_argument("branch")
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--reason")

    s = sub.add_parser("record-rocm-validation",
                       help="a delivered release line's released commit passed "
                            "validation on this platform under another ROCm minor")
    s.add_argument("name")
    s.add_argument("platform")
    s.add_argument("--rocm", required=True, help="ROCm minor, e.g. 10.3")
    s.add_argument("--sha", required=True, help="the released commit")
    s.add_argument("--evidence", required=True,
                   help="where the commands and counts are recorded (notes section)")

    s = sub.add_parser("approve-rocm-assets",
                       help="record a person's approval of a ROCm build's release "
                            "files (name=sha256) for a delivered release line")
    s.add_argument("name")
    s.add_argument("--rocm", required=True, help="ROCm minor, e.g. 10.3")
    s.add_argument("--asset", action="append", default=[],
                   help="<file name>=<sha256> (repeatable)")
    s.add_argument("--by", help="who approved; required, never defaulted")

    s = sub.add_parser("set-delivery",
                       help="record a person's ruling on how the port is delivered "
                            "when not as an upstream PR: fork-release makes it a "
                            "release line (in-fork review PR, then tag and freeze "
                            "through upstream.py --finish-release)")
    s.add_argument("name")
    s.add_argument("mode", nargs="?", choices=DELIVERY_MODES)
    s.add_argument("--by", help="who ruled it; required, never defaulted")
    s.add_argument("--tag-format",
                   help="release tag built from {version}, {rev}, {name}, {branch} "
                        "(default " + DEFAULT_RELEASE_TAG_FORMAT.replace("%", "%%")
                        + "; version and rev come from a fork_branch ending in "
                          "<version>.amd<rev>)")
    s.add_argument("--reason")
    s.add_argument("--clear", action="store_true",
                   help="withdraw the ruling (refused once the line is delivered)")

    s = sub.add_parser("mirror-branch",
                       help="create or fast-forward the fork's pristine copy of "
                            "upstream's fork_default_branch (refuses anything but a "
                            "fast-forward), and create the port branch from it if "
                            "absent")
    s.add_argument("name")
    s.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("sync-branch",
                       help="establish the staging branch for a sync round on a "
                            "maintained fork: absorb upstream's advance, then the "
                            "normal porter/reviewer/validator cycle and approved merge")
    s.add_argument("name")

    s = sub.add_parser("set-pr-merged", help="record that the upstream PR merged")
    s.add_argument("name")

    s = sub.add_parser("set-pr-closed", help="record that the upstream PR closed without merging")
    s.add_argument("name")
    s.add_argument("--note", help="why it closed (withdrawn, rejected, superseded)")

    s = sub.add_parser("squash-carry-forward",
                       help="advance head to a tree-identical PR-prep squash, carrying validated platforms forward (no revalidation)")
    s.add_argument("name")
    s.add_argument("new_sha")

    rf = sub.add_parser("release-forks",
                        help="advance awaiting-fork projects whose fork now exists")
    rf.add_argument("--dry-run", action="store_true")
    fl = sub.add_parser("fleet", help="actionable work across all refs, not just this checkout")
    fl.add_argument("platform")
    db = sub.add_parser("dep-blocked",
                        help="projects held back only by a dependency, and why")
    db.add_argument("platform")
    bs = sub.add_parser("branch-sync",
                        help="merge the trunk into this port branch, but only if "
                             "something a port can feel has changed there")
    bs.add_argument("--apply", action="store_true")
    bs.add_argument("--all", action="store_true",
                    help="sweep every port branch, not just the one checked out here")
    s = sub.add_parser("validate")
    s.add_argument("name")
    s = sub.add_parser("show")
    s.add_argument("name")
    sub.add_parser("projects",
                   help="every project MOAT knows and where its record lives "
                        "(a project's own branch outranks this checkout)")

    s = sub.add_parser("set-deps", help="record the MOAT projects a project depends on")
    s.add_argument("name")
    s.add_argument("deps", nargs="*")

    sub.add_parser("deps", help="print inter-project dependencies and what is blocked on them")
    sub.add_parser("dep-doc-gaps",
                   help="dependency providers whose notes.md lacks the required "
                        "'## Install as a dependency' section")

    args = ap.parse_args(argv)

    if args.cmd == "scaffold":
        name = scaffold_project(args.full_name, args.url, args.branch, args.ext,
                                args.priority, args.force, args.deps, name=args.name)
        print(f"scaffolded projects/{name}" + (f" (depends_on={args.deps})" if args.deps else ""))
    elif args.cmd == "next-task":
        t = next_task(args.platform)
        if t is None:
            print("NONE")
            return 0
        _print_json(t)
        if t.get("lock"):
            print(f"WARNING {t['project']}: {t['lock']}", file=sys.stderr)
    elif args.cmd == "set-state":
        set_state(args.name, args.platform, args.new_state, agent=args.agent,
                  sha=args.sha, gate=args.gate)
        print(f"{args.name}/{args.platform} -> {args.new_state}"
              + (f" ({args.gate} gate)" if args.gate else ""))
    elif args.cmd == "set-blocked":
        if args.clear:
            # The reason is not carried forward: it described a state of affairs that
            # someone has just decided is over. Its home is the project's notes.md,
            # where the next porter reads it, and clearing here without recording it
            # there loses the diagnosis.
            set_blocked(args.name, args.platform, False)
            print(f"{args.name}/{args.platform} unblocked")
        elif not args.reason:
            print("set-blocked: a reason is required (or pass --clear)", file=sys.stderr)
            return 1
        else:
            set_blocked(args.name, args.platform, True, args.reason)
            print(f"{args.name}/{args.platform} blocked: {args.reason}")
    elif args.cmd == "worktree":
        path, detail = make_worktree(args.name, args.path)
        print(path)
        print(f"   trunk sync: {detail}", file=sys.stderr)
    elif args.cmd == "stalled":
        rows = [(n, o) for n, o, _w in project_records() if stalled(o)]
        for n, o in sorted(rows):
            why = next((b.get("blocked_reason") or "" for b in validations(o).values()
                        if b.get("blocked")), "")
            print(f"{n}\t{project_stage(o)}\t{why[:100]}")
        if rows:
            print(f"-- {len(rows)} project(s) waiting on a person: continue on other "
                  f"hardware, or `set-not-portable <name> --reason ... --by <who>`",
                  file=sys.stderr)
        roster = known_platforms()
        gaps = [(n, g, why) for n, o, _w in project_records()
                for g, why in gate_gaps(o, roster)]
        for n, g, why in sorted(gaps):
            print(f"{n}\tgate-gap\t{g}: {why[:100]}")
        if gaps:
            print(f"-- {len(gaps)} required gate(s) on reviewed project(s) that no "
                  f"platform can be sent to satisfy: clear a block, bring hardware "
                  f"back, or rule on a waiver (`suggest-waiver`, `approve-waiver`)",
                  file=sys.stderr)
    elif args.cmd == "lessons":
        cands = lesson_candidates()
        for name, skill, title in cands:
            print(f"{name}\tCANDIDATE\t{skill}: {title[:70]}")
        rows = branch_lessons()
        orphaned = [r for r in rows if r[2]]
        for name, paths, _o in orphaned:
            print(f"{name}\tORPHANED\t{','.join(paths[:4])}")
        if args.pending:
            for name, paths, _o in (r for r in rows if not r[2]):
                print(f"{name}\tlegacy-edit\t{','.join(paths[:4])}")
        if cands:
            print(f"-- {len(cands)} lesson(s) in project notes await promotion: once the "
                  f"port's review has read them, put each in the skill on main where its "
                  f"reader would look, then note `Promoted to <file> in <sha>.` under "
                  f"its heading", file=sys.stderr)
        if orphaned:
            print(f"-- {len(orphaned)} finished port(s) carry a skill or tooling edit the "
                  f"trunk does not have, from before port branches were limited to their "
                  f"own folder. Read each diff and land what is still true when the "
                  f"branch merges", file=sys.stderr)
    elif args.cmd == "misplaced":
        rows = misplaced_folders()
        for name, where, what, work in rows:
            todo = ",".join(f"{a}={st}" for a, st in work[:3])
            print(f"{name}\t{where}\t{what}\t{todo}")
        if rows:
            n = sum(1 for r in rows if r[1] == "trunk")
            print(f"-- {len(rows)} misplaced ({n} on the trunk with work outstanding, "
                  f"which under branch protection turns every status write into a PR)",
                  file=sys.stderr)
    elif args.cmd == "retire-branch":
        print(retire_branch(args.name, apply=args.apply))
    elif args.cmd == "waivers":
        rows = pending_waivers()
        for name, gate, reason, at in rows:
            print(f"{name}\t{gate}\t{at}\t{reason[:120]}")
        if rows:
            print(f"-- {len(rows)} waiver(s) awaiting a maintainer; each BLOCKS its "
                  f"project's PR until approved: "
                  f"`moatlib.py approve-waiver <name> <gate> --by <who>`", file=sys.stderr)
    elif args.cmd == "suggest-waiver":
        w = suggest_waiver(args.name, args.gate, args.reason)
        print(f"{args.name}: {args.gate} waiver SUGGESTED -- {w['reason'][:100]}")
        print("   satisfies nothing until a maintainer approves it; it blocks pr-ready "
              "meanwhile", file=sys.stderr)
    elif args.cmd == "refuse-waiver":
        w = refuse_waiver(args.name, args.gate, args.by, args.note)
        print(f"{args.name}: {args.gate} waiver REFUSED by {w['refused_by']} -- {w['refused_note'][:100]}")
        print("   the gate stays unsatisfied; the refusal says what to do about it "
              "instead", file=sys.stderr)
    elif args.cmd == "approve-waiver":
        w = approve_waiver(args.name, args.gate, args.by, args.reason)
        print(f"{args.name}: {args.gate} waived by {w['approved_by']} -- {w['reason'][:100]}")
    elif args.cmd == "set-not-portable":
        obj = set_not_portable(args.name, args.reason, args.by, clear=args.clear)
        if args.clear:
            print(f"{args.name}: not-portable lifted; stage=planned")
        else:
            np = obj["not_portable"]
            print(f"{args.name}: not-portable, by {np['by']} -- {np['reason']}")
    elif args.cmd == "port-lock":
        lock = port_lock(args.name, take=args.take, release=args.release)
        print(f"{args.name}: fork-write lock held by {lock['arch']} since {lock['since']}"
              if lock else f"{args.name}: no fork-write lock held")
    elif args.cmd == "set-hold":
        on = args.on_off == "on"
        set_hold(args.name, on, args.reason)
        print(f"{args.name} on_hold: {on}" + (f" ({args.reason})" if on and args.reason else ""))
    elif args.cmd == "set-ext-type":
        obj = set_ext_type(args.name, args.ext_type)
        print(f"{args.name} ext_type = {obj['ext_type']}")
    elif args.cmd == "advance-head":
        obj = advance_head(args.name, args.sha)
        print(f"{args.name} head_sha -> {obj['head_sha']}")
    elif args.cmd == "carry-forward":
        carry_forward(args.name, args.platform, args.sha, args.method, args.detail,
                      host_checked=args.host_checked)
        print(f"{args.name}/{args.platform} carried forward -> {args.sha} ({args.method})")
    elif args.cmd == "classify":
        v = _classify_safe(_fork_repo(args.name), args.old_sha, args.new_sha)
        if v is None:
            print("class=unknown arch_independent=False (classification failed -> revalidate)")
        else:
            print(f"class={v.cls} arch_independent={v.arch_independent} inert={v.inert}")
            print(v.detail)
    elif args.cmd == "commit-project":
        ok = commit_project(args.name, args.message)
        print(f"committed projects/{args.name} (status/notes/notes-*/plan/surface/"
              f"deferred/stats)" if ok else "(nothing to commit)")
    elif args.cmd == "record-tokens":
        r = record_tokens(args.name, args.tokens, args.source)
        print(f"recorded {r['tokens']} tokens for {args.name}" + (f" ({args.source})" if args.source else ""))
    elif args.cmd == "squash-carry-forward":
        ok, info = squash_carry_forward(args.name, args.new_sha)
        if not ok:
            print(f"REFUSED: {info}")
        else:
            msg = f"{args.name} -> {args.new_sha[:8]}: carried {info['carried']}; kept-blocked {info['kept_blocked']}"
            if info.get("optional"):
                msg += f"; not blocking (gates already satisfied, or unscheduled) {info['optional']}"
            if info.get("stale"):
                msg += (f"; STALE completed {info['stale']} (validated an older head; "
                        f"owed a revalidation, not carried)")
            if info.get("failed"):
                msg += (f"; FAILURE carried {info['failed']} (the squash changed no "
                        f"content, so it still fails there)")
            if info["skipped"]:
                msg += f"; SKIPPED actionable {info['skipped']} (should not squash yet)"
            print(msg)
    elif args.cmd == "pr-ready":
        ready, blocking, nonviable = pr_ready(args.name)
        print(f"{args.name}: PR-ready={ready}")
        if not _fork_repo(args.name).is_dir():
            # The cleanliness gate needs the clone: absent, there is nothing to
            # judge, and silence here read as "checked and clean" when it meant
            # "not checkable on this host".
            print("  note: no local fork clone, so fork cleanliness was NOT "
                  "re-checked here -- it was enforced on the hosts that validated")
        if blocking:
            print("  BLOCKING (every required gate needs ONE completed arch at head_sha, "
                  "or an approved waiver; fork must be clean): "
                  + ", ".join(f"{p}={s}" for p, s in blocking))
        if nonviable:
            print("  non-viable (does not block; scope the PR body): " + ", ".join(nonviable))
    elif args.cmd == "set-intake":
        viable = {"yes": True, "no": False, "unknown": None}.get(args.viable)
        _print_json(set_intake(args.name, args.verdict, args.summary,
                               reason=args.reason, duplicate=args.duplicate,
                               viable=viable))
    elif args.cmd == "record-license-clearance":
        c = record_license_clearance(args.name, args.by, args.note)
        print(f"{args.name}: tier {c['tier']} cleared upstream by {c['approved_by']}")
    elif args.cmd == "set-license-spdx":
        old = set_license_spdx(args.name, args.spdx, args.evidence)
        ok, why = license_gate(args.name)
        print(f"{args.name}: licence {old} -> {args.spdx}; license-ok={ok} ({why})")
    elif args.cmd == "license-gate":
        ok, why = license_gate(args.name)
        print(f"{args.name}: license-ok={ok} ({why})")
        return 0 if ok else 1
    elif args.cmd == "set-review-pr":
        # Retracting has its own flag, so the bare form must not also retract. `url` is
        # optional, and omitting it -- a typo, a shell that ate the argument, or reading
        # `set-review-pr <name>` as "show me this project's review PR" -- used to take
        # the same path as `--clear`: it skipped the gate check, wrote null, printed
        # `review PR -> None` and exited 0. That erases the one field saying where the
        # port's approval lives, so the port drops out of `--publish` and comes back in
        # `--review` as needing a PR it already has.
        if not args.url and not args.clear:
            try:
                cur = load_status(args.name).get("review_pr") or "none recorded"
            except (FileNotFoundError, ValueError) as e:
                cur = f"unreadable -- {e}"
            print(f"set-review-pr: no URL given. Pass one to record it, or --clear to "
                  f"retract the recorded one. {args.name} currently: {cur}",
                  file=sys.stderr)
            return 2
        set_review_pr(args.name, None if args.clear else args.url)
        print(f"{args.name}: review PR -> {'(cleared)' if args.clear else args.url}")
    elif args.cmd == "record-pr-approval":
        a = record_pr_approval(args.name, args.review_pr)
        print(f"{args.name}: approved by {a['approved_by']} for "
              f"{(a.get('head_sha') or '?')[:8]} on {a['review_pr']}")
    elif args.cmd == "pr-approval":
        ok, why = pr_approval_valid(args.name, live=not args.offline)
        print(f"{args.name}: approval-valid={ok} ({why})")
        return 0 if ok else 1
    elif args.cmd == "pr-commands":
        obj, _where = project_record(args.name)
        url = ((obj or {}).get("pr_approval") or {}).get("review_pr") \
            or ((obj or {}).get("fix") or {}).get("review_pr") \
            or (obj or {}).get("review_pr")
        if not url:
            print(f"{args.name}: no review PR recorded")
            return 1
        pr = fetch_review_pr(url)
        if pr is None:
            print(f"{args.name}: could not reach the review PR at {url} -- "
                  f"an outage is not an answer")
            return 1
        latest = _decision_events(pr)
        for r in sorted(latest.values(), key=lambda e: e.get("at") or ""):
            what = _command_of(r) or str(r.get("state") or "").lower()
            print(f"  {r.get('at')}  {r.get('login')} ({r.get('assoc')}): {what}")
        if not latest:
            print("  no decisions on the review PR")
        blockers, notes = moat_command_audit(pr)
        for n in notes:
            print(f"  note: {n}")
        for b in blockers:
            print(f"  BLOCKS: {b}")
        print(f"{args.name}: {'BLOCKED' if blockers else 'clear'} on {url}")
        return 1 if blockers else 0
    elif args.cmd == "pr-candidates":
        names = [n for n, _o, _w in project_records()]
        ready_names = []
        held = []
        for n in names:
            try:
                ready, _, nonviable = pr_ready(n)
            except Exception:
                continue
            if not ready:
                continue
            # A PR needs validated content: at least one platform actually completed.
            # An all-blocked project is "ready" only vacuously (everything non-viable).
            states = {b.get("state") for b in load_status(n)["platforms"].values()}
            if "completed" not in states:
                continue
            # A person parked it, with a reason. Its gates still hold, which is why
            # it used to be listed here as ready, and four held ports were then
            # prepared for a pull request their hold said not to open.
            rec = project_record(n)[0] or {}
            if rec.get("on_hold"):
                held.append((n, rec.get("on_hold_reason") or "on hold"))
                continue
            ready_names.append((n, nonviable))
        # A release line passes the same gates for its IN-FORK review PR, but it
        # is never an upstream PR candidate, so it is listed apart and named for
        # what it is waiting on.
        lines = [(n, nv) for n, nv in ready_names
                 if release_line(project_record(n)[0])]
        ready_names = [r for r in ready_names if r not in lines]
        stale = 0
        for n, nonviable in ready_names:
            scope = f"  (scope PR to exclude non-viable: {', '.join(nonviable)})" if nonviable else ""
            print(f"{n}{scope}")
            if args.freshness:
                why = upstream_freshness(project_record(n)[0])
                if why is None:
                    print("    freshness: could not read GitHub")
                for w in why or []:
                    print(f"    NOT SENDABLE AS IS: {w}")
                stale += bool(why)
        if args.freshness and stale:
            print(f"-- {stale} of them cannot be sent as they stand; bring each up "
                  f"to date (a porter round that merges upstream) before preparing "
                  f"its pull request", file=sys.stderr)
        for n, nonviable in lines:
            scope = f"  (non-viable: {', '.join(nonviable)})" if nonviable else ""
            print(f"RELEASE-READY {n}{scope}")
        for n, why in held:
            print(f"HELD {n}  ({why[:140]})")
        print(f"-- {len(ready_names)} PR-ready project(s); terminal-outcome, already-open, "
              "and all-blocked projects excluded")
        if lines:
            print(f"-- {len(lines)} release line(s) ready for sign-off: an in-fork "
                  "review PR (upstream.py --review), never an upstream PR; approval "
                  "is finished by upstream.py --finish-release")
        print("NOTE: pr_ready checks the licence gate and recorded dispositions itself; "
              "a project listed here has passed both. What it cannot judge is whether "
              "the change is worth sending -- read the diff before opening.")
    elif args.cmd == "audit-commits":
        names = ([args.name] if args.name
                 else [n for n, _o, _w in project_records()])
        problems, judged = [], 0
        for n in names:
            found = commit_message_problems(n)
            if found is None:
                continue                 # no clone here: did not run, not a pass
            judged += 1
            problems.extend(found)
        for line in problems:
            print(line)
        if problems:
            sys.exit(1)
        if judged == 0:
            print("audit-commits: NO local fork clone to judge here"
                  + (f" ({args.name})" if args.name else "")
                  + " -- the check did not run; it binds on the hosts holding the clones")
        else:
            print(f"OK: fork commit messages conform ({judged} local clone(s) judged)")
    elif args.cmd == "audit-clean":
        names = ([args.name] if args.name
                 else [n for n, _o, _w in project_records()])
        real_gap = False
        judged = 0
        for n in names:
            # A missing clone is not evidence of cleanliness, so it must not count
            # toward the clean bill printed below -- same rule as pr-ready, which
            # says the check did not run rather than silently passing.
            if not _fork_repo(n).is_dir():
                continue
            judged += 1
            files = uncommitted_source_files(n)
            if not files:
                continue
            try:
                states = {b.get("state") for b in load_status(n)["platforms"].values()}
            except Exception:
                states = set()
            # A real integrity gap = uncommitted edits on a fork that already has a
            # validated platform resting on them. Otherwise it is just uncommitted
            # WIP on an unfinished port.
            terminal = states & set(PORT_DONE_STATES)
            tag = "INTEGRITY GAP (has a completed platform)" if terminal else "uncommitted WIP (no completed platform yet)"
            if terminal:
                real_gap = True
            print(f"{n}: {len(files)} uncommitted source/build file(s) -- {tag}:")
            for code, p in files:
                print(f"    {code:3} {p}")
        if real_gap:
            sys.exit(1)
        elif judged == 0:
            print("audit-clean: NO local fork clone to judge here"
                  + (f" ({args.name})" if args.name else "")
                  + " -- the check did not run; it binds on the hosts holding the clones")
        else:
            print(f"OK: no fork with a completed/pr platform has uncommitted source "
                  f"edits ({judged} local clone(s) judged"
                  + (f"; {len(names) - judged} project(s) have no clone here"
                     if len(names) > judged else "")
                  + (f" ({args.name})" if args.name else "") + ")")
    elif args.cmd == "set-pr-open":
        set_pr_open(args.name, args.pr_url, args.pr_number)
        print(f"{args.name}: PR opened -> {args.pr_url}")
    elif args.cmd == "accept-pr-head":
        obj = accept_pr_head(args.name, args.by, note=args.note)
        acc = obj["pr_head_accepted"]
        print(f"{args.name}: PR head {acc['to'][:12]} accepted (was "
              f"{acc['from'][:12]}); `fix-branch {args.name}` stages a round from it")
    elif args.cmd == "accept-squash":
        obj = accept_squash(args.name, args.sha, args.by, note=args.note)
        acc = obj["pr_squash_accepted"]
        print(f"{args.name}: squash commit {acc['to'][:12]} is the published baseline "
              f"(was {acc['from'][:12]}, tree {acc['tree'][:12]})")
    elif args.cmd == "fix-branch":
        fix = fix_branch(args.name)
        print(f"{args.name}: fix round on {fix['branch']} "
              f"(base {(fix.get('base_sha') or '?')[:12]}, review PR "
              f"{fix.get('review_pr') or 'not yet open'})")
    elif args.cmd == "set-fix-review-pr":
        # Same refusal shape as set-review-pr: the bare form must not retract.
        if not args.url and not args.clear:
            try:
                cur = ((load_status(args.name).get("fix") or {}).get("review_pr")
                       or "none recorded")
            except (FileNotFoundError, ValueError) as e:
                cur = f"unreadable -- {e}"
            print(f"set-fix-review-pr: no URL given. Pass one to record it, or "
                  f"--clear to retract the recorded one. {args.name} currently: "
                  f"{cur}", file=sys.stderr)
            return 2
        set_fix_review_pr(args.name, None if args.clear else args.url)
        print(f"{args.name}: fix review PR -> "
              f"{'(cleared)' if args.clear else args.url}")
    elif args.cmd == "fix-ready":
        ready, blocking, nonviable = fix_ready(args.name)
        print(f"{args.name}: fix-ready={ready}")
        if blocking:
            print("  BLOCKING (every required gate needs ONE completed arch at the "
                  "staging tip, or an approved waiver; fork must be clean): "
                  + ", ".join(f"{p}={s}" for p, s in blocking))
        if nonviable:
            print("  non-viable (does not block; scope the claim): "
                  + ", ".join(nonviable))
        return 0 if ready else 1
    elif args.cmd == "protect-fork":
        names = [args.name] if args.name else sorted(
            p.parent.name for p in PROJECTS.glob("*/src/.git"))
        if not names:
            print("protect-fork: no fork clones in this checkout")
        warned = 0
        for n in names:
            level, message = protect_fork(n)
            # orient.sh discards stdout; a clone it could NOT protect has to be the
            # one thing that still reaches the operator.
            print(message, file=sys.stderr if level == "warn" else sys.stdout)
            warned += level == "warn"
        if warned:
            print(f"protect-fork: {warned} fork clone(s) are UNPROTECTED (above)",
                  file=sys.stderr)
    elif args.cmd == "set-fix-merged":
        obj = set_fix_merged(args.name, args.new_published_sha)
        print(f"{args.name}: published_sha -> {obj['published_sha'][:12]}")
    elif args.cmd == "abandon-fix":
        obj = abandon_fix(args.name, args.by, args.reason)
        print(f"{args.name}: fix round abandoned; head_sha -> {obj['head_sha'][:12]}")
    elif args.cmd == "archive-pr":
        e = archive_pr(args.name)
        print(f"{args.name}: PR #{e['pr_number']} ({e['pr_state']}) archived; the "
              f"record is open for a follow-up round")
    elif args.cmd == "pr-state":
        state, why = pr_state_of(args.name, refresh=args.refresh)
        if state is None:
            print(why, file=sys.stderr)
            return 1
        print(state)
    elif args.cmd == "set-maintained":
        if not args.by:
            print("set-maintained: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_maintained(args.name, args.evidence, args.by,
                             note=args.note, clear=args.clear)
        if args.clear:
            print(f"{args.name}: maintained ruling cleared")
        else:
            print(f"{args.name}: fork ruled MAINTAINED -- upstream points at "
                  f"{obj.get('fork_branch') or PORT_BRANCH} "
                  f"({obj['maintained']['evidence']}). The branch stays frozen "
                  f"(sync rounds move it: moatlib.py sync-branch {args.name}); "
                  f"`upstream.py --drift` watches upstream for conflicts.")
    elif args.cmd == "set-no-upstream":
        if not args.by:
            print("set-no-upstream: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_no_upstream(args.name, args.evidence, args.by,
                              note=args.note, clear=args.clear)
        if args.clear:
            print(f"{args.name}: no-upstream ruling cleared")
        else:
            print(f"{args.name}: ruled NO UPSTREAM DESTINATION "
                  f"({obj['no_upstream']['evidence']}). No upstream PR will be "
                  f"offered; the fork's {obj.get('fork_branch') or PORT_BRANCH} "
                  f"branch is the deliverable.")
    elif args.cmd == "set-pr-landed-via":
        if not args.by:
            print("set-pr-landed-via: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_pr_landed_via(args.name, args.url, args.by, note=args.note,
                                content_differs=args.content_differs)
        lv = obj["landed_via"]
        print(f"{args.name}: {obj['pr_url']} landed via {lv['url']} "
              f"(merged {lv['merged_at']}, {lv['carried']})")
    elif args.cmd == "set-landed-split":
        if not args.by:
            print("set-landed-split: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_landed_split(args.name, args.urls, args.by, note=args.note)
        print(f"{args.name}: delivered as {len(obj['pr_split']['prs'])} merged PRs, "
              f"last {obj['pr_url']} ({obj['pr_merged_at']})")
    elif args.cmd == "set-upstream-url":
        if not args.by:
            print("set-upstream-url: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_upstream_url(args.name, args.url, args.by, reason=args.reason)
        print(f"{args.name}: upstream is now {obj['upstream_url']} "
              f"(was {obj['upstream_url_ruling']['previous']})")
    elif args.cmd == "set-fork-url":
        if not args.by:
            print("set-fork-url: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_fork_url(args.name, args.url, args.by, reason=args.reason)
        print(f"{args.name}: fork is now {obj['fork_url']} "
              f"(was {obj['fork_url_ruling']['previous']})")
    elif args.cmd == "set-upstream-tag":
        if not args.by:
            print("set-upstream-tag: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_upstream_tag(args.name, args.tag, args.by, reason=args.reason)
        print(f"{args.name}: mirror follows upstream tag {obj['upstream_tag']} "
              f"(was {obj['upstream_tag_ruling']['previous'] or 'a branch'})")
    elif args.cmd == "set-base-branch":
        if not args.by:
            print("set-base-branch: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_base_branch(args.name, args.branch, args.by, reason=args.reason)
        print(f"{args.name}: PR base is now {obj['fork_default_branch']} "
              f"(was {obj['base_branch_ruling']['previous']})")
    elif args.cmd == "set-fork-branch":
        if not args.by:
            print("set-fork-branch: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        obj = set_fork_branch(args.name, args.branch, args.by, reason=args.reason)
        print(f"{args.name}: port branch is now {obj['fork_branch']} "
              f"(was {obj['fork_branch_ruling']['previous'] or PORT_BRANCH})")
    elif args.cmd == "record-rocm-validation":
        obj = record_rocm_validation(args.name, args.platform, args.rocm, args.sha,
                                     args.evidence)
        gaps = rocm_build_gaps(obj, args.rocm)
        print(f"{args.name}: {obj['release']['tag']} validated on {args.platform} "
              f"under ROCm {args.rocm}; "
              + (f"still owed: {', '.join(gaps)}" if gaps else
                 "every required gate is met for that ROCm"))
    elif args.cmd == "approve-rocm-assets":
        if not args.by:
            print("approve-rocm-assets: --by is required -- this records a "
                  "person's approval", file=sys.stderr)
            return 2
        assets = {}
        for a in args.asset:
            fname, sep, sha = a.rpartition("=")
            if not sep:
                print(f"approve-rocm-assets: {a!r} is not <file>=<sha256>",
                      file=sys.stderr)
                return 2
            assets[fname] = sha.lower()
        obj = approve_rocm_assets(args.name, args.rocm, assets, args.by)
        print(f"{args.name}: ROCm {args.rocm} files approved for "
              f"{obj['release']['tag']}: {', '.join(sorted(assets))}; attach them "
              f"with upstream.py --release-assets --apply --name {args.name}")
    elif args.cmd == "set-delivery":
        if not args.by:
            print("set-delivery: --by is required -- this records a person's "
                  "ruling", file=sys.stderr)
            return 2
        if not args.clear and not args.mode:
            print("set-delivery: give a mode (fork-release) or --clear",
                  file=sys.stderr)
            return 2
        obj = set_delivery(args.name, args.mode, args.by, tag_format=args.tag_format,
                           reason=args.reason, clear=args.clear)
        if args.clear:
            print(f"{args.name}: delivery ruling cleared")
        else:
            try:
                tag = release_tag(obj)
            except ValueError:
                tag = "(derived once set-fork-branch records the port branch)"
            print(f"{args.name}: delivered as a release line -- review PR "
                  f"{obj.get('fork_branch') or PORT_BRANCH} -> "
                  f"{obj.get('fork_default_branch')}, approval tags {tag} and "
                  f"freezes the branch (upstream.py --finish-release)")
    elif args.cmd == "mirror-branch":
        for line in mirror_branch(args.name, dry_run=args.dry_run):
            print(f"{args.name}: {line}")
    elif args.cmd == "sync-branch":
        fix = sync_branch(args.name)
        print(f"{args.name}: sync round on {fix['branch']} "
              f"(base {(fix.get('base_sha') or '?')[:12]}, absorbing upstream "
              f"{(fix.get('upstream_sha') or '?')[:12]}, review PR "
              f"{fix.get('review_pr') or 'not yet open'})")
    elif args.cmd == "set-pr-merged":
        set_pr_merged(args.name)
        print(f"{args.name}: PR merged")
    elif args.cmd == "set-pr-closed":
        set_pr_closed(args.name, args.note)
        print(f"{args.name}: PR closed without merging"
              + (f" ({args.note})" if args.note else ""))
    elif args.cmd == "release-forks":
        rel = release_awaiting_fork(dry_run=args.dry_run)
        for name, slug in rel:
            print(f"{'would release' if args.dry_run else 'released'} {name} -> {slug}")
        # "Nothing released" and "nothing waiting" are different answers and this
        # printed the second for both, so four projects waiting on a fork nobody had
        # created yet read as a clean bill of health.
        waiting = sorted(n for n, o, _w in project_records()
                         if project_stage(o) == "awaiting-fork")
        still = [n for n in waiting if n not in {r[0] for r in rel}]
        if still:
            print(f"release-forks: {len(still)} still waiting on a fork that does not "
                  f"exist yet -- {', '.join(still)}")
        elif not rel:
            print("release-forks: nothing waiting on a fork")
        return 0
    elif args.cmd == "fleet":
        # The lock note is a sixth column, after the five existing readers parse.
        for r in fleet(args.platform):
            print(f"{r['project']}\t{r['where']}\t{r['state']}\t{r['stage']}"
                  f"\t{r['branch']}" + (f"\t{r['lock']}" if r["lock"] else ""))
    elif args.cmd == "dep-blocked":
        rows = dep_blocked(args.platform)
        for name, report in rows:
            for dep, verdict, detail in report:
                print(f"{name}\t{dep}\t{verdict}\t{detail}")
    elif args.cmd == "branch-sync":
        if args.all:
            rows = branch_sync_all(apply=args.apply)
            for branch, action, detail in rows:
                print(f"{action:11} {branch:44} {detail}")
            counts = collections.Counter(a for _, a, _ in rows)
            print(f"branch-sync --all: {len(rows)} branch(es); "
                  + ", ".join(f"{n} {a}" for a, n in sorted(counts.items())))
            if not args.apply:
                print("branch-sync --all: dry run; add --apply to merge and push")
            return 1 if (counts.get("conflict") or counts.get("error")
                         or counts.get("local-work")) else 0
        action, detail = branch_sync(apply=args.apply)
        print(f"branch-sync: {action} -- {detail}")
        return 1 if action == "conflict" else 0
    elif args.cmd == "validate":
        load_status(args.name)
        print(f"{args.name} status.json valid")
    elif args.cmd == "show":
        obj, where = project_record(args.name)
        if obj is None:
            print(f"{args.name}: no record on any ref", file=sys.stderr)
            return 1
        if where != "local":
            print(f"show: {args.name} read from its {where} record", file=sys.stderr)
        _print_json(obj)
    elif args.cmd == "projects":
        for n, where in sorted(all_projects().items()):
            print(f"{n}\t{where}")
    elif args.cmd == "set-deps":
        obj = load_status(args.name)
        obj["depends_on"] = list(args.deps)
        obj["updated_at"] = now_iso()
        save_status(args.name, obj)
        print(f"{args.name} depends_on = {args.deps}")
    elif args.cmd == "deps":
        any_dep = False
        for d_name, obj, _where in project_records():
            deps = obj.get("depends_on", [])
            if not deps:
                continue
            any_dep = True
            unmet = unmet_deps(obj)
            mark = "READY (deps complete)" if not unmet else ("WAITING on " + ", ".join(unmet))
            print(f"{d_name}: depends_on={deps} -> {mark}")
        if not any_dep:
            print("(no inter-project dependencies recorded)")
    elif args.cmd == "dep-doc-gaps":
        rows = dep_doc_gaps()
        for dep, users in rows:
            print(f"{dep}\t{','.join(users)}")
        if rows:
            print(f"-- {len(rows)} provider(s) lack the '## Install as a dependency' "
                  f"section DEPENDENCIES.md requires, so a dependent's porter has no "
                  f"recipe to follow. Write it in the provider's notes.md on its own "
                  f"branch", file=sys.stderr)
    return 0


if __name__ == "__main__":
    import trunk  # noqa: E402 - run the trunk's copy of this tool, see trunk.py
    trunk.reexec(__file__)
    sys.exit(main())
