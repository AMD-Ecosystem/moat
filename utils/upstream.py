#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Reconcile recorded upstream-PR state with reality.

A protected trunk creates a bookkeeping gap. A project's own PR merges when the port
is validated and the upstream PR is open; after that the branch is gone and nothing
is watching. When the upstream PR later merges, closes, or gets changes requested,
there is no longer any writable place to record it -- so the record rots and the
README keeps showing a PR as open weeks after it landed.

The drift is not hypothetical: on any given sweep a handful of records disagree with
GitHub, and the ones that matter are contributions that MERGED upstream without
anyone here noticing.

It PROPOSES, never applies. pytorch3d is why: its PR reads CLOSED with mergedAt
null because pytorchbot lands via Meta's internal flow and never sets the merged
flag, so the record saying `upstream-landed` is correct and GitHub's field is
misleading. A tool that auto-overwrote would silently downgrade a landed
contribution on the strength of a field that lies for that repo. So it writes a
branch and opens a PR, and a human decides -- the same path everything else takes.

    python3 utils/upstream.py --dry-run          # report PR drift, change nothing
    python3 utils/upstream.py --dry-run --stamp  # ... and record that the sweep ran
    python3 utils/upstream.py --apply            # record merges + verified published_sha
                                                 # backfills via the record-sync branch + PR
    python3 utils/upstream.py --apply --direct   # ... committed straight to the trunk
                                                 # (DIRECT_RECORD_SYNC accounts only)
    python3 utils/upstream.py --forks            # report projects awaiting a fork
    python3 utils/upstream.py --forks --apply    # release the ones whose fork exists
    python3 utils/upstream.py --approvals        # report approvals overtaken by a push or edit
    python3 utils/upstream.py --approvals --apply # dismiss them and re-request review
    python3 utils/upstream.py --review           # report ports needing a review PR
    python3 utils/upstream.py --publish          # report approved ports ready to submit
    python3 utils/upstream.py --publish --apply --name <p>  # open that one upstream PR
    python3 utils/upstream.py --fix-review       # staged fix rounds needing a review PR
    python3 utils/upstream.py --merge-fix        # approved fix rounds ready to merge
    python3 utils/upstream.py --merge-fix --apply --name <p>  # fast-forward that one
                                                 # open PR to its approved tip
    python3 utils/upstream.py --drift            # maintained forks vs upstream's advance
    python3 utils/upstream.py --drift --apply    # also fast-forward a behind fork mirror
    python3 utils/upstream.py --finish-release   # approved release lines ready to tag
    python3 utils/upstream.py --finish-release --apply --name <p>  # tag that one line,
                                                 # close its review PR, freeze it
    python3 utils/upstream.py --release-assets --apply --name <p> --asset <f>... \
        [--via <ssh> [--container <c>]]          # attach the approved release files

Record maintenance and one publishing step. None of it does any porting -- that needs a
GPU host and a session. These keep the record true, tell someone, and send an approved
port on its way.

Running it repeatedly is safe. There is ONE branch, regenerated from the trunk each
run and force-pushed, so an unmerged PR is updated in place rather than joined by a
second one carrying overlapping changes.
"""

import argparse
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys

# The checkout this acts on. MOAT_REPO is set when the trunk's copy of the tools runs
# against another checkout (see trunk.py); config and schema come from TOOLS_ROOT.
TOOLS_ROOT = pathlib.Path(__file__).resolve().parents[1]
# The interpreter running this tool, for the commands it tells a reader to run: the
# name `python3` is not MOAT's Python on every host.
PY = pathlib.Path(sys.executable).stem if sys.executable else "python3"
REPO = pathlib.Path(os.environ["MOAT_REPO"]).resolve() if os.environ.get("MOAT_REPO") else TOOLS_ROOT


def _run(*args, **kwargs):
    """subprocess.run, decoding text output as UTF-8 rather than the locale's code page.

    gh and git emit UTF-8. On Windows the default decoder is cp1252, which raises on
    bytes it has no mapping for (a PR thread containing an emoji is enough), and the
    reader thread dies leaving stdout None -- `--attention` crashed that way."""
    if kwargs.get("text"):
        kwargs.setdefault("encoding", "utf-8")
        kwargs.setdefault("errors", "replace")
    return subprocess.run(*args, **kwargs)


# Not `date -u`: outside Git Bash on Windows there is no such program, and this
# module is imported by tools that only wanted one of its functions.
TODAY = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
# One stable branch, deliberately not date-stamped: see publish().
# Named for what it carries, not for who pushes it: every run of this is a person
# in a session, so there is no bot identity for a reader to recognise.
BRANCH = "record-sync"

# What every pull request we send says about where it came from, appended to the body
# when the review PR is opened so it is part of what gets approved and part of what
# gets published verbatim. Three things a maintainer receiving an unsolicited PR is
# owed: that a machine wrote it, that a person read it before it was sent, and how to
# make it stop. It is added by the tool rather than left to whoever writes the body,
# because a disclosure that depends on remembering is one that eventually goes missing
# from the one PR where it mattered.
#
# SUBMISSION_MARKER is what the publish gate looks for. Keep it a stable substring of
# the note: editing the wording is fine, editing the marker orphans every review PR
# already approved.
#
# The paragraph carrying the repo URL is scanned like any other: the jargon checker
# masks the URL itself (`MOAT` is a jargon term and the address contains it) and reads
# the rest of the line. It used to skip the whole line, and a GitHub body is one line
# per paragraph, so everything beside the URL went unchecked.
SUBMISSION_MARKER = "prepared with the help of an AI assistant"
SUBMISSION_NOTE = (
    "---\n\n"
    "This pull request was prepared with the help of an AI assistant acting as a "
    "coding agent and was "
    "read and approved by a person before it was opened. It comes from an ongoing "
    "effort to add AMD GPU support to widely used CUDA projects, one repository at a "
    "time: https://github.com/AMD-Ecosystem/moat -- that repository describes how the "
    "work is done and what a person checks before anything is submitted.\n\n"
    "If you would rather not receive pull requests from this effort, say so here or "
    "open an issue at https://github.com/AMD-Ecosystem/moat/issues/new/choose and we "
    "will close this and stop. That can cover this repository alone or everything you "
    "own, whichever you prefer.")


def with_submission_note(body):
    """The body as it will be published. Idempotent, so a body that already carries
    the note (a maintainer-requested edit, a re-opened review PR) is left alone."""
    if SUBMISSION_MARKER in body:
        return body
    return body.rstrip() + "\n\n" + SUBMISSION_NOTE + "\n"


REPLY_NOTE = "*Note: this reply was drafted by an AI assistant.*"
PREFACE_LINE = "My agent came up with this analysis, but I've read and approved it."


def with_reply_note(reply):
    """The reply as it will be posted upstream: the fix-round counterpart of
    with_submission_note. A comment lands under a person's account, so it carries
    the same disclosure a PR body does -- prepended at post time rather than
    written into each draft, for the same reason SUBMISSION_NOTE is appended by
    the tool: a standing obligation should not depend on every drafter
    remembering it. Idempotent, so a draft that already leads with the note is
    left alone, and so is one that leads with the maintainer's own preface for agent
    analysis (PREFACE_LINE): two disclosure lines on one comment read as noise."""
    if reply.lstrip().startswith((REPLY_NOTE, PREFACE_LINE)):
        return reply
    return REPLY_NOTE + "\n\n" + reply


# GitHub PR state -> the project-level pr_state it implies. A closed PR says
# nothing about whether the port itself is good, so it is reported for a human
# rather than applied.
IMPLIES = {"MERGED": "merged", "OPEN": "open", "CLOSED": "closed"}

# Repos whose PR state cannot be trusted, with the reason. Being explicit beats a
# heuristic: the tool should say "I am ignoring this and here is why", not quietly
# special-case it.
UNTRUSTED = {
    "facebookresearch/pytorch3d":
        "pytorchbot lands via Meta's internal flow and never sets the merged flag, "
        "so a landed PR reads CLOSED with mergedAt null",
    "pytorch/pytorch": "same pytorchbot merge flow",
    "facebookresearch/faiss":
        "meta-codesync lands via Meta's internal flow: a landed PR reads CLOSED with "
        "mergedAt null, a `Merged` label and a bot comment naming the commit",
}


def all_records(only=None):
    """(name, record, where) for every project across refs, not just this checkout.

    With `only`, just that project: reading every record across refs is most of the
    cost of a sweep, and a run aimed at one project should not pay it.

    Everything below used to glob the local tree. That was equivalent while every
    project's folder sat on the trunk, and stops being so the moment one moves to its
    own branch: a sweep run from any single branch would silently skip the rest, and a
    skipped project is indistinguishable from one with nothing to report."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    for name in [only] if only else sorted(moatlib.all_projects()):
        obj, where = moatlib.project_record(name)
        if obj is not None:
            yield name, obj, where


def _tool(name):
    """A sibling tool's path. From TOOLS_ROOT, not the checkout: under the trunk
    re-exec this file runs from the trunk export while the checkout's copy of the
    sibling can be weeks old, and the inherited MOAT_TRUNK_TOOLS stops that copy
    re-running itself -- so a path relative to the checkout quietly ran stale code."""
    return str(TOOLS_ROOT / "utils" / name)


def _tool_env():
    """The environment for a sibling tool: it acts on this checkout, whichever copy
    of the code runs."""
    return {**os.environ, "MOAT_REPO": str(REPO)}


def gh_json(args):
    r = _run(["gh"] + args, capture_output=True, text=True, timeout=90)
    if r.returncode:
        return None
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return None


def recorded():
    """Every project with an upstream PR recorded, and what we think its state is."""
    out = []
    for name, d, _where in all_records():
        pr = d.get("pr_url") or next(
            (b.get("pr_url") for b in (d.get("platforms") or {}).values() if b.get("pr_url")), None)
        if not pr:
            continue
        m = re.search(r"github\.com/([^/]+/[^/]+)/pull/(\d+)", pr)
        if not m:
            continue
        ours = d.get("pr_state") or ("merged" if d.get("pr_merged_at") else None)
        out.append({"name": name, "repo": m.group(1), "num": m.group(2),
                    "url": pr, "ours": ours, "published": d.get("published_sha"),
                    "head": d.get("head_sha"),
                    "landed_via": (d.get("landed_via") or {}).get("url")})
    return out


def poll(rows):
    """Compare each record against GitHub.

    Returns (drift, unreviewed, headdrift, backfill, errors). headdrift is an OPEN
    PR whose head no longer matches the recorded published_sha: a push that did not
    come through the fix flow's merge. The usual cause is a maintainer editing our
    branch (allowed on PRs with maintainer-edit enabled), which was done on
    purpose by a person -- so it is never auto-absorbed: review the commit(s) and
    recommend a course of action for a human to decide.

    backfill is an OPEN PR from before the fix flow -- no published_sha recorded --
    whose live head agrees with the record's head_sha, so the stamp is verified and
    mechanical; --apply writes it. A pre-flow record whose head DISAGREES with the
    live PR goes to headdrift instead: there is no baseline to stamp, and inferring
    one from a record the PR contradicts is how a maintainer's push would get
    blessed as our own.

    A FINISHED PR missing its published_sha rides the same backfill list (tagged
    `finished`): its own head is the tip it shipped and outlives the merge, and
    without the stamp a follow-up cannot be judged (pr_ready refuses to guess the
    baseline). Stamped only when our record already agrees with GitHub about the
    state -- a drifting record gets corrected first, not annotated."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    drift, unreviewed, headdrift, backfill, errors = [], [], [], [], []
    for r in rows:
        d = gh_json(["pr", "view", r["num"], "--repo", r["repo"], "--json",
                     "state,mergedAt,reviewDecision,updatedAt,headRefOid"])
        if d is None:
            errors.append({**r, "why": "lookup failed"})
            continue
        r["real"] = d.get("state")
        r["merged_at"] = d.get("mergedAt")
        r["review"] = d.get("reviewDecision")
        if r["repo"] in UNTRUSTED:
            r["skipped"] = UNTRUSTED[r["repo"]]
            continue
        implied = IMPLIES.get(r["real"])
        # A person ruled this PR closed because its work merged through another
        # one (moatlib.set_pr_landed_via): CLOSED here and "merged" in the record
        # agree. Any other live state is still drift -- a reopened PR undoes it.
        if r.get("landed_via") and r["real"] == "CLOSED" and r["ours"] == "merged":
            implied = "merged"
        if implied and implied != r["ours"]:
            drift.append({**r, "closed": True} if implied == "closed" else r)
        # An open PR with changes requested is work waiting on us, not drift.
        if r["real"] == "OPEN" and r["review"] == "CHANGES_REQUESTED":
            unreviewed.append(r)
        # same_commit, not `!=`: recorded shas arrive at whatever length whoever
        # wrote them used, and an abbreviated published_sha compared literally
        # against a 40-character headRefOid would report a maintainer push on every
        # sweep. Five validated_shas already read as stale forever that way.
        live = d.get("headRefOid")
        if r["real"] == "OPEN" and live:
            if r.get("published"):
                if not moatlib.same_commit(live, r["published"]):
                    headdrift.append({**r, "live": live})
            elif r.get("head") and moatlib.same_commit(live, r["head"]):
                backfill.append({**r, "live": live})
            else:
                # No published_sha, and the record's head is absent or disagrees
                # with the PR: there is no verified baseline to stamp.
                headdrift.append({**r, "live": live, "nobaseline": True})
        if (r["real"] in ("MERGED", "CLOSED") and live and not r.get("published")
                and implied == r["ours"]):
            backfill.append({**r, "live": live, "finished": True})
    return drift, unreviewed, headdrift, backfill, errors


OURS = {"jeffdaily"}                     # accounts that speak for this project
# A CI bot having the last word means nobody is waiting on us. Matching the [bot]
# suffix catches most of them; the rest post under ordinary accounts and are listed.
BOTS = {"codacy-production", "codecov-commenter", "sonarcloud", "coderabbitai",
        "netlify", "vercel", "deepsource-autofix", "restyled-io"}


def _is_bot(login):
    return not login or login.endswith("[bot]") or login.lower() in BOTS


def attention(rows, quiet_weeks=6):
    """Open upstream PRs where something has changed that needs a person.

    Separate from the drift sweep on purpose. Drift is bookkeeping -- our record
    disagrees with GitHub and can be corrected mechanically. This is the opposite:
    GitHub is fine, and somebody is waiting on us. It reads and reports only; the
    reply is drafted and a person posts it.

    Four ways a PR ends up here, in descending order of how much it is owed: it
    no longer merges into its base; a maintainer asked for changes; a
    maintainer's comment is the last word in the thread; or nobody has said
    anything for weeks and it may need a nudge from a person who can find the
    right reviewer. The conflict case outranks the rest because it blocks the
    merge outright and is invisible from every sha-comparing sweep: the base
    moved, both records still describe their own branches truthfully, and only
    GitHub's mergeability field knows the two no longer combine. UNKNOWN is
    treated as quiet rather than reported -- GitHub computes the field lazily,
    so the first poll after a push often has no answer yet and the next sweep
    will.
    """
    import datetime
    out = []
    for r in rows:
        d = gh_json(["pr", "view", r["num"], "--repo", r["repo"], "--json",
                     "state,reviewDecision,comments,updatedAt,title,mergeable"])
        if d is None or d.get("state") != "OPEN":
            continue
        comments = d.get("comments") or []
        last = comments[-1] if comments else None
        last_by = ((last or {}).get("author") or {}).get("login")
        why = None
        if (d.get("mergeable") or "").upper() == "CONFLICTING":
            why = "merge conflict with base"
        elif d.get("reviewDecision") == "CHANGES_REQUESTED":
            why = "changes requested"
        elif last_by and last_by not in OURS and not _is_bot(last_by):
            why = f"last word is {last_by}'s"
        else:
            updated = (d.get("updatedAt") or "")[:10]
            if updated:
                age = (datetime.date.fromisoformat(TODAY) - datetime.date.fromisoformat(updated)).days
                if age >= quiet_weeks * 7:
                    why = f"quiet for {age // 7} weeks"
        if why:
            out.append({**r, "why": why, "title": d.get("title", "")})
    return out


def report_attention(rows, today):
    found = attention(rows)
    print(f"upstream: {len(found)} of {len(rows)} recorded PR(s) need a person\n")
    # Most owed first: an unmergeable PR outranks an explicit request, which
    # outranks an unanswered comment, which outranks silence.
    rank = {"merge conflict with base": 0, "changes requested": 1}
    def key(r):
        return (rank.get(r["why"], 2 if r["why"].startswith("last word") else 3), r["name"])
    for r in sorted(found, key=key):
        print(f"  {r['why']:24} {r['name']:26} {r['repo']}#{r['num']}")
        print(f"  {'':24} {r['url']}")
    if found:
        print("\n  Read the thread before replying. Draft it, show it, wait.")
    return 0


def apply_one(r):
    """Record a merge. Only MERGED is applied automatically: it is unambiguous and
    additive. A CLOSED PR needs a human -- withdrawn on licence grounds, rejected by
    a maintainer, and superseded are different outcomes that look identical here.

    Returns where the record landed -- "local" for a working-tree edit the record-sync
    PR below then carries to the protected trunk, "branch" for one written straight to
    the project's own port branch -- or False if there was nothing to apply. The two
    are not the same afterwards: a branch write is already published, and treating it
    as a pending working-tree edit is how `publish` came to report nothing to do while
    having just recorded several merges."""
    if r["real"] != "MERGED":
        return False
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    local = moatlib.status_path(r["name"]).exists()
    try:
        moatlib.set_pr_merged(r["name"])
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        print(f"  COULD NOT record {r['name']} as merged: {e}")
        return False
    return "local" if local else "branch"


def apply_backfill(r):
    """Stamp a verified published_sha. Mechanical for the same reason apply_one's
    merges are: poll() only routes a row here when the live PR head agrees with the
    record, and set_published_sha re-checks that agreement plus the record's own
    consistency before writing. Returns "local"/"branch" like apply_one, or False."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    local = moatlib.status_path(r["name"]).exists()
    try:
        moatlib.set_published_sha(r["name"], r["live"])
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        print(f"  COULD NOT stamp {r['name']}: {e}")
        return False
    return "local" if local else "branch"


def fork_poll(apply=False, stale_weeks=3):
    """Release projects whose fork has appeared, and flag ones waiting too long.

    A project sits in `awaiting-fork` until someone with the rights creates the fork;
    that act is the decision to take it up. Nobody should have to notice by hand, so
    this advances the state and prints what it found.

    Detection AND the write are `moatlib.release_awaiting_fork` -- the one
    implementation. This used to run its own fork-existence poll first and only
    delegated when its poll found something, so the two polls could disagree and the
    disagreement decided whether anything advanced. Now the same sweep that reports
    is the sweep that writes; only the ones it released are re-derived here for the
    WAITING report.

    State lives on the project's own `port/<name>` branch, not the trunk, so the
    release pushes directly. It does NOT start any work: porting needs a GPU host and
    a session. This only makes the project eligible and tells someone.
    """
    import datetime
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    released = [{"name": n, "slug": s}
                for n, s in moatlib.release_awaiting_fork(dry_run=not apply)]
    got = {r["name"] for r in released}
    waiting = []
    for name, d, _where in all_records():
        if name in got or moatlib.project_stage(d) != "awaiting-fork":
            continue
        slug = (d.get("fork_url") or "").replace("https://github.com/", "") \
            or moatlib.default_fork_slug(d)
        waiting.append({"name": name, "slug": slug, "since": d.get("updated_at") or ""})

    print(f"fork-poll: {len(released)} released, {len(waiting)} still waiting\n")
    for r in released:
        verb = "ADVANCED" if apply else "RELEASED"
        note = "-> screened" if apply else "fork exists:"
        print(f"  {verb:10} {r['name']:26} {note} {r['slug']}")
    now = datetime.datetime.now(datetime.timezone.utc)
    for w in waiting:
        old = ""
        if w["since"]:
            try:
                age = (now - datetime.datetime.fromisoformat(
                    w["since"].replace("Z", "+00:00"))).days
                if age >= stale_weeks * 7:
                    old = f"  <-- waiting {age} days"
            except ValueError:
                pass
        print(f"  WAITING    {w['name']:26} no fork at {w['slug']}{old}")
    return released, waiting


# An approval covers the code, title and body that were on screen when it was given.
# A push or an edit afterwards means the reviewer is now recorded as approving
# something they never saw -- and GitHub keeps showing "Approved" through both, so
# nothing surfaces it. Only `stale-*` is actionable: `withdrawn` means the approval is
# already gone (often because a previous run dismissed it) and re-asking would nag,
# and `record-mismatch` means our own file disagrees with GitHub, which is a human's
# problem and never a reason to touch someone's review.
ACTIONABLE_APPROVAL = {"stale-commits", "stale-content"}


def approval_drift():
    """Projects whose approval no longer covers their review PR.

    Looks for the approval on GitHub, not only for a snapshot in our files -- the
    same principle publishable() settled. The drift window this report exists for is
    an approval clicked and then a push landing before anyone submits, and
    record_pr_approval normally runs at publish time, so that window has no snapshot
    by construction. A project with a snapshot gets the full provenance check on top
    (pr_approval_status); one without is judged from the PR alone
    (approval_currency), and a port still awaiting its first approval is not drift
    and is not reported."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    rows = []
    for name, d, _where in all_records():
        if d.get("pr_state") or moatlib.release_delivered(d):
            continue          # already published, or a release already tagged
        url = (d.get("pr_approval") or {}).get("review_pr") or d.get("review_pr")
        if not url:
            continue          # no review PR for an approval to drift from
        if d.get("pr_approval"):
            code, why = moatlib.pr_approval_status(name, live=True)
            if code != "ok":
                rows.append({"name": name, "code": code, "why": why, "url": url})
            continue
        pr = moatlib.fetch_review_pr(url)
        if pr is None:
            # An outage is not an answer; see publishable().
            rows.append({"name": name, "code": "unreachable",
                         "why": f"could not reach the review PR at {url}", "url": url})
            continue
        code, why = moatlib.approval_currency(pr)
        if code != "ok" and code != "withdrawn":
            rows.append({"name": name, "code": code, "why": why, "url": url})
    return rows


def refresh_approval(r):
    """Surface the overtaken approval on its review PR and ask for a fresh one.

    A plain APPROVED review is dismissed, so the PR stops displaying "Approved" for
    content nobody approved. An approval given as a `/moat approve` comment -- the
    form every self-authored review PR uses, since GitHub greys out the button for
    the author -- has no green state to mislead anyone and GitHub's dismissal
    endpoint takes only APPROVED review objects, so for those the stale notice is a
    comment on the PR. The submission gate refuses either way; this is about what a
    human reading the page is told. No review re-request: on a self-authored PR the
    approver IS the author, and GitHub refuses a review request naming the author.

    This is our own fork, inside the autonomy boundary -- unlike anything upstream,
    which always needs its own explicit yes."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    pr = moatlib.fetch_review_pr(r["url"])
    if pr is None:
        return False
    review = moatlib._approving_review(pr)
    if review is None:
        return False
    slug, num = pr["slug"], pr["number"]
    msg = (f"This approval is stale: {r['why']}.\n\n"
           "The approval covered the code, title and body as they stood when it was "
           "given, so it no longer describes what would be submitted upstream. "
           "Nothing is published while it is stale. Please re-approve if the change "
           "still looks right.")
    if review.get("id") and review.get("state") == "APPROVED":
        return gh_json(["api", "-X", "PUT",
                        f"repos/{slug}/pulls/{num}/reviews/{review['id']}/dismissals",
                        "-f", f"message={msg}", "-f", "event=DISMISS"]) is not None
    res = _run(["gh", "pr", "comment", r["url"], "--body", msg],
                         capture_output=True, text=True, timeout=90)
    return res.returncode == 0


def report_approvals(apply):
    rows = approval_drift()
    actionable = [r for r in rows if r["code"] in ACTIONABLE_APPROVAL]
    print(f"upstream: {len(rows)} approval(s) no longer current, "
          f"{len(actionable)} actionable\n")
    for r in rows:
        tag = "STALE" if r["code"] in ACTIONABLE_APPROVAL else r["code"].upper()
        print(f"  {tag:16} {r['name']:26} {r['why']}")
    if not rows:
        return 0
    if not apply:
        if actionable:
            print(f"\n  --apply marks {len(actionable)} overtaken approval(s) stale on "
                  f"their review PR (dismissed, or a comment where nothing is "
                  f"dismissible) and asks for a fresh one.")
        return 0
    for r in actionable:
        done = refresh_approval(r)
        print(f"  {'marked stale, fresh approval requested' if done else 'COULD NOT mark stale'} {r['name']}")
    return 0


def publishable(only=None):
    """Ports whose review PR carries a standing approval and are ready to submit.

    Returns (ready, unreachable). This is what makes clicking Approve mean something.
    It looks for the approval on GitHub rather than for a snapshot in our files,
    because the click is the whole signal -- a project nobody has run
    record-pr-approval on yet is exactly the case that needs finding.

    A review PR we cannot READ is returned separately rather than skipped, because
    those two answers are not the same and this printed the wrong one for both. "Not
    approved" is a fact about the port; "could not reach GitHub" is a fact about the
    network, and folding it into a count of zero says nothing is waiting when a
    finished, approved port may be. It happened on an ordinary day: the GraphQL
    endpoint timed out while REST kept working, `fetch_review_pr` opens with a
    `gh pr view --json` call, and `--publish` reported "0 approved port(s) awaiting
    submission" while marian-dev sat approved -- with orient.sh, which greps this
    output for READY, going quiet along with it.

    The rest of this file already settled the principle three times over: an
    unreachable review PR refuses rather than passing (pr_approval_status), an
    unreachable remote is a warning and not a clean bill (existing_claim), and
    "nothing released" is not "nothing waiting" (release-forks). This was the one
    place still reading an outage as an answer."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    out, unreachable, objected = [], [], []
    for name, d, _where in all_records(only):
        url = (d.get("pr_approval") or {}).get("review_pr") or d.get("review_pr")
        if not url or d.get("pr_state"):
            continue                      # no review PR, or already submitted
        if moatlib.release_line(d):
            continue                      # never published; --finish-release
        pr = moatlib.fetch_review_pr(url)
        if pr is None:
            unreachable.append({"name": name, "url": url})
            continue
        if moatlib._approving_review(pr) is None:
            # Not approved is a real answer, but a standing /moat objection or a
            # command the gate did not recognize is also WORK -- route to the
            # porter, or fix the typo -- and skipping it silently hid both.
            blockers, _notes = moatlib.moat_command_audit(pr)
            if blockers:
                objected.append({"name": name, "url": url, "why": blockers})
            continue
        out.append({"name": name, "url": url, "pr": pr,
                    "title": pr.get("title") or "", "body": pr.get("body") or ""})
    return out, unreachable, objected


def review_candidates():
    """Ports whose gates are met and which have no review PR yet.

    The gap this fills: everything after a review PR existed was automated -- fetch
    it, snapshot the approval, verify it still covers the content, publish -- and
    nothing opened one. Twenty-eight ports sat PR-ready with none open.

    A finished (merged or closed) upstream PR is not terminal here: a project whose
    branch moved past what that PR shipped is a FOLLOW-UP candidate, and its review
    PR carries exactly that delta -- opening one archives the finished PR into
    pr_history (moatlib.archive_pr) and the round repeats the first PR's whole
    contract. A follow-up held only by coverage gates is reported rather than
    silently skipped, because no other list names it; a finished PR with nothing
    new past it stays silent, which is most of the fleet."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    out = []
    for name in sorted(moatlib.all_projects()):
        d, _where = moatlib.project_record(name)
        if d is None:
            continue
        if d.get("maintained"):
            # Upstream adopted the fork by reference: no follow-up PR will ever
            # re-offer what a maintainer declined, so this is not a candidate --
            # not a blocked one, not any kind. Sync rounds (--fix-review) carry
            # its later work.
            continue
        followup = d.get("pr_state") in ("merged", "closed")
        if not followup and (d.get("review_pr") or d.get("pr_state")
                             or d.get("pr_url")):
            continue
        fork = (d.get("fork_url") or "").replace("https://github.com/", "")
        branch = d.get("fork_branch") or moatlib.PORT_BRANCH
        base = d.get("fork_default_branch") or "main"
        ready, blocking, _ = moatlib.pr_ready(name)
        if not ready:
            # The pr-exists refusals (open PR, nothing past the finished one, no
            # recorded baseline) are the routine fleet and stay silent, as does
            # every first-PR project still mid-pipeline. What must not stay
            # silent is a follow-up delta held only by gates.
            if followup and fork and blocking \
                    and not any(g == "pr-exists" for g, _s in blocking):
                out.append({"name": name, "fork": fork, "branch": branch,
                            "base": base, "followup": d.get("pr_number"),
                            "problem":
                                f"follow-up to {d.get('pr_state')} PR "
                                f"#{d.get('pr_number')} (delta "
                                f"{(d.get('published_sha') or '?')[:12]}.."
                                f"{(d.get('head_sha') or '?')[:12]}) blocked: "
                                + ", ".join(f"{p}={s}" for p, s in blocking)})
            continue
        if not fork:
            continue
        row = {"name": name, "fork": fork, "branch": branch, "base": base,
               "problem": None, "release": moatlib.release_line(d)}
        if followup:
            # Old records carry only pr_url; the number gates archive_pr AND every
            # "[follow-up to #N]" branch downstream, so derive it rather than
            # silently degrading a follow-up to a first PR (cubvh, 2026-08-26: the
            # review PR opened but the finished PR was never archived because this
            # field was None).
            row["followup"] = (d.get("pr_number")
                               or (lambda n: int(n) if n else None)(
                                   moatlib._pr_ref(d.get("pr_url"))[1]))
            row["prior_url"] = d.get("pr_url")
            row["base_sha"] = d.get("published_sha")
            # The review diff is judged against the fork's default branch, so
            # the mirror must already contain what the finished PR shipped:
            # behind the merge, base...branch replays the finished round in
            # front of the reviewer -- a wrong diff, not a smaller one.
            sync = gh_json(["api",
                            f"repos/{fork}/compare/{base}...{row['base_sha']}",
                            "--jq", "{status: .status}"])
            if not sync or not sync.get("status"):
                row["problem"] = (f"cannot compare {base}..."
                                  f"{row['base_sha'][:12]} on the fork")
                out.append(row)
                continue
            if sync["status"] not in ("behind", "identical"):
                row["problem"] = (
                    f"the fork's {base} does not contain {row['base_sha'][:12]}, "
                    f"the tip PR #{row['followup']} finished with -- fast-forward "
                    f"the mirror from upstream first (a squash-merged PR needs a "
                    f"person: `moatlib.py accept-squash {name} <squash-sha> --by "
                    f"<person>` makes a tree-identical squash commit the baseline)")
                out.append(row)
                continue
            tip = gh_json(["api", f"repos/{fork}/git/ref/heads/{branch}",
                           "--jq", "{sha: .object.sha}"])
            if not tip or not moatlib.same_commit(tip.get("sha") or "",
                                                  d.get("head_sha") or ""):
                row["problem"] = (
                    f"{branch} is at {((tip or {}).get('sha') or '?')[:12]} on "
                    f"the fork but the record says head_sha "
                    f"{(d.get('head_sha') or '?')[:12]}")
                out.append(row)
                continue
            row["tip"] = tip["sha"]
        # The port branch has to exist and differ from the base. pr_ready never
        # checked this, so a fork with no port at all could present as ready.
        cmp = gh_json(["api", f"repos/{fork}/compare/{base}...{branch}",
                       "--jq", "{commits:.total_commits,files:(.files|length)}"])
        if not cmp:
            row["problem"] = f"cannot compare {base}...{branch} on the fork"
            out.append(row)
            continue
        if not cmp.get("commits"):
            row["problem"] = f"{branch} has no commits over {base}"
            out.append(row)
            continue
        row.update({"commits": cmp["commits"], "files": cmp["files"]})
        out.append(row)
    return out


def approval_instructions(head, what, review_url=None):
    """The opening of the comment that tells the approver how to approve.

    The approval line names the commit, because a conversation comment carries none
    of its own: without the sha the gate could only compare dates, and a commit made
    before the approval and pushed after it has an old date. `head` is the review
    PR's head when the comment is posted; None prints a placeholder instead."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    sha = head[:12] if head else "<the head commit's sha>"
    return (
        f"To approve {what}, leave a comment containing this line by itself:\n\n"
        f"```\n{moatlib.APPROVE_COMMAND} {sha}\n```\n\n"
        f"The sha is the commit you are approving: the head of this pull request "
        f"as you reviewed it (at least 7 characters; the Commits tab shows it). An "
        f"approval that names any other commit than the current head does not "
        f"count, which is what stops a later push from riding out on it.\n\n"
        f"To send it back to the porter instead:\n\n"
        f"```\n{moatlib.CHANGES_COMMAND}\n```\n\n"
        f"Both are commands because GitHub greys out the Approve and Request Changes "
        f"buttons for a pull request's author, and this PR was opened on your "
        f"credentials. Your latest command is the one that stands, and a command "
        f"quoted in a code fence -- like the two above -- is ignored.\n\n"
        f"Either box works: an ordinary conversation comment, or a review comment "
        f"(*Review changes -> Comment*"
        + (f", or `gh pr review {review_url} --comment --body "
           f"'{moatlib.APPROVE_COMMAND} {sha}'`" if review_url else "")
        + "). GitHub records which commit a review was written against, so in the "
          "review form the sha may be left off; in a conversation comment it is "
          "required.")


def _pr_head(url):
    """The head commit of a pull request we just opened, or None."""
    d = gh_json(["pr", "view", url, "--json", "headRefOid"])
    return (d or {}).get("headRefOid") or None


def open_review_pr(row, title, body, apply=False):
    """Open the review PR on our own fork. The title and body ARE the upstream PR's,
    so they are checked for in-house vocabulary before anyone sees them -- this is
    the last point where that is cheap to fix."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    import jargon
    import prose

    # Attached before the checks below, not after, so the note is scanned like the
    # rest of the body and shown in the --review preview exactly as it will publish.
    # Not on a release line: its review PR is the sign-off itself and nothing is
    # republished to an upstream maintainer, who is who the note addresses.
    if not row.get("release"):
        body = with_submission_note(body)

    terms, allow = jargon.load()
    hits = (jargon.scan_text(title, "title", terms, allow)
            + jargon.scan_text(body, "body", terms, allow))
    # The BRANCH too, not just the title and body. Every commit on it ships upstream
    # whichever round wrote it, and the porter's own check is an instruction nothing
    # verified: faster-gaussian-splatting carried "Strategy B (torch hipify)" in the
    # commit its branch starts from through a full review and a changes-requested
    # round, because each round scanned only what that round added. This is the last
    # point where fixing it is cheap -- after the review PR, a rewrite costs every
    # architecture its validation.
    try:
        if row.get("followup"):
            # A follow-up branch reaches back through commits the finished PR
            # already shipped, so base..branch would re-judge a round that is
            # already upstream. This round's upstream-visible content is the
            # delta past what shipped, scanned like a fix round's -- from a
            # local clone when one holds both commits, over the API otherwise.
            hits += _fix_delta_hits(row["fork"], row["base_sha"],
                                    row.get("tip") or row["branch"],
                                    clone=REPO / "projects" / row["name"] / "src")
        else:
            repo, commits, diff = jargon.port_range(row["name"])
            hits += jargon.scan_commits(repo, commits, terms, allow)
            hits += jargon.scan_diff(repo, diff, terms, allow)
    except ValueError as e:
        # Never silently skip. A gate that cannot run is not a gate that passed.
        return ("jargon", f"cannot check the branch for in-house vocabulary: {e}")
    if hits:
        return ("jargon", "in-house vocabulary an external maintainer will not know: "
                + ", ".join(sorted({h[2] for h in hits})))
    wrapped = prose.check(title, "title") + prose.check(body, "body")
    if wrapped:
        return ("wrapped", wrapped[0])
    if row.get("problem"):
        return ("blocked", row["problem"])
    if not apply:
        return ("would-open",
                f"{row['fork']}: {row['branch']} -> {row['base']} "
                f"({row['commits']} commits, {row['files']} files"
                + (f"; follow-up to PR #{row['followup']}, delta past "
                   f"{row['base_sha'][:12]}" if row.get("followup") else "")
                + ("; release line: approval tags and freezes, never merges"
                   if row.get("release") else "")
                + f")\n\n{title}\n\n{body}")
    if row.get("followup"):
        # The finished PR becomes history BEFORE anything external happens: if
        # the create below fails, the record is an ordinary review-passed
        # candidate and a retry re-enters here, while the reverse order could
        # open a review PR no record explains. set_review_pr below then records
        # the new round's review PR on the archived record.
        try:
            moatlib.archive_pr(row["name"])
        except Exception as e:              # noqa: BLE001 - reported, not raised
            return ("error", f"could not archive the finished PR "
                             f"#{row['followup']}: {e}")
    r = _run(["gh", "pr", "create", "--repo", row["fork"],
                        "--head", row["branch"], "--base", row["base"],
                        "--title", title, "--body", body],
                       capture_output=True, text=True, timeout=90)
    if r.returncode:
        return ("error", (r.stderr or r.stdout).strip())
    url = r.stdout.strip().splitlines()[-1]
    moatlib.set_review_pr(row["name"], url)
    unlanded = _land_local_record(row["name"], f"{row['name']}: review PR opened -- {url}")
    if unlanded:
        print(f"  WARNING {row['name']}: {unlanded}", file=sys.stderr)
    # How to approve goes in a COMMENT, never in the body: the body is republished
    # verbatim as the upstream pull request, and an external maintainer has no use for
    # our approval command.
    _run(
        ["gh", "pr", "comment", url, "--body",
         approval_instructions(_pr_head(url) or row.get("tip"), "this port", url)
         + "\n\n"
         + (f"This is a release sign-off. Approving tags the approved commit, "
            f"closes this pull request WITHOUT merging it and freezes "
            f"`{row['branch']}`; never merge it, because `{row['base']}` must stay "
            f"an exact copy of upstream's branch. Anything pushed afterwards, or any "
            f"edit to the title or body, voids the approval and needs a fresh one."
            if row.get("release") else
            "The title and body above are what gets opened upstream, verbatim, so "
            "approving here approves all three: the code, the title and the body. "
            "Anything pushed afterwards, or any edit to the title or body, voids it "
            "and needs a fresh one.")
         + (f"\n\nThis is a follow-up to {row.get('prior_url') or 'the previous pull request'}, "
            f"which is finished: only the delta since it is under review here, and "
            f"publishing opens a new upstream pull request carrying it."
            if row.get("followup") else "")],
        capture_output=True, text=True, timeout=90)
    return ("opened", url)


def _land_local_record(name, message):
    """Commit and push a record a moatlib setter wrote into this working tree.

    `save_record` writes a fact to the project's branch when the record lives on one,
    but when it resolves to this checkout (a trunk-resident project, or standing on
    `port/<name>`) it only rewrites the local status.json and leaves the commit to the
    caller. Every caller here records something GitHub already shows -- a review PR, an
    upstream PR, an approval, a merged round -- so leaving it uncommitted means every
    other checkout keeps the stale state: cuda_voxelizer's upstream PR went unrecorded
    for a day and TornadoVM's review PR was invisible to the next publish run. Returns
    None when nothing was left behind, else what went wrong."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    r = _run(["git", "status", "--porcelain", "--", f"projects/{name}/status.json"],
             cwd=str(REPO), capture_output=True, text=True)
    if not r.stdout.strip():
        return None
    # On the trunk the push is judged on the README table too, and the record just
    # written changes it; regenerate it into the same commit rather than fail the push.
    extra = []
    if moatlib.current_branch() == "main":
        _run([sys.executable, _tool("gen_readme.py")], cwd=str(REPO),
             capture_output=True, text=True, env=_tool_env())
        extra = ["README.md"]
    try:
        if moatlib.commit_project(name, message, extra_paths=extra):
            return None
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        return f"recorded in this checkout but could not commit it: {e}"
    return ("recorded in this checkout but the commit did not push; run "
            f"`{PY} utils/moatlib.py commit-project {name} \"{message}\"`")


def pending_optout_problems(name):
    """Why a request to stop that has not reached the trunk yet binds this project.

    An opt-out is written to data/optout.json and reaches the trunk through a pull
    request; until that merges, origin/main -- which is all pr_ready reads -- does
    not have it, and a publish run on another host went ahead. `optout.py record`
    therefore also pushes the registry to its own branch at once, and the two
    writes to somebody else's repository read that branch here before acting."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    import optout
    full = moatlib.upstream_full_name(name) or ""
    entry, problem = optout.pending_for(full, repo=REPO)
    if problem:
        return [f"{problem} -- a request to stop that cannot be read is not a "
                f"request that was never made"]
    if entry:
        return [f"opted-out: {entry.get('who')} asked not to receive pull requests "
                f"from this effort ({entry.get('source')}); recorded on the "
                f"{optout.PENDING_BRANCH} branch, not yet on the trunk"]
    return []


def publish_blockers(name, row):
    """Everything that must hold before a port is submitted upstream, as a list of
    reasons it must not be. Checked at publish time rather than trusted from earlier:
    a gate that passed when the reviewer looked is not evidence about now."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    import jargon
    import prose

    bad = []
    # The approval must still cover this exact content. Judged from the PR itself,
    # not from our snapshot: a port approved five minutes ago has no snapshot yet,
    # and that is the case this whole path exists to catch.
    code, why = moatlib.approval_currency(row["pr"])
    if code != "ok":
        bad.append(f"approval {code}: {why}")
    # Every /moat command on the review PR, judged again at the last gate before
    # anything opens upstream. approval_currency already refuses on these; this
    # repeats the check independently so a drift between the two implementations
    # fails closed rather than publishing over an objection nobody re-read.
    blockers, _notes = moatlib.moat_command_audit(row["pr"])
    bad += blockers
    # The approved page must be a review of THIS project's validated commit.
    d, _where = moatlib.project_record(name)
    if d is None:
        bad.append(f"no record for {name} in this checkout or on the refs")
    else:
        bad += moatlib.review_pr_binding_problems(d, row["pr"])
    # pr_ready below reads the opt-out and disposition registries from the trunk.
    if not moatlib.refresh_trunk_data():
        bad.append("could not fetch origin/main, so the opt-out and disposition "
                   "records may be out of date -- a request to stop that cannot be "
                   "read is not a request that was never made")
    bad += pending_optout_problems(name)
    # Gates, clean fork, no terminal outcome, no PR already open.
    ready, blocking, _ = moatlib.pr_ready(name)
    if not ready:
        bad.append("not PR-ready: " + ", ".join(f"{p}={s}" for p, s in blocking))
    # Licence is checked inside pr_ready, so it is already covered above. Nothing to
    # repeat here: one implementation, every route upstream.
    # The title and body are about to become upstream-visible.
    terms, allow = jargon.load()
    hits = (jargon.scan_text(row["title"], "title", terms, allow)
            + jargon.scan_text(row["body"], "body", terms, allow))
    if hits:
        bad.append("in-house vocabulary in the title/body: "
                   + ", ".join(sorted({h[2] for h in hits})[:4]))
    # The BRANCH again, not just the title and body, and read from the PR itself
    # rather than a local clone so it runs on submission hosts that never built the
    # port. The open-time scan cannot see a commit that landed between the review PR
    # opening and the approval -- the approval is given against the new tip, so the
    # staleness check will not catch it either -- and this is the last gate before
    # that commit ships.
    pr = row["pr"]
    msgs = _run(
        ["gh", "api", "--paginate",
         f"repos/{pr['slug']}/pulls/{pr['number']}/commits",
         "--jq", "[.[] | {sha: .sha[0:9], message: .commit.message}]"],
        capture_output=True, text=True, timeout=90)
    # One commit message at a time, and one file's added lines at a time: joined
    # into one text, a single unclosed code fence in any of them hid every message
    # and every file after it from the scan.
    commits = None if msgs.returncode else moatlib._parse_json_pages(msgs.stdout)
    if commits is None:
        bad.append("cannot re-check the branch's commit messages for in-house "
                   "vocabulary (gh api failed) -- a gate that cannot run is not a "
                   "gate that passed")
    else:
        bhits = jargon.scan_units([(c.get("sha") or "?", c.get("message") or "")
                                   for c in commits], "branch commit", terms, allow)
        added, why = _pr_added_lines(pr["slug"], pr["number"], row["url"])
        if added is None:
            bad.append("cannot re-check the branch's added lines for in-house "
                       f"vocabulary ({why})")
        else:
            bhits += jargon.scan_units(added, "branch added lines", terms, allow)
        if bhits:
            bad.append("in-house vocabulary on the branch: "
                       + ", ".join(sorted({h[2] for h in bhits})[:4]))
    # The approved title and body are about to be republished verbatim upstream, so
    # they are checked here too rather than trusted from when the review PR was
    # opened -- a maintainer may have asked for an edit, and an edit is where
    # hand-wrapping (and a stray em-dash or miscased ROCm) creeps back in.
    bad += prose.check(row["title"], "title")
    bad += prose.check(row["body"], "body")
    # The disclosure has to survive to the thing that actually gets opened. It is
    # added when the review PR is opened, so its absence here means the body was
    # edited afterwards -- which voids the approval anyway, and this says why.
    if SUBMISSION_MARKER not in (row["body"] or ""):
        bad.append("the body no longer says the change was AI-prepared and "
                   "human-approved, or where to opt out; restore the note from "
                   "upstream.py SUBMISSION_NOTE and get a fresh approval")
    return bad


def fork_branch_tip(fork_url, branch):
    """The commit `branch` points at on the fork right now, or None if it cannot
    be read. Asked of the remote itself, not of a clone or of the API: this is the
    last look before a branch NAME is handed to GitHub as a pull request's head."""
    ls = _run(["git", "ls-remote", fork_url, f"refs/heads/{branch}"],
              capture_output=True, text=True, timeout=60)
    if ls.returncode:
        return None
    return (ls.stdout.split() or [None])[0]


def open_upstream(name, row, approved=None):
    """Open the upstream PR with the approved title and body, verbatim.

    The record is resolved across refs like everything else here: a project with a
    standing approval and no PR yet lives on its own `port/<name>` branch by
    construction, so reading the working tree found nothing unless the session
    happened to be standing on that branch.

    `approved` is the commit the approval covers. `gh pr create --head` takes a
    branch name, not a commit, and the approval was judged minutes ago -- before
    its snapshot was committed and pushed through the pre-push gates -- while the
    port branch is not frozen until the upstream PR exists. So the branch is read
    from the fork immediately before the create and the create is refused unless
    it still points at the approved commit, and the new PR's head is read back
    afterwards: a push that lands in the last instant is then reported for what
    it is instead of being recorded as the approved commit."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    d, _where = moatlib.project_record(name)
    if d is None:
        return (None, f"no record for {name} in this checkout or on the refs")
    approved = approved or (row.get("pr") or {}).get("headRefOid")
    if not approved:
        return (None, "the approved commit is not known, so the branch cannot be "
                      "checked against it; nothing was opened")
    slug = d["upstream_url"].split("github.com/", 1)[-1]
    fork_owner = d["fork_url"].split("github.com/", 1)[-1].split("/")[0]
    branch = d.get("fork_branch") or moatlib.PORT_BRANCH
    # The fork's default branch is kept a clean mirror of upstream's, so it IS the
    # upstream base. Formerly upstream.json.default_branch, which disagreed with this
    # field on 10 projects until GitHub was asked which was right.
    base = d.get("fork_default_branch") or "main"

    # The one write to a repo we do not own, and the only one MOAT makes without a
    # person at the keyboard. It goes to the gh binary directly, past the PATH guard
    # that refuses foreign writes from a shell: every check that earns this call --
    # the recorded approval re-read from GitHub, the licence gate, every required
    # coverage gate, the jargon scan -- has already run above. Trusted code proves its
    # own case; it does not ask the guard to recognise it. (The guard's first version
    # tried to recognise it by process ancestry, which any enclosing shell's command
    # line could satisfy, and two comments reached a live upstream issue as a result.)
    import gh_guard
    real = gh_guard.real_gh()
    if real is None:
        return (None, "gh is not installed")
    tip = fork_branch_tip(d["fork_url"], branch)
    if not tip:
        return (None, f"cannot read {branch} on the fork ({d['fork_url']}) to "
                      f"confirm it still holds the approved commit; nothing was "
                      f"opened")
    if not moatlib.same_commit(tip, approved):
        return (None, f"the fork's {branch} is now at {tip[:12]}, not the approved "
                      f"{approved[:12]} -- something was pushed after the approval "
                      f"was judged; nothing was opened. Record the push with "
                      f"advance-head, revalidate, and get a fresh approval")
    r = _run(
        [real, "pr", "create", "--repo", slug, "--base", base,
         "--head", f"{fork_owner}:{branch}", "--title", row["title"],
         "--body", row["body"]],
        capture_output=True, text=True, cwd=str(REPO))
    if r.returncode:
        return (None, (r.stderr or r.stdout).strip().splitlines()[-1][:200])
    url = next((l.strip() for l in r.stdout.splitlines()
                if "github.com" in l and "/pull/" in l), "")
    num = url.rstrip("/").rsplit("/", 1)[-1]
    # What did GitHub actually open? The branch name was resolved on their side.
    shown = None
    if url:
        back = _run([real, "pr", "view", url, "--json", "headRefOid"],
                    capture_output=True, text=True, timeout=90, cwd=str(REPO))
        try:
            shown = json.loads(back.stdout).get("headRefOid") if not back.returncode \
                else None
        except (ValueError, AttributeError):
            shown = None
    moved = bool(shown) and not moatlib.same_commit(shown, approved)
    # Called rather than shelled out to, so a record that will not write is reported
    # here instead of vanishing into a subprocess nobody read the exit code of. The PR
    # is already open at this point, so failing to record it is worth saying loudly.
    # A PR that opened on the wrong commit is still recorded as OPEN -- that is what
    # freezes the branch against further pushes -- but with the commit it really
    # shows, never the approved one.
    try:
        moatlib.set_pr_open(name, url, num, published_sha=shown if moved else None)
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        return (url, f"opened {url} but could NOT record it: {e}")
    unlanded = _land_local_record(name, f"{name}: upstream PR opened -- {url}")
    if moved:
        return (url, f"UNAPPROVED CONTENT IS UPSTREAM: {url} opened showing "
                     f"{shown[:12]}, but the approval covers {approved[:12]} -- the "
                     f"fork's {branch} moved between the last check and the create. "
                     f"The PR is recorded as open (which freezes {branch}) with "
                     f"published_sha {shown[:12]}; it is NOT recorded as the approved "
                     f"commit, and the review PR {row.get('url')} was left open. A "
                     f"person must now decide, on GitHub: close {url}, or keep it and "
                     f"have the commits past {approved[:12]} reviewed (compare "
                     f"{approved[:12]}...{shown[:12]} on the fork). Nothing here will "
                     f"close or change an upstream pull request by itself"
                     + (f"; also: {unlanded}" if unlanded else ""))
    if unlanded:
        return (url, f"opened {url}; {unlanded}")
    if url and not shown:
        return (url, f"opened {url}, but its head could not be read back to confirm "
                     f"it shows the approved {approved[:12]} -- check it by hand "
                     f"(`gh pr view {url} --json headRefOid`). The review PR was "
                     f"left open until that is confirmed")

    # The review PR has done its job -- the change it was reviewing is now in front of
    # the maintainers. Close it pointing at where the conversation continues, rather
    # than leaving an approved PR open forever looking like outstanding work. Closing
    # keeps the review thread readable; only the branch it reviewed matters now, and
    # that branch is the upstream PR's head.
    if url:
        _run(
            ["gh", "pr", "close", row["url"], "--comment",
             f"Submitted upstream as {url} with the title and body approved here. "
             f"Closing this review PR; the discussion continues on the upstream one."],
            capture_output=True, text=True, cwd=str(REPO))
    return (url, None)


def report_publish(apply, only=None):
    rows, unreachable, objected = publishable(only)
    print(f"upstream: {len(rows)} approved port(s) awaiting submission"
          + (f", {len(objected)} with a standing objection" if objected else "")
          + (f", {len(unreachable)} review PR(s) UNREACHABLE" if unreachable else "")
          + "\n")
    for r in objected:
        print(f"  OBJECTED   {r['name']:26} {r['why'][0][:78]}")
        for b in r["why"][1:]:
            print(f"             {'':26} {b[:78]}")
    if objected:
        print(f"  a standing objection routes the port back to the porter; publish "
              f"stays closed until the objector posts {'/moat approve'!r}\n")
    ready, held = [], []
    for r in rows:
        bad = publish_blockers(r["name"], r)
        (held if bad else ready).append({**r, "blockers": bad})
    clone_less = [r for r in ready
                  if not (REPO / "projects" / r["name"] / "src").is_dir()]
    for r in ready:
        print(f"  READY      {r['name']:26} \"{r['title'][:58]}\"")
    if clone_less:
        # pr_ready's cleanliness gate has nothing to judge without the clone, and
        # saying nothing read as "checked and clean" on submission hosts that had
        # never built the port. The check binds where the validations ran.
        print(f"  note: no local fork clone for "
              f"{', '.join(r['name'] for r in clone_less)} -- fork cleanliness was "
              f"not re-checked here, only on the hosts that validated")
    for r in held:
        print(f"  HELD       {r['name']:26} {r['blockers'][0][:78]}")
        for b in r["blockers"][1:]:
            print(f"             {'':26} {b[:78]}")
    # Printed even with --apply, and before anything is opened: a run that could not
    # read some review PRs has not seen the whole picture, and saying so is the point.
    for r in unreachable:
        print(f"  UNREACHABLE {r['name']:25} could not read {r['url']}")
    if unreachable:
        print(f"\n  {len(unreachable)} review PR(s) could not be read, so their approval "
              f"state is UNKNOWN -- that is not the same as nothing to submit. Re-run "
              f"when GitHub is reachable.")
    if not apply:
        if ready:
            print("\n  --apply --name <project> opens that one upstream PR with "
                  "the approved title and body.")
        return 0
    for r in ready:
        # Snapshot the approval BEFORE publishing, so the record of who authorised
        # this exists even if the PR creation then fails. The snapshot re-reads the
        # review PR and re-judges it, so it also says which commit is approved NOW.
        try:
            snap = moatlib_record(r["name"])
        except Exception as e:                      # noqa: BLE001 - reported, not raised
            print(f"  FAILED to record the approval for {r['name']}: {e}")
            continue
        judged = (r.get("pr") or {}).get("headRefOid")
        approved = (snap or {}).get("head_sha")
        sys.path.insert(0, str(TOOLS_ROOT / "utils"))
        import moatlib
        if not approved or not judged or not moatlib.same_commit(approved, judged):
            print(f"  FAILED: {r['name']}: the gates were judged at "
                  f"{(judged or '?')[:12]} but the approval now recorded covers "
                  f"{(approved or '?')[:12]} -- the review PR moved during this "
                  f"run; nothing was opened")
            continue
        url, err = open_upstream(r["name"], r, approved=approved)
        if url and err:          # the PR is open but the record did not take
            print(f"  PARTIAL  {r['name']}: {err}")
        else:
            print(f"  {'opened ' + url if url else 'FAILED: ' + (err or '?')}  ({r['name']})")
    return 0


def moatlib_record(name):
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    a = moatlib.record_pr_approval(name)
    unlanded = _land_local_record(name, f"{name}: approval recorded")
    if unlanded:
        raise RuntimeError(unlanded)
    return a


# ---- fix rounds: review and merge ------------------------------------------
#
# While an upstream PR is open its head branch is upstream-visible, so fixes stage
# on `moat-fix-<pr#>` (moatlib.fix_branch) and reach the PR only here: a person
# approves the delta on a fork review PR, and --merge-fix fast-forwards the PR
# branch to exactly the approved tip. The same contract as --publish: the one
# write is mechanical because a person approved exactly that content, and every
# check re-runs live at merge time.

# The fix review PR's body section that becomes the upstream reply, posted
# verbatim as a comment on the upstream PR after the merge. Approving the PR
# approves it along with the code. No section means no comment is posted.
REPLY_HEADING = "## Upstream reply"


def fix_reply_of(body):
    """The reply text a fix review PR's body carries, or None.

    The section ENDS at the next heading of the same level or higher, not at the end
    of the body. Everything it contains is posted in a stranger's repository
    (verbatim, behind the standing REPLY_NOTE disclosure line), so a `## Notes`
    written for our own eyes after the reply must not travel with it. Fenced blocks are skipped when looking for that heading, the
    same way jargon.scan_text skips them: a reply that quotes a shell comment is
    quoting, not starting a new section."""
    out, collecting, in_fence = [], False, False
    for line in (body or "").splitlines():
        stripped = line.strip()
        if collecting:
            if stripped.startswith("```"):
                in_fence = not in_fence
            elif not in_fence and re.match(r"^#{1,2}\s+\S", stripped):
                break
            out.append(line)
        elif stripped == REPLY_HEADING:
            collecting = True
    return "\n".join(out).strip() if collecting else None


def _delta_hits_local(clone, base, head, terms, allow):
    """The delta scan done in a clone that has both commits, or None if it does not.

    Preferred over the API because it reads the WHOLE delta: `compare` caps its
    answer, and this scan is the last thing between in-house vocabulary and a
    stranger's repository."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import jargon
    if not (clone / ".git").exists():
        return None
    for rev in (base, head):
        if _run(["git", "-C", str(clone), "cat-file", "-e", f"{rev}^{{commit}}"],
                          capture_output=True, text=True).returncode:
            return None
    # %x00 after each message and one unit per file, so every commit message and
    # every file is scanned by itself (see jargon.scan_text on unclosed fences).
    msgs = _run(["git", "-C", str(clone), "log", "--format=%B%x00",
                           f"{base}..{head}"], capture_output=True, text=True)
    diff = _run(["git", "-C", str(clone), "diff", f"{base}...{head}"],
                          capture_output=True, text=True)
    if msgs.returncode or diff.returncode:
        return None
    added = jargon.added_by_file(diff.stdout)
    # A sync round merges upstream's tip, so the delta also carries upstream's own
    # commits and code, which upstream already has and which are not ours to word.
    # Scan only what is new relative to every merged-in upstream parent.
    merges = _run(["git", "-C", str(clone), "rev-list", "--merges", "--parents",
                   f"{base}..{head}"], capture_output=True, text=True)
    if merges.returncode:
        return None
    theirs = sorted({p for l in merges.stdout.splitlines() for p in l.split()[2:]})
    if len(theirs) > 1:
        # Upstream's own merges come along too (GPUMD: 332 parents, one diff of
        # millions of lines each). A parent reachable from another one adds
        # nothing but time: subtracting fewer upstream lines can only keep more
        # lines in the scan, never fewer.
        independent = _run(["git", "-C", str(clone), "merge-base", "--independent",
                            *theirs], capture_output=True, text=True)
        if independent.returncode:
            return None
        theirs = sorted(independent.stdout.split())
    if theirs:
        msgs = _run(["git", "-C", str(clone), "log", "--format=%B%x00",
                     f"{base}..{head}", "--not", *theirs],
                    capture_output=True, text=True)
        if msgs.returncode:
            return None
        for parent in theirs:
            ours = _run(["git", "-C", str(clone), "diff", f"{parent}...{head}"],
                        capture_output=True, text=True)
            if ours.returncode:
                return None
            mine = {l[1:] for l in ours.stdout.splitlines()
                    if l.startswith("+") and not l.startswith("+++")}
            added = [(path, "\n".join(l for l in text.split("\n") if l in mine))
                     for path, text in added]
    hits = jargon.scan_units([(str(n), m) for n, m in
                              enumerate(msgs.stdout.split("\x00"), 1) if m.strip()],
                             "delta commit", terms, allow)
    return hits + jargon.scan_units(added, "delta added lines", terms, allow)


def _fix_delta_hits(fork, base, head, clone=None):
    """Jargon hits in the staged delta's commit messages and added lines.

    From a local clone when one holds both commits, else from the fork over the API
    so a host without a clone can still run the check. Raises ValueError when the
    comparison cannot be read OR came back truncated -- `compare` caps at 250
    commits and 300 files and omits `patch` on large ones, and a partial answer that
    reads like a clean one is worse than no answer. A gate that cannot run is not a
    gate that passed."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import jargon
    terms, allow = jargon.load()
    if clone is not None:
        local = _delta_hits_local(clone, base, head, terms, allow)
        if local is not None:
            return local
    cmp = gh_json(["api", f"repos/{fork}/compare/{base}...{head}",
                   "--jq", "{total: .total_commits, "
                           "commits: [.commits[].commit.message], "
                           "files: ((.files // []) | length), "
                           "nopatch: ([(.files // [])[] | select(.patch == null)] "
                           "| length), "
                           "patches: [(.files // [])[].patch // \"\"]}"])
    if cmp is None:
        raise ValueError(f"cannot read {fork} compare {base[:12]}...{head[:12]}")
    commits = cmp.get("commits") or []
    total = cmp.get("total")
    if total is not None and len(commits) < total:
        raise ValueError(f"{fork} compare returned {len(commits)} of {total} commits "
                         f"-- too large to scan over the API; run this from a host "
                         f"with the fork clone")
    if cmp.get("files", 0) >= 300 or cmp.get("nopatch"):
        raise ValueError(f"{fork} compare returned a truncated file list "
                         f"({cmp.get('files')} files, {cmp.get('nopatch')} without a "
                         f"patch) -- run this from a host with the fork clone")
    hits = []
    for msg in commits:
        hits += jargon.scan_text(msg, "delta commit", terms, allow)
    for n, patch in enumerate(cmp.get("patches") or [], 1):
        added = "\n".join(l[1:] for l in patch.splitlines()
                          if l.startswith("+") and not l.startswith("+++"))
        hits += jargon.scan_text(added, f"delta added lines (file {n})", terms, allow)
    return hits


def _pr_added_lines(slug, number, url):
    """The added lines of a PR's diff as [(file, text)], or (None, reason) when they
    cannot all be read.

    `gh pr diff` is refused for a diff over 20000 lines (HTTP 406), which a large port
    exceeds (TornadoVM's HIP backend is about 30000). The per-file listing has no such
    cap, so it is the fallback; it lists at most 3000 files and omits `patch` on a file
    too large to render, and either means a partial answer, which is refused rather
    than scanned -- a partial answer that reads like a clean one is worse than none."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import jargon
    diff = _run(["gh", "pr", "diff", url], capture_output=True, text=True, timeout=180)
    if not diff.returncode:
        return jargon.added_by_file(diff.stdout), None
    else:
        files = _run(["gh", "api", "--paginate", f"repos/{slug}/pulls/{number}/files",
                      "--jq", ".[] | {f: .filename, p: .patch, a: .additions}"],
                     capture_output=True, text=True, timeout=300)
        if files.returncode:
            return None, "gh pr diff and the PR file listing both failed"
        rows = [json.loads(l) for l in files.stdout.splitlines() if l.strip()]
        if len(rows) >= 3000:
            return None, f"the PR file listing stops at {len(rows)} files"
        # A binary file has no patch and no added lines; a text file too large to
        # render has added lines but no patch.
        nopatch = [r["f"] for r in rows if r.get("p") is None and r.get("a")]
        if nopatch:
            return None, (f"{len(nopatch)} file(s) listed without a patch, e.g. "
                          f"{nopatch[0]}")
        return [(r["f"], "\n".join(l[1:] for l in (r.get("p") or "").splitlines()
                                   if l.startswith("+") and not l.startswith("+++")))
                for r in rows], None


def _round_live(d, fix):
    """Is this staged round still backed by what makes it a round? A fix round
    needs its upstream PR open; a sync round needs the maintained ruling standing.
    A round whose backing vanished is not silently a different kind of round."""
    if fix.get("kind") == "sync":
        sys.path.insert(0, str(TOOLS_ROOT / "utils"))
        import moatlib
        return bool(d.get("maintained") or moatlib.release_delivered(d))
    return d.get("pr_state") == "open"


def fix_review_rows():
    """Staged fix and sync rounds whose gates are met, with no review PR yet."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    out = []
    for name, d, _where in all_records():
        fix = d.get("fix")
        if not fix or fix.get("review_pr") or not _round_live(d, fix):
            continue
        fork = (d.get("fork_url") or "").replace("https://github.com/", "")
        if not fork:
            continue
        ready, blocking, _ = moatlib.fix_ready(name)
        if not ready:
            out.append({"name": name, "fork": fork, "fix": fix,
                        "problem": "not fix-ready: "
                                   + ", ".join(f"{p}={s}" for p, s in blocking)})
            continue
        # Opening the PR writes the record. Finding out here beats finding out
        # after GitHub already has the PR and nothing points at it.
        writable, why = moatlib.record_writable_here(name)
        if not writable:
            out.append({"name": name, "fork": fork, "fix": fix, "problem": why})
            continue
        base = fix.get("base_sha")
        tip = gh_json(["api", f"repos/{fork}/git/ref/heads/{fix['branch']}",
                       "--jq", "{sha: .object.sha}"])
        if not tip or not tip.get("sha"):
            out.append({"name": name, "fork": fork, "fix": fix,
                        "problem": f"{fix['branch']} does not exist on the fork"})
            continue
        # Catch a round that would conflict with the live base BEFORE anyone is
        # asked to approve it. Only "conflict" blocks: a host with no clone
        # reports unknown and stays quiet, the usual backstop pattern, because
        # the merge gate re-runs this probe where the clone lives and refuses
        # there on unknown as well as on conflict.
        state, detail = base_conflict(name, d, tip["sha"])
        if state == "conflict":
            out.append({"name": name, "fork": fork, "fix": fix,
                        "problem": f"the staged tip conflicts with the upstream "
                                   f"base ({detail}) -- merge the base into "
                                   f"{fix['branch']} and resolve it first"})
            continue
        out.append({"name": name, "fork": fork, "fix": fix, "base": base,
                    "tip": tip["sha"], "problem": None,
                    "branch": fix["branch"], "pr_url": d.get("pr_url"),
                    "target": d.get("fork_branch") or moatlib.PORT_BRANCH})
    return out


def open_fix_review_pr(row, title, body, apply=False):
    """Open the fork review PR for a staged fix delta.

    Unlike open_review_pr, the title and body are NOT republished upstream -- the
    upstream-visible content is the delta's commits, scanned here, plus the
    optional reply section, scanned as the upstream prose it is about to become."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    import jargon
    import prose

    if row.get("problem"):
        return ("blocked", row["problem"])
    try:
        hits = _fix_delta_hits(row["fork"], row["base"], row["tip"],
                               clone=REPO / "projects" / row["name"] / "src")
    except ValueError as e:
        return ("jargon", f"cannot check the delta for in-house vocabulary: {e}")
    if hits:
        return ("jargon", "in-house vocabulary in the staged delta: "
                + ", ".join(sorted({h[2] for h in hits})))
    reply = fix_reply_of(body)
    if REPLY_HEADING in (body or "") and not reply:
        return ("reply", f"the body carries {REPLY_HEADING!r} with nothing under "
                         f"it -- drop the heading or write the reply")
    if reply and not row.get("pr_url"):
        # A release line's sync round has no upstream PR to reply on; refusing
        # here beats discovering it after the merge push already moved the branch.
        return ("reply", f"the body carries {REPLY_HEADING!r} but there is no "
                         f"upstream PR to post it on -- drop the section")
    if reply:
        terms, allow = jargon.load()
        rhits = jargon.scan_text(reply, "upstream reply", terms, allow)
        if rhits:
            return ("jargon", "in-house vocabulary in the upstream reply: "
                    + ", ".join(sorted({h[2] for h in rhits})))
        wrapped = prose.check(reply, "upstream reply")
        if wrapped:
            return ("wrapped", wrapped[0])
    if not apply:
        return ("would-open",
                f"{row['fork']}: {row['branch']} -> {row['target']} "
                f"(base {row['base'][:12]}, tip {row['tip'][:12]}"
                + (", carries an upstream reply" if reply else "")
                + f")\n\n{title}\n\n{body}")
    r = _run(["gh", "pr", "create", "--repo", row["fork"],
                        "--head", row["branch"], "--base", row["target"],
                        "--title", title, "--body", body],
                       capture_output=True, text=True, timeout=90)
    if r.returncode:
        return ("error", (r.stderr or r.stdout).strip())
    url = r.stdout.strip().splitlines()[-1]
    try:
        moatlib.set_fix_review_pr(row["name"], url)
        unlanded = _land_local_record(row["name"],
                                      f"{row['name']}: fix review PR opened -- {url}")
        if unlanded:
            raise RuntimeError(unlanded)
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        # The PR exists on GitHub now. Raising here would lose the URL and leave the
        # round still reading as "needs a review PR", which opens a second one.
        return ("unrecorded",
                f"opened {url} but could NOT record it: {e}\n"
                f"    record it by hand: {PY} utils/moatlib.py set-fix-review-pr "
                f"{row['name']} {url}")
    _run(
        ["gh", "pr", "comment", url, "--body",
         approval_instructions(row.get("tip"), "this fix round", url)
         + "\n\nApproving covers the commits on this branch"
         + (f" and the section under {REPLY_HEADING!r} in the body, which is "
            f"posted verbatim as a comment on the upstream pull request after "
            f"the merge, behind a standing line disclosing that it was drafted "
            f"by an AI assistant" if reply else "")
         + ". `utils/upstream.py --merge-fix --apply --name <project>` then "
           "fast-forwards the "
           "open upstream PR's branch to exactly the approved tip. Anything "
           "pushed afterwards, or any edit to the body, voids the approval and "
           "needs a fresh one."],
        capture_output=True, text=True, timeout=90)
    return ("opened", url)


def base_conflict(name, d, tip):
    """Test-merge a staged tip against the upstream PR's live base branch.

    The gap this closes: a fix round is cut from the published tip and judged
    against it, so nothing in the round's own gates looks at the base branch it
    must eventually merge into. popsift #186 is the instance -- the round was
    clean, approved, and fast-forwarded, and the PR flipped to CONFLICTING the
    moment it moved, because an upstream commit from a week earlier edited the
    same include block. GitHub's own `mergeable` field cannot answer this ahead
    of time either: it describes the PR's current head, not the tip about to be
    pushed. Only a local test-merge of the staged tip can.

    Returns (state, detail): ("conflict", files) when the merge would leave the
    PR unmergeable, ("clean", None) when it would not, ("unknown", why) when the
    probe cannot run here -- no clone, unreachable base, or a git without
    `merge-tree --write-tree` (2.38). Callers decide what unknown means: the
    review-PR gate skips (the documented only-where-a-clone-lives backstop
    pattern), the merge gate refuses, because the one place that must never
    guess is the one about to move the open PR."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    clone = REPO / "projects" / name / "src"
    if not (clone / ".git").exists():
        return ("unknown", "no fork clone here to test-merge with")
    if moatlib.release_line(d):
        # A release line has no upstream PR by construction. What its rounds
        # must keep merging with is upstream's release branch -- the branch the
        # pristine mirror copies, under the same name.
        src_ref, base_ref = moatlib.upstream_source(d)
        source, up = d.get("upstream_url") or "", d.get("upstream_url") or "?"
    else:
        m = re.search(r"github\.com/([^/]+/[^/]+)/pull/(\d+)", d.get("pr_url") or "")
        if not m:
            return ("unknown", "no upstream PR recorded")
        up, num = m.group(1), m.group(2)
        pr = gh_json(["pr", "view", num, "--repo", up, "--json", "baseRefName"])
        base_ref = (pr or {}).get("baseRefName")
        if not base_ref:
            return ("unknown", f"cannot read the base branch of {up}#{num}")
        source = f"https://github.com/{up}"
        src_ref = f"refs/heads/{base_ref}"
    f = _run(["git", "-C", str(clone), "fetch", source,
                        f"+{src_ref}:refs/moat/base"],
                       capture_output=True, text=True, timeout=120)
    if f.returncode:
        return ("unknown", f"cannot fetch {base_ref} from {up}")
    have = _run(["git", "-C", str(clone), "cat-file", "-e",
                           f"{tip}^{{commit}}"], capture_output=True, text=True)
    if have.returncode:
        # GitHub serves any reachable commit by full sha, so the staged tip can
        # be fetched directly even when no local ref names it yet.
        got = _run(["git", "-C", str(clone), "fetch",
                              d.get("fork_url") or "", tip],
                             capture_output=True, text=True, timeout=120)
        if got.returncode:
            return ("unknown", f"the staged tip {tip[:12]} is not in the clone "
                               f"and could not be fetched")
    mt = _run(["git", "-C", str(clone), "merge-tree", "--write-tree",
                         "--name-only", "refs/moat/base", tip],
                        capture_output=True, text=True, timeout=120)
    if mt.returncode == 0:
        return ("clean", None)
    if mt.returncode == 1:
        # --name-only output: the tree oid, then one conflicted path per line,
        # then informational messages after a blank line.
        files = []
        for line in mt.stdout.splitlines()[1:]:
            if not line.strip():
                break
            files.append(line.strip())
        return ("conflict", ", ".join(files[:4]) or "unknown files")
    return ("unknown", "git merge-tree --write-tree failed "
                       f"({(mt.stderr or mt.stdout).strip()[:60] or 'git too old?'})")


def merge_fix_rows():
    """Fix and sync rounds with a recorded review PR, ready for the merge gate."""
    for name, d, _where in all_records():
        fix = d.get("fix")
        if fix and fix.get("review_pr") and _round_live(d, fix):
            yield name, d, fix


def optout_merge_blockers(d, pr, opted):
    """What a request to stop (`opted`, the opt-out problems found) blocks at the
    merge gate. Everything, except on a maintained fork with its PR closed.

    A request to stop is about what reaches THEIR repository. A branch a person
    ruled we keep working on our own fork has no open pull request for the merge to
    move, so the merge is ours alone -- provided it says nothing to them either."""
    if opted and d.get("maintained") and d.get("pr_state") == "closed":
        if REPLY_HEADING in (pr.get("body") or ""):
            return [f"{opted[0]}; the body carries {REPLY_HEADING!r}, and a "
                    f"maintainer who asked us to stop is sent no reply"]
        return []
    return list(opted)


def merge_fix_blockers(name, d, fix, pr):
    """Everything that must hold before the PR branch moves, re-checked live."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    import prose
    import jargon

    bad = []
    code, why = moatlib.approval_currency(pr)
    if code != "ok":
        bad.append(f"approval {code}: {why}")
    blockers, _notes = moatlib.moat_command_audit(pr)
    bad += blockers
    # The approved page must be the review of THIS round: on this project's fork,
    # from the staging branch, into the port branch. The publish path has had this
    # check since review_pr_binding_problems; the merge path trusted the recorded URL.
    bad += moatlib.fix_review_binding_problems(d, pr)
    ready, blocking, _ = moatlib.fix_ready(name)
    if not ready:
        bad.append("not fix-ready: " + ", ".join(f"{p}={s}" for p, s in blocking))
    # A merge moves an open PR and may post a reply, so a request to stop binds it
    # exactly as it binds opening one.
    if not moatlib.refresh_trunk_data():
        bad.append("could not fetch origin/main, so the opt-out record may be out "
                   "of date")
    opt = moatlib.optout_for(moatlib.upstream_full_name(name) or "")
    if opt:
        opted = [f"opted-out: {opt['who']} asked not to receive pull requests "
                 f"from this effort ({opt['source']})"]
    else:
        opted = pending_optout_problems(name)
    bad += optout_merge_blockers(d, pr, opted)
    # The merge ends in a record write. Discovering it cannot happen AFTER the open
    # PR has already moved leaves the worst state this flow can produce: the PR
    # advanced, published_sha naming the old tip, and the reconciler calling our own
    # approved merge a maintainer push.
    writable, why = moatlib.record_writable_here(name)
    if not writable:
        bad.append(why)

    fork = (d.get("fork_url") or "").replace("https://github.com/", "")
    tip = pr.get("headRefOid")
    pub = d.get("published_sha")
    if not tip:
        bad.append("cannot read the approved tip from the fix review PR")
    if tip and not moatlib.same_commit(tip, d.get("head_sha")):
        bad.append(f"the fix review PR's head {tip[:12]} is not the recorded "
                   f"head_sha {(d.get('head_sha') or '?')[:12]} -- the record and "
                   f"the approval describe different commits")
    reply = fix_reply_of(pr.get("body"))
    if REPLY_HEADING in (pr.get("body") or "") and not reply:
        bad.append(f"the body carries {REPLY_HEADING!r} with nothing under it")
    if reply and not d.get("pr_url"):
        bad.append(f"the body carries {REPLY_HEADING!r} but there is no upstream "
                   f"PR to post it on (a release line) -- drop the section and "
                   f"get a fresh approval")
    if reply:
        terms, allow = jargon.load()
        rhits = jargon.scan_text(reply, "upstream reply", terms, allow)
        if rhits:
            bad.append("in-house vocabulary in the upstream reply: "
                       + ", ".join(sorted({h[2] for h in rhits})[:4]))
        bad += prose.check(reply, "upstream reply")

    # The merge is a git push, so it needs the clone and needs it to agree with
    # GitHub about what is being fast-forwarded from where.
    clone = REPO / "projects" / name / "src"
    if not (clone / ".git").exists():
        bad.append(f"no fork clone at {clone} -- the merge push runs from a host "
                   f"that has one")
        return bad
    fork_url = d.get("fork_url")
    branch = d.get("fork_branch") or "moat-port"
    ls = _run(["git", "-C", str(clone), "ls-remote", fork_url,
                         f"refs/heads/{branch}"],
                        capture_output=True, text=True, timeout=60)
    remote_tip = (ls.stdout.split() or [""])[0]
    if ls.returncode or not remote_tip:
        bad.append(f"cannot read {branch} on the fork ({fork_url})")
    elif not pub or not moatlib.same_commit(remote_tip, pub):
        bad.append(f"the fork's {branch} is at {remote_tip[:12]}, not the "
                   f"published {(pub or '?')[:12]} -- the PR branch moved outside "
                   f"the fix flow; a person sorts that out first")
    if tip:
        f = _run(["git", "-C", str(clone), "fetch", fork_url,
                            f"+refs/heads/{fix['branch']}:refs/moat/fix"],
                           capture_output=True, text=True, timeout=120)
        have = _run(["git", "-C", str(clone), "rev-parse", "--verify",
                               "--quiet", "refs/moat/fix"],
                              capture_output=True, text=True)
        if f.returncode or not moatlib.same_commit(have.stdout.strip(), tip):
            bad.append(f"the fork's {fix['branch']} tip does not match the "
                       f"approved {tip[:12]} -- fetch failed or the branch moved")
        elif pub:
            anc = _run(["git", "-C", str(clone), "merge-base",
                                  "--is-ancestor", pub, tip],
                                 capture_output=True, text=True)
            if anc.returncode:
                bad.append(f"{fix['branch']} is not a descendant of the published "
                           f"{pub[:12]} -- the staging branch was rebased; the "
                           f"merge must be a fast-forward")

    # An approved round can still leave the PR unmergeable: its gates all judge
    # the delta against the published tip, not against the base branch, which may
    # have moved since the round was staged. Refuse rather than publish a
    # conflict, and refuse on unknown too -- this is the one caller about to move
    # the open PR, so it does not get to guess.
    if tip:
        state, detail = base_conflict(name, d, tip)
        if state == "conflict":
            bad.append(f"the approved tip conflicts with the upstream base "
                       f"({detail}) -- stage a round that merges the base and "
                       f"resolves it")
        elif state == "unknown":
            bad.append(f"cannot test-merge the approved tip against the "
                       f"upstream base: {detail}")

    # Last, so the fetch above has put the delta in the clone and the scan reads all
    # of it rather than whatever the compare API is willing to return.
    try:
        hits = _fix_delta_hits(fork, fix["base_sha"], tip or fix["branch"],
                               clone=clone)
        if hits:
            bad.append("in-house vocabulary in the staged delta: "
                       + ", ".join(sorted({h[2] for h in hits})[:4]))
    except ValueError as e:
        bad.append(str(e))
    return bad


def _sync_local_port_branch(clone, branch, tip):
    """Bring the clone's own copy of the port branch to the tip just published.

    The push above sends a SHA to the fork, which moves nothing locally, so without
    this the clone that performed the merge is the one host whose port branch
    disagrees with the open PR -- and it fails its own `published` gate for it, on
    every push, until someone works out why. Best effort and never fatal: the
    upstream write has already happened and a local ref cannot un-happen it."""
    cur = _run(["git", "-C", str(clone), "symbolic-ref", "--quiet",
                          "--short", "HEAD"], capture_output=True, text=True)
    if cur.stdout.strip() == branch:
        # Checked out: only git may move it, and only with a clean tree.
        r = _run(["git", "-C", str(clone), "merge", "--ff-only", tip],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            return (f"the clone's {branch} still points at the old tip "
                    f"({(r.stderr or r.stdout).strip()[:80]}); `git -C {clone} "
                    f"merge --ff-only {tip[:12]}` once the tree is clean")
        return None
    r = _run(["git", "-C", str(clone), "update-ref",
                        f"refs/heads/{branch}", tip], capture_output=True, text=True)
    return (f"could not fast-forward the clone's {branch}: "
            f"{(r.stderr or r.stdout).strip()[:80]}") if r.returncode else None


def do_merge_fix(name, d, fix, pr):
    """The pre-authorized write: fast-forward the open PR's branch to the approved
    tip, post the approved reply (if the body carries one), record it, and delete the
    staging branch. Every check has already run in merge_fix_blockers; like
    open_upstream, trusted code proves its own case.

    Recording comes BEFORE the branch deletion. Everything after the push is
    best-effort, and the ordering decides what a failure leaves behind: record first
    and a failed delete leaves a spare branch anyone can remove, while deleting first
    and failing to record leaves a moved PR, a published_sha naming the old tip, and
    a fix block pointing at a branch that no longer exists -- which the reconciler
    then reports as a maintainer push."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    clone = REPO / "projects" / name / "src"
    fork_url = d.get("fork_url")
    branch = d.get("fork_branch") or "moat-port"
    tip = pr["headRefOid"]
    # The clone's pre-push hook refuses this push -- the branch is the head of an
    # open PR -- unless a one-shot token names exactly this commit and this ref.
    # Re-render the hook first: one from before the token would refuse the approved
    # merge, and a clone with no hook at all should not leave here without one.
    level, msg = moatlib.protect_fork(name)
    if level == "warn":
        return (False, f"the fork clone's pre-push hook is not ours to rely on "
                       f"({msg}); nothing was pushed")
    try:
        token = moatlib.write_publish_token(clone, [(tip, f"refs/heads/{branch}")])
    except (RuntimeError, ValueError, OSError) as e:
        return (False, f"could not authorise the push: {e}")
    try:
        push = _run(["git", "-C", str(clone), "push", fork_url,
                     f"{tip}:refs/heads/{branch}"],
                    capture_output=True, text=True, timeout=120)
    finally:
        # The hook deletes the token when it reads it; a push that never reached
        # the hook must not leave one behind for the next push to find.
        try:
            token.unlink()
        except OSError:
            pass
    if push.returncode:
        return (False, f"push failed: {(push.stderr or push.stdout).strip()[:200]}")

    notes = []
    reply = fix_reply_of(pr.get("body"))
    if reply:
        import gh_guard
        real = gh_guard.real_gh()
        if real is None:
            notes.append("gh is not installed; the approved reply was NOT posted")
        else:
            c = _run([real, "pr", "comment", d["pr_url"],
                                "--body", with_reply_note(reply)],
                               capture_output=True, text=True, timeout=90)
            notes.append("posted the approved reply" if c.returncode == 0 else
                         f"could NOT post the approved reply: "
                         f"{(c.stderr or c.stdout).strip()[:160]}")

    try:
        moatlib.set_fix_merged(name, tip)
        unlanded = _land_local_record(name, f"{name}: fix round merged at {tip[:12]}")
        if unlanded:
            raise RuntimeError(unlanded)
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        notes.append(f"could NOT record it: {e}; the staging branch is kept so the "
                     f"round can be recorded by hand "
                     f"(`moatlib.py set-fix-merged {name} {tip}`)")
        return (True, f"merged to {tip[:12]} but " + "; ".join(notes))

    stale = _sync_local_port_branch(clone, branch, tip)
    if stale:
        notes.append(stale)
    if fix.get("kind") == "sync" and moatlib.release_delivered(d):
        # A delivered release line names each approved patch sync as a release
        # (v1.14.1-amd0 for upstream's v1.14.1), annotated with who approved it
        # and where, and records it so the next one is numbered from it.
        notes.append(_tag_release_sync(name, d, fix, pr, tip))
    elif fix.get("kind") == "sync":
        # A maintained branch has followers who clone it by name and get whatever
        # the tip is that day. Tagging each approved sync gives them a fixed
        # point to pin -- and gives us the exact tip any report is about. The
        # date names the tag because "the sync of Sept 8" is how a person refers
        # to it; the sha inside disambiguates a second same-day sync.
        tag = f"rocm-{TODAY.replace('-', '')}"
        tg = _run(["git", "-C", str(clone), "push", fork_url,
                             f"{tip}:refs/tags/{tag}"],
                            capture_output=True, text=True, timeout=60)
        if tg.returncode and "already exists" in (tg.stderr or ""):
            tag = f"rocm-{TODAY.replace('-', '')}-{tip[:7]}"
            tg = _run(["git", "-C", str(clone), "push", fork_url,
                                 f"{tip}:refs/tags/{tag}"],
                                capture_output=True, text=True, timeout=60)
        notes.append(f"tagged {tag}" if tg.returncode == 0 else
                     f"could NOT tag the tip ({(tg.stderr or tg.stdout).strip()[:80]}); "
                     f"push a rocm-<date> tag at {tip[:12]} by hand")
    # The branch's job is done and its commits are on the PR branch; a person
    # ruled that staging branches are deleted on merge so the next round can
    # reuse the name.
    rm = _run(["git", "-C", str(clone), "push", fork_url,
                         f":refs/heads/{fix['branch']}"],
                        capture_output=True, text=True, timeout=60)
    if rm.returncode:
        notes.append(f"the staging branch {fix['branch']} is still on the fork "
                     f"and can be deleted by hand")
    return (True, f"fast-forwarded {branch} to {tip[:12]}"
                  + ("; " + "; ".join(notes) if notes else ""))


def _release_message(name, tag, pr, url):
    review = None
    try:
        sys.path.insert(0, str(TOOLS_ROOT / "utils"))
        import moatlib
        review = moatlib._approving_review(pr)
    except Exception:                           # noqa: BLE001 - message only
        pass
    who = (review or {}).get("login") or "?"
    return who, f"{name} {tag}\n\nApproved by {who} on {url}\n"


def _tag_release_sync(name, d, fix, pr, tip):
    """Tag and record an approved sync round's tip on a delivered release line.
    Best effort like the rest of the post-push steps: the branch already moved, so
    a failure is reported with the command that finishes it by hand."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    url = pr.get("url") or fix.get("review_pr")
    try:
        tag, version, rev = moatlib.release_sync_tag(name, d, fix.get("upstream_sha")
                                                     or tip)
        who, msg = _release_message(name, tag, pr, url)
        moatlib.push_fork_tag(name, tip, tag, msg)
        moatlib.set_release_tagged(name, tag, tip, url, who, version, rev)
        unlanded = _land_local_record(name, f"{name}: release {tag} tagged")
        if unlanded:
            return f"tagged {tag}; {unlanded}"
        return f"tagged {tag} (annotated)"
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        return (f"could NOT tag or record the release at {tip[:12]}: {e}; push an "
                f"annotated release tag there by hand and record it")


def resolve_threads(name, apply):
    """Resolve review-PR conversation threads whose last word is ours.

    The porter's changes-requested loop replies on each thread naming the fix
    commit; this closes the threads so the reviewer sees what is left. Trusted
    the same way merge-fix is: the tool proves the PR lives on the project's
    own fork before touching it, then calls the real gh -- gh_guard refuses raw
    GraphQL because a mutation's target repo is invisible in the endpoint, and
    that refusal is correct for everything that has not done this check.

    Only threads whose LAST comment is the PR author's are touched: on a
    self-authored review PR the author's reply is the porter's answer, so a
    thread where the reviewer answered back stays open for a person."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import gh_guard
    obj, _where = next(((d, w) for n, d, w in all_records() if n == name), (None, None))
    if obj is None:
        print(f"resolve-threads: no record for {name}")
        return 1
    url = (obj.get("fix") or {}).get("review_pr") or obj.get("review_pr")
    fork = obj.get("fork_url") or ""
    if not url:
        print(f"resolve-threads: {name} has no review PR recorded")
        return 1
    m = re.search(r"github\.com/([^/]+)/([^/]+)/pull/(\d+)", url)
    fm = re.search(r"github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$", fork)
    if not m or not fm or (m.group(1), m.group(2)) != (fm.group(1), fm.group(2)):
        print(f"resolve-threads: {url} is not on the project's fork {fork}; refusing")
        return 1
    real = gh_guard.real_gh()
    if real is None:
        print("resolve-threads: gh is not installed")
        return 1
    q = ('query($o: String!, $r: String!, $n: Int!) { repository(owner: $o, name: $r) {'
         ' pullRequest(number: $n) { author { login } reviewThreads(first: 100) { nodes {'
         ' id isResolved path comments(last: 1) { nodes { author { login } } } } } } } }')
    r = _run([real, "api", "graphql", "-f", f"query={q}", "-f", f"o={m.group(1)}",
                        "-f", f"r={m.group(2)}", "-F", f"n={m.group(3)}"],
                       capture_output=True, text=True, timeout=90)
    if r.returncode:
        print(f"resolve-threads: could not read {url}: {(r.stderr or r.stdout).strip()[:160]}")
        return 1
    pr = json.loads(r.stdout)["data"]["repository"]["pullRequest"]
    author = (pr.get("author") or {}).get("login")
    ret = 0
    for t in pr["reviewThreads"]["nodes"]:
        if t["isResolved"]:
            continue
        last = (t["comments"]["nodes"] or [{}])[-1].get("author") or {}
        if last.get("login") != author:
            print(f"  OPEN       {t['path'] or '(review)'}: last word is "
                  f"{last.get('login') or 'unknown'}'s, leaving for a person")
            continue
        if not apply:
            print(f"  WOULD-RESOLVE {t['path'] or '(review)'} ({t['id']})")
            continue
        mq = ('mutation($t: ID!) { resolveReviewThread(input: {threadId: $t}) '
              '{ thread { isResolved } } }')
        rr = _run([real, "api", "graphql", "-f", f"query={mq}", "-f", f"t={t['id']}"],
                            capture_output=True, text=True, timeout=90)
        if rr.returncode:
            print(f"  FAILED     {t['path']}: {(rr.stderr or rr.stdout).strip()[:120]}")
            ret = 1
        else:
            print(f"  RESOLVED   {t['path']}")
    return ret


def report_merge_fix(apply, only=None):
    rows = [(n, d, f) for n, d, f in merge_fix_rows() if only in (None, n)]
    print(f"upstream: {len(rows)} fix round(s) with a review PR recorded\n")
    ret = 0
    for name, d, fix in rows:
        sys.path.insert(0, str(TOOLS_ROOT / "utils"))
        import moatlib
        pr = moatlib.fetch_review_pr(fix["review_pr"])
        if pr is None:
            print(f"  UNREACHABLE {name:25} could not read {fix['review_pr']} -- "
                  f"an outage is not a withdrawn approval")
            ret = 1
            continue
        bad = merge_fix_blockers(name, d, fix, pr)
        if bad:
            print(f"  HELD       {name:26} {bad[0][:78]}")
            for b in bad[1:]:
                print(f"             {'':26} {b[:78]}")
            continue
        reply = fix_reply_of(pr.get("body"))
        print(f"  READY      {name:26} {fix['branch']} -> "
              f"{d.get('fork_branch') or 'moat-port'} at "
              f"{(pr.get('headRefOid') or '?')[:12]}"
              + (" (+ upstream reply)" if reply else ""))
        if not apply:
            continue
        try:
            moatlib_record(name)     # who authorised this, before anything moves
        except Exception as e:                  # noqa: BLE001 - reported, not raised
            print(f"  FAILED to record the approval for {name}: {e}")
            ret = 1
            continue
        ok, detail = do_merge_fix(name, d, fix, pr)
        print(f"  {'MERGED' if ok else 'FAILED':10} {name:26} {detail}")
        if not ok:
            ret = 1
    if rows and not apply:
        print("\n  --merge-fix --apply --name <project> performs that one "
              "fast-forward push (and posts the approved reply, where the body "
              "carries one).")
    return ret


# ---- release lines: finishing an approved release ----------------------------
#
# A release line (moatlib.set_delivery fork-release) is never published upstream.
# Its review PR runs from the port branch into the fork's pristine copy of
# upstream's release branch, and a person's `/moat approve` there is the sign-off.
# --finish-release is the trusted step that follows, on the --publish contract:
# the live approval, every gate and the fork's own state are re-checked right
# before acting, and it is a dry run unless --apply. It tags the approved commit,
# records the delivery (which freezes the branch: the fork pre-push hook and
# pr-state read it), and closes the review PR unmerged. Merging that PR would
# write the pristine mirror, so nothing here ever merges it.

def finish_release_rows(only=None):
    """Release lines with a review PR recorded and no release yet, plus delivered
    ones whose finishing run stopped before the review PR's closure was recorded
    (those only need the remaining steps)."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    for name, d, _where in all_records(only):
        if not moatlib.release_line(d) or not d.get("review_pr"):
            continue
        rel = d.get("release")
        if rel and not rel.get("review_closed_at"):
            yield name, d
        elif not rel and not d.get("fix"):
            yield name, d


def finish_release_blockers(name, d, pr):
    """(blockers, tag): everything that must hold before the release is tagged,
    re-checked live."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    bad = []
    # Covers a closed or MERGED review PR too: approval_currency refuses on any
    # state but OPEN, and a merged one means the mirror was written.
    code, why = moatlib.approval_currency(pr)
    if code != "ok":
        bad.append(f"approval {code}: {why}")
    blockers, _notes = moatlib.moat_command_audit(pr)
    bad += blockers
    ready, blocking, _ = moatlib.pr_ready(name)
    if not ready:
        bad.append("not release-ready: "
                   + ", ".join(f"{p}={s}" for p, s in blocking))
    writable, why = moatlib.record_writable_here(name)
    if not writable:
        bad.append(why)
    fork = (d.get("fork_url") or "").replace("https://github.com/", "")
    base = d.get("fork_default_branch") or "main"
    branch = d.get("fork_branch") or moatlib.PORT_BRANCH
    if (pr.get("slug") or "").lower() != fork.lower():
        bad.append(f"the review PR is on {pr.get('slug')}, not the fork {fork}")
    if pr.get("headRefName") != branch or pr.get("baseRefName") != base:
        bad.append(f"the review PR runs {pr.get('headRefName')} -> "
                   f"{pr.get('baseRefName')}, not {branch} -> {base}")
    tip = pr.get("headRefOid")
    if not tip or not moatlib.same_commit(tip, d.get("head_sha")):
        bad.append(f"the review PR's head {(tip or '?')[:12]} is not the recorded "
                   f"head_sha {(d.get('head_sha') or '?')[:12]}")
    tag = None
    try:
        tag = moatlib.release_tag(d)
    except ValueError as e:
        bad.append(str(e))
    if tip and d.get("fork_url"):
        bad += moatlib.release_fork_problems(name, d, tip, tag)
    return bad, tag


def do_finish_release(name, d, pr, tag):
    """The pre-authorized write: tag, record, close. Ordered so a failure leaves
    the least to undo -- the tag first (idempotent, so a retry passes it), then
    the record (which is what freezes the branch), and the review PR is closed
    only once the delivery is recorded, so an open PR always means "not yet
    finished" and a rerun completes the job."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib

    tip = pr["headRefOid"]
    url = pr.get("url") or d.get("review_pr")
    _who, msg = _release_message(name, tag, pr, url)
    try:
        notes = [moatlib.push_fork_tag(name, tip, tag, msg)]
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        return (False, f"could not tag: {e}")
    try:
        moatlib.set_release_delivered(name, tag, tip, url)
        unlanded = _land_local_record(name, f"{name}: release {tag} delivered at "
                                            f"{tip[:12]}")
        if unlanded:
            raise RuntimeError(unlanded)
    except Exception as e:                      # noqa: BLE001 - reported, not raised
        return (True, f"tagged {tag} at {tip[:12]} but could NOT record the "
                      f"delivery: {e}; the review PR is left open and a rerun of "
                      f"--finish-release --apply --name {name} completes it")
    return (True, "; ".join(notes + [_close_release_review(name, d, url, tag, tip)]))


def _close_release_review(name, d, url, tag, tip):
    """The last step: close the review PR unmerged, record that, refresh the hook.
    Also the whole of a resumed run, so an interrupted finish converges."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    notes = []
    c = _run(["gh", "pr", "close", url, "--comment",
              f"Approved and released as `{tag}` at {tip}. `{d.get('fork_branch')}` "
              f"is now frozen; later upstream patch releases arrive as separate "
              f"sync rounds, each with its own review. Closing without merging: "
              f"`{d.get('fork_default_branch')}` stays an exact copy of upstream's "
              f"branch."],
             capture_output=True, text=True, timeout=90)
    if c.returncode == 0:
        notes.append("closed the review PR unmerged")
        try:
            moatlib.set_release_review_closed(name)
            unlanded = _land_local_record(name, f"{name}: review PR for {tag} closed")
            if unlanded:
                notes.append(unlanded)
        except Exception as e:                  # noqa: BLE001 - reported, not raised
            notes.append(f"could NOT record the closure ({e}); a rerun records it")
    else:
        notes.append(f"could NOT close the review PR "
                     f"({(c.stderr or c.stdout).strip()[:80]}); a rerun of "
                     f"--finish-release --apply --name {name} retries it (close it "
                     f"by hand without merging if that keeps failing)")
    level, msg = moatlib.protect_fork(name)
    if level != "skip":
        notes.append(msg)
    return "; ".join(notes)


def report_finish_release(apply, only=None):
    rows = list(finish_release_rows(only))
    print(f"upstream: {len(rows)} release line(s) with a review PR recorded\n")
    ret = 0
    for name, d in rows:
        try:
            ret |= _finish_one(name, d, apply)
        except Exception as e:                  # noqa: BLE001 - one line, not the sweep
            print(f"  ERROR      {name:26} {type(e).__name__}: {e}"[:120])
            ret = 1
    if rows and not apply:
        print("\n  --finish-release --apply --name <p> tags that READY line's "
              "approved commit, records the delivery (freezing the branch) and closes "
              "the review PR unmerged.")
    return ret


def _finish_one(name, d, apply):
    """One line's report (and, with apply, its finishing). Returns 0 or 1."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    rel = d.get("release")
    if rel:
        # Delivered, but the run stopped before the review PR's closure was
        # recorded. Only the closing steps remain; the approval was consumed
        # by the tag, so it is not re-judged.
        pr = moatlib.fetch_review_pr(rel.get("review_pr") or d["review_pr"])
        state = (pr or {}).get("state")
        print(f"  RESUME     {name:26} {rel.get('tag')} is tagged and recorded; "
              f"review PR {str(state or 'UNREACHABLE').lower()}")
        if apply and pr is not None:
            url = pr.get("url") or d["review_pr"]
            if state == "OPEN":
                detail = _close_release_review(name, d, url, rel.get("tag"),
                                               rel.get("sha") or "")
            else:
                moatlib.set_release_review_closed(name)
                detail = (_land_local_record(name, f"{name}: review PR for "
                                                   f"{rel.get('tag')} closed")
                          or "recorded the closure")
            print(f"  {'RELEASED':10} {name:26} {detail}")
        return 1 if pr is None else 0
    pr = moatlib.fetch_review_pr(d["review_pr"])
    if pr is None:
        print(f"  UNREACHABLE {name:25} could not read {d['review_pr']} -- "
              f"an outage is not a withdrawn approval")
        return 1
    if moatlib._approving_review(pr) is None and pr.get("state") == "OPEN":
        blockers, _notes = moatlib.moat_command_audit(pr)
        print(f"  {'OBJECTED' if blockers else 'WAITING':10} {name:26} "
              + (blockers[0][:78] if blockers else
                 f"no {moatlib.APPROVE_COMMAND!r} on {d['review_pr']} yet"))
        return 0
    bad, tag = finish_release_blockers(name, d, pr)
    if bad:
        print(f"  HELD       {name:26} {bad[0][:78]}")
        for b in bad[1:]:
            print(f"             {'':26} {b[:78]}")
        return 0
    print(f"  READY      {name:26} tag {tag} at "
          f"{(pr.get('headRefOid') or '?')[:12]} and freeze "
          f"{d.get('fork_branch') or moatlib.PORT_BRANCH}")
    if not apply:
        return 0
    try:
        moatlib_record(name)     # who authorised this, before anything moves
    except Exception as e:                  # noqa: BLE001 - reported, not raised
        print(f"  FAILED to record the approval for {name}: {e}")
        return 1
    ok, detail = do_finish_release(name, d, pr, tag)
    print(f"  {'RELEASED' if ok else 'FAILED':10} {name:26} {detail}")
    return 0 if ok else 1


# ---- release lines: attaching the approved assets ---------------------------
#
# The review PR of a release line names each release asset by file name and
# sha256, and approving it approves exactly those files. --release-assets is the
# third pre-authorized write, on the same contract as --publish and --merge-fix:
# it runs only after --finish-release recorded the approval and the tag, re-reads
# the review PR to confirm its title and body still hash to what was approved,
# and attaches a file only when its own sha256 equals the approved one. After
# each upload it reads the asset's digest back from GitHub. It never creates or
# publishes the GitHub release: the release notes are not part of the review PR,
# so the draft release and its publication stay a person's acts.
#
# --via runs the upload on another host over ssh (inside --container with docker
# exec when given). Large uploads from some networks stall for hours while the
# same files go up in seconds from a fleet host; a local file is streamed to the
# host first and checked there again before anything is uploaded.

ASSET_SUFFIXES = (".whl", ".tar.gz", ".tgz", ".tar.xz", ".txz", ".zip", ".conda")
_SHA256 = re.compile(r"\b[0-9a-f]{64}\b")
_ASSET_NAME = re.compile(r"`([^`/\\\s]+)`")
REMOTE_PREFIX = "remote:"


def approved_assets(body):
    """{file name: sha256} for every line of the review PR body that names exactly
    one asset file (in backticks) and exactly one sha256."""
    out = {}
    for line in (body or "").splitlines():
        names = [n for n in _ASSET_NAME.findall(line)
                 if n.lower().endswith(ASSET_SUFFIXES)]
        shas = _SHA256.findall(line)
        if len(names) == 1 and len(shas) == 1:
            out[names[0]] = shas[0]
    return out


def _file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _remote_argv(via, container, script, stdin=False):
    """argv that runs `script` with sh on the upload host (inside the container)."""
    import shlex
    inner = ["sh", "-c", script]
    if container:
        inner = ["docker", "exec"] + (["-i"] if stdin else []) + [container] + inner
    return ["ssh", "-o", "BatchMode=yes", via, shlex.join(inner)]


def _release_view(real, fork, tag):
    r = _run([real, "release", "view", tag, "-R", fork, "--json",
              "tagName,isDraft,assets"], capture_output=True, text=True, timeout=90)
    if r.returncode:
        return None, (r.stderr or r.stdout).strip()[:160]
    try:
        return json.loads(r.stdout), None
    except json.JSONDecodeError:
        return None, "unreadable gh output"


def _asset_digests(view):
    return {a.get("name"): (a.get("digest") or "").removeprefix("sha256:")
            for a in (view or {}).get("assets") or []}


def release_assets_blockers(name, d, pr):
    """(blockers, approved {name: sha256}) for attaching assets to `name`'s release."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    bad = []
    rel = d.get("release") or {}
    if not moatlib.release_line(d):
        bad.append("not a release line")
    if not rel.get("tag"):
        bad.append("no release recorded: run --finish-release --apply first")
    a = d.get("pr_approval") or {}
    if pr is None:
        bad.append("could not read the review PR -- an outage is not an approval")
        return bad, {}
    if moatlib._approving_review(pr) is None:
        bad.append("the review PR carries no standing approval")
    if not a.get("content_sha256") or \
            moatlib._content_digest(pr) != a["content_sha256"]:
        bad.append("the review PR's title or body no longer matches what was "
                   "approved")
    approved = approved_assets(pr.get("body"))
    added = moatlib.approved_rocm_assets(d)
    clash = sorted(f for f, sha in added.items() if f in approved and approved[f] != sha)
    if clash:
        bad.append(f"approved twice with different sha256s: {', '.join(clash)}")
    approved = {**approved, **added}
    if not approved:
        bad.append("neither the approved review PR body nor an approved ROCm build "
                   "names an asset with a sha256")
    return bad, approved


def _check_asset(spec, approved, via, container):
    """(file name, problem or None, local path or None, remote path or None)."""
    remote = spec.startswith(REMOTE_PREFIX)
    path = spec[len(REMOTE_PREFIX):] if remote else spec
    base = path.replace("\\", "/").rsplit("/", 1)[-1]
    want = approved.get(base)
    if want is None:
        return base, "not named in the approved review PR body", None, None
    if remote:
        if not via:
            return base, f"{REMOTE_PREFIX} needs --via", None, None
        import shlex
        r = _run(_remote_argv(via, container, f"sha256sum {shlex.quote(path)}"),
                 capture_output=True, text=True, timeout=600)
        got = (r.stdout or "").split()[:1]
        if r.returncode or not got:
            return base, f"cannot hash it on {via}: {(r.stderr or '').strip()[:80]}", \
                None, None
        if got[0] != want:
            return base, f"sha256 on {via} is {got[0][:12]}, approved {want[:12]}", \
                None, None
        return base, None, None, path
    if not os.path.isfile(path):
        return base, "no such file", None, None
    got = _file_sha256(path)
    if got != want:
        return base, f"sha256 is {got[:12]}, approved {want[:12]}", None, None
    return base, None, path, None


def _upload(real, fork, tag, base, local, remote, via, container, want):
    """Upload one checked asset; returns (ok, detail)."""
    import shlex
    if not via:
        r = _run([real, "release", "upload", tag, "-R", fork, local],
                 capture_output=True, text=True, timeout=3600)
        return (r.returncode == 0, (r.stderr or r.stdout).strip()[:160])
    staged = None
    if local:
        staged = f"/tmp/moat-release-assets-{os.getpid()}/{base}"
        d = staged.rsplit("/", 1)[0]
        with open(local, "rb") as f:
            r = _run(_remote_argv(via, container,
                                  f"mkdir -p {shlex.quote(d)} && cat > "
                                  f"{shlex.quote(staged)}", stdin=True),
                     stdin=f, capture_output=True, timeout=3600)
        if r.returncode:
            return False, f"could not copy it to {via}"
        r = _run(_remote_argv(via, container, f"sha256sum {shlex.quote(staged)}"),
                 capture_output=True, text=True, timeout=600)
        if (r.stdout or "").split()[:1] != [want]:
            return False, f"the copy on {via} does not hash to the approved sha256"
        remote = staged
    up = _run(_remote_argv(via, container,
                           f"gh release upload {shlex.quote(tag)} -R "
                           f"{shlex.quote(fork)} {shlex.quote(remote)}"),
              capture_output=True, text=True, timeout=3600)
    if staged:
        _run(_remote_argv(via, container,
                          f"rm -rf {shlex.quote(staged.rsplit('/', 1)[0])}"),
             capture_output=True, text=True, timeout=120)
    return (up.returncode == 0, (up.stderr or up.stdout).strip()[:160])


def report_release_assets(name, assets, apply, via=None, container=None):
    """Check (and with apply, attach) approved assets to one release line's
    GitHub release. Returns 0 when every asset is attached or ready, else 1."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    import gh_guard
    d, _where = moatlib.project_record(name)
    if not d:
        print(f"release-assets: no project {name}")
        return 1
    rel = d.get("release") or {}
    url = rel.get("review_pr") or d.get("review_pr")
    pr = moatlib.fetch_review_pr(url) if url else None
    bad, approved = release_assets_blockers(name, d, pr)
    if bad:
        print(f"  HELD       {name:26} {bad[0][:78]}")
        for b in bad[1:]:
            print(f"             {'':26} {b[:78]}")
        return 1
    real = gh_guard.real_gh()
    if real is None:
        print("release-assets: gh is not installed")
        return 1
    fork = (d.get("fork_url") or "").replace("https://github.com/", "")
    tag = rel["tag"]
    view, err = _release_view(real, fork, tag)
    if view is None:
        print(f"  HELD       {name:26} no GitHub release for {tag} on {fork} "
              f"({err}); a person creates the draft release with its notes")
        return 1
    have = _asset_digests(view)
    print(f"release-assets: {name} {tag} on {fork} "
          f"({'draft' if view.get('isDraft') else 'published'}); approved: "
          f"{', '.join(sorted(approved))}")
    ret = 0
    for spec in assets:
        base, problem, local, remote = _check_asset(spec, approved, via, container)
        if problem:
            print(f"  REFUSED    {base}: {problem}")
            ret = 1
            continue
        want = approved[base]
        if base in have:
            if have[base] == want:
                print(f"  ATTACHED   {base}: already on the release, digest matches")
            else:
                print(f"  REFUSED    {base}: the release already has a different "
                      f"file of that name (digest {have[base][:12] or '?'}); a "
                      f"person removes it")
                ret = 1
            continue
        if not apply:
            print(f"  READY      {base}: sha256 matches the approval"
                  + (f"; uploads via {via}" if via else ""))
            continue
        ok, detail = _upload(real, fork, tag, base, local, remote, via, container,
                             want)
        view, _err = _release_view(real, fork, tag)
        got = _asset_digests(view).get(base)
        if ok and got == want:
            print(f"  UPLOADED   {base}: GitHub's digest matches the approval")
        else:
            print(f"  FAILED     {base}: {detail or 'upload failed'}; digest on "
                  f"GitHub: {(got or 'none')[:12]}")
            ret = 1
    missing = sorted(set(approved) - set(_asset_digests(
        _release_view(real, fork, tag)[0] if apply else view)))
    if missing:
        print(f"  MISSING    still not on the release: {', '.join(missing)}")
    if not apply and ret == 0:
        print(f"\n  --release-assets --apply --name {name} --asset <file>... "
              f"uploads them.")
    return ret


# ---- maintained forks: the drift sweep --------------------------------------
#
# A maintained fork (moatlib.set_maintained) is a port branch upstream points its
# users at instead of merging. Nothing pings us when upstream moves: the PR is
# closed, so the CONFLICTING mergeable field that --attention watches no longer
# exists, and both branches' own records stay truthful while the combination rots.
# This sweep is the replacement signal. It asks, per maintained fork: how far has
# upstream's base branch moved past the last sync, would the two still merge, and
# does upstream's advance touch files the port changed? The merge-base needs no
# stored baseline -- a sync round MERGES upstream in (never rebases), so the
# merge-base advances to the absorbed tip on its own and "what upstream did since
# the last sync" is always `merge-base..base`.
#
# Textual cleanliness is a tripwire, not a verdict: upstream editing a CUDA file
# the port compiles-but-never-edited merges clean and can still break the HIP
# build, which is what sync-round validation exists to catch. So the report ranks
# CONFLICT above OVERLAP above BEHIND, and none of them is "fine".

DRIFT_CACHE = REPO / "agent_space" / "drift-cache"


def _drift_repo(name, upstream_url, fork_url):
    """A minimal blobless repo for the probe, cached across runs (agent_space is
    gitignored). Named remotes rather than URL fetches, because the lazy blob
    fetches that `diff` and `merge-tree` trigger need a configured promisor
    remote to fetch from. Works on any host -- no fork clone required."""
    d = DRIFT_CACHE / name
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        if _run(["git", "init", "-q", str(d)],
                          capture_output=True, text=True).returncode:
            return None
    for remote, url in (("upstream", upstream_url), ("fork", fork_url)):
        if _run(["git", "-C", str(d), "remote", "set-url", remote, url],
                          capture_output=True, text=True).returncode:
            _run(["git", "-C", str(d), "remote", "add", remote, url],
                           capture_output=True, text=True)
    # This repository has a `fork` remote, so it can push the port branch exactly as
    # the project's own clone can; give it the same pre-push hook. It used to have
    # none, which made it the one clone where the freeze did not apply.
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    level, msg = moatlib.protect_fork(name, repo=d)
    if level == "warn":
        print(f"  WARNING {msg}", file=sys.stderr)
    return d


def drift_status(name, d):
    """(state, info) for one maintained fork.

    state: "conflict" (upstream and the port edit the same lines), "overlap"
    (merges clean, but upstream touched files the port also changed), "behind"
    (upstream moved, nothing the port changed), "current", or "unknown" (the
    probe could not run -- which is an answer, never silence)."""
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    up_url, fork_url = d.get("upstream_url"), d.get("fork_url")
    base = d.get("fork_default_branch") or "main"
    branch = d.get("fork_branch") or "moat-port"
    repo = _drift_repo(name, up_url, fork_url)
    if repo is None:
        return ("unknown", {"why": "cannot create the drift cache repo"})

    def git(*a, timeout=120):
        return _run(["git", "-C", str(repo), *a],
                              capture_output=True, text=True, timeout=timeout)

    # A release line that follows an upstream TAG fetches the tag; the fork's
    # mirror is still the branch named `base`.
    up_ref = (moatlib.upstream_source(d)[0] if moatlib.release_line(d)
              else f"refs/heads/{base}")
    for remote, ref, local in (("upstream", up_ref, "refs/drift/base"),
                               ("fork", f"refs/heads/{branch}", "refs/drift/port")):
        f = git("fetch", "-q", "--filter=blob:none", remote,
                f"+{ref}:{local}", timeout=300)
        if f.returncode:
            return ("unknown", {"why": f"cannot fetch {ref} from the {remote} "
                                       f"({(f.stderr or '').strip()[:60]})"})
    mb = git("merge-base", "refs/drift/base", "refs/drift/port").stdout.strip()
    if not mb:
        return ("unknown", {"why": f"no merge base between {base} and {branch}"})
    info = {"base": base, "branch": branch, "merge_base": mb,
            "base_tip": git("rev-parse", "refs/drift/base^{commit}").stdout.strip(),
            "port_tip": git("rev-parse", "refs/drift/port").stdout.strip(),
            "behind": int(git("rev-list", "--count",
                              f"{mb}..refs/drift/base").stdout.strip() or 0)}
    # The mirror ride-along: the fork's default branch is an unmodified upstream
    # mirror, and letting it rot makes every compare and review diff stale.
    # Fast-forward only, and only under --apply; a diverged mirror is a person's.
    ls = _run(["git", "ls-remote", fork_url, f"refs/heads/{base}"],
                        capture_output=True, text=True, timeout=60)
    mirror_tip = (ls.stdout.split() or [""])[0]
    if mirror_tip and mirror_tip != info["base_tip"]:
        if git("cat-file", "-e", f"{mirror_tip}^{{commit}}").returncode == 0 \
                and git("merge-base", "--is-ancestor", mirror_tip,
                        "refs/drift/base").returncode == 0:
            info["mirror_behind"] = int(git("rev-list", "--count",
                                            f"{mirror_tip}..refs/drift/base")
                                        .stdout.strip() or 0)
        else:
            info["mirror_diverged"] = mirror_tip
    if info["behind"] == 0:
        return ("current", info)
    ours = set(git("diff", "--name-only", mb,
                   "refs/drift/port").stdout.split("\n")) - {""}
    theirs = set(git("diff", "--name-only", mb,
                     "refs/drift/base").stdout.split("\n")) - {""}
    info["upstream_files"] = len(theirs)
    info["overlap"] = sorted(ours & theirs)
    mt = git("merge-tree", "--write-tree", "--name-only",
             "refs/drift/base", "refs/drift/port")
    if mt.returncode == 1:
        files = []
        for line in mt.stdout.splitlines()[1:]:
            if not line.strip():
                break
            files.append(line.strip())
        info["conflicts"] = files
        return ("conflict", info)
    if mt.returncode != 0:
        return ("unknown", {**info, "why": "git merge-tree --write-tree failed "
                                           "(git 2.38+ required)"})
    return ("overlap" if info["overlap"] else "behind", info)


def newer_patch_tags(d):
    """Upstream tags in the same release series as a tag-following release
    line's `upstream_tag`, newer than it (v0.19.0 -> v0.19.1, v3.12 -> v3.12.1),
    highest first. A fixed tag never drifts, so this is how its patch releases
    are noticed. Empty for a line that follows a branch, and when unreadable."""
    tag = d.get("upstream_tag")
    m = re.fullmatch(r"(v?)(\d+)\.(\d+)((?:\.\d+)*)", tag or "")
    if not m:
        return []
    r = _run(["git", "ls-remote", "--tags", "--refs", d.get("upstream_url") or ""],
             capture_output=True, text=True, timeout=60)
    if r.returncode:
        return []
    key = lambda t: tuple(int(x) for x in re.findall(r"\d+", t))
    cur = key(tag)
    out = []
    for line in r.stdout.splitlines():
        t = line.split("refs/tags/", 1)[-1].strip()
        n = re.fullmatch(rf"{re.escape(m.group(1))}{m.group(2)}\.{m.group(3)}"
                         rf"(?:\.\d+)*", t)
        if n and key(t) > cur:
            out.append(t)
    return sorted(out, key=key, reverse=True)


def report_drift(apply=False):
    sys.path.insert(0, str(TOOLS_ROOT / "utils"))
    import moatlib
    # A delivered release line is watched the same way: upstream's release branch
    # gaining a patch release is exactly the drift its sync rounds absorb.
    rows = [(n, d) for n, d, _w in all_records()
            if d.get("maintained") or moatlib.release_delivered(d)]
    print(f"upstream: {len(rows)} maintained fork(s) and delivered release line(s)\n")
    ret = 0
    for name, d in sorted(rows):
        state, info = drift_status(name, d)
        if state == "unknown":
            print(f"  UNKNOWN    {name:26} {info.get('why')}")
            ret = 1
            continue
        behind = info["behind"]
        if state == "conflict":
            print(f"  CONFLICT   {name:26} upstream {info['base']} moved {behind} "
                  f"commit(s); the merge conflicts in: "
                  + ", ".join(info["conflicts"][:4]))
        elif state == "overlap":
            print(f"  OVERLAP    {name:26} upstream {info['base']} moved {behind} "
                  f"commit(s); merges clean but touches {len(info['overlap'])} "
                  f"file(s) the port changed: " + ", ".join(info["overlap"][:4]))
        elif state == "behind":
            print(f"  BEHIND     {name:26} upstream {info['base']} moved {behind} "
                  f"commit(s), {info['upstream_files']} file(s), none the port "
                  f"changed -- can still break the build; judge, do not assume")
        else:
            print(f"  CURRENT    {name:26} the port branch contains upstream "
                  f"{info['base']}'s tip")
        newer = newer_patch_tags(d)
        if newer:
            print(f"  NEWTAG     {name:26} upstream tagged {', '.join(newer[:3])} "
                  f"after {d.get('upstream_tag')} -- a patch release: a person "
                  f"rules `moatlib.py set-upstream-tag`, then a sync round")
        fix = d.get("fix")
        if fix:
            print(f"  {'':10} {'':26} sync round already in flight on "
                  f"{fix.get('branch')}")
        if info.get("mirror_diverged"):
            print(f"  MIRROR     {name:26} the fork's {info['base']} is NOT an "
                  f"ancestor of upstream's ({info['mirror_diverged'][:12]}) -- "
                  f"the mirror diverged; a person sorts that out")
            ret = 1
        elif info.get("mirror_behind"):
            if apply:
                # On a release line the hook guards the mirror too; this push is
                # upstream's own commit, fast-forward only, so it is named to it.
                token = None
                try:
                    token = moatlib.write_publish_token(
                        DRIFT_CACHE / name,
                        [(info["base_tip"], f"refs/heads/{info['base']}")])
                except (RuntimeError, ValueError, OSError):
                    pass
                try:
                    p = _run(["git", "-C",
                              str(DRIFT_CACHE / name), "push", "fork",
                              f"{info['base_tip']}:refs/heads/{info['base']}"],
                             capture_output=True, text=True, timeout=120)
                finally:
                    # A push that never reached the hook must not leave the token
                    # behind for the next push from this cache to find.
                    try:
                        if token:
                            token.unlink()
                    except OSError:
                        pass
                print(f"  MIRROR     {name:26} "
                      + (f"fast-forwarded the fork's {info['base']} to "
                         f"{info['base_tip'][:12]}" if p.returncode == 0 else
                         f"could NOT fast-forward the fork's {info['base']}: "
                         f"{(p.stderr or p.stdout).strip()[:80]}"))
                ret |= p.returncode != 0
            else:
                print(f"  MIRROR     {name:26} the fork's {info['base']} mirror is "
                      f"{info['mirror_behind']} commit(s) behind upstream -- "
                      f"--apply fast-forwards it")
    if rows:
        print(f"\n  a CONFLICT or OVERLAP round starts with: {PY} utils/moatlib.py "
              "sync-branch <name>")
        print("  (then the normal porter/reviewer/validator cycle and the approved "
              "merge through --merge-fix)")
    return ret


RECONCILED = REPO / "data" / "reconciled.json"


def stamp_reconciled(n_records, n_drift):
    """Record that the upstream sweep ran: the question this answers is "has anyone
    LOOKED", not "did anything change". Written under --apply or --stamp only. It
    is a tracked file, and a report that said "change nothing" while rewriting one
    left every checkout that merely looked with a modified tree."""
    RECONCILED.parent.mkdir(parents=True, exist_ok=True)
    RECONCILED.write_text(json.dumps(
        {"at": TODAY, "records": n_records, "drifted": n_drift}, indent=2) + "\n")


def reconciled_age_days(today):
    """Days since the last full sweep, or None if it has never run. The stamp is
    committed rather than local: whether the record has been checked is a fact about
    the project, not about one clone."""
    import datetime
    try:
        at = json.loads(RECONCILED.read_text())["at"]
    except (OSError, ValueError, KeyError):
        return None
    try:
        return (datetime.date.fromisoformat(today) - datetime.date.fromisoformat(at)).days
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", default=True)
    g.add_argument("--apply", action="store_true")
    ap.add_argument("--review", action="store_true",
                    help="ports whose gates are met with no review PR open yet")
    ap.add_argument("--name", help="with --review --apply: which project to open; "
                    "with --publish, --merge-fix or --finish-release: check and "
                    "act on only this project (required with --apply)")
    ap.add_argument("--stamp", action="store_true",
                    help="with the plain sweep: record in data/reconciled.json that "
                         "it ran (a tracked file; --apply stamps by itself)")
    ap.add_argument("--direct", action="store_true",
                    help="with the plain --apply sweep: commit the verified "
                         "corrections straight to the trunk instead of the "
                         "record-sync PR (only the accounts in DIRECT_RECORD_SYNC)")
    ap.add_argument("--title", help="with --review --apply: the upstream PR title")
    ap.add_argument("--body-file", help="with --review --apply: file holding the body")
    ap.add_argument("--forks", action="store_true",
                    help="poll for forks of awaiting-fork projects instead of PR state")
    ap.add_argument("--approvals", action="store_true",
                    help="find port approvals overtaken by a later push or edit")
    ap.add_argument("--publish", action="store_true",
                    help="submit approved ports upstream with their approved title and body")
    ap.add_argument("--fix-review", action="store_true",
                    help="staged fix rounds whose gates are met with no review PR open yet")
    ap.add_argument("--merge-fix", action="store_true",
                    help="fast-forward an open upstream PR to an approved fix round's tip")
    ap.add_argument("--attention", action="store_true",
                    help="open upstream PRs where a maintainer is waiting on us")
    ap.add_argument("--drift", action="store_true",
                    help="maintained forks: how far upstream has moved and whether "
                         "the port branch still merges (--apply also fast-forwards "
                         "a behind mirror)")
    ap.add_argument("--finish-release", action="store_true",
                    help="release lines approved on their in-fork review PR: tag "
                         "the approved commit, freeze the branch and close the "
                         "review PR unmerged (--apply --name <p> to write)")
    ap.add_argument("--release-assets", action="store_true",
                    help="with --name and --asset: attach the release files the "
                         "approved review PR names by sha256 to the line's GitHub "
                         "release (--apply to upload)")
    ap.add_argument("--asset", action="append", default=[],
                    help="with --release-assets: a release file, local or "
                         "remote:<path> on the --via host (repeatable)")
    ap.add_argument("--via", help="with --release-assets: ssh target that runs "
                                  "the upload")
    ap.add_argument("--container", help="with --via: docker container on that "
                                        "host to run it in")
    ap.add_argument("--resolve-threads", action="store_true",
                    help="with --name: resolve fork review PR threads whose last "
                         "word is ours (--apply to write)")
    a = ap.parse_args()

    if a.forks:
        fork_poll(apply=a.apply)
        return 0
    if a.approvals:
        return report_approvals(apply=a.apply)
    if a.review:
        rows = review_candidates()
        if not a.apply and not a.name:
            for r in rows:
                if r["problem"]:
                    print(f"  BLOCKED  {r['name']:22} {r['problem']}")
                else:
                    print(f"  READY    {r['name']:22} {r['branch']} -> {r['base']} "
                          f"({r['commits']} commits, {r['files']} files)"
                          + (f" [follow-up to #{r['followup']}]"
                             if r.get("followup") else ""))
            print(f"-- {sum(1 for r in rows if not r['problem'])} port(s) need a review PR; "
                  f"{sum(1 for r in rows if r['problem'])} blocked")
            print("   open one: --review --apply --name <p> --title '<t>' --body-file <f>")
            print("   (same command without --apply previews it and runs the gates)")
            return 0
        if not (a.name and a.title and a.body_file):
            print("--review --name needs --title and --body-file "
                  "(add --apply to open the PR rather than preview it)", file=sys.stderr)
            return 2
        row = next((r for r in rows if r["name"] == a.name), None)
        if row is None:
            print(f"{a.name} is not awaiting a review PR (already has one, or not "
                  f"PR-ready)", file=sys.stderr)
            return 2
        body = pathlib.Path(a.body_file).read_text()
        action, detail = open_review_pr(row, a.title, body, apply=a.apply)
        print(f"review-pr: {action} -- {detail}")
        return 0 if action in ("opened", "would-open") else 1
    if a.publish:
        # Opening an upstream PR is one person's decision about one project, so the
        # write names it. Without --name an --apply run once opened every approved
        # port at the same time, including ones nobody meant to send that day.
        if a.apply and not a.name:
            print("--publish --apply needs --name <project>: it opens one upstream PR "
                  "per run. Run --publish without --apply to list what is ready.",
                  file=sys.stderr)
            return 2
        return report_publish(apply=a.apply, only=a.name)
    if a.fix_review:
        rows = fix_review_rows()
        if not a.apply and not a.name:
            for r in rows:
                if r["problem"]:
                    print(f"  BLOCKED  {r['name']:22} {r['problem']}")
                else:
                    print(f"  READY    {r['name']:22} {r['branch']} -> {r['target']} "
                          f"(base {r['base'][:12]}, tip {r['tip'][:12]})")
            print(f"-- {sum(1 for r in rows if not r['problem'])} fix round(s) need "
                  f"a review PR; {sum(1 for r in rows if r['problem'])} blocked")
            print("   open one: --fix-review --apply --name <p> --title '<t>' "
                  "--body-file <f>")
            print(f"   (a body section headed {REPLY_HEADING!r} is posted verbatim "
                  f"on the upstream PR after the merge, behind a standing "
                  f"AI-disclosure line the tool prepends)")
            return 0
        if not (a.name and a.title and a.body_file):
            print("--fix-review --name needs --title and --body-file "
                  "(add --apply to open the PR rather than preview it)",
                  file=sys.stderr)
            return 2
        row = next((r for r in rows if r["name"] == a.name), None)
        if row is None:
            print(f"{a.name} has no fix round awaiting a review PR", file=sys.stderr)
            return 2
        body = pathlib.Path(a.body_file).read_text()
        action, detail = open_fix_review_pr(row, a.title, body, apply=a.apply)
        print(f"fix-review-pr: {action} -- {detail}")
        return 0 if action in ("opened", "would-open") else 1
    if a.merge_fix:
        # Moving an open upstream PR is one decision about one project, exactly as
        # opening one is. Without --name an --apply run merged every READY round.
        if a.apply and not a.name:
            print("--merge-fix --apply needs --name <project>: it moves one open "
                  "upstream PR per run. Run --merge-fix without --apply to list "
                  "what is ready.", file=sys.stderr)
            return 2
        return report_merge_fix(apply=a.apply, only=a.name)
    if a.finish_release:
        # Tagging and freezing a release line is one decision about one line, like
        # the two writes above. Without --name an --apply run finished every READY
        # line at once.
        if a.apply and not a.name:
            print("--finish-release --apply needs --name <project>: it tags and "
                  "freezes one release line per run. Run --finish-release without "
                  "--apply to list what is ready.", file=sys.stderr)
            return 2
        return report_finish_release(apply=a.apply, only=a.name)
    if a.release_assets:
        if not a.name or not a.asset:
            print("--release-assets needs --name <project> and at least one "
                  "--asset <file>", file=sys.stderr)
            return 2
        return report_release_assets(a.name, a.asset, apply=a.apply, via=a.via,
                                     container=a.container)
    if a.resolve_threads:
        if not a.name:
            print("resolve-threads: pass --name <project>")
            return 1
        return resolve_threads(a.name, apply=a.apply)
    if a.drift:
        return report_drift(apply=a.apply)
    if a.attention:
        return report_attention(recorded(), TODAY)

    if a.direct:
        why = "--direct needs --apply" if not a.apply else direct_refusal()
        if why:
            print(f"upstream: {why}", file=sys.stderr)
            return 2
    rows = recorded()
    drift, unreviewed, headdrift, backfill, errors = poll(rows)
    skipped = [r for r in rows if r.get("skipped")]
    # Nothing runs on a schedule any more, so this timestamp is the only thing that
    # can tell anyone the record has gone unchecked; orient.sh reads it every run.
    # Only when asked: a run made to LOOK must not modify a tracked file.
    stamped = (a.apply or a.stamp) and not errors
    if stamped:
        stamp_reconciled(len(rows), len(drift))

    print(f"upstream: {len(rows)} recorded PRs, {len(drift)} drifted, "
          f"{len(unreviewed)} awaiting our response, {len(headdrift)} head-moved, "
          f"{len(backfill)} unstamped, {len(skipped)} skipped, "
          f"{len(errors)} lookup errors\n")
    for r in drift:
        print(f"  DRIFT      {r['name']:26} we say {str(r['ours']):16} "
              f"GitHub says {r['real']:8} {r['repo']}#{r['num']}")
    for r in unreviewed:
        print(f"  CHANGES    {r['name']:26} maintainer requested changes           "
              f"{r['repo']}#{r['num']}")
    for r in headdrift:
        if r.get("nobaseline"):
            print(f"  HEAD-MOVED {r['name']:26} PR head {r['live'][:12]} != recorded "
                  f"head {(r.get('head') or '?')[:12]} (no published_sha to stamp) "
                  f"{r['repo']}#{r['num']}")
        else:
            print(f"  HEAD-MOVED {r['name']:26} PR head {r['live'][:12]} != published "
                  f"{r['published'][:12]} {r['repo']}#{r['num']}")
    for r in backfill:
        if r.get("finished"):
            print(f"  BACKFILL   {r['name']:26} {r['ours']} PR shipped "
                  f"{r['live'][:12]} and the record does not say so -- --apply "
                  f"stamps published_sha, the baseline a follow-up is judged "
                  f"against")
        else:
            print(f"  BACKFILL   {r['name']:26} open PR from before the fix flow; "
                  f"live head {r['live'][:12]} == recorded head -- --apply stamps "
                  f"published_sha")
    if headdrift:
        # Deliberately never applied: the usual cause is a maintainer pushing to
        # our branch, which a person did on purpose. The move is to READ what
        # landed and put a recommendation in front of a human, not to absorb or
        # revert it.
        print("\n  a moved head on an open PR is a push outside the fix flow -- "
              "usually a maintainer edit. Review the commit(s) between the two "
              "shas and recommend a course of action; a person decides. If the "
              "content is accepted, a fresh fix round from the new tip re-enters "
              "the flow.")
    for r in skipped:
        print(f"  SKIPPED    {r['name']:26} {r['skipped']}")
    for r in errors:
        print(f"  ERROR      {r['name']:26} {r['why']}")

    if not a.apply:
        todo = []
        if drift:
            todo.append(f"records the {sum(1 for r in drift if r['real'] == 'MERGED')} "
                        f"merge(s)")
        if backfill:
            todo.append(f"stamps {len(backfill)} verified published_sha(s)")
        if todo:
            print(f"\n  --apply {' and '.join(todo)} and opens a PR; closures and "
                  f"moved heads need a human decision.")
        if stamped:
            print("\n  stamped data/reconciled.json (tracked): commit it with the "
                  "next trunk change")
        elif not errors:
            print("\n  nothing was written; --stamp records that this sweep ran "
                  "(orient reports how long ago the last stamped one was)")
        return 0

    landed = [(r, apply_one(r)) for r in drift] \
        + [(r, apply_backfill(r)) for r in backfill]
    on_branch = [r for r, where in landed if where == "branch"]
    local = [r for r, where in landed if where == "local"]
    if not (on_branch or local):
        print("\nupstream: nothing to apply automatically"
              + (" (data/reconciled.json was stamped; commit it with the next trunk "
                 "change)" if stamped else ""))
        return 0
    for r in on_branch:
        print(f"\nupstream: recorded {r['name']} on its own port branch "
              f"(already pushed; not part of the record-sync PR)")
    if not local:
        return 0
    _run([sys.executable, _tool("gen_readme.py")], cwd=str(REPO),
         capture_output=True, env=_tool_env())
    return publish(local, direct=a.direct)


def publish(applied, direct=False):
    """Put the corrections on ONE stable branch and keep ONE PR current.

    A date-stamped branch would open a second PR every run while the first was still
    unmerged, and they would accumulate with overlapping changes. Instead the branch
    is recomputed from scratch each time against the current trunk and force-pushed:
    an open PR follows its head automatically, so it always shows the drift as of the
    latest run rather than a stale snapshot plus corrections.

    Force-pushing is safe here precisely because nobody else edits this branch -- it
    is bot-owned and fully regenerated, never appended to."""
    class GitFailed(Exception):
        pass

    def git(*args, check=True):
        r = _run(["git", *args], cwd=str(REPO), capture_output=True, text=True)
        if check and r.returncode:
            # Stop at the first failure. This used to print and carry on, so a
            # `checkout -B` that failed was followed by a commit on whatever branch
            # the checkout was on and a force-push of it.
            raise GitFailed(f"git {' '.join(args)}: "
                            f"{(r.stderr or r.stdout).strip()[:300]}")
        return r

    trunk = git("symbolic-ref", "--short", "refs/remotes/origin/HEAD",
                check=False).stdout.strip().split("/")[-1] or "main"
    # Hold the edits apply_one() made as a commit object, then CLEAN the tree before
    # switching branches: `checkout -B` with a dirty tree either refuses or carries
    # changes across unpredictably, depending on whether they conflict with the target.
    stash = git("stash", "create").stdout.strip()
    if not stash:
        print("upstream: no changes to publish")
        return 0
    # This checkout is shared with other sessions. The steps below discard every
    # tracked modification and commit whatever was modified, so anything here that
    # is not one of the records this run corrected would be both destroyed locally
    # and swept into the pull request. Refuse instead and name it.
    # The sweep's own stamp and the README it regenerated are this run's writes too;
    # counting them as foreign made every --apply that had something to publish
    # refuse itself.
    dirty = [f for f in git("diff", "--name-only", "HEAD").stdout.splitlines() if f]
    foreign = [f for f in dirty
               if not re.fullmatch(r"projects/[^/]+/status\.json", f)
               and f not in RECORD_SYNC_PATHS]
    if foreign:
        print(f"upstream: {len(foreign)} modified file(s) in this checkout are not "
              f"record corrections ({', '.join(foreign[:4])}"
              f"{', ...' if len(foreign) > 4 else ''}); commit or restore them, or "
              f"run from a clean checkout. Nothing was published or discarded.",
              file=sys.stderr)
        return 1
    started_on = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if started_on == "HEAD":                           # detached: return to the commit
        started_on = git("rev-parse", "HEAD").stdout.strip()
    try:
        if direct:
            return _publish_direct(git, applied, trunk, stash, started_on)
        return _publish_branch(git, applied, trunk, stash, started_on)
    except GitFailed as e:
        # Put the checkout back the way it was found: the starting branch, with the
        # corrections this run made still in the working tree (they exist nowhere
        # else but the stash object). Nothing has been published unless the failure
        # came after the push, and the message says which step it was.
        print(f"upstream: {e}", file=sys.stderr)
        git("checkout", "-q", "-f", started_on, check=False)
        back = git("checkout", stash, "--", ".", check=False)
        print("upstream: record-sync stopped at that step; this checkout is back on "
              f"{started_on}"
              + (" with the corrections restored to the working tree" if not
                 back.returncode else f" but the corrections could NOT be restored "
                 f"-- they are in the git object {stash}")
              + ". Fix the cause and re-run.", file=sys.stderr)
        return 1


RECORD_SYNC_PATHS = ("README.md", "data/reconciled.json")

# Accounts whose --apply --direct commits the verified corrections straight to the
# trunk instead of the record-sync PR. The PR exists so a person checks GitHub's merge
# facts before they become the record; while the trunk has one maintainer, who reads
# the drift lines before running --apply anyway, the PR is a second click on the same
# check. Empty this tuple (or remove an account) when more people work on MOAT and the
# PR review is wanted again. Agents run on the maintainer's token, so the account test
# cannot tell an agent from him; a fleet job (FLEET_JOB set) is refused outright, and
# an interactive agent runs --direct only when he asks for it.
DIRECT_RECORD_SYNC = ("jeffdaily",)


def direct_refusal():
    """None when --direct may commit to the trunk, otherwise why not."""
    if os.environ.get("FLEET_JOB"):
        return "--direct is refused in a fleet job; it is the maintainer's override"
    import identity
    who = (identity.recorded_as() or {}).get("login")
    if not who:
        return "--direct needs the authenticated GitHub account and gh reported none"
    if who not in DIRECT_RECORD_SYNC:
        return (f"--direct is reserved for {', '.join(DIRECT_RECORD_SYNC) or 'nobody'}; "
                f"gh is authenticated as {who}, so this run would open the "
                f"record-sync PR instead -- drop --direct")
    return None


def _publish_direct(git, applied, trunk, stash, started_on):
    """publish() for --direct: the same corrections, committed on the trunk tip and
    pushed to the trunk (the pre-push gates still run). A rejected push -- a race, or
    a gate -- raises like any other git failure and publish() restores the checkout."""
    git("checkout", "-q", "--", ".")
    git("fetch", "-q", "origin", trunk)
    git("checkout", "-q", "--detach", f"origin/{trunk}")
    git("checkout", stash, "--", ".")
    # The README was generated against the starting checkout; regenerate it on the
    # trunk tip so the readme gate judges the tree actually being pushed.
    _run([sys.executable, _tool("gen_readme.py")], cwd=str(REPO),
         capture_output=True, env=_tool_env())
    git("add", "-u")
    if not git("diff", "--cached", "--quiet", check=False).returncode:
        print("upstream: the trunk already matches; nothing to publish")
        git("checkout", "-q", started_on)
        return 0
    merges = [r for r in applied if not r.get("live")]
    stamps = [r for r in applied if r.get("live")]
    what = " and ".join(w for w, rows in (("upstream merges", merges),
                                          ("published_sha backfills", stamps)) if rows)
    subject = f"records: {what} ({', '.join(r['name'] for r in applied)})"
    if len(subject) > 72:
        subject = f"records: {what} ({len(applied)} projects)"
    body = "\n".join([f"- {r['name']}: {r['repo']}#{r['num']} merged "
                      f"{(r['merged_at'] or '')[:10]}" for r in merges]
                     + [f"- {r['name']}: published_sha backfilled to {r['live'][:12]}"
                        for r in stamps])
    git("commit", "-q", "-m", subject, "-m",
        body + "\n\nCommitted directly by `upstream.py --apply --direct`.")
    git("push", "-q", "origin", f"HEAD:{trunk}")
    print(f"\nupstream: committed {len(applied)} correction(s) to {trunk} directly "
          f"({git('rev-parse', '--short', 'HEAD').stdout.strip()})")
    git("checkout", "-q", started_on)
    return 0


def _publish_branch(git, applied, trunk, stash, started_on):
    """The steps of publish() that move the checkout. Any git failure raises out of
    here and publish() restores the starting state."""
    git("checkout", "-q", "--", ".")                   # tree now matches HEAD
    git("fetch", "-q", "origin", trunk)
    git("checkout", "-q", "-B", BRANCH, f"origin/{trunk}")
    git("checkout", stash, "--", ".")                  # replay the edits onto the trunk
    git("add", "-u")                                   # tracked edits only, never strays

    if not git("diff", "--cached", "--quiet", check=False).returncode:
        print("upstream: branch matches the trunk; nothing to publish")
        git("reset", "-q", "--hard", f"origin/{trunk}")
        git("checkout", "-q", started_on)
        return 0

    names = ", ".join(r["name"] for r in applied)
    merges = [r for r in applied if not r.get("live")]
    stamps = [r for r in applied if r.get("live")]
    what = " and ".join(w for w, rows in (("upstream merges", merges),
                                          ("published_sha backfills", stamps)) if rows)
    # The subject doubles as the PR title (--fill-first), and pr_intent holds every
    # title to its maximum. A handful of names reads better than a count, but a
    # fleet-wide sweep names dozens of projects, and refusing to open the tool's own
    # PR over its own title is not a gate anyone needed.
    import pr_intent
    subject = f"records: {what} ({names})"
    if len(subject) > pr_intent.TITLE_MAX:
        subject = f"records: {what} ({len(applied)} projects)"
    git("commit", "-q", "-m", subject)
    git("push", "-q", "--force-with-lease", "-u", "origin", BRANCH)

    existing = gh_json(["pr", "list", "--head", BRANCH, "--state", "open",
                        "--json", "number,url"]) or []
    body = ("Record corrections from the reconciliation sweep, verified against "
            "GitHub.\n\n"
            + "\n".join(f"- **{r['name']}** -- {r['repo']}#{r['num']} merged "
                         f"{(r['merged_at'] or '')[:10]}" for r in merges)
            + ("\n" if merges and stamps else "")
            + "\n".join(f"- **{r['name']}** -- published_sha backfilled to "
                        f"`{r['live'][:12]}`, the live head of open PR "
                        f"{r['repo']}#{r['num']} (record predates the fix flow)"
                        for r in stamps)
            + "\n\nOpened by `utils/upstream.py`. A protected trunk cannot be written "
              "directly, so this arrives as a PR like everything else.\n\n"
              "This branch is regenerated from the trunk on every run and force-pushed, so "
              "the PR always reflects current drift rather than accumulating. Closures are "
              "never applied automatically -- withdrawn, rejected and superseded look "
              "identical to the API and mean different things.\n")
    if existing:
        _run(["gh", "pr", "edit", str(existing[0]["number"]), "--body", body],
                       cwd=str(REPO), capture_output=True, text=True)
        print(f"\nupstream: updated existing PR {existing[0]['url']} "
              f"({len(applied)} correction(s))")
    else:
        # Check our own title before opening: a tool that enforces a convention on
        # everyone else and exempts itself teaches people the convention is optional.
        chk = _run([sys.executable, _tool("pr_intent.py"), "--check-title",
                    "--branch", BRANCH, "--title", subject],
                   cwd=str(REPO), capture_output=True, text=True, env=_tool_env())
        if chk.returncode:
            print(chk.stdout.strip(), file=sys.stderr)
            print("upstream: refusing to open a pull request with that title",
                  file=sys.stderr)
            git("checkout", "-q", started_on)
            return 1
        _run(["gh", "pr", "create", "--fill-first", "--body", body],
                       cwd=str(REPO), capture_output=True, text=True)
        print(f"\nupstream: opened a PR with {len(applied)} merge(s)")
    git("checkout", "-q", started_on)                  # leave the caller where it was
    return 0


if __name__ == "__main__":
    import trunk  # noqa: E402 - run the trunk's copy of this tool, see trunk.py
    trunk.reexec(__file__)
    sys.exit(main())
