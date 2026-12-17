#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Regenerate the MOAT project table in README.md between sentinel markers,
preserving all hand-written prose outside them. Reads every project's record across
refs, not just the folders on this branch -- the table is the progress board, so work
in flight has to appear on it (see load_projects). Idempotent: same data -> identical
bytes, given the same refs.

Usage:
  python3 utils/gen_readme.py            # rewrite README.md
  python3 utils/gen_readme.py --check    # exit 1 if README is stale (CI)"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moatlib  # noqa: E402

REPO_ROOT = moatlib.REPO_ROOT
README = REPO_ROOT / "README.md"
START = "<!-- MOAT:TABLE:START -->"
END = "<!-- MOAT:TABLE:END -->"
EMPTY = ("_No projects adopted yet. Run `python3 utils/discover.py` then adopt "
         "rows from `data/candidates.json`._")


def load_projects():
    """Every project across refs, not just the ones whose folder is on this branch.

    The table is the progress board, so work in flight has to appear on it. An
    in-flight project's folder lives on its own port branch, and reading the working
    tree alone would silently drop it -- which is the opposite of what a progress
    board is for: it would show MOAT doing less precisely while it does more."""
    out = []
    for name in sorted(moatlib.all_projects()):
        rec, _where = moatlib.project_record(name)
        if rec is None:
            continue
        d = REPO_ROOT / "projects" / name
        # Delivery tracking. pr_state (open/merged/closed) drives the PR glyph; a
        # recorded disposition covers the projects that ended some other way, such as
        # a licence that bars contributing a port that works. See outcome_cell().
        disp = moatlib.get_disposition(moatlib.upstream_full_name(d.name) or "")
        if disp and disp.get("disposition") == "skip":
            rec["disposition"] = disp.get("reason")
            rec["disposition_note"] = disp.get("note")
        # A project whose AMD support already exists, upstream or in someone else's
        # port, has no port of ours to show. Its disposition record keeps intake from
        # repeating the work; a row would only pad the board. A PR of ours still shows.
        if rec.get("disposition") in HIDDEN_DISPOSITIONS and not rec.get("pr_url"):
            continue
        out.append(rec)
    return out


HIDDEN_DISPOSITIONS = {"already-supported", "ported-elsewhere"}


# A gate is proven, or it is not. Ranked best-first: a project with one architecture
# proving a gate and another still working on it shows the proof.
GATE_RANK = ["proven", "stale", "working", "queued", "blocked", "none"]
GATE_GLYPH = {"proven": "✅", "stale": "🔄", "working": "🔧",
              "queued": "⬜", "blocked": "🚫", "none": "—"}
WORKING_STATES = {"porting", "planning", "reviewing", "ported", "delta-ported",
                  "review-passed", "changes-requested", "validation-failed",
                  "planned", "screened"}
QUEUED_STATES = {"port-ready", "awaiting-fork", "awaiting-upstream",
                 "unclaimed", "not-portable"}
# `completed` and `revalidate` are read before these sets, so between them the four
# groups must partition moatlib.STATES exactly. Checked rather than trusted: this
# carried a "validating" state that moatlib has never had, and the failure mode of a
# state landing in no group is a silent "—" in the table -- a cell that says nothing
# is recorded about a project someone is actively working on.
_UNGROUPED = set(moatlib.STATES) - WORKING_STATES - QUEUED_STATES - {"completed", "revalidate"}
_UNKNOWN = (WORKING_STATES | QUEUED_STATES) - set(moatlib.STATES)
assert not _UNGROUPED, f"gen_readme: states in no glyph group: {sorted(_UNGROUPED)}"
assert not _UNKNOWN, f"gen_readme: glyph groups name states moatlib lacks: {sorted(_UNKNOWN)}"


def gate_state(project, gate):
    """(verdict, arch) for one gate on one project.

    Reads the per-platform records the project already keeps and reports what they
    prove, which is the question the gate asks: has ANY architecture carrying this
    property actually run the tests at the current code? The architecture that did it
    comes back too, since "proven, and here is what proved it" is more use than a
    bare tick."""
    head = project.get("head_sha")
    plats = project.get("platforms") or {}
    if (project.get("waivers") or {}).get(gate, {}).get("approved_by"):
        return ("waived", None)
    best, best_arch = "none", None
    for arch in sorted(plats):          # deterministic pick when several qualify
        blk = plats[arch]
        if gate not in moatlib.gates_for(arch):
            continue
        state = moatlib.platform_state(project, arch)
        # A completed validation is evidence, and stays evidence even if the platform
        # was later marked blocked -- projects withdrawn on licence grounds carry a
        # block on every platform, and the port really did run. What that means for
        # the contribution is the Outcome column's job, not this one's.
        if state == "completed":
            verdict = ("proven" if (not head or moatlib.same_commit(blk.get("validated_sha"), head))
                       else "stale")
        elif blk.get("blocked"):
            verdict = "blocked"
        elif state == "revalidate":
            verdict = "stale"
        elif state in WORKING_STATES:
            verdict = "working"
        elif state in QUEUED_STATES:
            verdict = "queued"
        else:
            verdict = "none"
        if GATE_RANK.index(verdict) < GATE_RANK.index(best):
            best, best_arch = verdict, arch
    # No architecture carrying this gate has recorded anything. If the gate is still
    # UNSATISFIED the honest cell is "not started" rather than "nothing recorded": it
    # is waiting on hardware, which is what an `awaiting-port` record used to say once
    # per arch. If the gate IS satisfied, some other arch proved it and the branches
    # above already said so.
    #
    # Queued and not "working", whatever the stage: this cell is about ONE GATE, and
    # rendering a project at `porting` as in-progress under wave32 would claim work on
    # hardware nobody has touched. How far the project has got is the Outcome column's
    # business. A project judged unportable is not waiting on hardware at all, so it
    # keeps the blank.
    stage = moatlib.project_stage(project)
    if (best == "none" and stage and stage != "not-portable"
            and gate in moatlib.unsatisfied_gates(project)):
        best = "queued"
    return (best, best_arch)


def gate_cell(project, gate):
    """Just the glyph. Which card proved a gate is in the project's status file; a
    column of architecture names is noise in a table 152 rows long, and the gate is
    the claim being made."""
    verdict, _ = gate_state(project, gate)
    return "🎫" if verdict == "waived" else GATE_GLYPH[verdict]


def outcome_cell(p):
    """The Outcome column: what this project actually delivered. An upstream PR
    (any state) is shown by its glyph + number. Projects without a PR carry a recorded
    disposition in data/dispositions.json:
      already-supported / ported-elsewhere -- AMD support exists without us, so
                    there is no port to show. A screening result, not a row on a
                    porting board: data/dispositions.json is its record, and
                    load_projects drops the row unless we opened a PR.
      license-blocked -- the port may work, but the upstream license (non-commercial,
                    no-derivative, or otherwise incompatible) bars contributing it.
                    The platform cells stay truthful (the port was built/validated)
                    and the outcome carries ⚖️.
      cant-port / not-a-target / duplicate / declined -- set aside. ⚪
      opted-out -- the maintainer asked not to receive our pull requests. Reads the
                    same ⚪, and deliberately so: whose decision it was belongs in the
                    record, not in a glyph on a board about ports.
    No PR and no disposition -> pending (—)."""
    if p.get("pr_url"):
        # pr_state is the authority: the PR lifecycle is one project-level fact, not
        # something an arch's validation record carries. pr_merged_at backs it up for
        # any record written before that was true. A maintained ruling outranks the
        # closure it rode in on: "closed" alone reads as declined-and-done, and the
        # one thing this cell must not say about a branch upstream sends its users
        # to is that nothing came of it.
        state = p.get("pr_state") or ("merged" if p.get("pr_merged_at") else "open")
        glyph = {"merged": "🟣", "closed": "🔴"}.get(state, "🟢")
        num = p.get("pr_number")
        if num is None:  # derive from the .../pull/<n> URL tail when not recorded
            tail = p["pr_url"].rstrip("/").rsplit("/", 1)[-1]
            num = tail if tail.isdigit() else "?"
        if p.get("maintained"):
            return f"🔵 [#{num}]({p['pr_url']}) fork is upstream's AMD path"
        via = p.get("landed_via")
        if via and state == "merged":
            where = (f"#{via['number']}" if via.get("number") is not None
                     else (via.get("commit") or "commit")[:9])
            return f"{glyph} [#{num}]({p['pr_url']}) via [{where}]({via['url']})"
        split = (p.get("pr_split") or {}).get("prs")
        if split and state == "merged":
            return f"{glyph} [#{num}]({p['pr_url']}) + {len(split) - 1} more split PRs"
        return f"{glyph} [#{num}]({p['pr_url']})"
    disp = p.get("disposition")
    if disp == "license-blocked":
        # First sentence only: the full reasoning lives in the project's notes.md, and
        # a paragraph inside a table cell wraps the row into unreadability.
        note = (p.get("disposition_note") or "").split(".")[0].strip()
        return f"⚖️ license-restricted -- {note}" if note else "⚖️ license-restricted"
    if disp:
        return f"⚪ {disp}"
    # A recorded verdict that this codebase cannot be ported. Not a disposition -- the
    # project was adopted, screened, often planned and attempted, and that write-up is
    # the deliverable -- but it is settled the same way, so it reads the same way. A
    # blank here would file a decision under "pending".
    if p.get("stage") == "not-portable":
        return "⚪ not-portable"
    if p.get("on_hold"):
        return "⏸ on hold"
    # Finished work with nowhere upstream to send it. Not a blank: "nothing
    # recorded" is the opposite of a port whose fork is the place to get it.
    if p.get("no_upstream"):
        return "🔵 fork is the AMD path; upstream takes no pull requests"
    # A release line ships as a tagged branch on the fork, never as an upstream
    # pull request: the tag once it is signed off, and the plan until then.
    if moatlib.release_line(p):
        rel = p.get("release")
        if rel:
            return (f"\U0001f535 released on the fork as `{rel.get('tag')}` "
                    f"([branch]({p.get('fork_url')}/tree/{p.get('fork_branch')}))")
        return "\u2014 fork release line; no upstream pull request"
    return "—"


def render_table(projects):
    if not projects:
        return EMPTY
    # Alphabetical by name (case-insensitive) so the table is a lookup-by-name
    # reference; the per-row glyphs still convey status. (Popularity/priority order
    # buried manually-adopted projects at priority 0 and told no progress story.)
    projects = sorted(projects, key=lambda p: p.get("name", "").lower())
    # Three short blocks beat one long sentence: what the columns mean, then a key
    # for each kind of cell. Someone scanning for "what is wave64" should find it on
    # its own line rather than in the middle of a paragraph.
    gates = list(moatlib.REQUIRED_GATES)
    legend = "\n".join([
        "**Coverage is proven per gate, not per machine.** A gate is met once *any* AMD GPU",
        "with that property has run the project's real test suite. Which specific card did it",
        "is recorded in each project's status file.",
        "",
        "| gate | what it covers |",
        "|---|---|",
        "| `wave64` | data-center cards -- Instinct MI200/MI300 class (CDNA), 64 threads per wavefront |",
        "| `wave32` | desktop and workstation cards -- Radeon RX / PRO (RDNA), 32 threads per wavefront |",
        "| `windows` | the port builds and runs on Windows, not only Linux |",
        "",
        "A wavefront is AMD's analogue of an NVIDIA warp, which is always 32 threads. Code that",
        "silently assumes 32 is the single most common way a CUDA port breaks on AMD, so the two",
        "widths are proven separately rather than assumed to follow from each other.",
        "",
        "| cell | meaning | | outcome | meaning |",
        "|---|---|---|---|---|",
        "| ✅ | proven on the current code | | 🟣 | contribution merged upstream |",
        "| 🔄 | proven earlier; the code has moved since | | 🟢 | pull request open |",
        "| 🔧 | in progress | | 🔴 | pull request closed |",
        "| ⬜ | not started | | 🔵 | the fork is where AMD support lives: upstream points users at it instead of merging, is archived and takes no pull requests, or will never take the port and the fork ships tagged releases |",
        "| 🚫 | blocked, with a reason recorded | | ⚖️ | licence bars contributing the port |",
        "| 🎫 | waived for this project, with maintainer approval | | ⚪ | set aside, with the reason recorded |",
        "| — | nothing recorded | | ⏸ | on hold, deliberately not being worked |",
        "| | | | — | nothing recorded |",
        "",
        "The project name links upstream.",
    ])
    headers = ["Project"] + [f"`{g}`" for g in gates] + ["Outcome"]
    aligns = ["---"] + [":---:"] * len(gates) + ["---"]
    lines = [legend, "",
             "| " + " | ".join(headers) + " |",
             "| " + " | ".join(aligns) + " |"]
    for p in projects:
        name = p.get("name", "?")
        up = p.get("upstream_url")
        if p.get("fork_url"):
            proj = f"[{name}]({up}) ([fork]({p['fork_url']}/tree/{p.get('fork_branch') or moatlib.PORT_BRANCH}))"
        else:
            proj = f"[{name}]({up})"
        cells = [gate_cell(p, g) for g in gates]
        lines.append("| " + " | ".join([proj] + cells + [outcome_cell(p)]) + " |")
    return "\n".join(lines)


def splice(readme_text, body):
    if START not in readme_text or END not in readme_text:
        raise SystemExit(f"gen_readme: README.md is missing {START} / {END} markers")
    head = readme_text[:readme_text.index(START) + len(START)]
    tail = readme_text[readme_text.index(END):]
    return f"{head}\n{body}\n{tail}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gen_readme")
    ap.add_argument("--check", action="store_true", help="exit 1 if README is stale")
    args = ap.parse_args(argv)
    current = README.read_text(encoding="utf-8")
    new = splice(current, render_table(load_projects()))
    if args.check:
        # Judged only where the port refs exist -- check.py's readme gate skips it
        # otherwise, because the table renders across refs and cannot be reproduced
        # without them.
        if new != current:
            sys.stderr.write("gen_readme: README.md is out of date (run gen_readme.py)\n")
            return 1
        print("README.md table is up to date")
        return 0
    README.write_text(new, encoding="utf-8")
    print("README.md table regenerated")
    return 0


if __name__ == "__main__":
    import trunk  # noqa: E402 - run the trunk's copy of this tool, see trunk.py
    trunk.reexec(__file__)
    sys.exit(main())
