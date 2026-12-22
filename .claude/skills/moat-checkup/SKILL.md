---
name: moat-checkup
description: Check what MOAT needs from a person -- ports approved and ready to submit upstream, maintainers waiting on a reply, upstream PRs that merged or closed, and landed work going stale. Use at the start of a session, after approving a port, when a maintainer comments, or when the user asks what needs attention.
---

# MOAT checkup

Everything after a port is approved: getting the contribution in front of maintainers,
keeping it alive through review, and noticing when landed work goes stale.

Run this when you want to know what MOAT needs from you -- at the start of a session, after
approving a port, or when a maintainer has been in touch. It is a checkup, not a pipeline
stage: none of it is selected by `next-task`, because it is event-driven (a maintainer
comments, a PR merges, a landed port goes stale) rather than state-driven.

It is a skill rather than a dispatched agent because every step ends at a person. A
child agent could read the threads and draft the replies, but it could not post them, so it
would hand everything back anyway -- and the round trip costs more than doing it here.

## The checkup, in order

    gh issue list --repo AMD-Ecosystem/moat --label opt-out --state open   # anyone who asked us to stop
    python3 utils/port_request.py list           # ports people asked for (section 9)
    MOAT_ALLOW_TRUNK=1 bash utils/orient.sh      # approved ports, fork releases, next work
    python3 utils/upstream.py --review           # finished ports with no review PR open
    python3 utils/upstream.py --attention        # who is waiting on us
    python3 utils/upstream.py --fix-review       # staged fix rounds with no review PR open
    python3 utils/upstream.py --merge-fix        # approved fix rounds ready to fast-forward
    python3 utils/upstream.py --drift            # maintained forks vs upstream's advance
    python3 utils/upstream.py --finish-release   # approved release lines ready to tag (section 3)
    python3 utils/upstream.py --approvals        # approvals overtaken by a push or a body edit
    python3 utils/upstream.py --dry-run --stamp  # where our record disagrees with GitHub (incl. a moved PR head)
    python3 utils/moatlib.py waivers             # gate waivers waiting on a maintainer
    python3 utils/moatlib.py stalled             # projects every architecture gave up on, and gate gaps
    python3 utils/deferred.py pending            # deferrals nobody has ruled on
    python3 utils/moatlib.py lessons             # reviewed lessons waiting to reach a skill (section 8)

The opt-out listing is section 0 and comes before everything else: a maintainer who
asked us to stop is the one item here where continuing to work is worse than doing
nothing. The checkup runs from `main`, where `orient.sh` refuses to go past its
hook and guard checks unless `MOAT_ALLOW_TRUNK=1` is set; with it, it runs the
upkeep (fork releases, the approved-port and waiver lists, lessons, misplaced
folders, deferrals) and lists actionable branches instead of dispatching a port.
On a port branch the plain command does the same upkeep. It is not read-only
either way: it installs hooks, pulls, and releases forks. `orient.sh` names any
port whose approval is standing and whose gates are met. `--review` is where work piles up: a port cannot be approved until its review PR
exists, and nothing opens one automatically, so ports sit finished and unreviewable --
the report names them all; do not trust any remembered count. A port whose earlier
PR already merged reappears here as a FOLLOW-UP, tagged with the PR it follows, once
new reviewed commits land past what that PR shipped (section 3).
`--review --apply --name <p> --title '<t>' --body-file <f>` opens one. `--attention`
lists open PRs where something needs a person: the PR no longer merges into its base
(top of the list -- a conflict blocks the merge outright and no sha-comparing sweep
can see it), a maintainer asked for something, had the last word, or has gone quiet.
`--fix-review` and `--merge-fix` are the two ends of a staged fix round (section 2);
both test-merge the staged tip against the live upstream base, so a round that would
flip the PR to CONFLICTING is caught before anyone approves it and again before the
push -- a conflict there means the round must merge the base and resolve it.
`--drift` is the closed-PR counterpart of the conflict check: a maintained fork
(section 3) has no live PR whose mergeable field anyone computes, so this sweep is
the only thing that notices upstream moving against the port. `--approvals` catches a review GitHub still shows as green over content
nobody approved. `--dry-run` is bookkeeping, and a HEAD-MOVED line in it is section
2's maintainer-push case; `--stamp` records in `data/reconciled.json` that the sweep
ran (a tracked file, so a plain `--dry-run` writes nothing), which is what quiets
orient's "last reconciled" nag. `stalled` prints two kinds of row: projects every
architecture gave up on before review, and `<name> gate-gap <gate>: <why>` for a
reviewed project with a required gate nothing can be sent to satisfy (every
platform that carries it is blocked or offline). Both wait on a person: other
hardware, clearing a block, a waiver, or `set-not-portable`. The waiver listing is section 6: a waiver nobody has
answered is a finished port that cannot be submitted.

Nothing runs on a schedule. This checkup IS the sweep, so the record only reconciles when
someone runs it -- which is why `orient.sh` reports how long it has been.

An upstream repository that was renamed or transferred (HEonGPU moved to an
organization mid-review) keeps working through GitHub's redirect, but only until the
old name is reused. A person records the move with
`moatlib.py set-upstream-url <name> <new URL> --by <who>`; it writes only when the new
URL is the canonical name of the recorded `upstream_repo_id`, so it follows a rename
and cannot repoint a project at a different repository.

A maintainer may close our PR and merge the same work through a PR of their own
(colmap #4635 landed as the maintainer's #4795). GitHub then reports ours CLOSED, which
is neither a decline nor a merge of that PR. A person records it with
`moatlib.py set-pr-landed-via <name> <merged PR URL> --by <who>`: `pr_url` stays ours,
`pr_state` reads `merged` with the other PR's merge time, `landed_via` names it, and the
sweep stops reporting drift. It is verified live (ours closed unmerged, theirs merged in
the same repository, every commit of ours among theirs); a rewrite of the work needs
`--content-differs`, asserted by the person after reading both. When the maintainer took
the work in a commit with no pull request (MMseqs2 #1174, synced from their own source
repository), pass that commit's URL instead: it must be on the default branch of the same
repository, and `--content-differs` is then always required.

A port the maintainers asked for in pieces (gpu4pyscf: ten PRs tracked in an issue)
has no single PR of ours to record. Once a person has compared the port branch with
upstream and rules that the pieces carry it, `moatlib.py set-landed-split <name>
<PR URL>... --by <who>` checks each PR is merged in the upstream repository, records
them in `pr_split`, makes the latest one `pr_url` with `pr_state` merged, and sets
`published_sha` to the head, so nothing is outstanding.

## The gate is the approval, and it covers exactly what was approved

Approving the review PR on our own fork means approving the code, the title and the body.
That is the whole content of the upstream PR, so opening it publishes nothing that was not
read and agreed to. Opening it is therefore MECHANICAL -- you do not ask again. It still
happens here rather than on a schedule, because the credentials to open a PR on someone
else's repository belong in a session and not in a standing secret.

The approval happens in ONE place -- that PR page -- and the maintainer does one thing
there: leave a comment containing `/moat approve <sha>` on a line by itself, in either
box GitHub offers -- a review comment or an ordinary conversation comment. `<sha>` is
the head commit they reviewed, 7 or more characters; the instructions comment the
tool posts on the review PR shows the line with the head filled in. Not the
Approved button: they authored the pull request, because agents open it with their
credentials, and GitHub greys the button out for an author. The sha is what lets
the gate tell an approval of this code from an approval of an earlier push: it
counts only while that commit is the review PR's head. The review form carries the
commit it was written against, so there the sha may be left off; a conversation
comment without one reads `unbound` and approves nothing -- `--publish` says so and
prints the line to post. Do not ask them to also read a copy of the body somewhere
in this repo.

Rejection is a command too, because the author's Request Changes button is greyed out
exactly as Approve is: `/moat changes-requested` on a line by itself (or
`/moat request-changes`; both spellings are accepted) sends the port
back to the porter and blocks publish until that person posts `/moat approve <sha>`. Only
each author's latest command stands, a command quoted inside a code fence is ignored
(the instructions comment quotes both), and an unrecognized `/moat` line from someone
with write access blocks publish rather than being read as chatter. Audit a review
PR's command traffic with `python3 utils/moatlib.py pr-commands <name>`; `--publish`
lists ports with a standing objection as OBJECTED.

Your job is to snapshot what they approved:

    python3 utils/upstream.py --publish            # what is approved and ready
    python3 utils/upstream.py --publish --apply --name <p>  # open it, close the review PR

That second command is the whole submission: it re-checks the approval, the gates, the
licence, the fork's cleanliness (only where this host has the fork clone -- a host
without one has nothing to judge and the report says so, since the check already ran
on the hosts that validated), and the title and body -- for in-house vocabulary and
for hand-wrapping, since a maintainer may have asked for an edit and an edit is where
both creep back in. It then opens the upstream PR with the approved title and body
verbatim, records it, and closes the review PR. It runs where a human's credentials are --
your session -- because opening a pull request on someone else's repository needs access
no scheduled job can safely hold. `orient.sh` names any project waiting on it.

The BRANCH's vocabulary is re-scanned here too, read from the pull request itself
(commit messages and added lines), so no local clone is needed. The open-time scan
covered the whole branch, but a commit that lands between the review PR opening and the
approval is seen by neither that scan nor the staleness check -- the approval is given
against the new tip -- so publish is the one gate that can catch it.

Under the hood it snapshots the approval first:

    python3 utils/moatlib.py record-pr-approval <name>

reads the review PR and records the approver, the exact commit the approval names or was
attached to, and a hash of the title and body; it refuses an approval that is not current. Before opening upstream, `moatlib.py pr-approval <name>`
re-reads that PR and refuses if the approval was withdrawn or someone has changes
requested, if any commit landed after the approval, or if the title or body was edited
after it. An unreachable PR refuses too, and says which it is -- an outage is not a
withdrawn approval.

Those checks compare GitHub against GitHub -- the commit the review was given against
versus the branch tip now, the body's last-edit time versus the approval's -- so they hold
even though `status.json` is a file agents can write. **Editing the record does not make a
stale approval valid**, and an agent may neither grant one nor repair one. When it fails,
the answer is a fresh approval.

`upstream.py --approvals` REPORTS overtaken approvals -- snapshotted or not, since the
usual drift window (approved, then a push lands before anyone submits) predates the
publish-time snapshot; `--approvals --apply` marks them stale on the review PR. A
plain APPROVED review is dismissed; a `/moat approve <sha>` comment (the form every
self-authored review PR uses) has nothing GitHub can dismiss, so the stale notice is
a comment asking for a fresh approval. Nothing surfaces these on its own, so running
the report is a step of this checkup rather than something you react to. Marking
stale is a write on the fork and needs your credentials. GitHub goes on showing an
APPROVED review through both a later push and a body edit, so the page otherwise
claims someone signed off on content they never saw. Leave alone an approval already
withdrawn -- no nagging -- and any case where our record merely disagrees with
GitHub, which is a human's to sort out and never a reason to dismiss someone's
review.

Everything past that first post is a different matter. Replies to maintainers, follow-up
comments, an edited body, a re-request for review: none of these were read by anyone, each
is its own act, and each needs its own explicit yes. Draft it, show it, wait. **You never
speak for the project unprompted**, and an approval given for one post never carries to the
next.

## 0. Anyone who asked us to stop

    gh issue list --repo AMD-Ecosystem/moat --label opt-out --state open
    python3 utils/optout.py record <owner|owner/repo> --source <issue or comment URL>

A request can arrive as an issue here or as a comment on any of our pull requests, so
`--attention` (section 2) is the other place it turns up. Read it as an opt-out on the
plainest reading and do not ask for a reason -- nobody owes us one, and the cost of
honouring an ambiguous no is one project.

Recording it is the one decision of this kind an agent may make alone: it is the
maintainer's decision, carried into the record, and it can only ever cause less work.
It retires the projects it covers and blocks discovery, adoption and both routes
upstream. `record` also pushes the registry to the `optout-pending` branch at once,
and `--publish` and `--merge-fix` on every host read that branch before they act,
so the block on upstream writes does not wait for the pull request that carries
`data/optout.json` to the trunk. Open that pull request too: discovery and
adoption read the trunk's copy. What is left over -- closing the open pull request, deleting the fork -- is
visible on their repository and stays with a person; the command prints exactly what
to run.

Then reply once on the thread, saying it is done and that nothing further will arrive.
That is an upstream-visible post like any other and needs its own approval.

## 1. Opening the PR

Gate-ready is not sendable. `pr-ready` says the evidence is complete at `head_sha`; it
cannot see what happened outside the record afterwards, and a port can sit ready for
months. Before preparing any pull request run `python3 utils/moatlib.py pr-candidates
--freshness`, which asks GitHub whether upstream has since changed the port's files,
whether a port this one depends on is still unmerged, whether upstream is archived, and
whether the branch still has anything upstream lacks. A port it flags goes back through
a porter round that merges upstream (review and validation follow as usual) before
anyone drafts its title and body. Then read the diff itself against upstream's base, as
a maintainer will: of the first seven ports read this way (2026-11), the read
found a submodule repointed at a deleted fork (training broken for CUDA users too), a
port that changed no source of its own, a product whose entry points could not run,
validations that never ran the real program, and upstreams that had never merged an
outside pull request. None of that is in the record.

Preconditions, all of them:
- A standing approval: `moatlib.py pr-approval <name>` must pass.
- Every required gate satisfied (`moatlib.py pr-ready <name>`), or a maintainer-approved
  waiver. An agent-suggested waiver satisfies nothing.
- No skip disposition recorded in `data/dispositions.json`. A skip means the project
  was settled some other way -- delivered as a validation record, already supported
  upstream, or set aside -- and is not a PR candidate. (A `verify` flag from
  `triage.py verify` settles nothing and does not block.)
- The fork's working tree is clean. A validation built against uncommitted edits produces
  an unbuildable PR; this stranded baspacho and arrayfire.

The title and body you put on the review PR ARE the upstream title and body -- that is what
makes one approval enough. Write them for the external maintainer from the start, not as a
draft to be rewritten later; rewriting them after approval voids it.

The body describes the change on its own terms. **No MOAT vocabulary** -- no "lead", "follower",
"Strategy A/B", "head_sha", "validated_sha", "moat-port" as jargon. External maintainers
have no idea what those mean. Keep the technical rationale, drop the in-house labels. State
which GPUs it was tested on and what passed.

Check it mechanically before showing it for approval -- `python3 utils/jargon.py -` on the
drafted body, and `--port <name>` on the branch. Never a hand-typed `--commits` range:
that is how the check once got scoped to the newest commit and stayed that way through
a full review, and a bare range also skips the added-lines scan the review gate runs.
This rule was written down and still kept reaching PRs, which is why it is now a
command rather than a reminder.

`--publish --apply --name <p>` records the PR it opens. `moatlib.py set-pr-open <name>
<pr_url> <pr_number>` is for recovery only -- a PR that exists upstream and that the
record does not know -- like `set-fix-merged`; it is never a step of opening one by
hand.

## 2. Maintainer rounds

This is the bulk of the work and where the value is.

- Read the whole thread before responding, including review comments on specific lines
  (`gh pr view <n> --repo <upstream> --json comments,reviews`).
- Distinguish a request for a code change from a question you can answer.

A code change goes through the STAGED FIX FLOW, because the open PR's branch is
upstream-visible and a push to it lands in front of the maintainer before anyone here
has reviewed, revalidated, or approved it:

1. Route to the porter: set state `porting` (takes the fork-write lock;
   `changes-requested` is not reachable from `review-passed`, the stage an open
   upstream PR sits at), and `moatlib.py fix-branch <name>` names the staging branch
   -- `moat-fix-<pr#>`, cut from the published tip. The porter pushes ONLY that
   branch and advances `head_sha` to its tip.

   `fix-branch` also puts the project's folder back on `port/<name>` if a finished
   port had left it on the trunk, because the round is about to write records and
   the trunk is protected -- most open-PR records are trunk-resident, so expect that
   line and let it happen. And it confirms against GitHub that what the record calls
   the head is what the PR actually shows before it writes `published_sha`; if it
   refuses because those disagree, that is the HEAD-MOVED case below, not a hiccup.
2. The head move flips validated platforms to `revalidate` -- correct and expected;
   the evidence is gathered at the staging tip, BEFORE anything is visible upstream.
3. Reviewer reviews the delta; validators revalidate; then
   `upstream.py --fix-review --apply --name <p> --title '<t>' --body-file <f>` opens
   the fork review PR (`moat-fix-<pr#>` -> `moat-port`). Its diff is the delta; its
   title and body are NOT republished upstream, so say plainly what the maintainer
   asked, what changed, and what revalidated. A body section headed exactly
   `## Upstream reply` is the one upstream-visible part: approve it and it is posted
   verbatim on the upstream PR after the merge, behind a standing AI-disclosure line
   the tool prepends (`REPLY_NOTE` in `utils/upstream.py`) -- do not write the
   disclosure into the draft by hand. That section ends at the next `##`
   heading, so anything written for our own eyes goes after one.
4. `/moat approve <sha>` on that PR, then `upstream.py --merge-fix --apply --name <p>`
   re-checks the live approval and every gate, and that the review PR really is
   this fork's staging branch into its port branch, fast-forwards `moat-port` to
   exactly the approved tip, posts the approved reply, records `published_sha`, and deletes the staging
   branch. Same contract as `--publish --apply`: mechanical because a person
   approved exactly this content. Do not push `moat-port` by hand -- the fork's
   pre-push hook (`moatlib.py protect-fork`) refuses it while the PR is open, and
   lets the approved merge through only on a one-shot token the tool writes for
   that exact commit and ref.

   Run it from a host that has the fork clone AND can write the record; it reports
   HELD rather than moving the PR when either is missing, because the one thing this
   must never leave behind is an upstream PR that moved and a record that cannot say
   so.

A question needing no code change is answered in a comment: draft it, show it, wait --
or fold it into the next fix round's `## Upstream reply` so one approval covers it.
Reply tone: plain and short. No "happy to...", no employer name-dropping, nothing
lawyerly. Answer the question asked.

`--dry-run` reporting HEAD-MOVED for an open PR means its branch moved outside this
flow -- usually a maintainer editing our branch, which they did on purpose. Read what
landed, review the commit(s), and put a recommendation in front of a person; never
auto-absorb or revert it. If the person accepts the content, record it with
`moatlib.py accept-pr-head <name> --by <who>` (it checks the new head descends from the
published tip and moves `published_sha` to it); `fix-branch` then stages a fresh round
from the new tip, and that round revalidates.

A staged round can also become pointless before it merges: upstream lands the same fix
itself (lc0 #2454 did, while moat-fix-2420 sat staged), the maintainer withdraws the
request, or the PR merges or closes with the round still recorded. Whether to drop it is
a person's call; they record it with `moatlib.py abandon-fix <name> --by <who> --reason
"<why>"`, which clears the round, returns `head_sha` to the round's base (so evidence
gathered on the dropped tip stops counting, and a platform that had validated the
base before the round reads validated there again), and keeps the dropped branch and
tip in `fix_abandoned`. The staging branch stays on the fork as evidence.

If a maintainer signals they will not take the contribution, stop and record it rather
than pushing. Record it with `moatlib.py set-pr-closed <name> --note "<why>"` (refused
for a PR recorded merged; repeating it changes nothing), and if the
project is settled for good ask for a disposition; a declined PR is a real result and
belongs in the record. One decline is not settled: a maintainer who closes the PR but
points their users at the fork instead -- a README section, a closing comment naming the
branch -- has adopted the fork BY REFERENCE, and that is the maintained-fork case in
section 3, recorded by a person with `set-maintained`.

## 3. Merge and after

On merge: `moatlib.py set-pr-merged <name>`. Recording it twice keeps the first merge
time. If a fix round is still staged when the PR merges or closes, the command
records the finish and warns: the round can no longer merge, so a person rules
`abandon-fix`.

A merged PR is not the end of the port branch. When later work lands on it --
reviewed and revalidated exactly like the first round, with the same gates binding
at the new head -- the port is a FOLLOW-UP candidate and the whole submission shape
repeats: `--review` lists it tagged with the finished PR, the review PR's diff is
the delta past what that PR shipped, its title and body are the next upstream PR's
verbatim, one `/moat approve` covers all three, and `--publish --apply` opens the
next upstream PR after the same live re-checks. Nothing about the contract widens:
the follow-up rides the same pre-authorized publish, and a stale platform or an
unanswered waiver blocks it exactly as it would a first PR.

Two preconditions are the follow-up's own. The record must say what the finished PR
shipped -- `published_sha`, which `--dry-run` reports as BACKFILL where missing and
`--apply` stamps from the live PR -- because that tip is the baseline the delta is
judged and scanned against. And the fork's default branch must be fast-forwarded
past the merge before the review PR opens: the review diff is judged against it,
and an unsynced mirror replays the already-merged round in front of the reviewer
(the tool refuses and says so). A squash-merged PR cannot be synced past: once a
person rules that upstream's squash commit shipped what we published,
`moatlib.py accept-squash <name> <squash-sha> --by <person>` checks that its tree is
identical to `published_sha` and makes it the baseline; the port branch must then
contain that commit (merge upstream into it as a round if it does not). Opening the review PR archives the finished PR into `pr_history`
(`moatlib.py archive-pr` exists for recovery), and once the follow-up PR is open
the branch is frozen again and maintainer requests go through the fix flow above.

Landed work still needs tending. Upstream moves, and a port that worked six months ago can
stop building. Periodically re-check merged projects: does the current upstream still build
and pass on AMD hardware? This is the case the org fork ownership exists to support -- the
fork is the place a fix gets prepared.

### Maintained forks

The other way a PR ends well: the maintainer declines the merge but points their users
at the fork -- aihwkit is the origin case, IBM closing #770 while adding a README
section that names `AMD-Ecosystem/aihwkit` `moat-port` as the way to run on AMD GPUs.
The branch is then public API: people clone it by the name upstream printed, so it can
never be renamed, rebased, or left to rot. A person records the ruling:

    python3 utils/moatlib.py set-maintained <name> --evidence <URL> --by <who>

From then on `pr_ready` refuses -- no follow-up PR re-offers what a maintainer
declined -- the fork pre-push hook keeps `moat-port` frozen exactly as under an open
PR, and `--drift` (in the checkup list above) watches upstream: how far its base
branch has moved past the last sync, whether the merge would conflict, and whether
its advance touches files the port changed. CONFLICT and OVERLAP both mean a sync
round is due; BEHIND can still break the HIP build -- upstream editing a CUDA file
the port compiles but never edited merges clean -- which is what the round's
revalidation exists to catch. `--drift --apply` also fast-forwards the fork's
default-branch mirror, which must track upstream or every compare goes stale.

A maintainer may also host the branch THEMSELVES: arrayfire closed #3708 and copied the
port's commits, unchanged, onto `arrayfire/arrayfire` `experimental/hip`, and pointed the
README there rather than at the fork. Record it the same way -- the fork's `moat-port`
stays the writable mirror of that branch and every behavior above still holds, `--drift`
included, as long as the two tips stay equal. What changes is DELIVERY: a sync round's
`--merge-fix --apply --name <p>` can only move the fork branch, so each round additionally needs an
upstream PR whose base is the maintainer's branch, and `--publish` cannot open that yet
(it targets the default branch). Until it can, that PR is a person's hand-approved
step. Say so in the `--note` when ruling, so the next sync round does not stall at
`pr_ready`'s refusal wondering how to reach upstream.

A sync round is a fix round with upstream's advance as its content, and it rides the
same machinery end to end: `moatlib.py sync-branch <name>` stages `moat-sync-<sha7>`
from the published tip and pins the upstream tip being absorbed (run again while a
round is staged, it reports that round as it stands and stages nothing); the porter MERGES
that tip in (never a rebase -- it would rewrite the commits upstream tells people to
clone), resolves, builds; head_sha follows the staging tip, so validated platforms
flip to revalidate on their own; `--fix-review` opens the fork review PR, `/moat
approve <sha>` gates it, and `--merge-fix --apply --name <p>` fast-forwards `moat-port` -- then tags
the tip `rocm-<date>`, so followers have fixed points to pin while the branch moves.
There is rarely an `## Upstream reply` here: nobody asked for the round. The PR-flow
states still bound the record: the project re-enters `porting` for the round and
returns to `review-passed` after it, exactly as a fix round does.

Upstream merging the port for real someday is the happy ending: a person records
`set-pr-merged` and clears the ruling with `set-maintained <name> --clear --by <who>`.

### No upstream destination

A port can finish with nowhere to send it: upstream archived the repository, so GitHub
refuses every pull request. dietgpu is the origin case -- validated on all three gates,
then listed as ready to open for a PR that could never exist. Nothing upstream says
anything about the fork, so this is not the maintained case above. A person records it:

    python3 utils/moatlib.py set-no-upstream <name> --evidence <URL> --by <who>

`pr_ready` then refuses, which takes the port off `pr-candidates` and the review-PR
sweep. The ruling refuses a record that still carries a fork review PR: close that PR
unmerged (approving it authorizes a publish that cannot happen; merging it destroys the
fork's upstream mirror) and `set-review-pr <name> --clear` first. The port branch is
not frozen and no drift sweep runs. The ruling also stands in for the PR in
`belongs_on_branch`: once every recorded platform is current at `head_sha` and no
deferral is ruled `now`, `misplaced` reports the branch as ready to merge to `main`.
A later fork commit recorded with `advance-head` re-homes the folder to `port/<name>`. Check for this before asking a person to approve a
review PR: `gh api repos/<owner>/<repo> --jq .archived`. `--clear` withdraws the ruling
if upstream is unarchived.

### Release lines

When upstream will never take AMD support (NVIDIA's Warp and cuCIM), the deliverable is
one fork branch per upstream release, each its own MOAT project (`warp-1.14`, scaffolded
with `--name` against `NVIDIA/warp`, depending on the previous line). A person makes
three rulings -- `set-fork-branch <name> release/1.14.0.amd0`, `set-delivery <name>
fork-release [--tag-format ...]`, and usually `set-fork-url` -- and `mirror-branch
<name>` then creates the pristine copy of upstream's release branch (the recorded
`fork_default_branch`, which only ever fast-forwards to upstream's SHAs) and the port
branch as an exact copy of it. Never push to the pristine branch by hand: it is the
review base, and the fork clone's hook refuses it.

The review PR is the usual one (`upstream.py --review`, port branch into the pristine
branch, same gates and approval rules) but it is never merged and carries no submission
note. `pr-candidates` lists a ready line as `RELEASE-READY`; `--publish` skips release
lines. After `/moat approve`:

    python3 utils/upstream.py --finish-release                      # READY / HELD / WAITING per line
    python3 utils/upstream.py --finish-release --apply --name <p>   # tag, record, close unmerged

`--finish-release --apply --name <p>` is pre-authorized on the `--publish` contract, one
named line per run like the other two writes: it re-reads the
approval and every gate, checks the review PR still runs port branch -> pristine base at
the recorded `head_sha`, that the base is still upstream's own history (a merged review
PR fails this), and that the tag is free; then it tags the approved commit, records
`release`, closes the review PR unmerged and refreshes the clone's hook. If the record
write fails after the tag, the review PR stays open and a rerun finishes the job (the
tag push is idempotent at the same commit); if only the close failed, the line is
listed as `RESUME` and a rerun does just the closing steps. Tags are annotated with
the approver and the review PR. A delivered line is frozen like a maintained fork
(`pr-state` says `delivered`; the hook also refuses moving or deleting a tag),
`misplaced` treats it as finished, and `--drift` watches upstream's release branch for
patch releases, which arrive as `sync-branch` rounds through `--fix-review` and
`--merge-fix` like any sync. The merge tags the new tip as a release (`v1.14.1-amd0`
from upstream's newest absorbed version tag, or the next `-amd<rev>` when there is
none) and records it; a sync review PR may not carry `## Upstream reply`, since there
is no upstream PR to post it on. A line that follows an upstream TAG (`upstream_tag`,
for upstreams that cut releases only as tags) never drifts: `--drift` prints `NEWTAG`
when upstream tags a newer patch in the same series. Bring it to the person, who moves
the line with `moatlib.py set-upstream-tag <name> <tag> --by <who>` (refused unless the
new tag descends from the old); then `--drift --apply` fast-forwards the mirror and a
`sync-branch` round absorbs it. A new minor release (v0.20.0 beside a v0.19 line) is a
new release line, which is the person's call too.

Release files. The review PR body names each release file (wheel, archive) in
backticks on one line with its sha256, and approving the PR approves exactly those
files. A person creates the draft GitHub release with its notes (the notes are not
in the review PR); then, once `--finish-release` has recorded the release:

    python3 utils/upstream.py --release-assets --name <p> --asset <file>...     # READY / ATTACHED / REFUSED
    python3 utils/upstream.py --release-assets --apply --name <p> --asset <file>...         --via <ssh-target> --container <name>                                # upload from that host

`--release-assets --apply` is pre-authorized on the same contract: it re-reads the
review PR, refuses unless its title and body still hash to the recorded approval,
attaches a file only when its sha256 equals the one the body names (hashed again on
the upload host), refuses when the release already has a different file of that name,
and reads every uploaded asset's digest back from GitHub. An `--asset
remote:<path>` is a file already on the `--via` host (inside `--container`); a local
file is streamed there first. Use `--via` from the Windows laptop: its uploads to
GitHub's asset host stall above a few MB, while a fleet container uploads the same
42 MB wheel in seconds. It never creates or publishes the release.

A new ROCm minor never makes a new release (Jeff Daily's ruling, 2026-12-04); a tag
changes only when the source does. For each delivered line, validate its released
commit under the new ROCm on every required gate, recording each pass with
`moatlib.py record-rocm-validation <p> <platform> --rocm <X.Y> --sha <released sha>
--evidence "<notes section>"`. With every gate met, bring the person the new ROCm's
files (names and sha256s); their approval is recorded with `moatlib.py
approve-rocm-assets <p> --rocm <X.Y> --asset <file>=<sha256>... --by <who>`, which
refuses while a gate lacks a pass under that ROCm. `--release-assets` then attaches
those files to the existing release like the review PR's own. A release line must
therefore keep the ROCm version out of its source and tag: the tag format is
`v{version}-amd{rev}`, and the build stamps the `+rocm<X.Y>.amd<rev>` label and ROCm pin, so
each ROCm's files have their own names. If the released commit needs a source fix for
the new ROCm, that is a sync-style fix round and a real patch release
(`v<version>-amd<rev+1>`), reviewed and approved as usual.

Names (Jeff Daily's ruling, 2026-12-04). The tag names our port's source revision:
`v{version}-amd{rev}` (`v1.16.1-amd0`, then `v1.16.1-amd1` for a fix release), read
the same way as the port branch `release/1.16.1.amd0`. The GitHub release title is
plain English with no revision: "Warp 1.16.1 for AMD GPUs", and ", update N" for a fix
release. Only the wheel version names ROCm, and it always carries the port revision:
`<version>+rocm<X.Y>.amd<rev>` (`1.16.1+rocm10.2.amd0`, then `1.16.1+rocm10.2.amd1`
with tag `-amd1`), so every wheel maps to exactly one tag. The build stamps the ROCm
part from the ROCm it used; the revision is a constant in the port's source that a fix
release increases. pip orders `rocm10.2.amd0` < `rocm10.2.amd1` < `rocm10.3.amd0`.

Rollout: release-line records are `schema_version` 4, which tooling from before this
feature refuses to load. A host must `branch-sync --apply` and re-run `orient.sh` (which
re-runs `protect-fork`, replacing v3 fork hooks that would let a push to a delivered
branch through) before it touches a release line. Creating and publishing the GitHub
release (its notes) are separate acts that need the person's approval of the exact
content; attaching the approved files is `--release-assets` above.

## 4. Keeping the record straight

A protected trunk creates a bookkeeping gap: once a project's PR has merged into the
control plane, later events -- the upstream PR merging, closing, or a maintainer requesting
changes -- still need recording, and the trunk cannot be written directly.

`python3 utils/upstream.py --apply` does this: it polls the recorded `pr_url`s, records
merges and verified `published_sha` backfills, regenerates the README table, and puts
the result on the one `record-sync` branch with a small pull request (regenerated from
the trunk and updated in place on every run, never a second one). A record that lives
on its own `port/<name>` branch is written there directly. It proposes and a person
merges; a closed-unmerged PR is reported, not recorded, because GitHub's fields are
wrong for some repositories. It refuses a checkout that holds other modified files,
and on a failed git step it stops and returns the checkout to the branch it started
on. Without this, every
upstream merge needs a hand-made PR and the table silently rots.

`--apply --direct` skips the PR and commits the same verified corrections straight to
the trunk (the pre-push gates still run). It is the maintainer's override while he is
MOAT's only developer: the tool refuses it unless `gh` is authenticated as an account
in `DIRECT_RECORD_SYNC` (`utils/upstream.py`), and always in a fleet job. Agents run on
his token, so an agent uses it only when he asks in that session, after reading the
drift lines against GitHub. Emptying that tuple restores the PR for everyone.

A port branch that falls behind the trunk's tooling is synced by `orient.sh`, or on
demand with `moatlib.py branch-sync --apply`. `branch-sync --all --apply` sweeps
every port branch; it skips one whose local copy holds commits the remote lacks
(reported as `local-work`, exit 1) instead of merging over them.

Also reactivate `awaiting-upstream` projects: those are parked on an external event (a
third party's PR landing, say), and when it happens the project becomes workable again.
No project is in that state at the moment, so there is nothing to check here until one
is parked -- the state exists for the case, not the other way round.

## 5. Fork requests

    python3 utils/upstream.py --forks

Projects screened and waiting for someone to create the fork. Agents cannot create
one, so this is a list for a person, and `orient.sh` prints it on every run.

`--forks --apply` releases them, wherever the record lives. A project whose folder is on
its own `port/<name>` branch is advanced there directly, through git plumbing that needs
no checkout, so you do not have to be standing on a branch to release the project it
holds -- and every project waiting on a fork is branch-resident, so reporting those
rather than advancing them once meant the one command for the job released nothing.

Safe here for the reason it would not be for the selector: this advances a RECORD.
Handing an agent a project whose plan and notes are absent from its tree is the thing
that must not happen, and releasing a fork does not do that.

Declines do not happen here. They are recorded through the intake queue --
`intake_queue.py apply --decline ... --by <who decided>`, carrying a person's answer
-- and the labels that older documents describe record nothing. `triage.py skip` is
the other writer of `data/dispositions.json`: a person's disposition of a candidate
that never went through the queue (it takes `--by` too), never an agent's shortcut
past it. `triage.py unskip <owner/repo> --by <who>` reverses one and keeps the
removed entry in `data/decisions.jsonl`.

## 6. Gate waivers awaiting a maintainer

    python3 utils/moatlib.py waivers

A port whose obstacle is the PLATFORM rather than the GPU -- a host runtime written to
POSIX, a Windows toolchain that will not load the runtime library -- can still go
upstream, but only behind a waiver on a gate `config/arches.toml` marks waivable: `windows`, or `wave64` in
the narrow case that file describes (GPU work that cannot be reached without a graphics
context). The validator that hit the obstacle records the case
(`moatlib.py suggest-waiver <name> windows --reason '<what stops it>'`); it satisfies
nothing and BLOCKS `pr-ready` until a maintainer answers, so suggesting one can never
let a port out early.

Approving is a person's act and never an agent's:
`moatlib.py approve-waiver <name> windows --by <who>`. Show them the reason and the
platform records behind it, and wait.

This list exists because the two ends are far apart in time. The obstacle is found
mid-port, often by an unattended run with nobody to ask; the answer comes from a person
who was not there. Before this had a writer, the determination was made once and then
hand-copied onto the second Windows arch in prose -- "carried from windows-gfx1101
determination" -- which is what a finding with nowhere to go looks like.

Refusing is an answer too, and the queue has to empty both ways or an unanswered
suggestion is reprinted forever and the only escape is approving it:
`moatlib.py refuse-waiver <name> <gate> --by <who> --note '<what to investigate>'`. The
note is required, because a refusal without one leaves the next agent where the last one
was and it will suggest the same waiver again. The gate stays unsatisfied either way; the
refusal just makes the block a known quantity.

Waiving is not the only answer, and often not the right one. A gate that no arch can
satisfy because the CODEBASE cannot be ported is `set-not-portable`; a gate failing on
one card because of a toolchain or library defect is a per-arch `blocked` flag with the
report registered against that project (`deferred.py add --project <name>`, see section
7), and it gates nothing as long as a sibling arch carrying the same attribute passes.

## 7. Deferrals nobody has ruled on

    python3 utils/deferred.py pending

Work a port set aside, with no person having decided it should stay set aside. A
deferral is cheap to record and easy to forget, and it fails silently: "we will get to
it" becomes nobody ever looked, and the port ships covering less than anyone realises.

`deferred.py decide <id> --choice defer|now --by <who>` records the ruling. Progress on
an item is not a ruling and an agent may record it: `deferred.py set-status <id> filed
--upstream <issue URL>` once the report is filed, `done` once the work is, `open` to
put it back. `--by` is
required and never defaulted, the same rule as a licence clearance or a gate waiver: an
agent may surface a deferral and may not rule on one, because deciding a scoped-out
feature stays scoped out is a judgement about what MOAT is delivering.

A deferral that ends without its work being done is closed, not marked `done`:
`deferred.py close <id> --as superseded|not-applicable --reason '<why>' --by <who>`
(`--superseded-by <id-or-URL>` names what replaced it). `superseded` is for a defect
someone else fixed or an item a newer one replaces; `not-applicable` is for one whose
premise turned out to be wrong. It is a person's ruling like `decide`, it applies to an
open or filed item, and the item then leaves `pending`, the default `list`, and the
`now` deferrals that keep a project on its branch. `set-status` neither reaches these
statuses nor reopens a closed item.

A summary recorded wrongly is corrected with
`deferred.py amend <id> --summary '<text>' --by <who> --reason '<what was wrong>'`,
which keeps the replaced text in the item's `summary_history`. Anyone may amend,
agents included. A ruling was made on the old text, so amending a ruled item clears
the ruling (it is kept in that history entry) and the item is pending again: bring
the corrected text to the person who ruled. A closed item is not reopened; register
a new one that references it.

A deferral lives in `projects/<name>/deferred.json` on that project's branch, with the
notes and the plan it came out of, so it is reviewed with the port that produced it.
`data/deferred.json` keeps only what is genuinely not project-scoped: a bug isolated
against a ROCm component with no port attached, and the record of work deferred by a
project that has since been removed.

You do not have to check anything out to rule on one. A ruling is a record rather than
a working file -- `pending` already gave you the entry, and nothing in `decide` opens a
plan or a note -- so a deferral whose folder is on a port branch is written straight
there and pushed, and `decide` prints which branch it landed on (`close` and `amend`
write the same way). Working the whole list
from wherever you happen to be is the intended use. The one refusal is a trunk-resident
project while you are on a port branch: `main` is protected, so that ruling has to
arrive by pull request like any other trunk change.

## 8. Lessons waiting to be promoted

    python3 utils/moatlib.py lessons

A port writes a lesson in its notes under `## Lesson for cuda-to-rocm: <title>` (or
`moat-porting`), because its branch may not edit a skill. Promote one once the port's
review has read it: on `main`, put it in the reference its reader would open, merged into
the existing text so the skill stays one organized document, written MOAT-free for
`cuda-to-rocm` (`check.py skills` enforces it), naming the source project. Then add
`Promoted to <file> in <sha>.` under the heading in the project's notes. A lesson the
review found wrong is not promoted; note why under the heading instead.

`ORPHANED` rows are older: skill or tooling edits made on a port branch before branches
were limited to their own folder, on a port that is now finished. Read each diff and land
what is still true when the branch merges to `main`.

## 9. Ports people asked for

    python3 utils/port_request.py list
    python3 utils/port_request.py check <owner/repo>

Anyone can ask for a port through the issue form, which files an issue here with the
`port-request` label; a port that finds it needs an unported dependency files the same
kind of issue (`port_request.py file`). The form can only apply a label the repository
has, so an issue titled `[port] <owner/repo>` without it is a request that `list`
cannot see: label it (`gh issue edit <n> --repo AMD-Ecosystem/moat --add-label
port-request`) and it joins the list.

For each open request, `check` says whether MOAT already knows the repository -- adopted,
dispositioned, or requested in another issue -- by name, by its old names and by
repository id. A repository MOAT does not know is screened by the intake role
(`.claude/agents/intake.md`), whose recommendation joins the intake queue (the
`intake-queue` skill); the fork or the decline stays a person's call there. A request for
a repository already adopted or dispositioned needs no screen: tell the person where it
stands, and draft any reply on the issue for their approval like every other
GitHub-visible post. A duplicate request names the issue it duplicates. Close a request
only once the person has decided it (adopted or declined), with a reply they approved.

## Stop and ask

- Any upstream-visible post: draft, show, wait.
- A maintainer raising a licensing or provenance question: stop. Do not improvise an
  answer about AMD's position.
- A PR that has sat without response for weeks: report it rather than nudging. Finding the
  right reviewer is a human's job, and a second ping from us rarely helps.
