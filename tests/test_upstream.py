# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""upstream.py: the publish race and the approved merge."""
import contextlib
import io
import json
import sys
import unittest
from unittest import mock

import gh_guard  # utils/ is put on sys.path by tests/__init__.py
import moatlib
import upstream

A, B = "a" * 40, "b" * 40
UP = "https://github.com/up/proj/pull/7"
REVIEW = "https://github.com/AMD-Ecosystem/proj/pull/3"


class Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def record():
    return {"name": "proj", "upstream_url": "https://github.com/up/proj",
            "fork_url": "https://github.com/AMD-Ecosystem/proj",
            "fork_default_branch": "main", "head_sha": A}


class PublishRace(unittest.TestCase):
    """The branch is read from the fork right before the create, and the new pull
    request's head is read back after it."""

    def open(self, tip=A, shown=A, ls_rc=0):
        calls, opened = [], []

        def run(argv, **kw):
            calls.append(argv)
            if argv[:2] == ["git", "ls-remote"]:
                return Result(ls_rc, f"{tip}\trefs/heads/moat-port\n" if tip else "")
            if argv[1:3] == ["pr", "create"]:
                return Result(0, UP + "\n")
            if argv[1:3] == ["pr", "view"]:
                return (Result(0, json.dumps({"headRefOid": shown})) if shown
                        else Result(1, "", "timeout"))
            if argv[1:3] == ["pr", "close"]:
                return Result(0)
            raise AssertionError(f"unexpected command {argv}")

        def set_pr_open(name, url, num, published_sha=None):
            opened.append((url, str(num), published_sha))

        row = {"url": REVIEW, "title": "t", "body": "b", "pr": {"headRefOid": A}}
        with mock.patch.object(upstream, "_run", run), \
                mock.patch.object(moatlib, "project_record",
                                  lambda n: (record(), "branch")), \
                mock.patch.object(moatlib, "set_pr_open", set_pr_open), \
                mock.patch.object(upstream, "_land_local_record", lambda *a: None), \
                mock.patch.object(gh_guard, "real_gh", lambda: "real-gh"):
            url, err = upstream.open_upstream("proj", row, approved=A)
        verbs = [" ".join(c[1:3]) for c in calls if c[0] in ("real-gh", "gh")]
        return url, err, verbs, opened

    def test_branch_moved_before_the_create_opens_nothing(self):
        url, err, verbs, opened = self.open(tip=B)
        self.assertIsNone(url)
        self.assertIn("nothing was opened", err)
        self.assertEqual((verbs, opened), ([], []))

    def test_unreadable_branch_opens_nothing(self):
        for kw in ({"ls_rc": 128}, {"tip": ""}):
            url, err, verbs, opened = self.open(**kw)
            self.assertIsNone(url)
            self.assertEqual((verbs, opened), ([], []))

    def test_approved_commit_is_opened_recorded_and_review_closed(self):
        url, err, verbs, opened = self.open()
        self.assertEqual((url, err), (UP, None))
        self.assertEqual(verbs, ["pr create", "pr view", "pr close"])
        self.assertEqual(opened, [(UP, "7", None)])

    def test_head_that_moved_during_the_create_is_not_recorded_as_approved(self):
        url, err, verbs, opened = self.open(shown=B)
        self.assertEqual(url, UP)
        self.assertIn("UNAPPROVED", err)
        self.assertIn("A person must", err)
        # Recorded open (the branch freezes) with the commit it really shows, and
        # neither the review PR nor the upstream PR is closed by the tool.
        self.assertEqual(opened, [(UP, "7", B)])
        self.assertNotIn("pr close", verbs)

    def test_unreadable_new_head_is_reported_and_review_left_open(self):
        url, err, verbs, opened = self.open(shown=None)
        self.assertEqual(url, UP)
        self.assertIn("could not be read back", err)
        self.assertNotIn("pr close", verbs)

    def test_set_pr_open_records_the_head_it_was_given(self):
        saved = []
        obj = record()
        with mock.patch.object(moatlib, "load_status", lambda n: obj), \
                mock.patch.object(moatlib, "save_record",
                                  lambda n, o, m: saved.append(m)):
            moatlib.set_pr_open("proj", UP, 7, published_sha=B)
            self.assertEqual(obj["published_sha"], B)
            self.assertIn("NOT", saved[-1])
            obj2 = record()
            with mock.patch.object(moatlib, "load_status", lambda n: obj2):
                moatlib.set_pr_open("proj", UP, 7)
            self.assertEqual(obj2["published_sha"], A)
            self.assertNotIn("NOT", saved[-1])


class Instructions(unittest.TestCase):
    def test_the_posted_instructions_name_the_commit(self):
        text = upstream.approval_instructions(A, "this port", REVIEW)
        self.assertIn(f"{moatlib.APPROVE_COMMAND} {A[:12]}", text)
        # The quoted form is itself a valid, sha-bound approval when pasted, and is
        # inert where it stands because it sits inside a fence.
        self.assertEqual(list(moatlib._moat_command_lines(text)), [])
        line = f"{moatlib.APPROVE_COMMAND} {A[:12]}"
        self.assertEqual(moatlib._moat_command(line), (moatlib.APPROVE_COMMAND, A[:12]))

    def test_unknown_head_prints_a_placeholder(self):
        self.assertIn("<the head commit's sha>",
                      upstream.approval_instructions(None, "this port"))


class Arguments(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["upstream.py", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return upstream.main(), out.getvalue(), err.getvalue()

    def test_merge_fix_apply_needs_a_name(self):
        called = []
        with mock.patch.object(upstream, "report_merge_fix",
                               lambda **kw: called.append(kw) or 0):
            rc, _out, err = self.run_main("--merge-fix", "--apply")
            self.assertEqual((rc, called), (2, []))
            self.assertIn("--name", err)
            self.assertEqual(self.run_main("--merge-fix", "--apply",
                                           "--name", "proj")[0], 0)
            self.assertEqual(self.run_main("--merge-fix")[0], 0)
        self.assertEqual(called, [{"apply": True, "only": "proj"},
                                  {"apply": False, "only": None}])

    def test_finish_release_apply_needs_a_name(self):
        called = []
        with mock.patch.object(upstream, "report_finish_release",
                               lambda **kw: called.append(kw) or 0):
            rc, _out, err = self.run_main("--finish-release", "--apply")
            self.assertEqual((rc, called), (2, []))
            self.assertIn("--name", err)
            self.assertEqual(self.run_main("--finish-release", "--apply",
                                           "--name", "warp-1.14")[0], 0)
            self.assertEqual(self.run_main("--finish-release")[0], 0)
        self.assertEqual(called, [{"apply": True, "only": "warp-1.14"},
                                  {"apply": False, "only": None}])


class NewerPatchTags(unittest.TestCase):
    """A release line following a fixed upstream tag notices patch releases in
    the same series, and only those."""

    TAGS = "".join(f"{'0' * 40}\trefs/tags/{t}\n" for t in (
        "v0.18.0", "v0.19.0", "v0.19.1", "v0.19.10", "v0.20.0", "0.19.2", "v0.19.1-rc1"))

    def run_tags(self, tag):
        res = mock.Mock(returncode=0, stdout=self.TAGS)
        with mock.patch.object(upstream, "_run", return_value=res):
            return upstream.newer_patch_tags({"upstream_tag": tag,
                                              "upstream_url": "https://x.invalid/r"})

    def test_same_series_newer_only_highest_first(self):
        self.assertEqual(self.run_tags("v0.19.0"), ["v0.19.10", "v0.19.1"])
        self.assertEqual(self.run_tags("v0.19.10"), [])

    def test_a_branch_line_has_none(self):
        self.assertEqual(upstream.newer_patch_tags({"fork_default_branch": "x"}), [])


if __name__ == "__main__":
    unittest.main()


class ReleaseAssets(unittest.TestCase):
    """--release-assets attaches only files the approved review PR names by sha256."""
    WHL = "pkg-1.0-py3-none-any.whl"
    SHA = "c" * 64

    def body(self, sha=None):
        return (f"Sign-off.\n\n- `{self.WHL}`, sha256 `{sha or self.SHA}`, built in a "
                f"container.\n- `other.txt`, sha256 `{'d' * 64}`\n")

    def pr(self, body=None):
        return {"title": "T", "body": body if body is not None else self.body(),
                "state": "CLOSED", "url": REVIEW}

    def rec(self, pr):
        d = record()
        d.update({"delivery": {"mode": "fork-release"}, "fork_branch": "r/1.0.amd0",
                  "release": {"tag": "v1.0-amd0", "review_pr": REVIEW},
                  "pr_approval": {"content_sha256": moatlib._content_digest(pr)}})
        return d

    def test_parses_only_lines_with_one_asset_and_one_sha(self):
        self.assertEqual(upstream.approved_assets(self.body()), {self.WHL: self.SHA})
        self.assertEqual(upstream.approved_assets(
            f"`a.whl` `b.whl` {self.SHA}\n`c.whl` no hash"), {})

    def test_parses_xz_archives(self):
        self.assertEqual(upstream.approved_assets(
            f"- `sdk-1.0-linux-x86_64.tar.xz`, sha256 `{self.SHA}`, built in a container."),
            {"sdk-1.0-linux-x86_64.tar.xz": self.SHA})

    def blockers(self, d, pr):
        with mock.patch.object(moatlib, "release_line", return_value=True), \
                mock.patch.object(moatlib, "_approving_review",
                                  return_value={"login": "x"}):
            return upstream.release_assets_blockers("proj", d, pr)

    def test_an_edited_body_is_not_the_approved_content(self):
        pr = self.pr()
        d = self.rec(pr)
        self.assertEqual(self.blockers(d, pr), ([], {self.WHL: self.SHA}))
        edited = self.pr(self.body(sha="e" * 64))
        bad, _ = self.blockers(d, edited)
        self.assertTrue(any("no longer matches" in b for b in bad))

    def test_no_release_recorded_refuses(self):
        pr = self.pr()
        d = self.rec(pr)
        del d["release"]
        bad, _ = self.blockers(d, pr)
        self.assertTrue(any("--finish-release" in b for b in bad))

    def test_a_local_file_must_hash_to_the_approved_sha(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, self.WHL)
            with open(p, "wb") as f:
                f.write(b"wheel")
            good = upstream._file_sha256(p)
            self.assertIsNone(upstream._check_asset(p, {self.WHL: good}, None, None)[1])
            self.assertIn("approved", upstream._check_asset(
                p, {self.WHL: self.SHA}, None, None)[1])
            self.assertIn("not named", upstream._check_asset(
                p, {"other.whl": good}, None, None)[1])

    def test_remote_upload_runs_in_the_container_and_reads_the_digest_back(self):
        pr = self.pr()
        d = self.rec(pr)
        views = iter([{"isDraft": True, "assets": []},
                      {"isDraft": True, "assets": [{"name": self.WHL,
                                                    "digest": "sha256:" + self.SHA}]},
                      {"isDraft": True, "assets": [{"name": self.WHL,
                                                    "digest": "sha256:" + self.SHA}]}])
        calls = []

        def run(argv, **kw):
            calls.append(argv)
            if "sha256sum" in argv[-1]:
                return Result(0, f"{self.SHA}  /x/{self.WHL}\n")
            return Result(0, "")
        out = io.StringIO()
        with mock.patch.object(moatlib, "project_record", return_value=(d, "branch")), \
                mock.patch.object(moatlib, "fetch_review_pr", return_value=pr), \
                mock.patch.object(upstream, "release_assets_blockers",
                                  return_value=([], {self.WHL: self.SHA})), \
                mock.patch.object(gh_guard, "real_gh", return_value="gh"), \
                mock.patch.object(upstream, "_release_view",
                                  side_effect=lambda *a: (next(views), None)), \
                mock.patch.object(upstream, "_run", side_effect=run), \
                contextlib.redirect_stdout(out):
            rc = upstream.report_release_assets(
                "proj", ["remote:/x/" + self.WHL], apply=True, via="host",
                container="c1")
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("UPLOADED", out.getvalue())
        up = [c for c in calls if "release upload" in c[-1]]
        self.assertEqual(len(up), 1)
        self.assertEqual(up[0][:4], ["ssh", "-o", "BatchMode=yes", "host"])
        self.assertTrue(up[0][-1].startswith("docker exec c1 sh -c"))

    def test_a_different_file_already_attached_is_refused(self):
        import os, tempfile
        pr = self.pr()
        d = self.rec(pr)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, self.WHL)
            with open(p, "wb") as f:
                f.write(b"wheel")
            sha = upstream._file_sha256(p)
            out = io.StringIO()
            with mock.patch.object(moatlib, "project_record",
                                   return_value=(d, "branch")), \
                    mock.patch.object(moatlib, "fetch_review_pr", return_value=pr), \
                    mock.patch.object(upstream, "release_assets_blockers",
                                      return_value=([], {self.WHL: sha})), \
                    mock.patch.object(gh_guard, "real_gh", return_value="gh"), \
                    mock.patch.object(upstream, "_release_view", return_value=(
                        {"assets": [{"name": self.WHL, "digest": "sha256:" + "f" * 64}]},
                        None)), \
                    mock.patch.object(upstream, "_upload") as upload, \
                    contextlib.redirect_stdout(out):
                rc = upstream.report_release_assets("proj", [p], apply=True)
            self.assertEqual(rc, 1)
            upload.assert_not_called()
            self.assertIn("different file", out.getvalue())


class DirectRecordSync(unittest.TestCase):
    """--apply --direct is the maintainer's override: only DIRECT_RECORD_SYNC
    accounts, never in a fleet job."""

    def refusal(self, login, fleet=False):
        import identity
        env = {k: v for k, v in __import__("os").environ.items() if k != "FLEET_JOB"}
        if fleet:
            env["FLEET_JOB"] = "j"
        who = {"login": login} if login else None
        with mock.patch.dict("os.environ", env, clear=True),                 mock.patch.object(identity, "recorded_as", return_value=who):
            return upstream.direct_refusal()

    def test_listed_account_allowed(self):
        self.assertIsNone(self.refusal(upstream.DIRECT_RECORD_SYNC[0]))

    def test_other_account_refused(self):
        self.assertIn("reserved", self.refusal("someone-else"))

    def test_no_account_refused(self):
        self.assertIn("authenticated", self.refusal(None))

    def test_fleet_job_refused(self):
        self.assertIn("fleet job", self.refusal(upstream.DIRECT_RECORD_SYNC[0], fleet=True))
