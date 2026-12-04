# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""accept-squash records a person's ruling that upstream squash-merged our PR."""
import copy
import unittest
from unittest import mock

import moatlib  # utils/ is put on sys.path by tests/__init__.py

OURS, SQUASH, TREE = "a" * 40, "c" * 40, "e" * 40


def record(**kw):
    return dict({"name": "proj", "pr_url": "https://github.com/up/proj/pull/7",
                 "pr_number": 7, "pr_state": "merged", "head_sha": "d" * 40,
                 "published_sha": OURS, "fork_default_branch": "main",
                 "fork_url": "https://github.com/ours/proj"}, **kw)


class AcceptSquash(unittest.TestCase):
    def run_it(self, obj=None, state="MERGED", on_base="ahead", trees=(TREE, TREE),
               by="someone", **kw):
        obj = obj or record()
        saved, asked = [], []

        def gh(*a):
            asked.append(a)
            if a[0] == "pr":
                return {"state": state, "baseRefName": "main"}
            path = a[1]
            if "/compare/" in path:
                return {"status": on_base}
            if path.endswith(SQUASH):
                return {"sha": SQUASH, "commit": {"tree": {"sha": trees[0]}}}
            return {"sha": OURS, "commit": {"tree": {"sha": trees[1]}}}
        with mock.patch.object(moatlib, "project_record", lambda n: (obj, "branch")), \
                mock.patch.object(moatlib, "_gh_json", gh), \
                mock.patch.object(moatlib, "ensure_port_branch",
                                  lambda n: (False, "already")), \
                mock.patch.object(moatlib, "record_writable_here",
                                  lambda n: (True, "here")), \
                mock.patch.object(moatlib, "save_record",
                                  lambda n, ob, msg: saved.append(copy.deepcopy(ob))):
            out = moatlib.accept_squash("proj", SQUASH, by, **kw)
        return out, saved, asked

    def test_the_squash_commit_becomes_the_published_baseline(self):
        out, saved, asked = self.run_it(note="squash of #7")
        self.assertEqual(out["published_sha"], SQUASH)
        self.assertEqual(out["head_sha"], "d" * 40)
        acc = out["pr_squash_accepted"]
        self.assertEqual((acc["from"], acc["to"], acc["tree"], acc["by"], acc["note"]),
                         (OURS, SQUASH, TREE, "someone", "squash of #7"))
        self.assertEqual(len(saved), 1)
        self.assertTrue(any(f"repos/up/proj/compare/{SQUASH}...main" in a for a in asked))
        self.assertTrue(any(f"repos/ours/proj/commits/{OURS}" in a for a in asked))

    def refused(self, pattern, **kw):
        obj = kw.pop("obj", None) or record()
        with self.assertRaisesRegex(ValueError, pattern):
            self.run_it(obj=obj, **kw)
        self.assertEqual(obj["published_sha"], OURS)
        self.assertNotIn("pr_squash_accepted", obj)

    def test_refusals(self):
        self.refused("--by is required", by=None)
        self.refused("not merged", obj=record(pr_state="open"))
        self.refused("cannot confirm", state="CLOSED")
        self.refused("is not on", on_base="diverged")
        self.refused("differs from the published", trees=(TREE, "f" * 40))
        self.refused("cannot read both trees", trees=(None, TREE))

    def test_same_commit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "already the published tip"):
            self.run_it(obj=record(published_sha=SQUASH))


if __name__ == "__main__":
    unittest.main()
