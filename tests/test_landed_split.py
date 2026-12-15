"""set-landed-split records a port that reached upstream as several merged PRs."""
import copy
import unittest
from unittest import mock

import gen_readme  # utils/ is put on sys.path by tests/__init__.py
import moatlib

UP = "https://github.com/up/proj"
HEAD = "a" * 40


def record(**kw):
    return dict({"name": "proj", "upstream_url": UP, "head_sha": HEAD,
                 "stage": "review-passed"}, **kw)


def pr(num, state="MERGED", when="2026-11-0{}T00:00:00Z"):
    return {"state": state, "mergedAt": when.format(num % 10) if state == "MERGED"
            else None, "url": f"{UP}/pull/{num}"}


class SetLandedSplit(unittest.TestCase):
    def run_it(self, obj, live, urls, by="someone"):
        saved = []
        with mock.patch.object(moatlib, "project_record", lambda n: (obj, "main")), \
                mock.patch.object(moatlib, "_gh_json", lambda *a: live.get(a[2])), \
                mock.patch.object(moatlib, "record_writable_here",
                                  lambda n: (True, "here")), \
                mock.patch.object(moatlib, "save_record",
                                  lambda n, ob, msg: saved.append(copy.deepcopy(ob))):
            out = moatlib.set_landed_split("proj", urls, by)
        return out, saved

    def test_records_every_pr_and_the_latest_as_pr_url(self):
        live = {"3": pr(3), "5": pr(5), "4": pr(4)}
        out, saved = self.run_it(record(), live, [f"{UP}/pull/{n}" for n in (3, 5, 4)])
        self.assertEqual([p["number"] for p in out["pr_split"]["prs"]], [3, 4, 5])
        self.assertEqual((out["pr_url"], out["pr_number"], out["pr_state"]),
                         (f"{UP}/pull/5", 5, "merged"))
        self.assertEqual(out["published_sha"], HEAD)
        self.assertEqual(len(saved), 1)
        self.assertIn("+ 2 more split PRs", gen_readme.outcome_cell(out))

    def test_unmerged_pr_refused(self):
        live = {"3": pr(3), "4": pr(4, state="OPEN")}
        with self.assertRaisesRegex(ValueError, "not merged"):
            self.run_it(record(), live, [f"{UP}/pull/3", f"{UP}/pull/4"])

    def test_other_repository_refused(self):
        with self.assertRaisesRegex(ValueError, "not in up/proj"):
            self.run_it(record(), {}, [f"{UP}/pull/3",
                                       "https://github.com/else/proj/pull/4"])

    def test_existing_pr_refused(self):
        with self.assertRaisesRegex(ValueError, "already recorded"):
            self.run_it(record(pr_url=f"{UP}/pull/9"), {},
                        [f"{UP}/pull/3", f"{UP}/pull/4"])

    def test_needs_two_and_by(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.run_it(record(), {}, [f"{UP}/pull/3"])
        with self.assertRaisesRegex(ValueError, "--by"):
            self.run_it(record(), {}, [f"{UP}/pull/3", f"{UP}/pull/4"], by="")


if __name__ == "__main__":
    unittest.main()
