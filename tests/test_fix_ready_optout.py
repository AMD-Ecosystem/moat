# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
import unittest
from unittest import mock

import moatlib

OPT = {"who": "Owner", "source": "https://example.invalid/issue/1"}
SHA_A, SHA_B = "a" * 40, "b" * 40


def record(kind, **kw):
    obj = {"head_sha": SHA_B, "published_sha": SHA_A,
           "fix": {"kind": kind, "branch": f"moat-{kind}-x", "base_sha": SHA_A}}
    obj.update(kw)
    return obj


class FixReadyOptOut(unittest.TestCase):
    def run_fix_ready(self, obj, opt=OPT):
        with mock.patch.object(moatlib, "project_record", return_value=(obj, "here")), \
             mock.patch.object(moatlib, "refresh_trunk_data", return_value=True), \
             mock.patch.object(moatlib, "upstream_full_name", return_value="o/r"), \
             mock.patch.object(moatlib, "optout_for", return_value=opt), \
             mock.patch.object(moatlib, "_gate_blockers", return_value=([], [])):
            return moatlib.fix_ready("p")

    def test_an_opt_out_blocks_a_fix_round(self):
        ready, blocking, _ = self.run_fix_ready(record("fix", pr_state="open"))
        self.assertFalse(ready)
        self.assertEqual("opted-out", blocking[0][0])

    def test_an_opt_out_does_not_block_a_sync_round_on_a_maintained_fork(self):
        ready, blocking, _ = self.run_fix_ready(
            record("sync", pr_state="closed", maintained={"by": "jeff"}))
        self.assertTrue(ready, blocking)

    def test_a_sync_round_still_needs_a_maintained_ruling(self):
        ready, blocking, _ = self.run_fix_ready(record("sync", pr_state="closed"))
        self.assertFalse(ready)
        self.assertEqual("not-maintained", blocking[0][0])


if __name__ == "__main__":
    unittest.main()
