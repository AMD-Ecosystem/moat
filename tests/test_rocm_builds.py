# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A delivered release line gains files for a new ROCm minor without a new release."""
import copy
import unittest
from unittest import mock

import moatlib  # utils/ is put on sys.path by tests/__init__.py
import upstream

SHA = "a" * 40
FILE = "pkg-1.0+rocm10.3-py3-none-any.whl"
HASH = "c" * 64


def released():
    return {"name": "pkg-1.0", "schema_version": moatlib.SCHEMA_VERSION,
            "delivery": {"mode": "fork-release"}, "fork_branch": "release/1.0.0.amd0",
            "head_sha": SHA, "release": {"tag": "v1.0.0+rocm.0", "sha": SHA}}


class RocmBuilds(unittest.TestCase):
    def setUp(self):
        self.obj = released()
        saved = []
        self.saved = saved
        patches = [
            mock.patch.object(moatlib, "project_record",
                              side_effect=lambda n: (copy.deepcopy(self.obj), "branch")),
            mock.patch.object(moatlib, "record_writable_here", return_value=(True, "")),
            mock.patch.object(moatlib, "save_record",
                              side_effect=lambda n, o, m: (saved.append(m),
                                                           setattr(self, "obj", o))),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def validate(self, platform, sha=SHA, rocm="10.3"):
        return moatlib.record_rocm_validation("pkg-1.0", platform, rocm, sha,
                                              "notes.md, ROCm 10.3 validation")

    def test_validation_must_be_of_the_released_commit(self):
        with self.assertRaisesRegex(ValueError, "fix round"):
            self.validate("linux-gfx942", sha="b" * 40)
        with self.assertRaisesRegex(ValueError, "minor release"):
            self.validate("linux-gfx942", rocm="10")

    def test_approval_needs_every_gate_under_that_rocm(self):
        self.validate("linux-gfx942")
        with self.assertRaisesRegex(ValueError, "wave32"):
            moatlib.approve_rocm_assets("pkg-1.0", "10.3", {FILE: HASH}, "jeff")
        self.validate("linux-gfx1100")
        self.validate("windows-gfx1151")
        # A pass under 10.2 does not stand for 10.3.
        self.assertEqual(moatlib.rocm_build_gaps(self.obj, "10.2"),
                         sorted(moatlib.REQUIRED_GATES))
        moatlib.approve_rocm_assets("pkg-1.0", "10.3", {FILE: HASH}, "jeff")
        self.assertEqual(moatlib.approved_rocm_assets(self.obj), {FILE: HASH})
        self.assertEqual(self.obj["release"]["tag"], "v1.0.0+rocm.0")

    def test_a_file_cannot_be_approved_with_two_hashes(self):
        for p in ("linux-gfx942", "linux-gfx1100", "windows-gfx1151"):
            self.validate(p)
        moatlib.approve_rocm_assets("pkg-1.0", "10.3", {FILE: HASH}, "jeff")
        with self.assertRaisesRegex(ValueError, "different sha256"):
            moatlib.approve_rocm_assets("pkg-1.0", "10.3", {FILE: "d" * 64}, "jeff")
        with self.assertRaisesRegex(ValueError, "required"):
            moatlib.approve_rocm_assets("pkg-1.0", "10.3", {FILE: HASH}, "")

    def test_release_assets_accepts_approved_rocm_files(self):
        self.obj["release"]["rocm_builds"] = {
            "10.3": {"assets": {FILE: HASH}, "approved_by": "jeff"}}
        body = "- `pkg-1.0+rocm10.2-py3-none-any.whl`, sha256 `" + "e" * 64 + "`"
        pr = {"title": "T", "body": body}
        self.obj["pr_approval"] = {"content_sha256": moatlib._content_digest(pr)}
        with mock.patch.object(moatlib, "release_line", return_value=True), \
                mock.patch.object(moatlib, "_approving_review",
                                  return_value={"login": "jeff"}):
            bad, approved = upstream.release_assets_blockers("pkg-1.0", self.obj, pr)
        self.assertEqual(bad, [])
        self.assertEqual(approved[FILE], HASH)
        self.assertEqual(len(approved), 2)


if __name__ == "__main__":
    unittest.main()
