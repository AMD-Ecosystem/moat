"""The disclosure line upstream.py puts on a posted fix-round reply."""
import unittest

import upstream  # utils/ is put on sys.path by tests/__init__.py


class ReplyNote(unittest.TestCase):
    def test_plain_reply_gets_the_note(self):
        self.assertEqual(upstream.with_reply_note("Merged main."),
                         upstream.REPLY_NOTE + "\n\nMerged main.")

    def test_note_is_not_added_twice(self):
        once = upstream.with_reply_note("Merged main.")
        self.assertEqual(upstream.with_reply_note(once), once)

    def test_preface_line_is_disclosure_enough(self):
        reply = upstream.PREFACE_LINE + "\n\n> Merged main."
        self.assertEqual(upstream.with_reply_note(reply), reply)


if __name__ == "__main__":
    unittest.main()
