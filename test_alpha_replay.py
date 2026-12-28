"""The Finder exception covers only metadata, never data, receipts or flags."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from alpha import accounts, replay, storage
from alpha.common import sha, write


class VerifyAgain(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.books = self.base / "increment_ledgers"
        self.data = self.books / "recent" / "standard" / "nav.parquet"
        write(self.data, b"original")
        write(self.books / "receipt.json", {"files": accounts._files(self.books)})
        storage.seal(self.base, {"rule": 2})
        self.meta = self.books / ".DS_Store"
        write(self.meta, b"desktop preference")

    def test_only_metadata_is_absent_and_data_reaches_the_ledger(self):
        source = sha(self.data)
        with replay.snapshot(self.base, {"rule": 2}) as copy:
            view = copy / "increment_ledgers"
            self.assertFalse((view / ".DS_Store").exists())
            self.assertEqual(
                accounts._files(view), {"recent/standard/nav.parquet": source}
            )
            self.assertNotEqual(copy, self.base)
            self.assertNotEqual(
                (copy / self.data.relative_to(self.base)).stat().st_ino,
                self.data.stat().st_ino,
            )
        self.assertFalse(copy.exists())
        self.assertEqual(self.meta.read_bytes(), b"desktop preference")
        self.assertEqual(sha(self.data), source)

    def test_close_spelling_never_skips_a_file(self):
        write(self.books / ".DS_Store-extra", b"extra")
        with (
            self.assertRaisesRegex(ValueError, "封存结果"),
            replay.snapshot(self.base, {"rule": 2}),
        ):
            self.fail("unexpected entry")

    def test_source_and_copy_edits_rejected(self):
        for edit_original in (False, True):
            with (
                self.subTest(edit_original=edit_original),
                self.assertRaisesRegex(ValueError, "封存结果"),
                replay.snapshot(self.base, {"rule": 2}) as tmp,
            ):
                write(
                    self.data
                    if edit_original
                    else tmp / self.data.relative_to(self.base),
                    b"new data",
                )

    def test_unsupported_input_fails_before_copy(self):
        with (
            self.assertRaisesRegex(ValueError, "依赖"),
            replay.snapshot(self.base, {"rule": 1}),
        ):
            self.fail("unexpected entry")
