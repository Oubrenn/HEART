from __future__ import annotations

import unittest
from unittest.mock import patch

import models._tslib as tslib
from models._tslib import (
    _TSLIB_SOURCE_FILE_COUNT,
    _TSLIB_SOURCE_SHA256,
    _tslib_source_digest,
    load_tslib_model,
    verify_tslib_integrity,
)


class TSLibIntegrityTests(unittest.TestCase):
    def test_pinned_source_tree_matches_audited_digest(self) -> None:
        digest, file_count = _tslib_source_digest()
        self.assertEqual(file_count, _TSLIB_SOURCE_FILE_COUNT)
        self.assertEqual(digest, _TSLIB_SOURCE_SHA256)
        verify_tslib_integrity()

    def test_model_name_cannot_escape_pinned_allowlist(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported"):
            load_tslib_model("../../untrusted")

    def test_integrity_mismatch_fails_closed(self) -> None:
        verified = tslib._VERIFIED_DIGEST
        try:
            tslib._VERIFIED_DIGEST = None
            with patch(
                "models._tslib._tslib_source_digest",
                return_value=("0" * 64, _TSLIB_SOURCE_FILE_COUNT),
            ):
                with self.assertRaisesRegex(RuntimeError, "integrity check failed"):
                    verify_tslib_integrity()
        finally:
            tslib._VERIFIED_DIGEST = verified


if __name__ == "__main__":
    unittest.main()
