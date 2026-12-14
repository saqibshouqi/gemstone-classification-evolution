"""The viva dashboard builds from the committed results, works offline and carries no photos."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_dashboard  # noqa: E402

PHOTO = re.compile(r"data:image/(jpeg|png|webp)")
REMOTE = re.compile(r"""(?:\bsrc|\bhref)\s*=\s*["']https?:|url\(\s*["']?https?:|\bfetch\(""")


def _data(page: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))


class DashboardBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "dashboard.html"
            with contextlib.redirect_stdout(io.StringIO()):
                status = build_dashboard.main(["--out", str(target)])
            assert status == 0
            cls.page = target.read_text(encoding="utf-8")
        cls.committed = build_dashboard.SHARE_FILE.read_text(encoding="utf-8")

    def test_every_placeholder_is_filled(self):
        for marker in ("__DATA__", "__PHOTOS__", "__STYLES__", "__OVERVIEW__", "__SCRIPTS__"):
            self.assertNotIn(marker, self.page)

    def test_page_needs_no_network(self):
        self.assertIsNone(REMOTE.search(self.page))

    def test_shareable_copies_carry_no_dataset_photos(self):
        self.assertIsNone(PHOTO.search(self.page))
        self.assertIsNone(PHOTO.search(self.committed))

    def test_committed_copy_matches_the_current_results(self):
        self.assertEqual(
            _data(self.committed)["meta"]["fingerprint"],
            _data(self.page)["meta"]["fingerprint"],
            "results changed: run python scripts/build_dashboard.py",
        )


if __name__ == "__main__":
    unittest.main()
