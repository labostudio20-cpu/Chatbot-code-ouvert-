from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReceivedArchiveManifestTests(unittest.TestCase):
    def test_all_twenty_two_uploaded_zip_names_are_inventoried(self):
        data = json.loads((ROOT / "data" / "received_archives_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(data["total_zip_attachments"], 22)
        self.assertEqual(len(data["attachments"]), 22)

    def test_crc_and_sha_counts_match_the_verified_inventory(self):
        data = json.loads((ROOT / "data" / "received_archives_manifest.json").read_text(encoding="utf-8"))
        verified = [item for item in data["attachments"] if item["crc_valid"] is True]
        unknown = [item for item in data["attachments"] if item["sha256"] is None]
        self.assertEqual(len(verified), 18)
        self.assertEqual(len(unknown), 4)

    def test_qwen_archive_is_recorded_as_empty(self):
        data = json.loads((ROOT / "data" / "received_archives_manifest.json").read_text(encoding="utf-8"))
        qwen = next(item for item in data["attachments"] if item["name"] == "QwenDownloads.zip")
        self.assertEqual(qwen["entries"], 2)
        self.assertEqual(qwen["uncompressed_bytes"], 0)

    def test_rc_model_is_pinned_to_verified_public_commit(self):
        data = json.loads((ROOT / "data" / "received_archives_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            data["additional_public_source"]["repository"],
            "PMUSKET2/RC_Conversational_Model",
        )
        self.assertEqual(
            data["additional_public_source"]["commit"],
            "c1cb0b8cfeb82dbadb3005b3baf2042ae3e3b776",
        )


if __name__ == "__main__":
    unittest.main()
