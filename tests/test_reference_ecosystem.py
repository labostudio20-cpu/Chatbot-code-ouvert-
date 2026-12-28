from __future__ import annotations
import unittest
from brainhub.reference_ecosystem import reference_ecosystem_status

class ReferenceEcosystemTests(unittest.TestCase):
    def test_original_archive_inventory_is_complete_and_weights_are_not_claimed(self):
        status=reference_ecosystem_status()
        self.assertEqual(status["source_project_count"],11)
        self.assertEqual(status["original_archive_file_count"],6306)
        self.assertFalse(status["pretrained_weights_included"])
        self.assertFalse(status["no_checkpoint_download"] is False)
        self.assertEqual(status["empty_entries"][0]["name"],"QwenDownloads.zip")
        self.assertFalse(status["empty_entries"][0]["non_empty_files"])

if __name__=="__main__":
    unittest.main()
