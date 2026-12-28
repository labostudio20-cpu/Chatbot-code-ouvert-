from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from brainhub.vision_training import classifier_status, train_region_classifier

class VisionTrainingTests(unittest.TestCase):
    def test_classifier_is_explicitly_not_trained_by_default(self):
        status = classifier_status(Path(tempfile.gettempdir()) / "no-such-vision-checkpoint.pt")
        self.assertFalse(status["available"])
        self.assertTrue(status["training_required"])
        self.assertFalse(status["pretrained_weights_required"])

    def test_dataset_validation_requires_two_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "one").mkdir()
            for index in range(3):
                Image.new("RGB", (32, 32), (255, 0, 0)).save(root / "one" / f"{index}.png")
            try:
                train_region_classifier(root)
            except RuntimeError as exc:
                self.assertIn("PyTorch", str(exc))
            except ValueError as exc:
                self.assertIn("deux", str(exc))
            else:
                self.fail("Un dataset à une seule classe doit être refusé.")

if __name__ == "__main__":
    unittest.main()
