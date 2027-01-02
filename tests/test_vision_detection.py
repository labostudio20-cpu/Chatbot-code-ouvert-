from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from brainhub.vision_detection import _box_iou, _nms, detect_objects, load_coco_dataset, object_detector_status


class VisionDetectionTests(unittest.TestCase):
    def test_missing_checkpoint_fails_closed_without_inventing_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "absent.pt"
            image = Image.new("RGB", (32, 24), "white")
            import io
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            status = object_detector_status(checkpoint)
            self.assertFalse(status["available"])
            self.assertFalse(status["pretrained_weights_required"])
            result = detect_objects(buffer.getvalue(), "test.png", checkpoint)
            self.assertEqual(result["status"], "not_trained")
            self.assertEqual(result["detections"], [])
            self.assertEqual(result["content_safety"]["status"], "not_classified")

    def test_coco_loader_validates_annotations_and_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "images").mkdir()
            Image.new("RGB", (64, 48), "red").save(root / "images" / "a.png")
            Image.new("RGB", (64, 48), "blue").save(root / "images" / "b.png")
            document = {
                "images": [{"id": 1, "file_name": "a.png"}, {"id": 2, "file_name": "b.png"}],
                "categories": [{"id": 3, "name": "objet"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 3, "bbox": [5, 6, 20, 18]},
                    {"id": 2, "image_id": 2, "category_id": 3, "bbox": [12, 8, 14, 20]},
                    {"id": 3, "image_id": 2, "category_id": 99, "bbox": [1, 1, 4, 4]},
                ],
            }
            annotation_path = root / "annotations.json"
            annotation_path.write_text(json.dumps(document), encoding="utf-8")
            dataset = load_coco_dataset(annotation_path, root / "images")
            self.assertEqual(dataset["annotation_count"], 2)
            self.assertEqual(dataset["invalid_annotations_skipped"], 1)
            self.assertEqual(dataset["categories"][0]["name"], "objet")

    def test_coco_loader_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = root / "images"
            images.mkdir()
            Image.new("RGB", (16, 16), "red").save(root / "outside.png")
            document = {
                "images": [{"id": 1, "file_name": "../outside.png"},
                           {"id": 2, "file_name": "../outside.png"}],
                "categories": [{"id": 1, "name": "objet"}], "annotations": [],
            }
            path = root / "annotations.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_coco_dataset(path, images)

    def test_iou_and_non_maximum_suppression(self):
        self.assertAlmostEqual(_box_iou([0, 0, 1, 1], [0, 0, 1, 1]), 1.0)
        self.assertEqual(_box_iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)
        rows = [
            {"class_id": 0, "confidence": 0.9, "bbox": [0, 0, 1, 1]},
            {"class_id": 0, "confidence": 0.8, "bbox": [0.02, 0.02, 0.98, 0.98]},
            {"class_id": 1, "confidence": 0.7, "bbox": [0, 0, 1, 1]},
        ]
        result = _nms(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["confidence"], 0.9)


if __name__ == "__main__":
    unittest.main()
