from __future__ import annotations
import base64
import io
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
from brainhub.vision import analyze_image, export_region_crops

class VisionRegionAnalysisTests(unittest.TestCase):
    def make_image(self):
        image=Image.new("RGB",(320,200),"white")
        draw=ImageDraw.Draw(image)
        draw.rectangle((24,30,110,150),fill="red")
        draw.ellipse((180,45,280,145),fill="blue")
        out=io.BytesIO(); image.save(out,format="PNG")
        return out.getvalue()

    def test_regions_include_crops_and_normalized_coordinates(self):
        result=analyze_image(self.make_image(),"shapes.png")
        self.assertEqual(result["status"],"analyzed")
        self.assertGreater(result["region_count"],0)
        self.assertTrue(result["dominant_colors"])
        self.assertTrue(any("preview_png_base64" in region for region in result["regions"]))
        for region in result["regions"]:
            x0,y0,x1,y1=region["bbox"]
            self.assertGreaterEqual(x0,0); self.assertGreaterEqual(y0,0)
            self.assertLessEqual(x1,1); self.assertLessEqual(y1,1)
            if "preview_png_base64" in region:
                data=base64.b64decode(region["preview_png_base64"],validate=True)
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertIsNone(region["label"])
        self.assertFalse(result["semantic_understanding"])
        self.assertEqual(result["content_safety"]["status"],"not_classified")

    def test_region_export_creates_separate_png_files(self):
        with tempfile.TemporaryDirectory() as folder:
            result=export_region_crops(self.make_image(),folder,"sample.png")
            self.assertEqual(result["status"],"regions_exported")
            self.assertGreater(result["exported_count"],0)
            for region in result["regions"]:
                self.assertTrue(Path(region["path"]).is_file())

    def test_corrupt_and_oversized_images_fail_closed(self):
        with self.assertRaises(ValueError): analyze_image(b"","empty.png")
        with self.assertRaises(ValueError): analyze_image(b"x"*(8*1024*1024+1),"large.png")
        with self.assertRaises(ValueError): analyze_image(b"not an image","broken.png")

    def test_no_location_metadata_is_returned(self):
        result=analyze_image(self.make_image(),"safe.png")
        self.assertNotIn("exif",result); self.assertNotIn("gps",result)

if __name__=="__main__":
    unittest.main()
