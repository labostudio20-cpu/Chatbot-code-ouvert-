from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from brainhub.image_generation import stylegan2_backend as backend


class StyleGAN2BackendTests(unittest.TestCase):
    def test_train_starts_from_scratch_without_resume_or_remote_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset"
            dataset.mkdir()
            output = Path(directory) / "runs"
            with patch.object(backend, "_run_local") as run:
                backend.train_from_scratch(dataset, output, "scaling-up-xxl", 1, 100)
            script, args = run.call_args.args
            self.assertEqual(script, backend.TRAIN_SCRIPT)
            self.assertIn("--cfg=scaling-up-xxl", args)
            self.assertIn("--metrics=none", args)
            self.assertFalse(any(arg.startswith("--resume") for arg in args))
            self.assertTrue(any(arg.startswith("--data=") for arg in args))

    def test_invalid_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                backend.train_from_scratch(directory, directory, "auto", 1)

    def test_generation_rejects_missing_or_remote_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                backend.generate_from_local_checkpoint(
                    "https://example.invalid/external-weights.pkl", directory
                )

    def test_projection_requires_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target.png"
            target.write_bytes(b"not-a-real-image")
            with self.assertRaises(FileNotFoundError):
                backend.project_local_image("missing.pkl", target, directory)

    def test_vendored_python_sources_compile(self):
        vendor = backend.STYLEGAN_ROOT
        sources = sorted(vendor.rglob("*.py"))
        self.assertGreaterEqual(len(sources), 30)
        for source in sources:
            compile(source.read_text(encoding="utf-8-sig"), str(source), "exec")

    def test_vendor_disables_remote_downloads(self):
        source = (backend.STYLEGAN_ROOT / "dnnlib" / "util.py").read_text(encoding="utf-8")
        self.assertIn("Remote downloads are disabled in Chatbot Code Ouvert", source)


if __name__ == "__main__":
    unittest.main()
