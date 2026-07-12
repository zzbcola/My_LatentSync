import unittest
from pathlib import Path

from scripts.inference import build_inference_arg_parser
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline


class QualityDefaultsTests(unittest.TestCase):
    def test_quality_defaults_prefer_higher_steps_without_deepcache(self):
        parser = build_inference_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.inference_steps, 32)
        self.assertAlmostEqual(args.guidance_scale, 1.8)
        self.assertFalse(args.enable_deepcache)

    def test_ensure_output_dir_creates_parent_directory(self):
        output_path = Path("tmp_outputs/nested/result.mp4")
        if output_path.parent.exists():
            import shutil
            shutil.rmtree(output_path.parent.parent)
        created_path = LipsyncPipeline.ensure_output_dir(output_path.as_posix())
        self.assertEqual(created_path, output_path.as_posix())
        self.assertTrue(output_path.parent.exists())


if __name__ == "__main__":
    unittest.main()
