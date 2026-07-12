# Small-Face Lipsync Adaptation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve inference behavior for small-face videos by suppressing silent-segment mouth motion, increasing mouth-region emphasis for small faces, and switching inference defaults toward visual quality.

**Architecture:** Keep the existing inference pipeline intact while adding three focused layers of adaptation: audio-side silence gating, face/ROI-side small-face-aware crop and dynamic mask generation, and inference-side quality-first defaults with less aggressive blending. The implementation stays inside current utility and pipeline boundaries so training code and checkpoint loading remain compatible.

**Tech Stack:** Python, PyTorch, Diffusers, InsightFace, OpenCV, Kornia, unittest

---

## File map

- Modify: `latentsync/whisper/audio2feature.py` — add audio-window energy analysis and zero-padding behavior for out-of-range chunks.
- Modify: `latentsync/pipelines/lipsync_pipeline.py` — thread silence metadata into inference and zero audio conditioning on silent windows.
- Modify: `latentsync/utils/face_detector.py` — improve tiny-face detection sensitivity and return metadata needed for adaptive crop policy.
- Modify: `latentsync/utils/image_processor.py` — add small-face-aware crop expansion and dynamic landmark-based mouth mask generation.
- Modify: `latentsync/utils/affine_transform.py` — reduce over-soft blending for the pasted face region and keep center alpha strong.
- Modify: `scripts/inference.py` — expose and set quality-first defaults plus new silence/crop controls.
- Modify: `inference.sh` — align shell defaults with quality-first inference.
- Create: `tests/test_audio_feature_adaptation.py` — regression tests for silence gating helpers and out-of-range chunk padding.
- Create: `tests/test_small_face_masking.py` — regression tests for dynamic small-face mask generation and crop policy.

### Task 1: Add regression tests for silence-aware audio conditioning

**Files:**
- Create: `tests/test_audio_feature_adaptation.py`
- Modify: `latentsync/whisper/audio2feature.py`
- Modify: `latentsync/pipelines/lipsync_pipeline.py`

- [ ] **Step 1: Write the failing test**

```python
import unittest
import torch

from latentsync.whisper.audio2feature import Audio2Feature


class AudioFeatureAdaptationTests(unittest.TestCase):
    def test_out_of_range_chunk_uses_zero_padding(self):
        helper = Audio2Feature.__new__(Audio2Feature)
        helper.embedding_dim = 4
        helper.audio_feat_length = [2, 2]

        feature_array = torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4)

        chunk, flags = helper.get_sliced_feature(feature_array, vid_idx=10, fps=25, pad_mode="zero")

        self.assertEqual(chunk.shape, (10, 4))
        self.assertTrue(flags[-1])
        self.assertTrue(torch.allclose(chunk[-1], torch.zeros(4)))

    def test_silence_mask_marks_low_energy_windows(self):
        helper = Audio2Feature.__new__(Audio2Feature)
        helper.audio_feat_length = [2, 2]
        audio = torch.cat([torch.zeros(3200), torch.ones(3200) * 0.02])

        mask = helper.compute_silence_mask(audio, num_frames=10, fps=25, threshold_db=-42.0)

        self.assertTrue(mask[0].item())
        self.assertFalse(mask[-1].item())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_audio_feature_adaptation -v`
Expected: FAIL with missing `pad_mode` / `compute_silence_mask` support.

- [ ] **Step 3: Write minimal implementation**

```python
# latentsync/whisper/audio2feature.py

def _zero_feature(self):
    return torch.zeros((2, self.embedding_dim), dtype=torch.float32)


def get_sliced_feature(self, feature_array, vid_idx, fps=25, pad_mode="edge"):
    ...
    if idx < 0 or idx >= length:
        if pad_mode == "zero":
            x = self._zero_feature()
            is_padding = True
        else:
            x = feature_array[min(max(idx, 0), length - 1)]
            is_padding = True
    ...
    return selected_feature, padding_flags


def compute_silence_mask(self, audio_samples, num_frames, fps, threshold_db=-42.0):
    ...
    return silence_mask
```

- [ ] **Step 4: Run test to verify it passes**

Run: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_audio_feature_adaptation -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_audio_feature_adaptation.py latentsync/whisper/audio2feature.py latentsync/pipelines/lipsync_pipeline.py
git commit -m "feat: suppress silent audio mouth driving"
```

### Task 2: Add regression tests for small-face crop and dynamic masking

**Files:**
- Create: `tests/test_small_face_masking.py`
- Modify: `latentsync/utils/face_detector.py`
- Modify: `latentsync/utils/image_processor.py`

- [ ] **Step 1: Write the failing test**

```python
import unittest
import numpy as np
import torch

from latentsync.utils.face_detector import expand_bbox_for_small_face
from latentsync.utils.image_processor import build_dynamic_mask_from_landmarks


class SmallFaceMaskingTests(unittest.TestCase):
    def test_small_face_bbox_expands_downward_more_aggressively(self):
        bbox = expand_bbox_for_small_face((100, 120, 180, 220), frame_size=(720, 1280), face_scale=0.01)
        self.assertLess(bbox[0], 100)
        self.assertGreater(bbox[3], 220)

    def test_dynamic_mask_focuses_on_mouth_center(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[52:72, 0] = np.linspace(180, 332, 20)
        landmarks[52:72, 1] = 300
        mask = build_dynamic_mask_from_landmarks(landmarks, resolution=512)
        self.assertEqual(mask.shape, (3, 512, 512))
        self.assertLess(mask[:, 300, 256].mean().item(), mask[:, 120, 256].mean().item())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_small_face_masking -v`
Expected: FAIL with missing helper functions.

- [ ] **Step 3: Write minimal implementation**

```python
# latentsync/utils/face_detector.py

def expand_bbox_for_small_face(bbox, frame_size, face_scale, base_expand=0.08, small_face_threshold=0.04):
    ...
    return x1, y1, x2, y2

# latentsync/utils/image_processor.py

def build_dynamic_mask_from_landmarks(landmarks, resolution, feather=0.16):
    ...
    return mask_tensor
```

- [ ] **Step 4: Run test to verify it passes**

Run: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_small_face_masking -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_small_face_masking.py latentsync/utils/face_detector.py latentsync/utils/image_processor.py
git commit -m "feat: adapt face crop and mask for small faces"
```

### Task 3: Implement quality-first inference defaults and blending refinement

**Files:**
- Modify: `latentsync/utils/affine_transform.py`
- Modify: `scripts/inference.py`
- Modify: `inference.sh`
- Test: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_audio_feature_adaptation tests.test_small_face_masking -v`

- [ ] **Step 1: Write the failing test**

```python
import unittest
from argparse import Namespace

from scripts.inference import build_inference_arg_parser


class QualityDefaultsTests(unittest.TestCase):
    def test_quality_defaults_prefer_higher_steps_without_deepcache(self):
        parser = build_inference_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.inference_steps, 32)
        self.assertAlmostEqual(args.guidance_scale, 1.8)
        self.assertFalse(args.enable_deepcache)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_audio_feature_adaptation tests.test_small_face_masking -v`
Expected: FAIL because parser helper/defaults do not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
# scripts/inference.py

def build_inference_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference_steps", type=int, default=32)
    parser.add_argument("--guidance_scale", type=float, default=1.8)
    parser.add_argument("--enable_deepcache", action="store_true")
    ...
    return parser
```

```python
# latentsync/utils/affine_transform.py
self.mask_blur_scale = 0.75
self.mask_erosion_scale = 0.75
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX python -m unittest tests.test_audio_feature_adaptation tests.test_small_face_masking -v`
Expected: PASS

- [ ] **Step 5: Run inference smoke test on GPU 2**

Run:
`source ~/.bashrc >/dev/null 2>&1 && conda run -n soulX bash -lc 'CUDA_VISIBLE_DEVICES=2 python -m scripts.inference --unet_config_path configs/unet/stage2_512.yaml --inference_ckpt_path checkpoints/latentsync_unet.pt --video_path assets/demo1_video.mp4 --audio_path assets/demo1_audio.wav --video_out_path output/small_face_adapt_smoke.mp4 --temp_dir temp_smoke'`
Expected: command exits 0 and writes `output/small_face_adapt_smoke.mp4`

- [ ] **Step 6: Commit**

```bash
git add latentsync/utils/affine_transform.py scripts/inference.py inference.sh
git commit -m "feat: favor quality-first inference defaults"
```

## Self-review

- Spec coverage: Task 1 covers silent-mouth suppression and EOF chunk handling. Task 2 covers small-face crop/mask adaptation. Task 3 covers blur/detail improvements and end-to-end verification.
- Placeholder scan: No TODO/TBD placeholders remain in tasks.
- Type consistency: helper names and file paths are consistent across the tasks above.
