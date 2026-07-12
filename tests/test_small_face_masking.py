import unittest

import numpy as np
import torch

from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from latentsync.utils.affine_transform import AlignRestore
from latentsync.utils.face_detector import expand_bbox_for_small_face, is_face_bbox_usable
from latentsync.utils.image_processor import build_dynamic_mask_from_landmarks, build_restore_blend_mask_from_landmarks


class _RecordingRestorer:
    def __init__(self):
        self.face_size = (420, 560)
        self.received_face_shape = None

    def restore_img(self, input_img, face, affine_matrix, blend_mask=None):
        self.received_face_shape = tuple(face.shape)
        return np.zeros_like(input_img)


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

    def test_dynamic_mask_preserves_side_profile_lateral_background(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[52:72, 0] = np.linspace(170, 210, 20)
        landmarks[52:72, 1] = np.linspace(250, 270, 20)
        mask = build_dynamic_mask_from_landmarks(landmarks, resolution=512)
        self.assertLess(mask[:, 260, 190].mean().item(), 0.2)
        self.assertGreater(mask[:, 260, 100].mean().item(), 0.85)

    def test_restore_blend_mask_preserves_side_profile_lower_jaw_background(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[[43, 48, 49, 51, 50]] = [185, 91]
        landmarks[101:106] = [361, 68]
        landmarks[[74, 77, 83, 86]] = [239, 252]
        landmarks[52:72, 0] = np.linspace(245, 367, 20)
        landmarks[52:72, 1] = np.linspace(330, 385, 20)
        mask = build_restore_blend_mask_from_landmarks(landmarks, resolution=512)
        self.assertGreater(mask[:, 356, 292].mean().item(), 0.6)
        self.assertLess(mask[:, 356, 292].mean().item(), 0.85)
        self.assertLess(mask[:, 385, 292].mean().item(), 0.15)
        self.assertLess(mask[:, 365, 245].mean().item(), 0.25)
        self.assertLess(mask[:, 356, 210].mean().item(), 0.1)

    def test_restore_blend_mask_keeps_frontal_opacity_higher_than_side_profile(self):
        frontal_landmarks = np.zeros((106, 2), dtype=np.float32)
        frontal_landmarks[[43, 48, 49, 51, 50]] = [134, 87]
        frontal_landmarks[101:106] = [375, 87]
        frontal_landmarks[[74, 77, 83, 86]] = [256, 233]
        frontal_landmarks[52:72, 0] = np.linspace(178, 341, 20)
        frontal_landmarks[52:72, 1] = np.linspace(307, 372, 20)

        profile_landmarks = np.zeros((106, 2), dtype=np.float32)
        profile_landmarks[[43, 48, 49, 51, 50]] = [185, 91]
        profile_landmarks[101:106] = [361, 68]
        profile_landmarks[[74, 77, 83, 86]] = [239, 252]
        profile_landmarks[52:72, 0] = np.linspace(245, 367, 20)
        profile_landmarks[52:72, 1] = np.linspace(330, 385, 20)

        frontal_mask = build_restore_blend_mask_from_landmarks(frontal_landmarks, resolution=512)
        profile_mask = build_restore_blend_mask_from_landmarks(profile_landmarks, resolution=512)

        self.assertGreater(frontal_mask.max().item(), 0.9)
        self.assertLess(profile_mask.max().item(), 0.85)

    def test_restore_blend_mask_does_not_treat_frontal_open_mouth_as_profile(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[[43, 48, 49, 51, 50]] = [134, 87]
        landmarks[101:106] = [375, 87]
        landmarks[[74, 77, 83, 86]] = [256, 233]
        landmarks[52:72, 0] = np.linspace(178, 341, 20)
        landmarks[52:72, 1] = np.linspace(307, 372, 20)
        mask = build_restore_blend_mask_from_landmarks(landmarks, resolution=512)
        self.assertGreater(mask[:, 340, 259].mean().item(), 0.8)
        self.assertGreater(mask[:, 372, 259].mean().item(), 0.35)

    def test_dynamic_mask_keeps_frontal_mouth_context_for_generation(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[52:72, 0] = np.linspace(180, 332, 20)
        landmarks[52:72, 1] = np.linspace(285, 330, 20)
        mask = build_dynamic_mask_from_landmarks(landmarks, resolution=512)
        self.assertLess(mask[:, 330, 256].mean().item(), 0.25)

    def test_restore_blend_mask_is_tighter_than_generation_mask_on_side_profile(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[[43, 48, 49, 51, 50]] = [185, 91]
        landmarks[101:106] = [361, 68]
        landmarks[[74, 77, 83, 86]] = [239, 252]
        landmarks[52:72, 0] = np.linspace(245, 367, 20)
        landmarks[52:72, 1] = np.linspace(330, 385, 20)
        generation_mask = build_dynamic_mask_from_landmarks(landmarks, resolution=512)
        restore_mask = build_restore_blend_mask_from_landmarks(landmarks, resolution=512)
        self.assertLess(generation_mask[:, 385, 292].mean().item(), 0.25)
        self.assertLess(restore_mask[:, 385, 292].mean().item(), 0.15)
        self.assertLess(restore_mask[:, 356, 210].mean().item(), 0.1)

    def test_large_frame_keeps_tiny_face_candidate(self):
        self.assertTrue(is_face_bbox_usable((0, 0, 12, 18), frame_size=(1080, 1920)))

    def test_restore_img_uses_blend_mask_to_keep_background_outside_generated_region(self):
        restorer = AlignRestore(resolution=16, device="cpu", dtype=torch.float32)
        width, height = restorer.face_size
        input_img = np.zeros((height, width, 3), dtype=np.uint8)
        face = torch.ones((3, height, width), dtype=torch.float32)
        blend_mask = torch.zeros((1, height, width), dtype=torch.float32)
        blend_mask[:, height // 3 : height * 2 // 3, width // 3 : width * 2 // 3] = 1
        affine_matrix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

        restored = restorer.restore_img(input_img, face, affine_matrix, blend_mask)

        self.assertLess(restored[0, 0].mean(), 10)
        self.assertGreater(restored[height // 2, width // 2].mean(), 200)

    def test_restore_img_reduces_generated_cyan_artifact_over_skin(self):
        restorer = AlignRestore(resolution=16, device="cpu", dtype=torch.float32)
        width, height = restorer.face_size
        input_img = np.zeros((height, width, 3), dtype=np.uint8)
        input_img[:, :] = [180, 150, 130]
        cyan_rgb = torch.tensor([30, 210, 220], dtype=torch.float32).view(3, 1, 1)
        face = cyan_rgb.expand(3, height, width) / 127.5 - 1.0
        blend_mask = torch.ones((1, height, width), dtype=torch.float32)
        affine_matrix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

        restored = restorer.restore_img(input_img, face, affine_matrix, blend_mask)
        center_pixel = restored[height // 2, width // 2].astype(np.float32)

        self.assertGreater(center_pixel[0], 120)
        self.assertLess(center_pixel[1] - center_pixel[0], 60)

    def test_restore_masks_keep_silent_frame_paste_for_closed_mouth_reference(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[[43, 48, 49, 51, 50]] = [134, 87]
        landmarks[101:106] = [375, 87]
        landmarks[[74, 77, 83, 86]] = [256, 233]
        landmarks[52:72, 0] = np.linspace(178, 341, 20)
        landmarks[52:72, 1] = np.linspace(307, 372, 20)

        masks = LipsyncPipeline.build_restore_blend_masks(
            [landmarks, landmarks], resolution=512, silence_mask=torch.tensor([False, True])
        )

        self.assertGreater(masks[0].max().item(), 0.9)
        self.assertGreater(masks[1].max().item(), 0.9)

    def test_silent_transition_weights_fade_around_silence_segment(self):
        weights = LipsyncPipeline.build_silent_transition_weights(
            torch.tensor([False, False, True, False, False]), transition_frames=1
        )

        self.assertAlmostEqual(weights[0].item(), 0.0)
        self.assertAlmostEqual(weights[1].item(), 0.5)
        self.assertAlmostEqual(weights[2].item(), 1.0)
        self.assertAlmostEqual(weights[3].item(), 0.5)
        self.assertAlmostEqual(weights[4].item(), 0.0)

    def test_silent_reference_indices_extend_to_transition_frames(self):
        open_landmarks = np.zeros((106, 2), dtype=np.float32)
        open_landmarks[[43, 48, 49, 51, 50]] = [134, 87]
        open_landmarks[101:106] = [375, 87]
        open_landmarks[[74, 77, 83, 86]] = [256, 233]
        open_landmarks[52:72, 0] = np.linspace(178, 341, 20)
        open_landmarks[52:72, 1] = np.linspace(300, 380, 20)

        closed_landmarks = open_landmarks.copy()
        closed_landmarks[52:72, 1] = np.linspace(338, 346, 20)

        reference_indices = LipsyncPipeline.select_silent_reference_indices(
            [open_landmarks, open_landmarks, closed_landmarks, open_landmarks, open_landmarks],
            silence_mask=torch.tensor([False, False, True, False, False]),
            transition_frames=1,
        )

        self.assertEqual(reference_indices.tolist(), [0, 2, 2, 2, 4])

    def test_silent_reference_indices_can_use_global_visual_closed_mouth(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[[43, 48, 49, 51, 50]] = [134, 87]
        landmarks[101:106] = [375, 87]
        landmarks[[74, 77, 83, 86]] = [256, 233]
        landmarks[52:72, 0] = np.linspace(220, 292, 20)
        landmarks[52:72, 1] = np.linspace(310, 350, 20)

        faces = torch.full((4, 3, 512, 512), 180, dtype=torch.uint8)
        faces[:3, :, 312:350, 220:292] = 20

        reference_indices = LipsyncPipeline.select_silent_reference_indices(
            [landmarks.copy() for _ in range(4)],
            silence_mask=torch.tensor([False, True, False, False]),
            max_window=1,
            faces=faces,
        )

        self.assertEqual(reference_indices[1].item(), 3)

    def test_silent_reference_indices_are_stable_within_silent_segment(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        landmarks[[43, 48, 49, 51, 50]] = [134, 87]
        landmarks[101:106] = [375, 87]
        landmarks[[74, 77, 83, 86]] = [256, 233]
        landmarks[52:72, 0] = np.linspace(220, 292, 20)
        landmarks[52:72, 1] = np.linspace(310, 350, 20)

        faces = torch.full((5, 3, 512, 512), 180, dtype=torch.uint8)
        faces[:4, :, 312:350, 220:292] = 20

        reference_indices = LipsyncPipeline.select_silent_reference_indices(
            [landmarks.copy() for _ in range(5)],
            silence_mask=torch.tensor([False, True, True, True, False]),
            max_window=1,
            faces=faces,
        )

        self.assertEqual(reference_indices[1].item(), reference_indices[2].item())
        self.assertEqual(reference_indices[2].item(), reference_indices[3].item())
        self.assertEqual(reference_indices[1].item(), 4)

    def test_silent_reference_indices_follow_pose_drift_inside_long_silence(self):
        def make_landmarks(profile_offset):
            landmarks = np.zeros((106, 2), dtype=np.float32)
            landmarks[[43, 48, 49, 51, 50]] = [136, 87]
            landmarks[101:106] = [376, 87]
            nose_x = 256 + profile_offset * 240
            landmarks[[74, 77, 83, 86]] = [nose_x, 233]
            landmarks[52:72, 0] = np.linspace(220, 292, 20)
            landmarks[52:72, 1] = np.linspace(330, 350, 20)
            return landmarks

        landmarks = [make_landmarks(profile) for profile in [0.0, 0.0, 0.0, -0.2, -0.2, -0.2]]
        faces = torch.full((6, 3, 512, 512), 180, dtype=torch.uint8)
        faces[[0, 2, 3, 5], :, 312:350, 220:292] = 20
        faces[4, :, 312:350, 220:292] = 90

        reference_indices = LipsyncPipeline.select_silent_reference_indices(
            landmarks,
            silence_mask=torch.tensor([True, True, True, True, True, True]),
            max_window=10,
            transition_frames=0,
            faces=faces,
        )

        self.assertEqual(reference_indices[1].item(), 1)
        self.assertEqual(reference_indices[4].item(), 4)

    def test_apply_silent_reference_faces_blends_only_the_mouth_region(self):
        decoded_latents = torch.zeros((2, 3, 4, 4), dtype=torch.float32)
        reference_pixel_values = torch.ones((2, 3, 4, 4), dtype=torch.float32)
        reference_blend_masks = torch.zeros((2, 3, 4, 4), dtype=torch.float32)
        reference_blend_masks[:, :, 1:3, 1:3] = 1

        blended = LipsyncPipeline.apply_silent_reference_faces(
            decoded_latents,
            reference_pixel_values,
            torch.tensor([0.0, 0.5]),
            reference_blend_masks,
        )

        self.assertTrue(torch.equal(blended[0], decoded_latents[0]))
        self.assertAlmostEqual(blended[1, 0, 2, 2].item(), 0.5)
        self.assertAlmostEqual(blended[1, 0, 0, 0].item(), 0.0)

    def test_restore_video_resizes_faces_to_aligned_template_size(self):
        pipeline = LipsyncPipeline.__new__(LipsyncPipeline)
        restorer = _RecordingRestorer()
        pipeline.image_processor = type("ImageProcessorStub", (), {"restorer": restorer})()

        faces = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
        video_frames = np.zeros((1, 720, 1280, 3), dtype=np.uint8)
        boxes = [[513, 809, 608, 953]]
        affine_matrices = [np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)]

        restored_frames = LipsyncPipeline.restore_video(pipeline, faces, video_frames, boxes, affine_matrices)

        self.assertEqual(restorer.received_face_shape[-2:], (560, 420))
        self.assertEqual(restored_frames.shape, video_frames.shape)


if __name__ == "__main__":
    unittest.main()
