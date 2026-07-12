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

        self.assertEqual(chunk.shape, (20, 4))
        self.assertEqual(len(flags), 10)
        self.assertTrue(flags[-1])
        self.assertTrue(torch.allclose(chunk[-1], torch.zeros(4)))

    def test_silence_mask_marks_low_energy_windows(self):
        helper = Audio2Feature.__new__(Audio2Feature)
        helper.audio_feat_length = [2, 2]
        helper.audio_sample_rate = 16000
        audio = torch.cat([torch.zeros(3200), torch.ones(3200) * 0.02])

        mask = helper.compute_silence_mask(audio, num_frames=10, fps=25, threshold_db=-42.0)

        self.assertTrue(mask[0].item())
        self.assertFalse(mask[-1].item())

    def test_feature2chunks_marks_partially_padded_tail_as_silent(self):
        helper = Audio2Feature.__new__(Audio2Feature)
        helper.embedding_dim = 4
        helper.audio_feat_length = [2, 2]

        feature_array = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4)

        _, padding_mask = helper.feature2chunks(feature_array, fps=25, pad_mode="zero")

        self.assertTrue(padding_mask[-1].item())


if __name__ == "__main__":
    unittest.main()
