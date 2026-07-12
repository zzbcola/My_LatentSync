# Adapted from https://github.com/TMElyralab/MuseTalk/blob/main/musetalk/whisper/audio2feature.py

from .whisper import load_model
import numpy as np
import torch
import os
from pathlib import Path


class Audio2Feature:
    def __init__(
        self,
        model_path="checkpoints/whisper/tiny.pt",
        device=None,
        audio_embeds_cache_dir=None,
        num_frames=16,
        audio_feat_length=[2, 2],
        audio_sample_rate=16000,
    ):
        self.model = load_model(model_path, device)
        self.audio_embeds_cache_dir = audio_embeds_cache_dir
        if audio_embeds_cache_dir is not None and audio_embeds_cache_dir != "":
            Path(audio_embeds_cache_dir).mkdir(parents=True, exist_ok=True)
        self.num_frames = num_frames
        self.embedding_dim = self.model.dims.n_audio_state
        self.audio_feat_length = audio_feat_length
        self.audio_sample_rate = audio_sample_rate

    def _zero_feature(self, feature_array=None):
        if feature_array is not None and len(feature_array) > 0:
            return torch.zeros_like(feature_array[0])
        return torch.zeros((2, self.embedding_dim), dtype=torch.float32)

    def _resolve_feature_slice(self, feature_array, idx, pad_mode):
        length = len(feature_array)
        if length == 0:
            return self._zero_feature(feature_array), True, -1
        if 0 <= idx < length:
            return feature_array[idx], False, idx
        if pad_mode == "zero":
            return self._zero_feature(feature_array), True, max(min(idx, length - 1), 0)
        clipped_idx = max(0, min(length - 1, idx))
        return feature_array[clipped_idx], True, clipped_idx

    def get_sliced_feature(self, feature_array, vid_idx, fps=25, pad_mode="edge"):
        length = len(feature_array)
        selected_feature = []
        selected_idx = []
        padding_flags = []

        center_idx = int(vid_idx * 50 / fps)
        left_idx = center_idx - self.audio_feat_length[0] * 2
        right_idx = center_idx + (self.audio_feat_length[1] + 1) * 2

        for idx in range(left_idx, right_idx):
            x, is_padding, resolved_idx = self._resolve_feature_slice(feature_array, idx, pad_mode)
            selected_feature.append(x)
            selected_idx.append(resolved_idx)
            padding_flags.append(is_padding)

        selected_feature = torch.cat(selected_feature, dim=0)
        selected_feature = selected_feature.reshape(-1, self.embedding_dim)
        if pad_mode == "zero":
            return selected_feature, padding_flags
        return selected_feature, selected_idx

    def get_sliced_feature_sparse(self, feature_array, vid_idx, fps=25):
        length = len(feature_array)
        selected_feature = []
        selected_idx = []

        for dt in range(-self.audio_feat_length[0], self.audio_feat_length[1] + 1):
            left_idx = int((vid_idx + dt) * 50 / fps)
            if left_idx < 1 or left_idx > length - 1:
                left_idx = max(0, left_idx)
                left_idx = min(length - 1, left_idx)

                x = feature_array[left_idx]
                x = x[np.newaxis, :, :]
                x = np.repeat(x, 2, axis=0)
                selected_feature.append(x)
                selected_idx.append(left_idx)
                selected_idx.append(left_idx)
            else:
                x = feature_array[left_idx - 1 : left_idx + 1]
                selected_feature.append(x)
                selected_idx.append(left_idx - 1)
                selected_idx.append(left_idx)
        selected_feature = np.concatenate(selected_feature, axis=0)
        selected_feature = selected_feature.reshape(-1, self.embedding_dim)
        selected_feature = torch.from_numpy(selected_feature)
        return selected_feature, selected_idx

    def compute_silence_mask(self, audio_samples, num_frames, fps, threshold_db=-42.0, audio_sample_rate=None):
        if audio_sample_rate is None:
            audio_sample_rate = self.audio_sample_rate
        if audio_samples is None or len(audio_samples) == 0:
            return torch.ones(num_frames, dtype=torch.bool)

        audio_tensor = torch.as_tensor(audio_samples, dtype=torch.float32)
        samples_per_frame = max(1, int(round(audio_sample_rate / fps)))
        silence_mask = []
        for frame_idx in range(num_frames):
            start_idx = frame_idx * samples_per_frame
            end_idx = min(len(audio_tensor), start_idx + samples_per_frame)
            if start_idx >= len(audio_tensor) or end_idx <= start_idx:
                silence_mask.append(True)
                continue
            window = audio_tensor[start_idx:end_idx]
            rms = torch.sqrt(torch.mean(window.square()) + 1e-12)
            db = 20 * torch.log10(rms.clamp_min(1e-6))
            silence_mask.append(bool(db.item() < threshold_db))
        return torch.tensor(silence_mask, dtype=torch.bool)

    def feature2chunks(self, feature_array, fps, pad_mode="edge"):
        whisper_chunks = []
        chunk_padding = []
        whisper_idx_multiplier = 50.0 / fps
        i = 0
        print(f"video in {fps} FPS, audio idx in 50FPS")

        while True:
            start_idx = int(i * whisper_idx_multiplier)
            chunk = self.get_sliced_feature(feature_array=feature_array, vid_idx=i, fps=fps, pad_mode=pad_mode)
            if pad_mode == "zero":
                selected_feature, padding_flags = chunk
                chunk_padding.append(bool(any(padding_flags)))
            else:
                selected_feature, _ = chunk
            whisper_chunks.append(selected_feature)
            i += 1
            if start_idx > len(feature_array):
                break

        if pad_mode == "zero":
            return whisper_chunks, torch.tensor(chunk_padding, dtype=torch.bool)
        return whisper_chunks

    def _audio2feat(self, audio_path: str):
        result = self.model.transcribe(audio_path)
        embed_list = []
        for emb in result["segments"]:
            encoder_embeddings = emb["encoder_embeddings"]
            encoder_embeddings = encoder_embeddings.transpose(0, 2, 1, 3)
            encoder_embeddings = encoder_embeddings.squeeze(0)
            start_idx = int(emb["start"])
            end_idx = int(emb["end"])
            emb_end_idx = int((end_idx - start_idx) / 2)
            embed_list.append(encoder_embeddings[:emb_end_idx])
        if len(embed_list) == 0:
            return self._zero_feature()[None, ...]
        concatenated_array = torch.from_numpy(np.concatenate(embed_list, axis=0))
        return concatenated_array

    def audio2feat(self, audio_path):
        if self.audio_embeds_cache_dir == "" or self.audio_embeds_cache_dir is None:
            return self._audio2feat(audio_path)

        audio_embeds_cache_path = os.path.join(
            self.audio_embeds_cache_dir, os.path.basename(audio_path).replace(".mp4", "_embeds.pt")
        )

        if os.path.isfile(audio_embeds_cache_path):
            try:
                audio_feat = torch.load(audio_embeds_cache_path, weights_only=True)
            except Exception as e:
                print(f"{type(e).__name__} - {e} - {audio_embeds_cache_path}")
                os.remove(audio_embeds_cache_path)
                audio_feat = self._audio2feat(audio_path)
                torch.save(audio_feat, audio_embeds_cache_path)
        else:
            audio_feat = self._audio2feat(audio_path)
            torch.save(audio_feat, audio_embeds_cache_path)

        return audio_feat

    def crop_overlap_audio_window(self, audio_feat, start_index):
        selected_feature_list = []
        for i in range(start_index, start_index + self.num_frames):
            selected_feature, _ = self.get_sliced_feature(feature_array=audio_feat, vid_idx=i, fps=25)
            selected_feature_list.append(selected_feature)
        mel_overlap = torch.stack(selected_feature_list)
        return mel_overlap


if __name__ == "__main__":
    audio_encoder = Audio2Feature(model_path="checkpoints/whisper/tiny.pt")
    audio_path = "assets/demo1_audio.wav"
    array = audio_encoder.audio2feat(audio_path)
    print(array.shape)
    fps = 25
    whisper_idx_multiplier = 50.0 / fps

    i = 0
    print(f"video in {fps} FPS, audio idx in 50FPS")
    while True:
        start_idx = int(i * whisper_idx_multiplier)
        selected_feature, selected_idx = audio_encoder.get_sliced_feature(feature_array=array, vid_idx=i, fps=fps)
        print(f"video idx {i},\t audio idx {selected_idx},\t shape {selected_feature.shape}")
        i += 1
        if start_idx > len(array):
            break
