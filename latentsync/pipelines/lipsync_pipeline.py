# Adapted from https://github.com/guoyww/AnimateDiff/blob/main/animatediff/pipelines/pipeline_animation.py

import inspect
import math
import os
import shutil
from typing import Callable, List, Optional, Union
import subprocess

import numpy as np
import torch
import torchvision
from torchvision import transforms

from packaging import version

from diffusers.configuration_utils import FrozenDict
from diffusers.models import AutoencoderKL
from diffusers.pipelines import DiffusionPipeline
from diffusers.schedulers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
)
from diffusers.utils import deprecate, logging

from einops import rearrange

from ..models.unet import UNet3DConditionModel
from ..utils.util import read_video, read_audio, write_video, check_ffmpeg_installed
from ..utils.image_processor import ImageProcessor, load_fixed_mask, build_restore_blend_mask_from_landmarks
from ..whisper.audio2feature import Audio2Feature
import tqdm
import soundfile as sf

logger = logging.get_logger(__name__)


class LipsyncPipeline(DiffusionPipeline):
    _optional_components = []

    def __init__(
        self,
        vae: AutoencoderKL,
        audio_encoder: Audio2Feature,
        unet: UNet3DConditionModel,
        scheduler: Union[
            DDIMScheduler,
            PNDMScheduler,
            LMSDiscreteScheduler,
            EulerDiscreteScheduler,
            EulerAncestralDiscreteScheduler,
            DPMSolverMultistepScheduler,
        ],
    ):
        super().__init__()

        if hasattr(scheduler.config, "steps_offset") and scheduler.config.steps_offset != 1:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"
                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "
                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"
                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"
                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"
                " file"
            )
            deprecate("steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["steps_offset"] = 1
            scheduler._internal_dict = FrozenDict(new_config)

        if hasattr(scheduler.config, "clip_sample") and scheduler.config.clip_sample is True:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."
                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"
                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"
                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"
                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"
            )
            deprecate("clip_sample not set", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["clip_sample"] = False
            scheduler._internal_dict = FrozenDict(new_config)

        is_unet_version_less_0_9_0 = hasattr(unet.config, "_diffusers_version") and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")
        is_unet_sample_size_less_64 = hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely. If your checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )
            deprecate("sample_size<64", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(unet.config)
            new_config["sample_size"] = 64
            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        )

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.set_progress_bar_config(desc="Steps")

    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def disable_vae_slicing(self):
        self.vae.disable_slicing()

    @property
    def _execution_device(self):
        if self.device != torch.device("meta") or not hasattr(self.unet, "_hf_hook"):
            return self.device
        for module in self.unet.modules():
            if (
                hasattr(module, "_hf_hook")
                and hasattr(module._hf_hook, "execution_device")
                and module._hf_hook.execution_device is not None
            ):
                return torch.device(module._hf_hook.execution_device)
        return self.device

    def decode_latents(self, latents):
        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        latents = rearrange(latents, "b c f h w -> (b f) c h w")
        decoded_latents = self.vae.decode(latents).sample
        return decoded_latents

    def prepare_extra_step_kwargs(self, generator, eta):
        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(self, height, width, callback_steps):
        assert height == width, "Height and width must be equal"

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if (callback_steps is None) or (
            callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )

    def prepare_latents(self, num_frames, num_channels_latents, height, width, dtype, device, generator):
        shape = (1, num_channels_latents, 1, height // self.vae_scale_factor, width // self.vae_scale_factor)
        rand_device = "cpu" if device.type == "mps" else device
        latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype).to(device)
        latents = latents.repeat(1, 1, num_frames, 1, 1)
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_mask_latents(
        self, mask, masked_image, height, width, dtype, device, generator, do_classifier_free_guidance
    ):
        mask = torch.nn.functional.interpolate(mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor))
        masked_image = masked_image.to(device=device, dtype=dtype)
        masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(generator=generator)
        masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)
        mask = mask.to(device=device, dtype=dtype)
        mask = rearrange(mask, "f c h w -> 1 c f h w")
        masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")
        mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask
        masked_image_latents = torch.cat([masked_image_latents] * 2) if do_classifier_free_guidance else masked_image_latents
        return mask, masked_image_latents

    def prepare_image_latents(self, images, device, dtype, generator, do_classifier_free_guidance):
        images = images.to(device=device, dtype=dtype)
        image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)
        image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")
        image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents
        return image_latents

    def set_progress_bar_config(self, **kwargs):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}
        self._progress_bar_config.update(kwargs)

    @staticmethod
    def paste_surrounding_pixels_back(decoded_latents, pixel_values, masks, device, weight_dtype):
        pixel_values = pixel_values.to(device=device, dtype=weight_dtype)
        masks = masks.to(device=device, dtype=weight_dtype)
        combined_pixel_values = decoded_latents * masks + pixel_values * (1 - masks)
        return combined_pixel_values

    @staticmethod
    def mouth_open_score(landmarks):
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape[0] < 72:
            return float("inf")
        mouth_points = landmarks[52:72]
        mouth_width = max(float(mouth_points[:, 0].max() - mouth_points[:, 0].min()), 1.0)
        mouth_height = float(mouth_points[:, 1].max() - mouth_points[:, 1].min())
        return mouth_height / mouth_width

    @staticmethod
    def visual_mouth_open_score(face, landmarks):
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape[0] < 72:
            return float("inf")
        if isinstance(face, torch.Tensor):
            face_array = face.detach().cpu()
            if face_array.ndim == 3 and face_array.shape[0] in (1, 3):
                face_array = rearrange(face_array, "c h w -> h w c")
            face_array = face_array.numpy()
        else:
            face_array = np.asarray(face)
        if face_array.ndim != 3 or face_array.size == 0:
            return LipsyncPipeline.mouth_open_score(landmarks)

        height, width = face_array.shape[:2]
        mouth_points = landmarks[52:72]
        x1, y1 = mouth_points.min(axis=0)
        x2, y2 = mouth_points.max(axis=0)
        mouth_width = max(float(x2 - x1), width * 0.04)
        mouth_height = max(float(y2 - y1), height * 0.025)
        x1 = int(max(0, round(x1 - mouth_width * 0.20)))
        x2 = int(min(width, round(x2 + mouth_width * 0.20)))
        y1 = int(max(0, round(y1 - mouth_height * 0.15)))
        y2 = int(min(height, round(y2 + mouth_height * 0.45)))
        region = face_array[y1:y2, x1:x2].astype(np.float32)
        if region.size == 0:
            return LipsyncPipeline.mouth_open_score(landmarks)
        if region.max() <= 1.5:
            region = region * 255.0
        gray = region.mean(axis=2)
        dark_fraction = float(np.mean(gray < 75.0))
        darkness = float(np.mean(np.clip((95.0 - gray) / 95.0, 0.0, 1.0)))
        return dark_fraction + 0.5 * darkness

    @staticmethod
    def profile_offset_score(landmarks):
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape[0] < 106:
            return 0.0
        pt_left_eye = np.mean(landmarks[[43, 48, 49, 51, 50]], axis=0)
        pt_right_eye = np.mean(landmarks[101:106], axis=0)
        pt_nose = np.mean(landmarks[[74, 77, 83, 86]], axis=0)
        eye_width = max(abs(float(pt_right_eye[0] - pt_left_eye[0])), 1.0)
        return float(pt_nose[0] - (pt_left_eye[0] + pt_right_eye[0]) * 0.5) / eye_width

    @staticmethod
    def select_silent_reference_indices(
        landmarks_list,
        silence_mask=None,
        max_window: int = 75,
        profile_tolerance: float = 0.12,
        transition_frames: int = 2,
        faces=None,
        profile_split_threshold: float = 0.08,
        min_pose_segment_frames: int = 3,
        profile_score_weight: float = 1.25,
        distance_score_weight: float = 0.04,
    ):
        num_frames = len(landmarks_list)
        reference_indices = torch.arange(num_frames, dtype=torch.long)
        if silence_mask is None or num_frames == 0:
            return reference_indices

        silence_mask = torch.as_tensor(silence_mask, dtype=torch.bool).cpu()
        reference_distances = torch.full((num_frames,), float("inf"), dtype=torch.float32)
        mouth_scores = np.array(
            [
                LipsyncPipeline.visual_mouth_open_score(face, landmarks)
                for face, landmarks in zip(faces, landmarks_list)
            ]
            if faces is not None
            else [LipsyncPipeline.mouth_open_score(landmarks) for landmarks in landmarks_list]
        )
        profile_scores = np.array([LipsyncPipeline.profile_offset_score(landmarks) for landmarks in landmarks_list])

        def candidate_score(index, target_profile, segment_center):
            profile_diff = abs(profile_scores[index] - target_profile)
            distance_scale = max(float(max_window), 1.0)
            distance_score = min(abs(index - segment_center) / distance_scale, 1.0)
            return (
                mouth_scores[index] + profile_score_weight * profile_diff + distance_score_weight * distance_score,
                profile_diff,
                mouth_scores[index],
                abs(index - segment_center),
            )

        for segment_start, segment_end in LipsyncPipeline.iter_silent_segments(silence_mask):
            pose_segments = LipsyncPipeline.split_silent_segment_by_profile(
                segment_start,
                segment_end,
                profile_scores,
                split_threshold=profile_split_threshold,
                min_segment_frames=min_pose_segment_frames,
            )
            for pose_start, pose_end in pose_segments:
                segment = list(range(pose_start, pose_end + 1))
                segment_center = (pose_start + pose_end) * 0.5
                target_profile = float(np.median(profile_scores[segment]))

                start = max(0, pose_start - max_window)
                end = min(num_frames, pose_end + max_window + 1)
                local_candidates = np.arange(start, end)
                if len(local_candidates) == 0:
                    local_candidates = np.arange(num_frames)

                global_candidates = np.arange(num_frames)
                best_local_index = min(
                    local_candidates.tolist(),
                    key=lambda index: candidate_score(index, target_profile, segment_center),
                )
                best_global_index = min(
                    global_candidates.tolist(),
                    key=lambda index: candidate_score(index, target_profile, segment_center),
                )
                best_index = min(
                    [best_local_index, best_global_index],
                    key=lambda index: candidate_score(index, target_profile, segment_center),
                )

                window_start = max(0, pose_start - transition_frames)
                window_end = min(num_frames, pose_end + transition_frames + 1)
                for frame_index in range(window_start, window_end):
                    if pose_start <= frame_index <= pose_end:
                        distance_to_segment = 0.0
                    elif frame_index < pose_start:
                        distance_to_segment = float(pose_start - frame_index)
                    else:
                        distance_to_segment = float(frame_index - pose_end)
                    if distance_to_segment <= reference_distances[frame_index]:
                        reference_indices[frame_index] = int(best_index)
                        reference_distances[frame_index] = distance_to_segment

        return reference_indices

    @staticmethod
    def split_silent_segment_by_profile(
        segment_start,
        segment_end,
        profile_scores,
        split_threshold: float = 0.08,
        min_segment_frames: int = 3,
    ):
        segment_length = segment_end - segment_start + 1
        if split_threshold <= 0 or segment_length < min_segment_frames * 2:
            return [(segment_start, segment_end)]

        segments = []
        group_start = segment_start
        group_profiles = []
        for frame_index in range(segment_start, segment_end + 1):
            profile = float(profile_scores[frame_index])
            group_median = float(np.median(group_profiles)) if group_profiles else profile
            group_length = frame_index - group_start
            should_split = group_length >= min_segment_frames and abs(profile - group_median) > split_threshold
            if should_split:
                segments.append((group_start, frame_index - 1))
                group_start = frame_index
                group_profiles = [profile]
            else:
                group_profiles.append(profile)
        segments.append((group_start, segment_end))

        if len(segments) <= 1:
            return segments

        merged_segments = []
        for start, end in segments:
            if merged_segments and end - start + 1 < min_segment_frames:
                prev_start, _ = merged_segments[-1]
                merged_segments[-1] = (prev_start, end)
            else:
                merged_segments.append((start, end))
        return merged_segments

    @staticmethod
    def iter_silent_segments(silence_mask):
        silence_mask = torch.as_tensor(silence_mask, dtype=torch.bool).cpu()
        silent_indices = silence_mask.nonzero(as_tuple=False).flatten().tolist()
        segments = []
        run_start = 0
        while run_start < len(silent_indices):
            run_end = run_start + 1
            while run_end < len(silent_indices) and silent_indices[run_end] == silent_indices[run_end - 1] + 1:
                run_end += 1
            segment = silent_indices[run_start:run_end]
            segments.append((segment[0], segment[-1]))
            run_start = run_end
        return segments

    @staticmethod
    def build_silent_transition_weights(silence_mask, transition_frames: int = 2):
        silence_mask = torch.as_tensor(silence_mask, dtype=torch.bool).cpu()
        transition_weights = torch.zeros(len(silence_mask), dtype=torch.float32)
        if transition_frames <= 0 or transition_weights.numel() == 0:
            transition_weights[silence_mask] = 1.0
            return transition_weights

        for segment_start, segment_end in LipsyncPipeline.iter_silent_segments(silence_mask):
            transition_weights[segment_start : segment_end + 1] = 1.0
            for offset in range(1, transition_frames + 1):
                transition_weight = (transition_frames + 1 - offset) / (transition_frames + 1)
                left_index = segment_start - offset
                right_index = segment_end + offset
                if left_index >= 0 and not silence_mask[left_index]:
                    transition_weights[left_index] = max(transition_weights[left_index].item(), float(transition_weight))
                if right_index < len(silence_mask) and not silence_mask[right_index]:
                    transition_weights[right_index] = max(transition_weights[right_index].item(), float(transition_weight))
        return transition_weights

    @staticmethod
    def apply_silent_reference_faces(
        decoded_latents,
        reference_pixel_values,
        transition_weights,
        reference_blend_masks=None,
    ):
        transition_weights = torch.as_tensor(transition_weights, dtype=decoded_latents.dtype, device=decoded_latents.device)
        if transition_weights.numel() == 0 or not torch.any(transition_weights > 0):
            return decoded_latents
        if reference_blend_masks is not None:
            reference_blend_masks = reference_blend_masks.to(device=decoded_latents.device, dtype=decoded_latents.dtype)
            if reference_blend_masks.ndim == 3:
                reference_blend_masks = reference_blend_masks[:, None, ...]
            reference_strength = transition_weights.view(-1, 1, 1, 1) * reference_blend_masks
        else:
            reference_strength = transition_weights.view(-1, 1, 1, 1)
        reference_pixel_values = reference_pixel_values.to(device=decoded_latents.device, dtype=decoded_latents.dtype)
        return decoded_latents * (1 - reference_strength) + reference_pixel_values * reference_strength

    @staticmethod
    def pixel_values_to_images(pixel_values: torch.Tensor):
        pixel_values = rearrange(pixel_values, "f c h w -> f h w c")
        pixel_values = (pixel_values / 2 + 0.5).clamp(0, 1)
        images = (pixel_values * 255).to(torch.uint8)
        images = images.cpu().numpy()
        return images

    def affine_transform_video(self, video_frames: np.ndarray):
        faces = []
        boxes = []
        affine_matrices = []
        landmarks_list = []
        print(f"Affine transforming {len(video_frames)} faces...")
        for frame in tqdm.tqdm(video_frames):
            face, box, affine_matrix, transformed_landmarks = self.image_processor.affine_transform(frame)
            faces.append(face)
            boxes.append(box)
            affine_matrices.append(affine_matrix)
            landmarks_list.append(transformed_landmarks)

        faces = torch.stack(faces)
        return faces, boxes, affine_matrices, landmarks_list

    def restore_video(self, faces: torch.Tensor, video_frames: np.ndarray, boxes: list, affine_matrices: list, blend_masks=None):
        video_frames = video_frames[: len(faces)]
        out_frames = []
        print(f"Restoring {len(faces)} faces...")
        target_size = (self.image_processor.restorer.face_size[1], self.image_processor.restorer.face_size[0])
        if blend_masks is None:
            blend_masks = [None] * len(faces)
        for index, face in enumerate(tqdm.tqdm(faces)):
            face = torchvision.transforms.functional.resize(
                face, size=target_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            )
            out_frame = self.image_processor.restorer.restore_img(
                video_frames[index], face, affine_matrices[index], blend_masks[index]
            )
            out_frames.append(out_frame)
        return np.stack(out_frames, axis=0)

    def loop_video(self, whisper_chunks: list, video_frames: np.ndarray):
        if len(whisper_chunks) > len(video_frames):
            faces, boxes, affine_matrices, landmarks_list = self.affine_transform_video(video_frames)
            num_loops = math.ceil(len(whisper_chunks) / len(video_frames))
            loop_video_frames = []
            loop_faces = []
            loop_boxes = []
            loop_affine_matrices = []
            loop_landmarks = []
            for i in range(num_loops):
                if i % 2 == 0:
                    loop_video_frames.append(video_frames)
                    loop_faces.append(faces)
                    loop_boxes += boxes
                    loop_affine_matrices += affine_matrices
                    loop_landmarks += landmarks_list
                else:
                    loop_video_frames.append(video_frames[::-1])
                    loop_faces.append(faces.flip(0))
                    loop_boxes += boxes[::-1]
                    loop_affine_matrices += affine_matrices[::-1]
                    loop_landmarks += landmarks_list[::-1]

            video_frames = np.concatenate(loop_video_frames, axis=0)[: len(whisper_chunks)]
            faces = torch.cat(loop_faces, dim=0)[: len(whisper_chunks)]
            boxes = loop_boxes[: len(whisper_chunks)]
            affine_matrices = loop_affine_matrices[: len(whisper_chunks)]
            landmarks_list = loop_landmarks[: len(whisper_chunks)]
        else:
            video_frames = video_frames[: len(whisper_chunks)]
            faces, boxes, affine_matrices, landmarks_list = self.affine_transform_video(video_frames)

        return video_frames, faces, boxes, affine_matrices, landmarks_list

    @staticmethod
    def build_restore_blend_masks(landmarks_list, resolution: int, silence_mask=None):
        masks = [build_restore_blend_mask_from_landmarks(landmarks, resolution)[0:1] for landmarks in landmarks_list]
        return torch.stack(masks)

    @staticmethod
    def smooth_silence_mask(silence_mask: torch.Tensor, keep_frames: int):
        if keep_frames <= 0:
            return silence_mask
        smoothed = silence_mask.clone()
        active_indices = (~silence_mask).nonzero(as_tuple=False).flatten().tolist()
        for index in active_indices:
            start = max(0, index - keep_frames)
            end = min(len(smoothed), index + keep_frames + 1)
            smoothed[start:end] = False
        return smoothed

    @staticmethod
    def ensure_output_dir(video_out_path: str):
        output_dir = os.path.dirname(video_out_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        return video_out_path

    @torch.no_grad()
    def __call__(
        self,
        video_path: str,
        audio_path: str,
        video_out_path: str,
        num_frames: int = 16,
        video_fps: int = 25,
        audio_sample_rate: int = 16000,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 1.5,
        weight_dtype: Optional[torch.dtype] = torch.float16,
        eta: float = 0.0,
        mask_image_path: str = "latentsync/utils/mask.png",
        temp_dir: str = "temp",
        silence_threshold_db: float = -42.0,
        silence_keep_frames: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: Optional[int] = 1,
        **kwargs,
    ):
        del kwargs
        is_train = self.unet.training
        self.unet.eval()

        check_ffmpeg_installed()

        device = self._execution_device
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        mask_image = load_fixed_mask(height, mask_image_path)
        self.image_processor = ImageProcessor(height, device="cuda", mask_image=mask_image)
        self.set_progress_bar_config(desc=f"Sample frames: {num_frames}")

        self.check_inputs(height, width, callback_steps)
        do_classifier_free_guidance = guidance_scale > 1.0

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        whisper_feature = self.audio_encoder.audio2feat(audio_path)
        whisper_chunks, padding_mask = self.audio_encoder.feature2chunks(feature_array=whisper_feature, fps=video_fps, pad_mode="zero")

        audio_samples = read_audio(audio_path, audio_sample_rate=audio_sample_rate)
        silence_mask = self.audio_encoder.compute_silence_mask(
            audio_samples,
            num_frames=len(whisper_chunks),
            fps=video_fps,
            threshold_db=silence_threshold_db,
            audio_sample_rate=audio_sample_rate,
        )
        silence_mask = torch.logical_or(silence_mask, padding_mask)
        silence_mask = self.smooth_silence_mask(silence_mask, silence_keep_frames)

        video_frames = read_video(video_path, use_decord=False)
        video_frames, faces, boxes, affine_matrices, landmarks_list = self.loop_video(whisper_chunks, video_frames)
        transition_frames = max(1, silence_keep_frames + 1)
        silent_transition_weights = self.build_silent_transition_weights(silence_mask, transition_frames=transition_frames)
        silent_reference_indices = self.select_silent_reference_indices(
            landmarks_list, silence_mask, transition_frames=transition_frames, faces=faces
        )

        synced_video_frames = []
        restore_masks = []
        num_channels_latents = self.vae.config.latent_channels
        all_latents = self.prepare_latents(
            len(whisper_chunks),
            num_channels_latents,
            height,
            width,
            weight_dtype,
            device,
            generator,
        )

        num_inferences = math.ceil(len(whisper_chunks) / num_frames)
        for i in tqdm.tqdm(range(num_inferences), desc="Doing inference..."):
            frame_slice = slice(i * num_frames, (i + 1) * num_frames)
            if self.unet.add_audio_layer:
                audio_embeds = torch.stack(whisper_chunks[frame_slice]).to(device, dtype=weight_dtype)
                chunk_silence = silence_mask[frame_slice].to(device=device)
                if chunk_silence.numel() > 0:
                    audio_embeds[chunk_silence] = 0
                if do_classifier_free_guidance:
                    null_audio_embeds = torch.zeros_like(audio_embeds)
                    audio_embeds = torch.cat([null_audio_embeds, audio_embeds])
            else:
                audio_embeds = None

            inference_faces = faces[frame_slice]
            inference_landmarks = landmarks_list[frame_slice]
            inference_reference_faces = faces[silent_reference_indices[frame_slice]]
            latents = all_latents[:, :, frame_slice]
            restore_mask_chunk = self.build_restore_blend_masks(inference_landmarks, height)
            ref_pixel_values, masked_pixel_values, masks = self.image_processor.prepare_masks_and_masked_images(
                inference_faces,
                affine_transform=False,
                landmarks_list=inference_landmarks,
            )
            silent_ref_pixel_values = self.image_processor.process_images(inference_reference_faces)

            mask_latents, masked_image_latents = self.prepare_mask_latents(
                masks,
                masked_pixel_values,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )
            ref_latents = self.prepare_image_latents(
                ref_pixel_values,
                device,
                weight_dtype,
                generator,
                do_classifier_free_guidance,
            )

            num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for j, t in enumerate(timesteps):
                    unet_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                    unet_input = self.scheduler.scale_model_input(unet_input, t)
                    unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)
                    noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample

                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)

                    latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

                    if j == len(timesteps) - 1 or ((j + 1) > num_warmup_steps and (j + 1) % self.scheduler.order == 0):
                        progress_bar.update()
                        if callback is not None and j % callback_steps == 0:
                            callback(j, t, latents)

            decoded_latents = self.decode_latents(latents)
            decoded_latents = self.paste_surrounding_pixels_back(
                decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
            )
            decoded_latents = self.apply_silent_reference_faces(
                decoded_latents,
                silent_ref_pixel_values,
                silent_transition_weights[frame_slice],
                restore_mask_chunk,
            )
            synced_video_frames.append(decoded_latents)
            restore_masks.append(restore_mask_chunk)

        synced_video_frames = self.restore_video(
            torch.cat(synced_video_frames), video_frames, boxes, affine_matrices, torch.cat(restore_masks)
        )

        audio_samples_remain_length = int(synced_video_frames.shape[0] / video_fps * audio_sample_rate)
        audio_samples = audio_samples[:audio_samples_remain_length].cpu().numpy()

        if is_train:
            self.unet.train()

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)

        write_video(os.path.join(temp_dir, "video.mp4"), synced_video_frames, fps=video_fps)
        sf.write(os.path.join(temp_dir, "audio.wav"), audio_samples, audio_sample_rate)

        video_out_path = self.ensure_output_dir(video_out_path)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                os.path.join(temp_dir, "video.mp4"),
                "-i",
                os.path.join(temp_dir, "audio.wav"),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-q:v",
                "0",
                "-q:a",
                "0",
                video_out_path,
            ],
            check=True,
        )
