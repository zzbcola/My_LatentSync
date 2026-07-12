# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from latentsync.utils.util import read_video, write_video
from torchvision import transforms
import cv2
from einops import rearrange
import torch
import numpy as np
from typing import Union
from .affine_transform import AlignRestore
from .face_detector import FaceDetector


def load_fixed_mask(resolution: int, mask_image_path="latentsync/utils/mask.png") -> torch.Tensor:
    mask_image = cv2.imread(mask_image_path)
    mask_image = cv2.cvtColor(mask_image, cv2.COLOR_BGR2RGB)
    mask_image = cv2.resize(mask_image, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4) / 255.0
    mask_image = rearrange(torch.from_numpy(mask_image), "h w c -> c h w")
    return mask_image.to(dtype=torch.float32)


def build_dynamic_mask_from_landmarks(landmarks, resolution, feather=0.16):
    landmarks = np.asarray(landmarks, dtype=np.float32)
    mask = np.ones((resolution, resolution), dtype=np.float32)
    if landmarks.shape[0] < 72:
        return torch.from_numpy(np.repeat(mask[None, ...], 3, axis=0)).to(dtype=torch.float32)

    mouth_points = landmarks[52:72]
    mouth_center = mouth_points.mean(axis=0)
    mouth_width = max(float(mouth_points[:, 0].max() - mouth_points[:, 0].min()), resolution * 0.08)
    mouth_height = max(float(mouth_points[:, 1].max() - mouth_points[:, 1].min()), resolution * 0.08)

    yy, xx = np.mgrid[0:resolution, 0:resolution].astype(np.float32)
    radius_x = mouth_width * (1.4 + feather)
    radius_y = mouth_height * (2.2 + feather) + resolution * 0.06
    cx = np.clip(mouth_center[0], 0, resolution - 1)
    cy = np.clip(mouth_center[1] + mouth_height * 0.35, 0, resolution - 1)
    rr = ((xx - cx) / max(radius_x, 1.0)) ** 2 + ((yy - cy) / max(radius_y, 1.0)) ** 2
    mouth_region = np.clip(1.0 - rr, 0.0, 1.0)
    mouth_region = mouth_region * mouth_region * (3.0 - 2.0 * mouth_region)
    mask = 1.0 - 0.95 * mouth_region
    return torch.from_numpy(np.repeat(mask[None, ...], 3, axis=0)).to(dtype=torch.float32)


def build_restore_blend_mask_from_landmarks(landmarks, resolution, feather=0.16):
    landmarks = np.asarray(landmarks, dtype=np.float32)
    mask = np.zeros((resolution, resolution), dtype=np.float32)
    if landmarks.shape[0] < 72:
        return torch.from_numpy(np.repeat(mask[None, ...], 3, axis=0)).to(dtype=torch.float32)

    mouth_points = landmarks[52:72]
    mouth_center = mouth_points.mean(axis=0)
    mouth_width_raw = float(mouth_points[:, 0].max() - mouth_points[:, 0].min())
    mouth_height_raw = float(mouth_points[:, 1].max() - mouth_points[:, 1].min())
    mouth_width = max(mouth_width_raw, resolution * 0.08)
    mouth_height = max(mouth_height_raw, resolution * 0.08)

    yy, xx = np.mgrid[0:resolution, 0:resolution].astype(np.float32)
    pt_left_eye = np.mean(landmarks[[43, 48, 49, 51, 50]], axis=0)
    pt_right_eye = np.mean(landmarks[101:106], axis=0)
    pt_nose = np.mean(landmarks[[74, 77, 83, 86]], axis=0)
    eye_width = max(abs(float(pt_right_eye[0] - pt_left_eye[0])), 1.0)
    profile_offset = abs(float(pt_nose[0] - (pt_left_eye[0] + pt_right_eye[0]) * 0.5)) / eye_width
    is_profile = profile_offset > 0.12
    if is_profile:
        radius_x = mouth_width * (0.55 + feather * 0.5)
        radius_y = mouth_height * (0.45 + feather * 0.4)
        cy_offset = -mouth_height * 0.03
        paste_opacity = 0.72
    else:
        radius_x = mouth_width * (1.05 + feather)
        radius_y = mouth_height * (1.25 + feather) + resolution * 0.025
        cy_offset = mouth_height * 0.15
        paste_opacity = 0.95
    cx = np.clip(mouth_center[0], 0, resolution - 1)
    cy = np.clip(mouth_center[1] + cy_offset, 0, resolution - 1)
    rr = ((xx - cx) / max(radius_x, 1.0)) ** 2 + ((yy - cy) / max(radius_y, 1.0)) ** 2
    mouth_region = np.clip(1.0 - rr, 0.0, 1.0)
    mouth_region = mouth_region * mouth_region * (3.0 - 2.0 * mouth_region)
    mask = paste_opacity * mouth_region
    return torch.from_numpy(np.repeat(mask[None, ...], 3, axis=0)).to(dtype=torch.float32)


def transform_landmarks_to_crop(landmarks, affine_matrix, crop_size, resolution):
    if isinstance(affine_matrix, torch.Tensor):
        affine_matrix = affine_matrix.squeeze(0).detach().cpu().numpy()
    landmarks = np.asarray(landmarks, dtype=np.float32)
    ones = np.ones((landmarks.shape[0], 1), dtype=np.float32)
    homogenous_landmarks = np.concatenate([landmarks, ones], axis=1)
    aligned_landmarks = (affine_matrix.astype(np.float32) @ homogenous_landmarks.T).T
    crop_h, crop_w = crop_size
    aligned_landmarks[:, 0] *= resolution / max(float(crop_w), 1.0)
    aligned_landmarks[:, 1] *= resolution / max(float(crop_h), 1.0)
    return aligned_landmarks


def local_affine_to_global(local_affine, x_offset, y_offset):
    if isinstance(local_affine, torch.Tensor):
        local_affine = local_affine.squeeze(0).detach().cpu().numpy()
    global_affine = local_affine.copy()
    global_affine[0, 2] -= local_affine[0, 0] * x_offset + local_affine[0, 1] * y_offset
    global_affine[1, 2] -= local_affine[1, 0] * x_offset + local_affine[1, 1] * y_offset
    return global_affine


class ImageProcessor:
    def __init__(self, resolution: int = 512, device: str = "cpu", mask_image=None):
        self.resolution = resolution
        self.resize = transforms.Resize(
            (resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
        )
        self.normalize = transforms.Normalize([0.5], [0.5], inplace=True)

        self.restorer = AlignRestore(resolution=resolution, device=device)
        self.mask_image = load_fixed_mask(resolution) if mask_image is None else mask_image.to(dtype=torch.float32)

        if device == "cpu":
            self.face_detector = None
        else:
            self.face_detector = FaceDetector(device=device)

    def affine_transform(self, image: torch.Tensor) -> np.ndarray:
        if self.face_detector is None:
            raise NotImplementedError("Using the CPU for face detection is not supported")
        bbox, landmark_2d_106 = self.face_detector(image)
        if bbox is None:
            raise RuntimeError("Face not detected")

        x1, y1, x2, y2 = bbox
        cropped_image = image[y1:y2, x1:x2].copy()
        cropped_landmarks = landmark_2d_106.astype(np.float32).copy()
        cropped_landmarks[:, 0] -= x1
        cropped_landmarks[:, 1] -= y1

        pt_left_eye = np.mean(cropped_landmarks[[43, 48, 49, 51, 50]], axis=0)
        pt_right_eye = np.mean(cropped_landmarks[101:106], axis=0)
        pt_nose = np.mean(cropped_landmarks[[74, 77, 83, 86]], axis=0)
        landmarks3 = np.round([pt_left_eye, pt_right_eye, pt_nose])

        face, local_affine_matrix = self.restorer.align_warp_face(cropped_image, landmarks3=landmarks3, smooth=True)
        crop_size = (face.shape[0], face.shape[1])
        global_affine_matrix = local_affine_to_global(local_affine_matrix, x1, y1)
        transformed_landmarks = transform_landmarks_to_crop(landmark_2d_106, global_affine_matrix, crop_size, self.resolution)

        face = cv2.resize(face, (self.resolution, self.resolution), interpolation=cv2.INTER_LANCZOS4)
        face = rearrange(torch.from_numpy(face), "h w c -> c h w")
        return face, list(bbox), global_affine_matrix, transformed_landmarks

    def preprocess_fixed_mask_image(self, image: torch.Tensor, affine_transform=False, landmarks=None):
        if affine_transform:
            image, _, _, landmarks = self.affine_transform(image)
        else:
            image = self.resize(image)

        mask_image = build_dynamic_mask_from_landmarks(landmarks, self.resolution) if landmarks is not None else self.mask_image
        pixel_values = self.normalize(image / 255.0)
        masked_pixel_values = pixel_values * mask_image
        return pixel_values, masked_pixel_values, mask_image[0:1]

    def prepare_masks_and_masked_images(self, images: Union[torch.Tensor, np.ndarray], affine_transform=False, landmarks_list=None):
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images)
        if images.shape[3] == 3:
            images = rearrange(images, "f h w c -> f c h w")

        if landmarks_list is None:
            landmarks_list = [None] * len(images)

        results = [
            self.preprocess_fixed_mask_image(image, affine_transform=affine_transform, landmarks=landmarks)
            for image, landmarks in zip(images, landmarks_list)
        ]

        pixel_values_list, masked_pixel_values_list, masks_list = list(zip(*results))
        return torch.stack(pixel_values_list), torch.stack(masked_pixel_values_list), torch.stack(masks_list)

    def process_images(self, images: Union[torch.Tensor, np.ndarray]):
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images)
        if images.shape[3] == 3:
            images = rearrange(images, "f h w c -> f c h w")
        images = self.resize(images)
        pixel_values = self.normalize(images / 255.0)
        return pixel_values


class VideoProcessor:
    def __init__(self, resolution: int = 512, device: str = "cpu"):
        self.image_processor = ImageProcessor(resolution, device)

    def affine_transform_video(self, video_path):
        video_frames = read_video(video_path, change_fps=False)
        results = []
        for frame in video_frames:
            frame, _, _, _ = self.image_processor.affine_transform(frame)
            results.append(frame)
        results = torch.stack(results)

        results = rearrange(results, "f c h w -> f h w c").numpy()
        return results


if __name__ == "__main__":
    video_processor = VideoProcessor(256, "cuda")
    video_frames = video_processor.affine_transform_video("assets/demo2_video.mp4")
    write_video("output.mp4", video_frames, fps=25)
