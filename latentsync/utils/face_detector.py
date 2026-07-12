from insightface.app import FaceAnalysis
import numpy as np
import torch

INSIGHTFACE_DETECT_SIZE = 1024


def is_face_bbox_usable(bbox, frame_size, min_size=(16, 20), min_relative_size=(0.005, 0.01)):
    frame_h, frame_w = frame_size
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        return False
    if width / height > 1.5 or width / height < 0.2:
        return False
    if width >= min_size[0] and height >= min_size[1]:
        return True
    return (width / max(frame_w, 1)) >= min_relative_size[0] and (height / max(frame_h, 1)) >= min_relative_size[1]


def expand_bbox_for_small_face(bbox, frame_size, face_scale, base_expand=0.08, small_face_threshold=0.04):
    frame_h, frame_w = frame_size
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1

    small_face_boost = max(0.0, (small_face_threshold - face_scale) / max(small_face_threshold, 1e-6))
    side_expand = base_expand + small_face_boost * 0.18
    top_expand = base_expand * 0.6 + small_face_boost * 0.08
    bottom_expand = base_expand * 1.4 + small_face_boost * 0.28

    x1 -= int(round(width * side_expand))
    x2 += int(round(width * side_expand))
    y1 -= int(round(height * top_expand))
    y2 += int(round(height * bottom_expand))

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame_w, x2)
    y2 = min(frame_h, y2)
    return x1, y1, x2, y2


class FaceDetector:
    def __init__(self, device="cuda"):
        self.app = FaceAnalysis(
            allowed_modules=["detection", "landmark_2d_106"],
            root="checkpoints/auxiliary",
            providers=["CUDAExecutionProvider"],
        )
        self.app.prepare(ctx_id=cuda_to_int(device), det_size=(INSIGHTFACE_DETECT_SIZE, INSIGHTFACE_DETECT_SIZE))

    def __call__(self, frame, threshold=0.1):
        f_h, f_w, _ = frame.shape

        faces = self.app.get(frame)

        get_face_store = None
        max_size = 0

        if len(faces) == 0:
            return None, None
        else:
            for face in faces:
                bbox = face.bbox.astype(np.int_).tolist()
                if not is_face_bbox_usable(bbox, (f_h, f_w)):
                    continue
                if face.det_score < threshold:
                    continue
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                size_now = w * h

                if size_now > max_size:
                    max_size = size_now
                    get_face_store = face

        if get_face_store is None:
            return None, None
        else:
            face = get_face_store
            lmk = np.round(face.landmark_2d_106).astype(np.int_)

            halk_face_coord = np.mean([lmk[74], lmk[73]], axis=0)

            sub_lmk = lmk[LMK_ADAPT_ORIGIN_ORDER]
            halk_face_dist = np.max(sub_lmk[:, 1]) - halk_face_coord[1]
            upper_bond = halk_face_coord[1] - halk_face_dist

            x1, y1, x2, y2 = (np.min(sub_lmk[:, 0]), int(upper_bond), np.max(sub_lmk[:, 0]), np.max(sub_lmk[:, 1]))

            if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
                x1, y1, x2, y2 = face.bbox.astype(np.int_).tolist()

            face_scale = ((x2 - x1) * (y2 - y1)) / max(float(f_h * f_w), 1.0)
            x1, y1, x2, y2 = expand_bbox_for_small_face((x1, y1, x2, y2), (f_h, f_w), face_scale)

            return (x1, y1, x2, y2), lmk


def cuda_to_int(cuda_str: str) -> int:
    """
    Convert the string with format "cuda:X" to integer X.
    """
    if cuda_str == "cuda":
        return 0
    device = torch.device(cuda_str)
    if device.type != "cuda":
        raise ValueError(f"Device type must be 'cuda', got: {device.type}")
    return device.index


LMK_ADAPT_ORIGIN_ORDER = [
    1,
    10,
    12,
    14,
    16,
    3,
    5,
    7,
    0,
    23,
    21,
    19,
    32,
    30,
    28,
    26,
    17,
    43,
    48,
    49,
    51,
    50,
    102,
    103,
    104,
    105,
    101,
    73,
    74,
    86,
]
