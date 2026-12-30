"""Modular face quality assessment for player enrollment photographs.

All numeric cutoffs in QualityConfig are **provisional** baseline engineering
guards chosen for initial technical integration, NOT scientifically validated
or tournament-calibrated production thresholds. Threshold calibration requires
representative consented player enrollment and matchday evaluation data.
"""

from dataclasses import asdict, dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    """Configurable provisional face quality thresholds for enrollment."""

    # Minimum face size (pixels) before 112x112 SFace alignment upscaling degrades detail
    min_face_width_px: float = 64.0
    min_face_height_px: float = 64.0
    min_inter_eye_px: float = 20.0

    # Bounding-box shape and boundary clipping guards
    min_aspect_ratio: float = 0.45
    max_aspect_ratio: float = 1.35
    min_visible_box_ratio: float = 0.85

    # Blur check: Laplacian variance computed on a 112x112 grayscale face ROI
    min_laplacian_variance: float = 45.0

    # Brightness & exposure checks on the clipped grayscale face ROI (0-255 scale)
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    min_contrast_std: float = 18.0
    max_dark_clip_ratio: float = 0.50
    max_bright_clip_ratio: float = 0.45

    # Landmark-derived orientation & visibility guards (YuNet 5-point landmarks)
    max_roll_deg: float = 25.0
    max_yaw_asymmetry: float = 0.45
    min_pitch_ratio: float = 0.10
    max_pitch_ratio: float = 0.90
    landmark_box_margin_ratio: float = 0.15


@dataclass(frozen=True)
class FaceQualityResult:
    """Measurable quality diagnostics and pass/fail reason for a single detected face."""

    passed: bool
    reason_code: str
    detail: str
    bbox_width_px: float
    bbox_height_px: float
    visible_box_ratio: float
    inter_eye_px: float
    laplacian_variance: float
    mean_brightness: float
    contrast_std: float
    dark_clip_ratio: float
    bright_clip_ratio: float
    roll_deg: float
    yaw_asymmetry: float
    pitch_ratio: float
    landmarks_within_box: bool

    def to_dict(self) -> dict:
        return asdict(self)


def assess_face_quality(
    image_bgr: np.ndarray,
    face_row: np.ndarray,
    config: QualityConfig | None = None,
) -> FaceQualityResult:
    """Evaluate provisional geometric, blur, exposure, pose, and landmark visibility checks."""
    cfg = config or QualityConfig()
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
        raise ValueError("image_bgr must be a non-empty 3-channel BGR image.")

    row = np.asarray(face_row, dtype=np.float64).reshape(-1)
    if row.size < 15 or not np.isfinite(row[:15]).all():
        return FaceQualityResult(
            passed=False,
            reason_code="invalid_face_detection",
            detail="Face detection row has fewer than 15 elements or contains non-finite values.",
            bbox_width_px=0.0,
            bbox_height_px=0.0,
            visible_box_ratio=0.0,
            inter_eye_px=0.0,
            laplacian_variance=0.0,
            mean_brightness=0.0,
            contrast_std=0.0,
            dark_clip_ratio=0.0,
            bright_clip_ratio=0.0,
            roll_deg=0.0,
            yaw_asymmetry=0.0,
            pitch_ratio=0.0,
            landmarks_within_box=False,
        )

    img_h, img_w = image_bgr.shape[:2]
    x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
    if w <= 0.0 or h <= 0.0:
        return FaceQualityResult(
            passed=False,
            reason_code="invalid_face_dimensions",
            detail=f"Detected bounding box has non-positive size ({w:.1f}x{h:.1f}).",
            bbox_width_px=w,
            bbox_height_px=h,
            visible_box_ratio=0.0,
            inter_eye_px=0.0,
            laplacian_variance=0.0,
            mean_brightness=0.0,
            contrast_std=0.0,
            dark_clip_ratio=0.0,
            bright_clip_ratio=0.0,
            roll_deg=0.0,
            yaw_asymmetry=0.0,
            pitch_ratio=0.0,
            landmarks_within_box=False,
        )

    # Clipped ROI within image bounds
    ix1 = max(0, int(math.floor(x)))
    iy1 = max(0, int(math.floor(y)))
    ix2 = min(img_w, int(math.ceil(x + w)))
    iy2 = min(img_h, int(math.ceil(y + h)))
    inter_w = max(0.0, min(x + w, float(img_w)) - max(0.0, x))
    inter_h = max(0.0, min(y + h, float(img_h)) - max(0.0, y))
    visible_ratio = (inter_w * inter_h) / (w * h)
    aspect_ratio = w / h

    # YuNet 5-point landmarks: right eye, left eye, nose, right mouth corner, left mouth corner
    pts = [(float(row[4 + 2 * i]), float(row[5 + 2 * i])) for i in range(5)]
    re_x, re_y = pts[0]
    le_x, le_y = pts[1]
    nose_x, nose_y = pts[2]
    rm_y = pts[3][1]
    lm_y = pts[4][1]

    # Normalize eye order left-to-right so roll angle stays in [-90, 90]
    if le_x >= re_x:
        dx_eye, dy_eye = le_x - re_x, le_y - re_y
    else:
        dx_eye, dy_eye = re_x - le_x, re_y - le_y
    inter_eye_px = math.hypot(dx_eye, dy_eye)
    roll_deg = math.degrees(math.atan2(dy_eye, dx_eye)) if inter_eye_px > 1e-6 else 0.0

    # Horizontal yaw proxy: distance asymmetry from nose to the two eyes
    d_nose_re = abs(nose_x - re_x)
    d_nose_le = abs(le_x - nose_x)
    yaw_denom = d_nose_re + d_nose_le
    yaw_asymmetry = abs(d_nose_re - d_nose_le) / yaw_denom if yaw_denom > 1e-6 else 1.0

    # Vertical pitch proxy: normalized nose vertical location between eye line and mouth line
    eye_mid_y = 0.5 * (re_y + le_y)
    mouth_mid_y = 0.5 * (rm_y + lm_y)
    eye_to_mouth_y = mouth_mid_y - eye_mid_y
    pitch_ratio = ((nose_y - eye_mid_y) / eye_to_mouth_y) if eye_to_mouth_y > 1e-6 else -1.0

    margin_x = w * cfg.landmark_box_margin_ratio
    margin_y = h * cfg.landmark_box_margin_ratio
    landmarks_in_box = all(
        (x - margin_x) <= px <= (x + w + margin_x)
        and (y - margin_y) <= py <= (y + h + margin_y)
        for px, py in pts
    )

    if ix2 <= ix1 or iy2 <= iy1:
        return FaceQualityResult(
            passed=False,
            reason_code="face_partially_out_of_bounds",
            detail="Detected bounding box has zero overlap with image boundaries.",
            bbox_width_px=w,
            bbox_height_px=h,
            visible_box_ratio=visible_ratio,
            inter_eye_px=inter_eye_px,
            laplacian_variance=0.0,
            mean_brightness=0.0,
            contrast_std=0.0,
            dark_clip_ratio=0.0,
            bright_clip_ratio=0.0,
            roll_deg=roll_deg,
            yaw_asymmetry=yaw_asymmetry,
            pitch_ratio=pitch_ratio,
            landmarks_within_box=landmarks_in_box,
        )

    roi_gray = cv2.cvtColor(image_bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2GRAY)
    roi_112 = cv2.resize(roi_gray, (112, 112), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(roi_112, cv2.CV_64F).var())
    mean_bright = float(np.mean(roi_gray))
    contrast_std = float(np.std(roi_gray))
    dark_ratio = float(np.mean(roi_gray <= 15))
    bright_ratio = float(np.mean(roi_gray >= 245))

    failure_reason = None
    failure_detail = "All provisional enrollment quality checks passed."

    if visible_ratio < cfg.min_visible_box_ratio:
        failure_reason = "face_partially_out_of_bounds"
        failure_detail = f"Visible bounding-box ratio {visible_ratio:.2f} < {cfg.min_visible_box_ratio:.2f}."
    elif not (cfg.min_aspect_ratio <= aspect_ratio <= cfg.max_aspect_ratio):
        failure_reason = "invalid_face_aspect_ratio"
        failure_detail = f"Face aspect ratio {aspect_ratio:.2f} outside [{cfg.min_aspect_ratio:.2f}, {cfg.max_aspect_ratio:.2f}]."
    elif w < cfg.min_face_width_px or h < cfg.min_face_height_px or inter_eye_px < cfg.min_inter_eye_px:
        failure_reason = "face_too_small"
        failure_detail = (
            f"Face size {w:.1f}x{h:.1f}px (eye dist {inter_eye_px:.1f}px) below provisional "
            f"minimum ({cfg.min_face_width_px:.0f}x{cfg.min_face_height_px:.0f}px, eye {cfg.min_inter_eye_px:.0f}px)."
        )
    elif not landmarks_in_box:
        failure_reason = "landmarks_out_of_bounds_or_occluded"
        failure_detail = "One or more facial landmarks fall outside the expected bounding box."
    elif abs(roll_deg) > cfg.max_roll_deg:
        failure_reason = "excessive_head_roll"
        failure_detail = f"Head roll {roll_deg:.1f} deg exceeds +/-{cfg.max_roll_deg:.1f} deg."
    elif yaw_asymmetry > cfg.max_yaw_asymmetry:
        failure_reason = "excessive_head_yaw_or_profile"
        failure_detail = f"Horizontal nose/eye asymmetry {yaw_asymmetry:.2f} > {cfg.max_yaw_asymmetry:.2f}."
    elif not (cfg.min_pitch_ratio <= pitch_ratio <= cfg.max_pitch_ratio):
        failure_reason = "excessive_head_pitch"
        failure_detail = f"Vertical nose/eye-mouth ratio {pitch_ratio:.2f} outside [{cfg.min_pitch_ratio:.2f}, {cfg.max_pitch_ratio:.2f}]."
    elif mean_bright < cfg.min_brightness:
        failure_reason = "face_too_dark"
        failure_detail = f"Mean face brightness {mean_bright:.1f} < {cfg.min_brightness:.1f}."
    elif mean_bright > cfg.max_brightness or bright_ratio > cfg.max_bright_clip_ratio:
        failure_reason = "face_overexposed"
        failure_detail = (
            f"Face exposure too bright (mean={mean_bright:.1f}, bright_clip={bright_ratio:.2f})."
        )
    elif dark_ratio > cfg.max_dark_clip_ratio or contrast_std < cfg.min_contrast_std:
        failure_reason = "low_face_contrast"
        failure_detail = (
            f"Low face contrast/shadow clipping (std={contrast_std:.1f}, dark_clip={dark_ratio:.2f})."
        )
    elif lap_var < cfg.min_laplacian_variance:
        failure_reason = "face_too_blurry"
        failure_detail = f"Face blur Laplacian variance {lap_var:.1f} < {cfg.min_laplacian_variance:.1f}."

    return FaceQualityResult(
        passed=(failure_reason is None),
        reason_code="ok" if failure_reason is None else failure_reason,
        detail=failure_detail,
        bbox_width_px=w,
        bbox_height_px=h,
        visible_box_ratio=visible_ratio,
        inter_eye_px=inter_eye_px,
        laplacian_variance=lap_var,
        mean_brightness=mean_bright,
        contrast_std=contrast_std,
        dark_clip_ratio=dark_ratio,
        bright_clip_ratio=bright_ratio,
        roll_deg=roll_deg,
        yaw_asymmetry=yaw_asymmetry,
        pitch_ratio=pitch_ratio,
        landmarks_within_box=landmarks_in_box,
    )
