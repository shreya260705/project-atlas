"""
Fast local segmentation, morphological mask cleaning, spatial geometry extraction,
and temporal state machine (TRACKING / REACQUIRING / LOST) for Level 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class MaskGeometry:
    area_px: int
    area_pct: float
    centroid_px: Optional[list[float]]
    centroid_norm: Optional[list[float]]
    bbox: Optional[list[int]]  # [x, y, w, h]
    oriented_bbox: Optional[list[list[float]]]  # 4 [x, y] corners
    orientation_deg: Optional[float]  # principal-axis angle in (-90, 90] deg
    displacement: float
    velocity: list[float]  # [vx, vy] in px/s


def clean_mask(
    raw_mask: np.ndarray,
    prev_centroid: Optional[tuple[float, float]] = None,
    min_area_px: int = 60,
    max_jump_px: Optional[float] = None,
    kernel_size: int = 5,
) -> np.ndarray:
    """
    Applies morphological opening & closing, removes small noise, and selects
    the best connected component using area and spatial continuity.
    """
    if raw_mask is None or raw_mask.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    binary = (raw_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(binary)

    best_label = -1
    best_score = -1.0

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue

        cx, cy = float(centroids[label][0]), float(centroids[label][1])
        if prev_centroid is not None and max_jump_px is not None:
            dist = math.hypot(cx - prev_centroid[0], cy - prev_centroid[1])
            if dist > max_jump_px:
                continue
            score = float(area) / (1.0 + 0.05 * dist)
        else:
            score = float(area)

        if score > best_score:
            best_score = score
            best_label = label

    if best_label < 0:
        return np.zeros_like(binary)

    out = np.zeros_like(binary)
    out[labels == best_label] = 255
    return out


def extract_mask_geometry(
    mask: np.ndarray,
    prev_centroid: Optional[tuple[float, float]] = None,
    prev_timestamp_ms: Optional[float] = None,
    timestamp_ms: float = 0.0,
    ema_alpha: float = 0.65,
) -> MaskGeometry:
    """
    Computes exact spatial geometry directly from the cleaned binary mask.
    Coordinate convention: (0, 0) at top-left, +X right, +Y down.
    Orientation convention: principal-axis angle in (-90, 90] degrees.
    """
    h, w = mask.shape[:2]
    total_px = max(1, h * w)
    area_px = int(cv2.countNonZero(mask))

    if area_px == 0:
        return MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            oriented_bbox=None,
            orientation_deg=None,
            displacement=0.0,
            velocity=[0.0, 0.0],
        )

    m = cv2.moments(mask, binaryImage=True)
    m00 = m["m00"]
    if m00 <= 1e-6:
        return MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            oriented_bbox=None,
            orientation_deg=None,
            displacement=0.0,
            velocity=[0.0, 0.0],
        )

    raw_cx = m["m10"] / m00
    raw_cy = m["m01"] / m00

    # Jitter filtering (EMA) when tracking continuously
    if prev_centroid is not None and 0.0 < ema_alpha < 1.0:
        cx = ema_alpha * raw_cx + (1.0 - ema_alpha) * prev_centroid[0]
        cy = ema_alpha * raw_cy + (1.0 - ema_alpha) * prev_centroid[1]
    else:
        cx, cy = raw_cx, raw_cy

    # Principal-axis angle from central moments
    mu20 = m["mu20"] / m00
    mu02 = m["mu02"] / m00
    mu11 = m["mu11"] / m00
    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        orientation_deg = 0.0
    else:
        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        orientation_deg = math.degrees(theta_rad)
        if orientation_deg <= -90.0:
            orientation_deg += 180.0
        elif orientation_deg > 90.0:
            orientation_deg -= 180.0

    # Tight axis-aligned bounding box & oriented bounding box from contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(largest)
        rect = cv2.minAreaRect(largest)
        box_pts = cv2.boxPoints(rect)
        oriented_bbox = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in box_pts]
    else:
        ys, xs = np.where(mask > 0)
        bx, by = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - bx + 1), int(ys.max() - by + 1)
        oriented_bbox = None

    displacement = 0.0
    velocity = [0.0, 0.0]
    if prev_centroid is not None:
        dx = cx - prev_centroid[0]
        dy = cy - prev_centroid[1]
        displacement = math.hypot(dx, dy)
        if prev_timestamp_ms is not None and timestamp_ms > prev_timestamp_ms:
            dt_s = (timestamp_ms - prev_timestamp_ms) / 1000.0
            velocity = [round(dx / dt_s, 2), round(dy / dt_s, 2)]

    return MaskGeometry(
        area_px=area_px,
        area_pct=round(100.0 * area_px / total_px, 4),
        centroid_px=[round(cx, 2), round(cy, 2)],
        centroid_norm=[round(cx / w, 5), round(cy / h, 5)],
        bbox=[int(bx), int(by), int(bw), int(bh)],
        oriented_bbox=oriented_bbox,
        orientation_deg=round(orientation_deg, 2),
        displacement=round(displacement, 2),
        velocity=velocity,
    )


class SegmenterTracker:
    """
    High-FPS local segmentation & tracking engine with state machine:
    TRACKING | REACQUIRING | LOST.
    """

    def __init__(
        self,
        min_area_px: int = 80,
        max_jump_px: float = 140.0,
        lost_patience: int = 3,
        reacquire_confirm_frames: int = 1,
    ) -> None:
        self.min_area_px = min_area_px
        self.max_jump_px = max_jump_px
        self.lost_patience = lost_patience
        self.reacquire_confirm_frames = reacquire_confirm_frames

        self.status: str = "LOST"
        self._hist: Optional[np.ndarray] = None
        self._prev_centroid: Optional[tuple[float, float]] = None
        self._prev_bbox: Optional[list[int]] = None
        self._prev_area: Optional[int] = None
        self._prev_timestamp_ms: Optional[float] = None
        self._miss_count: int = 0
        self._hit_count: int = 0

    def initialize_from_bbox(self, frame: np.ndarray, bbox: list[int]) -> np.ndarray:
        """
        Initializes target appearance model (HS histogram) and binary mask
        from a grounding bounding box using GrabCut on a padded ROI.
        """
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        x = max(0, min(w - 2, x))
        y = max(0, min(h - 2, y))
        bw = max(2, min(w - x, bw))
        bh = max(2, min(h - y, bh))

        # Fast GrabCut on downscaled ROI if ROI is large
        pad = 12
        rx0 = max(0, x - pad)
        ry0 = max(0, y - pad)
        rx1 = min(w, x + bw + pad)
        ry1 = min(h, y + bh + pad)
        roi = frame[ry0:ry1, rx0:rx1]

        gc_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        rect = (x - rx0, y - ry0, bw, bh)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc_mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
            fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(
                np.uint8
            )
        except cv2.error:
            fg = np.zeros(roi.shape[:2], dtype=np.uint8)
            fg[y - ry0 : y - ry0 + bh, x - rx0 : x - rx0 + bw] = 255

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry0:ry1, rx0:rx1] = fg
        cleaned = clean_mask(full_mask, min_area_px=self.min_area_px)

        if cv2.countNonZero(cleaned) == 0:
            # Fallback to central 60% of bbox for histogram initialization
            cleaned[
                y + bh // 5 : y + 4 * bh // 5,
                x + bw // 5 : x + 4 * bw // 5,
            ] = 255

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], cleaned, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self._hist = hist
        self._prev_bbox = [x, y, bw, bh]
        self._hit_count = 1
        self._miss_count = 0
        self.status = "REACQUIRING"
        return cleaned

    def update(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        grounding_bbox: Optional[list[int]] = None,
        has_new_grounding: bool = False,
    ) -> tuple[np.ndarray, MaskGeometry, str]:
        """
        Propagates segmentation mask, updates state machine, and returns
        (cleaned_mask, geometry, status).
        """
        h, w = frame.shape[:2]

        if has_new_grounding:
            if grounding_bbox is not None:
                init_mask = self.initialize_from_bbox(frame, grounding_bbox)
                geom = extract_mask_geometry(
                    init_mask,
                    prev_centroid=self._prev_centroid,
                    prev_timestamp_ms=self._prev_timestamp_ms,
                    timestamp_ms=timestamp_ms,
                )
                if geom.area_px >= self.min_area_px and geom.centroid_px is not None:
                    self._prev_centroid = (geom.centroid_px[0], geom.centroid_px[1])
                    self._prev_bbox = geom.bbox
                    self._prev_area = geom.area_px
                    self._prev_timestamp_ms = timestamp_ms
                    self.status = "TRACKING"
                    return init_mask, geom, self.status
            else:
                # Grounder explicitly reported object absent
                if self.status != "TRACKING":
                    self._reset_to_lost()
                    return self._empty_result(h, w, timestamp_ms)

        if self._hist is None:
            self._reset_to_lost()
            return self._empty_result(h, w, timestamp_ms)

        # Fast local backprojection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if self._prev_bbox is not None and self.status == "TRACKING":
            bx, by, bw, bh = self._prev_bbox
            pad_x = max(60, bw)
            pad_y = max(60, bh)
            rx0 = max(0, bx - pad_x)
            ry0 = max(0, by - pad_y)
            rx1 = min(w, bx + bw + pad_x)
            ry1 = min(h, by + bh + pad_y)
            bp_roi = cv2.calcBackProject([hsv[ry0:ry1, rx0:rx1]], [0, 1], self._hist, [0, 180, 0, 256], 1)
            _, thresh_roi = cv2.threshold(bp_roi, 45, 255, cv2.THRESH_BINARY)
            raw_mask = np.zeros((h, w), dtype=np.uint8)
            raw_mask[ry0:ry1, rx0:rx1] = thresh_roi
        else:
            bp = cv2.calcBackProject([hsv], [0, 1], self._hist, [0, 180, 0, 256], 1)
            _, raw_mask = cv2.threshold(bp, 45, 255, cv2.THRESH_BINARY)

        cleaned = clean_mask(
            raw_mask,
            prev_centroid=self._prev_centroid if self.status == "TRACKING" else None,
            min_area_px=self.min_area_px,
            max_jump_px=self.max_jump_px if self.status == "TRACKING" else None,
        )

        area_px = int(cv2.countNonZero(cleaned))

        # Check for area collapse/spike (drift/occlusion)
        area_valid = area_px >= self.min_area_px
        if area_valid and self._prev_area is not None and self.status == "TRACKING":
            ratio = area_px / max(1, self._prev_area)
            if ratio < 0.15 or ratio > 5.0:
                area_valid = False

        if not area_valid:
            self._miss_count += 1
            self._hit_count = 0
            if self._miss_count >= self.lost_patience:
                self._reset_to_lost()
            else:
                self.status = "REACQUIRING"
            return self._empty_result(h, w, timestamp_ms)

        geom = extract_mask_geometry(
            cleaned,
            prev_centroid=self._prev_centroid,
            prev_timestamp_ms=self._prev_timestamp_ms,
            timestamp_ms=timestamp_ms,
        )

        self._miss_count = 0
        self._hit_count += 1
        if self._hit_count >= self.reacquire_confirm_frames:
            self.status = "TRACKING"
        else:
            self.status = "REACQUIRING"

        if geom.centroid_px is not None:
            self._prev_centroid = (geom.centroid_px[0], geom.centroid_px[1])
        self._prev_bbox = geom.bbox
        self._prev_area = geom.area_px
        self._prev_timestamp_ms = timestamp_ms

        return cleaned, geom, self.status

    def _reset_to_lost(self) -> None:
        self.status = "LOST"
        self._prev_centroid = None
        self._prev_bbox = None
        self._prev_area = None
        self._hit_count = 0

    @staticmethod
    def _empty_result(h: int, w: int, timestamp_ms: float) -> tuple[np.ndarray, MaskGeometry, str]:
        empty_mask = np.zeros((h, w), dtype=np.uint8)
        empty_geom = MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            oriented_bbox=None,
            orientation_deg=None,
            displacement=0.0,
            velocity=[0.0, 0.0],
        )
        return empty_mask, empty_geom, "LOST"
