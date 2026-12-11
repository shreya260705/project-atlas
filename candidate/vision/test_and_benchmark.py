"""
Automated verification suite (Tests A-F), sample output generation,
and CPU FPS benchmark (Test G) for Level 3.
Run with: python -m candidate.vision.test_and_benchmark
"""

from __future__ import annotations

import json
import os
import platform
import time

import cv2
import numpy as np

from .grounder import VisionGrounder
from .runner import VisionPipeline, run_stream
from .segmenter_tracker import SegmenterTracker, clean_mask, extract_mask_geometry


def _make_frame(w: int = 640, h: int = 480) -> np.ndarray:
    frame = np.full((h, w, 3), (40, 45, 50), dtype=np.uint8)
    return frame


def _draw_red_box(frame: np.ndarray, cx: int, cy: int, bw: int = 70, bh: int = 40, angle_deg: float = 0.0) -> None:
    rect = ((float(cx), float(cy)), (float(bw), float(bh)), float(angle_deg))
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(frame, [box], (20, 20, 220))  # BGR red


def test_a_mask_geometry() -> None:
    mask = np.zeros((480, 640), dtype=np.uint8)
    rect = ((320.0, 240.0), (120.0, 50.0), 35.0)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)

    geom = extract_mask_geometry(mask, timestamp_ms=0.0, ema_alpha=1.0)
    assert geom.centroid_px is not None
    assert abs(geom.centroid_px[0] - 320.0) < 1.5, f"cx={geom.centroid_px[0]}"
    assert abs(geom.centroid_px[1] - 240.0) < 1.5, f"cy={geom.centroid_px[1]}"
    assert abs(geom.area_px - 6000) < 250, f"area={geom.area_px}"
    assert geom.orientation_deg is not None
    assert abs(geom.orientation_deg - 35.0) < 2.5, f"angle={geom.orientation_deg}"
    print("[PASS] Test A — Mask Geometry (centroid, area, orientation)")


def test_b_morphological_cleaning() -> None:
    raw = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(raw, (200, 180), (280, 260), 255, -1)
    # Add isolated salt noise
    raw[10:13, 10:13] = 255
    raw[400:403, 500:503] = 255

    cleaned = clean_mask(raw, min_area_px=100)
    assert cv2.countNonZero(cleaned[0:50, 0:50]) == 0
    assert cv2.countNonZero(cleaned[390:420, 490:520]) == 0
    assert cv2.countNonZero(cleaned) > 5500
    print("[PASS] Test B — Morphological Cleaning & Component Selection")


def test_c_tracking() -> None:
    pipe = VisionPipeline(keyframe_interval_ms=5000.0)
    try:
        statuses = []
        centroids = []
        for i in range(12):
            f = _make_frame()
            _draw_red_box(f, 150 + i * 15, 240, 70, 40, 15.0)
            res = pipe.process_frame(f, i * 33.3, "the red coffee mug")
            if i == 0:
                time.sleep(0.05)  # allow initial offline grounding to complete
                res = pipe.process_frame(f, (i + 1) * 33.3, "the red coffee mug")
            statuses.append(res["status"])
            centroids.append(res["centroid_px"])
        assert "TRACKING" in statuses
        assert centroids[-1] is not None and centroids[-1][0] > 250
        print("[PASS] Test C — Moving Target Tracking")
    finally:
        pipe.close()


def test_d_object_absence() -> None:
    pipe = VisionPipeline(
        tracker=SegmenterTracker(lost_patience=2, reacquire_confirm_frames=1),
        keyframe_interval_ms=50.0,
    )
    try:
        seen_tracking = False
        seen_lost = False
        seen_reacquired = False

        # 1. Visible
        for i in range(5):
            f = _make_frame()
            _draw_red_box(f, 220 + i * 5, 240)
            res = pipe.process_frame(f, i * 40.0, "the red mug")
            if i == 0:
                time.sleep(0.05)
                res = pipe.process_frame(f, i * 40.0 + 10.0, "the red mug")
            if res["status"] == "TRACKING":
                seen_tracking = True

        # 2. Absent
        for i in range(5, 12):
            f = _make_frame()
            res = pipe.process_frame(f, i * 40.0, "the red mug")
            if res["status"] == "LOST":
                assert res["area_px"] == 0
                assert res["bbox"] is None
                assert res["centroid_px"] is None
                seen_lost = True

        # 3. Returning
        for i in range(12, 18):
            f = _make_frame()
            _draw_red_box(f, 350, 240)
            time.sleep(0.03)
            res = pipe.process_frame(f, i * 40.0, "the red mug")
            if seen_lost and res["status"] == "TRACKING":
                seen_reacquired = True

        assert seen_tracking and seen_lost and seen_reacquired, (
            f"tracking={seen_tracking}, lost={seen_lost}, reacquired={seen_reacquired}"
        )
        print("[PASS] Test D — Object Absence & Reacquisition (TRACKING -> LOST -> TRACKING)")
    finally:
        pipe.close()


def test_e_drift_and_teleport() -> None:
    tracker = SegmenterTracker(min_area_px=80, max_jump_px=100.0, lost_patience=1)
    f1 = _make_frame()
    _draw_red_box(f1, 150, 240)
    _, _, st1 = tracker.update(f1, 0.0, grounding_bbox=[110, 215, 80, 50], has_new_grounding=True)
    assert st1 == "TRACKING"

    # Sudden teleport 350 px away
    f2 = _make_frame()
    _draw_red_box(f2, 500, 240)
    _, geom2, st2 = tracker.update(f2, 33.3)
    assert st2 == "LOST" and geom2.area_px == 0
    print("[PASS] Test E — Drift & Teleport Rejection")


def test_f_async_api() -> None:
    def slow_mock(frame, desc):
        time.sleep(0.15)
        return {"found": True, "bbox": [260, 200, 80, 60], "confidence": 0.95}

    grounder = VisionGrounder(mock_fn=slow_mock)
    pipe = VisionPipeline(grounder=grounder, keyframe_interval_ms=5000.0)
    try:
        f = _make_frame()
        _draw_red_box(f, 300, 230)
        t0 = time.perf_counter()
        res0 = pipe.process_frame(f, 0.0, "the red box")
        dt0 = (time.perf_counter() - t0) * 1000.0
        assert dt0 < 50.0, f"process_frame blocked for {dt0:.1f} ms!"
        assert res0["status"] == "LOST"  # honest LOST while grounding is pending

        time.sleep(0.20)
        res1 = pipe.process_frame(f, 200.0, "the red box")
        assert res1["status"] == "TRACKING"
        print(f"[PASS] Test F — Async Non-Blocking API (frame 0 took {dt0:.2f} ms)")
    finally:
        pipe.close()


def test_g_fps_benchmark_and_sample_outputs() -> None:
    # 1. Generate sample annotated.mp4 & tracks.jsonl
    def sample_gen():
        for i in range(45):
            f = _make_frame(640, 480)
            if i < 20 or i >= 30:
                cx = 160 + i * 8
                _draw_red_box(f, min(cx, 560), 240, 75, 45, 20.0)
            if i == 0:
                time.sleep(0.03)
            yield f, i * 33.33

    records = run_stream(sample_gen(), prompt="the red coffee mug", output_dir="candidate/vision/out")
    assert len(records) == 45
    assert os.path.isfile("candidate/vision/out/tracks.jsonl")
    assert os.path.isfile("candidate/vision/out/annotated.mp4")

    # 2. Pure CPU FPS benchmark on 640x480
    pipe = VisionPipeline(keyframe_interval_ms=10000.0)
    try:
        f = _make_frame(640, 480)
        _draw_red_box(f, 320, 240, 80, 50, 15.0)
        pipe.process_frame(f, 0.0, "the red box")
        time.sleep(0.05)
        pipe.process_frame(f, 33.3, "the red box")

        latencies_ms = []
        n_frames = 120
        for i in range(n_frames):
            t0 = time.perf_counter()
            pipe.process_frame(f, (i + 2) * 33.3, "the red box")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = float(np.mean(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        avg_fps = 1000.0 / max(1e-6, avg_ms)
        assert avg_fps >= 15.0, f"FPS {avg_fps:.2f} < 15.0"
        print(
            f"[PASS] Test G — CPU FPS Benchmark (640x480, {n_frames} frames, "
            f"{platform.processor() or 'CPU'}): avg={avg_fps:.1f} FPS, "
            f"avg_lat={avg_ms:.2f} ms, p95_lat={p95_ms:.2f} ms"
        )
    finally:
        pipe.close()


if __name__ == "__main__":
    test_a_mask_geometry()
    test_b_morphological_cleaning()
    test_c_tracking()
    test_d_object_absence()
    test_e_drift_and_teleport()
    test_f_async_api()
    test_g_fps_benchmark_and_sample_outputs()
    print("\nALL LEVEL 3 TESTS PASSED.")
