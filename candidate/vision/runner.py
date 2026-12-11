"""
Unified VisionPipeline, `process_frame(frame, timestamp, description) -> result` API,
dual-input CLI runner (--video / --live), and visualization/JSONL output.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .grounder import AsyncGrounder, VisionGrounder
from .segmenter_tracker import SegmenterTracker


class VisionPipeline:
    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        tracker: Optional[SegmenterTracker] = None,
        keyframe_interval_ms: float = 2000.0,
    ) -> None:
        self.grounder = grounder or VisionGrounder()
        self.async_grounder = AsyncGrounder(self.grounder, keyframe_interval_ms=keyframe_interval_ms)
        self.tracker = tracker or SegmenterTracker()
        self.frame_idx = 0
        self._last_wall_time = time.perf_counter()

    def process_frame(
        self, frame: np.ndarray, timestamp: float, description: str
    ) -> dict[str, Any]:
        """
        Core unified frame-processing API.
        `timestamp` is in milliseconds (ms).
        """
        t0 = time.perf_counter()
        timestamp_ms = float(timestamp)

        # Trigger non-blocking grounding on startup, periodic keyframes, or LOST
        force_ground = self.tracker.status == "LOST"
        if self.async_grounder.should_request(timestamp_ms, force=force_ground):
            self.async_grounder.submit(frame, description, timestamp_ms)

        latest_g, is_new_g = self.async_grounder.poll_latest()
        g_bbox = latest_g.bbox if latest_g is not None else None

        mask, geom, status = self.tracker.update(
            frame,
            timestamp_ms=timestamp_ms,
            grounding_bbox=g_bbox,
            has_new_grounding=is_new_g,
        )

        vlm_sync_age_ms = (
            round(max(0.0, timestamp_ms - latest_g.timestamp_ms), 2)
            if latest_g is not None
            else None
        )

        t1 = time.perf_counter()
        dt = max(1e-6, t1 - t0)
        fps_instant = round(1.0 / dt, 2)

        result = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": status,
            "centroid_px": geom.centroid_px,
            "centroid_norm": geom.centroid_norm,
            "bbox": geom.bbox,
            "oriented_bbox": geom.oriented_bbox,
            "orientation_deg": geom.orientation_deg,
            "area_px": geom.area_px,
            "area_pct": geom.area_pct,
            "displacement": geom.displacement,
            "velocity": geom.velocity,
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
            "mask": mask,
        }
        self.frame_idx += 1
        return result

    def close(self) -> None:
        self.async_grounder.shutdown()


_DEFAULT_PIPELINE: Optional[VisionPipeline] = None


def process_frame(frame: np.ndarray, timestamp: float, description: str) -> dict[str, Any]:
    """Module-level unified API: process_frame(frame, timestamp, description) -> result."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = VisionPipeline()
    return _DEFAULT_PIPELINE.process_frame(frame, timestamp, description)


def draw_overlay(frame: np.ndarray, result: dict[str, Any], prompt: str) -> np.ndarray:
    """Draws mask, contour, centroid crosshair, orientation arrow, bbox, prompt, state, and FPS."""
    vis = frame.copy()
    status = result["status"]
    mask = result.get("mask")

    if status != "LOST" and mask is not None and cv2.countNonZero(mask) > 0:
        # Semi-transparent green/cyan mask overlay
        overlay = vis.copy()
        overlay[mask > 0] = (0, 220, 120)
        cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)

        # Cleaned object contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)

        # Tight bounding box
        bbox = result.get("bbox")
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 180, 0), 2)

        # Centroid crosshair & principal-axis orientation arrow
        centroid = result.get("centroid_px")
        if centroid is not None:
            cx, cy = int(round(centroid[0])), int(round(centroid[1]))
            cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            angle = result.get("orientation_deg")
            if angle is not None:
                rad = math.radians(angle)
                ex = int(round(cx + 40 * math.cos(rad)))
                ey = int(round(cy + 40 * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 0, 255), 2, tipLength=0.3)

    # HUD: State badge, FPS, Prompt
    color = (0, 200, 0) if status == "TRACKING" else ((0, 180, 255) if status == "REACQUIRING" else (0, 0, 255))
    cv2.rectangle(vis, (8, 8), (620, 68), (20, 20, 20), -1)
    cv2.putText(
        vis,
        f"STATE: {status} | FPS: {result['fps_instant']:.1f} | Area: {result['area_px']} px",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )
    cv2.putText(
        vis,
        f"Prompt: {prompt[:65]}",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
    )
    return vis


def _serialize_track_record(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k != "mask"}


def run_stream(
    frames_iter: Any,
    prompt: str,
    output_dir: str = "candidate/vision/out",
    fps_out: float = 20.0,
    preview: bool = False,
    pipeline: Optional[VisionPipeline] = None,
) -> list[dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    tracks_path = os.path.join(output_dir, "tracks.jsonl")
    video_path = os.path.join(output_dir, "annotated.mp4")

    pipe = pipeline or VisionPipeline()
    writer: Optional[cv2.VideoWriter] = None
    records: list[dict[str, Any]] = []

    try:
        with open(tracks_path, "w", encoding="utf-8") as jf:
            for frame, ts_ms in frames_iter:
                if frame is None:
                    continue
                res = pipe.process_frame(frame, ts_ms, prompt)
                rec = _serialize_track_record(res)
                records.append(rec)
                jf.write(json.dumps(rec) + "\n")

                vis = draw_overlay(frame, res, prompt)
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(video_path, fourcc, fps_out, (w, h))
                writer.write(vis)

                if preview:
                    cv2.imshow("ATLAS Level 3 Vision", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
        if pipeline is None:
            pipe.close()

    return records


def _video_frame_generator(video_path: str, sample_step: int = 1):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % sample_step == 0:
                ts_ms = (idx / fps) * 1000.0
                yield frame, ts_ms
            idx += 1
    finally:
        cap.release()


def _live_frame_generator(live_source: str, sample_step: int = 1, max_frames: Optional[int] = None):
    if os.path.isdir(live_source):
        files = sorted(
            f
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
            for f in glob.glob(os.path.join(live_source, ext))
        )
        for i, path in enumerate(files):
            if max_frames is not None and i >= max_frames:
                break
            if i % sample_step == 0:
                frame = cv2.imread(path)
                yield frame, i * 33.33
    else:
        cam_idx = int(live_source) if live_source.isdigit() else live_source
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open live source: {live_source}")
        idx = 0
        t_start = time.perf_counter()
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % sample_step == 0:
                    ts_ms = (time.perf_counter() - t_start) * 1000.0
                    yield frame, ts_ms
                idx += 1
        finally:
            cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="ATLAS Level 3 Prompt-Driven Vision Runner")
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to input video file")
    group.add_argument("--live", help="Camera index (e.g. 0) or frame directory")
    parser.add_argument("--output-dir", default="candidate/vision/out", help="Output directory")
    parser.add_argument("--sample-step", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--preview", action="store_true", help="Show live OpenCV preview window")
    args = parser.parse_args()

    if args.video:
        gen = _video_frame_generator(args.video, sample_step=args.sample_step)
    else:
        gen = _live_frame_generator(
            args.live, sample_step=args.sample_step, max_frames=args.max_frames
        )

    records = run_stream(
        gen,
        prompt=args.prompt,
        output_dir=args.output_dir,
        preview=args.preview,
    )
    print(f"Processed {len(records)} frames -> {args.output_dir}/tracks.jsonl & annotated.mp4")


if __name__ == "__main__":
    main()
