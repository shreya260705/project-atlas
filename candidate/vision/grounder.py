"""
Pluggable semantic grounding adapter (VisionGrounder) and non-blocking
asynchronous worker (AsyncGrounder) for Level 3.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2
import numpy as np


@dataclass
class GroundingResult:
    description: str
    bbox: Optional[list[int]]  # [x, y, w, h] in pixels, or None if absent
    confidence: float
    timestamp_ms: float
    seq_id: int
    source: str = "offline"
    segmentation: Optional[list[list[int]]] = None


def _load_dotenv_if_present(dotenv_path: str = ".env") -> None:
    if not os.path.isfile(dotenv_path):
        return
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


class VisionGrounder:
    """
    Pluggable VLM/LLM grounding adapter.
    Reads VISION_API_URL, VISION_API_KEY, and VISION_MODEL from environment variables.
    Falls back to offline heuristic grounding when no API key is configured.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 10.0,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        mock_fn: Optional[Callable[[np.ndarray, str], Optional[dict[str, Any]]]] = None,
    ) -> None:
        _load_dotenv_if_present(os.path.join(os.path.dirname(__file__), ".env"))
        self.api_url = (api_url or os.environ.get("VISION_API_URL", "")).strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY", "")).strip()
        self.model = (model or os.environ.get("VISION_MODEL", "gpt-4o-mini")).strip()
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.mock_fn = mock_fn

    @property
    def is_online(self) -> bool:
        return bool(self.api_url and self.api_key and self.mock_fn is None)

    def ground(
        self,
        frame: np.ndarray,
        description: str,
        timestamp_ms: float = 0.0,
        seq_id: int = 0,
    ) -> GroundingResult:
        if self.mock_fn is not None:
            raw = self.mock_fn(frame, description)
            return self._parse_result(raw, description, timestamp_ms, seq_id, source="mock")

        if not self.is_online:
            return self._offline_ground(frame, description, timestamp_ms, seq_id)

        return self._online_ground(frame, description, timestamp_ms, seq_id)

    def _encode_jpeg_b64(self, frame: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _build_prompt(self, description: str, width: int, height: int) -> str:
        return (
            f"Locate the object described as: '{description}' in this {width}x{height} image. "
            "Respond ONLY with valid JSON: "
            '{"found": true|false, "bbox": [x, y, w, h], "confidence": 0.0-1.0} '
            "where bbox is integer pixel coordinates [x, y, width, height]."
        )

    def _online_ground(
        self,
        frame: np.ndarray,
        description: str,
        timestamp_ms: float,
        seq_id: int,
    ) -> GroundingResult:
        h, w = frame.shape[:2]
        b64 = self._encode_jpeg_b64(frame)
        prompt = self._build_prompt(description, w, h)

        is_gemini = "generativelanguage.googleapis.com" in self.api_url.lower()
        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ]
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    }
                ],
                "max_tokens": 200,
                "temperature": 0.0,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        data = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text = self._extract_text_from_api(body, is_gemini=is_gemini)
                parsed = _extract_json_object(text)
                return self._parse_result(parsed, description, timestamp_ms, seq_id, source="api")
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.backoff_s * (2**attempt))

        return GroundingResult(
            description=description,
            bbox=None,
            confidence=0.0,
            timestamp_ms=timestamp_ms,
            seq_id=seq_id,
            source=f"api_error:{type(last_err).__name__}",
        )

    @staticmethod
    def _extract_text_from_api(body: dict[str, Any], is_gemini: bool) -> str:
        if is_gemini:
            candidates = body.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    return str(parts[0].get("text", ""))
            return ""
        choices = body.get("choices", [])
        if choices:
            return str(choices[0].get("message", {}).get("content", ""))
        return ""

    @staticmethod
    def _parse_result(
        parsed: Optional[dict[str, Any]],
        description: str,
        timestamp_ms: float,
        seq_id: int,
        source: str,
    ) -> GroundingResult:
        if not isinstance(parsed, dict) or not parsed.get("found", True):
            return GroundingResult(
                description=description,
                bbox=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                seq_id=seq_id,
                source=source,
            )
        bbox = parsed.get("bbox")
        if (
            not isinstance(bbox, (list, tuple))
            or len(bbox) != 4
            or any(not isinstance(v, (int, float)) for v in bbox)
        ):
            return GroundingResult(
                description=description,
                bbox=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                seq_id=seq_id,
                source=source,
            )
        x, y, w, h = [int(round(v)) for v in bbox]
        if w <= 2 or h <= 2:
            return GroundingResult(
                description=description,
                bbox=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                seq_id=seq_id,
                source=source,
            )
        conf = float(parsed.get("confidence", 0.85))
        return GroundingResult(
            description=description,
            bbox=[x, y, w, h],
            confidence=max(0.0, min(1.0, conf)),
            timestamp_ms=timestamp_ms,
            seq_id=seq_id,
            source=source,
            segmentation=parsed.get("segmentation"),
        )

    def _offline_ground(
        self,
        frame: np.ndarray,
        description: str,
        timestamp_ms: float,
        seq_id: int,
    ) -> GroundingResult:
        """
        Deterministic offline heuristic grounder for development/testing without API keys.
        Uses prompt color keywords (red/green/blue/yellow/white/dark) or salient foreground.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        desc = description.lower()

        if "red" in desc:
            m1 = cv2.inRange(hsv, np.array([0, 90, 60]), np.array([12, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([168, 90, 60]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        elif "green" in desc:
            mask = cv2.inRange(hsv, np.array([35, 70, 50]), np.array([85, 255, 255]))
        elif "blue" in desc:
            mask = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))
        elif "yellow" in desc:
            mask = cv2.inRange(hsv, np.array([18, 80, 80]), np.array([35, 255, 255]))
        else:
            # Salient foreground via saturation + value contrast
            s_chan = hsv[:, :, 1]
            _, mask = cv2.threshold(s_chan, 60, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return GroundingResult(
                description=description,
                bbox=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                seq_id=seq_id,
                source="offline",
            )

        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas)) + 1
        area = int(stats[best_idx, cv2.CC_STAT_AREA])
        if area < 50:
            return GroundingResult(
                description=description,
                bbox=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                seq_id=seq_id,
                source="offline",
            )

        x = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y = int(stats[best_idx, cv2.CC_STAT_TOP])
        w = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        return GroundingResult(
            description=description,
            bbox=[x, y, w, h],
            confidence=0.90,
            timestamp_ms=timestamp_ms,
            seq_id=seq_id,
            source="offline",
        )


class AsyncGrounder:
    """
    Non-blocking background grounding manager.
    Prevents duplicate concurrent requests and rejects stale responses.
    """

    def __init__(self, grounder: VisionGrounder, keyframe_interval_ms: float = 2000.0) -> None:
        self.grounder = grounder
        self.keyframe_interval_ms = keyframe_interval_ms
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm_grounder")
        self._lock = threading.Lock()
        self._in_flight = False
        self._latest_seq_issued = 0
        self._latest_seq_applied = 0
        self._last_request_ms: Optional[float] = None
        self._latest_result: Optional[GroundingResult] = None
        self._pending_new = False

    def should_request(self, timestamp_ms: float, force: bool = False) -> bool:
        with self._lock:
            if self._in_flight:
                return False
            if force or self._last_request_ms is None:
                return True
            return (timestamp_ms - self._last_request_ms) >= self.keyframe_interval_ms

    def submit(self, frame: np.ndarray, description: str, timestamp_ms: float) -> bool:
        with self._lock:
            if self._in_flight:
                return False
            self._in_flight = True
            self._latest_seq_issued += 1
            seq_id = self._latest_seq_issued
            self._last_request_ms = timestamp_ms
            frame_copy = frame.copy()

        self._executor.submit(self._worker, frame_copy, description, timestamp_ms, seq_id)
        return True

    def _worker(
        self, frame: np.ndarray, description: str, timestamp_ms: float, seq_id: int
    ) -> None:
        try:
            res = self.grounder.ground(frame, description, timestamp_ms=timestamp_ms, seq_id=seq_id)
        except Exception as e:
            res = GroundingResult(
                description=description,
                bbox=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                seq_id=seq_id,
                source=f"worker_error:{type(e).__name__}",
            )
        with self._lock:
            if seq_id >= self._latest_seq_applied:
                self._latest_seq_applied = seq_id
                self._latest_result = res
                self._pending_new = True
            self._in_flight = False

    def poll_latest(self) -> tuple[Optional[GroundingResult], bool]:
        """Returns (latest_result, is_new_since_last_poll)."""
        with self._lock:
            is_new = self._pending_new
            self._pending_new = False
            return self._latest_result, is_new

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
