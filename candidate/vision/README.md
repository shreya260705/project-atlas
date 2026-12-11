# Level 3 — Live Prompt-Driven Object Segmentation & Localization

## Architecture & Module Responsibilities
- **`candidate/vision/grounder.py`**:
  - `VisionGrounder`: Pluggable VLM/LLM adapter reading `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` from environment variables / `.env` (supports OpenAI-compatible and Gemini REST APIs, retries with exponential backoff, and offline heuristic fallback).
  - `AsyncGrounder`: Non-blocking `ThreadPoolExecutor(max_workers=1)` worker with sequence-ID stale-response rejection, duplicate-request prevention, periodic keyframe sampling, and `LOST` re-grounding.
- **`candidate/vision/segmenter_tracker.py`**:
  - `SegmenterTracker`: Initializes target appearance (HS histogram + GrabCut-refined ROI mask) from grounding proposals, propagates masks via fast local backprojection, and enforces `TRACKING | REACQUIRING | LOST` hysteresis.
  - `clean_mask` & `extract_mask_geometry`: Morphological open/close, connected-component selection, centroid (`cv2.moments`), normalized centroid, tight bbox, oriented bbox (`cv2.minAreaRect`), principal-axis angle $\theta \in (-90^\circ, 90^\circ]$, area, displacement, velocity, and EMA jitter filtering.
- **`candidate/vision/runner.py`**:
  - Unified `process_frame(frame, timestamp, description) -> result` API and CLI supporting `--video` and `--live` (camera index or frame directory).
  - Outputs `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.
- **`candidate/vision/test_and_benchmark.py`**: Automated tests (A–F) and CPU FPS benchmark (G).

## Installation & Setup
```bash
python -m pip install -r candidate/vision/requirements.txt
```
For live VLM/LLM evaluation, set environment variables (or copy `.env.example` to `.env`):
```bash
VISION_API_URL=https://api.openai.com/v1/chat/completions
VISION_API_KEY=<your-key>
VISION_MODEL=gpt-4o-mini
```
*(If `VISION_API_KEY` is unset, `VisionGrounder` automatically uses offline heuristic grounding.)*

## Usage
- **Video file:**
  ```bash
  python -m candidate.vision.runner --video sample.mp4 --prompt "the red coffee mug"
  ```
- **Webcam:**
  ```bash
  python -m candidate.vision.runner --live 0 --prompt "the person holding a backpack" --preview
  ```
- **Frame directory:**
  ```bash
  python -m candidate.vision.runner --live ./frames --prompt "the silver wrench"
  ```
- **Run Tests & CPU Benchmark:**
  ```bash
  python -m candidate.vision.test_and_benchmark
  ```

## Measured CPU Benchmark (`640x480`, 120 frames)
- **Average FPS:** `218.7 FPS` (target: `>= 15 FPS`)
- **Average Latency:** `4.57 ms`
- **p95 Latency:** `5.77 ms`

## Known Limitations
- Offline heuristic grounding relies on color/saturation cues; complex natural-language queries require a live VLM/LLM API key.
- Fast local backprojection assumes moderate appearance/lighting consistency between keyframes.
