# Level 3 Engineering Answers

1. **Hybrid Architecture & Sampling Rate**:
   I decoupled slow VLM/LLM semantic grounding from the frame loop using `AsyncGrounder` (`ThreadPoolExecutor(max_workers=1)` in `candidate/vision/grounder.py`) with sequence-ID stale-response rejection and duplicate-request prevention, while `SegmenterTracker` runs fast local HS-histogram backprojection per frame. On a 640×480 CPU benchmark (`120` frames), the pipeline measured **218.7 FPS** average with **4.57 ms** average latency and **5.77 ms** p95 latency.

2. **Mask Image Processing**:
   Every frame's binary mask is cleaned via morphological opening/closing and connected-component selection (`clean_mask` in `candidate/vision/segmenter_tracker.py`). From the cleaned mask, `extract_mask_geometry` computes centroid (`cv2.moments`), normalized centroid, tight bbox, oriented bbox (`cv2.minAreaRect`), principal-axis angle $\theta \in (-90^\circ, 90^\circ]$, area (`px` and `%`), timestamped velocity, and EMA jitter filtering, verified against a synthetic rotated rectangle (`35.0°`) in Test A.

3. **Failure & Re-Acquisition Handling**:
   `SegmenterTracker` rejects sudden teleports (`max_jump_px`) and area collapses/spikes (`< 0.15x` or `> 5.0x`), transitioning through `REACQUIRING` to `LOST` after `lost_patience` misses. When `LOST`, it outputs `area_px = 0`, `area_pct = 0.0`, and `None` for `bbox`, `centroid_px`, and `orientation_deg` (no fabricated masks), and `VisionPipeline` triggers `AsyncGrounder` to re-acquire cleanly when the object returns (verified in Test D).

4. **Live API Readiness**:
   The evaluator can set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` in the environment (or `candidate/vision/.env` from `.env.example`) and run `python -m candidate.vision.runner --video <file> --prompt "<text>"` or `--live <0|dir>` with zero code edits. A remaining limitation is that severe lighting shifts or similarly colored distractors between VLM keyframes can challenge histogram backprojection until the next keyframe.
