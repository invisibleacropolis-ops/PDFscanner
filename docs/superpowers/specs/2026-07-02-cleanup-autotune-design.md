# Cleanup Auto-Tune + Despeckle + Border Removal — Design

**Date:** 2026-07-02
**Status:** Approved by user (approach C)
**Problem:** The "Analyze for Processing" recommendation under-cleans degraded documents (user's primary corpus: photographed Persian/Arabic manuscripts). Output keeps speckle, smudges, and uneven gray background. Two root causes: (1) the recommender is open-loop — it guesses parameters from hand-tuned metric thresholds and never verifies what they produce; (2) the cleanup arsenal lacks despeckle and border removal, so even optimal parameters leave noise.

**User constraints:**
- Analysis may take up to **60 seconds** — it produces a baseline the user then refines by hand.
- Recommendation quality matters more than analysis speed.
- New controls: despeckle as a slider, border-clear as a checkbox (approved).
- Auto-tune applies to **Black/White Text mode only**; Faithful mode keeps the existing heuristic path.
- Bleed-through suppression: explicitly deferred.

## 1. New cleanup features

### 1.1 Despeckle (`pipeline/clean.py`)
- New `PipelineConfig` field: `despeckle_size: int = 0` (0 = off). Interpreted as the maximum area in px² of black connected components to erase from the binary image.
- Implementation: `despeckle(binary, max_area)` using `cv2.connectedComponentsWithStats` on the inverted binary (text = foreground); zero out (set white) components with `area <= max_area`. Single pass, O(pixels).
- Applied inside `apply_threshold` after binarization and morphology, when `despeckle_size > 0`.
- Range guidance: at 2560 px page width, speckle is ~1–10 px² and diacritic dots are ~20–150 px². Slider range 0–30, step 2, default 0. The closed-loop scorer's ink-recall gate is the safety net against eating diacritics.

### 1.2 Border removal (`pipeline/clean.py`)
- New `PipelineConfig` field: `remove_borders: bool = False`.
- Implementation: `remove_border_artifacts(binary)` — find black components touching any image edge; clear (set white) only those with area > 0.5% of the page. This removes scan shadows and dark photo surroundings while sparing ordinary glyphs that happen to touch a tight crop.
- Applied inside `apply_threshold` after despeckle.

### 1.3 GUI controls (`gui/main_window.py`)
- "Despeckle" `ParamSlider` (0–30, step 2, default 0) with plain-language tooltip; joins `self.sliders`, feeds `current_config()`.
- "Clear borders" `QCheckBox` in the form area with tooltip; feeds `current_config()`.
- Both persist via QSettings, and both connect to `_on_processing_param_changed` (staleness hint + save).
- `apply_recommendation()` sets both from the recommended config.

## 2. Closed-loop auto-tuner (`pipeline/analyze.py`)

New function `autotune_black_white(images, sampled_pages, progress_cb=None) -> AnalysisRecommendation`.

### 2.1 Search strategy (staged, to fit the budget)
- Downscale each sampled image to max dimension ~1200 px; use `DenoiseSpeed.FAST` during tuning (the recommendation itself does not force Fast on the user's real run).
- **Stage 1 (expensive, cached):** enhance variants — (denoise_h, background_strength) pairs: [(8, 0.45), (12, 0.45), (16, 0.75), (20, 0.75)]. Strengths restricted to {0.45, 0.75} so the winner maps exactly to a Cleanup level the GUI combo can express (Standard / Aggressive). Compute enhanced grayscale once per (page, variant).
- **Stage 2 (cheap, swept):** on each cached enhanced image, sweep threshold and cleanup combos: threshold_block ∈ {25, 35, 51} × threshold_c ∈ {7, 10} × despeckle_size ∈ {0, 8, 16} × remove_borders ∈ {False, True} — 36 combos, each ~30 ms at tuning resolution.
- Budget check: ~5 pages × (4 enhance × ~0.4 s + 36 × ~0.03 s) ≈ 15–25 s, well under 60 s. Grid may be widened later if headroom allows.
- Aggregation: a candidate's score is the mean across sampled pages. Winner's parameters become the recommendation (cleanup_level derived from chosen background_strength; morphology follows level as today).
- Deterministic: fixed grid, deterministic sampling (existing `choose_sample_pages`).

### 2.2 Scoring (`score_bw_cleanliness(binary, reference_gray) -> BWScore`)
Three components, all unit-testable:
1. **Ink recall (hard gate):** reference ink = dark pixels of a conservative (Otsu) binarization of the enhanced grayscale. Candidates must retain ≥ 85% of reference ink pixels as black; otherwise rejected. Prevents "all white" and stroke-destroying configs from winning.
2. **Background cleanliness:** fraction of reference-background pixels that are pure white in the candidate.
3. **Speckle penalty:** density of tiny black components (area < ~6 px² at tuning resolution) per megapixel.

`score = cleanliness − 0.5 · speckle_penalty`, with both terms normalized to [0, 1] (speckle density capped at a saturation value before normalizing), among gate-passing candidates. If every candidate fails the gate (pathological page), fall back to the existing heuristic recommendation.

### 2.3 Output
`AnalysisRecommendation` as today, plus: recommended config includes `despeckle_size` and `remove_borders`; `metrics` gains the winner's score components; `rationale` reports candidates tested and winning score (e.g., "Tested 144 configurations on 5 pages; best scored 93/100 cleanliness with 97% text preservation.").

## 3. Wiring

- `AnalysisWorker` gains a `mode` parameter. When the GUI's processing mode is Black White Text, it calls `autotune_black_white`; otherwise the existing `analyze_sample_images` heuristic (its tests remain valid).
- Progress: `progress_cb(step, total)` from the tuner mapped to the existing progress signal — status text like "Testing configuration 52/144…". The worker's cancellation flag is checked between candidates.
- Recommendation panel text includes chosen despeckle/border values.

## 4. Testing

- **Despeckle:** removes sub-threshold blobs; preserves components above threshold (diacritic-sized dots at default settings); no-op when 0.
- **Border removal:** clears an edge-touching dark frame; preserves interior text and small edge-touching glyphs.
- **Scorer:** clean synthetic page outranks speckled version of itself; a candidate that erases text fails the ink gate; score components in expected ranges.
- **Tuner:** on a synthetic noisy document, recommends despeckle > 0 and beats the heuristic default's score; deterministic across runs; honors cancellation.
- **GUI:** new controls persist and feed `current_config()`; `apply_recommendation` sets them; staleness hint fires.
- **Regression:** existing `test_analyze.py` heuristic tests unchanged and green (heuristic path preserved for Faithful mode).

## Out of scope

- Bleed-through suppression (deferred by user).
- Auto-tune for Faithful/color mode.
- Changing default slider values or existing heuristic thresholds.
