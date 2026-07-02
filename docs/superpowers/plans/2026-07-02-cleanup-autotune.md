# Cleanup Auto-Tune + Despeckle + Border Removal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make "Analyze for Processing" produce accurate cleanup recommendations for degraded documents by testing candidate configs on real output (closed-loop), and add two new cleanup features (despeckle, border removal) it can recommend.

**Architecture:** Two new post-threshold cleanup functions in `pipeline/clean.py`, driven by two new `PipelineConfig` fields. A closed-loop tuner in `pipeline/analyze.py` runs a staged parameter search on downscaled sample pages, scoring each candidate's binary output (ink-recall hard gate + cleanliness − speckle penalty). `AnalysisWorker` routes to the tuner when the GUI mode is Black White Text; Faithful keeps the existing heuristic. Spec: `docs/superpowers/specs/2026-07-02-cleanup-autotune-design.md`.

**Tech Stack:** Python 3.14, OpenCV (`cv2.connectedComponentsWithStats`), NumPy, PyQt6, pytest.

**Important repo context:**
- The working tree has many uncommitted changes unrelated to this plan. Every commit step uses `git add <specific files>` — NEVER `git add -A` or `git add .`.
- GUI tests MUST construct `MainWindow(settings_path=str(tmp_path / "settings.ini"))` — without it they read the real Windows registry and fail nondeterministically.
- Test suite: `python -m pytest tests\ -q` from repo root `C:\GITHUB\PDFscanner`. Full suite currently: 72 passed.
- `PipelineConfig` is a frozen dataclass in `config.py`. `apply_threshold` lives in `pipeline/clean.py`. Vectorize connected-component operations with `np.bincount`/boolean gather — per-component Python loops over full images are a known performance bug pattern in this repo.

**Resolution scaling (critical correctness detail):** `despeckle_size` is defined in px² **at the processed resolution** (2560 px max dimension). The tuner works on ~1200 px images, so it must scale sizes by `(tuning_dim / full_dim)²` when calling `despeckle`, while recommending the full-resolution value.

---

### Task 1: Despeckle function + config field

**Files:**
- Modify: `config.py` (PipelineConfig fields)
- Modify: `pipeline/clean.py`
- Test: `tests/test_clean.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_clean.py`:

```python
def test_despeckle_removes_small_blobs_keeps_large():
    from pipeline.clean import despeckle

    img = np.full((100, 100), 255, dtype=np.uint8)
    img[10:12, 10:12] = 0      # 4 px2 speckle -> removed
    img[40:52, 40:52] = 0      # 144 px2 diacritic-sized dot -> kept
    out = despeckle(img, 8)
    assert np.all(out[10:12, 10:12] == 255)
    assert np.all(out[40:52, 40:52] == 0)


def test_despeckle_zero_is_noop():
    from pipeline.clean import despeckle

    img = np.full((50, 50), 255, dtype=np.uint8)
    img[10:11, 10:11] = 0
    out = despeckle(img, 0)
    assert np.array_equal(out, img)


def test_config_has_despeckle_default_off():
    assert PipelineConfig.defaults().despeckle_size == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests\test_clean.py -q -k "despeckle"`
Expected: FAIL — `ImportError: cannot import name 'despeckle'` and `AttributeError: ... despeckle_size`.

- [ ] **Step 3: Implement**

In `config.py`, add to the end of the `PipelineConfig` field list (after `denoise_speed`):

```python
    despeckle_size: int = 0      # max area (px^2) of black blobs to erase after threshold; 0 = off
    remove_borders: bool = False # clear large black regions touching the page edge
```

(`remove_borders` is added now so Task 2 doesn't touch config again.)

In `pipeline/clean.py`, add after `_morphology_clean`:

```python
def despeckle(binary: np.ndarray, max_area: int) -> np.ndarray:
    """Erase black connected components with area <= max_area px^2.

    Sizes are in pixels at the image's own resolution; callers working on
    downscaled images must scale max_area by the area ratio.
    """
    if max_area <= 0:
        return binary
    inverted = cv2.bitwise_not(binary)  # ink becomes foreground for CC analysis
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    if n <= 1:
        return binary
    remove = np.zeros(n, dtype=bool)
    remove[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    out = binary.copy()
    out[remove[labels]] = 255
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_clean.py -q`
Expected: all pass (existing clean tests + 3 new).

- [ ] **Step 5: Commit**

```bash
git add config.py pipeline/clean.py tests/test_clean.py
git commit -m "feat: add despeckle cleanup and config fields"
```

---

### Task 2: Border-removal function

**Files:**
- Modify: `pipeline/clean.py`
- Test: `tests/test_clean.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_clean.py`:

```python
def test_remove_border_artifacts_clears_frame_keeps_interior_text():
    from pipeline.clean import remove_border_artifacts

    img = np.full((200, 200), 255, dtype=np.uint8)
    img[:8, :] = 0
    img[-8:, :] = 0
    img[:, :8] = 0
    img[:, -8:] = 0            # dark frame, area far above 0.5% of page
    img[100:110, 100:130] = 0  # interior text block
    out = remove_border_artifacts(img)
    assert np.all(out[:8, :] == 255)
    assert np.all(out[:, -8:] == 255)
    assert np.all(out[100:110, 100:130] == 0)


def test_remove_border_artifacts_keeps_small_edge_touching_glyph():
    from pipeline.clean import remove_border_artifacts

    img = np.full((200, 200), 255, dtype=np.uint8)
    img[0:6, 90:96] = 0  # 36 px2 glyph touching top edge, well under 0.5% (=200 px2)
    out = remove_border_artifacts(img)
    assert np.all(out[0:6, 90:96] == 0)


def test_config_has_remove_borders_default_off():
    assert PipelineConfig.defaults().remove_borders is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests\test_clean.py -q -k "border"`
Expected: FAIL — `ImportError: cannot import name 'remove_border_artifacts'`. (The config test passes already — field added in Task 1; that is fine, it documents the default.)

- [ ] **Step 3: Implement**

In `pipeline/clean.py`, add after `despeckle`:

```python
def remove_border_artifacts(binary: np.ndarray) -> np.ndarray:
    """Clear large black components that touch the image edge.

    Targets scan shadows and dark photo surroundings. The 0.5%-of-page area
    floor spares ordinary glyphs that happen to touch a tight crop.
    """
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    if n <= 1:
        return binary
    border_ids = np.unique(np.concatenate(
        [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
    ))
    min_area = 0.005 * h * w
    remove = np.zeros(n, dtype=bool)
    for i in border_ids:
        if i != 0 and stats[i, cv2.CC_STAT_AREA] > min_area:
            remove[i] = True
    out = binary.copy()
    out[remove[labels]] = 255
    return out
```

(The loop is over the handful of border component ids, not pixels — fine.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_clean.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add pipeline/clean.py tests/test_clean.py
git commit -m "feat: add border-artifact removal cleanup"
```

---

### Task 3: Wire both into apply_threshold

**Files:**
- Modify: `pipeline/clean.py` (`apply_threshold`, currently ends `if strength > 0: binary = _morphology_clean(...)` then `return binary`)
- Test: `tests/test_clean.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_clean.py`:

```python
def test_apply_threshold_invokes_despeckle_and_border_removal(monkeypatch):
    import pipeline.clean as clean_mod

    calls = []
    monkeypatch.setattr(clean_mod, "despeckle",
                        lambda b, a: (calls.append(("despeckle", a)), b)[1])
    monkeypatch.setattr(clean_mod, "remove_border_artifacts",
                        lambda b: (calls.append(("borders",)), b)[1])
    gray = cv2.cvtColor(_document_image(), cv2.COLOR_BGR2GRAY)
    config = PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        despeckle_size=8,
        remove_borders=True,
    )
    apply_threshold(gray, config)
    assert ("despeckle", 8) in calls
    assert ("borders",) in calls
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests\test_clean.py::test_apply_threshold_invokes_despeckle_and_border_removal -q`
Expected: FAIL — `assert ("despeckle", 8) in []`.

- [ ] **Step 3: Implement**

In `pipeline/clean.py`, change the end of `apply_threshold` from:

```python
    if strength > 0:
        binary = _morphology_clean(binary, strength)
    return binary
```

to:

```python
    if strength > 0:
        binary = _morphology_clean(binary, strength)
    if config.despeckle_size > 0:
        binary = despeckle(binary, config.despeckle_size)
    if config.remove_borders:
        binary = remove_border_artifacts(binary)
    return binary
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_clean.py tests\test_engine.py -q`
Expected: all pass (engine tests confirm the default-off path is unchanged).

- [ ] **Step 5: Commit**

```bash
git add pipeline/clean.py tests/test_clean.py
git commit -m "feat: apply despeckle and border removal in threshold pipeline"
```

---

### Task 4: GUI controls (Despeckle slider + Clear-borders checkbox)

**Files:**
- Modify: `gui/main_window.py` — slider definitions list, form rows (after the "Speed" row), `_connect_signals`, `current_config`, `apply_recommendation`, `load_settings`, `save_settings`
- Test: `tests/test_gui_wiring.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_gui_wiring.py` (before `test_cleanup_settings_persist`):

```python
def test_new_cleanup_controls_feed_config_and_persist(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    settings_path = tmp_path / "settings.ini"
    first = MainWindow(settings_path=str(settings_path))

    first.sliders["despeckle"].set_value(8)
    first.borders_check.setChecked(True)
    cfg = first.current_config()
    assert cfg.despeckle_size == 8
    assert cfg.remove_borders is True

    first.save_settings()
    first.deleteLater()

    second = MainWindow(settings_path=str(settings_path))
    assert second.borders_check.isChecked()  # checkbox persists (sliders never persist)
    second.deleteLater()
    app.processEvents()


def test_apply_recommendation_sets_new_cleanup_controls(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    from config import PipelineConfig
    from pipeline.analyze import AnalysisRecommendation

    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    cfg = PipelineConfig(despeckle_size=16, remove_borders=True)
    window.pending_recommendation = AnalysisRecommendation(
        recommended_config=cfg,
        cleanup_level=cfg.cleanup_level,
        sampled_pages=[0],
        metrics={},
        rationale="test",
    )
    window.apply_recommendation()
    assert window.sliders["despeckle"].value() == 16
    assert window.borders_check.isChecked()
    window.deleteLater()
    app.processEvents()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests\test_gui_wiring.py -q -k "new_cleanup or sets_new"`
Expected: FAIL — `KeyError: 'despeckle'` / `AttributeError: ... borders_check`.

- [ ] **Step 3: Implement**

In `gui/main_window.py`:

a) Append to the slider definition list (after the `thresh_c` tuple):

```python
            ("despeckle", "Despeckle", 0, 40, 0, 2,
             "Removes small isolated black specks after black/white conversion "
             "(by blob size in pixels). Higher removes bigger specks but can "
             "eat dots and diacritics; 0 turns it off. Black/White mode only."),
```

b) After the `self.speed_combo` block, add the checkbox and its form row (keep the existing `form.addRow("Speed", self.speed_combo)` line; add below it):

```python
        self.borders_check = QCheckBox("Clear borders")
        self.borders_check.setToolTip(
            "Removes large dark areas touching the page edge — scan shadows "
            "and photo surroundings. Leaves normal text alone. "
            "Black/White mode only."
        )
        form.addRow("Borders", self.borders_check)
```

c) In `_connect_signals`, with the other processing-param connections:

```python
        self.borders_check.toggled.connect(lambda _: self._on_processing_param_changed())
```

d) In `current_config()`, add to the `PipelineConfig(...)` call:

```python
            despeckle_size=int(self.sliders["despeckle"].value()),
            remove_borders=self.borders_check.isChecked(),
```

e) In `apply_recommendation()`, after the existing slider assignments:

```python
        self.sliders["despeckle"].set_value(cfg.despeckle_size)
        self.borders_check.setChecked(cfg.remove_borders)
```

f) In `load_settings()` (with the other checkbox loads):

```python
        self.borders_check.setChecked(self._setting_bool("clear_borders", False))
```

g) In `save_settings()`:

```python
        self.settings.setValue("clear_borders", self.borders_check.isChecked())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_gui_wiring.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add gui/main_window.py tests/test_gui_wiring.py
git commit -m "feat: add despeckle slider and clear-borders checkbox"
```

---

### Task 5: BW cleanliness scorer

**Files:**
- Modify: `pipeline/analyze.py`
- Test: `tests/test_analyze.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_analyze.py`:

```python
def _synthetic_page(speckles: int = 0) -> tuple:
    """Gray page (230 bg / 30 text) and its clean binary; optionally speckled."""
    rng = np.random.default_rng(42)
    gray = np.full((400, 300), 230, dtype=np.uint8)
    for row in range(60, 360, 40):
        gray[row:row + 12, 40:260] = 30          # text lines
    binary = np.where(gray > 128, 255, 0).astype(np.uint8)
    if speckles:
        ys = rng.integers(0, 400, speckles)
        xs = rng.integers(0, 300, speckles)
        binary[ys, xs] = 0
    return gray, binary


def test_score_prefers_clean_over_speckled():
    from pipeline.analyze import score_bw_cleanliness

    gray, clean = _synthetic_page()
    _, speckled = _synthetic_page(speckles=300)
    s_clean = score_bw_cleanliness(clean, gray)
    s_speckled = score_bw_cleanliness(speckled, gray)
    assert s_clean.passed_gate and s_speckled.passed_gate
    assert s_clean.total > s_speckled.total


def test_score_rejects_ink_loss():
    from pipeline.analyze import score_bw_cleanliness

    gray, _ = _synthetic_page()
    all_white = np.full_like(gray, 255)
    s = score_bw_cleanliness(all_white, gray)
    assert not s.passed_gate
```

Before running, check the imports at the top of `tests/test_analyze.py`: it must have `import numpy as np` and `import cv2`. Add whichever is missing.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests\test_analyze.py -q -k "score"`
Expected: FAIL — `ImportError: cannot import name 'score_bw_cleanliness'`.

- [ ] **Step 3: Implement**

In `pipeline/analyze.py`, add near the top-level constants (after the imports):

```python
INK_RECALL_GATE = 0.85       # candidates must keep >= 85% of reference ink
SPECKLE_SATURATION = 400.0   # tiny blobs per megapixel that maps to penalty 1.0
SPECKLE_MAX_AREA = 6         # px^2: blobs this small count as speckle


@dataclass(frozen=True)
class BWScore:
    ink_recall: float
    cleanliness: float
    speckle_penalty: float
    passed_gate: bool
    total: float


def score_bw_cleanliness(binary: np.ndarray, reference_gray: np.ndarray) -> BWScore:
    """Score a binarized page against the enhanced grayscale it came from.

    Reference ink is a conservative Otsu split of the grayscale. The ink-recall
    gate stops trivially-white or stroke-destroying outputs from winning.
    """
    _, ref = cv2.threshold(reference_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ref_ink = ref == 0
    ink_total = int(np.count_nonzero(ref_ink))
    if ink_total == 0:
        recall = 1.0  # blank reference: nothing to preserve
    else:
        recall = float(np.count_nonzero((binary == 0) & ref_ink)) / ink_total

    bg_total = int(np.count_nonzero(~ref_ink))
    if bg_total == 0:
        cleanliness = 1.0
    else:
        cleanliness = float(np.count_nonzero((binary == 255) & ~ref_ink)) / bg_total

    inverted = cv2.bitwise_not(binary)
    n, _, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    tiny = int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] < SPECKLE_MAX_AREA)) if n > 1 else 0
    speckle_density = tiny / (binary.size / 1e6)
    speckle_penalty = min(1.0, speckle_density / SPECKLE_SATURATION)

    return BWScore(
        ink_recall=recall,
        cleanliness=cleanliness,
        speckle_penalty=speckle_penalty,
        passed_gate=recall >= INK_RECALL_GATE,
        total=cleanliness - 0.5 * speckle_penalty,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_analyze.py -q`
Expected: all pass (existing heuristic tests untouched).

- [ ] **Step 5: Commit**

```bash
git add pipeline/analyze.py tests/test_analyze.py
git commit -m "feat: add BW cleanliness scorer with ink-recall gate"
```

---

### Task 6: Closed-loop tuner

**Files:**
- Modify: `pipeline/analyze.py`
- Test: `tests/test_analyze.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_analyze.py`:

```python
def _noisy_document() -> np.ndarray:
    """BGR page with text, salt-and-pepper noise, and uneven background."""
    rng = np.random.default_rng(7)
    gray = np.full((800, 600), 215, dtype=np.uint8)
    gradient = np.linspace(0, 30, 600, dtype=np.uint8)[None, :]
    gray = cv2.subtract(gray, cv2.resize(gradient, (600, 800)).astype(np.uint8))
    for row in range(80, 720, 50):
        gray[row:row + 14, 60:540] = 35
    ys = rng.integers(0, 800, 600)
    xs = rng.integers(0, 600, 600)
    gray[ys, xs] = 20  # salt-and-pepper ink-colored noise
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_autotune_recommends_despeckle_for_noisy_page():
    from pipeline.analyze import autotune_black_white

    rec = autotune_black_white([_noisy_document()], sampled_pages=[0])
    assert rec is not None
    assert rec.recommended_config.despeckle_size > 0
    assert "configurations" in rec.rationale


def test_autotune_is_deterministic():
    from pipeline.analyze import autotune_black_white

    img = _noisy_document()
    a = autotune_black_white([img], sampled_pages=[0])
    b = autotune_black_white([img], sampled_pages=[0])
    assert a.recommended_config == b.recommended_config


def test_autotune_honors_cancellation():
    from pipeline.analyze import autotune_black_white

    rec = autotune_black_white([_noisy_document()], sampled_pages=[0],
                               should_stop=lambda: True)
    assert rec is None


def test_autotune_reports_progress():
    from pipeline.analyze import autotune_black_white

    seen = []
    autotune_black_white([_noisy_document()], sampled_pages=[0],
                         progress_cb=lambda cur, tot: seen.append((cur, tot)))
    assert seen
    assert seen[-1][0] == seen[-1][1]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests\test_analyze.py -q -k "autotune"`
Expected: FAIL — `ImportError: cannot import name 'autotune_black_white'`.

- [ ] **Step 3: Implement**

In `pipeline/analyze.py`:

a) Extend the config import and add pipeline imports:

```python
from config import CleanupLevel, DenoiseSpeed, PipelineConfig, ProcessingMode, ThresholdMethod
from pipeline.clean import apply_cleanup, apply_threshold
```

(Keep existing imports; `to_grayscale` is already imported.)

b) Add the tuner below `score_bw_cleanliness`:

```python
TUNING_MAX_DIM = 1200
FULL_RES_TARGET = 2560
# Stage 1 (expensive, cached per page): (denoise_h, background_strength).
# Strengths restricted to {0.45, 0.75} so the winner maps to Standard/Aggressive.
ENHANCE_VARIANTS = ((8.0, 0.45), (12.0, 0.45), (16.0, 0.75), (20.0, 0.75))
# Stage 2 (cheap, swept on the cached enhanced image).
THRESHOLD_BLOCKS = (25, 35, 51)
THRESHOLD_CS = (7, 10)
DESPECKLE_SIZES_FULL = (0, 12, 24)   # px^2 at full 2560px resolution
BORDER_OPTIONS = (False, True)


def _downscale(image: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def _level_for_strength(background_strength: float) -> CleanupLevel:
    return CleanupLevel.STANDARD if background_strength <= 0.45 else CleanupLevel.AGGRESSIVE


def _candidate_config(denoise_h: float, background_strength: float,
                      block: int = 25, c: int = 7,
                      despeckle_size: int = 0,
                      remove_borders: bool = False) -> PipelineConfig:
    level = _level_for_strength(background_strength)
    return PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        denoise_h=denoise_h,
        cleanup_level=level,
        background_strength=background_strength,
        morphology_strength=1 if level == CleanupLevel.STANDARD else 2,
        threshold_block=block,
        threshold_c=c,
        threshold_method=ThresholdMethod.ADAPTIVE_GAUSSIAN,
        despeckle_size=despeckle_size,
        remove_borders=remove_borders,
        denoise_speed=DenoiseSpeed.FAST,  # tuning always uses Fast for speed
    )


def autotune_black_white(
    images: list[np.ndarray],
    sampled_pages: list[int] | None = None,
    progress_cb=None,
    should_stop=None,
) -> AnalysisRecommendation | None:
    """Closed-loop parameter search for Black/White mode.

    Tries every enhance variant x threshold/cleanup combo on downscaled sample
    pages, scores the actual binary output, and recommends the best scorer.
    Returns None if should_stop() fires; falls back to the metric heuristic if
    no candidate preserves enough ink or no images were provided.
    """
    if not images:
        return analyze_sample_images(images, sampled_pages=sampled_pages)

    small = [_downscale(img, TUNING_MAX_DIM) for img in images]
    # despeckle areas scale with resolution^2
    area_scale = (TUNING_MAX_DIM / FULL_RES_TARGET) ** 2
    combos = [
        (block, c, size_full, borders)
        for block in THRESHOLD_BLOCKS
        for c in THRESHOLD_CS
        for size_full in DESPECKLE_SIZES_FULL
        for borders in BORDER_OPTIONS
    ]
    total_steps = len(ENHANCE_VARIANTS) * len(small)
    step = 0
    page_scores: dict[tuple, list[BWScore]] = {}

    for denoise_h, bg in ENHANCE_VARIANTS:
        enhance_cfg = _candidate_config(denoise_h, bg)
        for img in small:
            if should_stop is not None and should_stop():
                return None
            enhanced = to_grayscale(apply_cleanup(img, enhance_cfg))
            for block, c, size_full, borders in combos:
                size_tuning = int(round(size_full * area_scale)) if size_full else 0
                cfg = _candidate_config(denoise_h, bg, block, c, size_tuning, borders)
                binary = apply_threshold(enhanced, cfg)
                key = (denoise_h, bg, block, c, size_full, borders)
                page_scores.setdefault(key, []).append(
                    score_bw_cleanliness(binary, enhanced)
                )
            step += 1
            if progress_cb is not None:
                progress_cb(step, total_steps)

    def aggregate(scores: list[BWScore]) -> tuple[bool, float, float, float]:
        passed = min(s.ink_recall for s in scores) >= INK_RECALL_GATE
        return (
            passed,
            float(np.mean([s.total for s in scores])),
            float(np.mean([s.cleanliness for s in scores])),
            float(np.mean([s.ink_recall for s in scores])),
        )

    candidates = {k: aggregate(v) for k, v in page_scores.items()}
    passing = {k: v for k, v in candidates.items() if v[0]}
    if not passing:
        return analyze_sample_images(images, sampled_pages=sampled_pages)

    winner = max(passing, key=lambda k: passing[k][1])
    denoise_h, bg, block, c, size_full, borders = winner
    _, w_total, w_clean, w_recall = passing[winner]

    baseline = analyze_sample_images(images, sampled_pages=sampled_pages)
    base_cfg = baseline.recommended_config
    level = _level_for_strength(bg)
    config = PipelineConfig(
        denoise_h=denoise_h,
        clahe_clip=base_cfg.clahe_clip,          # not searched; heuristic value
        sharpen_amount=base_cfg.sharpen_amount,  # not searched; heuristic value
        threshold_block=block,
        threshold_c=c,
        cleanup_level=level,
        threshold_method=ThresholdMethod.ADAPTIVE_GAUSSIAN,
        background_strength=bg,
        morphology_strength=1 if level == CleanupLevel.STANDARD else 2,
        despeckle_size=size_full,
        remove_borders=borders,
    )
    metrics = dict(baseline.metrics)
    metrics.update({
        "autotune_score": w_total,
        "autotune_cleanliness": w_clean,
        "autotune_ink_recall": w_recall,
    })
    rationale = (
        f"Auto-tuned on {len(images)} page(s): tested "
        f"{len(ENHANCE_VARIANTS) * len(combos)} configurations; best scored "
        f"{w_clean * 100:.0f}/100 cleanliness with {w_recall * 100:.0f}% text preserved."
    )
    return AnalysisRecommendation(
        recommended_config=config,
        cleanup_level=level,
        sampled_pages=sampled_pages or list(range(len(images))),
        metrics=metrics,
        rationale=rationale,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_analyze.py -q`
Expected: all pass. The four autotune tests together should take well under a minute (one 800×600 page; no downscale needed).

- [ ] **Step 5: Commit**

```bash
git add pipeline/analyze.py tests/test_analyze.py
git commit -m "feat: add closed-loop BW cleanup auto-tuner"
```

---

### Task 7: Worker + MainWindow routing

**Files:**
- Modify: `worker.py` (`AnalysisWorker`)
- Modify: `gui/main_window.py` (`start_analysis`, `on_analysis_progress`, `show_recommendation`)
- Test: `tests/test_gui_wiring.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_gui_wiring.py`:

```python
def test_analysis_worker_routes_bw_mode_to_autotune(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(sys.argv)
    from config import PipelineConfig, ProcessingMode
    from pipeline.analyze import AnalysisRecommendation
    import worker as worker_mod

    canned = AnalysisRecommendation(
        recommended_config=PipelineConfig(despeckle_size=12, remove_borders=True),
        cleanup_level=PipelineConfig().cleanup_level,
        sampled_pages=[0],
        metrics={},
        rationale="autotuned",
    )
    called = {}

    def fake_autotune(images, sampled_pages=None, progress_cb=None, should_stop=None):
        called["autotune"] = True
        return canned

    monkeypatch.setattr(worker_mod, "autotune_black_white", fake_autotune)

    pdf = os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf"))
    w = worker_mod.AnalysisWorker(pdf, mode=ProcessingMode.BLACK_WHITE_TEXT)
    results = []
    w.finished.connect(lambda rec: results.append(rec))
    spy = QSignalSpy(w.finished)
    w.start()
    assert spy.wait(120000)
    app.processEvents()

    assert called.get("autotune")
    assert results and results[0].rationale == "autotuned"
    w.wait()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests\test_gui_wiring.py::test_analysis_worker_routes_bw_mode_to_autotune -q`
Expected: FAIL — `AttributeError: module 'worker' has no attribute 'autotune_black_white'` (or `TypeError` for the unexpected `mode` kwarg).

- [ ] **Step 3: Implement**

In `worker.py`:

a) Extend imports:

```python
from config import ExportOptions, PipelineConfig, ProcessingMode
from pipeline.analyze import analyze_sample_images, autotune_black_white, choose_sample_pages
```

b) Replace `AnalysisWorker.__init__` and `run`:

```python
    def __init__(self, pdf_path: str, max_samples: int = 7,
                 mode: ProcessingMode = ProcessingMode.FAITHFUL_ENHANCED):
        super().__init__()
        self.pdf_path = pdf_path
        self.max_samples = max_samples
        self.mode = mode

    def run(self):
        try:
            total_pages = page_count(self.pdf_path)
            sampled_pages = choose_sample_pages(self.pdf_path, total_pages, self.max_samples)
            images = []
            for position, page_idx in enumerate(sampled_pages, start=1):
                if self.isInterruptionRequested():
                    self.canceled.emit()
                    return
                self.progress.emit(position, len(sampled_pages))
                images.append(render_page(self.pdf_path, page_idx, PipelineConfig.defaults().target_size))

            if self.mode == ProcessingMode.BLACK_WHITE_TEXT:
                recommendation = autotune_black_white(
                    images,
                    sampled_pages=sampled_pages,
                    progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
                    should_stop=self.isInterruptionRequested,
                )
                if recommendation is None:  # canceled mid-tune
                    self.canceled.emit()
                    return
            else:
                recommendation = analyze_sample_images(images, sampled_pages=sampled_pages)
            self.finished.emit(recommendation)
        except Exception as e:
            self.error.emit(str(e))
```

In `gui/main_window.py`:

c) In `start_analysis`, pass the mode:

```python
        self.analysis_worker = AnalysisWorker(
            self.pdf_path,
            mode=ProcessingMode.from_label(self.mode_combo.currentText()),
        )
```

d) `on_analysis_progress` — generic text (steps are no longer only pages):

```python
    def on_analysis_progress(self, current: int, total: int):
        self.status_label.setText(f"Analyzing... step {current} of {total}")
```

e) In `show_recommendation`, extend the label text (replace the existing `setText` call):

```python
        self.recommendation_label.setText(
            f"Sampled pages: {sampled}\n"
            f"Clean: {recommendation.cleanup_level.label}\n"
            f"Denoise {cfg.denoise_h:g}, CLAHE {cfg.clahe_clip:g}, "
            f"Sharpen {cfg.sharpen_amount:g}\n"
            f"Despeckle {cfg.despeckle_size}, Borders "
            f"{'on' if cfg.remove_borders else 'off'}\n"
            f"{recommendation.rationale}"
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests\test_gui_wiring.py tests\test_analyze.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add worker.py gui/main_window.py tests/test_gui_wiring.py
git commit -m "feat: route BW analysis through closed-loop auto-tuner"
```

---

### Task 8: Full regression + live sanity check

**Files:** none new.

- [ ] **Step 1: Run the full suite**

Run: `python -m pytest tests\ -q`
Expected: all pass (72 pre-existing + ~15 new), exit code 0. If anything fails, fix before proceeding.

- [ ] **Step 2: Timing sanity check for the tuner**

Run:

```bash
python -c "
import time, os
from pipeline.render import render_page
from pipeline.analyze import autotune_black_white
pdf = os.path.join('tests','fixtures','test_doc.pdf')
imgs = [render_page(pdf, i, 2560) for i in range(3)]
t = time.perf_counter()
rec = autotune_black_white(imgs, sampled_pages=[0,1,2])
print('tuned 3 pages in %.1fs' % (time.perf_counter()-t))
print(rec.rationale)
print('despeckle:', rec.recommended_config.despeckle_size, 'borders:', rec.recommended_config.remove_borders)
"
```

Expected: completes in well under 60 s for 3 pages (budget allows ~7 sample pages within a minute); rationale mentions configurations tested.

- [ ] **Step 3: Commit any fixes**

```bash
git add <only files changed by fixes>
git commit -m "test: full regression pass for cleanup auto-tune"
```

(Skip the commit if nothing changed.)
