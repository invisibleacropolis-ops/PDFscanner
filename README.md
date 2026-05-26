# PDF Scanner — Comprehensive Engineering Report

> **Date:** 2026-05-26  
> **Scope:** Full system audit of the `PDFscanner` desktop application (image-export pipeline)  
> **Audience:** Software engineers, QA, and DevOps contributors joining this project

---

## 1. Executive Summary

`PDF Scanner` is a **single-user, offline PyQt6 desktop application** for Windows (and theoretically cross-platform). It converts PDF pages into clean image exports (JPG / multi-page TIFF) for downstream **translation and visual reference workflows**. It is **NOT** an OCR engine. Instead, it provides a configurable image-processing pipeline (denoise, CLAHE, sharpening, adaptive/Sauvola thresholding, morphology cleanup) to produce readable page images.

The codebase is small (~2,300 lines of application code), well-tested with pytest, and uses classic computer-vision libraries (OpenCV, scikit-image) alongside PyMuPDF for rendering and Pillow for TIFF serialization.

---

## 2. Architecture Overview

```text
+------------------------------------------------------------------------+
|                              PDF Scanner                                |
+------------------------------------------------------------------------+
|  GUI Layer (PyQt6)                                                     |
|  +---------------------+  +--------------------+  +-----------------+ |
|  | MainWindow          |  | PagePreview        |  | BatchView       | |
|  |(drag/drop, settings)|  |(before/after viewer)| |(table summary)   | |
|  +---------------------+  +--------------------+  +-----------------+ |
|  | ImageViewer         |  | ParamSlider        |  | DropZone        | |
|  |(zoom, fit, scroll) |  |(float slider + R)  |  |(drag overlay)   | |
|  +---------------------+  +--------------------+  +-----------------+ |
+-----------------------------------+------------------------------------+
                                    |
                                    v
+-----------------------------------+------------------------------------+
|  Worker Layer (QThread)                                                 |
|  +---------------------+  +--------------------+                       |
|  | ScanWorker          |  | AnalysisWorker     |                       |
|  |(render->engine->emit) |  |(sample+analyze)    |                       |
|  +---------------------+  +--------------------+                       |
+------------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------+------------------------------------+
|  Pipeline Layer (OpenCV / scikit-image / NumPy)                        |
|  +-----------+  +----------+  +--------+  +-------+  +--------+        |
|  | render    |->| classify|->|enhance |->| clean |->|quality |        |
|  |(PyMuPDF)  |  |(heuristics)| |(denoise|  |(bkgnd | |(score) |        |
|  +-----------+  +----------+  |CLAHE  |  |thresh |  +--------+        |
|                               |sharpen)|  |morph) |  +----------+   |
|                               +--------+  +-------+   | binarize |   |
|                                                     +----------+   |
+------------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------+------------------------------------+
|  Export Layer (OpenCV / Pillow)                                        |
|  +---------------------+  +--------------------+  +-----------------+ |
|  | export/manager.py   |  | jpg_writer.py      |  | tiff_writer.py  | |
|  |(orchestrate)        |  |(cv2.imwrite)       |  |(PIL TIFF LZW)   | |
|  +---------------------+  +--------------------+  +-----------------+ |
+------------------------------------------------------------------------+
```

---

## 3. Technology Stack & Dependencies

| Dependency | Version | Role | Why It Matters |
|---|---|---|---|
| **PyMuPDF** (`fitz`) | ≥1.24.0 | PDF rendering & page count | Industry-standard, extremely fast C-backed PDF rasterizer. Renders pages to `Pixmap`s with a user-defined transformation matrix (`fitz.Matrix`). |
| **OpenCV-Python** | ≥4.9.0 | Image processing core | Provides classical CV primitives: `fastNlMeansDenoising`, `CLAHE`, `adaptiveThreshold`, `warpAffine`, `morphologyEx`, `Sobel`, `Canny`. The entire pipeline is built on `numpy.ndarray` + OpenCV. |
| **scikit-image** | ≥0.24.0 | Advanced algorithms | Supplies `threshold_sauvola()` (local binarization for degraded documents) and `laplace()` for blur estimation. |
| **PyQt6** | ≥6.7.0 | Desktop GUI | Native Qt6 Python bindings. Provides `QMainWindow`, `QThread`, `QSettings`, `QSignalSpy`, drag-and-drop MIME events, and hardware accelerated image display via `QPixmap`. |
| **Pillow** | ≥10.0.0 | TIFF export | Writes multi-page TIFF with LZW compression via `Image.fromarray` and `save(append_images=...)`. |
| **pytest** | ≥8.0.0 | Testing | Standard Python test runner. |
| **NumPy** (transitive) | — | Array math | All images are `np.ndarray` (OpenCV native BGR or grayscale). |

### Library Deep-Dive Notes

**PyMuPDF / fitz**
- `fitz.open(path)` returns a `Document` object.
- `page.get_pixmap(matrix=mat)` renders a vector PDF page to a raster `Pixmap`.
- `np.frombuffer(pix.samples, dtype=np.uint8).reshape(...)` is the zero-copy bridge to NumPy.
- PyMuPDF is built on MuPDF (C library by Artifex). It handles complex PDF structures, annotations, and embedded fonts internally.
- Docs: https://pymupdf.readthedocs.io/en/latest/

**OpenCV (cv2)**
- Color convention: **BGR** (not RGB). The pipeline uses `COLOR_RGB2BGR` after reading PyMuPDF’s RGB buffers.
- `cv2.fastNlMeansDenoisingColored` is a non-local-means algorithm that preserves edges while removing luminance/chrominance noise.
- `cv2.createCLAHE(clipLimit, tileGridSize)` implements **Contrast-Limited Adaptive Histogram Equalization**, which breaks the image into tiles and equalizes histograms locally to avoid over-amplifying noise.
- `cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, blockSize, C)` computes a threshold per pixel based on a Gaussian-weighted mean of its neighborhood.
- `cv2.warpAffine` with `borderMode=BORDER_CONSTANT` and `borderValue=255` is used for deskew; white padding avoids black artifacts.

**scikit-image**
- `skimage.filters.threshold_sauvola(image, window_size, k)` is a local threshold method that works well on documents with uneven illumination (e.g., folded pages, shadowed scans). It dynamically computes a threshold based on local mean and standard deviation.
  - Formula: `T = mean * (1 + k * (std / R - 1))` where `R` is the dynamic range of the standard deviation (typically 128 for 8-bit).
- `skimage.filters.laplace` is used in the blur metric: low variance of the Laplacian response = blurry image.

**PyQt6**
- Signals/slots (`pyqtSignal`) drive the worker thread pattern required for responsive GUI.
- `QSettings` persists INI-style settings to the Windows registry or a local INI file.
- `QSignalSpy` is used in tests to assert signal emissions without mocking.
- `QThread.requestInterruption()` + `isInterruptionRequested()` is the safe cancellation mechanism.
- Drag-and-drop is implemented via `dragEnterEvent` / `dropEvent` on `QMainWindow` and `DropZone`.
- Image display uses `QImage` wrapping NumPy data with explicit `.copy()` to avoid dangling buffer references.

---

## 4. File-by-File System Reference

### 4.1 Entry Points

#### `main.py`
```python
import sys
from PyQt6.QtWidgets import QApplication

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("PDF Scanner")
    from gui.main_window import MainWindow
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
```
- Minimal entry point. Defers `MainWindow` import until after `QApplication` instantiation to avoid Qt plugin load ordering issues.

#### `PDFscanner.bat`
```batch
@echo off
python main.py
```
- Convenience launcher for Windows users.

---

### 4.2 Configuration Layer

#### `config.py`

Defines three enums and two frozen dataclasses:

```python
class ProcessingMode(str, Enum):
    FAITHFUL_ENHANCED = "faithful_enhanced"
    BLACK_WHITE_TEXT = "black_white_text"
    ...

class CleanupLevel(str, Enum):
    OFF = "off"
    LIGHT = "light"
    STANDARD = "standard"
    AGGRESSIVE = "aggressive"
    ...

class ThresholdMethod(str, Enum):
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    SAUVOLA = "sauvola"
    ...

@dataclass(frozen=True)
class PipelineConfig:
    mode: ProcessingMode = ProcessingMode.FAITHFUL_ENHANCED
    target_size: int = 2560          # max dimension for 2K upscaling
    margin_tolerance: int = 10
    deskew_angle: float = 0.0
    max_auto_deskew_angle: float = 5.0
    denoise_h: float = 10.0          # NL-means strength
    clahe_clip: float = 2.0          # CLAHE clip limit
    clahe_tile: int = 8              # CLAHE grid size
    sharpen_amount: float = 1.0      # unsharp-mask gain
    threshold_block: int = 15        # adaptive threshold window
    threshold_c: int = 5             # adaptive threshold constant offset
    cleanup_level: CleanupLevel = CleanupLevel.OFF
    threshold_method: ThresholdMethod = ThresholdMethod.ADAPTIVE_GAUSSIAN
    background_strength: float = 0.0 # 0..1.0, for uneven-scan correction
    morphology_strength: int = 0     # 0..N, open/close iterations
    sauvola_window: int = 25
    sauvola_k: float = 0.2
```

- **Why frozen?** Immutability prevents accidental mutation in threaded contexts and makes the object hash-safe.
- Factory methods (`photo_scanned`, `digital_born`, `flatbed_scan`) exist but are currently unused in the GUI.

---

### 4.3 GUI Layer

#### `gui/main_window.py` (~582 lines)
- **Single-document interface (SDI)** with a 3-pane splitter:
  - **Left:** `QListWidget` page list + status text.
  - **Center:** `ImageViewer` with original/processed toggle + zoom/fit controls.
  - **Right:** Parameter sliders, mode/cleanup/threshold combos, recommendation panel, action buttons.
- **State machine:** `_set_idle_state()` / `_set_processing_state()` guard action button availability.
- **Two workers:**
  - `ScanWorker` — full PDF run.
  - `AnalysisWorker` — sampling + metric computation.
- **Settings persistence:** `QSettings` stores output path, toggles, JPEG quality, mode label, cleanup label, threshold label, and fit-to-window flag. `load_settings()` / `save_settings()` run on startup and after every change.
- **Recommendation flow:**
  1. User clicks `Analyze for Processing`.
  2. `AnalysisWorker` samples pages (see `analyze.py`) and computes an `AnalysisRecommendation`.
  3. Main window shows a `QFrame` with the recommendation text.
  4. User must click `Apply Recommendation` for it to affect sliders; it never auto-applies.

#### `gui/widgets/image_viewer.py`
```python
class ImageViewer(QScrollArea):
    def set_image(self, image: np.ndarray):
        if image is None: ...
        if image.ndim == 2:
            qimg = QImage(contiguous.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._apply_scale()
```
- Wraps a `QLabel` inside a `QScrollArea`.
- Supports fit-to-window (`SmoothTransformation`) and explicit zoom (0.1x–4.0x).
- **Critical:** `.copy()` on `QImage` is mandatory because `QImage` does not take ownership of the NumPy buffer.

#### `gui/widgets/param_slider.py`
```python
class ParamSlider(QWidget):
    value_changed = pyqtSignal(float)
    def __init__(self, name, minimum, maximum, default, step=0.1):
        ...
        # Maps float domain to integer QSlider ticks
        slider_max = int((maximum - minimum) / step)
```
- UI primitive used for all processing parameters.
- Provides a reset button (`R`) that snaps back to the factory default.

#### `gui/page_preview.py`
- Alternate detailed view widget (not currently wired by default in `MainWindow`), but fully implemented.
- Shows **before** and **after** side-by-side with its own local parameter sliders.
- Could be used if a future UI mode switches to page-detail view.

#### `gui/batch_view.py`
- Summary table (`QTableWidget`) showing per-page blur, contrast, and overall scores.
- Not integrated into the default layout, but fully unit-tested via `test_gui_wiring.py`.

#### `gui/drop_zone.py`
- Standalone drag-and-drop overlay widget.
- Styled with a dashed border and large centered text.
- `MainWindow` re-implements drag-and-drop directly, so `DropZone` is available for future splash-screen or wizard UI.

---

### 4.4 Worker Layer

#### `worker.py`

```python
class ScanWorker(QThread):
    progress = pyqtSignal(int, int)       # current, total
    page_done = pyqtSignal(int, PipelineResult)
    finished = pyqtSignal(dict)
    canceled = pyqtSignal(dict)
    error = pyqtSignal(str)

    def run(self):
        total = page_count(self.pdf_path)
        engine = PipelineEngine(self.config)
        for i in range(total):
            if self.isInterruptionRequested():
                self.canceled.emit(results); return
            image = render_page(self.pdf_path, i, self.config.target_size)
            result = engine.process(image, f"page_{i+1:03d}")
            results[i] = result
            self.page_done.emit(i, result)
        self.finished.emit(results)
```

- **Thread safety:** `ScanWorker` holds no shared mutable state; `results` is local. `MainWindow` receives `page_done` on the GUI thread via queued connections (Qt default for cross-thread signals).
- **Cancellation:** Cooperative via `requestInterruption()`. The loop checks `isInterruptionRequested()` between pages, so cancellation is **not immediate** if a single page render takes a long time.

```python
class AnalysisWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)       # AnalysisRecommendation
    ...
```
- Samples and renders up to 7 representative pages, then calls `analyze_sample_images()`.

---

### 4.5 Pipeline Layer

#### `pipeline/render.py`
```python
def render_page(pdf_path: str, page_num: int, target_size: int = 2560) -> np.ndarray:
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    scale = target_size / max(page.rect.width, page.rect.height)
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img

def upscale_to_2k(image, target=2560):
    scale = target / max(h, w)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
```
- **Target size = 2560** (≈ 2K) is the max dimension used for both Faithful and BW modes.
- `INTER_CUBIC` is chosen for upscaling to minimize aliasing.

#### `pipeline/classify.py`
```python
class PageType(str, enum.Enum):
    DIGITAL = "digital"
    FLATBED = "flatbed"
    PHOTO = "photo"

def classify_page(image: np.ndarray) -> PageType:
    # Sobel edge density + local center variance
    if edge_density > 0.02 and local_var < 100:
        return PageType.DIGITAL
    elif local_var > 500:
        return PageType.PHOTO
    else:
        return PageType.FLATBED
```
- Heuristic classifier. Used for metadata only; it does **not** change processing path in the current build.
- High edge density + low texture variance = clean digital-born document.
- High variance = photo/artwork scan.

#### `pipeline/preprocess.py`
```python
def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def crop_margins(image, config):
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)
    ...

def deskew(image, config):
    # Uses minAreaRect on dark pixels; clamps at max_auto_deskew_angle (5 deg)
    angle = normalize_skew_angle(rect[2])
    if abs(angle) < 0.3: return image
    ...

def perspective_correct(image):
    # Finds largest quadrilateral contour; if approxPolyDP yields 4 pts,
    # performs getPerspectiveTransform -> warpPerspective.
    ...
```
- `deskew()` relies on dark-pixel clustering (`np.where(gray < 128)`). Pages with very light text or primarily white backgrounds may not deskew correctly.
- `perspective_correct()` assumes a single dominant rectangular region (e.g., a scanned page on a desk). It fails silently (returns original image) if no quadrilateral is found.

#### `pipeline/enhance.py`
```python
def denoise(image, config):
    if image.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)
    return cv2.fastNlMeansDenoising(image, None, h, 7, 21)

def apply_clahe(image, config):
    clahe = cv2.createCLAHE(clipLimit=config.clahe_clip,
                            tileGridSize=(config.clahe_tile, config.clahe_tile))
    return clahe.apply(gray)

def sharpen(image, config):
    blurred = cv2.GaussianBlur(image, (0, 0), 3.0)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
```
- **NL-means** (`fastNlMeansDenoising`) is computationally heavy (O(N²) per patch search). Its runtime dominates the pipeline for large documents. The `h` parameter controls denoising strength (10 = moderate).
- **CLAHE** is applied to the **L channel** in LAB color space for color images to preserve hue/saturation while adjusting luminance contrast.
- **Sharpen** is an unsharp mask using Gaussian blur sigma=3.

#### `pipeline/binarize.py`
```python
def adaptive_binarize(image, config):
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(gray, 255,
                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, config.threshold_c)
```
- Adaptive Gaussian threshold using local mean weighted by a Gaussian window.
- Block size is forced odd to satisfy OpenCV requirements.

#### `pipeline/clean.py` (most complex module)
```python
def apply_cleanup(image, config):
    if level == CleanupLevel.OFF:
        return _basic_enhance(image, config)
    if level == CleanupLevel.LIGHT:
        return _basic_enhance(image, _with_cleanup_defaults(...))
    if level == CleanupLevel.STANDARD:
        img = _normalize_background(image, strength=0.45)
        return _basic_enhance(img, ...)
    # AGGRESSIVE
    img = _normalize_background(image, strength=0.75)
    ...

def _normalize_background(image, strength):
    # GaussianBlur with kernel ~8% of min dimension (min 31 px)
    # cv2.divide(gray, background, scale=255) -> illumination-normalized image
    # Blend original and normalized with `strength`
```
- **Background normalization** creates a very blurred version of the image (large Gaussian kernel) and divides the original by it, then blends the result with the original. This is a standard technique for canceling uneven illumination in scans.
- **Morphology** (`cv2.MORPH_OPEN` then `MORPH_CLOSE`) removes salt-and-pepper speckles and joins broken strokes.

#### `pipeline/quality.py`
```python
def compute_clarity(image, page_type="") -> ClarityReport:
    b = blur_score(gray)        # Laplacian variance
    c = contrast_score(gray)    # normalized std dev
    n = noise_estimate(gray)  # variance(original - gaussian_blur)
    e = edge_density_score(gray)# Canny edge fill ratio
    bq = binarization_quality(gray) # component size CV
    overall = mean([b, c, 100-n, e, bq])
```
- `blur_score` uses `skimage.filters.laplace`. A sharp image has high Laplacian variance (high texture / edges); blurry images have low variance.
- `binarization_quality` uses connected-component analysis (`cv2.connectedComponents`). High standard deviation of component sizes relative to mean size suggests broken or merged characters → low score.
- `overall` is an unweighted mean of all five metrics.

#### `pipeline/analyze.py`
```python
def choose_sample_pages(pdf_path, total_pages, max_samples=7):
    # Deterministic via SHA256 hash of absolute path + size + mtime + page count
    # Always includes first and last pages.
    rng = random.Random(_seed_for_pdf(...))
    return [0, *sorted(rng.sample(interior, ...)), total_pages-1]
```
- Sampling is **deterministic** for the same file path/size/mtime so repeated analyses yield the same pages.
- `_measure_image()` computes 9 metrics including brightness, contrast, blur, noise, edge density, foreground density, background unevenness, color presence, and binarization density.
- `_recommend_from_metrics()` maps thresholds to a `CleanupLevel` and derives concrete slider values.

#### `pipeline/engine.py` (orchestrator)
```python
class PipelineEngine:
    def process(self, image, page_ref) -> PipelineResult:
        page_type = classify_page(image).value
        if self.config.mode == ProcessingMode.BLACK_WHITE_TEXT:
            return self._process_black_white(img, ...)
        return self._process_faithful(img, ...)
```
- `PipelineResult` carries all intermediate images and the `ClarityReport`.
- Black-white mode path: `enhance → grayscale → deskew → threshold → report`.
- Faithful mode path: `enhance (denoise, CLAHE, sharpen) → grayscale → report`.

---

### 4.6 Export Layer

#### `export/manager.py`
```python
def export_results(results: dict, basename: str, options: ExportOptions) -> ExportSummary:
    output_dir = os.path.join(options.output_dir, basename)
    os.makedirs(output_dir, exist_ok=True)
    ...
    if options.write_jpg:
        jpg_paths = write_jpg_pages(pages, output_dir, basename, quality=options.jpeg_quality)
    if options.write_tiff:
        tiff_path = os.path.join(output_dir, f"{basename}.tiff")
        write_multipage_tiff(...)
```
- Per-PDF subfolder inside the chosen output directory (`{output_dir}/{basename}/`).

#### `export/jpg_writer.py`
```python
def write_jpg_pages(pages, output_dir, basename, quality=95):
    for name, img in pages.items():
        path = os.path.join(output_dir, f"{basename}_{name}.jpg")
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
```

#### `export/tiff_writer.py`
```python
def write_multipage_tiff(pages, output_path):
    pil_images[0].save(output_path, format="TIFF",
                       save_all=True, append_images=pil_images[1:],
                       compression="lzw")
```
- TIFF uses **LZW compression** (lossless), making it ideal for archival.

---

### 4.7 Tools (Acceptance Scripts)

#### `tools/acceptance_pamphlet.py`
- Runs the **Faithful Enhanced** pipeline against an external PDF (`pamphlet1.pdf`) and asserts:
  - 14 portrait pages.
  - JPG + TIFF written.
  - Generates **contact sheets** (source vs export) for visual QA.

#### `tools/acceptance_analyze_clean.py`
- Runs **Analyze → Standard Clean** pipeline on the same external PDF and asserts the same structural conditions.
- Both scripts create `*source_contact.png` and `*export_contact.png` thumbnail grids in `%TEMP%`.

---

## 5. Data Flow Diagram (ASCII)

```text
User Action: Open PDF ──► main_window.load_pdf()
                              │
                              ▼
                     render_page() [PyMuPDF]
                              │
                              ▼
                     page_list populated
                     preview_viewer.set_image(original)
                              │
User Action: Start Processing ▼
                     ScanWorker.start()
                              │
                              ▼
                     For each page i:
                        ┌────────────────────────────┐
                        │ render_page(i)             │
                        │ classify_page(image)       │
                        │ _enhance_faithful(image)   │
                        │   denoise → CLAHE → sharpen│
                        │ compute_clarity(gray)      │
                        │ emit page_done(i, result)  │
                        └────────────────────────────┘
                              │
                              ▼
                     MainWindow.on_page_done()
                        update list label
                        refresh preview (if current)
                              │
                     After last page:
                        export_results()
                           ├── write_jpg_pages()
                           └── write_multipage_tiff()
                              │
                              ▼
                     Open output folder
```

---

## 6. Testing Strategy

| Test File | Scope | Key Assertions |
|---|---|---|
| `test_render.py` | Rendering | Upscale preserves aspect ratio; page count matches creation. |
| `test_classify.py` | Heuristic classifier | Digital vs photo inputs return expected buckets. |
| `test_preprocess.py` | Crop, deskew, perspective | Shape invariants; deskew respects angle clamp. |
| `test_enhance.py` | Denoise, CLAHE, sharpen | Variance reduction after denoise; std increase after CLAHE. |
| `test_binarize.py` | Adaptive threshold | Output strictly binary (`{0,255}`); color inputs accepted. |
| `test_clean.py` | Cleanup presets | Levels preserve shape; faithful stays non-binary; BW returns binary. |
| `test_quality.py` | Metrics | Blur score lower for blurred images; overall in [0,100]. |
| `test_engine.py` | Pipeline orchestration | Faithful shape preserved; BW output binary; deskew upright text. |
| `test_export.py` | JPEG / TIFF | Files exist, non-empty, correct extension. |
| `test_export_options.py` | Format toggles | JPG/TIFF only or both respected. |
| `test_integration.py` | End-to-end | 3-page fixture PDF renders, processes, exports. |
| `test_gui_wiring.py` | Qt UI | Settings persist across windows; recommendation applies sliders; signals fire. |
| `test_analyze.py` | Sampling + recommendation | Deterministic sample; low contrast → higher CLAHE; noise → higher denoise. |

**Test Fixture:** `tests/fixtures/test_doc.pdf` — a 3-page PDF created by PyMuPDF during `test_render.py` (or assumed pre-existing).

**CI / Local Runner:**
```powershell
python -m pytest tests\ -v
```

---

## 7. Known Risks & Limitations

| # | Risk | Mitigation / Notes |
|---|---|---|
| 1 | **No OCR** | By design; downstream tools handle OCR. |
| 2 | **Single-threaded pipeline** | Each page is sequential. A 100-page scan at 2K with heavy denoise can take minutes. `ScanWorker` runs on its own thread, but pages are not parallelized. |
| 3 | **Memory pressure** | All rendered pages are held in `MainWindow.rendered_pages` dict. Very long PDFs may exhaust RAM. |
| 4 | **Deskew failure modes** | `deskew()` depends on dark pixels. A page with white-on-yellow text or very faint gray text may have <100 dark pixels and skip deskew. |
| 5 | **Perspective correction brittleness** | Requires a cleanly outlined quadrilateral. Glossy scans with shadowed edges or rounded page corners will silently skip correction. |
| 6 | **`QImage` buffer lifetime** | The NumPy→`QImage` bridge requires `.copy()`; done correctly in `image_viewer.py`. |
| 7 | **Sauvola fallback** | If `skimage.filters.threshold_sauvola` raises (e.g., due to a bad window size), the code silently falls back to adaptive Gaussian. This masks misconfiguration. |
| 8 | **Settings type fragility** | `QSettings` returns strings on Windows for booleans; `_setting_bool()` normalizes, but edge cases exist. |
| 9 | **PyMuPDF file locking** | `fitz.open()` on Windows locks the PDF until `doc.close()`. If the worker crashes before close, the file may remain locked. |
| 10 | **No logging framework** | Only print+status label. No structured logs for forensic debugging. |

---

## 8. Build & Deployment

### Environment Setup
```powershell
# Requires Python 3.10+
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# OR editable install
pip install -e .
```

### Running
```powershell
python main.py
# or
PDFscanner.bat
```

### Packaging (not currently implemented)
- PyInstaller or `cx_Freeze` would be the typical next step for `.exe` distribution.
- Because OpenCV and PyMuPDF include large native DLLs, expect a ~150–250 MB bundle.

---

## 9. Opinions & Recommendations

### 9.1 What Works Well
- **Modular pipeline:** Each stage (`render`, `classify`, `enhance`, `clean`, `binarize`, `quality`) is isolated and independently testable.
- **Immutability:** `PipelineConfig` being frozen removes an entire class of threading/state bugs.
- **Qt worker pattern:** Using `QThread` + `pyqtSignal` keeps the GUI responsive during long runs.
- **Deterministic sampling:** The analysis seeding logic ensures reproducibility, which is crucial for QA.
- **Test coverage breadth:** There are 12 test modules covering nearly every module in isolation plus integration and GUI wiring.

### 9.2 Design Opinions & Improvement Opportunities

#### A. Parallelism & Performance
- The pipeline is **CPU-bound** (OpenCV NL-means is single-threaded in Python). Consider:
  - **ProcessPoolExecutor** with `multiprocessing` or `concurrent.futures` workers to process pages in parallel (each page is independent after render).
  - Batch the `fastNlMeansDenoising` calls or swap to a faster bilateral filter if real-time preview is needed.

#### B. Memory Management
- `MainWindow` caches every rendered original page in `self.rendered_pages`. For a 500-page scanned book at 2560px, this easily exceeds **multiple gigabytes**.
  - **Recommendation:** Evict pages from the cache after processing, or implement an LRU cache with a `maxsize` bound (e.g., `functools.lru_cache` on a pure function, or a custom ring buffer).

#### C. Error Handling & Observability
- There is **no logging** (`logging` module) or structured telemetry.
  - **Recommendation:** Add `import logging` at the top level, replace bare `except Exception` blocks in workers with specific exceptions (e.g., `fitz.FileDataError`, `cv2.error`), and log traceback details to a rotating file (`logs/pdfscanner.log`).

#### D. GUI/UX Enhancements
- **Batch processing:** The `BatchView` exists in code but is not visible. Enable a multi-PDF batch queue so translators can drop an entire folder of pamphlets.
- **Progress persistence:** If the app crashes mid-run, the user must restart. A lightweight SQLite or JSON checkpoint (page index + config hash) would allow resume.
- **Keyboard shortcuts:** Add standard shortcuts (`Ctrl+O`, `Ctrl+S`, `Space` for preview mode toggle, `+/-` for zoom).
- **Dark mode / theming:** Qt Stylesheets could be applied globally for modern UX.

#### E. Algorithmic Improvements
- **Deskew robustness:** Replace the naive `<128` pixel threshold with a **projection-profile** or **Hough-transform** approach for pages with colored backgrounds.
- **CLAHE channel handling:** Currently converts color to LAB, splits L, then back to BGR. A faster path is to convert to YUV, apply CLAHE to Y, then back. OpenCV supports `COLOR_BGR2YUV` and may be slightly faster.
- **Adaptive threshold fallback:** The current adaptive Gaussian is vulnerable to halos near bold text. Consider adding **Niblack** or **Wolf-Jolion** thresholds as additional options.

#### F. Configuration & Extensibility
- **Plugin architecture:** The `PipelineFunc` type alias in `steps.py` hints at a plugin pattern, but it is unused. Consider a registry of `PipelineStep` classes so users can toggle individual stages (e.g., skip CLAHE but keep denoise).
- **JSON/YAML config import/export:** Save presets for specific scanner hardware or document types, rather than only GUI sliders.

#### G. Security & Robustness
- **File path injection:** The app trusts the file system. If run as a service (unlikely today, but possible via automation wrappers), sanitize paths and deny UNC/network paths if not desired.
- **Update mechanism:** No auto-update. For a desktop tool, consider embedding a GitHub release check on startup.

#### H. Build & DevEx
- **Add `pyproject.toml` scripts:** Already exists (`pdfscanner = "main:main"`). Add a `[project.gui-scripts]` entry for Windows so `pip install` creates `pdfscanner.exe`.
- **CI/CD:** Add a GitHub Actions workflow (Windows runner) that runs `pytest`, runs the acceptance scripts (if a fixture PDF is stored as an artifact or generated on the fly), and produces a PyInstaller `.exe` artifact.
- **Type checking:** Introduce `mypy` in strict mode. The project already uses many type hints; enabling strict typing would catch issues like the `results` dictionary being implicitly `dict[int, PipelineResult]`.

### 9.3 Final Verdict

This is a **competent, well-scoped utility** with a clean separation of concerns and good test coverage for its size. The biggest bang-for-buck improvements are:

1. **Parallel page processing** (performance).
2. **Memory-safe previews** (stability).
3. **Add logging & checkpointing** (reliability).
4. **Surface the `BatchView`** and enable folder-level batch (productivity).

Adopting those four changes would elevate the tool from a single-user script to a robust production-grade desktop app for translation teams.

---

*End of Report*
