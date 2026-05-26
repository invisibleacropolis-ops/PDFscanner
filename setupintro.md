# PDF Scanner

PDF Scanner is a PyQt6 desktop productivity app for turning PDF pages into clean image exports for translation and visual reference workflows. It is image-export only; it does not perform OCR.

## Current Capabilities

- Load a PDF with the file picker, menu, or drag and drop.
- Preview pages immediately after loading.
- Use a single workspace with:
  - page list and per-page processing status
  - image preview with original/processed toggle
  - fit-to-window and zoom controls
  - output folder picker
  - processing mode selector
  - JPG/TIFF export toggles
  - JPEG quality setting
  - processing sliders for denoise, CLAHE, sharpen, and threshold parameters
  - start, cancel, reprocess selected page, and open-output actions
- Persist last-used settings with `QSettings`.
- Export per-page JPG files, a multi-page TIFF, or both.
- Analyze representative pages and recommend processing settings before a run.
- Apply optional cleanup presets: `Light`, `Standard`, or `Aggressive`.

## Processing Modes

### Faithful Enhanced

Default mode. Preserves page orientation, layout, margins, and color/grayscale appearance while applying light denoise, contrast, and sharpening. This is the safe mode for source documents where the exported image should still look like the PDF page.

### Black White Text

Optional mode. Applies the same light enhancement, then converts to high-contrast black-and-white output. This is useful when pure text readability matters more than preserving artwork or grayscale detail.

## Analyze and Clean Images

`Analyze for Processing` samples representative pages from the loaded PDF, computes contrast/noise/background metrics, and shows a recommendation panel. The recommendation never changes settings silently; click `Apply Recommendation` to update the sliders and cleanup controls.

`Clean Images` is a run preset:

- `Off`: current faithful enhancement only.
- `Light`: denoise, luminance CLAHE, and mild sharpening.
- `Standard`: background normalization plus cleanup suitable for uneven scans.
- `Aggressive`: stronger background normalization, denoising, Sauvola/adaptive threshold support for black-white mode, and morphology cleanup.

The cleanup selection affects selected-page preview/reprocess and the next full `Start Processing` run. It does not start a full-PDF export by itself.

## Usage

```powershell
python main.py
```

Or double-click:

```powershell
PDFscanner.bat
```

Workflow:

1. Open or drop a PDF.
2. Choose an output folder.
3. Select `Faithful Enhanced` or `Black White Text`.
4. Select JPG, TIFF, or both.
5. Click `Start Processing`.
6. Review progress in the page list and preview processed pages.
7. Open the output folder from the app when the run completes.

Exports are written to:

```text
{selected_output_folder}\{pdf_basename}\
```

## Project Structure

```text
PDFscanner/
├── main.py
├── worker.py
├── config.py
├── gui/
│   ├── main_window.py
│   └── widgets/
├── pipeline/
│   ├── render.py
│   ├── engine.py
│   ├── preprocess.py
│   ├── enhance.py
│   ├── binarize.py
│   └── quality.py
├── export/
│   ├── manager.py
│   ├── jpg_writer.py
│   └── tiff_writer.py
├── tools/
│   └── acceptance_pamphlet.py
└── tests/
```

## Testing

Run the full test suite:

```powershell
python -m pytest tests\ -v
```

Run the external acceptance check against the real pamphlet PDF, if present on this machine:

```powershell
python tools\acceptance_pamphlet.py
```

Run the analysis + standard-clean acceptance check:

```powershell
python tools\acceptance_analyze_clean.py
```

The acceptance script does not copy `pamphlet1.pdf` into the repository. It reads the external PDF, exports through the production pipeline, confirms 14 portrait pages, writes JPG/TIFF output, and creates source/export contact sheets under the temp directory for visual comparison.

## Dependencies

- Python 3.10+
- PyMuPDF
- OpenCV
- scikit-image
- PyQt6
- Pillow
- pytest
