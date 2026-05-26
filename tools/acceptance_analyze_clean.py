import argparse
import os
import sys
from pathlib import Path
from tempfile import gettempdir

import fitz
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CleanupLevel, ExportOptions, PipelineConfig, ProcessingMode
from export.manager import export_results
from pipeline.analyze import analyze_pdf
from pipeline.engine import PipelineEngine
from pipeline.render import page_count, render_page


DEFAULT_PDF = r"C:\Users\docwh\OneDrive\Desktop\pamphlet1.pdf"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze and clean the external pamphlet PDF.")
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="Path to the external PDF.")
    parser.add_argument(
        "--output",
        default=str(Path(gettempdir()) / "pdfscanner_analyze_clean_acceptance"),
        help="Output root for exported images and contact sheets.",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    total = page_count(str(pdf_path))
    if total != 14:
        raise AssertionError(f"Expected 14 pages, found {total}")

    recommendation = analyze_pdf(str(pdf_path))
    base = recommendation.recommended_config
    config = PipelineConfig(
        mode=ProcessingMode.FAITHFUL_ENHANCED,
        denoise_h=base.denoise_h,
        clahe_clip=base.clahe_clip,
        clahe_tile=base.clahe_tile,
        sharpen_amount=base.sharpen_amount,
        threshold_block=base.threshold_block,
        threshold_c=base.threshold_c,
        cleanup_level=CleanupLevel.STANDARD,
        threshold_method=base.threshold_method,
        background_strength=max(base.background_strength, 0.45),
        morphology_strength=max(base.morphology_strength, 1),
        sauvola_window=base.sauvola_window,
        sauvola_k=base.sauvola_k,
    )
    engine = PipelineEngine(config)
    results = {}
    for idx in range(total):
        rendered = render_page(str(pdf_path), idx, config.target_size)
        result = engine.process(rendered, f"page_{idx + 1:03d}")
        h, w = result.final_image.shape[:2]
        if h < w:
            raise AssertionError(f"Page {idx + 1} is landscape after cleaning: {w}x{h}")
        results[idx] = result

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    summary = export_results(
        results,
        f"{pdf_path.stem}_standard_clean",
        ExportOptions(output_dir=str(output_root), write_jpg=True, write_tiff=True, jpeg_quality=95),
    )
    if len(summary.jpg_paths) != total:
        raise AssertionError(f"Expected {total} JPGs, wrote {len(summary.jpg_paths)}")
    if not summary.tiff_path or not Path(summary.tiff_path).exists():
        raise AssertionError("Expected TIFF export was not written")

    source_sheet = output_root / "pamphlet1_source_contact.png"
    export_sheet = output_root / "pamphlet1_standard_clean_contact.png"
    make_pdf_contact_sheet(pdf_path, source_sheet)
    make_image_contact_sheet([Path(path) for path in summary.jpg_paths], export_sheet)

    print(f"PASS pages={total}")
    print(f"analysis_cleanup={recommendation.cleanup_level.label}")
    print(f"analysis_rationale={recommendation.rationale}")
    print(f"export_dir={summary.output_dir}")
    print(f"tiff={summary.tiff_path}")
    print(f"source_contact={source_sheet}")
    print(f"export_contact={export_sheet}")
    return 0


def make_pdf_contact_sheet(pdf_path: Path, output_path: Path, limit: int = 14):
    doc = fitz.open(str(pdf_path))
    items = []
    for idx in range(min(len(doc), limit)):
        page = doc[idx]
        pix = page.get_pixmap(matrix=fitz.Matrix(0.25, 0.25), alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        items.append((f"PDF {idx + 1}", image))
    doc.close()
    make_contact_sheet(items, output_path)


def make_image_contact_sheet(paths: list[Path], output_path: Path):
    items = []
    for idx, path in enumerate(paths):
        with Image.open(path) as image:
            items.append((f"CLEAN {idx + 1}", image.convert("RGB")))
    make_contact_sheet(items, output_path)


def make_contact_sheet(items: list[tuple[str, Image.Image]], output_path: Path):
    cell_w, cell_h = 260, 340
    cols = 4
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (label, image) in enumerate(items):
        thumb = image.copy()
        thumb.thumbnail((220, 300))
        x = (idx % cols) * cell_w + (cell_w - thumb.width) // 2
        y = (idx // cols) * cell_h + 30
        draw.text(((idx % cols) * cell_w + 10, (idx // cols) * cell_h + 8), label, fill="black")
        sheet.paste(thumb, (x, y))
    sheet.save(output_path)


if __name__ == "__main__":
    raise SystemExit(main())
