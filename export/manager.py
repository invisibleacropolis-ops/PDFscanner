import os
from dataclasses import dataclass, field

from config import ExportOptions
from export.jpg_writer import write_jpg_pages
from export.tiff_writer import write_multipage_tiff


@dataclass(frozen=True)
class ExportSummary:
    output_dir: str
    jpg_paths: list[str] = field(default_factory=list)
    tiff_path: str | None = None


def export_results(results: dict, basename: str, options: ExportOptions) -> ExportSummary:
    output_dir = os.path.join(options.output_dir, basename)
    os.makedirs(output_dir, exist_ok=True)

    ordered_results = [results[idx] for idx in sorted(results.keys())]
    pages = {result.page_ref: result.final_image for result in ordered_results}

    jpg_paths = []
    if options.write_jpg:
        jpg_paths = write_jpg_pages(
            pages,
            output_dir,
            basename,
            quality=options.jpeg_quality,
        )

    tiff_path = None
    if options.write_tiff:
        tiff_path = os.path.join(output_dir, f"{basename}.tiff")
        write_multipage_tiff([result.final_image for result in ordered_results], tiff_path)

    return ExportSummary(output_dir=output_dir, jpg_paths=jpg_paths, tiff_path=tiff_path)
