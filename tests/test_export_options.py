import os

import numpy as np

from config import ExportOptions
from export.manager import export_results
from pipeline.engine import PipelineResult
from pipeline.steps import ClarityReport


def _result(page_ref: str) -> PipelineResult:
    image = np.full((100, 80, 3), 220, dtype=np.uint8)
    return PipelineResult(
        page_ref=page_ref,
        page_type="digital",
        final_image=image,
        original_image=image,
        enhanced_image=image,
        clarity_report=ClarityReport(1, 1, 1, 1, 1, 1, "digital"),
    )


def test_export_results_honors_format_toggles(tmp_path):
    results = {0: _result("page_001"), 1: _result("page_002")}
    options = ExportOptions(
        output_dir=str(tmp_path),
        write_jpg=True,
        write_tiff=False,
        jpeg_quality=90,
    )

    summary = export_results(results, "sample", options)

    assert len(summary.jpg_paths) == 2
    assert summary.tiff_path is None
    assert all(os.path.exists(path) for path in summary.jpg_paths)


def test_export_results_can_write_tiff_only(tmp_path):
    results = {0: _result("page_001"), 1: _result("page_002")}
    options = ExportOptions(
        output_dir=str(tmp_path),
        write_jpg=False,
        write_tiff=True,
        jpeg_quality=90,
    )

    summary = export_results(results, "sample", options)

    assert summary.jpg_paths == []
    assert summary.tiff_path is not None
    assert os.path.exists(summary.tiff_path)
