import os
import tempfile
import numpy as np
import cv2
from pipeline.engine import PipelineEngine
from export.jpg_writer import write_jpg_pages
from export.tiff_writer import write_multipage_tiff
from config import PipelineConfig, ProcessingMode

def test_engine_processes_image():
    engine = PipelineEngine(PipelineConfig.defaults())
    img = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    result = engine.process(img, "test_page")
    assert result.final_image is not None
    assert result.final_image.shape == img.shape
    assert result.final_image.ndim == 3
    assert not set(np.unique(result.final_image)).issubset({0, 255})
    assert result.clarity_report is not None
    assert result.page_type is not None

def test_pipeline_result_only_retains_final_image():
    # original_image / enhanced_image were dead weight retained for every page
    # (gigabytes on long books). Only final_image is kept now.
    from dataclasses import fields
    from pipeline.engine import PipelineResult

    names = {f.name for f in fields(PipelineResult)}
    assert "final_image" in names
    assert "original_image" not in names
    assert "enhanced_image" not in names


def test_black_white_mode_outputs_binary_image():
    engine = PipelineEngine(PipelineConfig.defaults(mode=ProcessingMode.BLACK_WHITE_TEXT))
    img = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    result = engine.process(img, "bw_page")
    assert result.final_image.ndim == 2
    assert set(np.unique(result.final_image)).issubset({0, 255})

def test_faithful_mode_does_not_rotate_upright_page_with_vertical_content():
    engine = PipelineEngine(PipelineConfig.defaults(mode=ProcessingMode.FAITHFUL_ENHANCED))
    img = np.full((500, 300), 255, dtype=np.uint8)
    cv2.putText(img, "MAY DIE", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.line(img, (260, 60), (260, 430), 0, 5)

    result = engine.process(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), "upright")

    assert result.final_image.shape[:2] == img.shape
    dark = np.argwhere(cv2.cvtColor(result.final_image, cv2.COLOR_BGR2GRAY) < 128)
    y_min, x_min = dark.min(axis=0)
    y_max, x_max = dark.max(axis=0)
    assert (y_max - y_min) > (x_max - x_min)

def test_engine_skips_perspective_for_digital():
    engine = PipelineEngine(PipelineConfig.defaults())
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    cv2.putText(img, "Text", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    result = engine.process(img, "digital_test")
    assert result.page_type in ("digital", "flatbed")
