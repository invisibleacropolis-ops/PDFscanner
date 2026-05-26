import cv2
import numpy as np

from config import CleanupLevel, PipelineConfig, ProcessingMode, ThresholdMethod
from pipeline.clean import apply_cleanup, apply_threshold
from pipeline.engine import PipelineEngine


def _document_image() -> np.ndarray:
    image = np.full((300, 220, 3), 235, dtype=np.uint8)
    cv2.putText(image, "Clean Text", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    cv2.putText(image, "More Text", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (45, 45, 45), 2)
    return image


def test_cleanup_levels_preserve_shape_and_orientation():
    image = _document_image()
    for level in (CleanupLevel.LIGHT, CleanupLevel.STANDARD, CleanupLevel.AGGRESSIVE):
        cleaned = apply_cleanup(image, PipelineConfig(cleanup_level=level))
        assert cleaned.shape == image.shape
        assert cleaned.shape[0] > cleaned.shape[1]


def test_faithful_cleanup_remains_non_binary():
    image = _document_image()
    config = PipelineConfig(cleanup_level=CleanupLevel.AGGRESSIVE)

    result = PipelineEngine(config).process(image, "faithful")

    assert result.final_image.ndim == 3
    assert len(np.unique(result.final_image)) > 2


def test_black_white_cleanup_returns_binary():
    image = _document_image()
    config = PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        cleanup_level=CleanupLevel.STANDARD,
    )

    result = PipelineEngine(config).process(image, "bw")

    assert result.final_image.ndim == 2
    assert set(np.unique(result.final_image)).issubset({0, 255})


def test_sauvola_threshold_returns_binary_output():
    image = cv2.cvtColor(_document_image(), cv2.COLOR_BGR2GRAY)
    config = PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        threshold_method=ThresholdMethod.SAUVOLA,
        sauvola_window=25,
        sauvola_k=0.2,
    )

    result = apply_threshold(image, config)

    assert set(np.unique(result)).issubset({0, 255})
