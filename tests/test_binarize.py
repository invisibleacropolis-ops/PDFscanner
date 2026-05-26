import numpy as np
from config import PipelineConfig
from pipeline.binarize import adaptive_binarize

def test_binarize_output_is_binary():
    img = np.random.randint(0, 256, (200, 200), dtype=np.uint8)
    result = adaptive_binarize(img, PipelineConfig.defaults())
    assert set(np.unique(result)).issubset({0, 255})

def test_binarize_respects_threshold():
    img = np.linspace(0, 255, 256).reshape(16, 16).astype(np.uint8)
    result = adaptive_binarize(img, PipelineConfig.defaults())
    assert np.sum(result == 255) > 0
    assert np.sum(result == 0) > 0

def test_binarize_color_image():
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    result = adaptive_binarize(img, PipelineConfig.defaults())
    assert result.ndim == 2
    assert set(np.unique(result)).issubset({0, 255})
