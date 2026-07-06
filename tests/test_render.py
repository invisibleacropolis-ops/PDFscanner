import numpy as np
import pytest
from config import PipelineConfig
from pipeline.render import render_page, upscale_to_2k, page_count

def test_upscale_to_2k_landscape():
    img = np.zeros((1000, 1500), dtype=np.uint8)
    result = upscale_to_2k(img, 2560)
    assert max(result.shape) == 2560

def test_upscale_to_2k_portrait():
    img = np.zeros((1500, 1000), dtype=np.uint8)
    result = upscale_to_2k(img, 2560)
    assert max(result.shape) == 2560

def test_upscale_preserves_aspect():
    img = np.zeros((800, 600), dtype=np.uint8)
    result = upscale_to_2k(img, 2560)
    h, w = result.shape
    assert abs(h / w - 800 / 600) < 0.01

def test_to_bgr_normalizes_channel_counts():
    from pipeline.render import _to_bgr

    cases = [
        np.zeros((4, 4), dtype=np.uint8),       # 2D grayscale
        np.zeros((4, 4, 1), dtype=np.uint8),    # single channel
        np.zeros((4, 4, 3), dtype=np.uint8),    # RGB
        np.zeros((4, 4, 4), dtype=np.uint8),    # RGBA
    ]
    for arr in cases:
        out = _to_bgr(arr)
        assert out.ndim == 3 and out.shape[2] == 3


def test_page_count():
    # Create a test PDF using PyMuPDF
    import fitz
    import tempfile
    import os
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    doc.new_page(width=612, height=792)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.pdf")
        doc.save(path)
        doc.close()
        assert page_count(path) == 2
