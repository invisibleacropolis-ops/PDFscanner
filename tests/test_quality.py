import numpy as np
import cv2
from pipeline.quality import (
    compute_clarity,
    blur_score,
    contrast_score,
    edge_density_score,
    binarization_quality,
)

def test_blur_score_sharp_vs_blurry():
    sharp = np.zeros((200, 200), dtype=np.uint8)
    cv2.putText(sharp, "Sharp", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 3)
    blurry = cv2.GaussianBlur(sharp, (15, 15), 0)
    assert blur_score(sharp) > blur_score(blurry)

def test_contrast_score():
    flat = np.ones((200, 200), dtype=np.uint8) * 128
    varied = np.random.randint(0, 256, (200, 200), dtype=np.uint8)
    assert contrast_score(varied) > contrast_score(flat)

def test_compute_clarity_returns_valid_range():
    img = np.random.randint(0, 256, (300, 300), dtype=np.uint8)
    report = compute_clarity(img, "test")
    assert 0 <= report.overall <= 100
    assert 0 <= report.blur_score <= 100

def test_compute_clarity_color_image():
    img = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    report = compute_clarity(img, "test")
    assert report is not None
    assert 0 <= report.overall <= 100


def test_binarization_quality_blank_image_is_zero():
    assert binarization_quality(np.zeros((50, 50), dtype=np.uint8)) == 0.0


def test_binarization_quality_uniform_components_scores_high():
    # Three equally sized, separated foreground squares -> low size variation.
    img = np.zeros((100, 100), dtype=np.uint8)
    img[10:20, 10:20] = 255
    img[10:20, 45:55] = 255
    img[10:20, 80:90] = 255
    assert binarization_quality(img) > 95.0


def test_binarization_quality_varied_components_scores_lower():
    uniform = np.zeros((120, 120), dtype=np.uint8)
    uniform[10:20, 10:20] = 255
    uniform[10:20, 45:55] = 255
    uniform[10:20, 80:90] = 255

    varied = np.zeros((120, 120), dtype=np.uint8)
    varied[10:18, 10:18] = 255          # small
    varied[30:70, 30:90] = 255          # large
    assert binarization_quality(varied) < binarization_quality(uniform)
