import numpy as np
import cv2
from pipeline.quality import compute_clarity, blur_score, contrast_score, edge_density_score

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
