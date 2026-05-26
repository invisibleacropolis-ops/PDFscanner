import numpy as np
import cv2
from config import PipelineConfig
from pipeline.preprocess import crop_margins, to_grayscale, deskew, perspective_correct

def test_to_grayscale_from_bgr():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    result = to_grayscale(img)
    assert result.ndim == 2

def test_to_grayscale_already_gray():
    img = np.zeros((100, 100), dtype=np.uint8)
    result = to_grayscale(img)
    assert result.ndim == 2

def test_crop_margins_white_border():
    img = np.ones((200, 200), dtype=np.uint8) * 255
    img[50:150, 40:160] = 0
    result = crop_margins(img, PipelineConfig.defaults())
    assert result.shape[0] < 200

def test_deskew_straight_image():
    img = np.zeros((200, 300), dtype=np.uint8)
    cv2.putText(img, "straight text", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    result = deskew(img, PipelineConfig.defaults())
    assert result.shape == img.shape

def test_deskew_with_angle_override():
    img = np.zeros((200, 300), dtype=np.uint8)
    cfg = PipelineConfig(deskew_angle=5.0)
    result = deskew(img, cfg)
    assert result.shape == img.shape

def test_perspective_correct_grayscale():
    img = np.ones((300, 300), dtype=np.uint8) * 255
    img[50:250, 50:250] = 100
    result = perspective_correct(img)
    assert result is not None
