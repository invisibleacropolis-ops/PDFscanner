import numpy as np
import cv2
from pipeline.classify import classify_page, PageType

def test_classify_digital_born():
    img = np.ones((500, 500), dtype=np.uint8) * 255
    cv2.putText(img, "Hello World", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    result = classify_page(img)
    assert result in (PageType.DIGITAL, PageType.FLATBED)

def test_classify_photo_scan():
    img = (np.random.randn(500, 500) * 30 + 180).astype(np.uint8)
    img = np.clip(img, 0, 255)
    result = classify_page(img)
    assert result in (PageType.PHOTO, PageType.FLATBED)

def test_classify_handles_color_image():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    for i in range(0, 200, 20):
        img[i:i+2, 50:150] = 0
    result = classify_page(img)
    assert isinstance(result, PageType)
