import fitz
import numpy as np
import cv2

def upscale_to_2k(image: np.ndarray, target: int = 2560) -> np.ndarray:
    h, w = image.shape[:2]
    scale = target / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

def render_page(pdf_path: str, page_num: int, target_size: int = 2560) -> np.ndarray:
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    scale = target_size / max(page.rect.width, page.rect.height)
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img

def page_count(pdf_path: str) -> int:
    doc = fitz.open(pdf_path)
    count = len(doc)
    doc.close()
    return count
