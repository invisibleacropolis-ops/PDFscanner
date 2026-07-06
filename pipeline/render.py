import fitz
import numpy as np
import cv2

def _to_bgr(img: np.ndarray) -> np.ndarray:
    """Normalize a PyMuPDF pixmap array to 3-channel BGR.

    Pixmaps may come back as grayscale (1 channel), RGB (3) or RGBA (4)
    depending on the source page. Downstream stages assume 3-channel BGR, so
    a grayscale or alpha page would otherwise crash to_grayscale/denoise.
    """
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def upscale_to_2k(image: np.ndarray, target: int = 2560) -> np.ndarray:
    h, w = image.shape[:2]
    scale = target / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

def render_page(pdf_path: str, page_num: int, target_size: int = 2560) -> np.ndarray:
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_num]
        scale = target_size / max(page.rect.width, page.rect.height)
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat)
        # Copy out of the pixmap buffer before the document is closed.
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    finally:
        # Always release the handle; on Windows a leaked doc keeps the PDF locked.
        doc.close()
    return _to_bgr(img)

def page_count(pdf_path: str) -> int:
    doc = fitz.open(pdf_path)
    try:
        return len(doc)
    finally:
        doc.close()
