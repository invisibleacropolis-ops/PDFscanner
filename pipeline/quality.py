import cv2
import numpy as np
from skimage.filters import laplace
from pipeline.steps import ClarityReport

def blur_score(image: np.ndarray) -> float:
    lap = laplace(image.astype(np.float64))
    return float(np.clip(np.var(lap) / 100.0, 0, 100))

def contrast_score(image: np.ndarray) -> float:
    std = float(np.std(image))
    return min(std / 128.0 * 100.0, 100.0)

def noise_estimate(image: np.ndarray) -> float:
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    diff = image.astype(np.float64) - blurred.astype(np.float64)
    return float(np.clip(np.var(diff) / 100.0, 0, 100))

def edge_density_score(image: np.ndarray) -> float:
    edges = cv2.Canny(image, 50, 150)
    return float(np.sum(edges > 0) / edges.size * 100)

def binarization_quality(image: np.ndarray) -> float:
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n_components, labels = cv2.connectedComponents(binary)
    if n_components <= 1:
        return 0.0
    # One pass over the label image instead of one full scan per component:
    # bincount[i] is the pixel count of component i (index 0 is background).
    sizes = np.bincount(labels.ravel(), minlength=n_components)[1:]
    sizes = sizes[sizes > 5]
    if sizes.size == 0:
        return 0.0
    cv_val = float(np.std(sizes) / np.mean(sizes))
    return float(np.clip(100 - cv_val * 100, 0, 100))

def compute_clarity(image: np.ndarray, page_type: str = "") -> ClarityReport:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    b = blur_score(gray)
    c = contrast_score(gray)
    n = noise_estimate(gray)
    e = edge_density_score(gray)
    bq = binarization_quality(gray)
    overall = float(np.mean([b, c, 100 - n, e, bq]))
    return ClarityReport(
        blur_score=b, contrast_score=c, noise_estimate=n,
        edge_density=e, binarization_quality=bq,
        overall=overall, page_type=page_type
    )
