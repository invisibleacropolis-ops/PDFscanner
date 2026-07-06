import cv2
import numpy as np
from config import PipelineConfig

def denoise(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    if config.denoise_h <= 0:
        return image
    search = config.denoise_speed.search_window
    if image.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, config.denoise_h,
                                                config.denoise_h, 7, search)
    return cv2.fastNlMeansDenoising(image, None, config.denoise_h, 7, search)

def apply_clahe(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    clahe = cv2.createCLAHE(clipLimit=config.clahe_clip,
                            tileGridSize=(config.clahe_tile, config.clahe_tile))
    return clahe.apply(gray)

def sharpen(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    if config.sharpen_amount <= 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), 3.0)
    return cv2.addWeighted(image, 1.0 + config.sharpen_amount,
                           blurred, -config.sharpen_amount, 0)
