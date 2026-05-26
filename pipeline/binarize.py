import cv2
import numpy as np
from config import PipelineConfig

def adaptive_binarize(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    block = config.threshold_block
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, block, config.threshold_c)
