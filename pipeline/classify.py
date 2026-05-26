import enum
import cv2
import numpy as np

class PageType(str, enum.Enum):
    DIGITAL = "digital"
    FLATBED = "flatbed"
    PHOTO = "photo"

def classify_page(image: np.ndarray) -> PageType:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(grad_x**2 + grad_y**2)
    edge_density = np.sum(mag > 30) / mag.size

    h, w = gray.shape
    center = gray[h//4:h//2, w//4:w//2]
    local_var = float(np.var(center.astype(np.float64)))

    if edge_density > 0.02 and local_var < 100:
        return PageType.DIGITAL
    elif local_var > 500:
        return PageType.PHOTO
    else:
        return PageType.FLATBED
