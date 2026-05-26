import cv2
import numpy as np
from config import PipelineConfig

def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def crop_margins(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    gray = to_grayscale(image)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return image
    x, y, w, h = cv2.boundingRect(coords)
    x = max(0, x - config.margin_tolerance)
    y = max(0, y - config.margin_tolerance)
    w = min(image.shape[1] - x, w + 2 * config.margin_tolerance)
    h = min(image.shape[0] - y, h + 2 * config.margin_tolerance)
    return image[y:y+h, x:x+w]

def deskew(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    if config.deskew_angle != 0.0:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, config.deskew_angle, 1.0)
        return cv2.warpAffine(image, rot_mat, (w, h),
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    gray = to_grayscale(image)
    coords = np.column_stack(np.where(gray < 128))
    if len(coords) < 100:
        return image
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = normalize_skew_angle(rect[2])
    if abs(angle) < 0.3:
        return image
    if abs(angle) > config.max_auto_deskew_angle:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, rot_mat, (w, h),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)

def normalize_skew_angle(angle: float) -> float:
    while angle <= -45:
        angle += 90
    while angle > 45:
        angle -= 90
    return angle

def perspective_correct(image: np.ndarray) -> np.ndarray:
    gray = to_grayscale(image)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    if len(approx) != 4:
        return image
    pts = approx.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    w = max(int(np.linalg.norm(rect[1] - rect[0])), int(np.linalg.norm(rect[3] - rect[2])))
    h = max(int(np.linalg.norm(rect[2] - rect[1])), int(np.linalg.norm(rect[3] - rect[0])))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (w, h),
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)
