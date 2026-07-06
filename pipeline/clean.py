import cv2
import numpy as np

from config import CleanupLevel, PipelineConfig, ThresholdMethod
from pipeline.binarize import adaptive_binarize
from pipeline.enhance import apply_clahe, denoise, sharpen
from pipeline.preprocess import to_grayscale


# How strongly each cleanup level flattens uneven background illumination.
# This is the structural part of "Clean Images" that has no dedicated slider,
# so the chosen level governs it. Denoise / CLAHE / sharpen always come from the
# sliders (config) so the user stays in control of enhancement.
_BACKGROUND_FLOOR = {
    CleanupLevel.OFF: 0.0,
    CleanupLevel.LIGHT: 0.2,
    CleanupLevel.STANDARD: 0.45,
    CleanupLevel.AGGRESSIVE: 0.75,
}


def apply_cleanup(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    strength = max(config.background_strength, _BACKGROUND_FLOOR.get(config.cleanup_level, 0.0))
    img = image
    if strength > 0:
        img = _normalize_background(img, strength=strength)
    return _basic_enhance(img, config)


def apply_threshold(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    gray = to_grayscale(image)
    if config.threshold_method == ThresholdMethod.SAUVOLA:
        try:
            from skimage.filters import threshold_sauvola

            window = _odd_at_least(config.sauvola_window, 3)
            thresh = threshold_sauvola(gray, window_size=window, k=config.sauvola_k)
            binary = np.where(gray > thresh, 255, 0).astype(np.uint8)
        except Exception:
            binary = adaptive_binarize(gray, config)
    else:
        binary = adaptive_binarize(gray, config)

    strength = config.morphology_strength
    if config.cleanup_level == CleanupLevel.STANDARD:
        strength = max(strength, 1)
    elif config.cleanup_level == CleanupLevel.AGGRESSIVE:
        strength = max(strength, 2)
    if strength > 0:
        binary = _morphology_clean(binary, strength)
    if config.despeckle_size > 0:
        binary = despeckle(binary, config.despeckle_size)
    if config.remove_borders:
        binary = remove_border_artifacts(binary)
    return binary


def _basic_enhance(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    img = denoise(image, config)
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = apply_clahe(l_chan, config)
        img = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    else:
        img = apply_clahe(img, config)
    return sharpen(img, config)


def _normalize_background(image: np.ndarray, strength: float) -> np.ndarray:
    gray = to_grayscale(image)
    kernel_size = _odd_at_least(int(min(gray.shape[:2]) * 0.08), 31)
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    normalized = cv2.divide(gray, background, scale=255)
    blended_l = cv2.addWeighted(gray, 1.0 - strength, normalized, strength, 0)
    if image.ndim == 2:
        return blended_l

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    _, a_chan, b_chan = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((blended_l, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def _morphology_clean(binary: np.ndarray, strength: int) -> np.ndarray:
    k = max(1, min(3, int(strength)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)


def despeckle(binary: np.ndarray, max_area: int) -> np.ndarray:
    """Erase black connected components with area <= max_area px^2.

    Sizes are in pixels at the image's own resolution; callers working on
    downscaled images must scale max_area by the area ratio.
    """
    if max_area <= 0:
        return binary
    inverted = cv2.bitwise_not(binary)  # ink becomes foreground for CC analysis
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    if n <= 1:
        return binary
    remove = np.zeros(n, dtype=bool)
    remove[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    out = binary.copy()
    out[remove[labels]] = 255
    return out


def remove_border_artifacts(binary: np.ndarray) -> np.ndarray:
    """Clear large black components that touch the image edge.

    Targets scan shadows and dark photo surroundings. The 0.5%-of-page area
    floor spares ordinary glyphs that happen to touch a tight crop.
    """
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    if n <= 1:
        return binary
    border_ids = np.unique(np.concatenate(
        [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
    ))
    min_area = 0.005 * h * w
    remove = np.zeros(n, dtype=bool)
    for i in border_ids:
        if i != 0 and stats[i, cv2.CC_STAT_AREA] > min_area:
            remove[i] = True
    out = binary.copy()
    out[remove[labels]] = 255
    return out


def _odd_at_least(value: int, minimum: int) -> int:
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value
