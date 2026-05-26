import cv2
import numpy as np

from config import CleanupLevel, PipelineConfig, ThresholdMethod
from pipeline.binarize import adaptive_binarize
from pipeline.enhance import apply_clahe, denoise, sharpen
from pipeline.preprocess import to_grayscale


def apply_cleanup(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    level = config.cleanup_level
    if level == CleanupLevel.OFF:
        return _basic_enhance(image, config)
    if level == CleanupLevel.LIGHT:
        return _basic_enhance(image, _with_cleanup_defaults(config, denoise_h=8, clahe_clip=2.2, sharpen=0.8))
    if level == CleanupLevel.STANDARD:
        img = _normalize_background(image, strength=max(config.background_strength, 0.45))
        return _basic_enhance(img, _with_cleanup_defaults(config, denoise_h=10, clahe_clip=2.6, sharpen=1.1))

    img = _normalize_background(image, strength=max(config.background_strength, 0.75))
    aggressive = _with_cleanup_defaults(config, denoise_h=14, clahe_clip=3.2, sharpen=1.35)
    img = denoise(img, aggressive)
    return _basic_enhance(img, aggressive, skip_denoise=True)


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
    return binary


def _basic_enhance(image: np.ndarray, config: PipelineConfig, skip_denoise: bool = False) -> np.ndarray:
    img = image.copy()
    if not skip_denoise:
        img = denoise(img, config)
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


def _with_cleanup_defaults(
    config: PipelineConfig,
    denoise_h: float,
    clahe_clip: float,
    sharpen: float,
) -> PipelineConfig:
    return PipelineConfig(
        mode=config.mode,
        target_size=config.target_size,
        margin_tolerance=config.margin_tolerance,
        deskew_angle=config.deskew_angle,
        max_auto_deskew_angle=config.max_auto_deskew_angle,
        denoise_h=max(config.denoise_h, denoise_h),
        clahe_clip=max(config.clahe_clip, clahe_clip),
        clahe_tile=config.clahe_tile,
        sharpen_amount=max(config.sharpen_amount, sharpen),
        threshold_block=config.threshold_block,
        threshold_c=config.threshold_c,
        cleanup_level=config.cleanup_level,
        threshold_method=config.threshold_method,
        background_strength=config.background_strength,
        morphology_strength=config.morphology_strength,
        sauvola_window=config.sauvola_window,
        sauvola_k=config.sauvola_k,
    )


def _odd_at_least(value: int, minimum: int) -> int:
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value
