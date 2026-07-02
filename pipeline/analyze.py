import hashlib
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np

from config import CleanupLevel, PipelineConfig, ThresholdMethod
from pipeline.binarize import adaptive_binarize
from pipeline.quality import blur_score, contrast_score, edge_density_score, noise_estimate
from pipeline.render import page_count, render_page
from pipeline.preprocess import to_grayscale


INK_RECALL_GATE = 0.85       # candidates must keep >= 85% of reference ink
SPECKLE_SATURATION = 400.0   # tiny blobs per megapixel that maps to penalty 1.0
SPECKLE_MAX_AREA = 6         # px^2: blobs this small count as speckle


@dataclass(frozen=True)
class BWScore:
    ink_recall: float
    cleanliness: float
    speckle_penalty: float
    passed_gate: bool
    total: float


def score_bw_cleanliness(binary: np.ndarray, reference_gray: np.ndarray) -> BWScore:
    """Score a binarized page against the enhanced grayscale it came from.

    Reference ink is a conservative Otsu split of the grayscale. The ink-recall
    gate stops trivially-white or stroke-destroying outputs from winning.
    """
    _, ref = cv2.threshold(reference_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ref_ink = ref == 0
    ink_total = int(np.count_nonzero(ref_ink))
    if ink_total == 0:
        recall = 1.0  # blank reference: nothing to preserve
    else:
        recall = float(np.count_nonzero((binary == 0) & ref_ink)) / ink_total

    bg_total = int(np.count_nonzero(~ref_ink))
    if bg_total == 0:
        cleanliness = 1.0
    else:
        cleanliness = float(np.count_nonzero((binary == 255) & ~ref_ink)) / bg_total

    inverted = cv2.bitwise_not(binary)
    n, _, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    tiny = int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] < SPECKLE_MAX_AREA)) if n > 1 else 0
    speckle_density = tiny / (binary.size / 1e6)
    speckle_penalty = min(1.0, speckle_density / SPECKLE_SATURATION)

    return BWScore(
        ink_recall=recall,
        cleanliness=cleanliness,
        speckle_penalty=speckle_penalty,
        passed_gate=recall >= INK_RECALL_GATE,
        total=cleanliness - 0.5 * speckle_penalty,
    )


@dataclass(frozen=True)
class AnalysisRecommendation:
    recommended_config: PipelineConfig
    cleanup_level: CleanupLevel
    sampled_pages: list[int]
    metrics: dict[str, float]
    rationale: str


def choose_sample_pages(pdf_path: str, total_pages: int, max_samples: int = 7) -> list[int]:
    if total_pages <= 0:
        return []
    if total_pages <= 5:
        return list(range(total_pages))

    interior_count = max(0, min(max_samples, total_pages) - 2)
    interior = list(range(1, total_pages - 1))
    rng = random.Random(_seed_for_pdf(pdf_path, total_pages))
    selected = sorted(rng.sample(interior, min(interior_count, len(interior))))
    return [0, *selected, total_pages - 1]


def analyze_pdf(pdf_path: str, max_samples: int = 7) -> AnalysisRecommendation:
    total = page_count(pdf_path)
    sampled_pages = choose_sample_pages(pdf_path, total, max_samples=max_samples)
    images = [render_page(pdf_path, idx, PipelineConfig.defaults().target_size) for idx in sampled_pages]
    return analyze_sample_images(images, sampled_pages=sampled_pages)


def analyze_sample_images(
    images: list[np.ndarray],
    sampled_pages: list[int] | None = None,
) -> AnalysisRecommendation:
    if not images:
        config = PipelineConfig.defaults()
        return AnalysisRecommendation(config, CleanupLevel.OFF, [], {}, "No pages were available to analyze.")

    page_metrics = [_measure_image(image) for image in images]
    metrics = {
        key: float(np.mean([m[key] for m in page_metrics]))
        for key in page_metrics[0].keys()
    }
    config, cleanup, rationale = _recommend_from_metrics(metrics)
    return AnalysisRecommendation(
        recommended_config=config,
        cleanup_level=cleanup,
        sampled_pages=sampled_pages or list(range(len(images))),
        metrics=metrics,
        rationale=rationale,
    )


def _measure_image(image: np.ndarray) -> dict[str, float]:
    gray = to_grayscale(image)
    background = cv2.GaussianBlur(gray, (0, 0), 31)
    foreground = float(np.mean(gray < 180) * 100.0)
    color_presence = 0.0
    if image.ndim == 3:
        b, g, r = cv2.split(image)
        color_presence = float(np.mean(np.abs(r.astype(np.int16) - g.astype(np.int16)) + np.abs(g.astype(np.int16) - b.astype(np.int16))))
    binary = adaptive_binarize(gray, PipelineConfig.defaults())
    black_density = float(np.mean(binary == 0) * 100.0)
    return {
        "brightness": float(np.mean(gray)),
        "contrast": contrast_score(gray),
        "blur": blur_score(gray),
        "noise": noise_estimate(gray),
        "edge_density": edge_density_score(gray),
        "foreground_density": foreground,
        "background_unevenness": float(np.std(background)),
        "color_presence": color_presence,
        "binarization_density": black_density,
    }


def _recommend_from_metrics(metrics: dict[str, float]) -> tuple[PipelineConfig, CleanupLevel, str]:
    contrast = metrics["contrast"]
    noise = metrics["noise"]
    noise_signal = max(noise, metrics["edge_density"] / 2.0)
    uneven = metrics["background_unevenness"]
    blur = metrics["blur"]
    foreground = metrics["foreground_density"]

    cleanup = CleanupLevel.OFF
    if uneven > 18 or noise_signal > 18:
        cleanup = CleanupLevel.STANDARD
    if uneven > 30 or noise_signal > 35 or foreground > 45:
        cleanup = CleanupLevel.AGGRESSIVE
    if cleanup == CleanupLevel.OFF and (contrast < 20 or blur < 1.0):
        cleanup = CleanupLevel.LIGHT

    denoise_h = 8.0
    if noise_signal > 12:
        denoise_h = 12.0
    if noise_signal > 25:
        denoise_h = 16.0

    clahe_clip = 2.0
    if contrast < 35:
        clahe_clip = 2.8
    if contrast < 20:
        clahe_clip = 3.5

    sharpen = 0.8 if blur > 4 else 1.2
    threshold_block = 15
    threshold_c = 5
    if uneven > 18:
        threshold_block = 25
        threshold_c = 7
    if uneven > 30:
        threshold_block = 35
        threshold_c = 9

    threshold_method = ThresholdMethod.ADAPTIVE_GAUSSIAN
    sauvola_window = 25
    sauvola_k = 0.2
    morphology_strength = 0
    background_strength = 0.0
    if cleanup == CleanupLevel.STANDARD:
        background_strength = 0.45
        morphology_strength = 1
    elif cleanup == CleanupLevel.AGGRESSIVE:
        background_strength = 0.75
        morphology_strength = 2
        threshold_method = ThresholdMethod.SAUVOLA
        sauvola_window = 35

    config = PipelineConfig(
        denoise_h=denoise_h,
        clahe_clip=clahe_clip,
        sharpen_amount=sharpen,
        threshold_block=threshold_block,
        threshold_c=threshold_c,
        cleanup_level=cleanup,
        threshold_method=threshold_method,
        background_strength=background_strength,
        morphology_strength=morphology_strength,
        sauvola_window=sauvola_window,
        sauvola_k=sauvola_k,
    )
    rationale = (
        f"Sampled contrast {contrast:.1f}, noise {noise:.1f}, "
        f"background unevenness {uneven:.1f}; recommended {cleanup.label} cleanup."
    )
    return config, cleanup, rationale


def _seed_for_pdf(pdf_path: str, total_pages: int) -> int:
    try:
        stat = os.stat(pdf_path)
        payload = f"{os.path.abspath(pdf_path)}:{stat.st_size}:{int(stat.st_mtime)}:{total_pages}"
    except OSError:
        payload = f"{pdf_path}:{total_pages}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)
