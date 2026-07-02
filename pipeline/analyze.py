import hashlib
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np

from config import CleanupLevel, DenoiseSpeed, PipelineConfig, ProcessingMode, ThresholdMethod
from pipeline.binarize import adaptive_binarize
from pipeline.clean import apply_cleanup, apply_threshold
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


TUNING_MAX_DIM = 1200
FULL_RES_TARGET = 2560
# Stage 1 (expensive, cached per page): (denoise_h, background_strength).
# Strengths restricted to {0.45, 0.75} so the winner maps to Standard/Aggressive.
ENHANCE_VARIANTS = ((8.0, 0.45), (12.0, 0.45), (16.0, 0.75), (20.0, 0.75))
# Stage 2 (cheap, swept on the cached enhanced image).
THRESHOLD_BLOCKS = (25, 35, 51)
THRESHOLD_CS = (7, 10)
DESPECKLE_SIZES_FULL = (0, 12, 24)   # px^2 at full 2560px resolution
BORDER_OPTIONS = (False, True)


def _downscale(image: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def _level_for_strength(background_strength: float) -> CleanupLevel:
    return CleanupLevel.STANDARD if background_strength <= 0.45 else CleanupLevel.AGGRESSIVE


def _candidate_config(denoise_h: float, background_strength: float,
                      block: int = 25, c: int = 7,
                      despeckle_size: int = 0,
                      remove_borders: bool = False) -> PipelineConfig:
    level = _level_for_strength(background_strength)
    return PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        denoise_h=denoise_h,
        cleanup_level=level,
        background_strength=background_strength,
        morphology_strength=1 if level == CleanupLevel.STANDARD else 2,
        threshold_block=block,
        threshold_c=c,
        threshold_method=ThresholdMethod.ADAPTIVE_GAUSSIAN,
        despeckle_size=despeckle_size,
        remove_borders=remove_borders,
        denoise_speed=DenoiseSpeed.FAST,  # tuning always uses Fast for speed
    )


def autotune_black_white(
    images: list[np.ndarray],
    sampled_pages: list[int] | None = None,
    progress_cb=None,
    should_stop=None,
) -> AnalysisRecommendation | None:
    """Closed-loop parameter search for Black/White mode.

    Tries every enhance variant x threshold/cleanup combo on downscaled sample
    pages, scores the actual binary output, and recommends the best scorer.
    Returns None if should_stop() fires; falls back to the metric heuristic if
    no candidate preserves enough ink or no images were provided.
    """
    if not images:
        return analyze_sample_images(images, sampled_pages=sampled_pages)

    small = [_downscale(img, TUNING_MAX_DIM) for img in images]
    # despeckle areas scale with resolution^2
    area_scale = (TUNING_MAX_DIM / FULL_RES_TARGET) ** 2
    combos = [
        (block, c, size_full, borders)
        for block in THRESHOLD_BLOCKS
        for c in THRESHOLD_CS
        for size_full in DESPECKLE_SIZES_FULL
        for borders in BORDER_OPTIONS
    ]
    total_steps = len(ENHANCE_VARIANTS) * len(small)
    step = 0
    page_scores: dict[tuple, list[BWScore]] = {}

    for denoise_h, bg in ENHANCE_VARIANTS:
        enhance_cfg = _candidate_config(denoise_h, bg)
        for img in small:
            if should_stop is not None and should_stop():
                return None
            enhanced = to_grayscale(apply_cleanup(img, enhance_cfg))
            for block, c, size_full, borders in combos:
                size_tuning = int(round(size_full * area_scale)) if size_full else 0
                cfg = _candidate_config(denoise_h, bg, block, c, size_tuning, borders)
                binary = apply_threshold(enhanced, cfg)
                key = (denoise_h, bg, block, c, size_full, borders)
                page_scores.setdefault(key, []).append(
                    score_bw_cleanliness(binary, enhanced)
                )
            step += 1
            if progress_cb is not None:
                progress_cb(step, total_steps)

    def aggregate(scores: list[BWScore]) -> tuple[bool, float, float, float]:
        passed = min(s.ink_recall for s in scores) >= INK_RECALL_GATE
        return (
            passed,
            float(np.mean([s.total for s in scores])),
            float(np.mean([s.cleanliness for s in scores])),
            float(np.mean([s.ink_recall for s in scores])),
        )

    candidates = {k: aggregate(v) for k, v in page_scores.items()}
    passing = {k: v for k, v in candidates.items() if v[0]}
    if not passing:
        return analyze_sample_images(images, sampled_pages=sampled_pages)

    winner = max(passing, key=lambda k: passing[k][1])
    denoise_h, bg, block, c, size_full, borders = winner
    _, w_total, w_clean, w_recall = passing[winner]

    baseline = analyze_sample_images(images, sampled_pages=sampled_pages)
    base_cfg = baseline.recommended_config
    level = _level_for_strength(bg)
    config = PipelineConfig(
        denoise_h=denoise_h,
        clahe_clip=base_cfg.clahe_clip,          # not searched; heuristic value
        sharpen_amount=base_cfg.sharpen_amount,  # not searched; heuristic value
        threshold_block=block,
        threshold_c=c,
        cleanup_level=level,
        threshold_method=ThresholdMethod.ADAPTIVE_GAUSSIAN,
        background_strength=bg,
        morphology_strength=1 if level == CleanupLevel.STANDARD else 2,
        despeckle_size=size_full,
        remove_borders=borders,
    )
    metrics = dict(baseline.metrics)
    metrics.update({
        "autotune_score": w_total,
        "autotune_cleanliness": w_clean,
        "autotune_ink_recall": w_recall,
    })
    rationale = (
        f"Auto-tuned on {len(images)} page(s): tested "
        f"{len(ENHANCE_VARIANTS) * len(combos)} configurations; best scored "
        f"{w_clean * 100:.0f}/100 cleanliness with {w_recall * 100:.0f}% text preserved."
    )
    return AnalysisRecommendation(
        recommended_config=config,
        cleanup_level=level,
        sampled_pages=sampled_pages or list(range(len(images))),
        metrics=metrics,
        rationale=rationale,
    )


def _seed_for_pdf(pdf_path: str, total_pages: int) -> int:
    try:
        stat = os.stat(pdf_path)
        payload = f"{os.path.abspath(pdf_path)}:{stat.st_size}:{int(stat.st_mtime)}:{total_pages}"
    except OSError:
        payload = f"{pdf_path}:{total_pages}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)
