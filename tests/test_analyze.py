import os

import cv2
import numpy as np

from config import CleanupLevel
from pipeline.analyze import analyze_pdf, analyze_sample_images, choose_sample_pages


def test_sampler_is_deterministic_and_includes_first_last():
    pdf_path = os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf"))

    first = choose_sample_pages(pdf_path, 14, max_samples=7)
    second = choose_sample_pages(pdf_path, 14, max_samples=7)

    assert first == second
    assert first[0] == 0
    assert first[-1] == 13
    assert len(first) == 7


def test_sampler_uses_all_pages_for_small_documents():
    assert choose_sample_pages("small.pdf", 5, max_samples=7) == [0, 1, 2, 3, 4]


def test_analyzer_returns_valid_recommendation_for_fixture():
    pdf_path = os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf"))

    recommendation = analyze_pdf(pdf_path)

    assert recommendation.sampled_pages == [0, 1, 2]
    assert 0 <= recommendation.metrics["contrast"] <= 100
    assert recommendation.cleanup_level in CleanupLevel
    assert recommendation.recommended_config.cleanup_level == recommendation.cleanup_level
    assert recommendation.rationale


def test_low_contrast_image_recommends_higher_clahe():
    image = np.full((240, 180), 180, dtype=np.uint8)
    cv2.putText(image, "low contrast", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 150, 1)

    recommendation = analyze_sample_images([image])

    assert recommendation.recommended_config.clahe_clip > 2.0


def test_noisy_image_recommends_higher_denoise():
    rng = np.random.default_rng(12)
    image = np.full((240, 180), 220, dtype=np.uint8)
    noise = rng.normal(0, 35, image.shape)
    noisy = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    recommendation = analyze_sample_images([noisy])

    assert recommendation.recommended_config.denoise_h > 10.0


def test_uneven_background_recommends_standard_or_stronger_cleanup():
    gradient = np.tile(np.linspace(150, 245, 220, dtype=np.uint8), (260, 1))
    cv2.putText(gradient, "uneven", (25, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 40, 2)

    recommendation = analyze_sample_images([gradient])

    assert recommendation.cleanup_level in {CleanupLevel.STANDARD, CleanupLevel.AGGRESSIVE}
