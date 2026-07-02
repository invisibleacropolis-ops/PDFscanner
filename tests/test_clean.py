import cv2
import numpy as np

from config import CleanupLevel, PipelineConfig, ProcessingMode, ThresholdMethod
from pipeline.clean import apply_cleanup, apply_threshold
from pipeline.engine import PipelineEngine


def _document_image() -> np.ndarray:
    image = np.full((300, 220, 3), 235, dtype=np.uint8)
    cv2.putText(image, "Clean Text", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    cv2.putText(image, "More Text", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (45, 45, 45), 2)
    return image


def test_cleanup_levels_preserve_shape_and_orientation():
    image = _document_image()
    for level in (CleanupLevel.LIGHT, CleanupLevel.STANDARD, CleanupLevel.AGGRESSIVE):
        cleaned = apply_cleanup(image, PipelineConfig(cleanup_level=level))
        assert cleaned.shape == image.shape
        assert cleaned.shape[0] > cleaned.shape[1]


def test_slider_denoise_is_authoritative_under_cleanup():
    # With a cleanup level selected, the denoise slider must still control the
    # output. The old presets floored denoise up to a minimum, so denoise_h=0
    # and denoise_h=10 produced identical images under Standard cleanup.
    image = _document_image()
    no_denoise = apply_cleanup(image, PipelineConfig(cleanup_level=CleanupLevel.STANDARD, denoise_h=0.0))
    heavy_denoise = apply_cleanup(image, PipelineConfig(cleanup_level=CleanupLevel.STANDARD, denoise_h=10.0))
    assert not np.array_equal(no_denoise, heavy_denoise)


def test_light_cleanup_differs_from_off():
    # Light must remain a distinct step from Off even though enhancement values
    # now come straight from the sliders.
    image = _document_image()
    off = apply_cleanup(image, PipelineConfig(cleanup_level=CleanupLevel.OFF))
    light = apply_cleanup(image, PipelineConfig(cleanup_level=CleanupLevel.LIGHT))
    assert not np.array_equal(off, light)


def test_faithful_cleanup_remains_non_binary():
    image = _document_image()
    config = PipelineConfig(cleanup_level=CleanupLevel.AGGRESSIVE)

    result = PipelineEngine(config).process(image, "faithful")

    assert result.final_image.ndim == 3
    assert len(np.unique(result.final_image)) > 2


def test_black_white_cleanup_returns_binary():
    image = _document_image()
    config = PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        cleanup_level=CleanupLevel.STANDARD,
    )

    result = PipelineEngine(config).process(image, "bw")

    assert result.final_image.ndim == 2
    assert set(np.unique(result.final_image)).issubset({0, 255})


def test_despeckle_removes_small_blobs_keeps_large():
    from pipeline.clean import despeckle

    img = np.full((100, 100), 255, dtype=np.uint8)
    img[10:12, 10:12] = 0      # 4 px2 speckle -> removed
    img[40:52, 40:52] = 0      # 144 px2 diacritic-sized dot -> kept
    out = despeckle(img, 8)
    assert np.all(out[10:12, 10:12] == 255)
    assert np.all(out[40:52, 40:52] == 0)


def test_despeckle_zero_is_noop():
    from pipeline.clean import despeckle

    img = np.full((50, 50), 255, dtype=np.uint8)
    img[10:11, 10:11] = 0
    out = despeckle(img, 0)
    assert np.array_equal(out, img)


def test_config_has_despeckle_default_off():
    assert PipelineConfig.defaults().despeckle_size == 0


def test_remove_border_artifacts_clears_frame_keeps_interior_text():
    from pipeline.clean import remove_border_artifacts

    img = np.full((200, 200), 255, dtype=np.uint8)
    img[:8, :] = 0
    img[-8:, :] = 0
    img[:, :8] = 0
    img[:, -8:] = 0            # dark frame, area far above 0.5% of page
    img[100:110, 100:130] = 0  # interior text block
    out = remove_border_artifacts(img)
    assert np.all(out[:8, :] == 255)
    assert np.all(out[:, -8:] == 255)
    assert np.all(out[100:110, 100:130] == 0)


def test_remove_border_artifacts_keeps_small_edge_touching_glyph():
    from pipeline.clean import remove_border_artifacts

    img = np.full((200, 200), 255, dtype=np.uint8)
    img[0:6, 90:96] = 0  # 36 px2 glyph touching top edge, well under 0.5% (=200 px2)
    out = remove_border_artifacts(img)
    assert np.all(out[0:6, 90:96] == 0)


def test_config_has_remove_borders_default_off():
    assert PipelineConfig.defaults().remove_borders is False


def test_apply_threshold_invokes_despeckle_and_border_removal(monkeypatch):
    import pipeline.clean as clean_mod

    calls = []
    monkeypatch.setattr(clean_mod, "despeckle",
                        lambda b, a: (calls.append(("despeckle", a)), b)[1])
    monkeypatch.setattr(clean_mod, "remove_border_artifacts",
                        lambda b: (calls.append(("borders",)), b)[1])
    gray = cv2.cvtColor(_document_image(), cv2.COLOR_BGR2GRAY)
    config = PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        despeckle_size=8,
        remove_borders=True,
    )
    apply_threshold(gray, config)
    assert ("despeckle", 8) in calls
    assert ("borders",) in calls


def test_sauvola_threshold_returns_binary_output():
    image = cv2.cvtColor(_document_image(), cv2.COLOR_BGR2GRAY)
    config = PipelineConfig(
        mode=ProcessingMode.BLACK_WHITE_TEXT,
        threshold_method=ThresholdMethod.SAUVOLA,
        sauvola_window=25,
        sauvola_k=0.2,
    )

    result = apply_threshold(image, config)

    assert set(np.unique(result)).issubset({0, 255})
