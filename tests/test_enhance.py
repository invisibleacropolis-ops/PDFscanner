import numpy as np
from config import DenoiseSpeed, PipelineConfig
from pipeline.enhance import denoise, apply_clahe, sharpen


def test_denoise_speed_search_window_and_labels():
    assert DenoiseSpeed.FAST.search_window < DenoiseSpeed.QUALITY.search_window
    assert DenoiseSpeed.from_label("Fast") == DenoiseSpeed.FAST
    assert DenoiseSpeed.from_label("Quality") == DenoiseSpeed.QUALITY
    assert DenoiseSpeed.from_label(DenoiseSpeed.FAST.label) == DenoiseSpeed.FAST


def test_denoise_default_is_quality():
    assert PipelineConfig.defaults().denoise_speed == DenoiseSpeed.QUALITY


def test_denoise_passes_configured_search_window(monkeypatch):
    captured = {}

    def fake(img, dst, h, template, search):
        captured["search"] = search
        return img

    monkeypatch.setattr("pipeline.enhance.cv2.fastNlMeansDenoising", fake)
    img = np.zeros((20, 20), dtype=np.uint8)

    denoise(img, PipelineConfig(denoise_h=8.0, denoise_speed=DenoiseSpeed.FAST))
    assert captured["search"] == DenoiseSpeed.FAST.search_window

    denoise(img, PipelineConfig(denoise_h=8.0, denoise_speed=DenoiseSpeed.QUALITY))
    assert captured["search"] == DenoiseSpeed.QUALITY.search_window

def test_denoise_reduces_variance():
    img = (np.random.randn(200, 200) * 25 + 128).astype(np.uint8)
    result = denoise(img, PipelineConfig.defaults())
    assert np.var(result) < np.var(img)

def test_clahe_increases_contrast():
    img = np.ones((200, 200), dtype=np.uint8) * 128
    img[50:150, 50:150] = 200
    result = apply_clahe(img, PipelineConfig.defaults())
    assert result.std() > img.std()

def test_sharpen_default():
    img = np.ones((100, 100), dtype=np.uint8) * 200
    img[45:55, :] = 100
    result = sharpen(img, PipelineConfig.defaults())
    assert result.shape == img.shape

def test_denoise_returns_original_when_h_zero():
    img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    cfg = PipelineConfig(denoise_h=0)
    result = denoise(img, cfg)
    assert np.array_equal(result, img)
