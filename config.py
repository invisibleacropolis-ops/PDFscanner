from dataclasses import dataclass
from enum import Enum


class ProcessingMode(str, Enum):
    FAITHFUL_ENHANCED = "faithful_enhanced"
    BLACK_WHITE_TEXT = "black_white_text"

    @property
    def label(self) -> str:
        if self == ProcessingMode.BLACK_WHITE_TEXT:
            return "Black White Text"
        return "Faithful Enhanced"

    @classmethod
    def from_label(cls, label: str) -> "ProcessingMode":
        normalized = label.strip().lower().replace("-", " ")
        if normalized in {"black white text", "black white", "black_white_text"}:
            return cls.BLACK_WHITE_TEXT
        return cls.FAITHFUL_ENHANCED


class CleanupLevel(str, Enum):
    OFF = "off"
    LIGHT = "light"
    STANDARD = "standard"
    AGGRESSIVE = "aggressive"

    @property
    def label(self) -> str:
        return {
            CleanupLevel.OFF: "Off",
            CleanupLevel.LIGHT: "Light",
            CleanupLevel.STANDARD: "Standard",
            CleanupLevel.AGGRESSIVE: "Aggressive",
        }[self]

    @classmethod
    def from_label(cls, label: str) -> "CleanupLevel":
        normalized = label.strip().lower()
        for level in cls:
            if normalized in {level.value, level.label.lower()}:
                return level
        return cls.OFF


class DenoiseSpeed(str, Enum):
    QUALITY = "quality"
    FAST = "fast"

    @property
    def label(self) -> str:
        return "Fast" if self == DenoiseSpeed.FAST else "Quality"

    @property
    def search_window(self) -> int:
        # NL-means search window. Smaller = faster, slightly less denoising.
        return 13 if self == DenoiseSpeed.FAST else 21

    @classmethod
    def from_label(cls, label: str) -> "DenoiseSpeed":
        return cls.FAST if label.strip().lower() == "fast" else cls.QUALITY


class ThresholdMethod(str, Enum):
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    SAUVOLA = "sauvola"

    @property
    def label(self) -> str:
        if self == ThresholdMethod.SAUVOLA:
            return "Sauvola"
        return "Adaptive Gaussian"

    @classmethod
    def from_label(cls, label: str) -> "ThresholdMethod":
        normalized = label.strip().lower().replace("-", " ")
        if normalized in {"sauvola", "threshold sauvola"}:
            return cls.SAUVOLA
        return cls.ADAPTIVE_GAUSSIAN

@dataclass(frozen=True)
class PipelineConfig:
    mode: ProcessingMode = ProcessingMode.FAITHFUL_ENHANCED
    target_size: int = 2560
    margin_tolerance: int = 10
    deskew_angle: float = 0.0
    max_auto_deskew_angle: float = 5.0
    denoise_h: float = 10.0
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    sharpen_amount: float = 1.0
    threshold_block: int = 15
    threshold_c: int = 5
    cleanup_level: CleanupLevel = CleanupLevel.OFF
    threshold_method: ThresholdMethod = ThresholdMethod.ADAPTIVE_GAUSSIAN
    background_strength: float = 0.0
    morphology_strength: int = 0
    sauvola_window: int = 25
    sauvola_k: float = 0.2
    denoise_speed: DenoiseSpeed = DenoiseSpeed.QUALITY
    despeckle_size: int = 0      # max area (px^2) of black blobs to erase after threshold; 0 = off
    remove_borders: bool = False # clear large black regions touching the page edge

    @classmethod
    def defaults(cls, mode: ProcessingMode = ProcessingMode.FAITHFUL_ENHANCED):
        return cls(mode=mode)

    @classmethod
    def photo_scanned(cls):
        return cls(denoise_h=15.0, clahe_clip=3.0, sharpen_amount=1.5, threshold_block=19)

    @classmethod
    def digital_born(cls):
        return cls()

    @classmethod
    def flatbed_scan(cls):
        return cls(denoise_h=5.0, clahe_clip=2.0, sharpen_amount=1.0)


@dataclass(frozen=True)
class ExportOptions:
    output_dir: str
    write_jpg: bool = True
    write_tiff: bool = True
    jpeg_quality: int = 95
    overwrite: bool = True

APP_TITLE = "PDF Scanner"
DEFAULT_OUTPUT_DIR = "./output"
SUPPORTED_INPUTS = [".pdf"]
