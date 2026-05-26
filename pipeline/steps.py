from enum import Enum, auto
from dataclasses import dataclass, field
import numpy as np
from typing import Optional, Callable

class Step(Enum):
    RENDER = auto()
    CLASSIFY = auto()
    CROP = auto()
    GRAYSCALE = auto()
    DESKEW = auto()
    PERSPECTIVE = auto()
    DENOISE = auto()
    CLAHE = auto()
    SHARPEN = auto()
    THRESHOLD = auto()
    SCORE = auto()

@dataclass
class StepResult:
    step: Step
    image: np.ndarray
    metadata: dict = field(default_factory=dict)
    skipped: bool = False

@dataclass
class ClarityReport:
    blur_score: float
    contrast_score: float
    noise_estimate: float
    edge_density: float
    binarization_quality: float
    overall: float
    page_type: str = ""

PipelineFunc = Callable[[np.ndarray, "PipelineConfig"], StepResult]
