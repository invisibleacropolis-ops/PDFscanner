import numpy as np
from dataclasses import dataclass, field
from config import PipelineConfig, ProcessingMode
from pipeline.steps import ClarityReport
from pipeline.classify import classify_page
from pipeline.preprocess import to_grayscale, deskew
from pipeline.clean import apply_cleanup, apply_threshold
from pipeline.quality import compute_clarity

@dataclass
class PipelineResult:
    page_ref: str
    page_type: str
    final_image: np.ndarray
    clarity_report: ClarityReport

class PipelineEngine:
    def __init__(self, config: PipelineConfig):
        self.config = config

    def process(self, image: np.ndarray, page_ref: str) -> PipelineResult:
        page_type = classify_page(image).value
        img = image.copy()

        if self.config.mode == ProcessingMode.BLACK_WHITE_TEXT:
            return self._process_black_white(img, page_ref, page_type)

        return self._process_faithful(img, page_ref, page_type)

    def _process_faithful(
        self,
        img: np.ndarray,
        page_ref: str,
        page_type: str,
    ) -> PipelineResult:
        img = self._enhance_faithful(img)
        report = compute_clarity(to_grayscale(img), page_type)
        return PipelineResult(
            page_ref=page_ref,
            page_type=page_type,
            final_image=img,
            clarity_report=report,
        )

    def _process_black_white(
        self,
        img: np.ndarray,
        page_ref: str,
        page_type: str,
    ) -> PipelineResult:
        # Convert to grayscale first: the output is binary, so color denoise
        # (the pipeline's dominant cost) would be ~2.5x wasted work. Enhancing
        # the single grayscale channel gives the same result far faster.
        img = to_grayscale(img)
        img = self._enhance_faithful(img)
        img = deskew(img, self.config)
        img = apply_threshold(img, self.config)
        report = compute_clarity(img, page_type)
        return PipelineResult(
            page_ref=page_ref,
            page_type=page_type,
            final_image=img,
            clarity_report=report,
        )

    def _enhance_faithful(self, img: np.ndarray) -> np.ndarray:
        return apply_cleanup(img, self.config)
