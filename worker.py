import os

import numpy as np

from PyQt6.QtCore import QThread, pyqtSignal
from pipeline.render import render_page, page_count
from pipeline.engine import PipelineEngine, PipelineResult
from config import ExportOptions, PipelineConfig, ProcessingMode
from export.jpg_writer import write_jpg_page
from export.manager import ExportSummary
from export.markdown_writer import MarkdownExportOptions, convert_pdf_to_markdown
from export.tiff_writer import write_multipage_tiff
from pipeline.analyze import analyze_sample_images, autotune_black_white, choose_sample_pages

class ScanWorker(QThread):
    progress = pyqtSignal(int, int)
    page_done = pyqtSignal(int, PipelineResult)
    finished = pyqtSignal(object)   # ExportSummary
    canceled = pyqtSignal(object)   # ExportSummary (partial — completed pages kept)
    error = pyqtSignal(str)

    def __init__(self, pdf_path: str, config: PipelineConfig, export_options: ExportOptions, basename: str):
        super().__init__()
        self.pdf_path = pdf_path
        self.config = config
        self.export_options = export_options
        self.basename = basename

    def run(self):
        try:
            total = page_count(self.pdf_path)
            engine = PipelineEngine(self.config)
            output_dir = os.path.join(self.export_options.output_dir, self.basename)
            os.makedirs(output_dir, exist_ok=True)

            jpg_paths: list[str] = []
            tiff_pages: list[np.ndarray] = []  # only retained when a TIFF is requested
            for i in range(total):
                if self.isInterruptionRequested():
                    # Pages already written stay on disk.
                    self.canceled.emit(ExportSummary(output_dir, jpg_paths, None))
                    return
                self.progress.emit(i + 1, total)
                image = render_page(self.pdf_path, i, self.config.target_size)
                result = engine.process(image, f"page_{i+1:03d}")

                # Write this page's JPG immediately so the folder fills as we go.
                if self.export_options.write_jpg:
                    jpg_paths.append(write_jpg_page(
                        result.final_image, output_dir, self.basename,
                        result.page_ref, self.export_options.jpeg_quality,
                    ))
                if self.export_options.write_tiff:
                    tiff_pages.append(result.final_image)

                self.page_done.emit(i, result)

            # A multi-page TIFF is a single file, so it can only be assembled
            # once every page is ready.
            tiff_path = None
            if self.export_options.write_tiff and tiff_pages:
                tiff_path = os.path.join(output_dir, f"{self.basename}.tiff")
                write_multipage_tiff(tiff_pages, tiff_path)

            self.finished.emit(ExportSummary(output_dir, jpg_paths, tiff_path))
        except Exception as e:
            self.error.emit(str(e))

    def cancel(self):
        self.requestInterruption()


class AnalysisWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)
    canceled = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, pdf_path: str, max_samples: int = 7,
                 mode: ProcessingMode = ProcessingMode.FAITHFUL_ENHANCED):
        super().__init__()
        self.pdf_path = pdf_path
        self.max_samples = max_samples
        self.mode = mode

    def run(self):
        try:
            total_pages = page_count(self.pdf_path)
            sampled_pages = choose_sample_pages(self.pdf_path, total_pages, self.max_samples)
            images = []
            for position, page_idx in enumerate(sampled_pages, start=1):
                if self.isInterruptionRequested():
                    self.canceled.emit()
                    return
                self.progress.emit(position, len(sampled_pages))
                images.append(render_page(self.pdf_path, page_idx, PipelineConfig.defaults().target_size))

            if self.mode == ProcessingMode.BLACK_WHITE_TEXT:
                recommendation = autotune_black_white(
                    images,
                    sampled_pages=sampled_pages,
                    progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
                    should_stop=self.isInterruptionRequested,
                )
                if recommendation is None:  # canceled mid-tune
                    self.canceled.emit()
                    return
            else:
                recommendation = analyze_sample_images(images, sampled_pages=sampled_pages)
            self.finished.emit(recommendation)
        except Exception as e:
            self.error.emit(str(e))

    def cancel(self):
        self.requestInterruption()


class PreviewWorker(QThread):
    """Processes a single, already-rendered page off the GUI thread.

    Reprocessing a 2K page runs the full enhance/threshold pipeline, which
    takes several seconds. Running it here keeps the window responsive instead
    of freezing while the preview regenerates.
    """

    finished = pyqtSignal(int, PipelineResult)  # row, result
    error = pyqtSignal(str)

    def __init__(self, config: PipelineConfig, image: np.ndarray, page_ref: str, row: int):
        super().__init__()
        self.config = config
        self.image = image
        self.page_ref = page_ref
        self.row = row

    def run(self):
        try:
            result = PipelineEngine(self.config).process(self.image, self.page_ref)
            self.finished.emit(self.row, result)
        except Exception as e:
            self.error.emit(str(e))


class MarkdownConvertWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, pdf_path: str, options: MarkdownExportOptions):
        super().__init__()
        self.pdf_path = pdf_path
        self.options = options

    def run(self):
        try:
            self.finished.emit(convert_pdf_to_markdown(self.pdf_path, self.options))
        except Exception as e:
            self.error.emit(str(e))
