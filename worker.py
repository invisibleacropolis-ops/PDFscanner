from PyQt6.QtCore import QThread, pyqtSignal
from pipeline.render import render_page, page_count
from pipeline.engine import PipelineEngine, PipelineResult
from config import PipelineConfig
from pipeline.analyze import analyze_sample_images, choose_sample_pages

class ScanWorker(QThread):
    progress = pyqtSignal(int, int)
    page_done = pyqtSignal(int, PipelineResult)
    finished = pyqtSignal(dict)
    canceled = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, pdf_path: str, config: PipelineConfig):
        super().__init__()
        self.pdf_path = pdf_path
        self.config = config

    def run(self):
        try:
            total = page_count(self.pdf_path)
            engine = PipelineEngine(self.config)
            results = {}
            for i in range(total):
                if self.isInterruptionRequested():
                    self.canceled.emit(results)
                    return
                self.progress.emit(i + 1, total)
                image = render_page(self.pdf_path, i, self.config.target_size)
                result = engine.process(image, f"page_{i+1:03d}")
                results[i] = result
                self.page_done.emit(i, result)
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))

    def cancel(self):
        self.requestInterruption()


class AnalysisWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)
    canceled = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, pdf_path: str, max_samples: int = 7):
        super().__init__()
        self.pdf_path = pdf_path
        self.max_samples = max_samples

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
            self.finished.emit(analyze_sample_images(images, sampled_pages=sampled_pages))
        except Exception as e:
            self.error.emit(str(e))

    def cancel(self):
        self.requestInterruption()
