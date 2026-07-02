import os
from pathlib import Path

from PyQt6.QtCore import Qt, QSettings, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config import (
    APP_TITLE,
    DEFAULT_OUTPUT_DIR,
    CleanupLevel,
    DenoiseSpeed,
    ExportOptions,
    PipelineConfig,
    ProcessingMode,
    ThresholdMethod,
)
from export.manager import ExportSummary
from export.markdown_writer import MarkdownExportOptions, MarkdownExportSummary
from gui.widgets.image_viewer import ImageViewer
from gui.widgets.param_slider import ParamSlider
from pipeline.analyze import AnalysisRecommendation
from pipeline.render import page_count, render_page
from worker import AnalysisWorker, MarkdownConvertWorker, PreviewWorker, ScanWorker


class MainWindow(QMainWindow):
    def __init__(self, settings_path: str | None = None):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setMinimumSize(1200, 800)
        self.setAcceptDrops(True)

        self.settings = self._create_settings(settings_path)
        self.pdf_path: str | None = None
        self.total_pages = 0
        self.results = {}            # heavy: PipelineResult incl. final_image (bounded LRU)
        self._page_reports = {}      # light: ClarityReport per page (kept for every page)
        self.rendered_pages = {}
        self._preview_cache_limit = 12   # rendered originals kept in memory
        self._results_cache_limit = 24   # processed page images kept in memory
        self.worker: ScanWorker | None = None
        self.analysis_worker: AnalysisWorker | None = None
        self.markdown_worker: MarkdownConvertWorker | None = None
        self.preview_worker: PreviewWorker | None = None
        self.last_export_summary: ExportSummary | None = None
        self.last_markdown_summary: MarkdownExportSummary | None = None
        self.pending_recommendation: AnalysisRecommendation | None = None
        self._loading_settings = False

        self._build_ui()
        self._setup_menu()
        self._connect_signals()
        self.load_settings()
        self._set_idle_state()

    def _create_settings(self, settings_path: str | None) -> QSettings:
        if settings_path:
            return QSettings(settings_path, QSettings.Format.IniFormat)
        return QSettings("PDFscanner", "PDF Scanner")

    def _build_ui(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        self.setCentralWidget(root)

        top = QHBoxLayout()
        self.open_btn = QPushButton("Open PDF...")
        self.convert_btn = QPushButton("Convert")
        self.file_label = QLabel("No PDF loaded")
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Choose output folder")
        self.output_dir_btn = QPushButton("Output...")
        top.addWidget(self.open_btn)
        top.addWidget(self.convert_btn)
        top.addWidget(self.file_label, 2)
        top.addWidget(QLabel("Output"))
        top.addWidget(self.output_dir_edit, 2)
        top.addWidget(self.output_dir_btn)
        outer.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Pages"))
        self.page_list = QListWidget()
        self.page_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        left_layout.addWidget(self.page_list, 1)
        splitter.addWidget(left)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(4, 0, 4, 0)
        preview_bar = QHBoxLayout()
        self.preview_mode_combo = QComboBox()
        self.preview_mode_combo.addItems(["Original", "Processed"])
        self.fit_check = QCheckBox("Fit")
        self.fit_check.setChecked(True)
        self.zoom_out_btn = QPushButton("-")
        self.zoom_in_btn = QPushButton("+")
        self.zoom_reset_btn = QPushButton("Reset")
        preview_bar.addWidget(QLabel("Preview"))
        preview_bar.addWidget(self.preview_mode_combo)
        preview_bar.addStretch()
        preview_bar.addWidget(self.fit_check)
        preview_bar.addWidget(self.zoom_out_btn)
        preview_bar.addWidget(self.zoom_in_btn)
        preview_bar.addWidget(self.zoom_reset_btn)
        center_layout.addLayout(preview_bar)
        self.preview_viewer = ImageViewer()
        center_layout.addWidget(self.preview_viewer, 1)
        splitter.addWidget(center)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            ProcessingMode.FAITHFUL_ENHANCED.label,
            ProcessingMode.BLACK_WHITE_TEXT.label,
        ])
        self.jpg_check = QCheckBox("Per-page JPG")
        self.tiff_check = QCheckBox("Multi-page TIFF")
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(95)
        form.addRow("Mode", self.mode_combo)
        self.cleanup_combo = QComboBox()
        self.cleanup_combo.addItems([level.label for level in CleanupLevel])
        self.threshold_method_combo = QComboBox()
        self.threshold_method_combo.addItems([method.label for method in ThresholdMethod])
        self.speed_combo = QComboBox()
        self.speed_combo.addItems([DenoiseSpeed.QUALITY.label, DenoiseSpeed.FAST.label])
        self.speed_combo.setToolTip(
            "Denoising speed/quality trade-off. Quality removes the most noise "
            "(slower). Fast uses a smaller search window — noticeably faster, "
            "with slightly less noise removal. Affects the dominant pipeline cost."
        )
        self.borders_check = QCheckBox("Clear borders")
        self.borders_check.setToolTip(
            "Removes large dark areas touching the page edge — scan shadows "
            "and photo surroundings. Leaves normal text alone. "
            "Black/White mode only."
        )
        form.addRow("Clean Images", self.cleanup_combo)
        form.addRow("Threshold", self.threshold_method_combo)
        form.addRow("Speed", self.speed_combo)
        form.addRow("Borders", self.borders_check)
        form.addRow("JPG", self.jpg_check)
        form.addRow("TIFF", self.tiff_check)
        form.addRow("JPEG quality", self.quality_spin)
        right_layout.addLayout(form)

        self.sliders = {}
        for key, label, mn, mx, df, st, tip in [
            ("denoise", "Denoise", 0, 30, 10, 0.5,
             "Removes graininess and speckle (Non-Local Means denoising). "
             "Higher values give a smoother image but can blur fine detail; "
             "0 turns denoising off. Typical: 6–12."),
            ("clahe_clip", "CLAHE Clip", 0.5, 10, 2.0, 0.1,
             "CLAHE = Contrast-Limited Adaptive Histogram Equalization. "
             "This is the contrast-boost limit: higher sharpens local contrast "
             "but also amplifies noise. Typical: 2–3."),
            ("clahe_tile", "CLAHE Tile", 4, 32, 8, 2,
             "Size of the CLAHE grid (tiles per axis). Larger tiles adapt "
             "contrast more locally; smaller values behave more globally. "
             "Typical: 8."),
            ("sharpen", "Sharpen", 0, 5, 1.0, 0.1,
             "Unsharp-mask strength. Higher makes edges crisper but can add "
             "halos or ringing around text; 0 turns sharpening off. "
             "Typical: 0.8–1.5."),
            ("thresh_block", "Thresh Block", 3, 51, 15, 2,
             "Black/White mode only. Neighborhood size (in pixels, forced odd) "
             "used by adaptive thresholding. Larger smooths over wider regions; "
             "smaller keeps more local detail. Typical: 15–25."),
            ("thresh_c", "Thresh C", 0, 20, 5, 1,
             "Black/White mode only. Constant subtracted from the local "
             "threshold. Higher yields thinner/lighter strokes (less black); "
             "lower yields bolder strokes. Typical: 5–10."),
            ("despeckle", "Despeckle", 0, 40, 0, 2,
             "Removes small isolated black specks after black/white conversion "
             "(by blob size in pixels). Higher removes bigger specks but can "
             "eat dots and diacritics; 0 turns it off. Black/White mode only."),
        ]:
            slider = ParamSlider(label, mn, mx, df, st, tooltip=tip)
            self.sliders[key] = slider
            right_layout.addWidget(slider)

        self.reprocess_btn = QPushButton("Reprocess Selected Page")
        self.analyze_btn = QPushButton("Analyze for Processing")
        self.page_detail = QLabel("No page selected")
        self.page_detail.setWordWrap(True)
        self.page_detail.setFrameShape(QFrame.Shape.StyledPanel)
        self.recommendation_panel = QFrame()
        self.recommendation_panel.setFrameShape(QFrame.Shape.StyledPanel)
        recommendation_layout = QVBoxLayout(self.recommendation_panel)
        recommendation_layout.setContentsMargins(6, 6, 6, 6)
        recommendation_layout.addWidget(QLabel("Recommendation"))
        self.recommendation_label = QLabel("")
        self.recommendation_label.setWordWrap(True)
        recommendation_layout.addWidget(self.recommendation_label)
        recommendation_actions = QHBoxLayout()
        self.apply_recommendation_btn = QPushButton("Apply Recommendation")
        self.preview_recommendation_btn = QPushButton("Preview Selected Page")
        recommendation_actions.addWidget(self.apply_recommendation_btn)
        recommendation_actions.addWidget(self.preview_recommendation_btn)
        recommendation_layout.addLayout(recommendation_actions)
        self.recommendation_panel.hide()
        self.start_btn = QPushButton("Start Processing")
        self.cancel_btn = QPushButton("Cancel")
        self.open_output_btn = QPushButton("Open Output Folder")
        right_layout.addWidget(self.analyze_btn)
        right_layout.addWidget(self.reprocess_btn)
        right_layout.addWidget(self.page_detail)
        right_layout.addWidget(self.recommendation_panel)
        right_layout.addStretch()
        right_layout.addWidget(self.start_btn)
        right_layout.addWidget(self.cancel_btn)
        right_layout.addWidget(self.open_output_btn)
        splitter.addWidget(right)
        splitter.setSizes([220, 700, 300])

        bottom = QHBoxLayout()
        self.progress = QProgressBar()
        self.status_label = QLabel("Ready")
        bottom.addWidget(self.progress, 1)
        bottom.addWidget(self.status_label, 2)
        outer.addLayout(bottom)

    def _setup_menu(self):
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open PDF...", self.open_pdf_dialog)
        file_menu.addAction("Choose Output Folder...", self.choose_output_dir)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close)

    def _connect_signals(self):
        self.open_btn.clicked.connect(self.open_pdf_dialog)
        self.convert_btn.clicked.connect(self.start_markdown_conversion)
        self.output_dir_btn.clicked.connect(self.choose_output_dir)
        self.page_list.currentRowChanged.connect(self.on_page_selected)
        self.preview_mode_combo.currentTextChanged.connect(lambda _: self.refresh_preview())
        self.fit_check.toggled.connect(self.preview_viewer.set_fit_to_window)
        self.zoom_in_btn.clicked.connect(self.preview_viewer.zoom_in)
        self.zoom_out_btn.clicked.connect(self.preview_viewer.zoom_out)
        self.zoom_reset_btn.clicked.connect(self.preview_viewer.reset_zoom)
        self.start_btn.clicked.connect(self.start_processing)
        self.cancel_btn.clicked.connect(self.cancel_processing)
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.reprocess_btn.clicked.connect(self.reprocess_selected_page)
        self.apply_recommendation_btn.clicked.connect(self.apply_recommendation)
        self.preview_recommendation_btn.clicked.connect(self.preview_recommendation)
        self.open_output_btn.clicked.connect(self.open_output_folder)

        # Controls that change the processed image: flag the preview as stale.
        for slider in self.sliders.values():
            slider.value_changed.connect(lambda _value: self._on_processing_param_changed())
        self.mode_combo.currentTextChanged.connect(lambda _: self._on_processing_param_changed())
        self.cleanup_combo.currentTextChanged.connect(lambda _: self._on_processing_param_changed())
        self.threshold_method_combo.currentTextChanged.connect(lambda _: self._on_processing_param_changed())
        self.speed_combo.currentTextChanged.connect(lambda _: self._on_processing_param_changed())
        self.borders_check.toggled.connect(lambda _: self._on_processing_param_changed())
        # Controls that only affect export/output: persist without touching the preview.
        self.output_dir_edit.textChanged.connect(lambda _: self._mark_settings_changed())
        self.jpg_check.toggled.connect(lambda _: self._mark_settings_changed())
        self.tiff_check.toggled.connect(lambda _: self._mark_settings_changed())
        self.quality_spin.valueChanged.connect(lambda _: self._mark_settings_changed())

    def open_pdf_dialog(self):
        start_dir = self.settings.value("last_input_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open PDF", start_dir, "PDF Files (*.pdf)")
        if path:
            self.load_pdf(path)

    def choose_output_dir(self):
        start_dir = self.output_dir_edit.text() or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "Choose Output Folder", start_dir)
        if path:
            self.output_dir_edit.setText(path)
            self.save_settings()

    def load_pdf(self, path: str):
        self.pdf_path = path
        self.total_pages = page_count(path)
        self.results = {}
        self._page_reports = {}
        self.rendered_pages = {}
        self.page_list.clear()
        for idx in range(self.total_pages):
            self.page_list.addItem(QListWidgetItem(f"{idx + 1:03d}  Pending"))
        self.file_label.setText(path)
        self.settings.setValue("last_input_dir", str(Path(path).parent))
        self.progress.setRange(0, self.total_pages)
        self.progress.setValue(0)
        self.status_label.setText(f"Loaded {self.total_pages} pages")
        self._set_idle_state()
        if self.total_pages:
            self.page_list.setCurrentRow(0)
            self.render_page_for_preview(0)
            self.refresh_preview()
        self.save_settings()

    def render_page_for_preview(self, page_idx: int):
        if not self.pdf_path:
            return None
        cache = self.rendered_pages
        if page_idx in cache:
            cache[page_idx] = cache.pop(page_idx)  # mark as most-recently-used
            return cache[page_idx]
        image = render_page(self.pdf_path, page_idx, self.current_config().target_size)
        cache[page_idx] = image
        while len(cache) > self._preview_cache_limit:
            del cache[next(iter(cache))]  # evict least-recently-used
        return image

    def on_page_selected(self, row: int):
        if row < 0:
            return
        self.render_page_for_preview(row)
        self.refresh_preview()
        self.update_page_detail(row)
        if (self.preview_mode_combo.currentText() == "Processed"
                and row in self._page_reports and row not in self.results):
            self.status_label.setText(
                "Processed image was freed to save memory — click “Reprocess Selected Page” to view it."
            )

    def refresh_preview(self):
        row = self.page_list.currentRow()
        if row < 0:
            self.preview_viewer.set_image(None)
            return
        if self.preview_mode_combo.currentText() == "Processed" and row in self.results:
            self.preview_viewer.set_image(self.results[row].final_image)
        else:
            self.preview_viewer.set_image(self.render_page_for_preview(row))

    def update_page_detail(self, row: int):
        if row in self._page_reports:
            report = self._page_reports[row]
            note = "" if row in self.results else "\n(image freed to save memory — Reprocess to view)"
            self.page_detail.setText(
                f"page_{row + 1:03d}\n"
                f"Type: {report.page_type}\n"
                f"Overall: {report.overall:.1f}\n"
                f"Blur: {report.blur_score:.1f}\n"
                f"Contrast: {report.contrast_score:.1f}"
                f"{note}"
            )
        elif row >= 0:
            self.page_detail.setText(f"Page {row + 1:03d}\nNot processed yet")
        else:
            self.page_detail.setText("No page selected")

    def current_config(self) -> PipelineConfig:
        return PipelineConfig(
            mode=ProcessingMode.from_label(self.mode_combo.currentText()),
            denoise_h=float(self.sliders["denoise"].value()),
            clahe_clip=float(self.sliders["clahe_clip"].value()),
            clahe_tile=int(self.sliders["clahe_tile"].value()),
            sharpen_amount=float(self.sliders["sharpen"].value()),
            threshold_block=int(self.sliders["thresh_block"].value()),
            threshold_c=int(self.sliders["thresh_c"].value()),
            cleanup_level=CleanupLevel.from_label(self.cleanup_combo.currentText()),
            threshold_method=ThresholdMethod.from_label(self.threshold_method_combo.currentText()),
            background_strength=self._background_strength_for_cleanup(),
            morphology_strength=self._morphology_strength_for_cleanup(),
            denoise_speed=DenoiseSpeed.from_label(self.speed_combo.currentText()),
            despeckle_size=int(self.sliders["despeckle"].value()),
            remove_borders=self.borders_check.isChecked(),
        )

    def _background_strength_for_cleanup(self) -> float:
        level = CleanupLevel.from_label(self.cleanup_combo.currentText())
        if level == CleanupLevel.LIGHT:
            return 0.2
        if level == CleanupLevel.STANDARD:
            return 0.45
        if level == CleanupLevel.AGGRESSIVE:
            return 0.75
        return 0.0

    def _morphology_strength_for_cleanup(self) -> int:
        level = CleanupLevel.from_label(self.cleanup_combo.currentText())
        if level == CleanupLevel.STANDARD:
            return 1
        if level == CleanupLevel.AGGRESSIVE:
            return 2
        return 0

    def current_export_options(self) -> ExportOptions:
        return ExportOptions(
            output_dir=self.output_dir_edit.text(),
            write_jpg=self.jpg_check.isChecked(),
            write_tiff=self.tiff_check.isChecked(),
            jpeg_quality=self.quality_spin.value(),
        )

    def start_processing(self):
        if not self.pdf_path:
            return
        if not self.output_dir_edit.text():
            self.choose_output_dir()
            if not self.output_dir_edit.text():
                return
        if not self.jpg_check.isChecked() and not self.tiff_check.isChecked():
            QMessageBox.warning(self, "No Export Format", "Select JPG, TIFF, or both before processing.")
            return

        self.save_settings()
        self.results = {}
        self._page_reports = {}
        self.progress.setValue(0)
        for idx in range(self.page_list.count()):
            self.page_list.item(idx).setText(f"{idx + 1:03d}  Queued")

        basename = Path(self.pdf_path).stem
        self.worker = ScanWorker(
            self.pdf_path, self.current_config(), self.current_export_options(), basename
        )
        self.worker.progress.connect(self.on_progress)
        self.worker.page_done.connect(self.on_page_done)
        self.worker.finished.connect(self.on_finished)
        self.worker.canceled.connect(self.on_canceled)
        self.worker.error.connect(self.on_error)
        self._set_processing_state()
        self.worker.start()

    def start_markdown_conversion(self):
        if not self.pdf_path:
            return
        if not self.output_dir_edit.text():
            self.choose_output_dir()
            if not self.output_dir_edit.text():
                return

        self.save_settings()
        self.progress.setRange(0, 0)
        self.status_label.setText("Converting PDF to Markdown...")
        self.markdown_worker = MarkdownConvertWorker(
            self.pdf_path,
            MarkdownExportOptions(output_dir=self.output_dir_edit.text(), include_images=True),
        )
        self.markdown_worker.finished.connect(self.on_markdown_finished)
        self.markdown_worker.error.connect(self.on_markdown_error)
        self._set_conversion_state()
        self.markdown_worker.start()

    def start_analysis(self):
        if not self.pdf_path:
            return
        self.analysis_worker = AnalysisWorker(
            self.pdf_path,
            mode=ProcessingMode.from_label(self.mode_combo.currentText()),
        )
        self.analysis_worker.progress.connect(self.on_analysis_progress)
        self.analysis_worker.finished.connect(self.show_recommendation)
        self.analysis_worker.canceled.connect(self.on_analysis_canceled)
        self.analysis_worker.error.connect(self.on_error)
        self.status_label.setText("Analyzing...")
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.convert_btn.setEnabled(False)
        self.reprocess_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.analysis_worker.start()

    def on_analysis_progress(self, current: int, total: int):
        self.status_label.setText(f"Analyzing... step {current} of {total}")

    def show_recommendation(self, recommendation: AnalysisRecommendation):
        self.pending_recommendation = recommendation
        self._set_idle_state()
        self.analyze_btn.setEnabled(True)
        sampled = ", ".join(str(page + 1) for page in recommendation.sampled_pages)
        cfg = recommendation.recommended_config
        self.recommendation_label.setText(
            f"Sampled pages: {sampled}\n"
            f"Clean: {recommendation.cleanup_level.label}\n"
            f"Denoise {cfg.denoise_h:g}, CLAHE {cfg.clahe_clip:g}, "
            f"Sharpen {cfg.sharpen_amount:g}\n"
            f"Despeckle {cfg.despeckle_size}, Borders "
            f"{'on' if cfg.remove_borders else 'off'}\n"
            f"{recommendation.rationale}"
        )
        self.recommendation_panel.show()
        self.status_label.setText("Recommendation ready")

    def on_analysis_canceled(self):
        self._set_idle_state()
        self.status_label.setText("Analysis canceled")

    def apply_recommendation(self):
        if not self.pending_recommendation:
            return
        cfg = self.pending_recommendation.recommended_config
        self.cleanup_combo.setCurrentText(self.pending_recommendation.cleanup_level.label)
        self.threshold_method_combo.setCurrentText(cfg.threshold_method.label)
        self.sliders["denoise"].set_value(cfg.denoise_h)
        self.sliders["clahe_clip"].set_value(cfg.clahe_clip)
        self.sliders["sharpen"].set_value(cfg.sharpen_amount)
        self.sliders["thresh_block"].set_value(cfg.threshold_block)
        self.sliders["thresh_c"].set_value(cfg.threshold_c)
        self.sliders["despeckle"].set_value(cfg.despeckle_size)
        self.borders_check.setChecked(cfg.remove_borders)
        self.save_settings()
        self.status_label.setText("Recommendation applied")

    def preview_recommendation(self):
        if not self.pending_recommendation:
            return
        self.apply_recommendation()
        # reprocess runs in the background; the busy/ready handlers own the status.
        self.reprocess_selected_page()

    def cancel_processing(self):
        if self.worker and self.worker.isRunning():
            self.status_label.setText("Canceling...")
            self.worker.cancel()
        elif self.analysis_worker and self.analysis_worker.isRunning():
            self.status_label.setText("Canceling analysis...")
            self.analysis_worker.cancel()

    def on_progress(self, current: int, total: int):
        self.progress.setRange(0, total)
        self.progress.setValue(current)
        self.status_label.setText(f"Processing page {current} of {total}")

    def on_page_done(self, page_idx: int, result):
        self.results[page_idx] = result
        self._page_reports[page_idx] = result.clarity_report
        self._evict_results()
        self.page_list.item(page_idx).setText(
            f"{page_idx + 1:03d}  {result.page_type}  {result.clarity_report.overall:.1f}"
        )
        if self.page_list.currentRow() == page_idx:
            self.preview_mode_combo.setCurrentText("Processed")
            self.refresh_preview()
            self.update_page_detail(page_idx)

    def _evict_results(self):
        # Bound the heavy processed-image cache; never evict the page on screen.
        current = self.page_list.currentRow()
        while len(self.results) > self._results_cache_limit:
            for idx in self.results:
                if idx != current:
                    del self.results[idx]
                    break
            else:
                break  # only the current page remains

    def on_finished(self, summary: ExportSummary):
        # Pages were exported incrementally by the worker; self.results was
        # populated page-by-page via on_page_done.
        self.last_export_summary = summary
        self._set_idle_state()
        self.progress.setValue(self.progress.maximum())
        self.status_label.setText(f"Exported {len(self.results)} pages to {summary.output_dir}")
        self._show_finished_dialog(summary)

    def on_canceled(self, summary: ExportSummary):
        self.last_export_summary = summary
        self._set_idle_state()
        self.status_label.setText(
            f"Canceled — {len(summary.jpg_paths)} page(s) already saved to {summary.output_dir}"
        )

    def on_error(self, message: str):
        self._set_idle_state()
        self.status_label.setText(f"Error: {message}")
        QMessageBox.critical(self, "Error", message)

    def on_markdown_finished(self, summary: MarkdownExportSummary):
        self.last_markdown_summary = summary
        self._restore_progress_range()
        self._set_idle_state()
        self.status_label.setText(f"Converted Markdown to {summary.markdown_path}")
        self._show_markdown_finished_dialog(summary)

    def on_markdown_error(self, message: str):
        self._restore_progress_range()
        self.on_error(message)

    def reprocess_selected_page(self):
        if self.preview_worker is not None and self.preview_worker.isRunning():
            return
        row = self.page_list.currentRow()
        if row < 0 or not self.pdf_path:
            return
        image = self.render_page_for_preview(row)
        if image is None:
            return
        self.preview_worker = PreviewWorker(
            self.current_config(), image, f"page_{row + 1:03d}", row
        )
        self.preview_worker.finished.connect(self.on_preview_ready)
        self.preview_worker.error.connect(self.on_preview_error)
        self._set_preview_busy(True, row)
        self.preview_worker.start()

    def on_preview_ready(self, row: int, result):
        self._set_preview_busy(False)
        self.results[row] = result
        self.on_page_done(row, result)
        self.status_label.setText(f"Preview updated for page {row + 1:03d}")

    def on_preview_error(self, message: str):
        self._set_preview_busy(False)
        self.on_error(message)

    def _set_preview_busy(self, busy: bool, row: int | None = None):
        if busy:
            self.progress.setRange(0, 0)  # indeterminate spinner
            self.status_label.setText(f"Reprocessing page {row + 1:03d}...")
            self.reprocess_btn.setEnabled(False)
            self.preview_recommendation_btn.setEnabled(False)
            self.analyze_btn.setEnabled(False)
            self.start_btn.setEnabled(False)
        else:
            self._restore_progress_range()
            self._set_idle_state()

    def open_output_folder(self):
        path = None
        if self.last_export_summary:
            path = self.last_export_summary.output_dir
        elif self.last_markdown_summary:
            path = self.last_markdown_summary.output_dir
        elif self.output_dir_edit.text():
            path = self.output_dir_edit.text()
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _show_finished_dialog(self, summary: ExportSummary):
        box = QMessageBox(self)
        box.setWindowTitle("Export Complete")
        box.setText(f"Exported to:\n{summary.output_dir}")
        open_button = box.addButton("Open Output Folder", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() == open_button:
            QDesktopServices.openUrl(QUrl.fromLocalFile(summary.output_dir))

    def _show_markdown_finished_dialog(self, summary: MarkdownExportSummary):
        box = QMessageBox(self)
        box.setWindowTitle("Markdown Conversion Complete")
        box.setText(f"Converted to:\n{summary.markdown_path}")
        open_button = box.addButton("Open Output Folder", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() == open_button:
            QDesktopServices.openUrl(QUrl.fromLocalFile(summary.output_dir))

    def _set_processing_state(self):
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.open_btn.setEnabled(False)
        self.convert_btn.setEnabled(False)
        self.reprocess_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)

    def _set_conversion_state(self):
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.convert_btn.setEnabled(False)
        self.reprocess_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)

    def _set_idle_state(self):
        has_pdf = bool(self.pdf_path)
        self.start_btn.setEnabled(has_pdf)
        self.cancel_btn.setEnabled(False)
        self.open_btn.setEnabled(True)
        self.convert_btn.setEnabled(has_pdf and bool(self.output_dir_edit.text()))
        self.analyze_btn.setEnabled(has_pdf)
        self.reprocess_btn.setEnabled(has_pdf)
        self.open_output_btn.setEnabled(bool(self.output_dir_edit.text()))

    def _restore_progress_range(self):
        maximum = self.total_pages if self.total_pages else 1
        self.progress.setRange(0, maximum)
        self.progress.setValue(maximum)

    def _mark_settings_changed(self):
        if self._loading_settings:
            return
        self.save_settings()
        self._set_idle_state()

    def _on_processing_param_changed(self):
        if self._loading_settings:
            return
        self._mark_settings_changed()
        self._hint_preview_stale_if_showing_processed()

    def _hint_preview_stale_if_showing_processed(self):
        # If a processed preview is on screen, tell the user it no longer
        # reflects the current settings and how to refresh it.
        if self.preview_worker is not None and self.preview_worker.isRunning():
            return
        if self.worker is not None and self.worker.isRunning():
            return
        row = self.page_list.currentRow()
        if self.preview_mode_combo.currentText() == "Processed" and row in self.results:
            self.status_label.setText(
                "Settings changed — click “Reprocess Selected Page” to update the preview."
            )

    def load_settings(self):
        self._loading_settings = True
        default_output = os.path.abspath(DEFAULT_OUTPUT_DIR)
        self.output_dir_edit.setText(str(self.settings.value("output_dir", default_output)))
        self.jpg_check.setChecked(self._setting_bool("write_jpg", True))
        self.tiff_check.setChecked(self._setting_bool("write_tiff", True))
        self.quality_spin.setValue(int(self.settings.value("jpeg_quality", 95)))
        self.mode_combo.setCurrentText(str(self.settings.value("mode_label", ProcessingMode.FAITHFUL_ENHANCED.label)))
        self.cleanup_combo.setCurrentText(str(self.settings.value("cleanup_label", CleanupLevel.OFF.label)))
        self.threshold_method_combo.setCurrentText(str(self.settings.value("threshold_method_label", ThresholdMethod.ADAPTIVE_GAUSSIAN.label)))
        self.speed_combo.setCurrentText(str(self.settings.value("denoise_speed_label", DenoiseSpeed.QUALITY.label)))
        self.borders_check.setChecked(self._setting_bool("clear_borders", False))
        fit = self._setting_bool("fit_preview", True)
        self.fit_check.setChecked(fit)
        self.preview_viewer.set_fit_to_window(fit)
        self._loading_settings = False

    def save_settings(self):
        self.settings.setValue("output_dir", self.output_dir_edit.text())
        self.settings.setValue("write_jpg", self.jpg_check.isChecked())
        self.settings.setValue("write_tiff", self.tiff_check.isChecked())
        self.settings.setValue("jpeg_quality", self.quality_spin.value())
        self.settings.setValue("mode_label", self.mode_combo.currentText())
        self.settings.setValue("cleanup_label", self.cleanup_combo.currentText())
        self.settings.setValue("threshold_method_label", self.threshold_method_combo.currentText())
        self.settings.setValue("denoise_speed_label", self.speed_combo.currentText())
        self.settings.setValue("clear_borders", self.borders_check.isChecked())
        self.settings.setValue("fit_preview", self.fit_check.isChecked())
        self.settings.sync()

    def _setting_bool(self, key: str, default: bool) -> bool:
        value = self.settings.value(key, default)
        if isinstance(value, bool):
            return value
        return str(value).lower() in {"1", "true", "yes", "on"}

    def closeEvent(self, event):
        # A QThread destroyed while still running crashes the process on exit.
        # Ask each worker to stop and wait for it to finish before closing.
        for worker in (self.worker, self.analysis_worker, self.preview_worker, self.markdown_worker):
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                worker.wait()
        super().closeEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith(".pdf"):
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(".pdf"):
                self.load_pdf(path)
                break
