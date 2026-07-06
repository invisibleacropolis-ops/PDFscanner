import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication

from config import CleanupLevel
from gui.batch_view import BatchView
from gui.main_window import MainWindow
from pipeline.analyze import analyze_pdf


def test_process_button_requests_start():
    app = QApplication.instance() or QApplication(sys.argv)
    view = BatchView()
    spy = QSignalSpy(view.start_requested)

    QTest.mouseClick(view.start_btn, Qt.MouseButton.LeftButton)

    assert len(spy) == 1
    view.deleteLater()
    app.processEvents()


def test_main_window_loads_pdf_into_single_workspace(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))

    assert not window.convert_btn.isEnabled()

    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))

    assert window.pdf_path.endswith("test_doc.pdf")
    assert window.page_list.count() == 3
    assert window.preview_viewer.has_image()
    assert window.start_btn.isEnabled()
    assert window.convert_btn.isEnabled()
    assert window.mode_combo.currentText() == "Faithful Enhanced"
    window.deleteLater()
    app.processEvents()


def test_convert_button_runs_real_markdown_conversion(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    settings_path = tmp_path / "settings.ini"
    window = MainWindow(settings_path=str(settings_path))
    window.output_dir_edit.setText(str(tmp_path))
    window._show_markdown_finished_dialog = lambda _summary: None
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))

    QTest.mouseClick(window.convert_btn, Qt.MouseButton.LeftButton)

    assert window.markdown_worker is not None
    spy = QSignalSpy(window.markdown_worker.finished)
    assert spy.wait(120000)
    app.processEvents()

    markdown_path = tmp_path / "test_doc" / "test_doc.md"
    assert markdown_path.exists()
    assert "PDF Scanner Test Document" in markdown_path.read_text(encoding="utf-8")
    assert window.convert_btn.isEnabled()
    window.deleteLater()
    app.processEvents()


def test_main_window_persists_basic_settings(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    settings_path = tmp_path / "settings.ini"

    first = MainWindow(settings_path=str(settings_path))
    first.output_dir_edit.setText(str(tmp_path))
    first.tiff_check.setChecked(False)
    first.jpg_check.setChecked(True)
    first.quality_spin.setValue(88)
    first.mode_combo.setCurrentText("Black White Text")
    first.save_settings()
    first.deleteLater()

    second = MainWindow(settings_path=str(settings_path))
    assert second.output_dir_edit.text() == str(tmp_path)
    assert not second.tiff_check.isChecked()
    assert second.jpg_check.isChecked()
    assert second.quality_spin.value() == 88
    assert second.mode_combo.currentText() == "Black White Text"
    second.deleteLater()
    app.processEvents()


def test_main_window_exposes_analyze_and_cleanup_controls(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))

    assert window.analyze_btn.isEnabled()
    assert window.cleanup_combo.currentText() == "Off"
    assert window.threshold_method_combo.currentText() == "Adaptive Gaussian"
    assert window.recommendation_panel.isHidden()

    window.deleteLater()
    app.processEvents()


def test_apply_recommendation_updates_sliders_and_cleanup_level(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    pdf_path = os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf"))
    recommendation = analyze_pdf(pdf_path)

    window.show_recommendation(recommendation)
    assert not window.recommendation_panel.isHidden()

    QTest.mouseClick(window.apply_recommendation_btn, Qt.MouseButton.LeftButton)

    assert window.cleanup_combo.currentText() == recommendation.cleanup_level.label
    assert window.sliders["denoise"].value() == recommendation.recommended_config.denoise_h
    assert window.sliders["clahe_clip"].value() == recommendation.recommended_config.clahe_clip
    window.deleteLater()
    app.processEvents()


def test_sliders_have_tooltips(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))

    for key, slider in window.sliders.items():
        assert slider.toolTip().strip(), f"{key} slider is missing a tooltip"

    window.deleteLater()
    app.processEvents()


def test_reprocess_runs_in_background_thread(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))
    window.page_list.setCurrentRow(0)
    window.sliders["denoise"].set_value(4.0)

    window.reprocess_selected_page()

    assert window.preview_worker is not None
    spy = QSignalSpy(window.preview_worker.finished)
    assert spy.wait(120000)
    app.processEvents()

    assert 0 in window.results
    assert window.preview_mode_combo.currentText() == "Processed"
    assert window.preview_viewer.has_image()
    window.deleteLater()
    app.processEvents()


def test_changing_setting_hints_processed_preview_is_stale(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))
    window.page_list.setCurrentRow(0)

    window.reprocess_selected_page()
    spy = QSignalSpy(window.preview_worker.finished)
    assert spy.wait(120000)
    app.processEvents()
    assert window.preview_mode_combo.currentText() == "Processed"

    window.sliders["sharpen"].set_value(2.0)

    assert "reprocess" in window.status_label.text().lower()
    window.deleteLater()
    app.processEvents()


def test_preview_cache_is_bounded(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    window._preview_cache_limit = 2
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))

    for i in range(window.total_pages):
        window.render_page_for_preview(i)

    assert len(window.rendered_pages) <= 2
    window.deleteLater()
    app.processEvents()


def test_closing_window_stops_preview_worker(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))
    window.page_list.setCurrentRow(0)

    window.reprocess_selected_page()
    assert window.preview_worker.isRunning()

    window.close()

    assert not window.preview_worker.isRunning()
    app.processEvents()


def test_results_cache_is_bounded_but_metadata_kept(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    import numpy as np
    from pipeline.engine import PipelineResult
    from pipeline.steps import ClarityReport

    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    window._results_cache_limit = 2
    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))

    for i in range(window.total_pages):
        result = PipelineResult(
            page_ref=f"page_{i + 1:03d}",
            page_type="digital",
            final_image=np.zeros((8, 8), dtype=np.uint8),
            clarity_report=ClarityReport(1, 1, 1, 1, 1, 1, "digital"),
        )
        window.on_page_done(i, result)

    # Heavy images are bounded...
    assert len(window.results) <= 2
    # ...but lightweight per-page metadata is retained for every page.
    assert set(window._page_reports.keys()) == {0, 1, 2}
    window.deleteLater()
    app.processEvents()


def test_scan_worker_streams_jpgs_and_summarizes(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    from config import ExportOptions, PipelineConfig
    from worker import ScanWorker

    pdf = os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf"))
    options = ExportOptions(output_dir=str(tmp_path), write_jpg=True, write_tiff=False)
    worker = ScanWorker(pdf, PipelineConfig.defaults(), options, "test_doc")

    captured = []
    worker.finished.connect(lambda summary: captured.append(summary))
    spy = QSignalSpy(worker.finished)
    worker.start()
    assert spy.wait(120000)
    app.processEvents()

    jpgs = sorted((tmp_path / "test_doc").glob("test_doc_page_*.jpg"))
    assert len(jpgs) == 3
    assert captured, "finished signal not delivered"
    summary = captured[0]
    assert len(summary.jpg_paths) == 3
    assert summary.tiff_path is None
    worker.wait()


def test_denoise_speed_persists_and_feeds_config(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    from config import DenoiseSpeed

    settings_path = tmp_path / "settings.ini"
    first = MainWindow(settings_path=str(settings_path))
    assert first.speed_combo.currentText() == "Quality"  # default
    first.speed_combo.setCurrentText("Fast")
    assert first.current_config().denoise_speed == DenoiseSpeed.FAST
    first.save_settings()
    first.deleteLater()

    second = MainWindow(settings_path=str(settings_path))
    assert second.speed_combo.currentText() == "Fast"
    second.deleteLater()
    app.processEvents()


def test_new_cleanup_controls_feed_config_and_persist(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    settings_path = tmp_path / "settings.ini"
    first = MainWindow(settings_path=str(settings_path))

    first.sliders["despeckle"].set_value(8)
    first.borders_check.setChecked(True)
    cfg = first.current_config()
    assert cfg.despeckle_size == 8
    assert cfg.remove_borders is True

    first.save_settings()
    first.deleteLater()

    second = MainWindow(settings_path=str(settings_path))
    assert second.borders_check.isChecked()  # checkbox persists (sliders never persist)
    second.deleteLater()
    app.processEvents()


def test_apply_recommendation_sets_new_cleanup_controls(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    from config import PipelineConfig
    from pipeline.analyze import AnalysisRecommendation

    window = MainWindow(settings_path=str(tmp_path / "settings.ini"))
    cfg = PipelineConfig(despeckle_size=16, remove_borders=True)
    window.pending_recommendation = AnalysisRecommendation(
        recommended_config=cfg,
        cleanup_level=cfg.cleanup_level,
        sampled_pages=[0],
        metrics={},
        rationale="test",
    )
    window.apply_recommendation()
    assert window.sliders["despeckle"].value() == 16
    assert window.borders_check.isChecked()
    window.deleteLater()
    app.processEvents()


def test_analysis_worker_routes_bw_mode_to_autotune(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(sys.argv)
    from config import PipelineConfig, ProcessingMode
    from pipeline.analyze import AnalysisRecommendation
    import worker as worker_mod

    canned = AnalysisRecommendation(
        recommended_config=PipelineConfig(despeckle_size=12, remove_borders=True),
        cleanup_level=PipelineConfig().cleanup_level,
        sampled_pages=[0],
        metrics={},
        rationale="autotuned",
    )
    called = {}

    def fake_autotune(images, sampled_pages=None, progress_cb=None, should_stop=None):
        called["autotune"] = True
        return canned

    monkeypatch.setattr(worker_mod, "autotune_black_white", fake_autotune)

    pdf = os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf"))
    w = worker_mod.AnalysisWorker(pdf, mode=ProcessingMode.BLACK_WHITE_TEXT)
    results = []
    w.finished.connect(lambda rec: results.append(rec))
    spy = QSignalSpy(w.finished)
    w.start()
    assert spy.wait(120000)
    app.processEvents()

    assert called.get("autotune")
    assert results and results[0].rationale == "autotuned"
    w.wait()


def test_cleanup_settings_persist(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    settings_path = tmp_path / "settings.ini"

    first = MainWindow(settings_path=str(settings_path))
    first.cleanup_combo.setCurrentText(CleanupLevel.AGGRESSIVE.label)
    first.threshold_method_combo.setCurrentText("Sauvola")
    first.save_settings()
    first.deleteLater()

    second = MainWindow(settings_path=str(settings_path))
    assert second.cleanup_combo.currentText() == CleanupLevel.AGGRESSIVE.label
    assert second.threshold_method_combo.currentText() == "Sauvola"
    second.deleteLater()
    app.processEvents()
