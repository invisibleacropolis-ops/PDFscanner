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


def test_main_window_loads_pdf_into_single_workspace():
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()

    window.load_pdf(os.path.abspath(os.path.join("tests", "fixtures", "test_doc.pdf")))

    assert window.pdf_path.endswith("test_doc.pdf")
    assert window.page_list.count() == 3
    assert window.preview_viewer.has_image()
    assert window.start_btn.isEnabled()
    assert window.mode_combo.currentText() == "Faithful Enhanced"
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


def test_main_window_exposes_analyze_and_cleanup_controls():
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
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
