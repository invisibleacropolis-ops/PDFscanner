from PyQt6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout,
                              QPushButton, QListWidget, QLabel, QSplitter)
from PyQt6.QtCore import Qt, pyqtSignal
from gui.widgets.image_viewer import ImageViewer
from gui.widgets.param_slider import ParamSlider

class PagePreview(QWidget):
    reprocess_requested = pyqtSignal(int, dict)
    back_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        top_bar = QHBoxLayout()
        self.back_btn = QPushButton("< Back to Batch")
        self.back_btn.clicked.connect(self.back_requested.emit)
        top_bar.addWidget(self.back_btn)
        top_bar.addStretch()
        outer.addLayout(top_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left = QVBoxLayout(left_panel)
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(QLabel("Pages"))
        self.page_list = QListWidget()
        self.page_list.currentRowChanged.connect(self._on_page_selected)
        left.addWidget(self.page_list)
        splitter.addWidget(left_panel)

        center = QVBoxLayout()
        center.addWidget(QLabel("Original"))
        self.before_viewer = ImageViewer()
        center.addWidget(self.before_viewer)
        center.addWidget(QLabel("Processed"))
        self.after_viewer = ImageViewer()
        splitter.addWidget(self._wrap_layout(center))

        right_panel = QWidget()
        right = QVBoxLayout(right_panel)
        right.setContentsMargins(4, 4, 4, 4)
        right.addWidget(QLabel("Pipeline Parameters"))

        self.sliders = {}
        slider_defs = [
            ("margin", "Margin", 0, 50, 10, 1),
            ("denoise", "Denoise h", 0, 30, 10, 0.5),
            ("clahe_clip", "CLAHE Clip", 0.5, 10, 2.0, 0.1),
            ("clahe_tile", "CLAHE Tile", 4, 32, 8, 2),
            ("sharpen", "Sharpen", 0, 5, 1.0, 0.1),
            ("thresh_block", "Thresh Block", 3, 51, 15, 2),
            ("thresh_c", "Thresh C", 0, 20, 5, 1),
        ]
        for key, label, mn, mx, df, st in slider_defs:
            s = ParamSlider(label, mn, mx, df, st)
            s.value_changed.connect(lambda _, k=key: self._on_slider_change(k))
            self.sliders[key] = s
            right.addWidget(s)

        self.apply_btn = QPushButton("Apply to This Page")
        self.apply_btn.setMinimumHeight(36)
        self.apply_btn.setStyleSheet("font-size: 13px;")
        right.addWidget(self.apply_btn)
        right.addStretch()
        splitter.addWidget(right_panel)

        splitter.setSizes([120, 600, 250])
        outer.addWidget(splitter)

        self._page_data = {}
        self._current_idx = None

    def _wrap_layout(self, layout):
        w = QWidget()
        w.setLayout(layout)
        return w

    def _on_slider_change(self, key):
        self.apply_btn.setStyleSheet(
            "background-color: #4a9; color: white; font-size: 13px;")

    def get_params(self) -> dict:
        return {name: slider.value() for name, slider in self.sliders.items()}

    def set_page_data(self, results: dict):
        self._page_data = results
        self.page_list.clear()
        for idx in sorted(results.keys()):
            r = results[idx]
            self.page_list.addItem(f"{r.page_ref} ({r.page_type})")

    def _on_page_selected(self, row):
        if row < 0 or row not in self._page_data:
            return
        self._current_idx = row
        r = self._page_data[row]
        # Original images are no longer cached on the result (memory); a future
        # wiring of this widget should re-render the source page for the
        # before view. Show the processed result for now.
        self.before_viewer.set_image(getattr(r, "original_image", None))
        self.after_viewer.set_image(r.final_image)

    def show_page(self, idx: int):
        self.page_list.setCurrentRow(idx)
