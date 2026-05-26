from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                              QPushButton, QProgressBar, QTableWidget,
                              QTableWidgetItem, QLabel, QFileDialog)
from PyQt6.QtCore import pyqtSignal

class BatchView(QWidget):
    start_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)

        self.header = QLabel("No document loaded")
        self.header.setStyleSheet("font-size: 16px; padding: 10px;")
        layout.addWidget(self.header)

        self.start_btn = QPushButton("Process PDF")
        self.start_btn.setMinimumHeight(40)
        self.start_btn.setStyleSheet("font-size: 14px;")
        self.start_btn.clicked.connect(self.start_requested.emit)
        layout.addWidget(self.start_btn)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Page", "Type", "Blur", "Contrast", "Overall"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)

    def set_document(self, path: str, total: int):
        self.header.setText(f"Document: {path}\n{total} pages")

    def add_result(self, page_idx: int, result):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(result.page_ref))
        self.table.setItem(row, 1, QTableWidgetItem(result.page_type))
        self.table.setItem(row, 2, QTableWidgetItem(f"{result.clarity_report.blur_score:.1f}"))
        self.table.setItem(row, 3, QTableWidgetItem(f"{result.clarity_report.contrast_score:.1f}"))
        self.table.setItem(row, 4, QTableWidgetItem(f"{result.clarity_report.overall:.1f}"))

    def _on_row_double_clicked(self, row, col):
        pass  # Will be wired in main_window
