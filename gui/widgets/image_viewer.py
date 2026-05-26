import cv2
import numpy as np
from PyQt6.QtWidgets import QLabel, QScrollArea
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt

class ImageViewer(QScrollArea):
    def __init__(self):
        super().__init__()
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self._pixmap = None
        self._zoom = 1.0
        self._fit_to_window = True

    def set_image(self, image: np.ndarray):
        if image is None:
            self._pixmap = None
            self.label.setText("No image")
            self.label.setPixmap(QPixmap())
            return
        if image.ndim == 2:
            h, w = image.shape
            contiguous = np.ascontiguousarray(image)
            qimg = QImage(contiguous.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            h, w, c = image.shape
            rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._apply_scale()

    def has_image(self) -> bool:
        return self._pixmap is not None and not self._pixmap.isNull()

    def set_fit_to_window(self, enabled: bool):
        self._fit_to_window = enabled
        self._apply_scale()

    def zoom_in(self):
        self._fit_to_window = False
        self._zoom = min(4.0, self._zoom * 1.25)
        self._apply_scale()

    def zoom_out(self):
        self._fit_to_window = False
        self._zoom = max(0.1, self._zoom / 1.25)
        self._apply_scale()

    def reset_zoom(self):
        self._fit_to_window = True
        self._zoom = 1.0
        self._apply_scale()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_to_window:
            self._apply_scale()

    def _apply_scale(self):
        if not self.has_image():
            return
        if self._fit_to_window:
            available = self.viewport().size()
            scaled = self._pixmap.scaled(
                available,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        else:
            scaled = self._pixmap.scaled(
                int(self._pixmap.width() * self._zoom),
                int(self._pixmap.height() * self._zoom),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.label.setPixmap(scaled)
