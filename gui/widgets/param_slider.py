from PyQt6.QtWidgets import QWidget, QHBoxLayout, QSlider, QLabel, QPushButton
from PyQt6.QtCore import Qt, pyqtSignal

class ParamSlider(QWidget):
    value_changed = pyqtSignal(float)

    def __init__(self, name: str, minimum: float, maximum: float,
                 default: float, step: float = 0.1, tooltip: str = ""):
        super().__init__()
        self.name = name
        self._step = step
        self._minimum = minimum
        self._maximum = maximum
        self._default = default

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)

        self.label = QLabel(f"{name}: {default:.1f}")
        self.label.setMinimumWidth(100)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(int((maximum - minimum) / step))
        self.slider.setValue(int((default - minimum) / step))
        self.slider.valueChanged.connect(self._on_change)

        self.reset_btn = QPushButton("R")
        self.reset_btn.setFixedWidth(30)
        self.reset_btn.clicked.connect(lambda: self.set_value(self._default))
        self.reset_btn.setToolTip(f"Reset to default ({self._default})")

        if tooltip:
            # Apply to the whole row so hovering the label, slider, or track shows it.
            self.setToolTip(tooltip)
            self.label.setToolTip(tooltip)
            self.slider.setToolTip(tooltip)

        layout.addWidget(self.label)
        layout.addWidget(self.slider)
        layout.addWidget(self.reset_btn)

    def _on_change(self, val):
        actual = self._minimum + val * self._step
        self.label.setText(f"{self.name}: {actual:.1f}")
        self.value_changed.emit(actual)

    def set_value(self, val):
        slider_val = max(0, min(self.slider.maximum(),
                           int((val - self._minimum) / self._step)))
        self.slider.setValue(slider_val)

    def value(self) -> float:
        return self._minimum + self.slider.value() * self._step

    def reset(self):
        self.set_value(self._default)
