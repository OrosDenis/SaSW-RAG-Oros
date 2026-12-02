from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class Worker(QThread):

    result_ready = Signal(object)
    error = Signal(str)
    progress = Signal(str)

    def __init__(self, task: Callable[[Callable[[str], None]], Any], parent=None):
        super().__init__(parent)
        self.task = task

    def run(self) -> None:
        try:
            result = self.task(self.progress.emit)
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
