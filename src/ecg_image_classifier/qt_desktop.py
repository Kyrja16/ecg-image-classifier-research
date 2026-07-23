"""PySide6 desktop interface for transparent research-only model scores."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QObject, QPointF, QRectF, QThread, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QCloseEvent,
    QFont,
    QFontDatabase,
    QImage,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .constants import RESEARCH_DISCLAIMER
from .inference import predict_image
from .model import ModelBundle
from .reporting import ImagePredictionResult, write_batch_csv

DISCLAIMER_RU = (
    "Только для исследований. Модель не прошла клиническую валидацию. "
    "Оценки нельзя использовать для диагностики, сортировки пациентов, "
    "назначения лечения или подтверждения отсутствия заболевания."
)

IMAGE_FILTER = "Изображения (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"

APP_STYLE = """
QMainWindow, QWidget {
    background: #f4f7fb;
    color: #172b4d;
    font-size: 10pt;
}
QFrame#Header {
    background: #ffffff;
    border-bottom: 1px solid #cfd9e7;
}
QLabel#Logo {
    background: #1769aa;
    color: #ffffff;
    border-radius: 7px;
    font-weight: 700;
    padding: 9px 11px;
}
QLabel#Title {
    font-size: 17pt;
    font-weight: 700;
}
QLabel#Chip {
    background: #eaf3fb;
    color: #0f4f85;
    border: 1px solid #c9e0f2;
    border-radius: 12px;
    padding: 5px 10px;
}
QLabel#Warning {
    background: #fff7e6;
    color: #5c3b00;
    border: 1px solid #efd398;
    border-radius: 7px;
    padding: 10px 12px;
}
QFrame#Card {
    background: #ffffff;
    border: 1px solid #d6e0ec;
    border-radius: 9px;
}
QLabel#SectionTitle {
    font-size: 13pt;
    font-weight: 700;
}
QLabel#Muted {
    color: #5e6c84;
}
QLabel#Summary {
    background: #eef6fc;
    color: #153b5c;
    border-left: 4px solid #1769aa;
    border-radius: 6px;
    padding: 10px;
}
QPushButton {
    border: 1px solid #c8d4e3;
    border-radius: 7px;
    background: #ffffff;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background: #edf4fa;
}
QPushButton:disabled {
    color: #9aa8b8;
    background: #eef1f5;
}
QPushButton#Primary {
    background: #1769aa;
    color: #ffffff;
    border: 1px solid #1769aa;
}
QPushButton#Primary:hover {
    background: #0f5d98;
}
QPushButton#Export {
    background: #2e7d5b;
    color: #ffffff;
    border: 1px solid #2e7d5b;
}
QTabWidget::pane {
    border: 0;
}
QTabBar::tab {
    background: #e8eef5;
    color: #52657a;
    padding: 9px 18px;
    margin-right: 3px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #1769aa;
    font-weight: 700;
}
QTableWidget {
    background: #ffffff;
    alternate-background-color: #f6f9fc;
    border: 1px solid #d6e0ec;
    border-radius: 6px;
    gridline-color: #e1e8f0;
    selection-background-color: #dcecf8;
    selection-color: #172b4d;
}
QHeaderView::section {
    background: #eaf0f6;
    color: #233d58;
    border: 0;
    border-right: 1px solid #d4deea;
    border-bottom: 1px solid #c8d4e3;
    padding: 7px;
    font-weight: 700;
}
QProgressBar {
    border: 1px solid #b9cce0;
    border-radius: 6px;
    text-align: center;
    background: #edf2f7;
}
QProgressBar::chunk {
    background: #1769aa;
    border-radius: 5px;
}
QStatusBar {
    background: #ffffff;
    color: #52657a;
    border-top: 1px solid #d6e0ec;
}
"""

_APP_FONT_FAMILY: str | None = None


def configure_application_font(app: QApplication) -> str:
    """Use an installed font file with Cyrillic support, including offscreen mode."""
    global _APP_FONT_FAMILY
    if _APP_FONT_FAMILY is None:
        candidates = (
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        )
        for candidate in candidates:
            if not candidate.is_file():
                continue
            font_id = QFontDatabase.addApplicationFont(str(candidate))
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                _APP_FONT_FAMILY = families[0]
                break
    family = _APP_FONT_FAMILY or app.font().family()
    app.setFont(QFont(family, 10))
    return family


class ImagePreview(QLabel):
    """Scalable image preview that retains the original pixmap."""

    def __init__(self) -> None:
        super().__init__("Выберите изображение ЭКГ")
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(420, 360)
        self.setStyleSheet(
            "background: #fbfdff; border: 1px dashed #b8c7d8; "
            "border-radius: 7px; color: #6b7d91;"
        )

    def set_image(self, path: Path) -> None:
        source = QPixmap(str(path))
        if source.isNull():
            raise ValueError(f"Не удалось открыть изображение: {path}")
        self._source = source
        self._update_scaled()

    def clear_image(self) -> None:
        self._source = QPixmap()
        self.clear()
        self.setText("Выберите изображение ЭКГ")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_scaled()

    def _update_scaled(self) -> None:
        if self._source.isNull():
            return
        target = self.size()
        target.setWidth(max(1, target.width() - 18))
        target.setHeight(max(1, target.height() - 18))
        self.setPixmap(
            self._source.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class PredictionWorker(QObject):
    result_ready = Signal(object)
    error = Signal(str)
    finished = Signal()

    def __init__(self, bundle: ModelBundle, image_path: Path) -> None:
        super().__init__()
        self.bundle = bundle
        self.image_path = image_path

    @Slot()
    def run(self) -> None:
        try:
            started = perf_counter()
            predictions = predict_image(
                self.bundle,
                self.image_path,
                top_k=len(self.bundle.class_names),
            )
            self.result_ready.emit(
                ImagePredictionResult(
                    image_path=self.image_path,
                    predictions=tuple(predictions),
                    elapsed_seconds=perf_counter() - started,
                )
            )
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            self.finished.emit()


class BatchPredictionWorker(QObject):
    row_ready = Signal(int, object)
    progress = Signal(int, int)
    finished = Signal()

    def __init__(self, bundle: ModelBundle, image_paths: list[Path]) -> None:
        super().__init__()
        self.bundle = bundle
        self.image_paths = image_paths

    @Slot()
    def run(self) -> None:
        total = len(self.image_paths)
        for index, image_path in enumerate(self.image_paths):
            started = perf_counter()
            try:
                predictions = predict_image(
                    self.bundle,
                    image_path,
                    top_k=len(self.bundle.class_names),
                )
                result = ImagePredictionResult(
                    image_path=image_path,
                    predictions=tuple(predictions),
                    elapsed_seconds=perf_counter() - started,
                )
            except Exception as exc:
                result = ImagePredictionResult(
                    image_path=image_path,
                    predictions=(),
                    elapsed_seconds=perf_counter() - started,
                    error=str(exc),
                )
            self.row_ready.emit(index, result)
            self.progress.emit(index + 1, total)
        self.finished.emit()


class ResearchWindow(QMainWindow):
    def __init__(self, bundle: ModelBundle) -> None:
        super().__init__()
        self.bundle = bundle
        self.current_result: ImagePredictionResult | None = None
        self.batch_results: list[ImagePredictionResult | None] = []
        self._thread: QThread | None = None
        self._worker: QObject | None = None
        self._job_kind: str | None = None

        self.setWindowTitle("ECG Image Classifier — Research Viewer")
        self.setMinimumSize(1080, 720)
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(
                min(1440, int(available.width() * 0.9)),
                min(920, int(available.height() * 0.9)),
            )
        self.setStyleSheet(APP_STYLE)
        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(16, 12, 16, 12)
        content_layout.setSpacing(10)

        warning = QLabel(DISCLAIMER_RU)
        warning.setObjectName("Warning")
        warning.setWordWrap(True)
        content_layout.addWidget(warning)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_single_tab(), "Один снимок")
        self.tabs.addTab(self._build_batch_tab(), "Пакетная обработка")
        self.tabs.addTab(self._build_about_tab(), "О проекте")
        content_layout.addWidget(self.tabs, 1)
        root.addWidget(content, 1)

        self.setCentralWidget(central)
        status = QStatusBar()
        self.setStatusBar(status)
        self.statusBar().showMessage("Модель загружена и готова к исследовательскому анализу")

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("Header")
        header.setFixedHeight(68)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 0, 20, 0)

        logo = QLabel("ECG")
        logo.setObjectName("Logo")
        layout.addWidget(logo)

        title = QLabel("ECG Image Classifier")
        title.setObjectName("Title")
        layout.addWidget(title)
        layout.addStretch()

        chip = QLabel(
            f"MobileNetV2 · {len(self.bundle.class_names)} кодов · "
            f"{self.bundle.image_size}×{self.bundle.image_size} · "
            f"{self.bundle.device.type.upper()}"
        )
        chip.setObjectName("Chip")
        layout.addWidget(chip)
        return header

    def _card(self) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        return frame, layout

    def _build_single_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        preview_card, preview_layout = self._card()
        preview_title = QLabel("Изображение ЭКГ")
        preview_title.setObjectName("SectionTitle")
        preview_layout.addWidget(preview_title)
        self.preview = ImagePreview()
        preview_layout.addWidget(self.preview, 1)
        self.current_file_label = QLabel("Файл не выбран")
        self.current_file_label.setObjectName("Muted")
        self.current_file_label.setWordWrap(True)
        preview_layout.addWidget(self.current_file_label)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Выбрать изображение")
        self.open_button.setObjectName("Primary")
        self.open_button.clicked.connect(self.choose_single_image)
        actions.addWidget(self.open_button)
        self.pdf_button = QPushButton("Экспорт PDF")
        self.pdf_button.setObjectName("Export")
        self.pdf_button.setEnabled(False)
        self.pdf_button.clicked.connect(self.export_pdf)
        actions.addWidget(self.pdf_button)
        self.clear_button = QPushButton("Очистить")
        self.clear_button.clicked.connect(self.clear_single)
        actions.addWidget(self.clear_button)
        actions.addStretch()
        preview_layout.addLayout(actions)

        self.single_progress = QProgressBar()
        self.single_progress.setRange(0, 0)
        self.single_progress.setVisible(False)
        preview_layout.addWidget(self.single_progress)

        scores_card, scores_layout = self._card()
        scores_title = QLabel("Оценки модели")
        scores_title.setObjectName("SectionTitle")
        scores_layout.addWidget(scores_title)
        self.summary_label = QLabel(
            "После обработки здесь появятся коды, превысившие сохранённые пороги."
        )
        self.summary_label.setObjectName("Summary")
        self.summary_label.setWordWrap(True)
        scores_layout.addWidget(self.summary_label)

        self.score_table = QTableWidget(0, 4)
        self.score_table.setHorizontalHeaderLabels(
            ["Код класса", "Оценка", "Порог", "Выше порога"]
        )
        self.score_table.setAlternatingRowColors(True)
        self.score_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.score_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.score_table.verticalHeader().setVisible(False)
        header = self.score_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        scores_layout.addWidget(self.score_table, 1)

        splitter.addWidget(preview_card)
        splitter.addWidget(scores_card)
        splitter.setSizes([560, 560])
        layout.addWidget(splitter, 1)
        return tab

    def _build_batch_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)

        card, card_layout = self._card()
        title = QLabel("Пакетная обработка изображений")
        title.setObjectName("SectionTitle")
        card_layout.addWidget(title)
        description = QLabel(
            "Файлы обрабатываются локально и последовательно одной моделью. "
            "CSV содержит исходные оценки и пороги, но не медицинские рекомендации."
        )
        description.setObjectName("Muted")
        description.setWordWrap(True)
        card_layout.addWidget(description)

        actions = QHBoxLayout()
        self.batch_open_button = QPushButton("Выбрать изображения")
        self.batch_open_button.setObjectName("Primary")
        self.batch_open_button.clicked.connect(self.choose_batch_images)
        actions.addWidget(self.batch_open_button)
        self.csv_button = QPushButton("Экспорт CSV")
        self.csv_button.setObjectName("Export")
        self.csv_button.setEnabled(False)
        self.csv_button.clicked.connect(self.export_batch_csv)
        actions.addWidget(self.csv_button)
        self.batch_clear_button = QPushButton("Очистить")
        self.batch_clear_button.clicked.connect(self.clear_batch)
        actions.addWidget(self.batch_clear_button)
        actions.addStretch()
        card_layout.addLayout(actions)

        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        card_layout.addWidget(self.batch_progress)

        self.batch_table = QTableWidget(0, 5)
        self.batch_table.setHorizontalHeaderLabels(
            ["Файл", "Статус", "Коды выше порога", "Максимальный код", "Время"]
        )
        self.batch_table.setAlternatingRowColors(True)
        self.batch_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.batch_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.batch_table.verticalHeader().setVisible(False)
        header = self.batch_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        card_layout.addWidget(self.batch_table, 1)
        layout.addWidget(card, 1)
        return tab

    def _build_about_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        card, card_layout = self._card()

        title = QLabel("О проекте")
        title.setObjectName("SectionTitle")
        card_layout.addWidget(title)
        text = QLabel(
            "<p><b>Назначение:</b> исследовательский просмотр выходов "
            "многометочной модели MobileNetV2 для изображений ЭКГ.</p>"
            "<p><b>Ограничения:</b> внутренняя оценка получена на "
            "синтетических/отрендеренных изображениях. Независимой клинической "
            "валидации и подтверждённой точности на фотографиях нет.</p>"
            "<p><b>Интерпретация:</b> интерфейс показывает только коды модели, "
            "оценки и сохранённые пороги. Он намеренно не формирует диагноз, "
            "срочность или рекомендации по лечению.</p>"
            "<p><b>Конфиденциальность:</b> приложение работает локально. "
            "Экспортированные PDF могут содержать выбранное изображение, а CSV — "
            "имена локальных файлов; перед передачей их необходимо обезличить.</p>"
        )
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.RichText)
        card_layout.addWidget(text)

        model_info = QLabel(
            f"<b>SHA-256 модели:</b><br>{self.bundle.checkpoint_sha256}<br><br>"
            f"<b>Размер входа:</b> {self.bundle.image_size}×{self.bundle.image_size}<br>"
            f"<b>Число кодов:</b> {len(self.bundle.class_names)}<br>"
            f"<b>Устройство:</b> {self.bundle.device.type.upper()}"
        )
        model_info.setObjectName("Summary")
        model_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        card_layout.addWidget(model_info)
        card_layout.addStretch()
        layout.addWidget(card, 1)
        return tab

    @Slot()
    def choose_single_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать изображение ЭКГ",
            "",
            IMAGE_FILTER,
        )
        if not filename:
            return
        image_path = Path(filename)
        try:
            self.preview.set_image(image_path)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка изображения", str(exc))
            return
        self.current_file_label.setText(image_path.name)
        self.current_result = None
        self.pdf_button.setEnabled(False)
        self.score_table.setRowCount(0)
        self.summary_label.setText("Выполняется расчёт оценок…")
        self._start_worker(PredictionWorker(self.bundle, image_path), "single")

    def _start_worker(self, worker: QObject, job_kind: str) -> None:
        if self._thread is not None:
            return
        self._job_kind = job_kind
        self._thread = QThread(self)
        self._worker = worker
        worker.moveToThread(self._thread)
        self._thread.started.connect(worker.run)
        if isinstance(worker, PredictionWorker):
            worker.result_ready.connect(self._show_single_result)
            worker.error.connect(self._show_worker_error)
        elif isinstance(worker, BatchPredictionWorker):
            worker.row_ready.connect(self._show_batch_result)
            worker.progress.connect(self._show_batch_progress)
        worker.finished.connect(self._thread.quit)
        worker.finished.connect(worker.deleteLater)
        self._thread.finished.connect(self._job_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._set_busy(True)
        self._thread.start()

    def _set_busy(self, busy: bool) -> None:
        self.open_button.setEnabled(not busy)
        self.batch_open_button.setEnabled(not busy)
        self.clear_button.setEnabled(not busy)
        self.batch_clear_button.setEnabled(not busy)
        if busy and self._job_kind == "single":
            self.single_progress.setVisible(True)
        if busy and self._job_kind == "batch":
            self.batch_progress.setVisible(True)

    @Slot(object)
    def _show_single_result(self, result: ImagePredictionResult) -> None:
        self.current_result = result
        active = result.active_codes
        if active:
            self.summary_label.setText(
                "Выше сохранённых порогов: "
                + ", ".join(active)
                + ". Это выход алгоритма, а не диагноз."
            )
        else:
            self.summary_label.setText(
                "Ни один код не превысил сохранённый порог. "
                "Это не подтверждает норму и не исключает заболевание."
            )
        self._fill_score_table(result)
        self.pdf_button.setEnabled(True)
        self.statusBar().showMessage(
            f"Обработка завершена за {result.elapsed_seconds:.2f} с"
        )

    def _fill_score_table(self, result: ImagePredictionResult) -> None:
        self.score_table.setRowCount(len(result.predictions))
        active_background = QColor("#dff0e8")
        for row, prediction in enumerate(result.predictions):
            values = (
                prediction.code,
                f"{prediction.score:.1%}",
                f"{prediction.threshold:.1%}",
                "да" if prediction.active else "нет",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if prediction.active:
                    item.setBackground(active_background)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.score_table.setItem(row, column, item)

    @Slot(str)
    def _show_worker_error(self, message: str) -> None:
        self.current_result = None
        self.pdf_button.setEnabled(False)
        self.summary_label.setText("Обработка не выполнена.")
        QMessageBox.critical(self, "Ошибка обработки", message)
        self.statusBar().showMessage("Ошибка обработки изображения")

    @Slot()
    def _job_finished(self) -> None:
        job_kind = self._job_kind
        self.single_progress.setVisible(False)
        self.batch_progress.setVisible(False)
        self._thread = None
        self._worker = None
        self._job_kind = None
        self._set_busy(False)
        if job_kind == "batch":
            completed = [result for result in self.batch_results if result is not None]
            self.csv_button.setEnabled(bool(completed))
            self.statusBar().showMessage(f"Обработано файлов: {len(completed)}")

    @Slot()
    def clear_single(self) -> None:
        self.current_result = None
        self.preview.clear_image()
        self.current_file_label.setText("Файл не выбран")
        self.score_table.setRowCount(0)
        self.summary_label.setText(
            "После обработки здесь появятся коды, превысившие сохранённые пороги."
        )
        self.pdf_button.setEnabled(False)
        self.statusBar().showMessage("Одиночный результат очищен")

    @Slot()
    def choose_batch_images(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self,
            "Выбрать изображения ЭКГ",
            "",
            IMAGE_FILTER,
        )
        if not filenames:
            return
        paths = [Path(filename) for filename in filenames]
        self.batch_results = [None] * len(paths)
        self.batch_table.setRowCount(len(paths))
        for row, path in enumerate(paths):
            self.batch_table.setItem(row, 0, QTableWidgetItem(path.name))
            self.batch_table.setItem(row, 1, QTableWidgetItem("ожидает"))
        self.batch_progress.setRange(0, len(paths))
        self.batch_progress.setValue(0)
        self.csv_button.setEnabled(False)
        self._start_worker(BatchPredictionWorker(self.bundle, paths), "batch")

    @Slot(int, object)
    def _show_batch_result(self, row: int, result: ImagePredictionResult) -> None:
        self.batch_results[row] = result
        if result.error:
            values = (result.image_path.name, "ошибка", "", "", f"{result.elapsed_seconds:.2f} с")
            background = QColor("#fde7e7")
        else:
            active = ", ".join(result.active_codes) or "нет"
            top = result.predictions[0] if result.predictions else None
            top_text = f"{top.code} · {top.score:.1%}" if top else "—"
            values = (
                result.image_path.name,
                "обработан",
                active,
                top_text,
                f"{result.elapsed_seconds:.2f} с",
            )
            background = QColor("#e8f3fb")
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setBackground(background)
            self.batch_table.setItem(row, column, item)
        if result.error:
            self.batch_table.item(row, 1).setToolTip(result.error)

    @Slot(int, int)
    def _show_batch_progress(self, current: int, total: int) -> None:
        self.batch_progress.setMaximum(total)
        self.batch_progress.setValue(current)
        self.statusBar().showMessage(f"Пакетная обработка: {current}/{total}")

    @Slot()
    def clear_batch(self) -> None:
        self.batch_results = []
        self.batch_table.setRowCount(0)
        self.csv_button.setEnabled(False)
        self.statusBar().showMessage("Пакетный результат очищен")

    @Slot()
    def export_batch_csv(self) -> None:
        results = [result for result in self.batch_results if result is not None]
        if not results:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить исследовательские оценки",
            "ecg_model_scores.csv",
            "CSV (*.csv)",
        )
        if not filename:
            return
        destination = Path(filename)
        if destination.suffix.lower() != ".csv":
            destination = destination.with_suffix(".csv")
        try:
            write_batch_csv(
                results,
                destination,
                checkpoint_sha256=self.bundle.checkpoint_sha256,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
            return
        QMessageBox.information(
            self,
            "Экспорт завершён",
            "CSV сохранён локально. Перед передачей проверьте имена файлов "
            "и при необходимости обезличьте их.",
        )

    @Slot()
    def export_pdf(self) -> None:
        if self.current_result is None:
            return
        answer = QMessageBox.question(
            self,
            "Экспорт локального PDF",
            "PDF будет содержать выбранное изображение ЭКГ и оценки модели. "
            "Продолжить? Перед передачей отчёта убедитесь, что изображение обезличено.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить исследовательский PDF",
            "ecg_research_scores.pdf",
            "PDF (*.pdf)",
        )
        if not filename:
            return
        destination = Path(filename)
        if destination.suffix.lower() != ".pdf":
            destination = destination.with_suffix(".pdf")
        try:
            write_single_pdf(self.current_result, self.bundle, destination)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
            return
        QMessageBox.information(self, "Экспорт завершён", "PDF сохранён локально.")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.information(
                self,
                "Обработка выполняется",
                "Дождитесь завершения текущей обработки перед закрытием приложения.",
            )
            event.ignore()
            return
        event.accept()


def write_single_pdf(
    result: ImagePredictionResult,
    bundle: ModelBundle,
    output_path: str | Path,
) -> Path:
    """Write a local PDF with image and transparent model scores only."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = QPdfWriter(str(destination))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setResolution(144)
    writer.setTitle("ECG Image Classifier — research scores")
    writer.setCreator("ecg-image-classifier-research")
    app = QApplication.instance()
    font_family = configure_application_font(app) if app is not None else "Sans Serif"

    painter = QPainter()
    if not painter.begin(writer):
        raise RuntimeError(f"Не удалось создать PDF: {destination}")
    try:
        page = writer.pageLayout().paintRectPixels(writer.resolution())
        margin = 70.0
        left = float(page.left()) + margin
        top = float(page.top()) + margin
        width = float(page.width()) - 2 * margin
        bottom = float(page.bottom()) - margin
        y = top

        title_font = QFont(font_family, 16, QFont.Weight.Bold)
        body_font = QFont(font_family, 9)
        mono_font = QFont(font_family, 9)

        painter.setPen(QColor("#172b4d"))
        painter.setFont(title_font)
        painter.drawText(
            QRectF(left, y, width, 42),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "ECG Image Classifier — исследовательские оценки",
        )
        y += 52

        painter.setFont(body_font)
        painter.setPen(QColor("#5c3b00"))
        painter.drawText(
            QRectF(left, y, width, 68),
            Qt.AlignmentFlag.AlignLeft
            | Qt.AlignmentFlag.AlignTop
            | Qt.TextFlag.TextWordWrap,
            DISCLAIMER_RU,
        )
        y += 76

        painter.setPen(QColor("#52657a"))
        details = (
            f"Создано: {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}\n"
            f"Локальный файл: {result.image_path.name}\n"
            f"Модель SHA-256: {bundle.checkpoint_sha256}\n"
            f"Время обработки: {result.elapsed_seconds:.2f} с"
        )
        painter.drawText(
            QRectF(left, y, width, 78),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            details,
        )
        y += 88

        image = QImage(str(result.image_path))
        if not image.isNull():
            scaled = image.scaled(
                int(width),
                430,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            image_x = left + (width - scaled.width()) / 2
            painter.drawImage(QPointF(image_x, y), scaled)
            y += scaled.height() + 28

        painter.setPen(QColor("#172b4d"))
        painter.setFont(QFont(font_family, 11, QFont.Weight.Bold))
        painter.drawText(QPointF(left, y), "Коды и оценки модели")
        y += 24
        painter.setFont(mono_font)

        for prediction in result.predictions:
            if y + 23 > bottom:
                writer.newPage()
                y = top
                painter.setFont(body_font)
                painter.setPen(QColor("#5c3b00"))
                painter.drawText(
                    QRectF(left, y, width, 48),
                    Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignTop
                    | Qt.TextFlag.TextWordWrap,
                    DISCLAIMER_RU,
                )
                y += 58
                painter.setFont(mono_font)
            if prediction.active:
                painter.fillRect(QRectF(left, y - 15, width, 21), QColor("#dff0e8"))
            painter.setPen(QColor("#172b4d"))
            line = (
                f"{prediction.code:<8}  оценка {prediction.score:>7.2%}  "
                f"порог {prediction.threshold:>7.2%}  "
                f"выше порога: {'да' if prediction.active else 'нет'}"
            )
            painter.drawText(QPointF(left + 5, y), line)
            y += 22

        y += 12
        if y + 50 > bottom:
            writer.newPage()
            y = top
        painter.setFont(body_font)
        painter.setPen(QColor("#52657a"))
        painter.drawText(
            QRectF(left, y, width, 50),
            Qt.AlignmentFlag.AlignLeft
            | Qt.AlignmentFlag.AlignTop
            | Qt.TextFlag.TextWordWrap,
            RESEARCH_DISCLAIMER,
        )
    finally:
        painter.end()
    return destination


def run_desktop(bundle: ModelBundle) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("ECG Image Classifier")
    app.setOrganizationName("ecg-image-classifier-research")
    app.setStyle("Fusion")
    configure_application_font(app)
    window = ResearchWindow(bundle)
    window.show()
    return app.exec()
