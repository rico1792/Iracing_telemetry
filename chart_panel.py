"""Panneaux de télémétrie PyQtGraph et navigation synchronisée."""
import bisect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPdfWriter
from PyQt6.QtSvg import QSvgGenerator
from PyQt6.QtWidgets import (QFileDialog, QGraphicsItem, QMainWindow,
                             QMessageBox, QPushButton, QSizePolicy, QToolBar,
                             QVBoxLayout, QWidget)
from pyqtgraph.exporters import ImageExporter


def _curve_pen(color, width, dashed):
    pen = pg.mkPen(color, width=width)
    if dashed:
        pen.setDashPattern([6.0, 3.0])
    else:
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def interp_line_y(line, x):
    xd, yd = line.get_xdata(), line.get_ydata()
    n = min(len(xd), len(yd))
    if n < 2:
        return None
    if x <= xd[0]:
        return float(yd[0])
    if x >= xd[n - 1]:
        return float(yd[n - 1])
    idx = max(1, min(bisect.bisect_left(xd, x, 0, n), n - 1))
    x0, x1 = float(xd[idx - 1]), float(xd[idx])
    y0, y1 = float(yd[idx - 1]), float(yd[idx])
    return y1 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)


class ChartLine:
    """Courbe et données originales utilisées par la lecture du curseur."""
    def __init__(self, axes, x, y, color, width=1.4, dashed=False,
                 marker=False, step=False, label="", alpha=1.0, fill=False,
                 static=False):
        self.axes = axes
        self._color = color
        self._marker = marker
        self._dashed = dashed
        self._step = step
        self._label = label
        self._alpha = alpha
        self._x, self._y = [], []
        qcolor = QColor(color)
        qcolor.setAlphaF(alpha)
        pen = _curve_pen(qcolor, width, dashed)
        if marker:
            self.item = pg.ScatterPlotItem(
                size=6, pen=pg.mkPen("w", width=0.9), brush=pg.mkBrush(color))
        else:
            options = {"pen": pen, "antialias": True}
            if fill:
                fill_color = QColor(color)
                fill_color.setAlphaF(0.15)
                options.update(fillLevel=0, brush=pg.mkBrush(fill_color))
            self.item = pg.PlotDataItem(**options)
        if marker:
            self.item.setZValue(100)
        elif fill:
            self.item.setZValue(-10)
        axes.item.addItem(self.item, ignoreBounds=marker)
        self.set_data(x, y)
        if static and not marker and len(x) > 1 and np.all(np.diff(x) >= 0):
            self.item.setClipToView(True)
            self.item.curve.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)

    def set_data(self, x, y):
        self._x, self._y = x, y
        if self._step and len(x) > 1:
            xs = np.asarray(x, dtype=float)
            ys = np.asarray(y, dtype=float)
            middle = (xs[:-1] + xs[1:]) / 2
            draw_x = np.concatenate(([xs[0]], np.repeat(middle, 2), [xs[-1]]))
            draw_y = np.repeat(ys, 2)
            self.item.setData(draw_x, draw_y)
        else:
            self.item.setData(x, y)

    def get_xdata(self):
        return self._x

    def get_ydata(self):
        return self._y

    def set_visible(self, visible):
        self.item.setVisible(visible)

    def get_visible(self):
        return self.item.isVisible()

    def get_alpha(self):
        return self._alpha

    def get_marker(self):
        return "o" if self._marker else None

    def get_color(self):
        return self._color

    def set_color(self, color):
        if color == self._color:
            return
        self._color = color
        if self._marker:
            self.item.setBrush(pg.mkBrush(color))

    def get_label(self):
        return self._label

    def remove(self):
        if self.axes is not None:
            axes = self.axes
            axes.item.removeItem(self.item)
            if self in axes.lines:
                axes.lines.remove(self)
            self.axes = None


class CursorLine:
    def __init__(self, axes):
        self.item = pg.InfiniteLine(angle=90, movable=False,
                                    pen=pg.mkPen("#222222", width=1))
        self.item.setZValue(99)
        axes.item.addItem(self.item, ignoreBounds=True)
        self.item.hide()

    def set_xdata(self, values):
        self.item.setPos(values[0])

    def set_alpha(self, alpha):
        self.item.setOpacity(alpha)
        self.item.setVisible(alpha > 0)


class CursorText:
    def __init__(self, axes, color):
        self.axes = axes
        self.x, self.fraction = 0, 0.92
        self.item = pg.TextItem(color="w", anchor=(0.5, 0),
                                fill=pg.mkBrush(color))
        self.item.setZValue(101)
        axes.item.addItem(self.item, ignoreBounds=True)
        self.item.hide()
        axes.item.getViewBox().sigYRangeChanged.connect(self._range_changed)

    def _range_changed(self, *_args):
        lo, hi = self.axes.get_ylim()
        self.item.setPos(self.x, lo + self.fraction * (hi - lo))

    def set_text(self, text):
        self.item.setText(text)

    def set_position(self, pos):
        self.x, self.fraction = pos
        self._range_changed()

    def set_bbox(self, box):
        self.item.fill = pg.mkBrush(box["fc"])
        self.item.update()

    def set_visible(self, visible):
        self.item.setVisible(visible)

    def get_visible(self):
        return self.item.isVisible()

    def remove(self):
        self.axes.item.getViewBox().sigYRangeChanged.disconnect(self._range_changed)
        self.axes.item.removeItem(self.item)


class ChartAxes:
    """Opérations de tracé utilisées par la fenêtre de télémétrie."""
    def __init__(self, panel):
        self.panel = panel
        self.item = panel.canvas.getPlotItem()
        self.lines = []
        self._legend = None
        self._yticks = None
        self.item.showGrid(x=True, y=True, alpha=0.25)
        self.item.getViewBox().setMouseEnabled(x=True, y=False)
        self.item.getViewBox().disableAutoRange()
        self.item.getAxis("left").setWidth(55)
        self.item.getAxis("right").setWidth(55)
        self.item.showAxis("right")
        self.item.getAxis("right").setStyle(showValues=False)

    @property
    def bbox(self):
        return SimpleNamespace(width=self.item.getViewBox().width())

    def plot(self, x, y, **options):
        line = ChartLine(
            self, x, y, options.get("color", "#e8112d"),
            width=options.get("lw", 1.4),
            dashed=options.get("linestyle") == "--",
            marker=options.get("marker") == "o",
            step=options.get("drawstyle") == "steps-mid",
            label=options.get("label", ""), alpha=options.get("alpha", 1.0),
            static=options.get("static", False))
        self.lines.append(line)
        return (line,)

    def axvline(self, *_args, **_kwargs):
        return CursorLine(self)

    def fill_between(self, x, _baseline, y, **options):
        return ChartLine(self, x, y, options["color"], width=0, fill=True)

    def text(self, _x, _y, text, **options):
        color = options.get("bbox", {}).get("fc", "#333333")
        bubble = CursorText(self, color)
        bubble.set_text(text)
        return bubble

    def set_ylim(self, lo, hi):
        self.item.setYRange(lo, hi, padding=0)

    def get_ylim(self):
        return self.item.viewRange()[1]

    def set_xlim(self, lo, hi):
        self.item.setXRange(lo, hi, padding=0)

    def get_xlim(self):
        return self.item.viewRange()[0]

    def set_xlabel(self, text):
        self.item.setLabel("bottom", text)

    def set_yticks(self, ticks):
        self._yticks = ticks

    def set_yticklabels(self, labels):
        self.item.getAxis("left").setTicks([list(zip(self._yticks, labels))])

    def set_channel_label(self, text):
        self.item.setLabel("right", text, color="#555555")

    def set_legend(self, lines, neutral=False):
        if self._legend is not None:
            self.item.removeItem(self._legend)
            self.item.legend = None
            self._legend = None
        labeled = [line for line in lines
                   if line.get_label() and (neutral or line.get_visible())]
        if labeled:
            self._legend = self.item.addLegend(offset=(-5, 5))
            for line in labeled:
                sample = line.item
                if neutral:
                    sample = pg.PlotDataItem(
                        pen=_curve_pen("#444444", 2.0, line._dashed))
                self._legend.addItem(sample, line.get_label())


class ChartPanel(QWidget):
    detach_toggled = pyqtSignal(str)
    cursor_moved = pyqtSignal(object)
    x_range_changed = pyqtSignal(object)
    history_back = pyqtSignal()
    history_forward = pyqtSignal()

    def __init__(self, key, title, parent=None):
        super().__init__(parent)
        self.key, self.title = key, title
        self.canvas = pg.PlotWidget(background="w")
        self.canvas.setMinimumHeight(90)
        self.axes = ChartAxes(self)
        self.axes.item.getViewBox().sigXRangeChanged.connect(
            lambda *_: self.x_range_changed.emit(self.axes))
        self._mouse_proxy = pg.SignalProxy(
            self.canvas.scene().sigMouseMoved, rateLimit=120, slot=self._mouse_moved)

        self.toolbar = QToolBar()
        self.toolbar.setStyleSheet("background:#f0f0f0; color:#333; border:none;")
        self.toolbar.addAction("Vue complète", self._home)
        self.toolbar.addAction("Précédent", lambda: self.history_back.emit())
        self.toolbar.addAction("Suivant", lambda: self.history_forward.emit())
        self.toolbar.addAction("Déplacer", self._pan)
        self.toolbar.addAction("Zoom", self._zoom)
        self.toolbar.addAction("Enregistrer", self._save_image)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._spacer_action = self.toolbar.addWidget(spacer)
        self.detach_button = QPushButton()
        self.detach_button.clicked.connect(lambda: self.detach_toggled.emit(self.key))
        self.toolbar.addWidget(self.detach_button)
        self.set_detached(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

    def _mouse_moved(self, event):
        position = event[0]
        view = self.axes.item.getViewBox()
        if view.sceneBoundingRect().contains(position):
            self.cursor_moved.emit(SimpleNamespace(
                inaxes=self.axes, xdata=view.mapSceneToView(position).x()))

    def _home(self):
        view = self.axes.item.getViewBox()
        view.enableAutoRange(axis="x")
        view.updateAutoRange()
        view.disableAutoRange(axis="x")

    def _pan(self):
        self.axes.item.getViewBox().setMouseMode(pg.ViewBox.PanMode)

    def _zoom(self):
        self.axes.item.getViewBox().setMouseMode(pg.ViewBox.RectMode)

    def _save_image(self):
        path, selected = QFileDialog.getSaveFileName(
            self, "Enregistrer le graphique", "",
            "PNG (*.png);;JPEG (*.jpg);;SVG (*.svg);;PDF (*.pdf)")
        if path:
            if not Path(path).suffix:
                path += {"JPEG (*.jpg)": ".jpg", "SVG (*.svg)": ".svg",
                         "PDF (*.pdf)": ".pdf"}.get(selected, ".png")
            try:
                suffix = Path(path).suffix.lower()
                if suffix in (".svg", ".pdf"):
                    self._save_vector_image(path, suffix)
                elif not ImageExporter(self.axes.item).export(path):
                    raise OSError("Impossible d'écrire l'image.")
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.critical(self, "Export impossible", str(error))

    def _save_vector_image(self, path, suffix):
        cached = [(line.item.curve, line.item.curve.cacheMode())
                  for line in self.axes.lines
                  if isinstance(line.item, pg.PlotDataItem)
                  and line.item.curve.cacheMode() != QGraphicsItem.CacheMode.NoCache]
        for curve, _mode in cached:
            curve.setCacheMode(QGraphicsItem.CacheMode.NoCache)
        try:
            exporter = ImageExporter(self.axes.item)
            source = QRectF(exporter.getSourceRect())
            if suffix == ".svg":
                writer = QSvgGenerator()
                writer.setFileName(path)
                writer.setSize(QSize(max(1, round(source.width())),
                                     max(1, round(source.height()))))
            else:
                writer = QPdfWriter(path)
            painter = QPainter(writer)
            if not painter.isActive():
                raise OSError("Impossible d'écrire le fichier.")
            try:
                target = QRectF(0, 0, writer.width(), writer.height())
                exporter.getScene().render(
                    painter, target, source, Qt.AspectRatioMode.KeepAspectRatio)
            finally:
                painter.end()
        finally:
            for curve, mode in cached:
                curve.setCacheMode(mode)

    def add_control(self, widget):
        self.toolbar.insertWidget(self._spacer_action, widget)

    def set_detached(self, detached):
        self.detach_button.setText("Réintégrer" if detached else "Détacher")


class DetachedChartWindow(QMainWindow):
    closed = pyqtSignal(str)

    def __init__(self, panel):
        super().__init__()
        self.key = panel.key
        self.setWindowTitle(f"{panel.title} - iRacing Télémétrie Pro")
        self.setCentralWidget(panel)
        self.showMaximized()

    def closeEvent(self, event):
        self.takeCentralWidget()
        self.closed.emit(self.key)
        event.accept()
