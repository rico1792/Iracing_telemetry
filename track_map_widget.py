"""Mini-carte du circuit avec fond de piste et trajectoires superposées.

Les points sont des couples (x, y) déjà projetés par l'appelant. Par défaut,
l'axe Y est inversé à l'écran (vers le haut), comme dans le dashboard F125 ;
`set_invert_y(False)` désactive cette inversion (utilisé pour F1, dont le repère
monde Z est orienté à l'opposé).
"""
import math

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (QHBoxLayout, QPushButton, QSizePolicy,
                             QVBoxLayout, QWidget)


class TrackMapPanel(QWidget):
    """Mini-carte munie du même mécanisme de détachement que les graphiques."""
    detach_toggled = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.key = "track_map"
        self.title = "Mini-carte du circuit"
        self.map = TrackMapWidget()

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.addStretch()
        self.reset_zoom_button = QPushButton("Vue complète")
        self.reset_zoom_button.setToolTip("Réinitialiser le zoom et la position")
        self.reset_zoom_button.clicked.connect(self.map.reset_zoom)
        toolbar.addWidget(self.reset_zoom_button)
        self.detach_button = QPushButton()
        self.detach_button.clicked.connect(
            lambda: self.detach_toggled.emit(self.key))
        toolbar.addWidget(self.detach_button)
        self.set_detached(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(toolbar)
        layout.addWidget(self.map, 1)

    def set_detached(self, detached):
        if detached:
            self.detach_button.setText("Réintégrer")
            self.detach_button.setToolTip(
                "Ramener la mini-carte dans la fenêtre principale")
        else:
            self.detach_button.setText("Détacher")
            self.detach_button.setToolTip(
                "Ouvrir la mini-carte dans sa propre fenêtre")


class TrackMapWidget(QWidget):
    PADDING = 12
    BASE_COLOR = "#c8c8cc"
    LIVE_COLOR = "#d32f2f"
    DOT_COLOR = "#1565c0"
    BG_COLOR = "#ffffff"
    BORDER_COLOR = "#dcdce0"
    TEXT_COLOR = "#666666"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 220)
        size_policy = QSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        size_policy.setHeightForWidth(True)
        self.setSizePolicy(size_policy)
        self._base: list = []
        self._live: list = []
        self._current = None
        self._overlays: list = []
        self._boundaries: tuple = ()
        self._start = None
        self._sectors: list = []
        self._cursor = None
        self._cursor_color = self.LIVE_COLOR
        self._zoom = 1.0
        self._pan = QPointF()
        self._drag_pos = None
        self._background = None
        self._background_dpr = None
        self._cached_projector = None
        self._invert_y = True
        self.setToolTip("Molette : zoomer ; glisser : déplacer la carte")

    def set_invert_y(self, invert: bool):
        """Choisit si l'axe Y des points est affiché vers le haut (inversé)."""
        if self._invert_y != invert:
            self._invert_y = invert
            self._invalidate_background()

    def _invalidate_background(self):
        self._background = None
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._invalidate_background()

    def sizeHint(self):
        return QSize(260, 260)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return width

    def set_base(self, points: list):
        """Définit le tracé de référence pour les pistes sans fond statique."""
        self._base = points
        self._invalidate_background()

    def set_boundaries(self, outer, inner):
        """Définit les limites statiques du circuit, de l'extérieur vers l'intérieur."""
        self._boundaries = tuple(
            points for points in (outer, inner)
            if points is not None and len(points) >= 3)
        self._invalidate_background()

    def set_live(self, points: list, current):
        """Définit le tour en cours et la position courante (ou None)."""
        self._live = points
        self._current = current
        self._invalidate_background()

    def set_overlays(self, overlays: list):
        """Définit les trajectoires affichées avec leur couleur."""
        self._overlays = overlays
        self._invalidate_background()

    def set_markers(self, start, sectors: list):
        """Définit la ligne de départ/arrivée et les repères de secteurs."""
        self._start = start
        self._sectors = sectors
        self._invalidate_background()

    def set_cursor(self, point, color=None):
        """Positionne le curseur synchronisé avec les graphiques."""
        self._cursor = point
        if color is not None:
            self._cursor_color = color
        self.update()

    def clear(self):
        self._base = []
        self._live = []
        self._current = None
        self._overlays = []
        self._boundaries = ()
        self._start = None
        self._sectors = []
        self._cursor = None
        self.reset_zoom()
        self.update()

    def reset_zoom(self):
        self._zoom = 1.0
        self._pan = QPointF()
        self._invalidate_background()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta:
            event.ignore()
            return
        zoom = min(16.0, max(1.0, self._zoom * (1.2 ** (delta / 120.0))))
        if zoom == 1.0:
            self.reset_zoom()
        else:
            center = QPointF(self.width() / 2, self.height() / 2)
            anchor = event.position() - center
            self._pan = anchor - (anchor - self._pan) * (zoom / self._zoom)
            self._zoom = zoom
            self._invalidate_background()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None:
            self._pan += event.position() - self._drag_pos
            self._drag_pos = event.position()
            self._invalidate_background()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drag_pos is not None:
            self._drag_pos = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _projector(self, ref: list):
        xs = [p[0] for p in ref]
        ys = [p[1] for p in ref]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span = max(max_x - min_x, max_y - min_y, 1e-6)
        w = self.width() - 2 * self.PADDING
        h = self.height() - 2 * self.PADDING
        scale = min(w, h) / span
        off_x = self.PADDING + (w - (max_x - min_x) * scale) / 2
        off_y = self.PADDING + (h - (max_y - min_y) * scale) / 2

        def to_px(x: float, y: float) -> QPointF:
            center = QPointF(self.width() / 2, self.height() / 2)
            y_offset = (max_y - y) if self._invert_y else (y - min_y)
            point = QPointF(off_x + (x - min_x) * scale,
                            off_y + y_offset * scale)
            return center + (point - center) * self._zoom + self._pan
        return to_px

    @staticmethod
    def _path(points: list, to_px) -> QPainterPath:
        path = QPainterPath()
        path.moveTo(to_px(*points[0]))
        for x, y in points[1:]:
            path.lineTo(to_px(x, y))
        return path

    def paintEvent(self, _event):
        dpr = self.devicePixelRatioF()
        if self._background is None or self._background_dpr != dpr:
            pixmap = QPixmap(round(self.width() * dpr), round(self.height() * dpr))
            pixmap.setDevicePixelRatio(dpr)
            self._background = pixmap
            self._background_dpr = dpr
            self._paint_background(pixmap)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawPixmap(0, 0, self._background)
        if self._cursor is not None and self._cached_projector is not None:
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            painter.setBrush(QColor(self._cursor_color))
            painter.drawEllipse(self._cached_projector(*self._cursor), 5, 5)
        painter.end()

    def _paint_background(self, pixmap):
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(self.BG_COLOR))
        painter.setPen(QColor(self.BORDER_COLOR))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        overlay_points = [point for points, _color in self._overlays
                          for point in points]
        boundary_points = [point for points in self._boundaries
                           for point in points]
        ref = self._base + self._live + overlay_points + boundary_points
        if len(ref) < 2:
            self._cached_projector = None
            painter.setPen(QColor(self.TEXT_COLOR))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Tracé en attente")
            painter.end()
            return

        to_px = self._projector(ref)
        self._cached_projector = to_px
        cap = Qt.PenCapStyle.RoundCap
        join = Qt.PenJoinStyle.RoundJoin

        if self._boundaries:
            road = QPainterPath()
            road.setFillRule(Qt.FillRule.OddEvenFill)
            for boundary in self._boundaries:
                outline = self._path(boundary, to_px)
                outline.closeSubpath()
                road.addPath(outline)
            painter.fillPath(road, QColor("#d8d8dc"))
        elif self._overlays and len(self._base) >= 2:
            pen = QPen(QColor(self.BASE_COLOR), 8, Qt.PenStyle.SolidLine, cap, join)
            painter.setPen(pen)
            painter.drawPath(self._path(self._base, to_px))

        if len(self._live) >= 2:
            pen = QPen(QColor(self.LIVE_COLOR), 3, Qt.PenStyle.SolidLine, cap, join)
            painter.setPen(pen)
            painter.drawPath(self._path(self._live, to_px))

        for points, color in self._overlays:
            if len(points) >= 2:
                pen = QPen(QColor(color), 3, Qt.PenStyle.SolidLine, cap, join)
                painter.setPen(pen)
                painter.drawPath(self._path(points, to_px))

        next_point = next(
            (point for point in self._base[1:] if point != self._base[0]), None)
        if self._start is not None and next_point is not None:
            start_px = to_px(*self._start)
            next_px = to_px(*next_point)
            dx = next_px.x() - start_px.x()
            dy = next_px.y() - start_px.y()
            length = math.hypot(dx, dy)
            if length > 1e-6:
                half_width = 8.0
                normal_x = -dy * half_width / length
                normal_y = dx * half_width / length
                line_start = QPointF(start_px.x() - normal_x,
                                     start_px.y() - normal_y)
                line_end = QPointF(start_px.x() + normal_x,
                                   start_px.y() + normal_y)
                painter.setPen(QPen(QColor("#ffffff"), 7))
                painter.drawLine(line_start, line_end)
                start_pen = QPen(QColor("#333333"), 5, Qt.PenStyle.DashLine)
                start_pen.setDashPattern([1.0, 1.0])
                painter.setPen(start_pen)
                painter.drawLine(line_start, line_end)

        for point, label in self._sectors:
            center = to_px(*point)
            badge = QRectF(center.x() - 10, center.y() - 8, 20, 16)
            painter.setPen(QPen(QColor(self.BORDER_COLOR), 1))
            painter.setBrush(QColor(self.BG_COLOR))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor(self.TEXT_COLOR))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

        if self._current is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self.DOT_COLOR))
            painter.drawEllipse(to_px(*self._current), 4, 4)

        painter.end()
