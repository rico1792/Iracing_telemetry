"""Mini-carte du circuit : tour de référence en gris épais, tour en cours en rouge.

Les points sont des couples (x, y) déjà projetés par l'appelant. L'axe Y est
inversé à l'écran (vers le haut), comme dans le dashboard F125.
"""
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget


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
        self.setFixedSize(260, 200)
        self._base: list = []
        self._live: list = []
        self._current = None

    def set_base(self, points: list):
        """Définit le fond de piste (dernier tour sauvegardé)."""
        self._base = points
        self.update()

    def set_live(self, points: list, current):
        """Définit le tour en cours et la position courante (ou None)."""
        self._live = points
        self._current = current
        self.update()

    def clear(self):
        self._base = []
        self._live = []
        self._current = None
        self.update()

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
            return QPointF(off_x + (x - min_x) * scale,
                           off_y + (max_y - y) * scale)
        return to_px

    @staticmethod
    def _path(points: list, to_px) -> QPainterPath:
        path = QPainterPath()
        path.moveTo(to_px(*points[0]))
        for x, y in points[1:]:
            path.lineTo(to_px(x, y))
        return path

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(self.BG_COLOR))
        painter.setPen(QColor(self.BORDER_COLOR))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        ref = self._base + self._live
        if len(ref) < 2:
            painter.setPen(QColor(self.TEXT_COLOR))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Tracé en attente")
            painter.end()
            return

        to_px = self._projector(ref)
        cap = Qt.PenCapStyle.RoundCap
        join = Qt.PenJoinStyle.RoundJoin

        if len(self._base) >= 2:
            pen = QPen(QColor(self.BASE_COLOR), 8, Qt.PenStyle.SolidLine, cap, join)
            painter.setPen(pen)
            painter.drawPath(self._path(self._base, to_px))

        if len(self._live) >= 2:
            pen = QPen(QColor(self.LIVE_COLOR), 3, Qt.PenStyle.SolidLine, cap, join)
            painter.setPen(pen)
            painter.drawPath(self._path(self._live, to_px))

        if self._current is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self.DOT_COLOR))
            painter.drawEllipse(to_px(*self._current), 4, 4)

        painter.end()
