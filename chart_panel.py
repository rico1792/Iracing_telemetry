"""Graphique de télémétrie autonome : figure, canevas, barre d'outils et détachement en fenêtre."""
import bisect

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QPushButton, QMainWindow,
                             QSizePolicy)
from PyQt6.QtCore import pyqtSignal
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavToolbar)


# Marges du tracé : gauche/droite en fraction de la largeur, haut/bas en pixels
PLOT_LEFT = 0.085
PLOT_RIGHT = 0.93
TOP_MARGIN_PX = 10
BOTTOM_MARGIN_PX = 24
BOTTOM_MARGIN_XLABEL_PX = 46


def interp_line_y(line, x):
    """Interpole la valeur Y d'une courbe matplotlib pour une abscisse x."""
    # Recherche dichotomique directe sur les séquences : évite de convertir
    # toute la série en tableau à chaque mouvement de souris.
    try:
        xd = line.get_xdata()
        yd = line.get_ydata()
        n = min(len(xd), len(yd))
    except Exception:
        return None
    if n < 2:
        return None

    if x <= xd[0]:
        return float(yd[0])
    if x >= xd[n - 1]:
        return float(yd[n - 1])

    idx = bisect.bisect_left(xd, x, 0, n)
    idx = max(1, min(idx, n - 1))
    x0 = float(xd[idx - 1])
    x1 = float(xd[idx])
    y0 = float(yd[idx - 1])
    y1 = float(yd[idx])
    if x1 == x0:
        return y1
    a = (x - x0) / (x1 - x0)
    return y0 + (y1 - y0) * a


class ChartPanel(QWidget):
    """Un graphique avec sa propre figure, sa barre d'outils et un bouton « Détacher »."""
    detach_toggled = pyqtSignal(str)

    def __init__(self, key, title, show_xlabel=False, parent=None):
        super().__init__(parent)
        self.key = key
        self.title = title
        self.blit_bg = None  # fond capturé pour le blitting du curseur
        self._show_xlabel = show_xlabel

        self.figure = Figure(facecolor='#ffffff')
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(90)
        self.canvas.mpl_connect('resize_event', self._on_resize)

        # Barre d'outils matplotlib : zoom, pan, reset, sauvegarde
        self.toolbar = NavToolbar(self.canvas, self)
        self.toolbar.setStyleSheet(
            "background:#f0f0f0; color:#333; border: none;")
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding,
                             QSizePolicy.Policy.Preferred)
        self._spacer_action = self.toolbar.addWidget(spacer)
        self.detach_button = QPushButton()
        self.detach_button.clicked.connect(
            lambda: self.detach_toggled.emit(self.key))
        self.toolbar.addWidget(self.detach_button)
        self.set_detached(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

    def add_control(self, widget):
        """Ajoute un contrôle (ex. case à cocher) à gauche du bouton « Détacher »."""
        self.toolbar.insertWidget(self._spacer_action, widget)

    def set_detached(self, detached):
        if detached:
            self.detach_button.setText("Réintégrer")
            self.detach_button.setToolTip("Ramener ce graphique dans la fenêtre principale")
        else:
            self.detach_button.setText("Détacher")
            self.detach_button.setToolTip(
                "Ouvrir ce graphique dans sa propre fenêtre pleine taille")

    def _on_resize(self, event):
        """Garde des marges fixes en pixels pour que les graduations restent lisibles."""
        height = self.figure.bbox.height
        if height <= 0:
            return
        bottom_px = BOTTOM_MARGIN_XLABEL_PX if self._show_xlabel else BOTTOM_MARGIN_PX
        self.figure.subplots_adjust(
            left=PLOT_LEFT, right=PLOT_RIGHT,
            top=1.0 - TOP_MARGIN_PX / height, bottom=bottom_px / height)


class DetachedChartWindow(QMainWindow):
    """Fenêtre plein écran qui accueille un ChartPanel détaché."""
    closed = pyqtSignal(str)

    def __init__(self, panel):
        super().__init__()
        self.key = panel.key
        self.setWindowTitle(f"{panel.title} - iRacing Télémétrie Pro")
        self.setCentralWidget(panel)
        self.showMaximized()

    def closeEvent(self, event):
        # Rend le panneau à la fenêtre principale avant de fermer celle-ci
        self.takeCentralWidget()
        self.closed.emit(self.key)
        event.accept()
