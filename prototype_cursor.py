"""Prototype indépendant de curseur synchronisé pour les exports live F1."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGraphicsEllipseItem, QGraphicsItem,
    QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QVBoxLayout, QWidget,
)

from track_map_data import get_track_boundaries


REQUIRED_COLUMNS = {
    "lap_num", "lap_time", "lap_dist", "speed", "lat", "lon", "source",
    "track_name", "in_outlap", "is_in_pit", "is_in_garage",
}


def load_laps(path):
    """Lit un export live et sépare les passages sans relier deux tentatives."""
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(sorted(missing))}")
    if not df["source"].eq("f1").all():
        raise ValueError("Ce prototype accepte uniquement les exports live F1.")

    for column in ("lap_num", "lap_time", "lap_dist", "speed", "lat", "lon"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("in_outlap", "is_in_pit", "is_in_garage"):
        values = df[column].astype(str).str.strip().str.lower()
        if not values.isin(("true", "false")).all():
            raise ValueError(f"Valeurs invalides dans la colonne {column}.")
        df[column] = values.eq("true")

    valid = (
        np.isfinite(df[["lap_num", "lap_time", "lap_dist", "speed", "lat", "lon"]])
        .all(axis=1)
        & (df["lap_time"] > 0)
        & (df["lap_dist"] >= 0)
        & ~((df["lat"] == 0) & (df["lon"] == 0))
        & ~df["in_outlap"] & ~df["is_in_pit"] & ~df["is_in_garage"]
    )
    breaks = (
        ~valid | ~valid.shift(fill_value=False)
        | df["lap_num"].ne(df["lap_num"].shift())
        | df["track_name"].ne(df["track_name"].shift())
        | df["lap_time"].lt(df["lap_time"].shift())
        | df["lap_dist"].lt(df["lap_dist"].shift())
    ).cumsum()

    laps = []
    for _, lap in df[valid].groupby(breaks[valid], sort=False):
        lap = lap.drop_duplicates(subset="lap_dist", keep="last")
        if len(lap) < 2:
            continue
        laps.append({
            "number": int(lap["lap_num"].iloc[0]),
            "track": str(lap["track_name"].iloc[0]),
            "time": lap["lap_time"].to_numpy(dtype=float),
            "distance": lap["lap_dist"].to_numpy(dtype=float),
            "speed": lap["speed"].to_numpy(dtype=float),
            "x": lap["lon"].to_numpy(dtype=float),
            "z": lap["lat"].to_numpy(dtype=float),
        })
    if not laps:
        raise ValueError("Aucun passage F1 avec distance et position valides.")
    return laps


class TrackView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QBrush(QColor("white")))
        self.setMinimumSize(300, 300)
        self._marker = None

    @staticmethod
    def _path(points):
        path = QPainterPath(QPointF(*points[0]))
        for x, z in points[1:]:
            path.lineTo(x, z)
        return path

    def set_lap(self, lap):
        self._scene.clear()
        boundaries = get_track_boundaries("f1", lap["track"])
        if boundaries:
            for boundary in boundaries:
                pen = QPen(QColor("#aaaaaa"), 1.5)
                pen.setCosmetic(True)
                self._scene.addPath(self._path(boundary), pen)
        points = list(zip(lap["x"], lap["z"]))
        pen = QPen(QColor("#e8112d"), 2)
        pen.setCosmetic(True)
        self._scene.addPath(self._path(points), pen)
        self._marker = QGraphicsEllipseItem(-5, -5, 10, 10)
        self._marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self._marker.setBrush(QBrush(QColor("#e8112d")))
        self._marker.setPen(QPen(QColor("white"), 1))
        self._marker.setZValue(10)
        self._scene.addItem(self._marker)
        bounds = self._scene.itemsBoundingRect()
        margin = max(bounds.width(), bounds.height()) * 0.05
        self._scene.setSceneRect(bounds.adjusted(-margin, -margin, margin, margin))
        self._fit()

    def _fit(self):
        self.resetTransform()
        self.scale(1, -1)
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._marker is not None:
            self._fit()

    def set_position(self, x, z):
        self._marker.setPos(float(x), float(z))


class PrototypeWindow(QMainWindow):
    def __init__(self, path, laps):
        super().__init__()
        self.laps = laps
        self.setWindowTitle("Prototype curseur — PyQtGraph")
        self.resize(1200, 650)
        self.plot = pg.PlotWidget(background="w")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "Distance", units="m")
        self.plot.setLabel("left", "Vitesse", units="km/h")
        self.curve = self.plot.plot(pen=pg.mkPen("#e8112d", width=1.5))
        self.line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#555555"))
        self.point = pg.ScatterPlotItem(size=8, pen=pg.mkPen("w"), brush=pg.mkBrush("#e8112d"))
        self.plot.addItem(self.line, ignoreBounds=True)
        self.plot.addItem(self.point, ignoreBounds=True)
        self.map = TrackView()
        self.lap_selector = QComboBox()
        for index, lap in enumerate(laps, 1):
            duration = lap["time"][-1] - lap["time"][0]
            distance = lap["distance"][-1] - lap["distance"][0]
            self.lap_selector.addItem(
                f"Passage {index} — tour {lap['number']} — {duration:.2f} s — {distance:.0f} m")
        self.status = QLabel("Déplace la souris sur le graphique.")

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(QLabel(f"Fichier : {Path(path).name}"))
        layout.addWidget(self.lap_selector)
        views = QHBoxLayout()
        views.addWidget(self.plot, 2)
        views.addWidget(self.map, 1)
        layout.addLayout(views, 1)
        layout.addWidget(self.status)
        self.setCentralWidget(container)
        self.lap_selector.currentIndexChanged.connect(self._select_lap)
        self.proxy = pg.SignalProxy(
            self.plot.scene().sigMouseMoved, rateLimit=120, slot=self._mouse_moved)
        best = max(range(len(laps)), key=lambda i: laps[i]["distance"][-1] - laps[i]["distance"][0])
        self.lap_selector.setCurrentIndex(best)
        self._select_lap(best)

    def _select_lap(self, index):
        self.lap = self.laps[index]
        self.curve.setData(self.lap["distance"], self.lap["speed"])
        self.map.set_lap(self.lap)
        self.plot.enableAutoRange()
        self._set_cursor(self.lap["distance"][0])

    def _mouse_moved(self, event):
        scene_pos = event[0]
        view = self.plot.getPlotItem().getViewBox()
        if not view.sceneBoundingRect().contains(scene_pos):
            return
        self._set_cursor(view.mapSceneToView(scene_pos).x())

    def _set_cursor(self, distance):
        start = time.perf_counter()
        lap = self.lap
        xs = lap["distance"]
        distance = float(np.clip(distance, xs[0], xs[-1]))
        index = int(np.searchsorted(xs, distance, side="left"))
        if index == 0:
            left = right = 0
        else:
            left, right = index - 1, min(index, len(xs) - 1)
        weight = 0.0 if left == right else (distance - xs[left]) / (xs[right] - xs[left])

        def interpolate(values):
            return float(values[left] + weight * (values[right] - values[left]))

        speed = interpolate(lap["speed"])
        self.line.setPos(distance)
        self.point.setData([distance], [speed])
        self.map.set_position(interpolate(lap["x"]), interpolate(lap["z"]))
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.status.setText(
            f"{distance:.1f} m  |  {speed:.1f} km/h  |  "
            f"Calcul et mise à jour : {elapsed_ms:.2f} ms (hors affichage)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fichier", nargs="?", help="Export live F1 au format CSV")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    path = args.fichier
    if not path:
        path, _ = QFileDialog.getOpenFileName(
            None, "Choisir un export live F1", "", "CSV (*.csv)")
    if not path:
        return 0
    try:
        laps = load_laps(path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        QMessageBox.critical(None, "Lecture impossible", str(error))
        return 1
    window = PrototypeWindow(path, laps)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
