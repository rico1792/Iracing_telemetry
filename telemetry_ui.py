import sys
import re
import struct
import time
import math
import irsdk
import numpy as np
import pandas as pd
from pathlib import Path
import threading

from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QWidget,
                             QLabel, QHBoxLayout, QListWidget, QListWidgetItem,
                             QPushButton, QFileDialog, QRadioButton, QScrollArea, QFrame,
                             QSplitter, QCheckBox)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer
import matplotlib.pyplot as plt
from f1_source import F1TelemetryWorker, STEER_LOCK_DEG, UNKNOWN_TRACK_NAME
from track_map_data import get_track_boundaries
from track_map_widget import TrackMapPanel
from chart_panel import ChartPanel, DetachedChartWindow, interp_line_y


def _ibt_user_name(ibt_path):
    """Retourne le UserName du pilote qui conduisait (DriverCarIdx) dans l'en-tête YAML d'un .ibt."""
    try:
        with open(ibt_path, 'rb') as f:
            # En-tête iRacing : sessionInfoLen à l'octet 16, sessionInfoOffset à l'octet 20
            _, _, _, _, info_len, info_off = struct.unpack('<6i', f.read(24))
            f.seek(info_off)
            yaml_src = f.read(info_len).rstrip(b'\x00').decode('utf-8', errors='replace')
    except Exception:
        return ""
    idx_match = re.search(r'DriverCarIdx:\s*(\d+)', yaml_src)
    if not idx_match:
        return ""
    my_idx = int(idx_match.group(1))
    for chunk in re.split(r'\n\s*-\s*CarIdx:', yaml_src)[1:]:
        idx = re.match(r'\s*(\d+)', chunk)
        if idx and int(idx.group(1)) == my_idx:
            name = re.search(r'^\s*UserName:\s*(.+?)\s*$', chunk, re.M)
            return name.group(1).strip("'\"") if name else ""
    return ""


def _format_lap_time(seconds):
    """Formate un temps en secondes au format mm:ss.00."""
    minutes, centis = divmod(round(seconds * 100), 6000)
    secs, centis = divmod(centis, 100)
    return f"{minutes:02d}:{secs:02d}.{centis:02d}"


# Étendue minimale et marge minimale (en unités du canal) par graphique
CHANNEL_YLIM = {
    'speed': (20.0, 2.0),
    'throttle': (10.0, 2.0),
    'brake': (10.0, 2.0),
    'gear': (1.0, 0.5),
    'rpm': (1000.0, 200.0),
    'steer': (40.0, 5.0),
}


def _data_bounds(values):
    """Retourne (min, max) des valeurs finies, ou None s'il n'y en a pas."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.min()), float(arr.max())


def _merge_bounds(bounds, values):
    """Fusionne les bornes existantes avec celles de `values`."""
    new = _data_bounds(values)
    if new is None:
        return bounds
    if bounds is None:
        return new
    return min(bounds[0], new[0]), max(bounds[1], new[1])


def _padded_ylim(bounds, channel):
    """Applique une marge de 8 % (au minimum `min_pad`) de part et d'autre des bornes."""
    min_span, min_pad = CHANNEL_YLIM[channel]
    lo, hi = bounds
    pad = max(max(hi - lo, min_span) * 0.08, min_pad)
    return lo - pad, hi + pad


class ClickableLabel(QLabel):
    """QLabel émettant un signal clicked(index) au clic souris."""
    clicked = pyqtSignal(int)

    def __init__(self, index, text="", parent=None):
        super().__init__(text, parent)
        self._index = index
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, ev):
        self.clicked.emit(self._index)
        super().mousePressEvent(ev)


class TelemetryWorker(QThread):
    telemetry_signal = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.ir = irsdk.IRSDK()
        self.running = True
        self.last_lap = -1
        self.lap_start_time = 0.0
        self.in_outlap = True
        self._dumped_ir_keys = False

    def _safe_ir_read(self, name, default=0.0):
        try:
            val = self.ir[name]
            if val is None:
                return default
            return float(val)
        except Exception:
            return default

    def _derive_wheel_temp(self, wheel_prefix):
        """Compute average temperature for a wheel from possible fields.
        Known fields in CSV: RFtempCL, RFtempCM, RFtempCR, etc.
        """
        try:
            # try common full-name first
            name_map = {
                'LF': ['TireTempLeftFront'],
                'RF': ['TireTempRightFront'],
                'LR': ['TireTempLeftRear'],
                'RR': ['TireTempRightRear']
            }
            for n in name_map.get(wheel_prefix, []):
                v = self._safe_ir_read(n, None)
                if v is not None:
                    return float(v)

            # then try CL/CM/CR triplet
            parts = ['tempCL', 'tempCM', 'tempCR']
            vals = []
            for p in parts:
                key = f"{wheel_prefix}{p}"
                try:
                    v = self.ir[key]
                    if v is not None:
                        vals.append(float(v))
                except Exception:
                    pass
            if vals:
                return sum(vals) / len(vals)
        except Exception:
            pass
        return 0.0

    def _derive_wheel_wear(self, wheel_prefix):
        """Compute average wear for a wheel from wearL/wearM/wearR fields."""
        try:
            parts = ['wearL', 'wearM', 'wearR']
            vals = []
            for p in parts:
                key = f"{wheel_prefix}{p}"
                try:
                    v = self.ir[key]
                    if v is not None:
                        vals.append(float(v))
                except Exception:
                    pass
            if vals:
                # wear values in CSV look like percentage integers
                return sum(vals) / len(vals)
        except Exception:
            pass
        return 0.0

    def run(self):
        while self.running:
            if self.ir.startup():
                # Dump available keys/attributes once when connected (diagnostic)
                if not self._dumped_ir_keys:
                    try:
                        with open("ir_keys_dump.txt", "w", encoding="utf-8") as f:
                            f.write("--- dir(self.ir) ---\n")
                            for name in sorted(dir(self.ir)):
                                f.write(f"{name}\n")
                            f.write("\n--- readable variables (attempt) ---\n")
                            for name in sorted(dir(self.ir)):
                                try:
                                    val = self.ir[name]
                                    f.write(f"{name} : {repr(val)}\n")
                                except Exception:
                                    # ignore non-indexable attributes
                                    pass
                    except Exception:
                        pass
                    self._dumped_ir_keys = True
                self.ir.freeze_var_buffer_latest()

                current_lap = self.ir["Lap"]
                is_on_track = self.ir["IsOnTrack"]
                session_time = self.ir["SessionTime"]

                try:
                    is_in_pit = bool(self.ir["OnPitRoad"])
                except Exception:
                    is_in_pit = False

                is_in_garage = not is_on_track

                # Extraction directe avec inspection temporaire
                track_name = "Circuit"
                car_name = "Voiture"
                user_name = ""

                try:
                    # WeekendInfo et DriverInfo sont des clés racines du YAML iRacing,
                    # pas des enfants de SessionInfo
                    weekend_info = self.ir['WeekendInfo']
                    if isinstance(weekend_info, dict):
                        track_name = weekend_info.get('TrackDisplayName',
                                                      weekend_info.get('TrackName', 'Circuit'))

                    driver_info = self.ir['DriverInfo']
                    my_idx = 0
                    if isinstance(driver_info, dict):
                        my_idx = driver_info.get('DriverCarIdx', 0)
                        drivers = driver_info.get('Drivers', [])
                        for d in drivers:
                            if d.get('CarIdx') == my_idx:
                                car_name = d.get(
                                    'CarScreenNameShort', 'Voiture')
                                user_name = d.get('UserName', '') or ''
                                break
                except Exception as e:
                    print(f"⚠️ Erreur parsing dictionnaire : {e}")
                    track_name = "Circuit"
                    car_name = "Voiture"
                    my_idx = 0

                if is_on_track and current_lap > 0:
                    if is_in_pit:
                        self.in_outlap = True

                    if current_lap != self.last_lap:
                        self.lap_start_time = session_time
                        self.last_lap = current_lap

                        if not is_in_pit:
                            self.in_outlap = False

                    lap_time = session_time - self.lap_start_time
                    speed_kmh = self.ir["Speed"] * 3.6

                    throttle = self.ir["Throttle"] * 100.0
                    brake = self.ir["Brake"] * 100.0
                    gear = self.ir["Gear"]
                    _ld = self.ir["LapDist"]
                    lap_dist = float(_ld) if _ld is not None else 0.0

                    rpm = self._safe_ir_read("RPM", 0.0)
                    try:
                        steer = math.degrees(
                            float(self.ir["SteeringWheelAngle"] or 0.0))
                    except Exception:
                        steer = 0.0

                    # Lecture des coordonnées GPS classiques (Lat/Lon)
                    lat = self._safe_ir_read("Lat", 0.0)
                    lon = self._safe_ir_read("Lon", 0.0)

                    # (CarIdxPos* removed) — vitesses monde X/Y non utilisées

                    self.telemetry_signal.emit({
                        "lap_num": current_lap,
                        "lap_time": lap_time,
                        "session_time": session_time,
                        "speed": speed_kmh,
                        "throttle": throttle,
                        "brake": brake,
                        "gear": gear,
                        # Tentative de lecture des températures pneus (noms courants iRacing)
                        # Lecture sûre des températures pneus (SDK via index)
                        # lecture classique puis fallback sur champs par capot/clm/cr
                        "tire_temp_lf": self._derive_wheel_temp("LF"),
                        "tire_temp_rf": self._derive_wheel_temp("RF"),
                        "tire_temp_lr": self._derive_wheel_temp("LR"),
                        "tire_temp_rr": self._derive_wheel_temp("RR"),
                        # Lecture de l'usure des pneus (si disponible)
                        "tire_wear_lf": self._derive_wheel_wear("LF"),
                        "tire_wear_rf": self._derive_wheel_wear("RF"),
                        "tire_wear_lr": self._derive_wheel_wear("LR"),
                        "tire_wear_rr": self._derive_wheel_wear("RR"),
                        "lap_dist": lap_dist,
                        "rpm": rpm,
                        "steer": steer,
                        "lat": lat,
                        "lon": lon,
                        "in_outlap": self.in_outlap,
                        "is_in_pit": is_in_pit,
                        "is_in_garage": is_in_garage,
                        "track_name": track_name,
                        "car_name": car_name,
                        "user_name": user_name
                    })
                else:
                    self.last_lap = -1
                    self.in_outlap = True
                    self.telemetry_signal.emit({
                        "lap_num": 0, "lap_time": 0.0, "speed": 0.0, "throttle": 0.0, "brake": 0.0, "gear": 0,
                        "session_time": 0.0,
                        "lap_dist": 0.0, "in_outlap": True, "is_in_pit": is_in_pit, "is_in_garage": True,
                        "track_name": track_name, "car_name": car_name
                    })
            else:
                self.telemetry_signal.emit({
                    "lap_num": 0, "lap_time": 0.0, "session_time": 0.0, "speed": 0.0, "throttle": 0.0, "brake": 0.0, "gear": 0,
                    "lap_dist": 0.0, "in_outlap": True, "is_in_pit": False, "is_in_garage": True,
                    "track_name": "Circuit", "car_name": "Voiture"
                })

            time.sleep(1 / 30)

    def stop(self):
        self.running = False
        self.ir.shutdown()
        self.wait()


# ==============================================================================
# 2. L'INTERFACE GRAPHIQUE (UI)
# ==============================================================================
class MainWindow(QMainWindow):
    def _default_iracing_telemetry_dir(self):
        """Construit un chemin utilisateur universel vers Documents/iRacing/telemetry."""
        return Path.home() / "Documents" / "iRacing" / "telemetry"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("iRacing Télémétrie Pro - Multi-Inputs")
        self.resize(1000, 750)

        self.time_data = []
        self.speed_data = []
        self.throttle_data = []
        self.brake_data = []
        self.gear_data = []
        self.dist_data = []
        self.rpm_data = []
        self.steer_data = []
        self.lat_data = []
        self.lon_data = []

        # Intégration des vitesses -> positions (état pour intégration incrémentale)
        self._last_time_for_pos = None
        self._last_posx = 0.0
        self._last_posy = 0.0
        # Flag pour activer/désactiver l'utilisation des coordonnées monde
        # Désactivé par défaut
        self.use_world_coords = False
        self.x_axis_mode = "time"
        self.current_lap_buffer = []

        self.live_saved_laps = {}
        self._live_lap_display_numbers = {}
        self._live_track_modes = {}
        self._live_track_names = {}
        # Tous les échantillons live reçus (tous capteurs), conservés pour l'export
        self._live_samples = []
        self.imported_laps = {}
        self.imported_lap_display_map = {}
        # "iracing" = GPS; "f1" = coordonnées monde en mètres
        self._imported_track_mode = {}
        self._imported_track_names = {}
        self._auto_imported_ibts = set()
        self._imports_generation = 0
        self.saved_lap_lines = {}

        self.last_processed_lap = -1
        self.saved_view_active = False
        self.current_track = "Circuit"
        self.current_car = "Voiture"
        self._known_track_identity = None
        self._plot_dirty = False
        self._fills = {}            # remplissages sous les courbes live (clé : 'throttle'/'brake')
        self._saved_bounds = {}     # bornes (min, max) des tours sauvegardés affichés
        self._fill_data_len = 0    # longueur des données lors du dernier fill_between
        self._syncing_xlim = False  # évite la récursion de la synchro de l'axe X
        self.show_throttle = True
        self.show_brake = True
        self._panels = []           # ChartPanel dans l'ordre d'affichage
        self._panel_by_key = {}
        self._detached_windows = {}  # clé -> DetachedChartWindow
        # Fond complet recalculé au plus toutes les 0.5 s pendant le live (ticks/axes)
        self._full_redraw_interval_s = 0.5
        self._last_full_draw_s = 0.0
        # Mode performance : réduit le coût de rendu sans perdre les données brutes
        self.performance_mode = True
        self._tooltip_interval_ms = 45
        self._last_tooltip_update_ms = 0.0
        self._decimation_target = 1200
        # État du curseur vertical et du zoom secteur
        self._cursor_x = None
        self._cursor_active = False
        self._sector_bounds_x = None
        self._zoomed_sector = None
        # Mini‑carte supprimée — espace réservé conservé dans l'UI.
        # Map-related state removed.
        # Palette de couleurs cyclique pour les tours compar\u00e9s (style Garage 61)
        self._lap_palette = ["#e8112d", "#1565c0", "#2e7d32",
                             "#f9a825", "#6a1b9a", "#00838f", "#d84315"]

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        self.label_info = QLabel("Piste : --- | Voiture : ---")
        self.label_info.setStyleSheet(
            "font-size: 12px; color: #777; padding: 2px 4px;")
        layout.addWidget(self.label_info)

        # --- RUBAN DE DONNÉES (bandeau stylisé clair) ---
        ribbon = QFrame()
        ribbon.setObjectName("ribbon")
        ribbon.setStyleSheet(
            "#ribbon { background-color: #f5f5f7; border: 1px solid #dcdce0;"
            " border-radius: 8px; }")
        info_row = QHBoxLayout(ribbon)
        info_row.setContentsMargins(14, 10, 14, 10)
        info_row.setSpacing(0)

        self.label_speed = QLabel(
            "Vitesse : 0 km/h | Accel : 0% | Frein : 0% | Rapport : N")
        self.label_speed.setStyleSheet(
            "font-size: 17px; font-weight: bold; color: #1a1a1a; background: transparent;")
        info_row.addWidget(self.label_speed)

        info_row.addStretch()

        # Étiquettes températures pneus (LF, RF, LR, RR)
        self.tire_label_lf = QLabel("LF: --°C")
        self.tire_label_rf = QLabel("RF: --°C")
        self.tire_label_lr = QLabel("LR: --°C")
        self.tire_label_rr = QLabel("RR: --°C")
        for lbl in (self.tire_label_lf, self.tire_label_rf, self.tire_label_lr, self.tire_label_rr):
            lbl.setStyleSheet(
                "font-size:14px; font-weight:bold; color: #555;"
                " background:#ececef; border-radius:6px; padding:4px 10px; margin-left:8px;")
            info_row.addWidget(lbl)

        layout.addWidget(ribbon)

        # Liste des tours (hauteur limitée ; largeur ajustable via le séparateur)
        self.lap_list = QListWidget()
        self.lap_list.setMinimumWidth(180)
        self.lap_list.setMaximumHeight(220)
        self.lap_list.itemChanged.connect(self.on_lap_selection_changed)

        # --- PANNEAU DE CONTRÔLE COMPACT ---
        _btn_css = (
            "QPushButton { background:#ffffff; color:#222; border:1px solid #cfcfcf;"
            " border-radius:6px; padding:6px 12px; font-size:12px; }"
            " QPushButton:hover { background:#eef2ff; border-color:#9db4ff; }")
        self.btn_export = QPushButton("\U0001F4E4 Exporter tout")
        self.btn_export.setToolTip("Exporter toutes les données live reçues (CSV ou Excel)")
        self.btn_export.setStyleSheet(_btn_css)
        self.btn_export.clicked.connect(self.export_live_data)
        self.btn_import = QPushButton("\U0001F4E5 Importer")
        self.btn_import.setToolTip("Importer des tours (.ibt, .csv, .xlsx)")
        self.btn_import.setStyleSheet(_btn_css)
        self.btn_import.clicked.connect(self.import_laps_from_excel)
        self.btn_clear_imports = QPushButton("Vider les imports")
        self.btn_clear_imports.setToolTip(
            "Retirer les tours importés sans supprimer les fichiers d'origine")
        self.btn_clear_imports.setStyleSheet(
            _btn_css + " QPushButton:disabled { color:#aaa; }")
        self.btn_clear_imports.setEnabled(False)
        self.btn_clear_imports.clicked.connect(self.clear_imports)

        xaxis_label = QLabel("Axe X :")
        xaxis_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        self.radio_time = QRadioButton("Temps (s)")
        self.radio_dist = QRadioButton("Distance (m)")
        self.radio_time.setChecked(True)
        self.radio_time.toggled.connect(self.on_xaxis_changed)
        self.radio_dist.toggled.connect(self.on_xaxis_changed)

        # Une seule ligne horizontale compacte : boutons + séparateur + axe X
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        ctrl_row.addWidget(self.btn_import)
        ctrl_row.addWidget(self.btn_clear_imports)
        ctrl_row.addWidget(self.btn_export)
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color:#cfcfcf;")
        ctrl_row.addWidget(sep)
        ctrl_row.addWidget(xaxis_label)
        ctrl_row.addWidget(self.radio_time)
        ctrl_row.addWidget(self.radio_dist)
        ctrl_row.addStretch()

        # Panneau des temps par secteur (S1/S2/S3 + écarts)
        self.sector_label = QLabel(
            "Secteurs : sélectionne un ou plusieurs tours")
        self.sector_label.setTextFormat(Qt.TextFormat.RichText)
        self.sector_label.setStyleSheet(
            "font-size:12px; color:#333; background:#f5f5f7;"
            " border:1px solid #dcdce0; border-radius:6px; padding:6px 10px;")

        ctrl_col = QVBoxLayout()
        ctrl_col.addLayout(ctrl_row)
        ctrl_col.addWidget(self.sector_label)
        ctrl_col.addStretch()

        # Mini-carte : piste en gris, tours superposés en couleur
        self.track_map_panel = TrackMapPanel()
        self.track_map_panel.detach_toggled.connect(
            self._toggle_track_map_detached)
        self.track_map = self.track_map_panel.map
        self._track_map_identity = None

        right_panel = QWidget()
        right_layout = QHBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addLayout(ctrl_col)
        right_layout.addWidget(self.track_map_panel)
        self._track_map_layout = right_layout

        # Séparateur entre la liste des tours et le panneau de contrôle : glisser pour élargir
        ctrl_splitter = QSplitter(Qt.Orientation.Horizontal)
        ctrl_splitter.addWidget(self.lap_list)
        ctrl_splitter.addWidget(right_panel)
        ctrl_splitter.setStretchFactor(1, 1)
        ctrl_splitter.setSizes([280, 600])
        layout.addWidget(ctrl_splitter)

        # --- THÈME CLAIR (style Garage 61) ---
        plt.rcParams.update({
            'figure.facecolor':  '#ffffff',
            'axes.facecolor':    '#ffffff',
            'axes.edgecolor':    '#cfcfcf',
            'axes.linewidth':    1.0,
            'text.color':        '#333333',
            'axes.labelcolor':   '#333333',
            'xtick.color':       '#666666',
            'ytick.color':       '#666666',
            'xtick.labelsize':   9,
            'ytick.labelsize':   9,
            'grid.color':        '#e3e3e3',
            'grid.linestyle':    '--',
            'grid.linewidth':    0.7,
            'grid.alpha':        0.9,
            'font.size':         10,
            'axes.spines.top':   False,
            'axes.spines.right': False,
        })

        # Un graphique par panneau : figure indépendante, détachable dans sa propre fenêtre
        self._chart_order = ['speed', 'accel_brake', 'gear', 'rpm', 'steer']
        self._chart_titles = {
            'speed': "Vitesse",
            'accel_brake': "Accélérateur / Frein",
            'gear': "Rapport",
            'rpm': "RPM",
            'steer': "Volant",
        }
        self._chart_stretch = {'speed': 24, 'accel_brake': 26, 'gear': 10,
                               'rpm': 14, 'steer': 14}
        # Accélérateur en vert et frein en rouge pour distinguer les deux courbes superposées
        self.live_col = '#e8112d'
        self.throttle_col = '#2e7d32'
        self.brake_col = self.live_col

        canvas_container = QWidget()
        canvas_container.setStyleSheet("background-color: #ffffff;")
        self._charts_layout = QVBoxLayout(canvas_container)
        self._charts_layout.setContentsMargins(0, 0, 0, 0)
        self._charts_layout.setSpacing(4)
        for key in self._chart_order:
            panel = ChartPanel(key, self._chart_titles[key],
                               show_xlabel=(key == 'steer'))
            panel.detach_toggled.connect(self._toggle_chart_detached)
            panel.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
            panel.canvas.mpl_connect('axes_leave_event', self._on_mouse_leave)
            panel.canvas.mpl_connect(
                'resize_event', lambda e: self._on_canvas_resize())
            self._panel_by_key[key] = panel
            self._panels.append(panel)
            self._charts_layout.addWidget(panel, self._chart_stretch[key])

        self.ax_speed = self._panel_by_key['speed'].axes
        self.ax_ab = self._panel_by_key['accel_brake'].axes
        self.ax_gear = self._panel_by_key['gear'].axes
        self.ax_rpm = self._panel_by_key['rpm'].axes
        self.ax_steer = self._panel_by_key['steer'].axes
        self.all_axes = [self.ax_speed, self.ax_ab, self.ax_gear,
                         self.ax_rpm, self.ax_steer]
        self.ax_bottom = self.ax_steer

        self.chk_throttle = QCheckBox("Accélérateur")
        self.chk_throttle.setChecked(True)
        self.chk_throttle.setStyleSheet(
            f"color:{self.throttle_col}; font-weight:bold;")
        self.chk_throttle.toggled.connect(self._on_pedal_toggled)
        self.chk_brake = QCheckBox("Frein")
        self.chk_brake.setChecked(True)
        self.chk_brake.setStyleSheet(
            f"color:{self.brake_col}; font-weight:bold;")
        self.chk_brake.toggled.connect(self._on_pedal_toggled)
        ab_panel = self._panel_by_key['accel_brake']
        ab_panel.add_control(self.chk_throttle)
        ab_panel.add_control(self.chk_brake)

        # Conteneur scrollable verticalement
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(canvas_container)
        self.scroll_area.setStyleSheet(
            "background-color: #ffffff; border: none;")
        canvas_container.setMinimumHeight(1150)

        # stretch=1 : le scroll area prend tout l'espace vertical restant
        layout.addWidget(self.scroll_area, 1)

        # --- BARRE DE SECTEURS (bas, style Garage 61, cliquable) ---
        self.sector_bar_labels = []
        sector_bar = QHBoxLayout()
        sector_bar.setSpacing(3)
        for i, name in enumerate(("S1", "S2", "S3")):
            seg = ClickableLabel(i, name)
            seg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            seg.setToolTip("Cliquer pour zoomer sur ce secteur")
            seg.setStyleSheet(
                "font-size:13px; font-weight:bold; color:#555;"
                " background:#e6e6ea; padding:6px; border-radius:4px;")
            seg.clicked.connect(self._on_sector_click)
            self.sector_bar_labels.append(seg)
            sector_bar.addWidget(seg)
        layout.addLayout(sector_bar)

        # Couleurs définies avec les panneaux ci-dessus
        def _channel_label(ax, text):
            ax.text(1.012, 0.5, text, transform=ax.transAxes, rotation=270,
                    va='center', ha='left', fontsize=10, fontweight='bold',
                    color='#555555')

        # Graphique 1 : Vitesse
        self.ax_speed.set_ylim(0, 310)
        self.line_speed, = self.ax_speed.plot(
            [], [], color=self.live_col, lw=1.4, animated=True)
        _channel_label(self.ax_speed, "Vitesse (km/h)")

        # Graphique 2 : Accélérateur et frein superposés (cases à cocher)
        self.ax_ab.set_ylim(-3, 103)
        self.line_throttle, = self.ax_ab.plot(
            [], [], color=self.throttle_col, lw=1.4, animated=True,
            label="Accélérateur")
        self.line_brake, = self.ax_ab.plot(
            [], [], color=self.brake_col, lw=1.4, animated=True,
            label="Frein")
        _channel_label(self.ax_ab, "Accél. / Frein (%)")

        # Graphique 3 : Rapport
        self.ax_gear.set_ylim(-1.5, 8.5)
        self.ax_gear.set_yticks([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        self.ax_gear.set_yticklabels(
            ["R", "N", "1", "2", "3", "4", "5", "6", "7", "8"])
        self.line_gear, = self.ax_gear.plot(
            [], [], color=self.live_col, lw=1.4, drawstyle='steps-mid', animated=True)
        _channel_label(self.ax_gear, "Rapport")

        # Graphique 4 : RPM
        self.ax_rpm.set_ylim(0, 9000)
        self.line_rpm, = self.ax_rpm.plot(
            [], [], color=self.live_col, lw=1.4, animated=True)
        _channel_label(self.ax_rpm, "RPM")

        # Graphique 5 : Angle volant
        self.ax_steer.set_ylim(-200, 200)
        self.line_steer, = self.ax_steer.plot(
            [], [], color=self.live_col, lw=1.4, animated=True)
        _channel_label(self.ax_steer, "Volant (°)")
        # Courbes live : exclues du fond et redessinées par blit à chaque trame
        self._live_lines = [self.line_speed, self.line_throttle, self.line_brake,
                            self.line_gear, self.line_rpm, self.line_steer]

        self._update_ab_legend()
        self.ax_bottom.set_xlabel("Temps (s)")
        for ax in self.all_axes:
            ax.grid(True)
            ax.margins(x=0)
        self._apply_axes_tick_visibility()

        # Synchronisation de l'axe X entre tous les graphiques (zoom/pan partagés)
        for ax in self.all_axes:
            ax.callbacks.connect('xlim_changed', self._on_axes_xlim_changed)

        # --- CURSEUR VERTICAL DÉPLAÇABLE (style Garage 61) ---
        self.cursor_lines = {}
        self.cursor_texts = {}
        self.cursor_markers = {ax: {} for ax in self.all_axes}
        self.cursor_extra_texts = {ax: {} for ax in self.all_axes}
        for ax in self.all_axes:
            cl = ax.axvline(0, color='#222', lw=0.9,
                            alpha=0.0, zorder=4, animated=True)
            self.cursor_lines[ax] = cl
            txt = ax.text(
                0, 0.92, "", transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=9, fontweight='bold',
                color='#ffffff', zorder=6, animated=True,
                bbox=dict(boxstyle='round,pad=0.25', fc=self.live_col,
                          ec='none', alpha=0.92))
            txt.set_visible(False)
            self.cursor_texts[ax] = txt

        # Timer de rendu découplé : matplotlib ne redessine qu'à ~15 fps
        self._plot_timer = QTimer(self)
        self._plot_timer.setInterval(66)
        self._plot_timer.timeout.connect(self._flush_plot)
        self._plot_timer.start()

        # Tracé du circuit : base = dernier tour sauvegardé (points projetés)
        self._track_base_points = []
        # Source active : "iracing" ou "f1" (F1 prioritaire tant que ses paquets arrivent)
        self._active_source = None
        self._f1_last_seen = 0.0

        self.worker = TelemetryWorker()
        self.worker.telemetry_signal.connect(self._on_iracing_data)
        self.worker.start()

        self.f1_worker = F1TelemetryWorker()
        self.f1_worker.telemetry_signal.connect(self._on_f1_data)
        self.f1_worker.start()

        # Dossier de télémétrie iRacing (auto-import .ibt)
        self.session_telemetry_dir = self._default_iracing_telemetry_dir()
        self._last_imported_ibt = None
        # Stockage du timestamp du début de session (epoch) déterminé depuis le worker
        self.session_start_epoch = None
        self._session_track_name = None
        self._ibt_scanning = False

        # Timer périodique pour scanner le dossier telemetry et importer les .ibt
        self._ibt_scan_timer = QTimer(self)
        self._ibt_scan_timer.setInterval(5000)  # toutes les 5s
        self._ibt_scan_timer.timeout.connect(lambda: threading.Thread(
            target=self._auto_import_ibt_files, daemon=True).start())
        self._ibt_scan_timer.start()
        # Lancer un scan asynchrone initial après court délai
        QTimer.singleShot(1500, lambda: threading.Thread(
            target=self._auto_import_ibt_files, daemon=True).start())

    F1_ACTIVE_TIMEOUT_S = 2.0

    @staticmethod
    def _known_track_name(track_name):
        return (isinstance(track_name, str) and bool(track_name.strip())
                and track_name.casefold() not in ("circuit", UNKNOWN_TRACK_NAME.casefold()))

    def _on_f1_data(self, data):
        self._f1_last_seen = time.monotonic()
        if (not self._known_track_name(data.get("track_name"))
                and self._known_track_identity
                and self._known_track_identity[0] != "f1"):
            return
        self._set_active_source("f1")
        self.update_gui(data)

    def _on_iracing_data(self, data):
        if (not data.get("lap_num")
                and data.get("track_name") == "Circuit"
                and data.get("car_name") == "Voiture"
                and data.get("is_in_garage", False)):
            return
        # F1 reste prioritaire tant que ses paquets arrivent.
        if (self._active_source == "f1"
                and time.monotonic() - self._f1_last_seen < self.F1_ACTIVE_TIMEOUT_S):
            return
        if (not self._known_track_name(data.get("track_name"))
                and self._known_track_identity
                and self._known_track_identity[0] != "iracing"):
            return
        self._set_active_source("iracing")
        self.update_gui(data)

    def _set_active_source(self, source):
        if source == self._active_source:
            return
        print(f"Source de télémétrie : {source}")
        if self._active_source is not None:
            self.session_start_epoch = None
            self._session_track_name = None
            self._last_imported_ibt = None
            self._auto_imported_ibts.clear()
            self._imports_generation += 1
        self._active_source = source
        self._track_map_identity = None
        self.track_map.set_boundaries(None, None)
        # Pas de sauvegarde à la bascule : le tour partiel n'appartient pas à la nouvelle source
        self._reset_lap_buffers()
        self.last_processed_lap = -1
        self._track_base_points = []
        self.track_map.set_base([])
        self.track_map.set_markers(None, [])

    def _reset_lap_buffers(self):
        had_live_data = bool(self.current_lap_buffer or self.time_data) or any(
            len(line.get_xdata()) for line in self._live_lines)
        for buf in (self.time_data, self.speed_data, self.throttle_data,
                    self.brake_data, self.gear_data, self.dist_data,
                    self.rpm_data, self.steer_data, self.lat_data,
                    self.lon_data, self.current_lap_buffer):
            buf.clear()
        # reset integration state (velocity components removed)
        self._last_time_for_pos = None
        self._last_posx = 0.0
        self._last_posy = 0.0
        if had_live_data:
            for line in self._live_lines:
                line.set_data([], [])
                line.set_visible(False)
            self._fill_data_len = -1
            self.track_map.set_live([], None)
            self._update_cursor_markers_only()
            self._update_cursor_texts_only()
            self._update_track_cursor()
            self._plot_dirty = True

    def _reset_track_session(self):
        self._reset_lap_buffers()
        self.last_processed_lap = -1
        for collection in (self.live_saved_laps, self._live_lap_display_numbers,
                           self._live_track_modes,
                           self._live_track_names, self.imported_laps,
                           self.imported_lap_display_map, self._imported_track_mode,
                           self._imported_track_names):
            collection.clear()
        self._live_samples.clear()
        self.lap_list.clear()
        self.btn_clear_imports.setEnabled(False)
        self.saved_view_active = False
        self._track_base_points = []
        self._track_map_identity = None
        self.track_map.clear()
        self._cursor_x = None
        self._cursor_active = False
        self._sector_bounds_x = None
        self._zoomed_sector = None
        for line in self._live_lines:
            line.set_data([], [])
            line.set_visible(False)
        for line in self.cursor_lines.values():
            line.set_alpha(0.0)
        for text in self.cursor_texts.values():
            text.set_visible(False)
        for markers in self.cursor_markers.values():
            for marker in markers.values():
                marker.set_visible(False)
        for texts in self.cursor_extra_texts.values():
            for text in texts.values():
                text.set_visible(False)
        self._fill_data_len = -1
        self._set_shared_xlim(0, 10, invalidate=False)
        self.session_start_epoch = None
        self._session_track_name = None
        self._last_imported_ibt = None
        self._auto_imported_ibts.clear()
        self._imports_generation += 1

    def _project_track_point(self, lat, lon, source=None):
        # F1 : lat/lon transportent Z/X du monde (mètres) ; iRacing : degrés GPS
        if (source or self._active_source) == "f1":
            return (lon, lat)
        meters_per_degree = 111_320.0
        return (lon * math.cos(math.radians(lat)) * meters_per_degree,
                lat * meters_per_degree)

    def _track_points(self, buffer, source=None):
        source = source or self._active_source
        pts = []
        for row in buffer:
            lat, lon = row[8], row[9]
            if (not math.isfinite(lat) or not math.isfinite(lon)
                    or (lat == 0.0 and lon == 0.0)):
                continue
            pts.append(self._project_track_point(lat, lon, source))
        if pts and source != "f1":
            origin_x, origin_y = pts[0]
            pts = [(x - origin_x, y - origin_y) for x, y in pts]
        return pts

    def _update_track_map_boundaries(self, source=None, track_name=None):
        source = source if source is not None else (self._active_source or "")
        track_name = track_name if track_name is not None else (self.current_track or "")
        identity = (source.casefold(), track_name.casefold())
        if identity == self._track_map_identity:
            return False

        if self._track_map_identity is not None:
            self.track_map.reset_zoom()
        boundaries = get_track_boundaries(source, track_name)
        if boundaries is None:
            self.track_map.set_boundaries(None, None)
        else:
            self.track_map.set_boundaries(*boundaries)
        self._track_map_identity = identity
        return True

    def _track_markers(self, buffer, source=None):
        valid_rows = [
            row for row in buffer
            if len(row) >= 10 and math.isfinite(row[8]) and math.isfinite(row[9])
            and not (row[8] == 0.0 and row[9] == 0.0)
        ]
        points = self._track_points(valid_rows, source)
        if len(points) < 2:
            return None, []

        distances = []
        for index, row in enumerate(valid_rows):
            try:
                distance = float(row[5])
            except (TypeError, ValueError):
                distance = float(index)
            distances.append(distance if math.isfinite(distance) else float(index))
        distance_start = distances[0]
        distance_span = max(distances) - distance_start
        if distance_span <= 0:
            marker_indices = [len(points) // 6, len(points) // 2,
                              (len(points) * 5) // 6]
        else:
            marker_indices = [
                min(range(len(distances)),
                    key=lambda i: abs(distances[i] - (distance_start + distance_span * fraction)))
                for fraction in (1 / 6, 1 / 2, 5 / 6)
            ]
        sectors = [(points[index], f"S{sector}")
                   for sector, index in enumerate(marker_indices, start=1)]
        return points[0], sectors

    def _track_cursor_point(self, buffer, x, source):
        if not buffer:
            return None

        x_col = 5 if self.x_axis_mode == "distance" and len(buffer[0]) >= 6 else 0
        samples = []
        for row in buffer:
            if len(row) < 10:
                continue
            sample_x, lat, lon = row[x_col], row[8], row[9]
            if (not math.isfinite(sample_x) or not math.isfinite(lat)
                    or not math.isfinite(lon) or (lat == 0.0 and lon == 0.0)):
                continue
            samples.append((float(sample_x), float(lat), float(lon)))

        if len(samples) < 2:
            return None
        xs = np.asarray([sample[0] for sample in samples], dtype=float)
        if x < xs[0] or x > xs[-1]:
            return None

        lat = float(np.interp(x, xs, [sample[1] for sample in samples]))
        lon = float(np.interp(x, xs, [sample[2] for sample in samples]))
        point = self._project_track_point(lat, lon, source)
        if source == "f1":
            return point
        origin = self._project_track_point(samples[0][1], samples[0][2], source)
        return (point[0] - origin[0], point[1] - origin[1])

    def _set_track_base(self, buffer):
        self._track_base_points = self._track_points(buffer)
        self.track_map.set_base(self._track_base_points)
        start, sectors = self._track_markers(buffer)
        self.track_map.set_markers(start, sectors)

    def _map_matches_live(self):
        if self._track_map_identity is None:
            return True
        source, track = self._track_map_identity
        return (source == (self._active_source or "").casefold()
                and (not self._known_track_name(self.current_track)
                     or track == self.current_track.casefold()))

    def _refresh_track_map(self):
        if not self._map_matches_live():
            live = []
        else:
            live = self._track_points(self.current_lap_buffer)
        current = live[-1] if live else None
        self.track_map.set_live(live, current)

    def update_gui(self, data):
        track_name = data.get("track_name")
        if self._known_track_name(track_name):
            identity = (self._active_source, track_name.casefold())
            if (self._known_track_identity is not None
                    and identity[1] != self._known_track_identity[1]):
                self._reset_track_session()
            elif self._known_track_identity is None:
                for lap_id, name in self._live_track_names.items():
                    if (self._live_track_modes.get(lap_id) == self._active_source
                            and not self._known_track_name(name)):
                        self._live_track_names[lap_id] = track_name
                for sample in self._live_samples:
                    if (sample["source"] == self._active_source
                            and not self._known_track_name(sample.get("track_name"))):
                        sample["track_name"] = track_name
                self._track_map_identity = None
            self._known_track_identity = identity
        elif (self._known_track_identity is not None
              and self._known_track_identity[0] == self._active_source):
            data = dict(data, track_name=self.current_track)

        self._record_live_sample(data)
        lap_time = data["lap_time"]
        speed = data["speed"]
        throttle = data["throttle"]
        brake = data["brake"]
        gear = data["gear"]
        lap_num = data["lap_num"]
        in_outlap = data["in_outlap"]
        is_in_pit = data["is_in_pit"]
        is_in_garage = data["is_in_garage"]
        # Récupération températures et usures pneus (si présentes dans le signal)
        t_lf = data.get("tire_temp_lf", None)
        t_rf = data.get("tire_temp_rf", None)
        t_lr = data.get("tire_temp_lr", None)
        t_rr = data.get("tire_temp_rr", None)
        w_lf = data.get("tire_wear_lf", None)
        w_rf = data.get("tire_wear_rf", None)
        w_lr = data.get("tire_wear_lr", None)
        w_rr = data.get("tire_wear_rr", None)

        lap_dist = data.get("lap_dist", 0.0)
        rpm = data.get("rpm", 0.0)
        steer = data.get("steer", 0.0)
        lat = data.get("lat", 0.0)
        lon = data.get("lon", 0.0)
        self.current_track = data["track_name"]
        if self.saved_view_active or self.imported_laps:
            if self._track_map_identity is None:
                self.redraw_saved_laps()
        elif self._update_track_map_boundaries():
            self.redraw_saved_laps()
        self.current_car = data["car_name"]
        self.current_user = data.get("user_name", "")
        self.label_info.setText(
            f"Piste : {self.current_track} | Voiture : {self.current_car}")

        # Calculer l'epoch du début de session à partir du champ session_time
        session_time = data.get('session_time', None)
        if session_time is not None and session_time > 0:
            # si on n'a pas encore enregistré le début de session, le calculer
            if self.session_start_epoch is None or self._session_track_name != self.current_track:
                try:
                    self.session_start_epoch = time.time() - float(session_time)
                    self._session_track_name = self.current_track
                    print(
                        f"Session start epoch fixé: {self.session_start_epoch} pour {self._session_track_name}")
                except Exception:
                    pass

        gear_str = "R" if gear == -1 else ("N" if gear == 0 else str(gear))

        # --- DÉTECTION DU CHANGEMENT OU DE L'ANNULATION DU TOUR ---
        if self.last_processed_lap < 0:
            self.last_processed_lap = lap_num
        if lap_time == 0.0 or (len(self.time_data) > 0 and lap_time < self.time_data[-1]) or is_in_garage or is_in_pit:

            if (self.current_lap_buffer and self.last_processed_lap > 0
                    and lap_num > self.last_processed_lap
                    and not in_outlap and not is_in_garage and not is_in_pit):
                if self.current_lap_buffer[-1][0] > 10.0:
                    lap_id = self.last_processed_lap
                    if lap_id in self.live_saved_laps:
                        suffix = len(self.live_saved_laps)
                        lap_id = f"{self._active_source}-{self.last_processed_lap}-{suffix}"
                        while lap_id in self.live_saved_laps:
                            suffix += 1
                            lap_id = f"{self._active_source}-{self.last_processed_lap}-{suffix}"
                    self.live_saved_laps[lap_id] = list(self.current_lap_buffer)
                    self._live_lap_display_numbers[lap_id] = self.last_processed_lap
                    self._live_track_modes[lap_id] = (
                        self._active_source or "iracing")
                    self._live_track_names[lap_id] = self.current_track
                    self._set_track_base(self.current_lap_buffer)
                    print(
                        f"🏁 Tour {self.last_processed_lap} COMPLET sauvegardé ! ({self.current_lap_buffer[-1][0]:.2f}s)")
                    self.add_lap_to_list_widget(
                        lap_id, self.current_lap_buffer[-1][0], origin="Session",
                        display_num=self.last_processed_lap,
                        user_name=self.current_user)
                    self.redraw_saved_laps()
            else:
                if (is_in_garage or is_in_pit) and self.current_lap_buffer:
                    print(
                        f"⚠️ Tour {self.last_processed_lap} INCOMPLET (Retour Stands/Garage). Sauvegarde annulée.")

            self._reset_lap_buffers()
            self.last_processed_lap = lap_num
        # Déterminer un libellé d'état pour l'affichage
        if in_outlap:
            status_text = "Outlap"
        elif is_in_garage:
            status_text = "Garage"
        elif is_in_pit:
            status_text = "Pit"
        else:
            status_text = "Sur piste"

        self.label_speed.setText(
            f"Lap {lap_num} [{status_text}] | Temps : {lap_time:.2f}s | Vitesse : {speed:.1f} km/h | Gaz : {throttle:.0f}% | Frein : {brake:.0f}% | Vitesse : {gear_str}")

        # Mise à jour des températures pneus (si disponibles)
        def color_for_temp(t):
            if t is None:
                return "#666"
            try:
                t = float(t)
            except Exception:
                return "#666"
            if t < 70:
                return "#2e7d32"  # vert
            if t < 90:
                return "#f9a825"  # jaune
            return "#c62828"  # rouge

        def color_for_wear(w):
            if w is None:
                return "#666"
            try:
                w = float(w)
            except Exception:
                return "#666"
            # w is fraction: 1.0 == 100% remaining. Higher is better.
            pct = w * 100.0
            if pct >= 90:
                return "#2e7d32"
            if pct >= 70:
                return "#f9a825"
            return "#c62828"

        def badge_css(color):
            return (f"font-size:14px; font-weight:bold; color: {color};"
                    " background:#ececef; border-radius:6px; padding:4px 10px; margin-left:8px;")

        if t_lf is not None or w_lf is not None:
            txt = f"LF: {t_lf:.0f}°C / W:{((w_lf or 0.0) * 100):.0f}%"
            self.tire_label_lf.setText(txt)
            self.tire_label_lf.setStyleSheet(badge_css(color_for_wear(w_lf)))

        if t_rf is not None or w_rf is not None:
            txt = f"RF: {t_rf:.0f}°C / W:{((w_rf or 0.0) * 100):.0f}%"
            self.tire_label_rf.setText(txt)
            self.tire_label_rf.setStyleSheet(badge_css(color_for_wear(w_rf)))

        if t_lr is not None or w_lr is not None:
            txt = f"LR: {t_lr:.0f}°C / W:{((w_lr or 0.0) * 100):.0f}%"
            self.tire_label_lr.setText(txt)
            self.tire_label_lr.setStyleSheet(badge_css(color_for_wear(w_lr)))

        if t_rr is not None or w_rr is not None:
            txt = f"RR: {t_rr:.0f}°C / W:{((w_rr or 0.0) * 100):.0f}%"
            self.tire_label_rr.setText(txt)
            self.tire_label_rr.setStyleSheet(badge_css(color_for_wear(w_rr)))
        # --- ACCUMULATION & TRACÉ DU TOUR EN DIRECT ---
        if lap_time > 0 and not in_outlap and not is_in_pit and not is_in_garage:
            self.time_data.append(lap_time)
            self.speed_data.append(speed)
            self.throttle_data.append(throttle)
            self.brake_data.append(brake)
            self.gear_data.append(gear)
            self.dist_data.append(lap_dist)
            self.rpm_data.append(rpm)
            self.steer_data.append(steer)
            self.lat_data.append(lat)
            self.lon_data.append(lon)
            # Velocities X/Y removed — do not compute incremental positions from them.
            if self._last_time_for_pos is None:
                cur_posx = 0.0
                cur_posy = 0.0
            else:
                cur_posx = self._last_posx
                cur_posy = self._last_posy
            self._last_posx = float(cur_posx)
            self._last_posy = float(cur_posy)
            self._last_time_for_pos = lap_time

            # Ne pas inclure posx/posy dans le buffer (mini-carte désactivée)
            self.current_lap_buffer.append(
                (lap_time, speed, throttle, brake, gear, lap_dist, rpm, steer, lat, lon))

            x_data = self.get_x_data()
            x_plot, speed_plot = self._decimate_xy_for_render(
                x_data, self.speed_data)
            _, throttle_plot = self._decimate_xy_for_render(
                x_data, self.throttle_data)
            _, brake_plot = self._decimate_xy_for_render(
                x_data, self.brake_data)
            _, gear_plot = self._decimate_xy_for_render(
                x_data, self._gear_series_for_plot(self.gear_data))
            _, rpm_plot = self._decimate_xy_for_render(x_data, self.rpm_data)
            _, steer_plot = self._decimate_xy_for_render(
                x_data, self.steer_data)

            self.line_speed.set_visible(True)
            self.line_speed.set_data(x_plot, speed_plot)

            self.line_throttle.set_visible(self.show_throttle)
            self.line_throttle.set_data(x_plot, throttle_plot)

            self.line_brake.set_visible(self.show_brake)
            self.line_brake.set_data(x_plot, brake_plot)

            self.line_gear.set_visible(True)
            self.line_gear.set_data(x_plot, gear_plot)

            self.line_rpm.set_visible(True)
            self.line_rpm.set_data(x_plot, rpm_plot)

            self.line_steer.set_visible(True)
            self.line_steer.set_data(x_plot, steer_plot)

            # Mini‑carte désactivée — aucune mise à jour graphique ici.
        else:
            if in_outlap or is_in_pit or is_in_garage:
                self.line_speed.set_visible(False)
                self.line_throttle.set_visible(False)
                self.line_brake.set_visible(False)
                self.line_gear.set_visible(False)
                self.line_rpm.set_visible(False)
                self.line_steer.set_visible(False)

        if not self.saved_view_active and self.time_data:
            live_x = self.get_x_data()
            if self._zoomed_sector is None:
                self._set_shared_xlim(0, max(10, live_x[-1] + 1), invalidate=False)
            self._sector_bounds_x = self._compute_sector_bounds_live()

        self._plot_dirty = True

    def _apply_data_ylims(self):
        """Cale l'échelle Y de chaque graphique sur les min/max réels (tours live + sauvegardés)."""
        bounds = dict(self._saved_bounds)
        if self.time_data:
            live = {
                'speed': self.speed_data, 'throttle': self.throttle_data,
                'brake': self.brake_data, 'gear': self.gear_data,
                'rpm': self.rpm_data, 'steer': self.steer_data,
            }
            for key, values in live.items():
                bounds[key] = _merge_bounds(bounds.get(key), values)

        # Le graphique accélérateur/frein couvre les pédales visibles uniquement
        pedal_keys = [k for k, shown in (('throttle', self.show_throttle),
                                         ('brake', self.show_brake)) if shown]
        pedal_bounds = [bounds[k] for k in pedal_keys if bounds.get(k) is not None]
        ab_bounds = None
        if pedal_bounds:
            ab_bounds = (min(b[0] for b in pedal_bounds),
                         max(b[1] for b in pedal_bounds))

        specs = [('speed', self.ax_speed, bounds.get('speed')),
                 ('throttle', self.ax_ab, ab_bounds),
                 ('gear', self.ax_gear, bounds.get('gear')),
                 ('rpm', self.ax_rpm, bounds.get('rpm')),
                 ('steer', self.ax_steer, bounds.get('steer'))]
        for key, ax, b in specs:
            if b is None:
                continue
            new_lo, new_hi = _padded_ylim(b, key)
            old_lo, old_hi = ax.get_ylim()
            if (abs(new_lo - old_lo) > 1e-6 * max(1.0, abs(old_lo))
                    or abs(new_hi - old_hi) > 1e-6 * max(1.0, abs(old_hi))):
                ax.set_ylim(new_lo, new_hi)
                # Le fond blitté contient les anciennes graduations : le recapturer
                self._invalidate_backgrounds()

    def _invalidate_backgrounds(self):
        """Force la recapture du fond de chaque graphique au prochain redessin complet."""
        for panel in self._panels:
            panel.blit_bg = None
        self._plot_dirty = True

    def _rebuild_fills(self):
        """Recrée les remplissages sous les courbes live (accélérateur/frein)."""
        for coll in self._fills.values():
            try:
                coll.remove()
            except Exception:
                pass
        self._fills = {}
        if not self.time_data or not self.line_speed.get_visible():
            return
        x_data = self.get_x_data()
        if self.show_throttle:
            self._fills['throttle'] = self.ax_ab.fill_between(
                x_data, 0, self.throttle_data,
                alpha=0.15, color=self.throttle_col, linewidth=0, animated=True)
        if self.show_brake:
            self._fills['brake'] = self.ax_ab.fill_between(
                x_data, 0, self.brake_data,
                alpha=0.15, color=self.brake_col, linewidth=0, animated=True)

    def _flush_plot(self):
        """Appelé par le QTimer : redessine le canvas seulement si nécessaire."""
        if not self._plot_dirty:
            return

        self._refresh_track_map()
        self._apply_data_ylims()

        # Recréer les remplissages seulement si les données ont changé de taille
        cur_len = len(self.time_data)
        if cur_len != self._fill_data_len:
            self._rebuild_fills()
            self._fill_data_len = cur_len

        # Fond complet seulement si la structure a changé ou après l'intervalle
        # de rafraîchissement ; sinon la trame est redessinée par blit.
        now = time.perf_counter()
        if (any(p.blit_bg is None for p in self._panels)
                or now - self._last_full_draw_s >= self._full_redraw_interval_s):
            # Matplotlib peut perdre l'état d'affichage des ticks lors de certains redraws.
            self._apply_axes_tick_visibility()
            # Les artistes animated=True (courbes live, remplissages) sont exclus du fond
            for panel in self._panels:
                panel.canvas.draw()
                panel.blit_bg = panel.canvas.copy_from_bbox(panel.figure.bbox)
            self._last_full_draw_s = now
        self._plot_dirty = False

        self._blit_frame()

    def _apply_axes_tick_visibility(self):
        """Force l'affichage des graduations X et Y sur chaque graphique."""
        for ax in self.all_axes:
            ax.yaxis.set_ticks_position('left')
            ax.yaxis.set_label_position('left')
            ax.tick_params(axis='y', which='both',
                           left=True, right=False,
                           labelleft=True, labelright=False,
                           colors='#666666')
            ax.tick_params(axis='x', which='both',
                           bottom=True, top=False,
                           labelbottom=True,
                           colors='#666666')
            ax.spines['left'].set_visible(True)
            for lbl in ax.get_yticklabels():
                lbl.set_visible(True)
            for lbl in ax.get_xticklabels():
                lbl.set_visible(True)

    def _decimate_xy_for_render(self, x, y):
        """Décime les séries pour le rendu afin de limiter la charge matplotlib."""
        if not x or not y:
            return x, y
        n = min(len(x), len(y))
        if n <= 2 or not self.performance_mode:
            return x[:n], y[:n]

        # Cible dynamique basée sur la largeur réelle du graphe.
        width_px = int(
            self.ax_bottom.bbox.width) if self.ax_bottom is not None else 0
        target = max(400, min(3000, width_px * 2 if width_px >
                     0 else self._decimation_target))
        if n <= target:
            return x[:n], y[:n]

        step = max(1, int(math.ceil(n / target)))
        idx = list(range(0, n, step))
        if idx[-1] != (n - 1):
            idx.append(n - 1)
        return [x[i] for i in idx], [y[i] for i in idx]

    def _blit_frame(self):
        """Redessine la trame sur le fond mis en cache de chaque graphique."""
        fills = [c for c in self._fills.values() if c.get_visible()]
        for panel in self._panels:
            if panel.blit_bg is None:
                continue
            ax = panel.axes
            canvas = panel.canvas
            canvas.restore_region(panel.blit_bg)
            for ln in self._live_lines:
                if ln.axes is ax and ln.get_visible():
                    ax.draw_artist(ln)
            for coll in fills:
                if coll.axes is ax:
                    ax.draw_artist(coll)
            legend = ax.get_legend()
            if legend is not None and legend.get_visible() and legend.get_animated():
                ax.draw_artist(legend)
            ax.draw_artist(self.cursor_lines[ax])
            for marker in self.cursor_markers.get(ax, {}).values():
                if marker.get_visible():
                    ax.draw_artist(marker)
            for extra in self.cursor_extra_texts.get(ax, {}).values():
                if extra.get_visible():
                    ax.draw_artist(extra)
            bubble = self.cursor_texts[ax]
            if bubble.get_visible():
                ax.draw_artist(bubble)
            canvas.blit(panel.figure.bbox)

    def _on_canvas_resize(self):
        """Invalide les fonds blit lors d'un redimensionnement de la fenêtre."""
        self._invalidate_backgrounds()

    def _on_pedal_toggled(self, _checked):
        self.show_throttle = self.chk_throttle.isChecked()
        self.show_brake = self.chk_brake.isChecked()
        self._apply_pedal_visibility()

    def _apply_pedal_visibility(self):
        """Affiche/masque accélérateur et frein sur le graphique fusionné (live et tours sauvegardés)."""
        self.line_throttle.set_visible(self.show_throttle)
        self.line_brake.set_visible(self.show_brake)
        for lines in self.saved_lap_lines.values():
            lines[1].set_visible(self.show_throttle)
            lines[2].set_visible(self.show_brake)
        self._update_ab_legend()
        self._fill_data_len = -1  # force la reconstruction des remplissages
        self._apply_data_ylims()
        self._invalidate_backgrounds()

    def _update_ab_legend(self):
        handles = [ln for ln, shown in ((self.line_throttle, self.show_throttle),
                                        (self.line_brake, self.show_brake)) if shown]
        if not handles:
            legend = self.ax_ab.get_legend()
            if legend is not None:
                legend.remove()
            return
        legend = self.ax_ab.legend(handles=handles, loc='upper right',
                                   fontsize=8, frameon=False)
        legend.set_animated(True)

    def _on_axes_xlim_changed(self, ax):
        """Propage le zoom/pan de l'axe X à tous les graphiques."""
        if self._syncing_xlim:
            return
        lo, hi = ax.get_xlim()
        self._set_shared_xlim(lo, hi)

    def _set_shared_xlim(self, lo, hi, invalidate=True):
        self._syncing_xlim = True
        try:
            for ax in self.all_axes:
                ax.set_xlim(lo, hi)
        finally:
            self._syncing_xlim = False
        if invalidate:
            self._invalidate_backgrounds()

    def _toggle_chart_detached(self, key):
        """Détache un graphique dans sa propre fenêtre, ou le réintègre s'il l'est déjà."""
        if key in self._detached_windows:
            self._detached_windows[key].close()
            return
        panel = self._panel_by_key[key]
        self._charts_layout.removeWidget(panel)
        window = DetachedChartWindow(panel)
        window.closed.connect(self._reattach_chart)
        self._detached_windows[key] = window
        panel.set_detached(True)

    def _toggle_track_map_detached(self, key):
        if key in self._detached_windows:
            self._detached_windows[key].close()
            return
        panel = self.track_map_panel
        self._track_map_layout.removeWidget(panel)
        window = DetachedChartWindow(panel)
        window.closed.connect(self._reattach_track_map)
        self._detached_windows[key] = window
        panel.set_detached(True)

    def _reattach_track_map(self, key):
        window = self._detached_windows.pop(key, None)
        self._track_map_layout.addWidget(self.track_map_panel)
        self.track_map_panel.show()
        self.track_map_panel.set_detached(False)
        if window is not None:
            window.deleteLater()

    def _reattach_chart(self, key):
        window = self._detached_windows.pop(key, None)
        panel = self._panel_by_key[key]
        # Position d'insertion : nombre de graphiques attachés qui précèdent celui-ci
        idx = 0
        for k in self._chart_order:
            if k == key:
                break
            if k not in self._detached_windows:
                idx += 1
        self._charts_layout.insertWidget(idx, panel, self._chart_stretch[key])
        panel.show()
        panel.set_detached(False)
        self._invalidate_backgrounds()
        if window is not None:
            window.deleteLater()

    def add_lap_to_list_widget(self, lap_num, total_time, origin="Session", labels=None, display_num=None, user_name=""):
        for i in range(self.lap_list.count()):
            it = self.lap_list.item(i)
            if it.data(256) == lap_num and it.data(257) == origin:
                return

        tag = "Live" if origin == "Session" else "Import"
        label_num = display_num if display_num is not None else lap_num
        user_part = f"{user_name} " if user_name else ""

        tag_parts = []
        if labels:
            if 'fastest' in labels:
                tag_parts.append('⭐ Rapide')
            if 'pit_out' in labels:
                tag_parts.append('🔄 Pit out')
            if 'off_track' in labels:
                tag_parts.append('⚠️ Hors piste')
            if 'incomplete' in labels:
                tag_parts.append('✂️ Incomplet')
        label_str = ("  " + " | ".join(tag_parts)) if tag_parts else ""

        item = QListWidgetItem(
            f"[{tag}] {user_part}Tour {label_num} {_format_lap_time(total_time)}{label_str}")
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked)
        item.setData(256, lap_num)
        item.setData(257, origin)
        self.lap_list.addItem(item)

    def on_lap_selection_changed(self, item):
        self.redraw_saved_laps()

    def clear_imports(self):
        self._imports_generation += 1
        for i in reversed(range(self.lap_list.count())):
            if self.lap_list.item(i).data(257) != "Session":
                self.lap_list.takeItem(i)
        self.imported_laps.clear()
        self.imported_lap_display_map.clear()
        self._imported_track_mode.clear()
        self._imported_track_names.clear()
        self.btn_clear_imports.setEnabled(False)
        self.label_info.setText(
            f"Piste : {self.current_track} | Voiture : {self.current_car}")
        self.redraw_saved_laps()
        self._update_cursor_markers_only()
        self._update_cursor_texts_only()

    def redraw_saved_laps(self):
        """Redessine proprement l'ensemble des overlays sur tous les graphiques concernés."""
        # Nettoyage des anciennes courbes d'overlay
        for sub_dict in list(self.saved_lap_lines.values()):
            for ln in sub_dict:
                try:
                    ln.remove()
                except Exception:
                    pass
        self.saved_lap_lines.clear()

        # Reset du zoom secteur
        self._zoomed_sector = None

        laps_to_show = []
        for i in range(self.lap_list.count()):
            it = self.lap_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                laps_to_show.append(
                    {"id": it.data(256), "origin": it.data(257)})

        self.saved_view_active = len(laps_to_show) > 0
        map_source = self._active_source or ""
        map_track = self.current_track or ""
        map_candidates = laps_to_show
        if not map_candidates and self.imported_laps:
            map_candidates = [
                {"id": self.lap_list.item(i).data(256),
                 "origin": self.lap_list.item(i).data(257)}
                for i in reversed(range(self.lap_list.count()))
                if self.lap_list.item(i).data(257) != "Session"
                and (not self._known_track_name(map_track)
                     or self._known_track_name(self._imported_track_names.get(
                         self.lap_list.item(i).data(256))))
            ]
        if not map_candidates and not self._known_track_name(map_track):
            map_candidates = [
                {"id": self.lap_list.item(i).data(256),
                 "origin": self.lap_list.item(i).data(257)}
                for i in range(self.lap_list.count())
            ]
        fallback = None
        for lap in map_candidates:
            lap_id = lap["id"]
            origin = lap["origin"]
            pts = (self.live_saved_laps.get(lap_id, [])
                   if origin == "Session"
                   else self.imported_laps.get(lap_id, []))
            if not pts:
                continue
            lap_source = (self._live_track_modes.get(lap_id, "iracing")
                          if origin == "Session"
                          else self._imported_track_mode.get(lap_id, "iracing"))
            lap_track = (self._live_track_names.get(lap_id)
                         if origin == "Session"
                         else self._imported_track_names.get(lap_id))
            if fallback is None:
                fallback = (lap_source, lap_track)
            if laps_to_show or self._known_track_name(lap_track):
                fallback = (lap_source, lap_track)
                break
        if fallback is not None:
            map_source, lap_track = fallback
            if self._known_track_name(lap_track):
                map_track = lap_track
                if not self._known_track_name(self.current_track):
                    self.label_info.setText(
                        f"Piste : {map_track} | Voiture : {self.current_car}")
        self._update_track_map_boundaries(map_source, map_track)

        max_x = 0
        saved_bounds = {}
        sector_rows = []  # (label, color, (s1, s2, s3))
        for idx, lap in enumerate(laps_to_show):
            k = lap["id"]
            origin = lap["origin"]
            color = self._lap_palette[idx % len(self._lap_palette)]

            pts = self.live_saved_laps.get(
                k, []) if origin == "Session" else self.imported_laps.get(k, [])

            if pts:
                has_extended_telemetry = len(pts[0]) > 2
                has_dist = len(pts[0]) >= 6
                has_rpm = len(pts[0]) >= 7
                has_steer = len(pts[0]) >= 8

                if self.x_axis_mode == "distance" and has_dist:
                    xs = [p[5] for p in pts]
                else:
                    xs = [p[0] for p in pts]
                ys_speed = [p[1] for p in pts]
                ys_throt = [p[2] for p in pts] if has_extended_telemetry else [
                    0] * len(pts)
                ys_brake = [p[3] for p in pts] if has_extended_telemetry else [
                    0] * len(pts)
                ys_gear = [p[4] for p in pts] if has_extended_telemetry else [
                    0] * len(pts)
                ys_gear = self._gear_series_for_plot(ys_gear)
                ys_rpm = [p[6] for p in pts] if has_rpm else [0] * len(pts)
                ys_steer = [p[7] for p in pts] if has_steer else [0] * len(pts)

                max_x = max(max_x, max(xs))

                saved_bounds['speed'] = _merge_bounds(
                    saved_bounds.get('speed'), ys_speed)
                if has_extended_telemetry:
                    saved_bounds['throttle'] = _merge_bounds(
                        saved_bounds.get('throttle'), ys_throt)
                    saved_bounds['brake'] = _merge_bounds(
                        saved_bounds.get('brake'), ys_brake)
                    saved_bounds['gear'] = _merge_bounds(
                        saved_bounds.get('gear'), ys_gear)
                if has_rpm:
                    saved_bounds['rpm'] = _merge_bounds(
                        saved_bounds.get('rpm'), ys_rpm)
                if has_steer:
                    saved_bounds['steer'] = _merge_bounds(
                        saved_bounds.get('steer'), ys_steer)

                if origin == "Session":
                    label_name = f"T{self._live_lap_display_numbers.get(k, k)}"
                else:
                    disp = self.imported_lap_display_map.get(k, k)
                    label_name = f"I-T{disp}"

                ln_sp, = self.ax_speed.plot(
                    xs, ys_speed, lw=1.4, alpha=0.9, color=color, label=label_name)
                ln_th, = self.ax_ab.plot(
                    xs, ys_throt, lw=1.3, alpha=0.9, color=color,
                    label=f"{label_name} accél.")
                ln_bk, = self.ax_ab.plot(
                    xs, ys_brake, lw=1.3, alpha=0.9, color=color,
                    linestyle='--', label=f"{label_name} frein")
                ln_gr, = self.ax_gear.plot(
                    xs, ys_gear, lw=1.3, alpha=0.9, color=color, drawstyle='steps-mid')
                ln_rp, = self.ax_rpm.plot(
                    xs, ys_rpm, lw=1.3, alpha=0.9, color=color)
                ln_st, = self.ax_steer.plot(
                    xs, ys_steer, lw=1.3, alpha=0.9, color=color)

                self.saved_lap_lines[f"{origin}_{k}"] = [
                    ln_sp, ln_th, ln_bk, ln_gr, ln_rp, ln_st]

                sectors = self._compute_sectors(pts)
                if sectors is not None:
                    sector_rows.append((label_name, color, sectors))

        track_overlays = []
        track_start = None
        track_sectors = []
        for idx, lap in enumerate(laps_to_show):
            lap_id = lap["id"]
            origin = lap["origin"]
            pts = (self.live_saved_laps.get(lap_id, [])
                   if origin == "Session"
                   else self.imported_laps.get(lap_id, []))
            if not pts:
                continue

            source = (self._live_track_modes.get(lap_id, "iracing")
                      if origin == "Session"
                      else self._imported_track_mode.get(lap_id, "iracing"))
            if source != map_source:
                continue
            lap_track_name = (self._live_track_names.get(lap_id)
                              if origin == "Session"
                              else self._imported_track_names.get(lap_id))
            if (map_track and lap_track_name
                    and lap_track_name.casefold() != map_track.casefold()):
                continue
            track_points = self._track_points(pts, source)
            if len(track_points) < 2:
                continue

            color = self._lap_palette[idx % len(self._lap_palette)]
            track_overlays.append((track_points, color))
            if track_start is None:
                track_start, track_sectors = self._track_markers(pts, source)

        live_x = self.get_x_data()
        current_max_x = live_x[-1] if live_x else 0
        overall_max_x = max(max_x, current_max_x)

        if overall_max_x > 0:
            self.ax_bottom.set_xlim(0, overall_max_x + 1)

        self.ax_bottom.set_xlabel(
            "Distance (m)" if self.x_axis_mode == "distance" else "Temps (s)")

        try:
            self.ax_speed.legend(
                loc='upper right', fontsize=9, ncol=4).set_animated(True)
        except Exception:
            pass

        self.track_map.set_overlays(track_overlays)
        if track_overlays:
            self.track_map.set_base(track_overlays[0][0])
            self.track_map.set_markers(track_start, track_sectors)
        else:
            self.track_map.set_base(
                self._track_base_points if self._map_matches_live() else [])
            if not self._map_matches_live():
                self.track_map.set_markers(None, [])
        self._refresh_track_map()
        self._update_track_cursor()

        self._saved_bounds = saved_bounds
        self._apply_data_ylims()

        # Série de référence (1er tour coché) pour le curseur et les secteurs
        self._sector_bounds_x = self._compute_sector_bounds(
            self._get_reference_series())

        self._update_sector_display(sector_rows)
        self._apply_axes_tick_visibility()
        self._apply_pedal_visibility()
        self._invalidate_backgrounds()

    def _process_imported_sessions(
            self, sessions, sessions_last_pit, sessions_had_off_track=None,
            sessions_first_in_pit=None, origin="Import", display_nums=None,
            user_name="", user_names=None, projection="iracing",
            projections=None, track_name=None, track_names=None):
        """Importe tous les tours et leur attribue des étiquettes.

        Étiquettes possibles : 'pit_out', 'off_track', 'incomplete', 'fastest'.
        Aucun tour n'est filtré — tous les tours du fichier .ibt sont importés.
        `display_nums` (optionnel) donne le numéro de tour affiché pour chaque clé de `sessions`.
        `user_names` (optionnel) donne le pilote de chaque clé ; sinon `user_name` est utilisé.
        """
        if not sessions:
            return 0

        # Distance de référence (approx. longueur d'un tour complet)
        end_dists = []
        for pts in sessions.values():
            if pts:
                try:
                    end_dists.append(max(p[5] for p in pts))
                except Exception:
                    end_dists.append(0.0)
        max_dist = max(end_dists) if end_dists else 0.0

        # Première passe : normaliser et calculer les étiquettes
        uid_to_norm = {}
        uid_to_labels = {}
        uid_to_display = {}
        uid_to_user = {}
        uid_to_duration = {}
        uid_to_projection = {}
        uid_to_track_name = {}

        for ln, pts in sessions.items():
            if not pts or len(pts) < 2:
                continue

            start = pts[0][0]
            norm = [(p[0]-start, p[1], p[2], p[3], p[4], p[5],
                     p[6], p[7], p[8], p[9]) for p in pts]
            duration = norm[-1][0]

            labels = []

            # Pit out : le tour a commencé dans les stands
            if sessions_first_in_pit and sessions_first_in_pit.get(ln, False):
                labels.append('pit_out')

            # Off track : au moins un point hors piste enregistré
            if sessions_had_off_track and sessions_had_off_track.get(ln, False):
                labels.append('off_track')

            # Incomplete : dernier point en stand OU < 85% de la distance totale
            last_in_pit = bool(sessions_last_pit.get(ln, False))
            lap_max_dist = max((p[5] for p in pts), default=0.0)
            if last_in_pit or (max_dist > 50.0 and lap_max_dist < 0.85 * max_dist):
                labels.append('incomplete')

            uid = f"Import-{len(self.imported_laps) + len(uid_to_norm) + 1}"
            uid_to_norm[uid] = norm
            uid_to_labels[uid] = labels
            uid_to_display[uid] = display_nums.get(
                ln, ln) if display_nums else ln
            uid_to_user[uid] = user_names.get(ln, user_name) if user_names else user_name
            uid_to_duration[uid] = duration
            uid_to_projection[uid] = (
                projections.get(ln, projection) if projections else projection)
            uid_to_track_name[uid] = (
                track_names.get(ln, track_name) if track_names else track_name)

        # Tour le plus rapide parmi les tours propres (pas incomplete, pas pit_out)
        clean_laps = [(uid, uid_to_duration[uid])
                      for uid, lbl in uid_to_labels.items()
                      if 'incomplete' not in lbl and 'pit_out' not in lbl]
        fastest_uid = min(clean_laps, key=lambda x: x[1])[
            0] if clean_laps else None

        # Deuxième passe : enregistrer et ajouter à la liste
        added = 0
        for uid, norm in uid_to_norm.items():
            labels = list(uid_to_labels[uid])
            if uid == fastest_uid:
                labels = ['fastest'] + labels

            self.imported_laps[uid] = norm
            self._imported_track_mode[uid] = uid_to_projection[uid]
            self._imported_track_names[uid] = uid_to_track_name[uid]
            try:
                self.imported_lap_display_map[uid] = int(uid_to_display[uid])
            except Exception:
                self.imported_lap_display_map[uid] = uid_to_display[uid]

            self.add_lap_to_list_widget(
                uid, norm[-1][0], origin=origin,
                labels=labels, display_num=self.imported_lap_display_map[uid],
                user_name=uid_to_user[uid])
            added += 1

        if added:
            self.btn_clear_imports.setEnabled(True)
        return added

    def _compute_sectors(self, pts):
        """Découpe un tour en 3 secteurs égaux en distance et retourne (s1, s2, s3)."""
        if not pts or len(pts[0]) < 6:
            return None
        total_dist = pts[-1][5]
        total_time = pts[-1][0]
        if total_dist <= 0:
            return None
        b1, b2 = total_dist / 3.0, 2.0 * total_dist / 3.0
        t1 = t2 = None
        for p in pts:
            if t1 is None and p[5] >= b1:
                t1 = p[0]
            if t2 is None and p[5] >= b2:
                t2 = p[0]
        if t1 is None:
            t1 = total_time
        if t2 is None:
            t2 = total_time
        return (t1, t2 - t1, total_time - t2)

    def _update_sector_display(self, sector_rows):
        """Met à jour le panneau des temps secteur + la barre du bas."""
        if not sector_rows:
            self.sector_label.setText(
                "Secteurs : sélectionne un ou plusieurs tours")
            for i, seg in enumerate(self.sector_bar_labels):
                seg.setText(f"S{i+1}")
                seg.setStyleSheet(
                    "font-size:13px; font-weight:bold; color:#555;"
                    " background:#e6e6ea; padding:6px; border-radius:4px;")
            return

        # Meilleur temps par secteur (référence)
        best = [min(r[2][s] for r in sector_rows) for s in range(3)]

        def fmt(t):
            return f"{t:.2f}"

        # Tableau HTML des tours et écarts
        html = ("<table cellspacing='6'><tr>"
                "<td><b>Tour</b></td><td><b>S1</b></td>"
                "<td><b>S2</b></td><td><b>S3</b></td><td><b>Total</b></td></tr>")
        for name, color, sec in sector_rows:
            total = sum(sec)
            cells = ""
            for s in range(3):
                gap = sec[s] - best[s]
                gtxt = "" if gap <= 0.001 else f" <span style='color:#888'>(+{gap:.2f})</span>"
                cells += f"<td>{fmt(sec[s])}{gtxt}</td>"
            html += (f"<tr><td><b style='color:{color}'>■</b> {name}</td>"
                     f"{cells}<td><b>{_format_lap_time(total)}</b></td></tr>")
        html += "</table>"
        self.sector_label.setText(html)

        # Barre du bas : meilleur secteur global, coloré par le tour qui le détient
        for s, seg in enumerate(self.sector_bar_labels):
            # Couleur du tour qui possède le meilleur secteur s
            holder = min(sector_rows, key=lambda r: r[2][s])
            seg.setText(f"S{s+1}  {fmt(best[s])}s")
            seg.setStyleSheet(
                f"font-size:13px; font-weight:bold; color:#fff;"
                f" background:{holder[1]}; padding:6px; border-radius:4px;")

    # ------------------------------------------------------------------
    #  Série de référence, curseur interactif et zoom secteur
    # ------------------------------------------------------------------
    def _series_from_pts(self, pts):
        """Construit un dict de séries (numpy) à partir d'une liste de points."""
        arr = np.asarray(pts, dtype=float)
        m = arr.shape[1]
        xcol = 5 if (self.x_axis_mode == "distance" and m >= 6) else 0
        n = arr.shape[0]
        zeros = np.zeros(n)
        return {
            'x': arr[:, xcol],
            'time': arr[:, 0],
            'speed': arr[:, 1] if m > 1 else zeros,
            'throttle': arr[:, 2] if m > 2 else zeros,
            'brake': arr[:, 3] if m > 3 else zeros,
            'gear': arr[:, 4] if m > 4 else zeros,
            'dist': arr[:, 5] if m >= 6 else None,
            'rpm': arr[:, 6] if m >= 7 else zeros,
            'steer': arr[:, 7] if m >= 8 else zeros,
            'lat': arr[:, 8] if m >= 9 else None,
            'lon': arr[:, 9] if m >= 10 else None,
        }

    def _get_reference_series(self):
        """Retourne la série de référence : 1er tour coché, sinon le tour live."""
        if self.saved_view_active:
            for i in range(self.lap_list.count()):
                it = self.lap_list.item(i)
                if it.checkState() == Qt.CheckState.Checked:
                    k = it.data(256)
                    origin = it.data(257)
                    pts = (self.live_saved_laps.get(k, []) if origin == "Session"
                           else self.imported_laps.get(k, []))
                    if pts:
                        return self._series_from_pts(pts)
            return None
        if not self.time_data:
            return None
        xs = self.get_x_data()
        return {
            'x': np.asarray(xs, dtype=float),
            'time': np.asarray(self.time_data, dtype=float),
            'speed': np.asarray(self.speed_data, dtype=float),
            'throttle': np.asarray(self.throttle_data, dtype=float),
            'brake': np.asarray(self.brake_data, dtype=float),
            'gear': np.asarray(self.gear_data, dtype=float),
            'dist': np.asarray(self.dist_data, dtype=float) if self.dist_data else None,
            'rpm': np.asarray(self.rpm_data, dtype=float),
            'steer': np.asarray(self.steer_data, dtype=float),
            'lat': np.asarray(self.lat_data, dtype=float) if self.lat_data else None,
            'lon': np.asarray(self.lon_data, dtype=float) if self.lon_data else None,
        }

    # ------------------------------------------------------------------
    #  Reconstruction de la trajectoire (carte du circuit)
    # ------------------------------------------------------------------
    # Mini‑carte et fonctions de reconstruction de trajectoire supprimées.

    # _update_map_reference removed (mini‑carte supprimée)

    def _compute_sector_bounds(self, ref):
        """Calcule les bornes X (début, fin) de chaque secteur depuis la référence."""
        if ref is None or ref.get('dist') is None:
            return None
        dist = ref['dist']
        x = ref['x']
        if len(dist) < 2 or dist[-1] <= 0:
            return None
        total = dist[-1]
        x1 = float(np.interp(total / 3.0, dist, x))
        x2 = float(np.interp(2.0 * total / 3.0, dist, x))
        return [(float(x[0]), x1), (x1, x2), (x2, float(x[-1]))]

    def _compute_sector_bounds_live(self):
        return self._compute_sector_bounds(self._get_reference_series())

    def _on_mouse_move(self, event):
        """Déplace le curseur vertical et met à jour les bulles de valeurs."""
        if event.inaxes not in self.all_axes or event.xdata is None:
            return
        self._cursor_x = float(event.xdata)
        self._cursor_active = True

        # Toujours mettre à jour la ligne verticale immédiatement.
        self._update_cursor_lines_only()
        self._update_cursor_markers_only()
        self._update_track_cursor()

        # Les bulles texte sont plus coûteuses : on les cadence en mode perf.
        now_ms = time.perf_counter() * 1000.0
        if (not self.performance_mode) or (now_ms - self._last_tooltip_update_ms >= self._tooltip_interval_ms):
            self._update_cursor_texts_only()
            self._last_tooltip_update_ms = now_ms

        # Le curseur doit rester fluide même si un redraw complet est en attente.
        if all(p.blit_bg is not None for p in self._panels):
            self._blit_frame()
        else:
            self._plot_dirty = True

    def _on_mouse_leave(self, event):
        # On conserve le curseur à sa dernière position (lecture figée)
        pass

    def _update_cursor(self):
        """Positionne les lignes de curseur, les bulles et le point sur la carte."""
        self._update_cursor_lines_only()
        self._update_cursor_markers_only()
        self._update_track_cursor()
        self._update_cursor_texts_only()

    def _update_track_cursor(self):
        x = self._cursor_x
        if x is None:
            self.track_map.set_cursor(None)
            return

        if self.saved_view_active:
            checked_index = 0
            for i in range(self.lap_list.count()):
                item = self.lap_list.item(i)
                if item.checkState() != Qt.CheckState.Checked:
                    continue
                lap_id = item.data(256)
                origin = item.data(257)
                points = (self.live_saved_laps.get(lap_id, [])
                          if origin == "Session"
                          else self.imported_laps.get(lap_id, []))
                color = self._lap_palette[
                    checked_index % len(self._lap_palette)]
                checked_index += 1
                if not points:
                    continue
                source = (self._live_track_modes.get(lap_id, "iracing")
                          if origin == "Session"
                          else self._imported_track_mode.get(lap_id, "iracing"))
                cursor_point = self._track_cursor_point(points, x, source)
                self.track_map.set_cursor(cursor_point, color)
                return
            self.track_map.set_cursor(None)
            return

        cursor_point = (self._track_cursor_point(
            self.current_lap_buffer, x, self._active_source)
            if self._map_matches_live() else None)
        self.track_map.set_cursor(cursor_point, self.live_col)

    def _update_cursor_markers_only(self):
        """Met à jour les points colorés du curseur sur chaque courbe visible."""
        x = self._cursor_x
        if x is None:
            return

        cursor_line_set = set(self.cursor_lines.values())
        for ax in self.all_axes:
            marker_map = self.cursor_markers.setdefault(ax, {})
            candidates = []
            for ln in ax.lines:
                if ln in cursor_line_set:
                    continue
                if not ln.get_visible():
                    continue
                if ln.get_alpha() == 0:
                    continue
                if ln.get_marker() not in (None, '', 'None'):
                    continue
                if len(ln.get_xdata()) < 2 or len(ln.get_ydata()) < 2:
                    continue
                candidates.append(ln)

            current = set(candidates)
            for ln in list(marker_map.keys()):
                if ln not in current:
                    try:
                        marker_map[ln].remove()
                    except Exception:
                        pass
                    marker_map.pop(ln, None)

            for ln in candidates:
                mk = marker_map.get(ln)
                if mk is None:
                    mk, = ax.plot([], [], linestyle='None', marker='o',
                                  markersize=6.0, markeredgecolor='#ffffff',
                                  markeredgewidth=0.9, color=ln.get_color(),
                                  zorder=6, animated=True)
                    marker_map[ln] = mk

                y = interp_line_y(ln, x)
                if y is None or np.isnan(y):
                    mk.set_visible(False)
                    continue
                mk.set_color(ln.get_color())
                mk.set_data([x], [y])
                mk.set_visible(True)

    def _update_cursor_lines_only(self):
        """Met à jour uniquement la position des lignes du curseur."""
        x = self._cursor_x
        if x is None:
            return
        for cl in self.cursor_lines.values():
            cl.set_xdata([x, x])
            cl.set_alpha(0.55)

    def _update_cursor_texts_only(self):
        """Met à jour uniquement les bulles texte du curseur (toutes les courbes visibles)."""
        x = self._cursor_x
        if x is None:
            return

        channels = ['speed', 'accel_brake', 'gear', 'rpm', 'steer']
        # Les anciennes bulles "single-line" sont conservées mais masquées.
        for bubble in self.cursor_texts.values():
            bubble.set_visible(False)

        cursor_line_set = set(self.cursor_lines.values())
        marker_set = set()
        for ax_map in self.cursor_markers.values():
            marker_set.update(ax_map.values())

        for ch_idx, ch in enumerate(channels):
            ax = self.all_axes[ch_idx]
            extra_map = self.cursor_extra_texts.setdefault(ax, {})

            candidates = []
            for ln in ax.lines:
                if ln in cursor_line_set or ln in marker_set:
                    continue
                if not ln.get_visible():
                    continue
                if len(ln.get_xdata()) < 2 or len(ln.get_ydata()) < 2:
                    continue
                candidates.append(ln)

            candidates = candidates[:7]  # garde une pile de labels lisible
            current = set(candidates)
            for ln in list(extra_map.keys()):
                if ln not in current:
                    try:
                        extra_map[ln].remove()
                    except Exception:
                        pass
                    extra_map.pop(ln, None)

            for slot, ln in enumerate(candidates):
                y = interp_line_y(ln, x)
                if y is None or np.isnan(y):
                    if ln in extra_map:
                        extra_map[ln].set_visible(False)
                    continue

                if ch == 'speed':
                    value_txt = f"{y:.0f} km/h"
                elif ch == 'accel_brake':
                    value_txt = f"{y:.0f} %"
                elif ch == 'gear':
                    g = int(round(y))
                    value_txt = "N" if g == 0 else ("R" if g < 0 else str(g))
                elif ch == 'rpm':
                    value_txt = f"{y:.0f} rpm"
                else:
                    value_txt = f"{y:.0f}°"

                raw_label = (ln.get_label() or "").strip()
                prefix = "" if raw_label.startswith('_') else f"{raw_label}: "
                full_txt = f"{prefix}{value_txt}"

                bubble = extra_map.get(ln)
                if bubble is None:
                    bubble = ax.text(
                        0, 0.92, "", transform=ax.get_xaxis_transform(),
                        ha='center', va='top', fontsize=8.5, fontweight='bold',
                        color='#ffffff', zorder=6, animated=True,
                        bbox=dict(boxstyle='round,pad=0.23', fc=ln.get_color(),
                                  ec='none', alpha=0.92))
                    extra_map[ln] = bubble

                bubble.set_text(full_txt)
                bubble.set_position((x, 0.92 - slot * 0.12))
                bubble.set_bbox(dict(boxstyle='round,pad=0.23', fc=ln.get_color(),
                                     ec='none', alpha=0.92))
                bubble.set_visible(True)

    def _on_sector_click(self, s):
        """Zoom sur le secteur cliqué (ou retour à la vue complète)."""
        bounds = self._sector_bounds_x or self._compute_sector_bounds_live()
        if not bounds or s >= len(bounds):
            return
        if self._zoomed_sector == s:
            self._zoomed_sector = None
            ref = self._get_reference_series()
            xmax = float(
                ref['x'][-1]) if (ref is not None and len(ref['x'])) else 10
            self.ax_bottom.set_xlim(0, xmax + 1)
        else:
            self._zoomed_sector = s
            x0, x1 = bounds[s]
            pad = max((x1 - x0) * 0.02, 0.01)
            self.ax_bottom.set_xlim(x0 - pad, x1 + pad)
        self._invalidate_backgrounds()

    def get_x_data(self):
        """Retourne les données X actives (temps ou distance) pour le tour en cours."""
        if self.x_axis_mode == "distance" and self.dist_data:
            return self.dist_data
        return self.time_data

    def _gear_series_for_plot(self, gear_values):
        """Prépare la série de rapport pour l'affichage en masquant le point mort (0).

        Les zéros sont remplacés par le dernier rapport non nul pour éviter
        les coupures visuelles de la courbe pendant les passages de vitesse.
        """
        if not gear_values:
            return []

        raw = [float(g) for g in gear_values]
        non_zero = [g for g in raw if g != 0.0]
        if not non_zero:
            return [np.nan] * len(raw)

        first_non_zero = non_zero[0]
        bridged = []
        last = first_non_zero
        for g in raw:
            if g == 0.0:
                bridged.append(last)
            else:
                last = g
                bridged.append(g)
        return bridged

    def on_xaxis_changed(self):
        """Bascule l'axe X entre temps et distance et redessine."""
        new_mode = "distance" if self.radio_dist.isChecked() else "time"
        if new_mode == self.x_axis_mode:
            return
        self.x_axis_mode = new_mode
        x_label = "Distance (m)" if self.x_axis_mode == "distance" else "Temps (s)"
        self.ax_bottom.set_xlabel(x_label)
        x_data = self.get_x_data()
        if x_data:
            self.line_speed.set_data(x_data, self.speed_data)
            self.line_throttle.set_data(x_data, self.throttle_data)
            self.line_brake.set_data(x_data, self.brake_data)
            self.line_gear.set_data(
                x_data, self._gear_series_for_plot(self.gear_data))
            self.line_rpm.set_data(x_data, self.rpm_data)
            self.line_steer.set_data(x_data, self.steer_data)
            self.ax_bottom.set_xlim(0, max(10, x_data[-1] + 1))
        self._apply_axes_tick_visibility()
        self.redraw_saved_laps()

    def _record_live_sample(self, data):
        row = dict(data)
        row["source"] = self._active_source
        row.setdefault("lat", 0.0)
        row.setdefault("lon", 0.0)
        row["wall_time"] = time.time()
        self._live_samples.append(row)

    def export_live_data(self):
        if not self._live_samples:
            print("❌ Aucune donnée live à exporter.")
            return

        from datetime import datetime
        date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        track_clean = self.current_track.replace(' ', '_')
        default_name = f"{date_str}_{track_clean}_live.csv"

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Exporter toutes les données live", default_name,
            "CSV (*.csv);;Excel (*.xlsx)")
        if not filepath:
            return

        path = Path(filepath)
        if path.suffix.lower() not in ('.csv', '.xlsx'):
            path = path.with_suffix('.csv')
        try:
            df = pd.DataFrame(self._live_samples)
            if path.suffix.lower() == '.xlsx':
                df.to_excel(path, index=False)
            else:
                # Même convention que l'import : séparateur « ; » et décimale « , »
                df.to_csv(path, sep=';', decimal=',', index=False, encoding='utf-8-sig')
            print(f"📤 {len(df)} échantillons exportés : {path}")
        except Exception as e:
            print(f"❌ Erreur lors de l'exportation : {e}")

    def import_laps_from_excel(self):
        # Support uniquement .ibt (manuel) — ouvrir un fichier .ibt et parser via irsdk.IBT
        start_dir = self.session_telemetry_dir
        if not start_dir.exists():
            start_dir = Path.home()
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Importer des tours", str(start_dir),
            "Télémétrie (*.ibt *.csv *.xlsx);;iRacing Telemetry (*.ibt);;CSV / Excel (*.csv *.xlsx)")
        if not filepath:
            return
        if Path(filepath).suffix.lower() in ('.csv', '.xlsx'):
            self.import_samples_file(filepath)
            return

        try:
            from irsdk import IBT
            ibt = IBT()
            ibt.open(filepath)

            # lecture des variables utiles
            names = ibt.var_headers_names or []
            # We will extract per-record arrays for keys we care about

            def safe_get_all(key):
                try:
                    v = ibt.get_all(key)
                    if v is None:
                        return []
                    try:
                        return list(v)
                    except Exception:
                        return v
                except Exception:
                    return []

            def first_available(*keys):
                for k in keys:
                    vals = safe_get_all(k)
                    try:
                        if len(vals) > 0:
                            return vals, k
                    except Exception:
                        pass
                return [], None

            times, _ = first_available('SessionTime', 'Time')
            laps, _ = first_available('Lap')
            speed, _ = first_available('Speed')
            throttle, _ = first_available('Throttle')
            brake, _ = first_available('Brake')
            gear, _ = first_available('Gear')
            lapdist, _ = first_available('LapDist')
            rpm, _ = first_available('RPM')
            steer, steer_key = first_available(
                'SteeringWheelAngle', 'SteeringWheelAngleDeg', 'Steer')
            lat, _ = first_available('Lat')
            lon, _ = first_available('Lon')
            onpit, _ = first_available('OnPitRoad')
            track_surface, _ = first_available('PlayerTrackSurface')

            if steer_key is None:
                print(
                    "⚠️ Aucun canal volant détecté dans ce .ibt (SteeringWheelAngle/SteeringWheelAngleDeg/Steer).")

            # grouper par numéro de tour
            sessions = {}
            sessions_last_pit = {}
            sessions_had_off_track = {}
            sessions_first_in_pit = {}
            n = len(times)
            for i in range(n):
                ln = int(laps[i]) if i < len(laps) else 0
                if ln <= 0:
                    continue
                t = float(times[i])
                sp = float(speed[i]) * 3.6 if i < len(speed) else 0.0
                th = float(throttle[i]) * 100.0 if i < len(throttle) else 0.0
                br = float(brake[i]) * 100.0 if i < len(brake) else 0.0
                g = int(gear[i]) if i < len(gear) else 0
                d = float(lapdist[i]) if i < len(lapdist) else 0.0
                rp = float(rpm[i]) if i < len(rpm) else 0.0
                st = float(steer[i]) if i < len(steer) else 0.0
                # Le canal iRacing SteeringWheelAngle est en radians.
                # Le graphe UI est en degrés pour le live, on aligne l'import.
                if steer_key == 'SteeringWheelAngle':
                    st = math.degrees(st)
                la = float(lat[i]) if i < len(lat) else 0.0
                lo = float(lon[i]) if i < len(lon) else 0.0
                pit_flag = bool(onpit[i]) if i < len(onpit) else False
                surf = int(track_surface[i]) if i < len(
                    track_surface) and track_surface[i] is not None else 3
                if ln not in sessions:
                    sessions[ln] = []
                    sessions_had_off_track[ln] = False
                    # pit_out : premier enregistrement du tour en stand
                    sessions_first_in_pit[ln] = pit_flag or surf in (1, 2)
                # irsdk_OffTrack == 0
                if surf == 0:
                    sessions_had_off_track[ln] = True
                sessions[ln].append((t, sp, th, br, g, d, rp, st, la, lo))
                sessions_last_pit[ln] = pit_flag

            # étiqueter et importer tous les tours
            added = self._process_imported_sessions(
                sessions, sessions_last_pit,
                sessions_had_off_track, sessions_first_in_pit, origin="Import",
                user_name=_ibt_user_name(filepath))
            print(
                f"📥 Import .ibt réussi : {filepath} — tours ajoutés: {added}")

            ibt.close()
            if added:
                self._auto_imported_ibts.add(str(filepath))
            try:
                self._last_imported_ibt = str(filepath)
            except Exception:
                pass
            self.redraw_saved_laps()
        except Exception as e:
            print(f"❌ Erreur import .ibt : {e}")

    def import_samples_file(self, filepath):
        """Importe des tours depuis un .csv ou .xlsx au format de la feuille « Echantillons ».

        Un tour commence à chaque changement de (pilote, tour) ou remise à zéro de temps_ms,
        ce qui permet de gérer les tours enregistrés plusieurs fois dans le même fichier.
        """
        required = ['pilote', 'tour', 'temps_ms', 'distance_m', 'vitesse_kmh', 'gaz',
                    'frein', 'volant', 'rapport', 'rpm']
        try:
            df = self._read_samples_file(filepath)
            live_export_columns = {
                'lap_num', 'lap_time', 'lap_dist', 'speed', 'throttle',
                'brake', 'gear', 'rpm', 'steer', 'lat', 'lon'
            }
            if live_export_columns.issubset(df.columns):
                sessions, display, users, projections, track_names = {}, {}, {}, {}, {}
                key, prev_group, prev_time = 0, None, None
                for row in df.to_dict('records'):
                    source = str(row.get('source', 'iracing')).lower()
                    if source not in ('iracing', 'f1'):
                        source = 'iracing'
                    lap_num = row['lap_num']
                    lap_time = float(row['lap_time'])
                    group = (source, lap_num)
                    if group != prev_group or lap_time < prev_time:
                        key += 1
                        sessions[key] = []
                        display[key] = lap_num
                        user = row.get('user_name', '')
                        users[key] = '' if pd.isna(user) else str(user)
                        projections[key] = source
                        track = row.get('track_name')
                        track_names[key] = (
                            None if pd.isna(track) else str(track))
                    track = row.get('track_name')
                    if (not self._known_track_name(track_names[key])
                            and self._known_track_name(track)):
                        track_names[key] = track
                    prev_group, prev_time = group, lap_time
                    sessions[key].append((
                        lap_time, float(row['speed']), float(row['throttle']),
                        float(row['brake']), int(row['gear']),
                        float(row['lap_dist']), float(row['rpm']),
                        float(row['steer']), float(row['lat']), float(row['lon'])))

                added = self._process_imported_sessions(
                    sessions, {}, {}, {}, origin="Import",
                    display_nums=display, user_names=users,
                    projections=projections, track_names=track_names)
                print(
                    f"Import télémétrie réussi : {filepath} - tours ajoutés: {added}")
                self.redraw_saved_laps()
                return

            missing = [c for c in required if c not in df.columns]
            if missing:
                print(
                    f"Import CSV/Excel impossible, colonnes manquantes : {', '.join(missing)}")
                return
            # Position absente (ex. CSV sans position_x/z) : la carte ignore les points à 0
            has_pos = 'position_x' in df.columns and 'position_z' in df.columns

            sessions, display, users, track_names = {}, {}, {}, {}
            key, prev_group, prev_time = 0, None, None
            # position_x/z sont en mètres (même convention que la source F1)
            for row in df.itertuples(index=False):
                group = (row.pilote, row.tour)
                if group != prev_group or row.temps_ms < prev_time:
                    key += 1
                    sessions[key] = []
                    display[key] = row.tour
                    users[key] = str(row.pilote)
                    track = getattr(row, 'track_name', None)
                    if pd.isna(track):
                        track = self.current_track
                    track_names[key] = str(track) if track else None
                prev_group, prev_time = group, row.temps_ms
                # Même format que l'import .ibt : temps en s, gaz/frein en %, volant en degrés
                sessions[key].append((
                    row.temps_ms /
                    1000.0, float(row.vitesse_kmh), float(row.gaz) * 100.0,
                    float(row.frein) *
                    100.0, int(row.rapport), float(row.distance_m),
                    float(row.rpm), float(row.volant) * STEER_LOCK_DEG,
                    float(row.position_z) if has_pos else 0.0,
                    float(row.position_x) if has_pos else 0.0))

            added = self._process_imported_sessions(
                sessions, {}, {}, {}, origin="Import", display_nums=display,
                user_names=users, projection="f1", track_names=track_names)
            print(
                f"Import CSV/Excel réussi : {filepath} - tours ajoutés: {added}")
            self.redraw_saved_laps()
        except Exception as e:
            print(f"Erreur import CSV/Excel : {e}")

    def _read_samples_file(self, filepath):
        if Path(filepath).suffix.lower() == '.xlsx':
            with pd.ExcelFile(filepath) as workbook:
                sheet = ('Echantillons' if 'Echantillons' in workbook.sheet_names
                         else workbook.sheet_names[0])
                return pd.read_excel(workbook, sheet_name=sheet)
        with open(filepath, encoding='utf-8-sig') as f:
            header = f.readline()
        # Export Excel en français : séparateur « ; » et décimale « , »
        if ';' in header:
            return pd.read_csv(filepath, sep=';', decimal=',', encoding='utf-8-sig')
        return pd.read_csv(filepath, encoding='utf-8-sig')

    def closeEvent(self, event):
        # Fermer les fenêtres détachées réintègre leurs graphiques avant la fermeture
        for window in list(self._detached_windows.values()):
            window.close()
        self.worker.stop()
        self.f1_worker.stop()
        event.accept()

    # -------------------------
    # Auto-import .ibt logic
    # -------------------------
    def _auto_import_ibt_files(self):
        """Scanne `self.session_telemetry_dir` et importe le .ibt correspondant à la session en cours.

        Nous comparons le `session_start_time` du header .ibt au `self.session_start_epoch`
        calculé depuis le worker (tolerance en secondes).
        """
        # éviter scans concurrents
        if self._ibt_scanning:
            return
        self._ibt_scanning = True
        try:
            # ne rien faire si on ne connaît pas encore le début de session
            if self.session_start_epoch is None:
                return
            session_start = self.session_start_epoch
            track_identity = self._known_track_identity
            imports_generation = self._imports_generation
            d = Path(self.session_telemetry_dir)
            if not d.exists():
                return
            ibt_files = sorted([p for p in d.glob('*.ibt')],
                               key=lambda p: p.stat().st_mtime)
            if not ibt_files:
                return

            # tolérance pour matcher le début de session (en secondes)
            tol = 10.0
            for p in ibt_files:
                s = str(p)
                if s == self._last_imported_ibt or s in self._auto_imported_ibts:
                    continue
                try:
                    from irsdk import IBT
                    ibt = IBT()
                    ibt.open(s)
                    hdr_start = None
                    try:
                        hdr_start = getattr(
                            ibt._disk_header, 'session_start_time', None)
                    except Exception:
                        hdr_start = None
                    ibt.close()
                    if hdr_start is None:
                        continue
                    if (abs(hdr_start - float(session_start)) <= tol
                            and self._imports_generation == imports_generation):
                        print(f"Auto-import .ibt (session match) : {s}")

                        def do_import():
                            if (self.session_start_epoch == session_start
                                    and self._known_track_identity == track_identity
                                    and self._imports_generation == imports_generation):
                                self.import_laps_from_excel_manual(s)
                        self._auto_imported_ibts.add(s)
                        QTimer.singleShot(10, do_import)
                        if (self.session_start_epoch == session_start
                                and self._known_track_identity == track_identity
                                and self._imports_generation == imports_generation):
                            self._last_imported_ibt = s
                        break
                except Exception as e:
                    print(f"Erreur lecture header .ibt {s}: {e}")
        finally:
            self._ibt_scanning = False

    def import_laps_from_excel_manual(self, filepath):
        """Wrapper pour appeler l'import .ibt avec un chemin donné (non-dialog)."""
        try:
            from irsdk import IBT
            ibt = IBT()
            ibt.open(filepath)

            def safe_get_all(key):
                try:
                    v = ibt.get_all(key)
                    if v is None:
                        return []
                    try:
                        return list(v)
                    except Exception:
                        return v
                except Exception:
                    return []

            def first_available(*keys):
                for k in keys:
                    vals = safe_get_all(k)
                    try:
                        if len(vals) > 0:
                            return vals, k
                    except Exception:
                        pass
                return [], None

            times, _ = first_available('SessionTime', 'Time')
            laps, _ = first_available('Lap')
            speed, _ = first_available('Speed')
            throttle, _ = first_available('Throttle')
            brake, _ = first_available('Brake')
            gear, _ = first_available('Gear')
            lapdist, _ = first_available('LapDist')
            rpm, _ = first_available('RPM')
            steer, steer_key = first_available(
                'SteeringWheelAngle', 'SteeringWheelAngleDeg', 'Steer')
            lat, _ = first_available('Lat')
            lon, _ = first_available('Lon')
            onpit, _ = first_available('OnPitRoad')
            track_surface, _ = first_available('PlayerTrackSurface')

            if steer_key is None:
                print(
                    "⚠️ Aucun canal volant détecté dans ce .ibt (SteeringWheelAngle/SteeringWheelAngleDeg/Steer).")

            sessions = {}
            sessions_last_pit = {}
            sessions_had_off_track = {}
            sessions_first_in_pit = {}
            n = len(times)
            for i in range(n):
                ln = int(laps[i]) if i < len(laps) else 0
                if ln <= 0:
                    continue
                t = float(times[i])
                sp = float(speed[i]) * 3.6 if i < len(speed) else 0.0
                th = float(throttle[i]) * 100.0 if i < len(throttle) else 0.0
                br = float(brake[i]) * 100.0 if i < len(brake) else 0.0
                g = int(gear[i]) if i < len(gear) else 0
                d = float(lapdist[i]) if i < len(lapdist) else 0.0
                rp = float(rpm[i]) if i < len(rpm) else 0.0
                st = float(steer[i]) if i < len(steer) else 0.0
                if steer_key == 'SteeringWheelAngle':
                    st = math.degrees(st)
                la = float(lat[i]) if i < len(lat) else 0.0
                lo = float(lon[i]) if i < len(lon) else 0.0
                pit_flag = bool(onpit[i]) if i < len(onpit) else False
                surf = int(track_surface[i]) if i < len(
                    track_surface) and track_surface[i] is not None else 3
                if ln not in sessions:
                    sessions[ln] = []
                    sessions_had_off_track[ln] = False
                    sessions_first_in_pit[ln] = pit_flag or surf in (1, 2)
                if surf == 0:
                    sessions_had_off_track[ln] = True
                sessions[ln].append((t, sp, th, br, g, d, rp, st, la, lo))
                sessions_last_pit[ln] = pit_flag

            added = self._process_imported_sessions(
                sessions, sessions_last_pit,
                sessions_had_off_track, sessions_first_in_pit, origin="Import",
                user_name=_ibt_user_name(filepath))

            ibt.close()
            print(
                f"📥 Import .ibt réussi : {filepath} — tours ajoutés: {added}")
            self.redraw_saved_laps()
        except Exception as e:
            print(f"❌ Erreur import manuel .ibt : {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
