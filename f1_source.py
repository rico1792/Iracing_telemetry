"""Source de télémétrie F1 26 : écoute le flux UDP du jeu et émet le format iRacing.

Le dict émis reprend les clés attendues par MainWindow.update_gui, pour que
la même logique de tours serve aux deux jeux.
"""
import socket
import time

from PyQt6.QtCore import QThread, pyqtSignal

from f1_parser import (TEAM_NAMES, TRACK_NAMES, PacketCarTelemetryData,
                       PacketLapData, PacketMotionData, PacketParticipantsData,
                       PacketSessionData, parse_packet)

F1_UDP_PORT = 20777
EMIT_INTERVAL_S = 1 / 30
# Le paquet donne le braquage normalisé (-1..1) : on le convertit en degrés
# avec un débattement supposé de 90°. Constante à ajuster si besoin.
STEER_LOCK_DEG = 90.0
UNKNOWN_TRACK_NAME = "Circuit F1"


class F1TelemetryWorker(QThread):
    telemetry_signal = pyqtSignal(dict)

    def __init__(self, port=F1_UDP_PORT):
        super().__init__()
        self.port = port
        self.running = True
        self._lap = None
        self._motion = None
        self._car = None
        self._participants = None
        self._session = None
        self._last_emit = 0.0

    def stop(self):
        self.running = False
        self.wait(2000)

    def run(self):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            sock.bind(("0.0.0.0", self.port))
            sock.settimeout(0.5)
        except OSError as e:
            print(f"❌ F1 : impossible d'écouter le port {self.port} : {e}")
            return

        try:
            while self.running:
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                packet = parse_packet(data)
                if packet is not None:
                    self._handle(packet)
        finally:
            sock.close()

    def _handle(self, packet):
        if isinstance(packet, PacketMotionData):
            self._motion = packet
        elif isinstance(packet, PacketLapData):
            self._lap = packet
        elif isinstance(packet, PacketParticipantsData):
            self._participants = packet
        elif isinstance(packet, PacketSessionData):
            self._session = packet
        elif isinstance(packet, PacketCarTelemetryData):
            self._car = packet
            self._emit_if_due()

    def _emit_if_due(self):
        now = time.monotonic()
        if now - self._last_emit < EMIT_INTERVAL_S:
            return
        data = self._build_dict()
        if data is not None:
            self._last_emit = now
            self.telemetry_signal.emit(data)

    def _build_dict(self):
        idx = self._car.header.playerCarIndex
        try:
            car = self._car.carTelemetryData[idx]
            lap = self._lap.lapData[idx] if self._lap else None
        except IndexError:
            return None
        if lap is None:
            return None

        # Coordonnées monde du paquet Motion : X et Z forment le plan du circuit
        motion = self._motion.carMotionData[idx] if self._motion else None
        world_x = motion.worldPositionX if motion else 0.0
        world_z = motion.worldPositionZ if motion else 0.0

        team = "F1"
        if self._participants is not None:
            try:
                team = TEAM_NAMES.get(
                    self._participants.participants[idx].teamId, "F1")
            except IndexError:
                pass

        return {
            "lap_num": lap.currentLapNum,
            "lap_time": lap.currentLapTimeInMS / 1000.0,
            "session_time": self._car.header.sessionTime,
            "speed": float(car.speed),
            "throttle": car.throttle * 100.0,
            "brake": car.brake * 100.0,
            "gear": car.gear,
            "rpm": car.engineRPM,
            "steer": car.steer * STEER_LOCK_DEG,
            "lap_dist": lap.lapDistance,
            # Clés iRacing lat/lon : ici on transmet Z (lat) et X (lon) du monde F1
            "lat": world_z,
            "lon": world_x,
            "in_outlap": False,
            "is_in_pit": lap.pitStatus != 0,
            "is_in_garage": lap.driverStatus == 0,
            "track_name": self._track_name(),
            "car_name": team,
        }

    def _track_name(self):
        if self._session is None:
            return UNKNOWN_TRACK_NAME
        return TRACK_NAMES.get(self._session.trackId, UNKNOWN_TRACK_NAME)
