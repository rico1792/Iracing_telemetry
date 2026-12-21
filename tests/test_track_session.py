import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from telemetry_ui import MainWindow, _suppress_throttle_glitches
from track_map_widget import TrackMapWidget


def sample(track="Monaco", lap=1, lap_time=0.0, **extra):
    data = {
        "track_name": track, "car_name": "F1", "lap_num": lap,
        "lap_time": lap_time, "speed": 100.0, "throttle": 50.0,
        "brake": 0.0, "gear": 3, "lap_dist": lap_time * 10,
        "rpm": 6000, "steer": 0.0,
        "lat": 100.0 + lap_time, "lon": 200.0 + lap_time,
        "in_outlap": False, "is_in_pit": False, "is_in_garage": False,
    }
    data.update(extra)
    return data


class TrackSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch("telemetry_ui.TelemetryWorker.start"), patch(
                "telemetry_ui.F1TelemetryWorker.start"):
            self.window = MainWindow()
        self.window._plot_timer.stop()
        self.window._ibt_scan_timer.stop()

    def tearDown(self):
        self.window.close()

    def save_lap(self):
        for data in (sample(), sample(lap_time=1), sample(lap_time=12),
                     sample(lap=2)):
            self.window._on_f1_data(data)

    def test_track_cursor_cache_tracks_new_samples_and_resets(self):
        window = self.window
        points = window.current_lap_buffer
        points.extend([
            (1, 0, 0, 0, 0, 10, 0, 0, 100, 200),
            (2, 0, 0, 0, 0, 20, 0, 0, 110, 220),
        ])
        self.assertEqual(window._track_cursor_point(points, 1.5, "f1"),
                         (210.0, 105.0))
        cache = window._track_cursor_cache
        window._track_cursor_point(points, 1.75, "f1")
        self.assertIs(window._track_cursor_cache, cache)
        points.append((3, 0, 0, 0, 0, 30, 0, 0, 120, 240))
        self.assertEqual(window._track_cursor_point(points, 2.5, "f1"),
                         (230.0, 115.0))
        window._reset_lap_buffers()
        points.extend([
            (1, 0, 0, 0, 0, 10, 0, 0, 300, 400),
            (2, 0, 0, 0, 0, 20, 0, 0, 310, 420),
        ])
        self.assertEqual(window._track_cursor_point(points, 1.5, "f1"),
                         (410.0, 305.0))

    def test_graph_mouse_synchronizes_cursor_map_and_zoom(self):
        window = self.window
        points = [(1, 100, 30, 20, 2, 10, 3000, 0, 100, 200),
                  (11, 200, 80, 60, 4, 110, 7000, 20, 110, 220)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window.resize(1200, 900)
        window.show()
        self.app.processEvents()
        window.ax_speed.set_xlim(2, 10)
        for axes in window.all_axes:
            self.assertAlmostEqual(axes.get_xlim()[0], 2)
            self.assertAlmostEqual(axes.get_xlim()[1], 10)
        panel = window._panel_by_key["speed"]
        actions = {action.text(): action for action in panel.toolbar.actions()}
        actions["Précédent"].trigger()
        self.assertNotEqual(tuple(window.ax_speed.get_xlim()), (2, 10))
        actions["Suivant"].trigger()
        self.assertEqual(tuple(window.ax_speed.get_xlim()), (2, 10))
        view = panel.axes.item.getViewBox()
        scene_pos = view.mapViewToScene(QPointF(6, 150))
        mouse_pos = panel.canvas.mapFromScene(scene_pos)
        QTest.mouseMove(panel.canvas.viewport(), mouse_pos)
        QTest.qWait(40)
        self.assertAlmostEqual(window._cursor_x, 6, delta=0.1)
        for axes, line in window.cursor_lines.items():
            self.assertTrue(line.item.isVisible())
            self.assertAlmostEqual(line.item.value(), window._cursor_x)
            self.assertTrue(window.cursor_markers[axes])
        self.assertAlmostEqual(window.track_map._cursor[0], 212, delta=0.2)
        self.assertAlmostEqual(window.track_map._cursor[1], 106, delta=0.2)
        old_line = window.cursor_lines[window.ax_speed].item
        QTest.mouseMove(panel.canvas.viewport(), mouse_pos + QPoint(40, 0))
        QTest.qWait(40)
        self.assertIs(window.cursor_lines[window.ax_speed].item, old_line)
        self.assertGreater(window._cursor_x, 6)
        old_y_range = tuple(window.ax_speed.get_ylim())
        panel._home()
        self.assertLess(window.ax_speed.get_xlim()[0], 1)
        self.assertGreater(window.ax_speed.get_xlim()[1], 9)
        self.assertEqual(tuple(window.ax_speed.get_ylim()), old_y_range)
        window._toggle_chart_detached("speed")
        self.app.processEvents()
        self.assertIn("speed", window._detached_windows)
        window._toggle_chart_detached("speed")
        self.app.processEvents()
        self.assertNotIn("speed", window._detached_windows)
        self.assertIs(window._panel_by_key["speed"], panel)

    def test_pedal_visibility_and_saved_lap_styles(self):
        window = self.window
        points = [(0, 100, 30, 20, 2, 0, 3000, 0, 100, 200),
                  (10, 200, 80, 60, 4, 100, 7000, 20, 110, 220)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        lines = next(iter(window.saved_lap_lines.values()))
        self.assertEqual(lines[1].item.opts["pen"].style(), Qt.PenStyle.SolidLine)
        self.assertEqual(lines[2].item.opts["pen"].style(), Qt.PenStyle.CustomDashLine)
        self.assertEqual(lines[1].get_color(), lines[0].get_color())
        throttle_color = QColor(lines[1].get_color())
        brake_color = QColor(lines[2].get_color())
        self.assertAlmostEqual(throttle_color.hueF(), brake_color.hueF(), delta=0.01)
        self.assertLess(brake_color.value(), throttle_color.value())
        legend_items = window.ax_ab._legend.items
        self.assertEqual(legend_items[1][0].item.opts["pen"].dashPattern(),
                         lines[2].item.opts["pen"].dashPattern())
        window._cursor_x = 5
        window._update_cursor()
        self.assertIn(lines[2], window.cursor_markers[window.ax_ab])
        window.chk_brake.setChecked(False)
        self.assertFalse(lines[2].get_visible())
        self.assertTrue(lines[1].get_visible())
        self.assertNotIn(lines[2], window.cursor_markers[window.ax_ab])
        window.chk_brake.setChecked(True)
        self.assertTrue(lines[2].get_visible())
        window.lap_list.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(window.cursor_markers[window.ax_ab])

    def test_distance_mode_updates_curves_and_map_cursor(self):
        window = self.window
        points = [(0, 100, 30, 20, 2, 0, 3000, 0, 100, 200),
                  (10, 200, 80, 60, 4, 100, 7000, 20, 110, 220)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window.radio_dist.setChecked(True)
        window._cursor_x = 50
        window._update_cursor()
        self.assertEqual(window.track_map._cursor, (210.0, 105.0))
        line = next(iter(window.saved_lap_lines.values()))[0]
        self.assertEqual(list(line.get_xdata()), [0, 100])
        marker = window.cursor_markers[window.ax_speed][line]
        self.assertAlmostEqual(marker.get_ydata()[0], 150)

    def test_comparison_keeps_lap_colors_and_distinct_pedal_styles(self):
        window = self.window
        points = [(0, 100, 30, 20, 2, 0, 3000, 0, 100, 200),
                  (10, 200, 80, 60, 4, 100, 7000, 20, 110, 220)]
        window._process_imported_sessions(
            {1: points, 2: points}, {}, projection="f1", track_name="Monaco")
        for i in range(2):
            window.lap_list.item(i).setCheckState(Qt.CheckState.Checked)
        laps = list(window.saved_lap_lines.values())
        self.assertNotEqual(laps[0][0].get_color(), laps[1][0].get_color())
        for speed, throttle, brake, *_ in laps:
            self.assertEqual(speed.get_color(), throttle.get_color())
            self.assertAlmostEqual(QColor(speed.get_color()).hueF(),
                                   QColor(brake.get_color()).hueF(), delta=0.01)
            self.assertEqual(throttle.item.opts["pen"].style(), Qt.PenStyle.SolidLine)
            self.assertEqual(brake.item.opts["pen"].style(), Qt.PenStyle.CustomDashLine)
        self.assertEqual(window.line_brake.item.opts["pen"].style(),
                         Qt.PenStyle.CustomDashLine)

    def test_saved_curve_cache_tracks_zoom_without_losing_data(self):
        window = self.window
        points = [(i, 100 + i / 10, 30, 20, 2, i * 10, 3000, 0,
                   100 + i / 10, 200 + i / 10) for i in range(1000)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window.show()
        self.app.processEvents()
        line = next(iter(window.saved_lap_lines.values()))[0]
        for lo, hi in ((200, 300), (600, 700)):
            window.ax_speed.set_xlim(lo, hi)
            self.app.processEvents()
            x, _ = line.item.getData()
            self.assertLessEqual(x[0], lo)
            self.assertGreaterEqual(x[-1], hi)
            self.assertLess(len(x), len(points))
            window._cursor_x = (lo + hi) / 2
            window._update_cursor()
            marker = window.cursor_markers[window.ax_speed][line]
            self.assertAlmostEqual(marker.get_ydata()[0], 100 + (lo + hi) / 20)
        self.assertEqual(len(line.get_xdata()), len(points))

        unsorted, = window.ax_speed.plot(
            [0, 10, 5, 15], [1, 2, 3, 4], color="#123456", static=True)
        self.assertFalse(unsorted.item.opts["clipToView"])

    def test_graph_export_saves_png_and_reports_write_failure(self):
        points = [(0, 100, 30, 20, 2, 0, 3000, 0, 100, 200),
                  (10, 200, 80, 60, 4, 100, 7000, 20, 110, 220)]
        self.window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        self.window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        panel = self.window._panel_by_key["speed"]
        curve = next(iter(self.window.saved_lap_lines.values()))[0].item.curve
        cache_mode = curve.cacheMode()
        self.window.show()
        self.app.processEvents()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "graph")
            with patch("chart_panel.QFileDialog.getSaveFileName",
                       return_value=(path, "PNG (*.png)")):
                panel._save_image()
            self.assertTrue(Path(path + ".png").is_file())
            for selection, extension in (("SVG (*.svg)", ".svg"),
                                         ("PDF (*.pdf)", ".pdf")):
                with patch("chart_panel.QFileDialog.getSaveFileName",
                           return_value=(path, selection)), patch(
                               "chart_panel.QMessageBox.critical") as error:
                    panel._save_image()
                    error.assert_not_called()
                self.assertGreater(Path(path + extension).stat().st_size, 100)
                self.assertEqual(curve.cacheMode(), cache_mode)
            self.assertNotIn("<image", Path(path + ".svg").read_text(encoding="utf-8"))
            with patch("chart_panel.QFileDialog.getSaveFileName",
                       return_value=(path, "PNG (*.png)")), patch(
                           "chart_panel.ImageExporter.export",
                           return_value=False), patch(
                               "chart_panel.QMessageBox.critical") as error:
                panel._save_image()
                error.assert_called_once()

    def test_track_map_cursor_reuses_static_background(self):
        widget = TrackMapWidget()
        widget.resize(300, 300)
        widget.set_base([(0, 0), (100, 100)])
        widget.set_overlays([([(0, 0), (100, 100)], "#ff0000")])
        widget.show()
        self.app.processEvents()
        widget.set_cursor((25, 25))
        first = widget.grab().toImage()
        background = widget._background
        widget.set_cursor((75, 75))
        second = widget.grab().toImage()
        self.assertIs(widget._background, background)
        self.assertNotEqual(first, second)
        widget.set_live([(0, 0), (100, 0)], (100, 0))
        self.assertIsNone(widget._background)
        widget.grab()
        self.assertIsNot(widget._background, background)

    def test_pause_and_unknown_track_keep_monaco_and_selected_lap(self):
        self.save_lap()
        window = self.window
        self.assertIn("Monaco", window.label_info.text())
        self.assertTrue(window.track_map._boundaries)
        item = window.lap_list.item(0)
        item.setCheckState(Qt.CheckState.Checked)
        self.assertTrue(window.track_map._overlays)

        window._on_f1_data(sample(track="Circuit F1", lap=2, lap_time=1))
        window._f1_last_seen = 0
        window._on_iracing_data(sample(
            track="Circuit", car_name="Voiture", lap=0,
            is_in_garage=True, in_outlap=True))
        self.assertEqual(window.current_track, "Monaco")
        self.assertIn("Monaco", window.label_info.text())
        self.assertTrue(window.track_map._boundaries)
        self.assertTrue(window.track_map._overlays)
        self.assertEqual(window._live_samples[-1]["track_name"], "Monaco")

    def test_changing_track_clears_all_laps_and_starts_new_session(self):
        self.save_lap()
        window = self.window
        points = [(0, 100, 50, 0, 3, 0, 0, 0, 100, 200),
                  (12, 100, 50, 0, 3, 100, 0, 0, 101, 201)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window._cursor_x = 1
        window._update_cursor()
        self.assertEqual(window.lap_list.count(), 2)

        window._on_f1_data(sample(track="Silverstone", lap=1))
        self.assertIn("Silverstone", window.label_info.text())
        self.assertEqual(window.lap_list.count(), 0)
        self.assertFalse(window.live_saved_laps)
        self.assertFalse(window.imported_laps)
        self.assertFalse(window.saved_lap_lines)
        self.assertFalse(window.btn_clear_imports.isEnabled())
        self.assertFalse(window.track_map._overlays)
        self.assertFalse(window.track_map._boundaries)
        self.assertIsNone(window._cursor_x)
        self.assertEqual(len(window._live_samples), 1)
        self.assertEqual(window._live_samples[0]["track_name"], "Silverstone")

        for data in (sample(track="Silverstone", lap_time=1),
                     sample(track="Silverstone", lap_time=12),
                     sample(track="Silverstone", lap=2)):
            window._on_f1_data(data)
        self.assertEqual(window.lap_list.count(), 1)
        self.assertEqual(window._live_track_names[1], "Silverstone")

    def test_unknown_track_from_another_source_does_not_replace_context(self):
        self.save_lap()
        window = self.window
        window._f1_last_seen = 0
        window._on_iracing_data(sample(track="Circuit", lap=2))
        self.assertEqual(window._active_source, "f1")
        self.assertEqual(window.current_track, "Monaco")
        self.assertEqual(window.lap_list.count(), 1)

    def test_track_identified_after_lap_updates_saved_context(self):
        window = self.window
        for data in (sample(track="Circuit F1"),
                     sample(track="Circuit F1", lap_time=1),
                     sample(track="Circuit F1", lap_time=12),
                     sample(track="Circuit F1", lap=2)):
            window._on_f1_data(data)
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window._on_f1_data(sample(lap=2, lap_time=1))
        self.assertEqual(window._live_track_names[1], "Monaco")
        self.assertTrue(all(row["track_name"] == "Monaco"
                            for row in window._live_samples))
        self.assertTrue(window.track_map._boundaries)
        self.assertTrue(window.track_map._overlays)

    def test_same_track_in_another_simulator_preserves_laps_with_same_number(self):
        self.save_lap()
        window = self.window
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        old_points = window.live_saved_laps[1]
        window._f1_last_seen = 0
        for data in (sample(car_name="FIA F4"),
                     sample(car_name="FIA F4", lap_time=1),
                     sample(car_name="FIA F4", lap_time=12),
                     sample(car_name="FIA F4", lap=2)):
            window._on_iracing_data(data)

        self.assertEqual(window.lap_list.count(), 2)
        self.assertEqual(window.live_saved_laps[1], old_points)
        self.assertEqual(window.lap_list.item(0).checkState(), Qt.CheckState.Checked)
        second_id = window.lap_list.item(1).data(256)
        self.assertNotEqual(second_id, 1)
        self.assertEqual(window._live_track_modes[second_id], "iracing")
        self.assertEqual(window._live_lap_display_numbers[second_id], 1)
        self.assertTrue(window.track_map._boundaries)
        self.assertTrue(window.track_map._overlays)
        self.assertFalse(window.track_map._live)
        window.lap_list.item(1).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(len(window.track_map._overlays), 1)
        window.lap_list.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(len(window.track_map._overlays), 1)
        self.assertFalse(window.track_map._boundaries)

    def test_export_import_displays_monaco_without_selecting_a_lap(self):
        self.save_lap()
        with tempfile.TemporaryDirectory() as directory:
            for extension in ("csv", "xlsx"):
                with self.subTest(extension=extension):
                    path = str(Path(directory) / f"export.{extension}")
                    with patch("telemetry_ui.QFileDialog.getSaveFileName",
                               return_value=(path, "")):
                        self.window.export_live_data()
                    with patch("telemetry_ui.TelemetryWorker.start"), patch(
                            "telemetry_ui.F1TelemetryWorker.start"):
                        imported = MainWindow()
                    imported._plot_timer.stop()
                    imported._ibt_scan_timer.stop()
                    try:
                        imported.import_samples_file(path)
                        self.assertGreater(imported.lap_list.count(), 0)
                        self.assertFalse(imported.saved_view_active)
                        self.assertTrue(imported.track_map._boundaries)
                        self.assertFalse(imported.track_map._overlays)
                        self.assertIn("Monaco", imported.label_info.text())
                        imported.btn_clear_imports.click()
                        self.assertTrue(Path(path).is_file())
                        imported.import_samples_file(path)
                        self.assertGreater(imported.lap_list.count(), 0)
                    finally:
                        imported.close()

    def test_import_metadata_displays_background_without_positions(self):
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 0, 0),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 0, 0)]
        window = self.window
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.redraw_saved_laps()
        self.assertTrue(window.track_map._boundaries)
        self.assertFalse(window.track_map._overlays)

    def test_clear_imports_keeps_session_laps_and_live_data(self):
        self.save_lap()
        window = self.window
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 150, 250),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 151, 251)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window.lap_list.item(1).setCheckState(Qt.CheckState.Checked)
        window._on_f1_data(sample(lap=2, lap_time=1))
        window._on_f1_data(sample(lap=2, lap_time=2))
        window._cursor_x = 1
        window._update_cursor()
        samples_before = list(window._live_samples)
        window._last_imported_ibt = "session.ibt"

        self.assertTrue(window.btn_clear_imports.isEnabled())
        window.btn_clear_imports.click()

        self.assertEqual(window.lap_list.count(), 1)
        self.assertEqual(window.lap_list.item(0).data(257), "Session")
        self.assertEqual(window.lap_list.item(0).checkState(), Qt.CheckState.Checked)
        self.assertEqual(len(window.live_saved_laps), 1)
        self.assertEqual(window._live_samples, samples_before)
        self.assertEqual(window.time_data, [1, 2])
        self.assertFalse(window.imported_laps)
        self.assertFalse(window.imported_lap_display_map)
        self.assertFalse(window._imported_track_mode)
        self.assertFalse(window._imported_track_names)
        self.assertFalse(window.btn_clear_imports.isEnabled())
        self.assertEqual(window._last_imported_ibt, "session.ibt")
        self.assertTrue(window.track_map._boundaries)
        self.assertEqual(len(window.track_map._overlays), 1)
        self.assertEqual(len(window.saved_lap_lines), 1)
        for marker_map in window.cursor_markers.values():
            self.assertTrue(all(line.axes is not None for line in marker_map))

        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        self.assertTrue(window.btn_clear_imports.isEnabled())
        self.assertEqual(window.lap_list.count(), 2)

    def test_clear_imports_resets_import_only_map_context(self):
        window = self.window
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 150, 250),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 151, 251)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.redraw_saved_laps()
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(window.track_map._boundaries)
        window.btn_clear_imports.click()
        self.assertEqual(window.lap_list.count(), 0)
        self.assertFalse(window.track_map._boundaries)
        self.assertFalse(window.track_map._overlays)
        self.assertFalse(window.saved_view_active)
        self.assertNotIn("Monaco", window.label_info.text())

    def test_cleared_automatic_imports_do_not_reappear(self):
        window = self.window
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 150, 250),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 151, 251)]
        window.session_start_epoch = 1000
        with tempfile.TemporaryDirectory() as directory:
            window.session_telemetry_dir = Path(directory)
            for name in ("first.ibt", "second.ibt"):
                (window.session_telemetry_dir / name).write_bytes(b"")

            class FakeIbt:
                _disk_header = SimpleNamespace(session_start_time=1000)

                def open(self, path):
                    pass

                def close(self):
                    pass

            def do_import(path):
                window._process_imported_sessions(
                    {1: points}, {}, track_name="Monaco")

            with patch("irsdk.IBT", FakeIbt), patch.object(
                    window, "import_laps_from_excel_manual", side_effect=do_import), patch(
                    "telemetry_ui.QTimer.singleShot", side_effect=lambda delay, fn: fn()):
                window._auto_import_ibt_files()
                window._auto_import_ibt_files()
                self.assertEqual(len(window.imported_laps), 2)
                window.btn_clear_imports.click()
                window._auto_import_ibt_files()
                self.assertFalse(window.imported_laps)
                (window.session_telemetry_dir / "third.ibt").write_bytes(b"")
                window._auto_import_ibt_files()
                self.assertEqual(len(window.imported_laps), 1)

    def test_clear_cancels_pending_automatic_import(self):
        window = self.window
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 150, 250),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 151, 251)]
        window._process_imported_sessions({1: points}, {}, track_name="Monaco")
        window.session_start_epoch = 1000
        scheduled = []
        with tempfile.TemporaryDirectory() as directory:
            window.session_telemetry_dir = Path(directory)
            (window.session_telemetry_dir / "pending.ibt").write_bytes(b"")

            class FakeIbt:
                _disk_header = SimpleNamespace(session_start_time=1000)

                def open(self, path):
                    pass

                def close(self):
                    pass

            with patch("irsdk.IBT", FakeIbt), patch.object(
                    window, "import_laps_from_excel_manual") as do_import, patch(
                    "telemetry_ui.QTimer.singleShot",
                    side_effect=lambda delay, fn: scheduled.append(fn)):
                window._auto_import_ibt_files()
                self.assertEqual(len(scheduled), 1)
                window.btn_clear_imports.click()
                scheduled[0]()
                do_import.assert_not_called()
                window._auto_import_ibt_files()
                self.assertEqual(len(scheduled), 1)

    def test_imported_track_remains_visible_with_live_data_on_another_track(self):
        window = self.window
        window._on_f1_data(sample(track="Silverstone"))
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 100, 200),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 101, 201)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.redraw_saved_laps()
        window._on_f1_data(sample(track="Silverstone", lap_time=1))
        window._flush_plot()
        window._cursor_x = 1
        window._update_track_cursor()
        self.assertEqual(window._track_map_identity, ("f1", "monaco"))
        self.assertFalse(window.track_map._invert_y)
        self.assertTrue(window.track_map._boundaries)
        self.assertFalse(window.track_map._overlays)
        self.assertFalse(window.track_map._live)
        self.assertIsNone(window.track_map._cursor)

    def test_map_only_shows_checked_laps_and_current_lap(self):
        self.save_lap()
        window = self.window
        points = [(0, 100, 50, 0, 3, 0, 6000, 0, 150, 250),
                  (12, 100, 50, 0, 3, 100, 6000, 0, 151, 251)]
        window._process_imported_sessions(
            {1: points}, {}, projection="f1", track_name="Monaco")
        window.redraw_saved_laps()
        self.assertFalse(window.track_map._overlays)
        self.assertTrue(window.track_map._boundaries)

        live_item = window.lap_list.item(0)
        imported_item = window.lap_list.item(1)
        live_item.setCheckState(Qt.CheckState.Checked)
        self.assertEqual(len(window.track_map._overlays), 1)
        self.assertEqual(window.track_map._overlays[0][0],
                         window._track_points(window.live_saved_laps[1], "f1"))
        imported_item.setCheckState(Qt.CheckState.Checked)
        self.assertEqual(len(window.track_map._overlays), 2)
        live_item.setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(len(window.track_map._overlays), 1)
        self.assertEqual(window.track_map._overlays[0][0],
                         window._track_points(points, "f1"))
        imported_item.setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(window.track_map._overlays)
        self.assertTrue(window.track_map._boundaries)

        window._on_f1_data(sample(lap=2, lap_time=1))
        window._on_f1_data(sample(lap=2, lap_time=2))
        window._flush_plot()
        self.assertEqual(len(window.track_map._live), 2)
        self.assertFalse(window.track_map._overlays)

    def test_unchecked_reference_is_not_drawn_as_a_grey_trajectory(self):
        widget = TrackMapWidget()
        widget.resize(300, 300)
        widget.set_base([(0, 0), (100, 0)])
        widget.set_live([(0, 100), (100, 100)], None)
        image = widget.grab().toImage()
        self.assertEqual(image.pixelColor(150, 288).name(), "#ffffff")

    def test_y_axis_can_be_shown_without_inversion(self):
        widget = TrackMapWidget()
        widget.resize(300, 300)
        ref = [(0, 0), (0, 100)]
        inverted = widget._projector(ref)(0, 100).y()
        widget.set_invert_y(False)
        self.assertGreater(widget._projector(ref)(0, 100).y(), inverted)

    def test_restart_discards_partial_lap_but_preserves_track_and_saved_laps(self):
        self.save_lap()
        window = self.window
        window.lap_list.item(0).setCheckState(Qt.CheckState.Checked)
        window._on_f1_data(sample(lap=2, lap_time=15))
        window._flush_plot()
        self.assertTrue(window._fills)
        window._on_f1_data(sample(lap=2, lap_time=0))
        window._flush_plot()
        self.assertEqual(window.lap_list.count(), 1)
        self.assertFalse(window.current_lap_buffer)
        self.assertFalse(window._fills)
        self.assertTrue(all(len(line.get_xdata()) == 0 for line in window._live_lines))
        self.assertTrue(window.track_map._boundaries)
        self.assertTrue(window.track_map._overlays)

        window._on_f1_data(sample(lap=2, lap_time=1))
        self.assertEqual(window.time_data, [1])
        self.assertEqual(window.lap_list.count(), 1)
        window._on_f1_data(sample(lap=2, lap_time=20))
        window._on_f1_data(sample(lap=2, lap_time=2))
        self.assertEqual(window.time_data, [2])
        self.assertEqual(window.lap_list.count(), 1)
        self.assertTrue(window.track_map._boundaries)

    def test_wheel_zoom_anchors_under_pointer_and_reset_restores_view(self):
        widget = self.window.track_map
        widget.resize(300, 300)
        ref = [(0, 0), (100, 100)]
        point = (30, 70)
        before = widget._projector(ref)(*point)
        event = QWheelEvent(before, before, QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(widget, event)
        after = widget._projector(ref)(*point)
        self.assertAlmostEqual(after.x(), before.x())
        self.assertAlmostEqual(after.y(), before.y())
        self.assertGreater(widget._zoom, 1)
        self.assertGreater(widget._projector(ref)(100, 0).x()
                           - widget._projector(ref)(0, 0).x(), 276)
        start = QPointF(100, 100)
        end = QPointF(140, 120)
        QApplication.sendEvent(widget, QMouseEvent(
            QMouseEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        QApplication.sendEvent(widget, QMouseEvent(
            QMouseEvent.Type.MouseMove, end, Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        QApplication.sendEvent(widget, QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease, end, Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        moved = widget._projector(ref)(*point)
        self.assertAlmostEqual(moved.x(), before.x() + 40)
        self.assertAlmostEqual(moved.y(), before.y() + 20)
        self.window.track_map_panel.reset_zoom_button.click()
        self.assertEqual(widget._zoom, 1)
        self.assertEqual(widget._projector(ref)(*point), before)


class ThrottleGlitchTests(unittest.TestCase):
    def test_short_throttle_spike_under_brake_is_removed(self):
        throttle = [0, 0, 77, 16, 0, 0]
        brake = [60, 60, 60, 60, 60, 60]
        self.assertEqual(_suppress_throttle_glitches(throttle, brake),
                         [0, 0, 0, 0, 0, 0])

    def test_spike_without_brake_is_kept(self):
        throttle = [0, 0, 77, 0, 0]
        brake = [0, 0, 0, 0, 0]
        self.assertEqual(_suppress_throttle_glitches(throttle, brake), throttle)

    def test_sustained_throttle_under_brake_is_kept(self):
        throttle = [0, 40, 40, 40, 0]
        brake = [60, 60, 60, 60, 60]
        self.assertEqual(_suppress_throttle_glitches(throttle, brake), throttle)


if __name__ == "__main__":
    unittest.main()
