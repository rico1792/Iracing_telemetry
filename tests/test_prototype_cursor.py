import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from prototype_cursor import PrototypeWindow, load_laps


class PrototypeCursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_load_separates_restarted_laps_and_interpolates(self):
        data = (
            "lap_num;lap_time;lap_dist;speed;lat;lon;source;track_name;"
            "in_outlap;is_in_pit;is_in_garage\n"
            "6;1,0;10,0;100,0;10,0;20,0;f1;Monaco;False;False;False\n"
            "6;2,0;20,0;200,0;20,0;40,0;f1;Monaco;False;False;False\n"
            "6;1,0;10,0;80,0;30,0;40,0;f1;Monaco;False;False;False\n"
            "6;2,0;20,0;90,0;40,0;50,0;f1;Monaco;False;False;False\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "live.csv"
            path.write_text(data, encoding="utf-8")
            laps = load_laps(path)
            self.assertEqual(len(laps), 2)
            window = PrototypeWindow(path, laps)
            window.lap_selector.setCurrentIndex(0)
            window._set_cursor(15)
            position = window.map._marker.pos()
            self.assertAlmostEqual(position.x(), 30.0)
            self.assertAlmostEqual(position.y(), 15.0)
            self.assertAlmostEqual(window.line.value(), 15.0)
            self.assertIn("150.0 km/h", window.status.text())
            window._set_cursor(1000)
            self.assertAlmostEqual(window.line.value(), 20.0)
            window.close()

    def test_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.csv"
            path.write_text("lap_num;speed\n1;100\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Colonnes manquantes"):
                load_laps(path)


if __name__ == "__main__":
    unittest.main()
