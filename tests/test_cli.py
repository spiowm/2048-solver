import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw

from solver2048 import adb, cli, vision


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / "config.json"
        self.frame = self.config.with_name("frame.png")
        self.enterContext(patch.dict("os.environ", {"SOLVER2048_CONFIG": str(self.config)}))

    def _board_image(self):
        image = Image.new("RGB", (400, 800))
        draw = ImageDraw.Draw(image)
        draw.rectangle((60, 160, 140, 240), fill=(100, 100, 100))
        draw.rectangle((85, 185, 115, 215), fill="white")
        image.save(self.frame)
        return image

    def _calibrate_board(self):
        cli.main(
            [
                "calibrate",
                "--image",
                str(self.frame),
                "--first",
                "100",
                "200",
                "--last",
                "280",
                "380",
            ]
        )

    def _seed_board(self):
        self._calibrate_board()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["read", "--image", str(self.frame)])
        cli.main(["seed", "2"])

    def test_read_after_calibration_and_labeling_without_adb(self):
        self._board_image()
        output = StringIO()
        with redirect_stdout(output), patch("solver2048.adb.Device") as device:
            self._seed_board()
            cli.main(["read", "--image", str(self.frame)])

        device.assert_not_called()
        self.assertIn("    2     0     0     0", output.getvalue())
        self.assertFalse(self.config.with_suffix(".pending.json").exists())

    def test_suggest_turns_python_move_candidates_into_names(self):
        self._board_image()
        output = StringIO()
        with redirect_stdout(output), patch("solver2048.adb.Device") as device:
            self._seed_board()
            cli.main(["suggest", "--image", str(self.frame)])

        device.assert_not_called()
        self.assertIn("Ranked moves:", output.getvalue())
        moves = output.getvalue().split("Ranked moves: ", 1)[1].strip()
        self.assertEqual(set(moves.split(", ")), {"down", "right"})

    def test_swipe_sends_one_selected_direction_from_calibrated_centers(self):
        image = self._board_image()
        with redirect_stdout(StringIO()), patch("solver2048.adb.Device") as device_type:
            self._seed_board()
            device = device_type.return_value
            device.screencap.return_value = image
            cli.main(["swipe", "right"])

        device.swipe.assert_called_once_with(100, 290, 280, 290)

    def test_swipe_stops_if_direction_would_leave_board_unchanged(self):
        image = self._board_image()
        with (
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
            patch("solver2048.adb.Device") as device_type,
        ):
            self._seed_board()
            device = device_type.return_value
            device.screencap.return_value = image
            with self.assertRaises(SystemExit) as error:
                cli.main(["swipe", "left"])

        self.assertEqual(error.exception.code, 1)
        device.swipe.assert_not_called()

    def test_invalid_grid_is_rejected_before_being_saved(self):
        cfg = {}
        with self.assertRaisesRegex(vision.VisionError, "does not fit"):
            vision.calibrate(cfg, (400, 800), (0, 200), (280, 380))
        self.assertEqual(cfg, {})


class AdbTests(unittest.TestCase):
    def test_multiple_online_devices_require_an_explicit_serial(self):
        with (
            patch.dict("os.environ", {"ADB_SERIAL": ""}),
            patch(
                "solver2048.adb.list_devices", return_value=[("usb", "device"), ("wifi", "device")]
            ),
            self.assertRaisesRegex(adb.ADBError, "ADB_SERIAL"),
        ):
            adb.autodetect_serial()

    def test_explicit_serial_takes_precedence(self):
        with (
            patch.dict("os.environ", {"ADB_SERIAL": "my-device"}),
            patch("solver2048.adb.list_devices") as list_devices,
        ):
            self.assertEqual(adb.autodetect_serial(), "my-device")
        list_devices.assert_not_called()
