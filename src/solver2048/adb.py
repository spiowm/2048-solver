"""Capture PNG screenshots and send individual swipes through Android Debug Bridge."""

from __future__ import annotations

import io
import os
import subprocess

from PIL import Image


class ADBError(RuntimeError):
    pass


def _run(args, timeout=15):
    try:
        result = subprocess.run(["adb", *args], capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise ADBError("adb was not found. Install Android SDK Platform-Tools.") from exc
    except subprocess.TimeoutExpired as exc:
        raise ADBError("adb timed out. Check the device connection.") from exc
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()
        raise ADBError(reason or f"adb exited with code {result.returncode}.")
    return result.stdout


def list_devices():
    """Return (serial, state) pairs from adb devices."""
    output = _run(["devices"]).decode(errors="replace")
    devices = []
    for line in output.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2:
            devices.append((fields[0], fields[1]))
    return devices


def autodetect_serial():
    if serial := os.environ.get("ADB_SERIAL"):
        return serial
    online = [serial for serial, state in list_devices() if state == "device"]
    if len(online) == 1:
        return online[0]
    if online:
        raise ADBError(
            "Several devices are connected. Set ADB_SERIAL to a serial from adb devices."
        )
    raise ADBError("No online Android device. Check adb devices and allow debugging on the phone.")


class Device:
    def __init__(self, serial=None):
        self.serial = serial or autodetect_serial()

    def screencap(self):
        raw = _run(["-s", self.serial, "exec-out", "screencap", "-p"])
        try:
            with Image.open(io.BytesIO(raw)) as image:
                return image.convert("RGB")
        except OSError as exc:
            raise ADBError("adb did not return a readable screenshot.") from exc

    def swipe(self, x1, y1, x2, y2, duration_ms=60):
        _run(
            [
                "-s",
                self.serial,
                "shell",
                "input",
                "swipe",
                str(x1),
                str(y1),
                str(x2),
                str(y2),
                str(duration_ms),
            ]
        )
