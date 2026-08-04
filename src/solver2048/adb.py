"""
ADB I/O for driving the monobank 2048 game on a phone.

Handles screen capture (-> PIL.Image), directional swipes, taps, and keeping
the wireless connection alive. Wireless-debugging ports rotate, so when the
device drops we stop with a clear message asking for a fresh pairing code
rather than silently spinning.
"""

from __future__ import annotations

import atexit
import io
import os
import re
import subprocess
import threading
import time

from PIL import Image


class ADBError(RuntimeError):
    pass


def list_devices():
    """Return [(serial, state)] from `adb devices`."""
    out = subprocess.run(["adb", "devices"], capture_output=True, check=False).stdout.decode()
    devs = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            devs.append((parts[0], parts[1]))
    return devs


def autodetect_serial():
    """Pick a serial: env override, else a USB (non-ip) online device, else the
    first online device. Raise a useful error when none is connected."""
    env = os.environ.get("ADB_SERIAL")
    if env:
        return env
    online = [s for s, st in list_devices() if st == "device"]
    usb = [s for s in online if ":" not in s]
    if usb:
        return usb[0]
    if online:
        return online[0]
    raise ADBError(
        "ADB device not found. Connect a USB device or set ADB_SERIAL to a "
        "wireless-debugging address."
    )


class Device:
    def __init__(self, serial=None):
        self.serial = serial or autodetect_serial()
        self.is_wifi = ":" in self.serial
        self._stream = None

    # -- low level ---------------------------------------------------------
    def _run(self, args, capture=True, timeout=30, retries=2):
        """Run an adb command. On timeout/connection failure over wifi, try a
        reconnect and retry a couple of times before giving up."""
        cmd = ["adb", "-s", self.serial] + args
        last_err = None
        for attempt in range(retries + 1):
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                last_err = f"adb timed out: {' '.join(args)}"
            else:
                if proc.returncode == 0:
                    return proc.stdout
                last_err = (
                    f"adb failed ({' '.join(args)}): {proc.stderr.decode(errors='replace').strip()}"
                )
            if attempt < retries:
                self.reconnect()
        raise ADBError(last_err)

    # -- connection --------------------------------------------------------
    def is_online(self):
        out = subprocess.run(["adb", "devices"], capture_output=True, check=False).stdout.decode()
        for line in out.splitlines():
            if line.startswith(self.serial):
                return line.split()[-1] == "device"
        return False

    def reconnect(self):
        """Recover a dropped connection. For wifi: disconnect+connect. For USB:
        `adb reconnect` to reset a wedged transport."""
        if self.is_wifi:
            subprocess.run(["adb", "disconnect", self.serial], capture_output=True, check=False)
            time.sleep(0.5)
            subprocess.run(
                ["adb", "connect", self.serial],
                capture_output=True,
                timeout=15,
                check=False,
            )
            time.sleep(1.0)
        else:
            subprocess.run(["adb", "reconnect"], capture_output=True, timeout=15, check=False)
            time.sleep(1.0)

    def ensure_connected(self):
        if self.is_online():
            return
        self.reconnect()
        if self.is_online():
            return
        if self.is_wifi:
            raise ADBError(
                "Пристрій offline і reconnect не допоміг. Ймовірно порт змінився / "
                "потрібне нове парування. Відкрий на телефоні 'Wireless debugging' і "
                "дай мені свіжі: pair-адресу+код та connect-адресу."
            )
        raise ADBError("USB-пристрій offline. Перевір кабель і 'Allow USB debugging' на телефоні.")

    # -- capture -----------------------------------------------------------
    def screencap(self, force_png=False):
        """Grab the current screen as a PIL.Image (RGB)."""
        if not force_png and os.environ.get("ADB_FAST_STREAM", "0") == "1":
            if self._stream is None:
                self._stream = ScreenStream(self.serial)
            frame = self._stream.latest(timeout=5.0)
            if frame is not None:
                return frame
        raw = self._run(["exec-out", "screencap", "-p"], timeout=12)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    # -- input -------------------------------------------------------------
    def swipe(self, x1, y1, x2, y2, duration_ms=60):
        self._run(
            [
                "shell",
                "input",
                "swipe",
                str(int(x1)),
                str(int(y1)),
                str(int(x2)),
                str(int(y2)),
                str(int(duration_ms)),
            ],
            timeout=15,
        )

    def tap(self, x, y):
        self._run(["shell", "input", "tap", str(int(x)), str(int(y))], timeout=15)

    def current_activity(self):
        out = self._run(["shell", "dumpsys", "window"]).decode(errors="replace")
        for line in out.splitlines():
            if "mCurrentFocus" in line:
                return line.strip()
        return ""


class ScreenStream:
    """Continuously decode Android screenrecord into the most recent RGB frame.

    A normal `adb exec-out screencap -p` starts a process and PNG-encodes the
    whole screen for every move (~370 ms on this phone).  This keeps one H.264
    encoder/decoder alive and lets the solver read the newest frame immediately.
    Android limits each screenrecord invocation to 180 seconds, so the worker
    transparently reconnects before/after EOF.
    """

    def __init__(self, serial):
        self.serial = serial
        self.width, self.height = self._display_size()
        self.frame_bytes = self.width * self.height * 3
        self._frame = None
        self._seq = 0
        self._last_delivered_seq = 0
        self._cv = threading.Condition()
        self._stop = False
        self._adb = None
        self._ffmpeg = None
        atexit.register(self.close)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _display_size(self):
        """Read the active Android display size instead of assuming a model.

        Reading raw RGB with the wrong frame length joins the tail of one frame to the head
        of the next, which looks like stale/corrupt tile recognition.
        """
        proc = subprocess.run(
            ["adb", "-s", self.serial, "shell", "wm", "size"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        text = proc.stdout.decode(errors="replace")
        sizes = re.findall(r"(\d+)x(\d+)", text)
        if not sizes:
            raise ADBError(f"cannot determine display size from: {text!r}")
        # `wm size` prints physical first and override last; screenrecord uses
        # the active (override) size when one exists.
        width, height = sizes[-1]
        return int(width), int(height)

    def _run(self):
        bitrate = os.environ.get("ADB_STREAM_BITRATE", "20000000")
        while not self._stop:
            adb = self._adb = subprocess.Popen(
                [
                    "adb",
                    "-s",
                    self.serial,
                    "exec-out",
                    "screenrecord",
                    "--output-format=h264",
                    "--bit-rate",
                    bitrate,
                    "--time-limit",
                    "175",
                    "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            ffmpeg = self._ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "h264",
                    "-i",
                    "pipe:0",
                    # Decoding can handle the phone's 60 fps, but converting every
                    # 1080x2340 frame to RGB/PIL cannot. Drop frames in ffmpeg so
                    # the reader stays at the live edge instead of building a
                    # multi-second raw-video backlog.
                    "-vf",
                    "fps=15",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                stdin=adb.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=self.frame_bytes,
            )
            adb.stdout.close()
            try:
                while not self._stop:
                    data = ffmpeg.stdout.read(self.frame_bytes)
                    if len(data) != self.frame_bytes:
                        break
                    img = Image.frombytes("RGB", (self.width, self.height), data)
                    with self._cv:
                        self._frame = img
                        self._seq += 1
                        self._cv.notify_all()
            finally:
                ffmpeg.kill()
                adb.kill()
                ffmpeg.wait()
                adb.wait()
                self._ffmpeg = None
                self._adb = None
            if not self._stop:
                time.sleep(0.1)

    def close(self):
        self._stop = True
        with self._cv:
            self._cv.notify_all()
        for proc in (self._ffmpeg, self._adb):
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass

    def latest(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        with self._cv:
            # Never hand the game loop the same decoded frame twice. In
            # particular, after a swipe it must observe a newer video frame
            # before deciding that the input did not register.
            while self._frame is None or self._seq <= self._last_delivered_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(remaining)
            self._last_delivered_seq = self._seq
            return self._frame.copy()


if __name__ == "__main__":
    dev = Device()
    dev.ensure_connected()
    print("online:", dev.is_online())
    print(dev.current_activity())
    img = dev.screencap()
    print("screencap size:", img.size)
