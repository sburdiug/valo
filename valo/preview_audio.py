"""Optional preview sound through the locally installed FFmpeg audio player."""

import os
from pathlib import Path
import subprocess
import time


def audio_executable(name):
    """Use only the requested binary in absolute PATH entries, never implicit CWD or PATHEXT."""
    cwd = Path.cwd().resolve()
    filename = name + ".exe" if os.name == "nt" else name
    for entry in os.get_exec_path():
        folder = Path(entry)
        if not folder.is_absolute() or folder.drive.startswith("\\\\"):
            continue
        try:
            if folder.resolve() == cwd:
                continue
            binary = (folder / filename).resolve(strict=True)
            if binary.parent == cwd or (os.name == "nt" and binary.suffix.lower() != ".exe"):
                continue
            if binary.is_file() and os.access(binary, os.X_OK):
                return str(binary)
        except (OSError, RuntimeError):
            continue
    return None


class PreviewAudio:
    def __init__(self, video, end_s, control=None, enabled=False):
        self.video, self.end_s = Path(video), end_s
        self.control, self.enabled = control, enabled
        self.process = None
        self.failed = False
        self.checked = False
        self.started = self.position = 0.

    def update(self, timestamp_s):
        enabled = self.control.exists() if self.control is not None else self.enabled
        if not enabled:
            self.close()
            return
        if self.failed:
            return
        if self.process is not None:
            code = self.process.poll()
            if code is not None:
                self.process = None
                self.failed = True
                if code:
                    print(f'Preview audio stopped (exit {code}); video analysis continues.', flush=True)
                return
            if abs(timestamp_s-(self.position+time.monotonic()-self.started)) <= .5:
                return
            self.close()
        player = audio_executable('ffplay')
        if player is None:
            self.failed = True
            print('Preview audio unavailable: ffplay was not found. Install FFmpeg with ffplay on PATH.', flush=True)
            return
        probe = audio_executable('ffprobe') if not self.checked else None
        self.checked = True
        if probe:
            try:
                result = subprocess.run([probe, '-v', 'error', '-select_streams', 'a', '-show_entries',
                                         'stream=index', '-of', 'csv=p=0', str(self.video.resolve())],
                                        capture_output=True, timeout=3,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                if result.returncode == 0 and not result.stdout.strip():
                    self.failed = True
                    print('Preview sound unavailable: this video has no audio track.', flush=True)
                    return
            except (OSError, subprocess.TimeoutExpired):
                pass  # A failed optional metadata probe does not prevent trying the player.
        remaining = self.end_s-timestamp_s
        if remaining <= 0:
            return
        try:
            self.process = subprocess.Popen(
                [player, '-nodisp', '-vn', '-autoexit', '-loglevel', 'error', '-ss', str(timestamp_s),
                 '-t', str(remaining), '-i', str(self.video.resolve())],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            self.position, self.started = timestamp_s, time.monotonic()
        except OSError as error:
            self.failed = True
            print(f'Preview audio unavailable: {error}', flush=True)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
