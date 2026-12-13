"""Audio sources. Every source yields (mono float32 chunk, monotonic start time in ms).

Nothing here writes audio anywhere. The microphone source exists only behind an explicit
opt-in (--audio-mic) and an optional dependency (sounddevice), both off by default:
a microphone at a workplace is legally sensitive (in Italy: GDPR and Art. 4 of the
Statuto dei lavoratori). On macOS the terminal app that runs the service must also be
granted Microphone access in System Settings > Privacy & Security > Microphone.
"""

from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

Chunk = Tuple[np.ndarray, float]
CHUNK_S = 0.1


class MicrophoneUnavailable(RuntimeError):
    pass


class ArrayAudioSource:
    """In-memory samples (tests, benchmarks). realtime=True paces chunks like a live device."""

    def __init__(self, samples: np.ndarray, rate: int, realtime: bool = True, chunk_s: float = CHUNK_S):
        self.rate = int(rate)
        self._samples = np.asarray(samples, dtype=np.float32)
        self._realtime = realtime
        self._chunk = max(1, int(chunk_s * self.rate))
        self._pos = 0
        self._t0: Optional[float] = None

    def start(self) -> None:
        self._pos = 0
        self._t0 = time.monotonic() * 1000

    def read(self) -> Optional[Chunk]:
        if self._t0 is None or self._pos >= self._samples.size:
            return None
        t_ms = self._t0 + self._pos * 1000 / self.rate
        if self._realtime:
            delay = (t_ms + self._chunk * 1000 / self.rate) / 1000 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        chunk = self._samples[self._pos:self._pos + self._chunk]
        self._pos += chunk.size
        return chunk, t_ms

    def stop(self) -> None:
        self._samples = np.zeros(0, dtype=np.float32)
        self._t0 = None


def read_wav(path: Path) -> Tuple[np.ndarray, int]:
    """Read a RIFF/WAVE file: PCM 8/16/24/32-bit or IEEE float, incl. WAVE_FORMAT_EXTENSIBLE.

    Returns mono float32 in [-1, 1] and the sample rate. (Python 3.11's wave module rejects
    the extensible header that many recorders and datasets use.)
    """
    blob = Path(path).read_bytes()
    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt = data = None
    pos = 12
    while pos + 8 <= len(blob):
        cid, size = blob[pos:pos + 4], int.from_bytes(blob[pos + 4:pos + 8], "little")
        body = blob[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    if fmt is None or data is None or len(fmt) < 16:
        raise ValueError("WAV file without fmt/data chunks")
    tag = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if tag == 0xFFFE and len(fmt) >= 26:  # extensible: real format in the sub-format GUID
        tag = int.from_bytes(fmt[24:26], "little")
    if channels < 1 or rate < 1:
        raise ValueError("bad WAV header")
    width = bits // 8
    usable = len(data) - len(data) % (width * channels)
    data = data[:usable]
    if tag == 3 and width in (4, 8):
        samples = np.frombuffer(data, dtype="<f4" if width == 4 else "<f8").astype(np.float32)
    elif tag == 1 and width == 1:
        samples = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif tag == 1 and width in (2, 4):
        samples = np.frombuffer(data, dtype=f"<i{width}").astype(np.float32) / float(2 ** (bits - 1))
    elif tag == 1 and width == 3:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        samples = ints.astype(np.float32) / float(1 << 23)
    else:
        raise ValueError(f"unsupported WAV format tag {tag} with {bits} bits")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


class WavFileAudioSource(ArrayAudioSource):
    """Replay a WAV file through the detector, mixed down to mono."""

    def __init__(self, path: Path, realtime: bool = True, chunk_s: float = CHUNK_S):
        samples, rate = read_wav(path)
        super().__init__(samples, rate, realtime=realtime, chunk_s=chunk_s)


class MicrophoneAudioSource:
    """Live microphone via sounddevice. Samples live only in a small bounded queue."""

    def __init__(self, device=None, rate: Optional[int] = None, chunk_s: float = CHUNK_S, max_queue: int = 50):
        try:
            import sounddevice  # noqa: F401  (optional dependency, not in requirements.lock)
        except ImportError as exc:  # pragma: no cover - depends on the machine
            raise MicrophoneUnavailable(
                "microphone capture needs the optional 'sounddevice' package (pip install sounddevice)"
            ) from exc
        self._sd = sounddevice
        if rate is None:  # the device's own rate (48 kHz on a MacBook); MediaPipe resamples to 16 kHz
            try:
                rate = int(sounddevice.query_devices(device, "input")["default_samplerate"])
            except Exception as exc:  # noqa: BLE001
                raise MicrophoneUnavailable(f"no usable input device {device!r}: {exc}") from exc
        self.rate = int(rate)
        self._device = device
        self._blocksize = int(chunk_s * self.rate)
        self._queue: "queue.Queue[Chunk]" = queue.Queue(maxsize=max_queue)
        self._stream = None
        self.dropped = 0

    def _callback(self, indata, frames, time_info, status):  # pragma: no cover - live device
        chunk = np.array(indata[:, 0], dtype=np.float32)  # copy; the device buffer is reused
        t_ms = time.monotonic() * 1000 - frames * 1000 / self.rate
        try:
            self._queue.put_nowait((chunk, t_ms))
        except queue.Full:
            self.dropped += 1  # never block the audio thread; the detector sees a gap and resets

    def start(self) -> None:  # pragma: no cover - live device
        try:
            self._stream = self._sd.InputStream(device=self._device, channels=1, samplerate=self.rate,
                                                blocksize=self._blocksize, dtype="float32", callback=self._callback)
            self._stream.start()
        except Exception as exc:  # noqa: BLE001
            raise MicrophoneUnavailable(f"cannot open the microphone (check macOS Microphone permission): {exc}") from exc

    def read(self) -> Optional[Chunk]:  # pragma: no cover - live device
        try:
            return self._queue.get(timeout=0.5)
        except queue.Empty:
            return (np.zeros(0, dtype=np.float32), time.monotonic() * 1000)

    def stop(self) -> None:  # pragma: no cover - live device
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        while not self._queue.empty():
            self._queue.get_nowait()


def open_microphone(enabled: bool, device=None) -> MicrophoneAudioSource:
    """The only way to get a microphone source; refuses unless the operator passed --audio-mic."""
    if not enabled:
        raise MicrophoneUnavailable("microphone capture is off; start the service with --audio-mic to enable it")
    return MicrophoneAudioSource(device=device)


def check_microphone(device=None, seconds: float = 0.3) -> Optional[str]:
    """Open the microphone for a moment on the calling (main) thread, where macOS can show its
    permission prompt. Returns None if it delivered sound, else a message. Nothing is kept."""
    try:
        mic = open_microphone(enabled=True, device=device)
        mic.start()
    except MicrophoneUnavailable as exc:
        return str(exc)
    try:
        got, peak = 0, 0.0
        end = time.monotonic() + seconds + 1.0
        while time.monotonic() < end and got < seconds * mic.rate:
            chunk, _ = mic.read()
            got += chunk.size
            if chunk.size:
                peak = max(peak, float(np.abs(chunk).max()))
        if got == 0:
            return "the microphone opened but delivered no audio (check macOS Microphone permission)"
        if peak == 0.0:
            return ("the microphone delivers only digital silence: macOS probably denied access; allow it in "
                    "System Settings > Privacy & Security > Microphone for this terminal app, then restart it")
        return None
    finally:
        mic.stop()
