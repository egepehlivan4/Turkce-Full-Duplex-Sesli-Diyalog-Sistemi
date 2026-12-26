"""Ses okuma/yazma: her kaynak 16 kHz mono float32'ye çevrilir.

WAV (PCM 8/16/24/32 bit) standart kütüphaneyle okunur; başka biçimler (mp3, m4a,
ogg...) sistemde ffmpeg varsa onunla WAV'a çevrilir (ffmpeg yoksa açık hata).
Yeniden örnekleme scipy.signal.resample_poly (canlı bağımlılıklarda var).
"""

import shutil
import subprocess
import tempfile
import wave
from math import gcd
from pathlib import Path

import numpy as np

from data_pipeline.common import SR


def _read_wav(path: Path) -> tuple:
    with wave.open(str(path), "rb") as w:
        n_ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / float(1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"{path}: desteklenmeyen örnek genişliği {width}")
    return x.reshape(-1, n_ch), sr


def _ffmpeg_to_wav(path: Path, out: Path) -> None:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError(f"{path.name}: WAV değil ve ffmpeg bulunamadı; ffmpeg kurun ya da dosyayı WAV'a çevirin")
    r = subprocess.run([exe, "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", str(SR), str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg {path.name}: {r.stderr.strip()[:300]}")


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_mono16k(path: Path) -> np.ndarray:
    """Herhangi bir yerel ses dosyası -> 16 kHz mono float32 (kanallar ortalanır)."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            frames, sr = _read_wav(path)
        except wave.Error:
            frames = None  # WAV uzantılı ama PCM değil (ör. float WAV): ffmpeg dener
        if frames is not None:
            return resample(frames.mean(axis=1), sr)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x.wav"
        _ffmpeg_to_wav(path, out)
        frames, sr = _read_wav(out)
    return resample(frames.mean(axis=1), sr)


def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    """16 bit PCM mono; geçici dosya + replace (yarım dosya kalmaz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    tmp.replace(path)


def read_wav16k(path: Path) -> np.ndarray:
    frames, sr = _read_wav(Path(path))
    if sr != SR or frames.shape[1] != 1:
        raise ValueError(f"{path}: 16 kHz mono bekleniyordu (önce 'prepare')")
    return frames[:, 0]


def segment(audio: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    a, b = max(0, int(round(start_s * SR))), max(0, int(round(end_s * SR)))
    return audio[a:b]
