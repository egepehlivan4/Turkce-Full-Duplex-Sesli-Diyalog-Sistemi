"""Ses seviyesi (dalga çizimi için): ~20 ms'lik çerçevelerin RMS'i, dB.

- Kayıtlı oturum: WAV'ın iki kanalı (sol = mikrofon, sağ = asistan/hoparlör).
- Canlı: LiveLevels ayrı bir thread'de SessionRecorder'ın tuttuğu sesi
  kilitsiz okur (SessionRecorder.ui_view). Mikrofon parçaları ve hoparlör
  sesinin FİİLEN çalmaya başladığı an (kesintide kesilmiş hâli) zaten
  orada; ana (karar) thread'ine hiçbir iş eklenmez.

Çerçeve k'nin oturum saati (elapsed_s): t_bas + k * dt.
"""

import threading
import time
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

FRAME_S = 0.02
FLOOR_DB = -100.0


def frame_db(signal: np.ndarray, sample_rate: int, frame_s: float = FRAME_S) -> np.ndarray:
    """Tam çerçevelerin RMS'i (dB, tam ölçek = 0 dB; alt sınır FLOOR_DB)."""
    n = max(1, int(round(sample_rate * frame_s)))
    m = len(signal) // n
    x = np.asarray(signal[: m * n], dtype=np.float64).reshape(m, n)
    return np.maximum(10.0 * np.log10(np.mean(x * x, axis=1) + 1e-20), FLOOR_DB)


def _ints(db: np.ndarray) -> list:
    return [int(round(v)) for v in db]


@lru_cache(maxsize=4)
def _wav_levels_cached(path: str, mtime_ns: int, size: int) -> dict:
    return _levels_of(path)


def wav_levels_bytes(data: bytes) -> dict:
    """Bellekteki WAV (şifreli oturum, açık hâli diske yazılmaz)."""
    import io

    return _levels_of(io.BytesIO(data))


def _levels_of(source) -> dict:
    with wave.open(source, "rb") as w:
        channels, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        if width != 2:
            raise ValueError("yalnızca 16-bit PCM WAV")
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    data = data.reshape(-1, channels)
    mic = frame_db(data[:, 0], sr)
    hop = frame_db(data[:, 1], sr) if channels > 1 else None
    return {"dt": FRAME_S, "mic": _ints(mic), "hop": _ints(hop) if hop is not None else None}


def wav_levels(path: Path) -> dict:
    """{dt, mic, hop}: çerçeve k, WAV zamanı k*dt (oturum saati = wav_epoch_offset_s + k*dt)."""
    st = Path(path).stat()
    return _wav_levels_cached(str(path), st.st_mtime_ns, st.st_size)


def speaker_frame_db(events: list, interrupts: list, start_s: float, n_frames: int, frame_s: float = FRAME_S) -> np.ndarray:
    """Hoparlör seviyesi: events = [(başlangıç_s, ses, sr)] (WAV zamanı); kesinti
    anından sonrası duyulmadığı için sayılmaz (SessionRecorder.save ile aynı
    kural). Üst üste binen sesler toplanır (enerji olarak)."""
    mean_sq = np.zeros(n_frames)
    end_s = start_s + n_frames * frame_s
    for offset_s, audio, sr in events:
        natural_end = offset_s + len(audio) / sr
        cut = min([t for t in interrupts if offset_s < t < natural_end], default=natural_end)
        if cut <= start_s or offset_s >= end_s:
            continue
        for k in range(n_frames):
            a, b = start_s + k * frame_s, start_s + (k + 1) * frame_s
            s0, s1 = max(a, offset_s), min(b, cut)
            if s1 <= s0:
                continue
            seg = np.asarray(audio[int((s0 - offset_s) * sr): int((s1 - offset_s) * sr)], dtype=np.float64)
            mean_sq[k] += float(np.dot(seg, seg)) / (frame_s * sr)
    return np.maximum(10.0 * np.log10(mean_sq + 1e-20), FLOOR_DB)


class LiveLevels:
    """Canlı oturumda mikrofon ve hoparlör seviyesini ~100 ms'de bir yayınlar
    ('ui_seviye', geçmişe yazılmaz). Hoparlör sesi kayda çalmaya başladıktan
    biraz sonra eklendiği için çerçeveler speaker_lag_s kadar geriden gelir."""

    def __init__(self, recorder, logger_start: float, publish, interval_s: float = 0.1, speaker_lag_s: float = 0.15,
                 clock=time.perf_counter):
        self.recorder = recorder
        self.logger_start = logger_start
        self.publish = publish
        self.interval_s = interval_s
        self.speaker_lag_s = speaker_lag_s
        self.clock = clock
        self._mic_i = 0  # okunan mikrofon parçası sayısı
        self._buf = np.zeros(0, dtype=np.float32)
        self._mic_sr = None
        self._k = 0  # sıradaki çerçeve
        self._m0 = None  # mikrofonun WAV içindeki başlangıcı (sn)
        self._stop = threading.Event()
        self._thread = None
        self.batches = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ui-seviye", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.tick(final=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.tick()
            except Exception as exc:  # gösterge bozulsa da oturum sürer; bir kez yaz
                print(f"[arayüz] ses seviyesi hatası (gösterge durdu): {exc}")
                return

    def tick(self, final: bool = False) -> dict | None:
        rec = self.recorder
        offset, new_chunks, speaker_events, interrupts = rec.ui_view(self._mic_i)
        if offset is None:
            return None
        self._mic_i += len(new_chunks)
        if new_chunks:
            self._mic_sr = new_chunks[0][1]
            self._buf = np.concatenate([self._buf] + [np.asarray(c, dtype=np.float32) for c, _ in new_chunks])
        if self._m0 is None:
            self._m0 = offset / rec.sample_rate
        if not self._mic_sr:
            return None
        n = int(round(self._mic_sr * FRAME_S))
        ready = len(self._buf) // n
        if not final:  # hoparlör sesi kayda gecikmeli eklenir: o kadar bekle
            wav_now = self.clock() - rec.session_start - self.speaker_lag_s
            ready = min(ready, max(0, int((wav_now - self._m0) / FRAME_S) - self._k))
        if ready <= 0:
            return None
        mic = frame_db(self._buf[: ready * n], self._mic_sr)
        self._buf = self._buf[ready * n:]
        start_s = self._m0 + self._k * FRAME_S
        hop = speaker_frame_db(speaker_events, interrupts, start_s, ready)
        batch = {"event": "ui_seviye", "t_bas": round(rec.session_start - self.logger_start + self._m0, 6),
                 "dt": FRAME_S, "k0": self._k, "mic": _ints(mic), "hop": _ints(hop)}
        self._k += ready
        self.batches += 1
        self.publish(batch, keep=False)
        return batch
