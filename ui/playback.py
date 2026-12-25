"""Yedek sunum modu: kayıtlı oturumun olayları özgün zamanlamasıyla aynı olay
yoluna akıtılır; ekran canlıdakiyle aynıdır. Mikrofon, hoparlör, Ollama,
whisper, torch ve sınıflandırıcı modeli YÜKLENMEZ (yalnızca jsonl + WAV).
Ses tarayıcıda çalınır (WAV, /api/ses); saat sunucudadır."""

import threading
import time
from pathlib import Path

from ui import sessions
from ui.runtime import UiApp
from ui.server import ApiError

LEAD_IN_S = 1.0  # session_start'tan (ısınma bittikten) bu kadar önce başla


class PlaybackApp(UiApp):
    mode = "oynat"

    def __init__(self, bus, session: str, speed: float = 1.0, sessions_dir=None):
        kwargs = {"sessions_dir": sessions_dir} if sessions_dir is not None else {}
        super().__init__(bus, **kwargs)
        if not speed > 0:
            raise ValueError("--hiz > 0 olmalı")
        self.session = session
        self.speed = float(speed)
        path = sessions.session_file(self.sessions_dir, session, ".jsonl")
        if not path.is_file():
            raise FileNotFoundError(f"oturum yok: {path}")
        self.events, _ = sessions.read_events(path)
        self.events.sort(key=lambda e: e.get("elapsed_s") or 0.0)  # kararlı: aynı anda yazılanlar sırasını korur
        self.start_event = next((e for e in self.events if e.get("event") == "session_start"), {})
        self.begin_s = max(0.0, (self.start_event.get("elapsed_s") or 0.0) - LEAD_IN_S)
        self.end_s = max((e.get("elapsed_s") or 0.0 for e in self.events), default=0.0)
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None  # duvar saati başlangıcı (perf_counter)
        self.post_routes.update({"/api/baslat": self.start, "/api/bitir": self.stop})

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, body: dict) -> dict:
        if self.running:
            raise ApiError(409, "oynatma zaten sürüyor")
        self._stop.clear()
        self.bus.reset()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._play, daemon=True)
        self._thread.start()
        return {"oturum": self.session, "baslangic_s": self.begin_s, "hiz": self.speed,
                "wav_epoch_offset_s": self.start_event.get("wav_epoch_offset_s", 0.0)}

    def _play(self) -> None:
        for e in self.events:
            delay = ((e.get("elapsed_s") or 0.0) - self.begin_s) / self.speed - (time.perf_counter() - self._t0)
            if delay > 0 and self._stop.wait(delay):
                return
            self.bus.publish(e)

    def stop(self, body: dict | None = None) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {"tamam": True}

    def clock(self):
        if self._t0 is None:
            return None
        t = self.begin_s + (time.perf_counter() - self._t0) * self.speed
        return round(min(t, self.end_s), 3) if not self.running else round(t, 3)

    def status(self, query: dict) -> dict:
        s = self.start_event
        method = s.get("strategy")
        model = None
        if s.get("model_dir"):
            model = {"klasor": Path(s["model_dir"]).name, "not": s.get("model_note")}
        return {
            "mod": self.mode,
            "oynatilan": self.session,
            "hiz": self.speed,
            "hazir": True,
            "yukleniyor": None,
            "mesajlar": [] if self.audio_path(self.session) else [
                {"tur": "uyari", "ne": "Bu oturumun ses kaydı yok.", "yap": "Yalnızca konuşma blokları ve metinler akar.",
                 "ayrinti": "WAV dosyası bu bilgisayarda değil (WAV'lar git'e girmez).", "oncelik": 60, "dugme": None}],
            # dört yöntem de görünür (seçilemez); oturumun yöntemi basılı
            "yontemler": [{"id": m, "hata": None} for m in ("vad_only", "duration", "acoustic", "context")],
            "model": model,
            "varsayilan_yontem": method,
            "y2_esik_ms": s.get("barge_in_min_duration_ms"),
            "oturum": {"id": self.session, "calisiyor": self.running, "yontem": method},
        }

    def close(self) -> None:
        self.stop()
