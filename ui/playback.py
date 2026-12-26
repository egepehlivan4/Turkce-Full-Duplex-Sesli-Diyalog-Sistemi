"""Yedek sunum modu: kayıtlı oturumun olayları özgün zamanlamasıyla aynı olay
yoluna akıtılır; ekran canlıdakiyle aynıdır. Mikrofon, hoparlör, Ollama,
whisper, torch ve sınıflandırıcı modeli YÜKLENMEZ (yalnızca jsonl + WAV).
Ses tarayıcıda çalınır (WAV, /api/ses); saat sunucudadır.

Duraklatınca olaylar da saat da durur; "Oynat" kaldığı yerden sürdürür. Bir
yönteme basmak o yöntemle kaydedilmiş en yeni oturumu açar (kayıttaki kararlar
değişmez; başka yöntemin davranışı ancak kendi kaydında görülür)."""

import threading
import time
from pathlib import Path

from ui import sessions
from ui.runtime import UiApp
from ui.server import ApiError

METHODS = ("vad_only", "duration", "acoustic", "context")
LEAD_IN_S = 1.0  # session_start'tan (ısınma bittikten) bu kadar önce başla


class PlaybackApp(UiApp):
    mode = "oynat"

    def __init__(self, bus, session: str, speed: float = 1.0, sessions_dir=None):
        kwargs = {"sessions_dir": sessions_dir} if sessions_dir is not None else {}
        super().__init__(bus, **kwargs)
        if not speed > 0:
            raise ValueError("--hiz > 0 olmalı")
        self.speed = float(speed)
        self._lock = threading.RLock()  # başlat / duraklat / seç birbirine karışmasın
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None  # bu çalıştırmanın duvar saati başlangıcı (perf_counter)
        self._load(session)
        self.by_method = self._find_by_method()
        self.post_routes.update({"/api/baslat": self.start, "/api/bitir": self.stop, "/api/kayit-sec": self.select})

    # --- kayıt seçimi ---------------------------------------------------------

    def _load(self, session: str) -> None:
        path = sessions.session_file(self.sessions_dir, session, ".jsonl")
        if not path.is_file():
            raise FileNotFoundError(f"oturum yok: {path}")
        events, _ = sessions.read_events(path)
        events.sort(key=lambda e: e.get("elapsed_s") or 0.0)  # kararlı: aynı anda yazılanlar sırasını korur
        self.session = session
        self.events = events
        self.start_event = next((e for e in events if e.get("event") == "session_start"), {})
        self.begin_s = max(0.0, (self.start_event.get("elapsed_s") or 0.0) - LEAD_IN_S)
        self.end_s = max((e.get("elapsed_s") or 0.0 for e in events), default=0.0)
        self._pos = self.begin_s  # duraklatılan konum (oturum saati)
        self._index = 0  # sıradaki olay
        self._started = False

    def _find_by_method(self) -> dict:
        """Yöntem -> o yöntemle yapılmış en yeni diyalog kaydı (önce sesi ve
        kararı olan). Açık olan kayıt kendi yöntemi için seçili kalır."""
        found, rank = {}, {}
        for o in sessions.list_sessions(self.sessions_dir):  # yeniden eskiye
            if o["yontem"] not in METHODS or o["tur"] != "diyalog":
                continue
            score = (bool(o["karar"]) and bool(o["ses"]), bool(o["ses"]), bool(o["karar"]))
            if o["yontem"] not in found or score > rank[o["yontem"]]:
                found[o["yontem"]], rank[o["yontem"]] = o["id"], score
        method = self.start_event.get("strategy")
        if method in METHODS:
            found[method] = self.session
        return found

    def select(self, body: dict) -> dict:
        method = body.get("yontem")
        with self._lock:
            session = self.by_method.get(method)
            if session is None:
                raise ApiError(409, "bu yöntemle kaydedilmiş oturum yok")
            self.stop()
            if session != self.session:
                self._load(session)
                self.bus.reset()
            return {"oturum": self.session}

    # --- oynat / duraklat --------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, body: dict) -> dict:
        """Kaldığı yerden; {"bastan": true} ya da kayıt bitmişse baştan."""
        with self._lock:
            if self.running:
                raise ApiError(409, "oynatma zaten sürüyor")
            if not self._started or body.get("bastan") or self._index >= len(self.events):
                self._pos, self._index, self._started = self.begin_s, 0, True
                self.bus.reset()
            self._stop = threading.Event()  # her çalıştırmanın kendi bayrağı
            self._t0 = time.perf_counter()
            self._thread = threading.Thread(target=self._play, args=(self._stop, self._pos, self._t0), daemon=True)
            self._thread.start()
            return {"oturum": self.session, "baslangic_s": self._pos, "hiz": self.speed,
                    "wav_epoch_offset_s": self.start_event.get("wav_epoch_offset_s", 0.0)}

    def _play(self, stop: threading.Event, pos: float, t0: float) -> None:
        while self._index < len(self.events):
            e = self.events[self._index]
            delay = ((e.get("elapsed_s") or 0.0) - pos) / self.speed - (time.perf_counter() - t0)
            if (delay > 0 and stop.wait(delay)) or stop.is_set():
                return
            self._index += 1
            self.bus.publish(e)

    def stop(self, body: dict | None = None) -> dict:
        """Duraklat: konum korunur, saat durur."""
        with self._lock:
            if self.running:
                pos = self.clock()
                self._stop.set()
                self._thread.join(timeout=2.0)
                self._pos = pos
            elif self._index >= len(self.events):
                self._pos = self.end_s
            return {"tamam": True, "konum_s": self._pos}

    def clock(self):
        if not self._started:
            return None
        if self._index >= len(self.events):
            return round(self.end_s, 3)
        if not self.running:
            return round(self._pos, 3)
        return round(min(self._pos + (time.perf_counter() - self._t0) * self.speed, self.end_s), 3)

    def status(self, query: dict) -> dict:
        s = self.start_event
        method = s.get("strategy")
        model = None
        if s.get("model_dir"):
            model = {"klasor": Path(s["model_dir"]).name, "not": s.get("model_note")}
        running = self.running
        return {
            "mod": self.mode,
            "oynatilan": self.session,
            "hiz": self.speed,
            "hazir": True,
            "yukleniyor": None,
            "mesajlar": [] if self.audio_path(self.session) else [
                {"tur": "uyari", "ne": "Bu oturumun ses kaydı yok.", "yap": "Yalnızca konuşma blokları ve metinler akar.",
                 "ayrinti": "WAV dosyası bu bilgisayarda değil (WAV'lar git'e girmez).", "oncelik": 60, "dugme": None}],
            "yontemler": [{"id": m, "hata": None if m in self.by_method else {"ne": "Bu yöntemle kayıt yok."}}
                          for m in METHODS],
            "model": model,
            "varsayilan_yontem": method,
            "y2_esik_ms": s.get("barge_in_min_duration_ms"),
            "oturum": {"id": self.session, "calisiyor": running, "yontem": method,
                       "duraklatildi": self._started and not running and self._index < len(self.events)},
        }

    def close(self) -> None:
        self.stop()
