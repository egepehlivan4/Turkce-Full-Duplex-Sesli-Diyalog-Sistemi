"""Canlı mod: modeller açılışta BİR KEZ yüklenir; her "Başlat" aynı
bileşenlerle yeni bir Controller oturumu açar (yöntem oturumlar arasında
değişir, model yeniden yüklenmez). Karar mantığı Controller'dadır; bu dosya
yalnızca kurar, başlatır, durdurur ve durumu anlatır.

Anlaşılır hata durumları: Ollama kapalı, mikrofon açılamıyor / izin yok
(yalnızca sıfır geliyor), Y3/Y5 modeli yok, kulaklık takılı görünmüyor.
"""

import threading
import time
from pathlib import Path

import numpy as np

from config import SETTINGS
from ui.levels import LiveLevels
from ui.runtime import UiApp
from ui.server import ApiError

METHODS = ("vad_only", "duration", "acoustic", "context")
HEADPHONE_WORDS = ("headphone", "kulaklık", "kulaklik", "airpods", "buds", "headset", "earphone", "kopfhörer")
PREFLIGHT_S = 0.4
STOP_TIMEOUT_S = 12.0


def default_components() -> dict:
    from modules.asr import StreamingASR
    from modules.audio_io import MicStream, SpeakerOut
    from modules.llm import LLM
    from modules.tts import TTS
    from modules.vad import VAD

    return {"mic": MicStream(), "vad": VAD(), "asr": StreamingASR(), "llm": LLM(), "tts": TTS(), "speaker": SpeakerOut()}


def default_output_name() -> str | None:
    try:
        import sounddevice as sd

        return sd.query_devices(kind="output")["name"]
    except Exception:
        return None


def message(kind: str, what: str, todo: str, detail: str = "", priority: int = 50, button: str | None = None) -> dict:
    """Sahnenin üstündeki tek satırlık uyarı: ne oldu (ne), ne yapmalı (yap),
    varsa tek düğme; teknik ayrıntı 'Ayrıntı'nın içinde. oncelik küçük = önemli
    (birden fazla uyarıda en önemlisi görünür). tur: 'hata' | 'uyari'."""
    return {"tur": kind, "ne": what, "yap": todo, "ayrinti": detail, "oncelik": priority, "dugme": button}


def ollama_message(exc: Exception) -> dict:
    return message("hata", "Dil modeline ulaşılamıyor (Ollama kapalı).",
                   "Ollama'yı açıp yeniden deneyin.",
                   f"Terminalde 'ollama serve' çalıştırın; '{SETTINGS.llm_model}' yüklü olmalı "
                   f"('ollama pull {SETTINGS.llm_model}'). Hata: {exc}", priority=20, button="yeniden-dene")


def headphone_message(device: str | None) -> dict | None:
    if device and any(w in device.lower() for w in HEADPHONE_WORDS):
        return None
    return message("uyari", "Kulaklık takılı görünmüyor.", "Kulaklık takın.",
                   f"Ses çıkışı: {device or 'bilinmiyor'}. Hoparlörden çıkan asistan sesi mikrofona girerse "
                   "sistem onu kullanıcı konuşması sanıp asistanı kesebilir.", priority=50)


def model_message(errors: dict) -> dict | None:
    if not errors:
        return None
    codes = ", ".join({"acoustic": "Y3", "context": "Y5"}.get(m, m) for m in errors)
    return message("uyari", f"{codes} için model yok; bu yöntemler seçilemez.",
                   "Modeli üretin: python tools/train_classifier.py --demo",
                   " ".join(e["ayrinti"] for e in errors.values()), priority=40)


class LiveApp(UiApp):
    mode = "canli"

    def __init__(self, bus, components_factory=default_components, strategy_factory=None,
                 output_name=default_output_name, controller_cls=None, sessions_dir=None, load_async=True):
        kwargs = {"sessions_dir": sessions_dir} if sessions_dir is not None else {}
        super().__init__(bus, **kwargs)
        self._components_factory = components_factory
        self._strategy_factory = strategy_factory
        self._controller_cls = controller_cls
        self._output_name = output_name
        self._lock = threading.Lock()
        self.components = None
        self.strategies = {}  # yöntem -> strateji nesnesi (bir kez kurulur)
        self.method_errors = {}  # yöntem -> anlaşılır mesaj
        self.loading = "Başlatılıyor…"
        self.ready = False
        self.load_error = None
        self.session_error = None
        self.controller = None
        self._thread = None
        self.stopping = False  # "Bitir" istendi, kapanış sürüyor
        self.get_routes["/api/durum"] = self.status
        self.post_routes.update({"/api/baslat": self.start, "/api/bitir": self.stop, "/api/yeniden-dene": self.retry})
        if load_async:
            threading.Thread(target=self.load, daemon=True).start()
        else:
            self.load()

    def _new_session_id(self) -> str:
        """Saniye çözünürlüklü kimlik; aynı saniyede ikinci oturum aynı log/WAV'a yazmasın diye
        kimlik boşalana kadar (en çok ~1 sn) beklenir."""
        while True:
            sid = time.strftime("%Y%m%d_%H%M%S")
            prev = getattr(self.controller, "session_id", None)
            if sid != prev and not (Path(self.sessions_dir) / f"{sid}.jsonl").exists():
                return sid
            time.sleep(0.05)

    # --- yükleme -------------------------------------------------------------

    def load(self) -> None:
        try:
            if self.components is None:
                self.loading = "Konuşma tanıma, ses ve VAD modelleri yükleniyor…"
                self.components = self._components_factory()
                self.components["asr"].load()
                self.loading = "Konuşma tanıma ısınıyor…"
                self.components["asr"].warmup()
            self._load_strategies()
            self.loading = "Dil modeli (Ollama) ısınıyor…"
            self.load_error = None
            try:
                self.components["llm"].warmup()
            except Exception as exc:
                self.load_error = ollama_message(exc)
                return
            self.ready = True
        except Exception as exc:
            self.load_error = message("hata", "Modeller yüklenemedi.", "Terminaldeki hatayı okuyup programı yeniden başlatın.",
                                      str(exc), priority=15)
        finally:
            self.loading = None

    def _load_strategies(self) -> None:
        from modules.strategies import create_strategy

        factory = self._strategy_factory or create_strategy
        for name in METHODS:
            if name in self.strategies:
                continue
            try:
                self.strategies[name] = factory(name)
                self.method_errors.pop(name, None)
            except Exception as exc:  # ör. Y3/Y5 modeli yok ya da uyuşmuyor
                self.method_errors[name] = message("uyari", "Model yok.", "", str(exc), priority=40)

    def retry(self, body: dict) -> dict:
        if self.loading:
            raise ApiError(409, "yükleme sürüyor")
        if self.running:
            raise ApiError(409, "oturum sürüyor")
        threading.Thread(target=self.load, daemon=True).start()
        return {"tamam": True}

    # --- oturum --------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def preflight_mic(self) -> dict | None:
        """Mikrofon açılıyor mu, veri geliyor mu, yalnızca sıfır mı (macOS'ta
        izin verilmemişse akış açılır ama sessizlik gelir)."""
        mic = self.components["mic"]
        try:
            mic.start()
        except Exception as exc:
            return message("hata", "Mikrofon açılamadı.", "Bağlı olduğunu ve başka uygulamanın kullanmadığını kontrol edin.",
                           str(exc), priority=10)
        try:
            chunks, deadline = [], time.perf_counter() + PREFLIGHT_S + 1.0
            while sum(len(c) for c in chunks) < PREFLIGHT_S * mic.sample_rate and time.perf_counter() < deadline:
                chunk = mic.read_chunk(timeout=0.2)
                if chunk is not None:
                    chunks.append(np.asarray(chunk))
        finally:
            mic.stop()
        if not chunks:
            return message("hata", "Mikrofondan ses gelmiyor.", "Mikrofonu değiştirip yeniden deneyin.",
                           "Mikrofon akışı açıldı ama hiç veri gelmedi.", priority=10)
        if not np.any(np.concatenate(chunks)):
            return message("hata", "Mikrofon izni yok gibi görünüyor.", "İzin verip programı yeniden başlatın.",
                           "Mikrofondan yalnızca tam sessizlik geliyor. macOS: Sistem Ayarları > Gizlilik ve Güvenlik "
                           "> Mikrofon'da Terminal/PyCharm'a izin verin; Windows: Ayarlar > Gizlilik > Mikrofon.",
                           priority=10)
        return None

    def start(self, body: dict) -> dict:
        method = body.get("yontem")
        with self._lock:
            if not self.ready:
                raise ApiError(409, "sistem hazır değil")
            if self.running:
                raise ApiError(409, "oturum zaten sürüyor")
            if method not in METHODS:
                raise ApiError(400, f"bilinmeyen yöntem: {method}")
            if method in self.method_errors:
                raise ApiError(409, self.method_errors[method]["ayrinti"])
            problem = self.preflight_mic()
            if problem:
                self.session_error = problem
                raise ApiError(409, f"{problem['ne']} {problem['yap']}")
            self.session_error = None
            self.bus.reset()
            controller_cls = self._controller_cls
            if controller_cls is None:
                from modules.controller import Controller as controller_cls
            self.controller = controller_cls(ui=lambda line: None, components=self.components,
                                             strategy=self.strategies[method], listener=self.bus.publish,
                                             session_id=self._new_session_id())
            self._thread = threading.Thread(target=self._run, args=(self.controller,), daemon=True)
            self._thread.start()
            return {"oturum": self.controller.session_id, "yontem": method}

    def _run(self, controller) -> None:
        # Ses seviyesi göstergesi: ayrı thread, kayıttaki sesi kilitsiz okur.
        meter = LiveLevels(controller.recorder, controller.logger.start, self.bus.publish)
        meter.start()
        try:
            controller.run()
        except Exception as exc:  # oturum hatası sayfada görünsün
            self.session_error = message("hata", "Oturum hata ile bitti.", "Yeniden başlatın.", str(exc), priority=15)
            self.bus.publish({"event": "ui_error", "metin": str(exc)})
        finally:
            meter.stop()

    def stop(self, body: dict | None = None) -> dict:
        controller, thread = self.controller, self._thread
        if controller is None or thread is None or not thread.is_alive():
            return {"tamam": True, "calismiyordu": True}
        self.stopping = True
        try:
            controller.request_stop()
            # Asistan ~0,1 sn içinde susar; kapanış süren ASR/LLM isteğini birkaç saniye bekleyebilir.
            thread.join(timeout=STOP_TIMEOUT_S)
        finally:
            self.stopping = False
        if thread.is_alive():
            raise ApiError(504, "oturum zamanında kapanmadı; birkaç saniye sonra yeniden deneyin")
        return {"tamam": True, "oturum": controller.session_id}

    def clock(self):
        c = self.controller
        if c is None or not self.running:  # oturum bitince saat durur (sayfa son olayda kalır)
            return None
        return round(time.perf_counter() - c.logger.start, 3)

    def status(self, query: dict) -> dict:
        model_note = None
        for name in ("context", "acoustic"):
            strat = self.strategies.get(name)
            if strat is not None and hasattr(strat, "describe"):
                d = strat.describe()
                model_note = {"klasor": Path(d["model_dir"]).name, "not": d.get("model_note")}
                break
        candidates = (self.load_error, self.session_error, model_message(self.method_errors),
                      headphone_message(self._output_name()))
        messages = sorted((m for m in candidates if m), key=lambda m: m["oncelik"])
        return {
            "mod": self.mode,
            "hazir": self.ready,
            "yukleniyor": self.loading,
            "mesajlar": messages,
            "yontemler": [{"id": m, "hata": self.method_errors.get(m)} for m in METHODS],
            "model": model_note,
            "varsayilan_yontem": SETTINGS.barge_in_strategy if SETTINGS.barge_in_strategy in METHODS else "context",
            "y2_esik_ms": SETTINGS.barge_in_min_duration_ms,
            "oturum": ({"id": self.controller.session_id, "calisiyor": self.running, "bitiyor": self.stopping,
                        "yontem": self.controller.strategy.name} if self.controller else None),
        }

    def close(self) -> None:
        try:
            self.stop()
        except ApiError as exc:
            print(f"[arayüz] {exc}")
        if self.components:
            for name, closer in (("asr", "close"), ("speaker", "close")):
                try:
                    getattr(self.components[name], closer)()
                except Exception:
                    pass
