"""Arayüz uygulamasının temeli: API yolları, durum, saat. Canlı (mikrofon +
modeller) ve oynatma (kayıttan) modları bunu genişletir."""

from pathlib import Path

from config import SETTINGS
from ui import compare, levels, sessions
from ui.server import ApiError

SESSIONS_DIR = SETTINGS.base_dir / "results" / "sessions"


class UiApp:
    mode = "canli"

    def __init__(self, bus, sessions_dir: Path = SESSIONS_DIR):
        self.bus = bus
        self.sessions_dir = Path(sessions_dir)
        # Oturumlar: açık klasör; deney modunda kasa açılınca şifreli deney oturumları da.
        self.source = sessions.Source(self.sessions_dir)
        self._blob = (None, None)  # son açılan şifreli WAV (oturum, bayt): Range isteklerinde yeniden çözülmesin
        self.compare_dir = compare.COMPARE_DIR
        self.eval_file = compare.EVAL_FILE
        self.get_routes = {
            "/api/durum": self.status,
            "/api/oturumlar": lambda q: {"oturumlar": self.source.list()},
            "/api/oturum": lambda q: self.source.timeline(q.get("id", "")),
            "/api/karsilastirmalar": lambda q: {"karsilastirmalar": compare.list_comparisons(self.compare_dir),
                                                "degerlendirme": compare.evaluation(self.eval_file)},
            "/api/karsilastirma": lambda q: compare.comparison(q.get("id", ""), self.compare_dir),
            "/api/seviye": self.levels,
        }
        self.post_routes = {}

    def status(self, query: dict) -> dict:
        return {"mod": self.mode}

    def clock(self):
        """Oturum saati (sn, olayların elapsed_s ekseni); oturum yoksa None."""
        return None

    def audio_path(self, session: str):
        """Açık (şifresiz) WAV'ın yolu; yoksa ya da şifreliyse None."""
        try:
            path, wav, encrypted = self.source.paths(session)
        except Exception:
            return None
        return wav if not encrypted and wav.is_file() else None

    def audio_data(self, session: str):
        """Şifreli oturumun WAV'ı bellekte (diske açık yazılmaz); değilse None."""
        try:
            _, wav, encrypted = self.source.paths(session)
        except Exception:
            return None
        if not encrypted or not wav.is_file():
            return None
        if self._blob[0] != (session, wav.stat().st_mtime_ns):
            self._blob = ((session, wav.stat().st_mtime_ns), self.source.wav_bytes(session))
        return self._blob[1]

    def levels(self, query: dict) -> dict:
        """Kayıtlı oturumun ses seviyesi (WAV'ın iki kanalı, 20 ms RMS, dB)."""
        session = query.get("oturum", "")
        path = self.audio_path(session)
        if path is not None:
            return levels.wav_levels(path)
        data = self.audio_data(session)
        if data is None:
            raise ApiError(404, "ses kaydı yok")
        return levels.wav_levels_bytes(data)

    def close(self) -> None:
        pass
