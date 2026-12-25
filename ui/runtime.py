"""Arayüz uygulamasının temeli: API yolları, durum, saat. Canlı (mikrofon +
modeller) ve oynatma (kayıttan) modları bunu genişletir."""

from pathlib import Path

from config import SETTINGS
from ui import compare, sessions

SESSIONS_DIR = SETTINGS.base_dir / "results" / "sessions"


class UiApp:
    mode = "canli"

    def __init__(self, bus, sessions_dir: Path = SESSIONS_DIR):
        self.bus = bus
        self.sessions_dir = Path(sessions_dir)
        self.compare_dir = compare.COMPARE_DIR
        self.eval_file = compare.EVAL_FILE
        self.get_routes = {
            "/api/durum": self.status,
            "/api/oturumlar": lambda q: {"oturumlar": sessions.list_sessions(self.sessions_dir)},
            "/api/oturum": lambda q: sessions.timeline(self.sessions_dir, q.get("id", "")),
            "/api/karsilastirmalar": lambda q: {"karsilastirmalar": compare.list_comparisons(self.compare_dir),
                                                "degerlendirme": compare.evaluation(self.eval_file)},
            "/api/karsilastirma": lambda q: compare.comparison(q.get("id", ""), self.compare_dir),
        }
        self.post_routes = {}

    def status(self, query: dict) -> dict:
        return {"mod": self.mode}

    def clock(self):
        """Oturum saati (sn, olayların elapsed_s ekseni); oturum yoksa None."""
        return None

    def audio_path(self, session: str):
        try:
            path = sessions.session_file(self.sessions_dir, session, ".wav")
        except Exception:
            return None
        return path if path.is_file() else None

    def close(self) -> None:
        pass
