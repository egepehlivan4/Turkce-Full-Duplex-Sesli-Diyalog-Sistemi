"""Arayüz uygulamasının temeli: API yolları, durum, saat. Canlı (mikrofon +
modeller) ve oynatma (kayıttan) modları bunu genişletir."""

from pathlib import Path

from config import SETTINGS

SESSIONS_DIR = SETTINGS.base_dir / "results" / "sessions"


class UiApp:
    mode = "canli"

    def __init__(self, bus, sessions_dir: Path = SESSIONS_DIR):
        self.bus = bus
        self.sessions_dir = Path(sessions_dir)
        self.get_routes = {"/api/durum": self.status}
        self.post_routes = {}

    def status(self, query: dict) -> dict:
        return {"mod": self.mode}

    def clock(self):
        """Oturum saati (sn, olayların elapsed_s ekseni); oturum yoksa None."""
        return None

    def audio_path(self, session: str):
        return None

    def close(self) -> None:
        pass
