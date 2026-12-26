"""Sahte donanımlı GERÇEK deney sunucusu (headless Chrome denemesi için).
Mikrofon/VAD/ASR/LLM/TTS/hoparlör sahte; sunucu, akış, şifreleme, kartlar
gerçek. Kullanıcı ~5 sn'de bir konuşur, asistan 5 sn'lik cümleler söyler.

    cd tests/unit && ../../.venv/bin/python deney_sahte_sunucu.py <port> <deney_klasoru> [oturum_sn]

Parola SDS_PAROLA'dan (yoksa 'yapay-deney-parolasi'). YAPAY VERİ üretir.
"""

import os
import signal
import sys
from pathlib import Path

import numpy as np

from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, ResourceMonitor, ScriptedMic, ScriptedVAD
from modules import secure_store as ss
from modules.strategies import DurationStrategy, VadOnlyStrategy
from ui.events import EventBus
from ui.experiment import ExperimentApp
from ui.server import UiServer


class RealtimeMic(ScriptedMic):
    def __init__(self):
        super().__init__(10**9, pace_s=0.02)

    def chunk_for(self, i):
        return (0.02 * np.sin(np.arange(320) * 0.3) * (1 + (i % 250 < 60))).astype(np.float32)


class PeriodicVAD(ScriptedVAD):
    """Her 250 chunk'ta (5 sn) bir konuşma; sırayla kısa (0,4 sn, geri bildirim
    gibi) ve uzun (1,2 sn): süre eşiği bazen keser, bazen yok sayar."""

    def __init__(self):
        super().__init__({})

    def reset(self):
        self._n, self._in_speech, self._events = 0, False, []

    def feed(self, chunk):
        k = (self._n + 1) % 250
        end = 60 if ((self._n + 1) // 250) % 2 else 100
        self.script = {self._n + 1: "SPEECH_START"} if k == 40 else ({self._n + 1: "SPEECH_END"} if k == end else {})
        return super().feed(chunk)


def factory():
    mon = ResourceMonitor()
    return {"mic": RealtimeMic(), "vad": PeriodicVAD(), "asr": FakeASR(texts=["yapay kullanıcı sözü"] * 100000),
            "llm": FakeLLM(mon, sentences=("Yapay asistan cümlesi bir.", "Yapay asistan cümlesi iki.")),
            "tts": FakeTTS(mon, audio_s=5.0), "speaker": FakeSpeaker(mon)}


def strategies(name):
    return {"vad_only": VadOnlyStrategy, "context": DurationStrategy, "duration": DurationStrategy,
            "acoustic": DurationStrategy}[name]()


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)  # arka planda başlatılınca da Ctrl+C çalışsın
    port, root = int(sys.argv[1]), Path(sys.argv[2])
    sure = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
    pw = os.environ.get(ss.PASSWORD_ENV, "yapay-deney-parolasi")
    vault = ss.Vault.open(root, pw) if ss.Vault.exists(root) else ss.Vault.create(root, pw)
    bus = EventBus()
    sessions = root.parent / "sessions_bos"
    sessions.mkdir(parents=True, exist_ok=True)
    app = ExperimentApp(bus, vault, experiment_dir=root, ethics=os.environ.get("ETHICS_APPROVAL", "YAPAY: deneme onayı"),
                        session_s=sure, free_s=sure / 4, practice_s=sure / 2, checkpoint_s=5.0,
                        components_factory=factory, strategy_factory=strategies, output_name=lambda: "AirPods",
                        load_async=False, sessions_dir=sessions)
    server = UiServer(app, port, bus)
    print(f"Arayüz: {server.url}", flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stopping.set()
        server.server_close()
        app.close()


if __name__ == "__main__":
    main()
