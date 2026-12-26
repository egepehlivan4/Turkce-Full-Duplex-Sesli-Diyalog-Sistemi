"""Canlı arayüz modu (sahte donanım): yükleme, yöntemle oturum başlat/bitir,
olaylar yola gider, modeller yeniden yüklenmez; anlaşılır hata durumları."""

import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, ResourceMonitor, ScriptedMic, ScriptedVAD
from modules import controller as controller_mod
from modules.strategies import DurationStrategy, VadOnlyStrategy
from ui import live
from ui.events import EventBus
from ui.server import ApiError


class LoopMic(ScriptedMic):
    """Bitmeyen, yeniden başlatılabilen mikrofon; level=0 ise izin yok taklidi."""

    def __init__(self, level=0.01, fail_start=False):
        super().__init__(10**9, pace_s=0.002)
        self.level, self.fail_start, self.starts = level, fail_start, 0

    def start(self):
        if self.fail_start:
            raise OSError("PortAudio: cihaz yok")
        self.starts += 1

    def chunk_for(self, i):
        return np.full(320, self.level, dtype=np.float32)


class Factory:
    def __init__(self, mic=None, llm_error=None):
        self.calls = 0
        self.mic = mic or LoopMic()
        self.llm_error = llm_error

    def __call__(self):
        self.calls += 1
        monitor = ResourceMonitor()
        llm = FakeLLM(monitor)
        if self.llm_error:
            llm.warmup = mock.Mock(side_effect=self.llm_error)
        return {"mic": self.mic, "vad": ScriptedVAD({}), "asr": FakeASR(), "llm": llm, "tts": FakeTTS(monitor),
                "speaker": FakeSpeaker(monitor)}


def strategies(name):
    if name in ("acoustic", "context"):
        raise RuntimeError(f"BARGE_IN_STRATEGY={name}: model yüklenemedi (model bulunamadı)")
    return {"vad_only": VadOnlyStrategy, "duration": DurationStrategy}[name]()


class _LiveCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        real = controller_mod.SessionLogger
        self.patch = mock.patch.object(controller_mod, "SessionLogger", lambda sid: real(sid, sessions_dir=Path(self.tmp.name)))
        self.patch.start()
        self.bus = EventBus()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def app(self, factory, output="MacBook Pro Speakers"):
        return live.LiveApp(self.bus, components_factory=factory, strategy_factory=strategies,
                            output_name=lambda: output, load_async=False, sessions_dir=Path(self.tmp.name))


class TestLiveSessions(_LiveCase):
    def test_start_stop_two_methods_same_models(self):
        factory = Factory()
        app = self.app(factory)
        status = app.status({})
        self.assertTrue(status["hazir"])
        self.assertEqual({y["id"]: bool(y["hata"]) for y in status["yontemler"]},
                         {"vad_only": False, "duration": False, "acoustic": True, "context": True})
        sub, _ = self.bus.subscribe()
        with contextlib.redirect_stdout(io.StringIO()):
            for method in ("vad_only", "duration"):
                r = app.start({"yontem": method})
                self.assertEqual(r["yontem"], method)
                self.assertRaises(ApiError, app.start, {"yontem": method})  # aynı anda tek oturum
                time.sleep(0.15)
                self.assertTrue(app.status({})["oturum"]["calisiyor"])
                self.assertIsNotNone(app.clock())
                self.assertTrue(app.stop({})["tamam"])
                self.assertFalse(app.status({})["oturum"]["calisiyor"])
        events = []
        while not sub.queue.empty():
            events.append(sub.queue.get_nowait()[1])
        meters = [e for e in events if e["event"] == "ui_seviye"]
        self.assertTrue(meters, "canlı ses seviyesi yayınlanmadı")
        self.assertEqual(meters[0]["k0"], 0)
        self.assertTrue(all(len(m["mic"]) == len(m["hop"]) for m in meters))
        self.assertTrue(all(-45 <= v <= -35 for m in meters for v in m["mic"]))  # LoopMic 0,01 = -40 dB
        starts = [e["strategy"] for e in events if e["event"] == "session_start"]
        self.assertEqual(starts, ["vad_only", "duration"])
        self.assertEqual([e["event"] for e in events].count("session_end"), 2)
        self.assertEqual([e["event"] for e in events].count("ui_reset"), 2)
        self.assertEqual(factory.calls, 1)  # modeller bir kez yüklendi
        self.assertEqual(factory.mic.starts, 4)  # her oturum: ön denetim + oturum

    def test_slow_stop_is_visible_then_restartable(self):
        """Kapanış uzarsa (LLM/ASR bekleniyor) durum "bitiyor" der; zaman
        aşımı sessizce başarı sayılmaz."""
        app = self.app(Factory())
        with contextlib.redirect_stdout(io.StringIO()):
            app.start({"yontem": "vad_only"})
            real = app.controller.request_stop
            seen = []

            def slow():
                seen.append(app.status({})["oturum"]["bitiyor"])
            app.controller.request_stop = slow  # kapanmayan oturum
            with mock.patch.object(live, "STOP_TIMEOUT_S", 0.1), self.assertRaisesRegex(ApiError, "kapanmadı"):
                app.stop({})
            self.assertEqual(seen, [True])
            self.assertFalse(app.status({})["oturum"]["bitiyor"])
            app.controller.request_stop = real
            self.assertTrue(app.stop({})["tamam"])
            app.start({"yontem": "duration"})
            self.assertTrue(app.stop({})["tamam"])

    def test_unknown_or_unavailable_method(self):
        app = self.app(Factory())
        with self.assertRaisesRegex(ApiError, "bilinmeyen"):
            app.start({"yontem": "y9"})
        with self.assertRaisesRegex(ApiError, "model yüklenemedi"):
            app.start({"yontem": "context"})


class TestLiveMessages(_LiveCase):
    def test_ollama_down(self):
        app = self.app(Factory(llm_error=ConnectionError("Connection refused")))
        status = app.status({})
        self.assertFalse(status["hazir"])
        self.assertIsNone(status["yukleniyor"])
        msg = status["mesajlar"][0]  # en önemli önce: Ollama > model yok > kulaklık
        self.assertEqual((msg["tur"], msg["ne"], msg["dugme"]), ("hata", "Dil modeline ulaşılamıyor (Ollama kapalı).", "yeniden-dene"))
        self.assertEqual(msg["yap"], "Ollama'yı açıp yeniden deneyin.")
        self.assertIn("ollama serve", msg["ayrinti"])
        self.assertIn("Connection refused", msg["ayrinti"])  # teknik ayrıntı ayrı
        self.assertEqual([m["oncelik"] for m in status["mesajlar"]], [20, 40, 50])
        self.assertEqual(status["mesajlar"][1]["ne"], "Y3, Y5 için model yok; bu yöntemler seçilemez.")
        with self.assertRaisesRegex(ApiError, "hazır değil"):
            app.start({"yontem": "vad_only"})

    def test_mic_permission_and_failure(self):
        app = self.app(Factory(mic=LoopMic(level=0.0)))
        with self.assertRaisesRegex(ApiError, "izni yok"):
            app.start({"yontem": "vad_only"})
        top = app.status({})["mesajlar"][0]
        self.assertEqual((top["ne"], top["oncelik"]), ("Mikrofon izni yok gibi görünüyor.", 10))
        self.assertIn("Gizlilik", top["ayrinti"])
        app = self.app(Factory(mic=LoopMic(fail_start=True)))
        with self.assertRaisesRegex(ApiError, "Mikrofon açılamadı"):
            app.start({"yontem": "vad_only"})

    def test_headphone_notice(self):
        warn = self.app(Factory(), output="MacBook Pro Speakers").status({})["mesajlar"][-1]
        self.assertEqual((warn["tur"], warn["ne"], warn["yap"]), ("uyari", "Kulaklık takılı görünmüyor.", "Kulaklık takın."))
        self.assertIn("MacBook Pro Speakers", warn["ayrinti"])
        ok = self.app(Factory(), output="AirPods Pro").status({})["mesajlar"]
        self.assertNotIn("Kulaklık takılı görünmüyor.", [m["ne"] for m in ok])

    def test_model_note_from_classifier(self):
        class Fake(VadOnlyStrategy):
            def describe(self):
                return {"model_dir": "/x/results/models/demo2", "model_note": "yalnızca demo, başarı ölçüsü değildir"}

        app = live.LiveApp(self.bus, components_factory=Factory(), strategy_factory=lambda n: Fake(),
                           output_name=lambda: None, load_async=False)
        self.assertEqual(app.status({})["model"], {"klasor": "demo2", "not": "yalnızca demo, başarı ölçüsü değildir"})


class TestAppEntry(unittest.TestCase):
    def test_app_builds_live_app_without_oynat(self):
        import argparse

        import app

        with mock.patch.object(live, "LiveApp") as cls:
            made = app.build_app(argparse.Namespace(oynat=None, hiz=1.0), "bus")
        cls.assert_called_once_with("bus")
        self.assertIs(made, cls.return_value)


if __name__ == "__main__":
    unittest.main()
