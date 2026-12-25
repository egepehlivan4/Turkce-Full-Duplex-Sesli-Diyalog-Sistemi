"""Arayüz için Controller kancaları: olay dinleyicisi, dışarıdan durdurma,
paylaşılan (kapatılmayan) bileşenler. main.py davranışı değişmez."""

import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, Harness, ResourceMonitor, ScriptedMic, ScriptedVAD
from modules import controller as controller_mod
from modules.strategies import VadOnlyStrategy


class EndlessMic(ScriptedMic):
    """Bitmeyen mikrofon (durdurma yalnızca request_stop ile)."""

    def __init__(self):
        super().__init__(10**9, pace_s=0.005)
        self.starts = self.stops = 0

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1


class TestLoggerListener(unittest.TestCase):
    def test_listener_gets_every_record_after_write_and_errors_are_contained(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = controller_mod.SessionLogger("t", sessions_dir=Path(tmp))
            seen = []

            def listener(record):
                # kayıt dinleyiciye gelmeden ÖNCE dosyada
                self.assertIn(f'"event": "{record["event"]}"', logger.path.read_text(encoding="utf-8"))
                seen.append(record)

            logger.listener = listener
            logger.log("a", x=1)
            logger.log("b")
            self.assertEqual([(r["event"], r.get("x")) for r in seen], [("a", 1), ("b", None)])

            def broken(record):
                raise RuntimeError("tarayıcı gitti")

            logger.listener = broken
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                logger.log("c")
                logger.log("d")
            logger.close()
            self.assertEqual(err.getvalue().count("dinleyici hatası"), 1)  # bir kez söylenir
            events = [line for line in logger.path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(events), 4)  # olaylar yine yazıldı


class TestSharedComponents(unittest.TestCase):
    def test_request_stop_and_shared_components_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            monitor = ResourceMonitor()
            parts = {"mic": EndlessMic(), "vad": ScriptedVAD({}), "asr": FakeASR(), "llm": FakeLLM(monitor),
                     "tts": FakeTTS(monitor), "speaker": FakeSpeaker(monitor)}
            parts["vad"].reset = mock.Mock()
            parts["speaker"].close = mock.Mock(side_effect=AssertionError("paylaşılan hoparlör kapatılmamalı"))
            seen = []
            real_logger = controller_mod.SessionLogger
            constructors = {name: mock.Mock(side_effect=AssertionError(f"{name} kurulmamalı"))
                            for name in ("MicStream", "VAD", "StreamingASR", "LLM", "TTS", "SpeakerOut", "create_strategy")}
            with mock.patch.multiple(controller_mod, SessionLogger=lambda sid: real_logger(sid, sessions_dir=Path(tmp)),
                                     **constructors):
                for round_ in range(2):  # aynı bileşenlerle iki oturum
                    c = controller_mod.Controller(ui=lambda line: None, components=parts, strategy=VadOnlyStrategy(),
                                                  listener=seen.append)
                    t = threading.Thread(target=c.run)
                    with contextlib.redirect_stdout(io.StringIO()):
                        t.start()
                        time.sleep(0.1)
                        t0 = time.perf_counter()
                        c.request_stop()
                        t.join(timeout=2.0)
                    self.assertFalse(t.is_alive())
                    self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertEqual((parts["mic"].starts, parts["mic"].stops), (2, 2))
            self.assertEqual(parts["vad"].reset.call_count, 2)
            self.assertFalse(parts["asr"].closed)  # modeller yüklü kalır
            parts["speaker"].close.assert_not_called()
            self.assertEqual([r["event"] for r in seen].count("session_end"), 2)

    def test_default_controller_still_owns_and_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(Path(tmp), mic=ScriptedMic(3))
            with contextlib.redirect_stdout(io.StringIO()):
                h.c.run()  # ScriptedMic bitince KeyboardInterrupt (Ctrl+C) -> kapanış
            self.assertTrue(h.asr.closed)
            self.assertIsNone(h.c.logger.listener)


if __name__ == "__main__":
    unittest.main()
