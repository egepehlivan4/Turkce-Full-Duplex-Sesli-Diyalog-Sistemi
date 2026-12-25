"""Yedek sunum modu (--oynat): olaylar özgün sırası ve zamanlamasıyla (hız
çarpanı) yola gider; saat; durdurma; ağır modüller (mikrofon, whisper, torch,
Ollama, Controller) hiç içe aktarılmaz."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from ui.events import EventBus
from ui.playback import PlaybackApp
from ui.server import ApiError

ROOT = Path(__file__).resolve().parents[2]


def make_session(d: Path) -> None:
    rows = [{"elapsed_s": 2.0, "event": "session_start", "strategy": "acoustic", "model_dir": "/x/models/demo2",
             "model_note": "yalnızca demo", "wav_epoch_offset_s": 0.0, "barge_in_min_duration_ms": 600},
            {"elapsed_s": 2.2, "event": "state_change", "frm": "LISTEN", "to": "SPEAK"},
            {"elapsed_s": 2.2, "event": "tts_start", "text": "Merhaba"},
            {"elapsed_s": 2.5, "event": "session_end"}]
    (d / "s1.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


class TestPlayback(unittest.TestCase):
    def test_streams_in_order_with_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make_session(d)
            bus = EventBus()
            app = PlaybackApp(bus, "s1", speed=2.0, sessions_dir=d)
            self.assertEqual(app.begin_s, 1.0)  # session_start - 1 sn (ısınma atlanır)
            self.assertIsNone(app.clock())
            st = app.status({})
            self.assertEqual((st["mod"], st["oynatilan"], st["oturum"]["yontem"], st["y2_esik_ms"]), ("oynat", "s1", "acoustic", 600))
            self.assertEqual(st["model"], {"klasor": "demo2", "not": "yalnızca demo"})
            self.assertEqual(st["mesajlar"][0]["ne"], "Bu oturumun ses kaydı yok.")
            sub, _ = bus.subscribe()
            t0 = time.perf_counter()
            r = app.start({})
            self.assertEqual(r["baslangic_s"], 1.0)
            self.assertRaises(ApiError, app.start, {})
            got = []
            while len(got) < 5:
                got.append((sub.queue.get(timeout=3)[1]["event"], time.perf_counter() - t0))
            names = [g[0] for g in got]
            self.assertEqual(names, ["ui_reset", "session_start", "state_change", "tts_start", "session_end"])
            # session_start: (2.0 - 1.0) / 2 = 0.5 sn; session_end: 0.75 sn
            self.assertAlmostEqual(got[1][1], 0.5, delta=0.15)
            self.assertAlmostEqual(got[4][1], 0.75, delta=0.15)
            app._thread.join(1)
            self.assertAlmostEqual(app.clock(), 2.5, delta=0.01)  # bitince son olayda durur
            self.assertFalse(app.status({})["oturum"]["calisiyor"])

    def test_stop_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make_session(d)
            app = PlaybackApp(EventBus(), "s1", speed=0.01, sessions_dir=d)
            app.start({})
            t0 = time.perf_counter()
            app.stop({})
            self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertFalse(app.running)
            with self.assertRaises(FileNotFoundError):
                PlaybackApp(EventBus(), "yok", sessions_dir=d)
            with self.assertRaises(ValueError):
                PlaybackApp(EventBus(), "s1", speed=0, sessions_dir=d)

    def test_no_heavy_imports(self):
        code = ("import sys, argparse; sys.path.insert(0, '.'); import app; from ui.events import EventBus;"
                "a = app.build_app(argparse.Namespace(oynat='20261225_225220', hiz=1.0), EventBus());"
                "bad = [m for m in ('torch', 'sounddevice', 'faster_whisper', 'modules.controller', 'modules.llm',"
                " 'modules.strategies', 'piper', 'lightgbm', 'requests') if m in sys.modules];"
                "print(type(a).__name__, bad)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "PlaybackApp []")


if __name__ == "__main__":
    unittest.main()
