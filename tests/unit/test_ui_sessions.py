"""Kayıtlı oturum API'si: liste, çizelge olayları, bozuk satır, ad denetimi, ses yolu."""

import json
import tempfile
import unittest
from pathlib import Path

from ui import sessions
from ui.events import EventBus
from ui.runtime import UiApp
from ui.server import ApiError


class TestSessions(unittest.TestCase):
    def test_list_timeline_and_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [{"elapsed_s": 1.0, "event": "session_start", "strategy": "context"},
                    {"elapsed_s": 2.0, "event": "decision", "decision": "IGNORE", "x": float("nan")},
                    {"elapsed_s": 2.5, "event": "partial_debug"},
                    {"elapsed_s": 9.0, "event": "session_end", "interrupts_speak": 1}]
            text = "\n".join(json.dumps(r) for r in rows[:2]) + "\n{bozuk\n" + "\n".join(json.dumps(r) for r in rows[2:])
            (d / "20990101_100000.jsonl").write_text(text, encoding="utf-8")
            (d / "20990101_100000.wav").write_bytes(b"RIFF")
            (d / "20990101_090000.jsonl").write_text(json.dumps({"elapsed_s": 0.0, "event": "session_start",
                                                                 "strategy": "never", "prompts": "x"}), encoding="utf-8")
            listed = sessions.list_sessions(d)
            self.assertEqual([s["id"] for s in listed], ["20990101_100000", "20990101_090000"])  # yeni önce
            self.assertEqual(listed[0], {"id": "20990101_100000", "yontem": "context", "tur": "diyalog", "sure_s": 9.0,
                                         "ses": True, "kesinti": 1, "karar": 1, "bozuk_satir": 1})
            self.assertEqual((listed[1]["tur"], listed[1]["ses"]), ("yönergeli kayıt", False))
            tl = sessions.timeline(d, "20990101_100000")
            self.assertEqual([e["event"] for e in tl["olaylar"]], ["session_start", "decision", "session_end"])
            self.assertEqual(tl["bozuk_satir"], 1)
            for bad in ("../x", "a/b", "", "x" * 65):
                with self.assertRaises(ApiError):
                    sessions.timeline(d, bad)
            with self.assertRaises(ApiError):
                sessions.timeline(d, "20990101_000000")
            app = UiApp(EventBus(), sessions_dir=d)
            self.assertEqual(app.audio_path("20990101_100000"), d / "20990101_100000.wav")
            self.assertIsNone(app.audio_path("20990101_090000"))
            self.assertIsNone(app.audio_path("../20990101_100000"))
            self.assertEqual(len(app.get_routes["/api/oturumlar"]({})["oturumlar"]), 2)
            self.assertEqual(app.get_routes["/api/oturum"]({"id": "20990101_100000"})["ses"], True)
            with self.assertRaises(ApiError):
                app.get_routes["/api/seviye"]({"oturum": "20990101_090000"})  # WAV yok


if __name__ == "__main__":
    unittest.main()
