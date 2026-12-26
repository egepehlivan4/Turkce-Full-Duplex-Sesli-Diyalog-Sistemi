"""Şifreli oturum: Controller logu ve WAV'ı yalnızca şifreli yazar; tekrar
(replay_session), etiketleme ve arayüz kasa açıkken aynı oturumu okur."""

import io
import os
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import _fakes
from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, ResourceMonitor, ScriptedMic, ScriptedVAD
from modules import controller as controller_mod
from modules import secure_store as ss
from modules.strategies import VadOnlyStrategy
from ui import sessions

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import replay_session as rs  # noqa: E402

PW = "deney-parolasi-2026"


def run_encrypted_session(root: Path, sid: str = "K01-A-20990101_000000") -> controller_mod.Controller:
    vault = ss.Vault.create(root, PW)
    mon = ResourceMonitor()
    comps = {"mic": ScriptedMic(60), "vad": ScriptedVAD({5: "SPEECH_START", 30: "SPEECH_END"}),
             "asr": FakeASR(texts=("gizli randevu sözü",)), "llm": FakeLLM(mon, sentences=("Asistan cümlesi.",)),
             "tts": FakeTTS(mon), "speaker": FakeSpeaker(mon)}
    store = ss.SessionStore(vault, root / sid.split("-")[0])
    c = controller_mod.Controller(ui=lambda line: None, components=comps, strategy=VadOnlyStrategy(), session_id=sid,
                                  store=store, extra_start={"deney_asama": "A", "deney_kod": "K01", "deney_mod": "katilimci"})
    c.run()
    return c


class TestEncryptedSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        ss._OPEN.clear()

    def tearDown(self):
        ss._OPEN.clear()
        self.tmp.cleanup()

    def test_only_ciphertext_on_disk_and_tools_read_it(self):
        c = run_encrypted_session(self.root)
        d = self.root / "K01"
        names = sorted(p.name for p in d.iterdir())
        self.assertEqual(names, ["K01-A-20990101_000000.jsonl.enc", "K01-A-20990101_000000.wav.enc"])
        for p in d.iterdir():
            self.assertNotIn("gizli".encode(), p.read_bytes())
            self.assertNotIn(b"RIFF", p.read_bytes()[:64])
        self.assertTrue(rs.is_encrypted_stem(d / "K01-A-20990101_000000"))
        with mock.patch.dict(os.environ, {ss.PASSWORD_ENV: PW}):
            events = rs.load_events(d / "K01-A-20990101_000000.jsonl")
            left, right, sr = rs.load_wav(d / "K01-A-20990101_000000.wav")
            session = rs.load_session(d / "K01-A-20990101_000000")
            import label_session as lbl  # etiketleme aracı da şifreli oturumu açar
            stereo, _ = lbl.load_stereo(d / "K01-A-20990101_000000.wav")
            lbl.label_items(session)
        self.assertEqual(stereo.shape[1], 2)
        self.assertIn("gizli randevu sözü", [e.get("text") for e in events if e["event"] == "asr_final"])
        self.assertEqual(sr, 16000)
        self.assertGreater(len(left), 0)
        self.assertEqual(session.start["deney_asama"], "A")
        self.assertEqual(session.name, c.session_id)
        with mock.patch.object(rs, "SETTINGS", mock.Mock(experiment_dir=self.root, base_dir=rs.SETTINGS.base_dir)):
            self.assertEqual(rs.resolve_stem("K01-A-20990101_000000"), d / "K01-A-20990101_000000")

    def test_replay_csv_redacts_text(self):
        rows = [{"asr_text": "gizli", "context_spoken": "asistan", "utt": 1, "windows": {}}]
        out = self.root / "r.csv"
        rs.write_csv(rows, (750.0,), out, redact_text=True)
        self.assertNotIn("gizli", out.read_text(encoding="utf-8"))

    def test_ui_lists_only_when_unlocked(self):
        run_encrypted_session(self.root)
        plain = self.root / "plain"
        plain.mkdir()
        locked = sessions.Source(plain, self.root, None)
        self.assertEqual(locked.list(), [])
        vault = ss.Vault.open(self.root, PW)
        src = sessions.Source(plain, self.root, vault)
        (item,) = src.list()
        self.assertEqual((item["id"], item["tur"], item["ses"], item["deney"]["asama"]), ("K01-A-20990101_000000", "deney", True, "A"))
        tl = src.timeline("K01-A-20990101_000000")
        self.assertTrue(any(e["event"] == "asr_final" for e in tl["olaylar"]))
        with wave.open(io.BytesIO(src.wav_bytes("K01-A-20990101_000000")), "rb") as w:
            self.assertEqual(w.getnchannels(), 2)
        with self.assertRaises(Exception):
            locked.timeline("K01-A-20990101_000000")


if __name__ == "__main__":
    unittest.main()
