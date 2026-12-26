"""BHR 1. tur (arayüz + deney-analiz üretim kodu) MAJOR düzeltmelerinin testleri."""

import contextlib
import io
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import _fakes
from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, ResourceMonitor, ScriptedVAD
from modules import controller as controller_mod
from modules import secure_store as ss
from modules.strategies import VadOnlyStrategy
from ui.events import EventBus
from ui.server import ApiError

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import delete_participant as dp  # noqa: E402
import final_analysis as fa  # noqa: E402
import train_classifier as tc  # noqa: E402

import test_experiment as te  # noqa: E402
from test_controller_hooks import EndlessMic  # noqa: E402

PW = te.PW


class TestExperimentPrivacy(te._Case):
    def test_no_plain_debug_wav_in_experiment(self):
        with contextlib.redirect_stdout(io.StringIO()):
            app = self.app()
        self.assertFalse(app.components["asr"].save_debug)

    def test_streaming_asr_skips_debug_when_disabled(self):
        from modules.asr import StreamingASR
        asr = StreamingASR.__new__(StreamingASR)
        asr.save_debug, asr.debug_dir, asr.sample_rate = False, self.root / "debug", 16000
        asr._save_debug_audio(__import__("numpy").zeros(160, dtype="float32"), 1)
        self.assertFalse((self.root / "debug").exists())

    def test_close_needs_vault_password(self):
        with contextlib.redirect_stdout(io.StringIO()):
            app = self.app()
            app.open_participant({"kod": "E01", "mod": "ekip"})
            for body in ({}, {"parola": "yanlis-parola-123"}):
                with self.assertRaises(ApiError) as cm:
                    app.close_flow(body)
                self.assertEqual(cm.exception.status, 403)
                self.assertIsNotNone(app.flow)
            app.close_flow({"parola": PW})
        self.assertIsNone(app.flow)


class TestSecureStoreTail(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.v = ss.Vault.create(self.root, PW)
        self.p = self.root / "o.jsonl.enc"
        w = self.v.writer(self.p)
        w.write('{"a": 1}\n')
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def _check(self):
        events, _, cut = self.v.read_jsonl(self.p)
        self.assertEqual(([e["a"] for e in events], cut), ([1], True))
        w = self.v.writer(self.p)  # devam edilebilir
        w.write('{"a": 2}\n')
        w.close()
        self.assertEqual([e["a"] for e in self.v.read_jsonl(self.p)[0]], [1, 2])

    def test_zero_filled_tail(self):  # elektrik kesintisi: fsync'siz kuyruk sıfır
        with open(self.p, "ab") as f:
            f.write(b"\x00" * 64)
        self._check()

    def test_garbage_last_record(self):
        with open(self.p, "ab") as f:
            f.write(struct.pack(">I", 40) + b"\x07" * 40)
        self._check()

    def test_garbage_in_middle_still_corrupt(self):
        w = self.v.writer(self.p)
        w.write('{"a": 2}\n')
        w.close()
        data = bytearray(self.p.read_bytes())
        data[len(ss.MAGIC) + 16 + 4 + 14] ^= 1  # ilk kayıt (arkasında kayıt var)
        self.p.write_bytes(bytes(data))
        with self.assertRaises(ss.CorruptFile):
            self.v.read_records(self.p)

    def test_vault_found_from_analysis_dir(self):
        out = self.root.parent / f"{self.root.name}_analiz" / "hata_dokumu.csv.enc"
        out.parent.mkdir()
        try:
            self.v.write_bytes_atomic(out, b"kod,metin\n")
            import config
            fake = mock.Mock(experiment_dir=self.root)
            with mock.patch.object(config, "SETTINGS", fake), mock.patch.dict(ss._OPEN, {self.root.resolve(): self.v}):
                self.assertEqual(ss.vault_for(out).read_bytes(out)[0], b"kod,metin\n")
        finally:
            for f in out.parent.iterdir():
                f.unlink()
            out.parent.rmdir()


class TestAnalysisAndDelete(unittest.TestCase):
    def test_synthetic_flag_from_durum_etik_onay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "K01"
            d.mkdir()
            (d / "durum.json").write_text(json.dumps({"kod": "K01", "mod": "katilimci", "etik_onay": "YAPAY: deneme",
                                                      "sira": ["vad_only", "context"], "adimlar": {}}), encoding="utf-8")
            self.assertEqual(fa.participants(Path(tmp))[0]["etik"], "YAPAY: deneme")

    def test_delete_lists_encrypted_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp) / "results"
            enc = res / "analysis" / "m" / "hata_dokumu.csv.enc"
            enc.parent.mkdir(parents=True)
            enc.write_bytes(b"x")
            (res / "deney" / "K01").mkdir(parents=True)
            self.assertIn(enc, dp.plan("K01", res / "deney", res)["files"])

    def test_cv_groups_by_participant(self):
        self.assertEqual({tc.cv_group(s) for s in ("K01-A-20261226_1", "K01-B-20261226_2", "K01-alistirma-x")}, {"K01"})
        self.assertEqual(tc.cv_group("20261225_120347"), "20261225_120347")


class TestUiFixes(unittest.TestCase):
    def test_frame_ancestors(self):
        from test_ui_server import TestSecurity
        case = TestSecurity("test_index_embeds_token_and_rejects_foreign_host")
        case.setUp()
        try:
            r, _ = case.request("GET", "/")
            self.assertIn("frame-ancestors 'none'", r.getheader("Content-Security-Policy"))
            self.assertEqual(r.getheader("X-Frame-Options"), "DENY")
        finally:
            case.tearDown()

    def test_overflow_counter_rebased_on_shared_mic(self):
        with tempfile.TemporaryDirectory() as tmp:
            monitor = ResourceMonitor()
            mic = EndlessMic()
            mic.overflow_count = 5  # önceki oturumlardan kalan
            parts = {"mic": mic, "vad": ScriptedVAD({}), "asr": FakeASR(), "llm": FakeLLM(monitor),
                     "tts": FakeTTS(monitor), "speaker": FakeSpeaker(monitor)}
            seen = []
            real_logger = controller_mod.SessionLogger
            with mock.patch.object(controller_mod, "SessionLogger", lambda sid: real_logger(sid, sessions_dir=Path(tmp))):
                c = controller_mod.Controller(ui=lambda line: None, components=parts, strategy=VadOnlyStrategy(),
                                              listener=seen.append)
                t = threading.Thread(target=c.run)
                with contextlib.redirect_stdout(io.StringIO()):
                    t.start()
                    time.sleep(0.1)
                    c.request_stop()
                    t.join(2.0)
            self.assertNotIn("mic_overflow", [r["event"] for r in seen])

    def test_back_to_back_sessions_get_distinct_ids(self):
        from test_ui_live import TestLiveSessions, Factory
        case = TestLiveSessions("test_start_stop_two_methods_same_models")
        case.setUp()
        try:
            app = case.app(Factory())
            ids = []
            with contextlib.redirect_stdout(io.StringIO()):
                for _ in range(2):
                    ids.append(app.start({"yontem": "vad_only"})["oturum"])
                    app.stop({})
            self.assertNotEqual(ids[0], ids[1])
        finally:
            case.tearDown()


if __name__ == "__main__":
    unittest.main()
