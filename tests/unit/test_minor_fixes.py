"""BHR 1. turun kayıt kaybı / gizlilik / yanlış ölçüm yaratabilen MINOR düzeltmeleri."""

import contextlib
import csv
import io
import json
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
from ui import compare, experiment as ex

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import final_analysis as fa  # noqa: E402
import replay_session as rs  # noqa: E402
from test_controller_hooks import EndlessMic  # noqa: E402

PW = "deney-parolasi-2026"


def _durum(root: Path, kod: str, sira, a_durum="bekliyor", denemeler=()):
    d = root / kod
    d.mkdir(parents=True)
    (d / "durum.json").write_text(json.dumps({
        "kod": kod, "mod": "katilimci", "sira": list(sira), "etik_onay": "x",
        "adimlar": {"A": {"durum": a_durum, "denemeler": list(denemeler)}, "B": {"durum": "bekliyor", "denemeler": []}},
    }), encoding="utf-8")


class TestRecording(unittest.TestCase):
    def test_wav_snapshot_taken_inside_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ss.SessionStore(ss.Vault.create(Path(tmp), PW), Path(tmp) / "s")
            (Path(tmp) / "s").mkdir()
            held = []
            rec = mock.Mock()
            rec.wav_bytes.side_effect = lambda: held.append(store._wav_lock.locked()) or b"RIFF"
            store.save_wav(rec, "E01-A-1")
            self.assertEqual(held, [True])  # eski görüntü sonrakini ezemez

    def test_shared_asr_cleared_at_session_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            monitor = ResourceMonitor()
            parts = {"mic": EndlessMic(), "vad": ScriptedVAD({}), "asr": FakeASR(), "llm": FakeLLM(monitor),
                     "tts": FakeTTS(monitor), "speaker": FakeSpeaker(monitor)}
            parts["asr"].clear_session = mock.Mock()
            real_logger = controller_mod.SessionLogger
            with mock.patch.object(controller_mod, "SessionLogger", lambda sid: real_logger(sid, sessions_dir=Path(tmp))):
                c = controller_mod.Controller(ui=lambda line: None, components=parts, strategy=VadOnlyStrategy())
                t = threading.Thread(target=c.run)
                with contextlib.redirect_stdout(io.StringIO()):
                    t.start()
                    time.sleep(0.05)
                    c.request_stop()
                    t.join(2)
            parts["asr"].clear_session.assert_called_once()

    def test_streaming_asr_clear_session_drops_preroll(self):
        import numpy as np
        from modules.asr import StreamingASR
        asr = StreamingASR.__new__(StreamingASR)
        asr._lock = threading.Lock()
        asr._active, asr._audio = True, np.ones(10, np.float32)
        asr._partial_text, asr._partials = "eski", ["eski"]
        asr._preroll_buffer = np.ones(5, np.float32)
        asr.clear_session()
        self.assertEqual((asr._active, len(asr._audio), len(asr._preroll_buffer), asr._partial_text), (False, 0, 0, ""))

    def test_truncated_encrypted_log_noted(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = ss.Vault.create(Path(tmp), PW)
            p = Path(tmp) / "E01-A-1.jsonl.enc"
            w = v.writer(p)
            w.write('{"event": "session_start"}\n')
            w.write('{"event": "x"}\n')
            w.close()
            with open(p, "r+b") as f:
                f.truncate(p.stat().st_size - 5)
            with mock.patch.object(ss, "vault_for", return_value=v), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(len(rs.load_events(Path(tmp) / "E01-A-1.jsonl")), 1)
            self.assertIn("yarım", err.getvalue())
            self.assertTrue(rs.was_truncated(Path(tmp) / "E01-A-1"))


class TestMeasurement(unittest.TestCase):
    def test_wilcoxon_effective_n_excludes_zero_diffs(self):
        people = [{"kod": f"K{i:02d}", "oturumlar": {"A": "a", "B": "b"}} for i in range(1, 8)]
        live = []
        for i, p in enumerate(people):  # 7 kişi, 5'inde fark 0 -> etkin n = 2
            for m, x in (("Y1", 1 if i < 2 else 0), ("Y5", 0)):
                live += [{"source": p["kod"], "method": m, "label": "backchannel",
                          "decision": "INTERRUPT" if j < x else "IGNORE"} for j in range(2)]
        r = fa.h2(live, people, n_boot=10, seed=0)
        self.assertEqual((r["n"], r["n_nonzero"], r["status"], r["p_wilcoxon"]), (7, 2, "yetersiz veri", None))

    def test_short_early_finish_noted(self):
        with tempfile.TemporaryDirectory() as tmp:
            _durum(Path(tmp), "K01", ("vad_only", "context"), a_durum="tamam",
                   denemeler=[{"oturum": "K01-A-1", "durum": "tamam", "sebep": "erken", "sure_s": 3.0, "planlanan_s": 300}])
            p = fa.participants(Path(tmp))[0]
            self.assertEqual(p["oturumlar"]["A"], "K01-A-1")
            self.assertTrue(any("erken bitir" in k for k in p["kisa"]), p["kisa"])

    def test_first_word_turkish_lower(self):
        self.assertEqual(fa._first_word("Işık yandı"), "ışık")
        self.assertEqual(fa._first_word("İyi"), "iyi")

    def test_offline_threshold_label_from_tool_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "evaluation.csv"
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["strategy", "applied_window_ms", "subset", "n_labeled", "min_duration_ms"])
                w.writeheader()
                w.writerow({"strategy": "duration", "applied_window_ms": 750, "subset": "all", "n_labeled": 4,
                            "min_duration_ms": 450})
            self.assertEqual(compare.evaluation(p)["satirlar"][0]["esik_ms"], 450)

    def test_scrypt_parameters(self):
        self.assertGreaterEqual(ss.SCRYPT["n"], 2**17)


if __name__ == "__main__":
    unittest.main()
