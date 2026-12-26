"""tools/train_classifier.py. LightGBM'li testler (LOSO, kayıt/yükleme,
compare_methods) torch'suz ayrı süreçte çalışır: tests/unit/lgb_cases.py."""

import contextlib
import csv
import io
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
import replay_session as rs  # noqa: E402
import train_classifier as tc  # noqa: E402
from _synthetic import synthetic_samples  # noqa: E402
from test_replay import MIC0, SR, EnergyVAD, _assistant, _live_vad_events, _mic, _start, _write_session  # noqa: E402


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = fn(*a, **k)
    return result, out.getvalue()


class TestLightGBMCases(unittest.TestCase):
    def test_lightgbm_cases_in_clean_process(self):
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "-q", "lgb_cases"], cwd=HERE, capture_output=True, text=True,
            encoding="utf-8", timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK", result.stderr)


class TestGuard(unittest.TestCase):
    def test_lightgbm_refused_when_torch_loaded(self):
        import torch  # noqa: F401  (bu süreçte zaten yüklü: test_replay -> modules.vad)

        with self.assertRaises(RuntimeError) as ctx:
            tc.fit(np.zeros((3, 1)), np.zeros(3, dtype=np.int64), ["x"], 0)
        self.assertIn("--from-dataset", str(ctx.exception))


class TestThreshold(unittest.TestCase):
    def test_highest_threshold_with_target_catch(self):
        y = np.array([1, 1, 1, 1, 0, 2, 1, 1, 1, 1, 1, 1])
        p = np.array([0.9, 0.8, 0.7, 0.6, 0.65, 0.1, 0.5, 0.4, 0.3, 0.2, 0.15, 0.05])
        thr, note = tc.choose_threshold(p, y, 0.85)
        caught = np.mean(p[y == 1] >= thr)
        self.assertGreaterEqual(caught, 0.85)
        self.assertEqual((thr, note), (0.15, "ok"))  # 9/10; bir üst eşik 8/10
        self.assertEqual(tc.choose_threshold(p, np.zeros_like(y), 0.85), (0.5, "no_interruption"))


class TestStratifiedFolds(unittest.TestCase):
    def test_balanced_and_reproducible(self):
        y = np.array([0] * 9 + [1] * 16 + [2] * 7)  # demo verisinin sınıf sayıları
        folds = tc.stratified_folds(y, 5, seed=0)
        np.testing.assert_array_equal(folds, tc.stratified_folds(y, 5, seed=0))
        self.assertEqual(sorted(np.bincount(folds)), [6, 6, 6, 7, 7])
        for c in range(3):  # her sınıf katlara en fazla 1 farkla dağılır
            per = np.bincount(folds[y == c], minlength=5)
            self.assertLessEqual(per.max() - per.min(), 1)


class TestSummary(unittest.TestCase):
    def test_no_warning_with_enough_data(self):
        summary = tc.data_summary(synthetic_samples(n_sessions=3, per_class=12, windows=(300.0,)), Counter())
        self.assertEqual(tc.data_warnings(summary), [])
        self.assertEqual(len(tc.data_warnings(tc.data_summary(synthetic_samples(1, 2, windows=(300.0,)), Counter()))), 2)


class TestShortcutAudit(unittest.TestCase):
    def test_position_shortcut_flagged(self):
        """20261225_215525'e benzer: geri bildirim cümle başında, söz kesme ilerisinde."""
        rows = []
        for i in range(10):
            base = {"window_ms": 750.0, "ctx_current_is_question": float(i % 2), "ctx_prev_is_question": math.nan,
                    "ctx_spoken_words": float(i % 3)}
            rows.append(dict(base, label="backchannel", ctx_ms_since_sentence_start=300.0 + 100 * i))
            rows.append(dict(base, label="interruption", ctx_ms_since_sentence_start=2500.0 + 100 * i))
            rows.append(dict(base, label="other", ctx_ms_since_sentence_start=5000.0))
        audit, warnings = tc.shortcut_audit(rows)
        self.assertEqual(audit[750.0]["ctx_ms_since_sentence_start"]["auc"], 1.0)
        self.assertEqual(audit[750.0]["ctx_current_is_question"]["auc"], 0.5)  # iki sınıfta aynı dağılım
        self.assertIsNone(audit[750.0]["ctx_prev_is_question"]["auc"])  # hepsi NaN
        self.assertEqual(len(warnings), 1)
        self.assertIn("olası kestirme: ctx_ms_since_sentence_start", warnings[0])
        self.assertEqual(audit[750.0]["ctx_ms_since_sentence_start"]["n_bc"], 10)  # 'other' dışarıda
        _, excl = tc.shortcut_audit(rows, excluded=("ctx_ms_since_sentence_start",))
        self.assertIn("modelde yok", excl[0])


class TestExclude(unittest.TestCase):
    def test_auto_excludes_position_on_guided_data(self):
        guided, natural = [{"cue_type": "answer"}, {"cue_type": ""}], [{"cue_type": ""}]
        self.assertEqual(tc.resolve_exclude(["auto"], guided), ("position",))
        self.assertEqual(tc.resolve_exclude(["auto"], natural), ())
        self.assertEqual(tc.resolve_exclude(["none"], guided), ())
        self.assertEqual(tc.resolve_exclude(["energy", "auto"], guided), ("energy", "position"))
        with self.assertRaises(SystemExit):
            tc.resolve_exclude(["none", "energy"], guided)


class TestSessionFilter(unittest.TestCase):
    def test_small_sessions_dropped_and_named(self):
        samples = synthetic_samples(n_sessions=2, per_class=4, windows=(300.0,))  # 12 konuşma/oturum
        small = [dict(x, session="tiny") for x in synthetic_samples(1, 1, windows=(300.0,))]  # 3 konuşma
        kept, dropped = tc.drop_small_sessions(samples + small, 10)
        self.assertEqual(dropped, {"tiny": 3})
        self.assertEqual(len(kept), len(samples))
        self.assertEqual(tc.drop_small_sessions(samples, 13)[1], {"s0": 12, "s1": 12})


class TestFromSession(unittest.TestCase):
    """Kayıt -> replay ('never') -> özellik -> eğitim; sahte ASR, enerji VAD'ı."""

    def test_main_on_synthetic_session(self):
        bursts = [(2000, 2350), (5000, 6300), (9000, 9300), (12000, 13500), (16000, 16400)]
        labels = ["backchannel", "interruption", "other", "interruption", "backchannel"]
        mic = _mic(20000, bursts)
        events = [_start("never", mode="collect")] + _assistant(MIC0 + 0.5, MIC0 + 19.5, MIC0 + 0.5, 19000.0)
        events += _live_vad_events(mic)
        seen = []

        def transcribe(audio):
            seen.append(len(audio))
            return SimpleNamespace(text="evet" if len(seen) % 2 else "dur", no_speech_prob=0.1, avg_logprob=-0.3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = _write_session(tmp, "20990101_120000", mic, events)
            onsets = [e["onset_ms"] for e in events if e.get("kind") == "SPEECH_START"]
            self.assertEqual(len(onsets), len(bursts))
            (tmp / "labels").mkdir()
            with open(tmp / "labels" / "20990101_120000_yonerge.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["session", "utt", "onset_ms", "label", "labeler", "cue_id", "cue_type"])
                for i, (onset, label) in enumerate(zip(onsets, labels), 1):
                    w.writerow([stem.name, i, onset, label, "yonerge", i, {"interruption": "interrupt"}.get(label, label)])
            argv = [str(stem), "--labels-dir", str(tmp / "labels"), "--out", str(tmp / "models"), "--name", "t",
                    "--rounds", "5"]
            asr = rs.ModelAsr(150.0, SR, transcribe=transcribe)
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()) as printed:
                tc.main(argv, vad_factory=EnergyVAD, model_asr=asr)  # 5 örnek < 10: oturum dışarıda
            self.assertIn(f"dışarıda: {stem.name} (5 geçerli örnek < 10)", printed.getvalue())
            with self.assertRaises(SystemExit):
                _quiet(tc.main, argv + ["--min-session-samples", "1", "--exclude", stem.name], vad_factory=EnergyVAD,
                       model_asr=asr)
            meta, out = _quiet(tc.main, argv + ["--min-session-samples", "1", "--drop-features", "energy"],
                               vad_factory=EnergyVAD, model_asr=asr)
            self.assertEqual(meta["variants"], ["full", "no_energy"])
            demo, out = _quiet(tc.main, argv[:-4] + ["--name", "demo", "--rounds", "5", "--min-session-samples", "1",
                                                     "--demo"], vad_factory=EnergyVAD, model_asr=asr)
            self.assertEqual(demo["note"], tc.DEMO_NOTE)
            info = (tmp / "models" / "demo" / "BILGI.md").read_text(encoding="utf-8")
            self.assertIn("YALNIZCA DEMO, BAŞARI ÖLÇÜSÜ DEĞİLDİR", info)
            self.assertIn("başarı oranı HESAPLANMADI", info)
            self.assertNotIn("yakalama", out)  # başarı oranı yazılmaz
            only, _ = _quiet(tc.main, argv[:-4] + ["--name", "veri", "--min-session-samples", "1", "--dataset-only"],
                             vad_factory=EnergyVAD, model_asr=asr)
            self.assertTrue(only["dataset_only"])
            self.assertEqual(sorted(p.name for p in (tmp / "models" / "veri").iterdir()), ["build.json", "dataset.csv"])
            self.assertEqual(meta["data"]["n_utterances"], 5)
            self.assertEqual(meta["data"]["per_window"], {"300": 5, "500": 5, "750": 5})
            self.assertEqual(meta["data"]["cue_types"], {"backchannel": 2, "interrupt": 2, "other": 1})
            self.assertTrue(seen)  # karar tiny'si çalıştı
            self.assertIn("oturum (< 3)", out)
            rows = tc.read_dataset(tmp / "models" / "t" / "dataset.csv")
            long = next(r for r in rows if r["label"] == "interruption" and r["window_ms"] == 750.0)
            short = next(r for r in rows if r["label"] == "backchannel" and r["window_ms"] == 750.0)
            self.assertGreater(long["voiced_ms"], short["voiced_ms"])
            self.assertEqual(long["asr_has_text"], 1.0)
            self.assertIn(long["asr_text"], ("evet", "dur"))  # Y4 için karar anındaki metin
            self.assertTrue(long["ctx_current_spoken"])  # asistanın o ana kadar söylediği
            self.assertFalse(math.isnan(long["ctx_ms_since_sentence_start"]))  # asistan konuşuyordu
            self.assertEqual({m["threshold_source"] for m in meta["models"].values()}, {"stratified_5fold"})


if __name__ == "__main__":
    unittest.main()
